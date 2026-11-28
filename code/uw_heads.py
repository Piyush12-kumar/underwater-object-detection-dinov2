"""SSD and DETR detection heads operating on cached DINOv2 features."""
import math

import torch
from torch import nn
import torch.nn.functional as F
from scipy.optimize import linear_sum_assignment
from torchvision.models.detection.anchor_utils import DefaultBoxGenerator
from torchvision.models.detection.ssd import SSD, SSDHead
from torchvision.ops import box_convert, generalized_box_iou, sigmoid_focal_loss

# Default-box sizes as fractions of the 448-pixel input, chosen from DUO box sizes
# (median side 33 px, 5th percentile 12 px, 99th percentile 106 px).
SSD_SCALES = [0.025, 0.05, 0.1, 0.2, 0.4, 0.6]


class CachedSSD(nn.Module):
    """Torchvision SSD whose backbone returns the cached DINO feature pyramid."""

    def __init__(self, configuration, backbone, adapter, num_classes, image_size):
        super().__init__()
        self.configuration, self.image_size = configuration, image_size
        self.adapter = adapter
        levels = len(backbone.scales)
        anchors = DefaultBoxGenerator([[2, 3]] * levels, scales=SSD_SCALES[:levels + 1])
        head = SSDHead([backbone.out_channels] * levels, anchors.num_anchors_per_location(),
                       num_classes + 1)
        self.detector = SSD(
            backbone, anchors, (image_size, image_size), num_classes + 1,
            image_mean=[0.0, 0.0, 0.0], image_std=[1.0, 1.0, 1.0], head=head,
            score_thresh=0.01, nms_thresh=0.45, detections_per_img=100, topk_candidates=400,
        )
        self.last_gates = None

    def forward(self, features, attention, targets=None):
        features = self.adapter(features.float())
        self.detector.backbone.cached_features = features
        images = [features.new_zeros(3, self.image_size, self.image_size) for _ in features]
        if targets is not None:
            # SSD reserves label 0 for background, so object classes move to 1..C.
            targets = [{"boxes": target["boxes"], "labels": target["labels"] + 1}
                       for target in targets]
        try:
            outputs = self.detector(images, targets)
        finally:
            self.detector.backbone.cached_features = None
        if self.training:
            return outputs
        return [{"boxes": output["boxes"], "scores": output["scores"],
                 "labels": output["labels"] - 1} for output in outputs]


def inverse_sigmoid(value, eps=1e-5):
    value = value.clamp(eps, 1 - eps)
    return torch.log(value / (1 - value))


def sine_embedding(coordinates, dimension=128, temperature=10000):
    """Encode each coordinate in [0, 1] with `dimension` sine/cosine features."""
    frequencies = torch.arange(dimension, dtype=torch.float32, device=coordinates.device)
    frequencies = temperature ** (2 * (frequencies // 2) / dimension)
    angles = coordinates[..., None] * (2 * math.pi) / frequencies
    angles = torch.stack((angles[..., 0::2].sin(), angles[..., 1::2].cos()), dim=-1).flatten(-2)
    return angles.flatten(-2)


class Attention(nn.Module):
    def __init__(self, dimension, heads, dropout):
        super().__init__()
        self.heads, self.dropout = heads, dropout
        self.query = nn.Linear(dimension, dimension)
        self.key = nn.Linear(dimension, dimension)
        self.value = nn.Linear(dimension, dimension)
        self.output = nn.Linear(dimension, dimension)

    def _split(self, tensor):
        batch, length, dimension = tensor.shape
        return tensor.view(batch, length, self.heads, dimension // self.heads).transpose(1, 2)

    def forward(self, query, key, value):
        batch, length, dimension = query.shape
        mixed = F.scaled_dot_product_attention(
            self._split(self.query(query)), self._split(self.key(key)),
            self._split(self.value(value)), dropout_p=self.dropout if self.training else 0.0)
        return self.output(mixed.transpose(1, 2).reshape(batch, length, dimension))


class FeedForward(nn.Module):
    def __init__(self, dimension, hidden, dropout):
        super().__init__()
        self.layers = nn.Sequential(nn.Linear(dimension, hidden), nn.ReLU(), nn.Dropout(dropout),
                                    nn.Linear(hidden, dimension))

    def forward(self, tensor):
        return self.layers(tensor)


class EncoderLayer(nn.Module):
    def __init__(self, dimension, heads, hidden, dropout):
        super().__init__()
        self.attention = Attention(dimension, heads, dropout)
        self.feed_forward = FeedForward(dimension, hidden, dropout)
        self.norm1, self.norm2 = nn.LayerNorm(dimension), nn.LayerNorm(dimension)
        self.dropout = nn.Dropout(dropout)

    def forward(self, memory, position):
        keyed = memory + position
        memory = self.norm1(memory + self.dropout(self.attention(keyed, keyed, memory)))
        return self.norm2(memory + self.dropout(self.feed_forward(memory)))


class DecoderLayer(nn.Module):
    def __init__(self, dimension, heads, hidden, dropout):
        super().__init__()
        self.self_attention = Attention(dimension, heads, dropout)
        self.cross_attention = Attention(dimension, heads, dropout)
        self.feed_forward = FeedForward(dimension, hidden, dropout)
        self.norm1, self.norm2, self.norm3 = (nn.LayerNorm(dimension) for _ in range(3))
        self.dropout = nn.Dropout(dropout)

    def forward(self, queries, query_position, memory, memory_position):
        keyed = queries + query_position
        queries = self.norm1(queries + self.dropout(self.self_attention(keyed, keyed, queries)))
        attended = self.cross_attention(queries + query_position, memory + memory_position, memory)
        queries = self.norm2(queries + self.dropout(attended))
        return self.norm3(queries + self.dropout(self.feed_forward(queries)))


def mlp(sizes):
    layers = []
    for index in range(len(sizes) - 1):
        layers.append(nn.Linear(sizes[index], sizes[index + 1]))
        if index < len(sizes) - 2:
            layers.append(nn.ReLU())
    return nn.Sequential(*layers)


class HungarianMatcher:
    """One-to-one assignment between predictions and ground-truth objects (DETR)."""

    def __init__(self, class_weight=2.0, box_weight=5.0, giou_weight=2.0, alpha=0.25, gamma=2.0):
        self.class_weight, self.box_weight, self.giou_weight = class_weight, box_weight, giou_weight
        self.alpha, self.gamma = alpha, gamma

    @torch.no_grad()
    def __call__(self, logits, boxes, targets):
        matches = []
        for image_logits, image_boxes, target in zip(logits, boxes, targets):
            if len(target["labels"]) == 0:
                empty = torch.empty(0, dtype=torch.int64)
                matches.append((empty, empty))
                continue
            probability = image_logits.float().sigmoid()
            negative = (1 - self.alpha) * probability ** self.gamma * -torch.log(1 - probability + 1e-8)
            positive = self.alpha * (1 - probability) ** self.gamma * -torch.log(probability + 1e-8)
            class_cost = (positive - negative)[:, target["labels"]]
            box_cost = torch.cdist(image_boxes.float(), target["boxes"], p=1)
            giou_cost = -generalized_box_iou(box_convert(image_boxes.float(), "cxcywh", "xyxy"),
                                             box_convert(target["boxes"], "cxcywh", "xyxy"))
            cost = self.class_weight * class_cost + self.box_weight * box_cost + self.giou_weight * giou_cost
            rows, columns = linear_sum_assignment(cost.cpu().numpy())
            matches.append((torch.as_tensor(rows, dtype=torch.int64),
                            torch.as_tensor(columns, dtype=torch.int64)))
        return matches


def detr_losses(logits, boxes, targets, matches, num_classes):
    """Focal classification, L1 and GIoU box losses for one decoder layer."""
    device = logits.device
    count = max(sum(len(target["labels"]) for target in targets), 1)
    class_targets = torch.zeros_like(logits)
    matched_predictions, matched_targets = [], []
    for image, (rows, columns) in enumerate(matches):
        rows, columns = rows.to(device), columns.to(device)
        class_targets[image, rows, targets[image]["labels"][columns]] = 1.0
        matched_predictions.append(boxes[image, rows])
        matched_targets.append(targets[image]["boxes"][columns])
    classification = sigmoid_focal_loss(logits, class_targets, alpha=0.25, gamma=2.0,
                                        reduction="sum") / count
    predicted = torch.cat(matched_predictions)
    target_boxes = torch.cat(matched_targets)
    if len(predicted) == 0:
        zero = boxes.sum() * 0.0
        return classification, zero, zero
    l1 = F.l1_loss(predicted, target_boxes, reduction="sum") / count
    giou = torch.diag(generalized_box_iou(box_convert(predicted, "cxcywh", "xyxy"),
                                          box_convert(target_boxes, "cxcywh", "xyxy")))
    return classification, l1, (1 - giou).sum() / count


class CachedDETR(nn.Module):
    """DETR-style set-prediction head with learnable anchor boxes refined layer by layer."""

    def __init__(self, configuration, backbone, adapter, num_classes, image_size, queries=300,
                 dimension=256, heads=8, hidden=1024, encoder_layers=2, decoder_layers=6,
                 dropout=0.1, detections=100):
        super().__init__()
        self.configuration, self.image_size = configuration, image_size
        self.num_classes, self.detections = num_classes, detections
        self.backbone, self.adapter = backbone, adapter
        self.level_embedding = nn.Parameter(torch.zeros(len(backbone.scales), dimension))
        nn.init.normal_(self.level_embedding, std=0.02)
        self.encoder = nn.ModuleList(EncoderLayer(dimension, heads, hidden, dropout)
                                     for _ in range(encoder_layers))
        self.decoder = nn.ModuleList(DecoderLayer(dimension, heads, hidden, dropout)
                                     for _ in range(decoder_layers))
        self.query_position = mlp([4 * dimension // 2, dimension, dimension])
        self.class_heads = nn.ModuleList(nn.Linear(dimension, num_classes)
                                         for _ in range(decoder_layers))
        self.box_heads = nn.ModuleList(mlp([dimension, dimension, dimension, 4])
                                       for _ in range(decoder_layers))
        prior = -math.log((1 - 0.01) / 0.01)
        for class_head, box_head in zip(self.class_heads, self.box_heads):
            nn.init.constant_(class_head.bias, prior)
            nn.init.zeros_(box_head[-1].weight)
            nn.init.zeros_(box_head[-1].bias)
        generator = torch.Generator().manual_seed(0)
        references = torch.empty(queries, 4)
        references[:, :2] = torch.rand(queries, 2, generator=generator)
        references[:, 2:] = 0.07
        self.references = nn.Parameter(inverse_sigmoid(references))
        self.matcher = HungarianMatcher()
        self.weights = {"classification": 2.0, "bbox_l1": 5.0, "giou": 2.0}
        self.last_gates = None

    def _memory(self, features):
        self.backbone.cached_features = features
        try:
            levels = list(self.backbone(features).values())
        finally:
            self.backbone.cached_features = None
        tokens, positions = [], []
        for index, level in enumerate(levels):
            batch, _, height, width = level.shape
            ys = (torch.arange(height, device=level.device, dtype=torch.float32) + 0.5) / height
            xs = (torch.arange(width, device=level.device, dtype=torch.float32) + 0.5) / width
            grid = torch.stack(torch.meshgrid(xs, ys, indexing="xy"), dim=-1).reshape(-1, 2)
            position = sine_embedding(grid, level.shape[1] // 2) + self.level_embedding[index]
            tokens.append(level.flatten(2).transpose(1, 2))
            positions.append(position.unsqueeze(0).expand(batch, -1, -1))
        return torch.cat(tokens, dim=1), torch.cat(positions, dim=1)

    def _decode(self, features):
        memory, position = self._memory(self.adapter(features.float()))
        for layer in self.encoder:
            memory = layer(memory, position)
        batch = memory.shape[0]
        references = self.references.sigmoid().unsqueeze(0).expand(batch, -1, -1)
        queries = memory.new_zeros(batch, references.shape[1], memory.shape[-1])
        all_logits, all_boxes = [], []
        for layer, class_head, box_head in zip(self.decoder, self.class_heads, self.box_heads):
            query_position = self.query_position(sine_embedding(references, memory.shape[-1] // 2))
            queries = layer(queries, query_position, memory, position)
            boxes = (box_head(queries) + inverse_sigmoid(references)).sigmoid()
            all_logits.append(class_head(queries))
            all_boxes.append(boxes)
            references = boxes.detach()
        return all_logits, all_boxes

    def forward(self, features, attention, targets=None):
        all_logits, all_boxes = self._decode(features)
        if self.training:
            normalized = [{"labels": target["labels"],
                           "boxes": box_convert(target["boxes"] / self.image_size, "xyxy", "cxcywh")}
                          for target in targets]
            totals = {name: 0.0 for name in self.weights}
            for logits, boxes in zip(all_logits, all_boxes):
                matches = self.matcher(logits.detach(), boxes.detach(), normalized)
                values = detr_losses(logits, boxes, normalized, matches, self.num_classes)
                for name, value in zip(self.weights, values):
                    totals[name] = totals[name] + self.weights[name] * value
            return totals
        return self.postprocess(all_logits[-1], all_boxes[-1])

    def postprocess(self, logits, boxes):
        batch, queries, classes = logits.shape
        scores, flat = logits.sigmoid().flatten(1).topk(min(self.detections, queries * classes), dim=1)
        query_index = torch.div(flat, classes, rounding_mode="floor")
        selected = torch.gather(boxes, 1, query_index.unsqueeze(-1).expand(-1, -1, 4))
        selected = box_convert(selected, "cxcywh", "xyxy").clamp(0, 1) * self.image_size
        return [{"boxes": selected[image], "scores": scores[image], "labels": flat[image] % classes}
                for image in range(batch)]
