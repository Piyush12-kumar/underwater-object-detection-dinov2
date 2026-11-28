"""Controlled cached-feature ablations and torchvision FCOS detector variants."""
import argparse
from collections import OrderedDict
from dataclasses import asdict, dataclass
import itertools
import json
import math
from pathlib import Path

import torch
from torch import nn
import torch.nn.functional as F
from torchvision.models.detection import FCOS
from torchvision.models.detection.anchor_utils import AnchorGenerator
from torchvision.models.detection.fcos import FCOSClassificationHead, FCOSHead
from torchvision.ops import sigmoid_focal_loss

from train_uw import dice_loss
from uw_model import GatedHeadFusion


@dataclass(frozen=True)
class Experiment:
    name: str
    family: str = "mask"
    fusion: str = "none"
    adapter: bool = False
    loss: str = "bce"
    pyramid: bool = False
    text_classifier: bool = False
    balanced: bool = False
    head: str = "fcos"


def experiment_matrix():
    experiments = []
    for fusion, adapter, loss in itertools.product(
        ("none", "mean", "hard", "gated"), (False, True), ("bce", "focal")
    ):
        name = f"mask_{fusion}_{'adapter' if adapter else 'frozen'}_{loss}"
        experiments.append(Experiment(name, fusion=fusion, adapter=adapter, loss=loss))
    experiments.extend([
        Experiment("det_single_linear", family="detector"),
        Experiment("det_pyramid_linear", family="detector", pyramid=True),
        Experiment("det_pyramid_text", family="detector", pyramid=True, text_classifier=True),
        Experiment("det_pyramid_text_gated", family="detector", pyramid=True,
                   text_classifier=True, fusion="gated"),
        Experiment("det_pyramid_text_gated_balanced", family="detector", pyramid=True,
                   text_classifier=True, fusion="gated", balanced=True),
        Experiment("det_pyramid_text_gated_balanced_adapter", family="detector", pyramid=True,
                   text_classifier=True, fusion="gated", balanced=True, adapter=True),
    ])
    return experiments


def head_experiments():
    return [
        Experiment("det_fcos_adapter", family="detector", pyramid=True, adapter=True),
        Experiment("det_ssd", family="detector", pyramid=True, head="ssd"),
        Experiment("det_ssd_adapter", family="detector", pyramid=True, adapter=True, head="ssd"),
        Experiment("det_detr", family="detector", pyramid=True, head="detr"),
        Experiment("det_detr_adapter", family="detector", pyramid=True, adapter=True, head="detr"),
    ]


def isolation_experiments():
    return [
        Experiment("dinov2_linear_probe", loss="focal", head="linear"),
        Experiment("mask_conv_single", loss="focal", head="conv"),
        Experiment("mask_conv_pyramid", loss="focal", head="conv", pyramid=True),
    ]


def all_experiments():
    return experiment_matrix() + head_experiments() + isolation_experiments()


class TextAlignment(nn.Module):
    def __init__(self, text, projection):
        super().__init__()
        self.register_buffer("text_clip", text.float())
        self.psi_in = nn.Linear(text.shape[-1], 768)
        self.psi_hidden = nn.Linear(768, 768)
        for name in ("psi_in", "psi_hidden"):
            getattr(self, name).load_state_dict({
                key.split(".", 1)[1]: value
                for key, value in projection.items() if key.startswith(name + ".")
            })

    def forward(self):
        return self.psi_hidden(torch.tanh(self.psi_in(self.text_clip)))


class VisualAdapter(nn.Module):
    def __init__(self, dimension=768, bottleneck=128):
        super().__init__()
        self.layers = nn.Sequential(
            nn.LayerNorm(dimension), nn.Linear(dimension, bottleneck), nn.GELU(),
            nn.Linear(bottleneck, dimension),
        )
        nn.init.zeros_(self.layers[-1].weight)
        nn.init.zeros_(self.layers[-1].bias)
        self.strength = nn.Parameter(torch.tensor(0.1))

    def forward(self, features):
        return features + self.strength * self.layers(features)


def normalized_attention(attention):
    attention = attention.float()
    return attention / attention.sum(dim=-1, keepdim=True).clamp_min(1e-12)


def fused_prior(features, attention, text, fusion, mode):
    attention = normalized_attention(attention)
    pooled = F.normalize(torch.einsum("bnp,bpd->bnd", attention, features.float()), dim=-1)
    normalized_text = F.normalize(text.float(), dim=-1)
    if mode == "gated":
        return fusion(pooled, attention, normalized_text)
    batch_size, num_heads, _ = pooled.shape
    if mode == "hard":
        similarity = torch.einsum("bnd,md->bmn", pooled, normalized_text)
        gates = F.one_hot(similarity.argmax(dim=-1), num_heads).float()
    elif mode == "mean":
        gates = features.new_full((batch_size, text.shape[0], num_heads), 1 / num_heads).float()
    else:
        raise ValueError(f"Unsupported fusion mode: {mode}")
    return torch.einsum("bmn,bnp->bmp", gates, attention), gates


class CachedMaskModel(nn.Module):
    def __init__(self, configuration, text, projection):
        super().__init__()
        self.configuration = configuration
        self.alignment = TextAlignment(text, projection)
        self.adapter = VisualAdapter() if configuration.adapter else nn.Identity()
        self.fusion = GatedHeadFusion() if configuration.fusion == "gated" else None
        self.lam_logit = nn.Parameter(torch.tensor(1.5), requires_grad=configuration.fusion != "none")
        self.out_w = nn.Parameter(torch.tensor(10.0))
        self.out_b = nn.Parameter(torch.tensor(0.0))
        self.last_gates = None

    def forward(self, features, attention):
        with torch.autocast(features.device.type, enabled=False):
            features = self.adapter(features.float())
            text = self.alignment()
            similarity = torch.einsum(
                "bpd,md->bmp", F.normalize(features, dim=-1), F.normalize(text, dim=-1)
            )
            self.last_gates = None
            if self.configuration.fusion != "none":
                prior, gates = fused_prior(features, attention, text, self.fusion,
                                           self.configuration.fusion)
                self.last_gates = gates.detach()
                prior = prior / prior.amax(dim=-1, keepdim=True).clamp_min(1e-8)
                mixing = self.lam_logit.sigmoid()
                similarity = mixing * similarity + (1 - mixing) * prior
            grid = math.isqrt(features.shape[1])
            if grid ** 2 != features.shape[1]:
                raise ValueError("Expected a square patch grid")
            return (similarity * self.out_w + self.out_b).reshape(
                features.shape[0], text.shape[0], grid, grid
            )

    def loss(self, logits, target):
        if self.configuration.loss == "bce":
            classification = F.binary_cross_entropy_with_logits(
                logits, target, pos_weight=logits.new_tensor(3.0)
            )
        elif self.configuration.loss == "focal":
            classification = sigmoid_focal_loss(logits, target, alpha=0.75, gamma=2,
                                                reduction="mean")
        else:
            raise ValueError(self.configuration.loss)
        return {"classification": classification, "dice": dice_loss(logits, target)}


class CachedPyramid(nn.Module):
    def __init__(self, pyramid, channels=128, scales=None):
        super().__init__()
        self.out_channels = channels
        self.scales = scales or ((2, 1, 0.5, 0.25, 0.125) if pyramid else (1,))
        self.project = nn.Sequential(nn.Conv2d(768, channels, 1), nn.GroupNorm(32, channels))
        self.refine = nn.ModuleList([
            nn.Sequential(nn.Conv2d(channels, channels, 3, padding=1),
                          nn.GroupNorm(32, channels), nn.ReLU())
            for _ in self.scales
        ])
        self.cached_features = None

    def forward(self, images):
        if self.cached_features is None or len(images) != len(self.cached_features):
            raise ValueError("Missing or mismatched cached features")
        batch_size, patches, channels = self.cached_features.shape
        grid = math.isqrt(patches)
        features = self.cached_features.transpose(1, 2).reshape(batch_size, channels, grid, grid)
        features = self.project(features)
        outputs = OrderedDict()
        for index, (scale, refine) in enumerate(zip(self.scales, self.refine)):
            scaled = F.interpolate(features, size=(int(grid * scale), int(grid * scale)),
                                   mode="bilinear", align_corners=False)
            outputs[str(index)] = refine(scaled)
        return outputs


class CachedDenseMask(nn.Module):
    """Class box-mask head on frozen DINOv2 features, decoded to boxes without FCOS."""

    def __init__(self, configuration, num_classes, output_grid=64):
        super().__init__()
        self.configuration = configuration
        self.output_grid = output_grid
        self.last_gates = None
        if configuration.head == "linear":
            self.pyramid = None
            self.classifier = nn.Linear(768, num_classes)
        else:
            self.pyramid = CachedPyramid(configuration.pyramid)
            self.classifier = nn.Conv2d(self.pyramid.out_channels, num_classes, 1)
        nn.init.constant_(self.classifier.bias, -math.log(99.0))

    def forward(self, features, attention):
        features = features.float()
        batch_size, patches, _ = features.shape
        grid = math.isqrt(patches)
        if self.pyramid is None:
            return self.classifier(features).transpose(1, 2).reshape(batch_size, -1, grid, grid)
        self.pyramid.cached_features = features
        try:
            levels = self.pyramid(features)
        finally:
            self.pyramid.cached_features = None
        size = (self.output_grid, self.output_grid)
        fused = sum(F.interpolate(level, size=size, mode="bilinear", align_corners=False)
                    for level in levels.values())
        return self.classifier(fused)

    def loss(self, logits, target):
        return {
            "classification": sigmoid_focal_loss(logits, target, alpha=0.75, gamma=2, reduction="mean"),
            "dice": dice_loss(logits, target),
        }


class TextFCOSClassifier(FCOSClassificationHead):
    def __init__(self, channels, num_classes, gated):
        super().__init__(channels, 1, num_classes, num_convs=2)
        self.cls_logits = nn.Conv2d(channels, channels, 1)
        self.text_map = nn.Linear(768, channels)
        self.log_scale = nn.Parameter(torch.tensor(math.log(10.0)))
        self.class_bias = nn.Parameter(torch.full((num_classes,), -math.log(99.0)))
        self.prior_strength = nn.Parameter(torch.tensor(0.1), requires_grad=gated)
        self.context_text = None
        self.context_prior = None

    def forward(self, features):
        if self.context_text is None:
            raise ValueError("Missing text context")
        text = F.normalize(self.text_map(self.context_text), dim=-1)
        all_logits = []
        for feature in features:
            embedded = F.normalize(self.cls_logits(self.conv(feature)), dim=1)
            logits = torch.einsum("bdhw,md->bmhw", embedded, text)
            logits = logits * self.log_scale.exp().clamp(max=100) + self.class_bias[None, :, None, None]
            if self.context_prior is not None:
                prior_bias = F.interpolate(self.context_prior, size=feature.shape[-2:],
                                           mode="bilinear", align_corners=False)
                logits = logits + self.prior_strength * prior_bias
            all_logits.append(logits.flatten(2).transpose(1, 2))
        return torch.cat(all_logits, dim=1)


class CachedDetector(nn.Module):
    def __init__(self, configuration, text, projection, image_size=448):
        super().__init__()
        if image_size % 224:
            raise ValueError("Detector input size must be divisible by 224")
        self.configuration, self.image_size = configuration, image_size
        self.adapter = VisualAdapter() if configuration.adapter else nn.Identity()
        self.alignment = TextAlignment(text, projection) if configuration.text_classifier else None
        self.fusion = GatedHeadFusion() if configuration.fusion == "gated" else None
        backbone = CachedPyramid(configuration.pyramid)
        strides = (7, 14, 28, 56, 112) if configuration.pyramid else (14,)
        anchors = AnchorGenerator(tuple((stride,) for stride in strides),
                                  tuple((1.0,) for _ in strides))
        head = FCOSHead(backbone.out_channels, 1, len(text), num_convs=2)
        if configuration.text_classifier:
            head.classification_head = TextFCOSClassifier(
                backbone.out_channels, len(text), self.fusion is not None
            )
        self.detector = FCOS(
            backbone, len(text), min_size=image_size, max_size=image_size,
            image_mean=[0, 0, 0], image_std=[1, 1, 1], anchor_generator=anchors,
            head=head, score_thresh=0.05, nms_thresh=0.6, detections_per_img=100,
            topk_candidates=1000, size_divisible=32,
        )
        self.last_gates = None

    def forward(self, features, attention, targets=None):
        features = self.adapter(features.float())
        self.detector.backbone.cached_features = features
        classifier = self.detector.head.classification_head
        self.last_gates = None
        if self.alignment is not None:
            text = self.alignment()
            classifier.context_text = text
            classifier.context_prior = None
            if self.fusion is not None:
                with torch.autocast(features.device.type, enabled=False):
                    prior, gates = fused_prior(features.float(), attention, text.float(),
                                               self.fusion, "gated")
                self.last_gates = gates.detach()
                grid = math.isqrt(features.shape[1])
                classifier.context_prior = (prior * features.shape[1]).clamp_min(1e-6).log().clamp(-4, 4)
                classifier.context_prior = classifier.context_prior.reshape(len(features), len(text), grid, grid)
        images = [features.new_zeros(3, self.image_size, self.image_size) for _ in features]
        try:
            return self.detector(images, targets)
        finally:
            self.detector.backbone.cached_features = None
            if self.alignment is not None:
                classifier.context_text = None
                classifier.context_prior = None


def build_experiment(configuration, cache):
    cache = Path(cache)
    text = torch.load(cache / "text.pt", map_location="cpu")
    projection = torch.load(cache / "projection.pt", map_location="cpu")
    if configuration.family == "mask":
        if configuration.head in ("linear", "conv"):
            return CachedDenseMask(configuration, len(text))
        return CachedMaskModel(configuration, text, projection)
    metadata = json.loads((cache / "manifest.json").read_text())
    image_size = metadata["image_size"]
    adapter = VisualAdapter() if configuration.adapter else nn.Identity()
    if configuration.head == "ssd":
        from uw_heads import CachedSSD
        return CachedSSD(configuration, CachedPyramid(True), adapter, len(text), image_size)
    if configuration.head == "detr":
        from uw_heads import CachedDETR
        # DETR attends over every token, so the upsampled 64x64 level is skipped.
        backbone = CachedPyramid(True, channels=256, scales=(1, 0.5, 0.25, 0.125))
        return CachedDETR(configuration, backbone, adapter, len(text), image_size)
    return CachedDetector(configuration, text, projection, image_size)


def smoke_test(cache, device):
    from uw_cache import CachedDUO, collate_cached
    torch.set_num_threads(4)
    dataset = CachedDUO(cache, "train")
    batch = collate_cached([dataset[0], dataset[1]])
    features = batch["features"].to(device).float()
    attention = batch["attention"].to(device).float()
    target_masks = batch["mask"].to(device)
    targets = [{key: value.to(device) for key, value in target.items()} for target in batch["targets"]]
    for configuration in experiment_matrix():
        torch.manual_seed(42)
        model = build_experiment(configuration, cache).to(device).train()
        optimizer = torch.optim.AdamW([parameter for parameter in model.parameters()
                                      if parameter.requires_grad], lr=1e-4)
        if configuration.family == "mask":
            logits = model(features, attention)
            losses = model.loss(logits, target_masks)
        else:
            losses = model(features, attention, targets)
        total = sum(losses.values())
        if not torch.isfinite(total):
            raise FloatingPointError(f"Non-finite loss for {configuration.name}")
        total.backward()
        gradients = [parameter.grad for parameter in model.parameters() if parameter.grad is not None]
        if not gradients or not all(torch.isfinite(gradient).all() for gradient in gradients):
            raise FloatingPointError(f"Invalid gradients for {configuration.name}")
        optimizer.step()
        if model.last_gates is not None:
            torch.testing.assert_close(model.last_gates.sum(-1), torch.ones_like(model.last_gates[..., 0]))
        model.eval()
        with torch.inference_mode():
            predictions = model(features, attention)
        if configuration.family == "detector":
            if len(predictions) != len(features):
                raise AssertionError("Incorrect prediction batch size")
            for prediction in predictions:
                if not torch.isfinite(prediction["boxes"]).all():
                    raise FloatingPointError("Non-finite decoded boxes")
                if (prediction["boxes"] < 0).any() or (prediction["boxes"] > model.image_size).any():
                    raise AssertionError("Decoded boxes outside image bounds")
        print("MODEL_SMOKE_OK", configuration.name, f"loss={total.item():.4f}", flush=True)
    print("ALL_VARIANTS_SMOKE_OK", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke-cache")
    parser.add_argument("--device", default="cpu")
    arguments = parser.parse_args()
    if arguments.smoke_cache:
        smoke_test(arguments.smoke_cache, arguments.device)
    else:
        print(json.dumps([asdict(configuration) for configuration in experiment_matrix()], indent=2))