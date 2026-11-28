#!/usr/bin/env python3
"""COCO bbox AP / AP50 for a SAN-DINO segmentor checkpoint.

SUIM ships pixel masks only -- there are no ground-truth boxes -- so detection
metrics are derived here the same way as for this project's mask-to-box models:
ground-truth boxes come from connected components of the ground-truth class
masks, and predicted boxes from connected components of the predicted class
masks, each scored by its mean class probability.

Because SUIM's classes include large stuff-like regions (seafloor, reefs,
plants), the headline number uses the four object-like classes
(human_divers, wrecks, robots, fish); the seven-class foreground figure is
printed alongside for completeness.

Usage:
    python scripts/eval_detection_ap.py --run work_dirs/suim_gated_cross_attn_20260820_165942
"""
import argparse
import contextlib
import importlib.util
import io
import json
import sys
import types
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm

# scripts/train.py imports SummaryWriter at module level, but the inference-only
# env has no tensorboard. Stub it so the model definition can be imported.
if importlib.util.find_spec("tensorboard") is None:
    stub = types.ModuleType("torch.utils.tensorboard")

    class _SummaryWriter:
        def __init__(self, *args, **kwargs):
            pass

        def __getattr__(self, name):
            return lambda *args, **kwargs: None

    stub.SummaryWriter = _SummaryWriter
    sys.modules["torch.utils.tensorboard"] = stub

sys.path.insert(0, str(Path(__file__).parent.parent))

from datasets import SUIMDataset, SUIM_CLASSES  # noqa: E402
from train import SANDINOSegmentor, predict_tta  # noqa: E402

OBJECT_CLASSES = (1, 3, 4, 6)      # human_divers, wrecks, robots, fish
FOREGROUND_CLASSES = tuple(range(1, 8))


def components(mask, min_area, scores=None):
    """Connected components of a binary mask as (x, y, w, h, score) boxes."""
    binary = mask.astype(np.uint8)
    if binary.sum() == 0:
        return []
    count, labels, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
    boxes = []
    for index in range(1, count):
        x, y, width, height, area = stats[index]
        if area < min_area:
            continue
        score = float(scores[labels == index].mean()) if scores is not None else 1.0
        boxes.append((float(x), float(y), float(width), float(height), score))
    return boxes


def build_ground_truth(records, size, classes):
    images, annotations = [], []
    for image_id, mask in records:
        images.append({"id": image_id, "width": size, "height": size})
        for class_id in classes:
            for x, y, width, height, _ in components(mask == class_id, min_area=1):
                annotations.append({"id": len(annotations) + 1, "image_id": image_id,
                                    "category_id": class_id, "iscrowd": 0,
                                    "bbox": [x, y, width, height], "area": width * height})
    return {
        "images": images,
        "annotations": annotations,
        "categories": [{"id": class_id, "name": SUIM_CLASSES[class_id]} for class_id in classes],
    }


def coco_ap(ground_truth, detections):
    with contextlib.redirect_stdout(io.StringIO()):
        coco = COCO()
        coco.dataset = ground_truth
        coco.createIndex()
        if detections:
            predicted = coco.loadRes(detections)
        else:
            predicted = COCO()
            predicted.dataset = {**ground_truth, "annotations": []}
            predicted.createIndex()
        evaluator = COCOeval(coco, predicted, "bbox")
        evaluator.evaluate()
        evaluator.accumulate()
        evaluator.summarize()
    stats = evaluator.stats
    precision = evaluator.eval["precision"]
    per_class = {}
    for class_id in evaluator.params.catIds:
        column = evaluator.params.catIds.index(class_id)
        all_iou = precision[:, :, column, 0, -1]
        half_iou = precision[0, :, column, 0, -1]
        valid_all = all_iou[all_iou > -1]
        valid_half = half_iou[half_iou > -1]
        per_class[SUIM_CLASSES[class_id]] = {
            "AP": float(valid_all.mean() * 100) if valid_all.size else None,
            "AP50": float(valid_half.mean() * 100) if valid_half.size else None,
        }
    scale = lambda value: float(value * 100) if value >= 0 else None  # noqa: E731
    return {"AP": scale(stats[0]), "AP50": scale(stats[1]), "AP75": scale(stats[2]),
            "AP_small": scale(stats[3]), "AP_medium": scale(stats[4]), "AP_large": scale(stats[5]),
            "detections": len(detections), "per_class": per_class}


def load_model(run, device):
    checkpoint = torch.load(run / "best.pth", map_location=device)
    config = json.loads((run / "config.json").read_text())
    model = SANDINOSegmentor(
        backbone_name="dinov2_vitl14",
        fusion_type=config.get("fusion", "gated_cross_attn"),
        num_classes=len(SUIM_CLASSES),
        unfreeze_last_n=config.get("unfreeze_last_n", 0),
    )
    state = {key: value for key, value in checkpoint["model"].items() if "class_weights" not in key}
    model.load_state_dict(state)
    print(f"Checkpoint: {run.name} epoch {checkpoint.get('epoch', '?')} "
          f"val mIoU {checkpoint.get('best_miou', float('nan')):.2f}")
    return model.to(device).eval()


def collect(model, dataset, device, batch_size, thresholds, min_area, tta):
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=2)
    truth, detections = [], {threshold: [] for threshold in thresholds}
    with torch.inference_mode():
        for step, batch in enumerate(tqdm(loader, desc="Scoring", leave=False)):
            images = batch["img"].to(device)
            size = batch["gt_semantic_seg"].shape[-1]
            if tta:
                probabilities = predict_tta(model, images, (size, size))
            else:
                probabilities = model(images, return_loss=False).softmax(dim=1)
                probabilities = F.interpolate(probabilities, size=(size, size),
                                              mode="bilinear", align_corners=False)
            labels = probabilities.argmax(dim=1).cpu().numpy()
            scores = probabilities.cpu().numpy()
            for index, image_id in enumerate(range(step * batch_size + 1,
                                                   step * batch_size + 1 + len(images))):
                truth.append((image_id, batch["gt_semantic_seg"][index].numpy()))
                for class_id in FOREGROUND_CLASSES:
                    class_scores = scores[index, class_id]
                    for threshold in thresholds:
                        mask = (labels[index] == class_id) & (class_scores >= threshold)
                        for x, y, width, height, score in components(mask, min_area, class_scores):
                            detections[threshold].append({
                                "image_id": image_id, "category_id": class_id,
                                "bbox": [x, y, width, height], "score": score,
                            })
    return truth, detections


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", required=True, help="work_dirs/<run> with best.pth")
    parser.add_argument("--data-root", default="data/SUIM")
    parser.add_argument("--img-size", type=int, default=518)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--thresholds", default="0.3,0.5,0.7")
    parser.add_argument("--min-area", type=int, default=64)
    parser.add_argument("--tta", action="store_true", help="average over scales and flips")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--out", default=None)
    args = parser.parse_args()

    run = Path(args.run)
    if not (run / "best.pth").exists():
        raise SystemExit(f"No best.pth in {run}")
    thresholds = [float(value) for value in args.thresholds.split(",")]
    device = torch.device(args.device)
    dataset = SUIMDataset(args.data_root, split="test", img_size=args.img_size, augment=False)
    model = load_model(run, device)
    truth, detections = collect(model, dataset, device, args.batch_size, thresholds,
                                args.min_area, args.tta)

    results = {}
    for classes, label in ((OBJECT_CLASSES, "4 object classes"), (FOREGROUND_CLASSES, "7 foreground classes")):
        ground_truth = build_ground_truth(truth, args.img_size, classes)
        print(f"\n=== {label} ({len(ground_truth['annotations'])} ground-truth boxes, "
              f"{len(truth)} test images) ===")
        print(f"{'threshold':>9s} {'AP':>7s} {'AP50':>7s} {'AP75':>7s} {'APs':>7s} {'detections':>11s}")
        for threshold in thresholds:
            metrics = coco_ap(ground_truth, detections[threshold])
            results.setdefault(label, {})[str(threshold)] = metrics
            cell = lambda value: f"{value:7.2f}" if value is not None else "      -"  # noqa: E731
            print(f"{threshold:9.2f} {cell(metrics['AP'])} {cell(metrics['AP50'])} "
                  f"{cell(metrics['AP75'])} {cell(metrics['AP_small'])} {metrics['detections']:11d}")

    primary = results["4 object classes"]["0.5"]
    print("\nPer-class AP / AP50 (4 object classes, threshold 0.50):")
    for name, values in primary["per_class"].items():
        cell = lambda value: f"{value:6.2f}" if value is not None else "     -"  # noqa: E731
        print(f"  {name:<15}: AP {cell(values['AP'])}   AP50 {cell(values['AP50'])}")

    out = Path(args.out) if args.out else run / "detection_ap.json"
    out.write_text(json.dumps({"run": run.name, "tta": args.tta, "img_size": args.img_size,
                               "min_area": args.min_area, "thresholds": thresholds,
                               "object_classes": [SUIM_CLASSES[c] for c in OBJECT_CLASSES],
                               "results": results}, indent=2, allow_nan=False))
    print(f"\nSaved {out}")


if __name__ == "__main__":
    main()
