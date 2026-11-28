"""Train one cached-feature experiment, selecting checkpoints using validation bbox AP."""
import argparse
import contextlib
from dataclasses import asdict
import io
import json
import math
import os
from pathlib import Path
import random
import time

import cv2
import numpy as np
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, WeightedRandomSampler

from eval_uw_duo import masks_to_boxes
from train_uw import DUO_CLASSES
from uw_cache import CachedDUO, box_masks, collate_cached, file_digest, write_json
from uw_experiments import all_experiments, build_experiment


def atomic_checkpoint(path, state):
    temporary = Path(path).with_suffix(".tmp")
    torch.save(state, temporary)
    temporary.replace(path)


def coco_metrics(annotation_file, image_ids, detections):
    with contextlib.redirect_stdout(io.StringIO()):
        ground_truth = COCO(str(annotation_file)) if isinstance(annotation_file, (str, Path)) else annotation_file
        if detections:
            predicted = ground_truth.loadRes(detections)
        else:
            predicted = COCO()
            predicted.dataset = {
                "images": ground_truth.dataset["images"],
                "categories": ground_truth.dataset["categories"], "annotations": [],
            }
            predicted.createIndex()
        evaluator = COCOeval(ground_truth, predicted, "bbox")
        evaluator.params.imgIds = list(image_ids)
        evaluator.evaluate()
        evaluator.accumulate()
        evaluator.summarize()
    metrics = {
        name: float(value * 100) if value >= 0 else None
        for name, value in zip(
            ("AP", "AP50", "AP75", "AP_small", "AP_medium", "AP_large",
             "AR1", "AR10", "AR100", "AR_small", "AR_medium", "AR_large"),
            evaluator.stats,
        )
    }
    precision = evaluator.eval["precision"]
    per_class = {}
    for category in ground_truth.loadCats(evaluator.params.catIds):
        category_index = evaluator.params.catIds.index(category["id"])
        all_precision = precision[:, :, category_index, 0, -1]
        half_precision = precision[0, :, category_index, 0, -1]
        valid_all, valid_half = all_precision[all_precision > -1], half_precision[half_precision > -1]
        per_class[category["name"]] = {
            "AP": float(valid_all.mean() * 100) if valid_all.size else None,
            "AP50": float(valid_half.mean() * 100) if valid_half.size else None,
        }
    metrics.update(per_class=per_class, images=len(image_ids), detections=len(detections),
                   metric_scale="0-100", max_detections_per_category=100)
    return metrics


def detector_records(predictions, image_ids, original_sizes, image_size, category_ids):
    records = []
    for prediction, image_id, (height, width) in zip(predictions, image_ids, original_sizes):
        boxes = prediction["boxes"].detach().float().cpu().clone()
        boxes[:, (0, 2)] *= width / image_size
        boxes[:, (1, 3)] *= height / image_size
        boxes[:, 2:] -= boxes[:, :2]
        for box, score, label in zip(boxes.tolist(), prediction["scores"].detach().cpu().tolist(),
                                      prediction["labels"].detach().cpu().tolist()):
            if not all(math.isfinite(value) for value in box + [score]):
                raise FloatingPointError("Non-finite detection output")
            if box[2] <= 0 or box[3] <= 0:
                continue
            records.append({"image_id": int(image_id), "category_id": int(category_ids[label]),
                            "bbox": box, "score": float(score)})
    return records


def evaluate(model, dataset, batch_size, device, thresholds=(0.5,), max_batches=0):
    model.eval()
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=0,
                        collate_fn=collate_cached, pin_memory=device.type == "cuda")
    category_ids = [next(category["id"] for category in dataset.meta["categories"]
                         if category["name"] == name) for name in DUO_CLASSES]
    is_mask = model.configuration.family == "mask"
    records = {str(threshold): [] for threshold in thresholds} if is_mask else {"detector": []}
    image_ids = []
    with torch.inference_mode():
        for step, batch in enumerate(loader):
            if max_batches and step >= max_batches:
                break
            features = batch["features"].to(device, non_blocking=True).float()
            attention = batch["attention"].to(device, non_blocking=True).float()
            predictions = model(features, attention)
            image_ids.extend(batch["image_ids"])
            if is_mask:
                probabilities = predictions.sigmoid().cpu()
                for probability, image_id, original_size in zip(
                    probabilities, batch["image_ids"], batch["original_sizes"]
                ):
                    resized = F.interpolate(probability.unsqueeze(0), size=original_size,
                                            mode="bilinear", align_corners=False)[0].numpy()
                    for threshold in thresholds:
                        for category_index, category_id in enumerate(category_ids):
                            boxes = masks_to_boxes(resized[category_index], threshold, min_area=64)
                            boxes = sorted(boxes, key=lambda item: item[-1], reverse=True)[:100]
                            for left, top, width, height, score in boxes:
                                records[str(threshold)].append({
                                    "image_id": int(image_id), "category_id": int(category_id),
                                    "bbox": [left, top, width, height], "score": score,
                                })
            else:
                records["detector"].extend(detector_records(
                    predictions, batch["image_ids"], batch["original_sizes"],
                    dataset.meta["image_size"], category_ids,
                ))
    annotation_file = dataset.root / f"instances_{dataset.source}.json"
    if not hasattr(dataset, "coco_ground_truth"):
        with contextlib.redirect_stdout(io.StringIO()):
            dataset.coco_ground_truth = COCO(str(annotation_file))
    metrics = {key: coco_metrics(dataset.coco_ground_truth, image_ids, detections)
               for key, detections in records.items()}
    return metrics, records


def train(args):
    torch.set_num_threads(args.cpu_threads)
    cv2.setNumThreads(1)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device(args.device)
    if device.type == "cuda":
        torch.cuda.set_per_process_memory_fraction(args.memory_fraction)
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    configurations = {configuration.name: configuration for configuration in all_experiments()}
    configuration = configurations[args.experiment]
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    if (output / "result.json").exists():
        print("RESULT_ALREADY_EXISTS", output, flush=True)
        return
    signature = {
        "experiment": asdict(configuration), "seed": args.seed, "epochs": args.epochs,
        "batch_size": args.batch_size, "learning_rate": args.lr,
        "weight_decay": args.weight_decay, "grad_clip": args.grad_clip,
        "projection_lr_multiplier": 0.1, "warmup_steps": 100,
        "cache_manifest_sha256": file_digest(Path(args.cache) / "manifest.json"),
        "selection_metric": "validation_AP50_95", "test_used_for_selection": False,
        "mask_thresholds": [0.35, 0.5, 0.65], "validation_every": args.eval_every,
        "max_train_batches": args.max_train_batches, "max_eval_batches": args.max_eval_batches,
        "torch_version": torch.__version__,
    }
    config_file = output / "config.json"
    if config_file.exists() and json.loads(config_file.read_text()) != signature:
        raise ValueError("Run configuration mismatch; choose a new output directory")
    write_json(config_file, signature)
    training = CachedDUO(args.cache, "train", augment=True)
    validation = CachedDUO(args.cache, "val")
    if set(training.ids) & set(validation.ids):
        raise AssertionError("Train/validation overlap")
    model = build_experiment(configuration, args.cache).to(device)
    parameters = [parameter for parameter in model.parameters() if parameter.requires_grad]
    projection_parameters = [parameter for name, parameter in model.named_parameters()
                             if parameter.requires_grad and name.startswith("alignment.")]
    projection_ids = {id(parameter) for parameter in projection_parameters}
    other_parameters = [parameter for parameter in parameters if id(parameter) not in projection_ids]
    groups = [{"params": other_parameters, "lr": args.lr}]
    if projection_parameters:
        groups.append({"params": projection_parameters, "lr": args.lr * 0.1})
    optimizer = torch.optim.AdamW(groups, weight_decay=args.weight_decay)
    steps_per_epoch = math.ceil(len(training) / args.batch_size)
    if args.max_train_batches:
        steps_per_epoch = min(steps_per_epoch, args.max_train_batches)
    total_steps = args.epochs * steps_per_epoch
    warmup_steps = min(100, max(1, total_steps // 5))

    def learning_rate_factor(step):
        if step < warmup_steps:
            return 0.05 + 0.95 * step / warmup_steps
        progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return 0.05 + 0.95 * (1 + math.cos(math.pi * progress)) / 2

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, learning_rate_factor)
    start_epoch, best_ap, best_epoch = 0, -1.0, 0
    selected_threshold = "0.5" if configuration.family == "mask" else "detector"
    latest = output / "latest.pth"
    if latest.exists():
        checkpoint = torch.load(latest, map_location=device)
        if checkpoint["signature"] != signature:
            raise ValueError("Checkpoint configuration mismatch")
        model.load_state_dict(checkpoint["model"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        scheduler.load_state_dict(checkpoint["scheduler"])
        start_epoch, best_ap = checkpoint["epoch"], checkpoint["best_ap"]
        best_epoch, selected_threshold = checkpoint["best_epoch"], checkpoint["threshold"]
        torch.set_rng_state(checkpoint["torch_rng"].cpu())
        random.setstate(checkpoint["python_rng"])
        np.random.set_state(checkpoint["numpy_rng"])
        if device.type == "cuda":
            torch.cuda.set_rng_state_all([state.cpu() for state in checkpoint["cuda_rng"]])
        print("RESUMED", configuration.name, "epoch", start_epoch, flush=True)
    sampler = (WeightedRandomSampler(training.sampling_weights(), len(training), replacement=True)
               if configuration.balanced else None)
    loader = DataLoader(training, batch_size=args.batch_size, shuffle=sampler is None,
                        sampler=sampler, num_workers=args.workers, pin_memory=device.type == "cuda",
                        collate_fn=collate_cached, drop_last=False)
    run_start = time.monotonic()
    write_json(output / "status.json", {"state": "running", "pid": os.getpid(),
                                       "experiment": configuration.name, "epoch": start_epoch})
    print("TRAIN_START", json.dumps({"name": configuration.name,
                                     "train_images": len(training), "val_images": len(validation),
                                     "parameters": sum(parameter.numel() for parameter in parameters),
                                     "device": str(device)}), flush=True)
    for epoch in range(start_epoch, args.epochs):
        model.train()
        epoch_start, running_loss, examples = time.monotonic(), 0.0, 0
        component_totals = {}
        for step, batch in enumerate(loader):
            if args.max_train_batches and step >= args.max_train_batches:
                break
            features = batch["features"].to(device, non_blocking=True).float()
            attention = batch["attention"].to(device, non_blocking=True).float()
            if configuration.family == "mask":
                logits = model(features, attention)
                masks = batch["mask"]
                if masks.shape[-1] != logits.shape[-1]:
                    masks = torch.stack([box_masks(target, logits.shape[-1], training.meta["image_size"])
                                         for target in batch["targets"]])
                losses = model.loss(logits, masks.to(device, non_blocking=True))
            else:
                targets = [{key: value.to(device, non_blocking=True) for key, value in target.items()}
                           for target in batch["targets"]]
                losses = model(features, attention, targets)
            loss = sum(losses.values())
            if not torch.isfinite(loss):
                raise FloatingPointError(f"Non-finite loss at epoch {epoch + 1}, batch {step}")
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(parameters, args.grad_clip, error_if_nonfinite=True)
            optimizer.step()
            scheduler.step()
            count = len(features)
            running_loss += loss.item() * count
            examples += count
            for name, value in losses.items():
                component_totals[name] = component_totals.get(name, 0.0) + value.item() * count
            if step % 100 == 0:
                print(f"BATCH {configuration.name} epoch={epoch + 1}/{args.epochs} "
                      f"batch={step}/{len(loader)} loss={loss.item():.5f}", flush=True)
        history = {"epoch": epoch + 1, "loss": running_loss / max(1, examples),
                   "loss_components": {name: value / max(1, examples) for name, value in component_totals.items()},
                   "train_seconds": time.monotonic() - epoch_start,
                   "learning_rate": optimizer.param_groups[0]["lr"]}
        if model.last_gates is not None:
            gates = model.last_gates
            gate_error = (gates.sum(-1) - 1).abs().max().item()
            if gate_error > 1e-4:
                raise AssertionError(f"Gate normalization failed: {gate_error}")
            history["gate_sum_error"] = gate_error
            history["gate_entropy"] = float(-(gates * gates.clamp_min(1e-12).log()).sum(-1).mean())
        if (epoch + 1) % args.eval_every == 0 or epoch + 1 == args.epochs:
            validation_metrics, _ = evaluate(model, validation, args.batch_size, device,
                                             thresholds=(0.35, 0.5, 0.65),
                                             max_batches=args.max_eval_batches)
            winner = max(validation_metrics, key=lambda key: validation_metrics[key]["AP"]
                         if validation_metrics[key]["AP"] is not None else -1)
            current_ap = validation_metrics[winner]["AP"]
            history["validation"] = validation_metrics
            if current_ap is not None and current_ap > best_ap:
                best_ap, best_epoch, selected_threshold = current_ap, epoch + 1, winner
                atomic_checkpoint(output / "best.pth", {
                    "model": model.state_dict(), "signature": signature, "epoch": best_epoch,
                    "threshold": selected_threshold, "validation": validation_metrics[winner],
                })
            print("VALIDATION", configuration.name, json.dumps(validation_metrics), flush=True)
        checkpoint = {
            "model": model.state_dict(), "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(), "signature": signature,
            "epoch": epoch + 1, "best_ap": best_ap, "best_epoch": best_epoch,
            "threshold": selected_threshold, "torch_rng": torch.get_rng_state(),
            "python_rng": random.getstate(), "numpy_rng": np.random.get_state(),
            "cuda_rng": torch.cuda.get_rng_state_all() if device.type == "cuda" else [],
        }
        atomic_checkpoint(latest, checkpoint)
        with (output / "history.jsonl").open("a") as stream:
            stream.write(json.dumps(history, allow_nan=False) + "\n")
        write_json(output / "status.json", {"state": "running", "pid": os.getpid(),
                                           "experiment": configuration.name, "epoch": epoch + 1,
                                           "epochs": args.epochs, "best_validation_AP": best_ap})
        print("EPOCH_DONE", configuration.name, json.dumps(history), flush=True)
    best = torch.load(output / "best.pth", map_location=device)
    model.load_state_dict(best["model"])
    result = {"configuration": signature, "best_epoch": best["epoch"],
              "threshold": best["threshold"], "validation": best["validation"],
              "trainable_parameters": sum(parameter.numel() for parameter in parameters),
              "elapsed_seconds": time.monotonic() - run_start}
    if args.evaluate_test:
        test = CachedDUO(args.cache, "test")
        thresholds = (float(best["threshold"]),) if configuration.family == "mask" else (0.5,)
        metrics, predictions = evaluate(model, test, args.batch_size, device,
                                         thresholds=thresholds, max_batches=args.max_eval_batches)
        result["test"] = metrics[best["threshold"]]
        write_json(output / "test_predictions.json", predictions[best["threshold"]])
    write_json(output / "result.json", result)
    write_json(output / "status.json", {"state": "completed", "experiment": configuration.name,
                                       "epochs": args.epochs, "best_validation_AP": best_ap})
    print("EXPERIMENT_COMPLETE", configuration.name, json.dumps(result), flush=True)


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache", required=True)
    parser.add_argument("--experiment", required=True,
                        choices=[configuration.name for configuration in all_experiments()])
    parser.add_argument("--output", required=True)
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--cpu-threads", type=int, default=4)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--memory-fraction", type=float, default=0.18)
    parser.add_argument("--eval-every", type=int, default=2)
    parser.add_argument("--evaluate-test", action="store_true")
    parser.add_argument("--max-train-batches", type=int, default=0)
    parser.add_argument("--max-eval-batches", type=int, default=0)
    arguments = parser.parse_args()
    if arguments.epochs < 1 or arguments.eval_every < 1 or arguments.batch_size < 1:
        parser.error("Epochs, eval-every, and batch-size must be positive")
    return arguments


if __name__ == "__main__":
    arguments = parse_args()
    try:
        train(arguments)
    except Exception as error:
        Path(arguments.output).mkdir(parents=True, exist_ok=True)
        write_json(Path(arguments.output) / "status.json", {
            "state": "failed", "error": repr(error), "pid": os.getpid(),
        })
        raise