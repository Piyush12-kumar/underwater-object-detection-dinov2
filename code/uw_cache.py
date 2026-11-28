"""Versioned frozen-feature cache and shared DUO splits for controlled experiments."""
import argparse
from collections import defaultdict
import hashlib
import json
import math
import os
from pathlib import Path
import random
import shutil
import time

import numpy as np
from PIL import Image
import torch
from torch.utils.data import DataLoader, Dataset

from train_uw import DUO_CLASSES, MEAN, PROMPTS, STD


def write_json(path, value):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w") as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
    temporary.replace(path)


def file_digest(path):
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def split_ids(image_ids, val_fraction=0.1, seed=42):
    shuffled = sorted(image_ids)
    random.Random(seed).shuffle(shuffled)
    count = max(1, int(len(shuffled) * val_fraction))
    if count >= len(shuffled):
        raise ValueError("At least two training images are required")
    return shuffled[count:], shuffled[:count]


def box_targets(annotations, category_indices, width, height, image_size, flipped=False):
    boxes, labels = [], []
    for annotation in annotations:
        if annotation.get("iscrowd", 0) or annotation.get("ignore", 0):
            continue
        left, top, box_width, box_height = annotation["bbox"]
        right, bottom = left + box_width, top + box_height
        left, right = np.clip([left, right], 0, width) * image_size / width
        top, bottom = np.clip([top, bottom], 0, height) * image_size / height
        if right <= left or bottom <= top:
            continue
        if flipped:
            left, right = image_size - right, image_size - left
        boxes.append([left, top, right, bottom])
        labels.append(category_indices[annotation["category_id"]])
    return {
        "boxes": torch.tensor(boxes, dtype=torch.float32).reshape(-1, 4),
        "labels": torch.tensor(labels, dtype=torch.int64),
    }


def box_masks(target, grid, image_size, num_classes=4):
    masks = torch.zeros(num_classes, grid, grid)
    for box, label in zip(target["boxes"], target["labels"]):
        scaled = box * grid / image_size
        left, top = max(0, int(scaled[0])), max(0, int(scaled[1]))
        right = min(grid, max(left + 1, math.ceil(float(scaled[2]))))
        bottom = min(grid, max(top + 1, math.ceil(float(scaled[3]))))
        masks[int(label), top:bottom, left:right] = 1
    return masks


class CacheImages(Dataset):
    def __init__(self, records, directory, image_size, views, start=0):
        self.records, self.directory = records, Path(directory)
        self.image_size, self.views, self.start = image_size, views, start
        self.mean = torch.tensor(MEAN).view(3, 1, 1)
        self.std = torch.tensor(STD).view(3, 1, 1)

    def __len__(self):
        return len(self.records) * self.views - self.start

    def __getitem__(self, index):
        flat_index = self.start + index
        row, view = divmod(flat_index, self.views)
        record = self.records[row]
        with Image.open(self.directory / record["file_name"]) as image:
            image = image.convert("RGB").resize(
                (self.image_size, self.image_size), Image.Resampling.BICUBIC
            )
            if view:
                image = image.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
            pixels = torch.from_numpy(np.array(image)).permute(2, 0, 1).float() / 255
        return flat_index, (pixels - self.mean) / self.std


def prepare_cache(args):
    from uw_model import UWTalk2DINO
    import uw_model

    root, duo_root = Path(args.cache), Path(args.duo_root)
    if args.image_size % 224:
        raise ValueError("Use an image size divisible by 224 for exact detector pyramid strides")
    if not Path(args.weights).is_file():
        raise FileNotFoundError(args.weights)
    root.mkdir(parents=True, exist_ok=True)
    source = {}
    datasets = {}
    for split in ("train", "test"):
        annotation_file = duo_root / "annotations" / f"instances_{split}.json"
        source[split] = file_digest(annotation_file)
        with annotation_file.open() as stream:
            datasets[split] = json.load(stream)
    records = {
        split: sorted(data["images"], key=lambda record: record["id"])
        for split, data in datasets.items()
    }
    if args.limit:
        records["train"] = records["train"][:args.limit]
        records["test"] = records["test"][:min(args.limit, 8)]
    train_ids, val_ids = split_ids([record["id"] for record in records["train"]])
    metadata = {
        "version": 1, "image_size": args.image_size, "grid": args.image_size // 14,
        "backbone": "dinov2_vitb14_reg", "feature_dim": 768, "heads": 12,
        "views": {"train": 2, "test": 1}, "records": records,
        "train_ids": train_ids, "val_ids": val_ids,
        "test_ids": [record["id"] for record in records["test"]],
        "categories": datasets["train"]["categories"],
        "annotation_sha256": source, "projection_sha256": file_digest(args.weights),
        "model_sha256": file_digest(uw_model.__file__), "seed": 42,
        "extraction_dtype": "float16_autocast", "storage_dtype": "float16",
    }
    manifest = root / "manifest.json"
    if manifest.exists():
        with manifest.open() as stream:
            if json.load(stream) != metadata:
                raise ValueError("Cache configuration changed; choose a new cache directory")
    else:
        write_json(manifest, metadata)
    for split in ("train", "test"):
        shutil.copy2(duo_root / "annotations" / f"instances_{split}.json",
                     root / f"instances_{split}.json")
    if (root / "COMPLETE.json").exists():
        print("CACHE_ALREADY_COMPLETE", flush=True)
        return
    lock = root / ".extract.lock"
    descriptor = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
    os.close(descriptor)
    try:
        torch.set_num_threads(4)
        torch.manual_seed(42)
        torch.cuda.set_per_process_memory_fraction(args.memory_fraction)
        model = UWTalk2DINO(talk2dino_weights=args.weights).cuda().eval()
        torch.save(model.encode_text(PROMPTS).cpu(), root / "text.pt")
        torch.save({name: parameter.cpu() for name, parameter in model.state_dict().items()
                    if name.startswith(("psi_in.", "psi_hidden."))}, root / "projection.pt")
        progress_file = root / "progress.json"
        progress = json.loads(progress_file.read_text()) if progress_file.exists() else {}
        for split in ("train", "test"):
            views = metadata["views"][split]
            total = len(records[split]) * views
            start = progress.get(split, 0)
            arrays = {}
            for name, shape in {
                "features": (total, metadata["grid"] ** 2, 768),
                "attention": (total, 12, metadata["grid"] ** 2),
            }.items():
                path = root / f"{split}_{name}.npy"
                arrays[name] = np.lib.format.open_memmap(
                    path, mode="r+" if path.exists() else "w+", dtype=np.float16, shape=shape
                )
                if arrays[name].shape != shape:
                    raise ValueError(f"Invalid cache shape: {path}")
            dataset = CacheImages(records[split], duo_root / "images" / split,
                                  args.image_size, views, start)
            loader = DataLoader(dataset, batch_size=args.batch_size, num_workers=2,
                                pin_memory=True, shuffle=False)
            started = time.monotonic()
            for step, (indices, images) in enumerate(loader):
                with torch.inference_mode(), torch.autocast("cuda", dtype=torch.float16):
                    features, attention = model.forward_features(images.cuda(non_blocking=True))
                if not torch.isfinite(features).all() or not torch.isfinite(attention).all():
                    raise FloatingPointError("Non-finite frozen backbone outputs")
                torch.testing.assert_close(attention.sum(-1), torch.ones_like(attention[..., 0]))
                arrays["features"][indices.numpy()] = features.cpu().numpy().astype(np.float16)
                arrays["attention"][indices.numpy()] = attention.cpu().numpy().astype(np.float16)
                progress[split] = int(indices[-1]) + 1
                if step % 50 == 0 or progress[split] == total:
                    for array in arrays.values():
                        array.flush()
                    write_json(progress_file, progress)
                    print(f"CACHE {split} {progress[split]}/{total} "
                          f"elapsed={time.monotonic() - started:.1f}s", flush=True)
        write_json(root / "COMPLETE.json", {"train_views": progress["train"],
                                           "test_views": progress["test"]})
        print("CACHE_COMPLETE", flush=True)
    finally:
        lock.unlink(missing_ok=True)


class CachedDUO(Dataset):
    def __init__(self, cache, split, augment=False):
        self.root = Path(cache)
        if not (self.root / "COMPLETE.json").exists():
            raise ValueError("Feature cache is incomplete")
        self.meta = json.loads((self.root / "manifest.json").read_text())
        self.source = "test" if split == "test" else "train"
        self.ids = self.meta[f"{split}_ids"]
        self.records = {record["id"]: record for record in self.meta["records"][self.source]}
        self.rows = {record["id"]: row for row, record in enumerate(self.meta["records"][self.source])}
        self.augment = augment and split == "train"
        self.category_indices = {category["id"]: DUO_CLASSES.index(category["name"])
                                 for category in self.meta["categories"]}
        self.annotations = defaultdict(list)
        with (self.root / f"instances_{self.source}.json").open() as stream:
            for annotation in json.load(stream)["annotations"]:
                self.annotations[annotation["image_id"]].append(annotation)
        self.features = np.load(self.root / f"{self.source}_features.npy", mmap_mode="r")
        self.attention = np.load(self.root / f"{self.source}_attention.npy", mmap_mode="r")

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, index):
        image_id = self.ids[index]
        record = self.records[image_id]
        view = int(self.augment and random.random() < 0.5)
        row = self.rows[image_id] * self.meta["views"][self.source] + view
        target = box_targets(self.annotations[image_id], self.category_indices,
                             record["width"], record["height"], self.meta["image_size"], bool(view))
        return {
            "features": torch.from_numpy(np.array(self.features[row], copy=True)),
            "attention": torch.from_numpy(np.array(self.attention[row], copy=True)),
            "mask": box_masks(target, self.meta["grid"], self.meta["image_size"]),
            "target": target, "image_id": image_id,
            "original_size": (record["height"], record["width"]),
        }

    def sampling_weights(self):
        present = [set(self.category_indices[annotation["category_id"]]
                       for annotation in self.annotations[image_id]
                       if not annotation.get("iscrowd", 0)) for image_id in self.ids]
        frequencies = [sum(category in labels for labels in present) / len(present)
                       for category in range(len(DUO_CLASSES))]
        factors = [min(5.0, max(1.0, math.sqrt(0.25 / max(frequency, 1e-6))))
                   for frequency in frequencies]
        return [max((factors[label] for label in labels), default=1.0) for labels in present]


def collate_cached(samples):
    return {
        "features": torch.stack([sample["features"] for sample in samples]),
        "attention": torch.stack([sample["attention"] for sample in samples]),
        "mask": torch.stack([sample["mask"] for sample in samples]),
        "targets": [sample["target"] for sample in samples],
        "image_ids": [sample["image_id"] for sample in samples],
        "original_sizes": [sample["original_size"] for sample in samples],
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache", required=True)
    parser.add_argument("--duo-root", required=True)
    parser.add_argument("--weights", required=True)
    parser.add_argument("--image-size", type=int, default=448)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--memory-fraction", type=float, default=0.22)
    parser.add_argument("--limit", type=int, default=0)
    prepare_cache(parser.parse_args())