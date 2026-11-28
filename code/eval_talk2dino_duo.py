"""
Benchmark ORIGINAL Talk2DINO on DUO underwater object detection (zero-shot).

Pipeline (mirrors demo.py usage):
  image -> DINOText.generate_masks(...) -> per-class soft masks [1, M, H, W]
        -> normalize + threshold -> connected components -> boxes + scores
        -> COCO mAP against DUO ground truth.

Run from ~/marine/Talk2DINO with talk2dino env:
  python eval_talk2dino_duo.py --duo-root ~/marine/data/DUO --split test
"""
import argparse
import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, "src/open_vocabulary_segmentation")
from omegaconf import OmegaConf
from models import build_model  # noqa: E402

DUO_CLASSES = ["holothurian", "echinus", "scallop", "starfish"]
# Underwater-adapted textual prompts (Talk2DINO is open-vocabulary)
PROMPTS = {
    "holothurian": "sea cucumber",
    "echinus": "sea urchin",
    "scallop": "scallop",
    "starfish": "starfish",
}


def masks_to_boxes(mask01, thresh, min_area=64):
    """Threshold + connected components -> [(x, y, w, h, score)]."""
    import cv2

    binary = (mask01 >= thresh).astype(np.uint8)
    if binary.sum() == 0:
        return []
    num, labels, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
    out = []
    for i in range(1, num):
        x, y, w, h, area = stats[i]
        if area < min_area:
            continue
        score = float(mask01[labels == i].mean())
        out.append((float(x), float(y), float(w), float(h), score))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--duo-root", required=True)
    ap.add_argument("--split", default="test", choices=["train", "test"])
    ap.add_argument("--config", default="src/open_vocabulary_segmentation/configs/voc/dinotext_voc_vitb_mlp_infonce.yml")
    ap.add_argument("--sim-thresh", type=float, default=0.55)
    ap.add_argument("--min-area", type=int, default=64)
    ap.add_argument("--pamr", action="store_true", default=True)
    ap.add_argument("--no-pamr", dest="pamr", action="store_false")
    ap.add_argument("--max-images", type=int, default=0, help="0 = all")
    ap.add_argument("--out", default="duo_dets_talk2dino.json")
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval
    from torchvision.io import read_image

    ann_file = os.path.join(args.duo_root, "annotations", f"instances_{args.split}.json")
    img_dir = os.path.join(args.duo_root, "images", args.split)
    coco = COCO(ann_file)

    cfg = OmegaConf.load(args.config)
    model = build_model(cfg.model)
    model.to(device).eval()

    classnames = [PROMPTS[c] for c in DUO_CLASSES]
    text_tokens = model.build_dataset_class_tokens("sub_imagenet_template", classnames)
    text_emb = model.build_text_embedding(text_tokens)

    cats = coco.loadCats(coco.getCatIds())
    catname2id = {c["name"]: c["id"] for c in cats}
    print("DUO categories:", catname2id, flush=True)

    img_ids = sorted(coco.getImgIds())
    if args.max_images:
        img_ids = img_ids[: args.max_images]

    detections = []
    for n, img_id in enumerate(img_ids):
        info = coco.loadImgs(img_id)[0]
        path = os.path.join(img_dir, info["file_name"])
        img = read_image(path).to(device).float().unsqueeze(0)  # [1,3,H,W] 0..255, same as demo.py

        with torch.no_grad():
            mask, _ = model.generate_masks(
                img, img_metas=None, text_emb=text_emb,
                classnames=classnames, apply_pamr=args.pamr,
            )  # [1, M, H, W] soft masks
        mask = mask[0].cpu().numpy()

        for ci, cname in enumerate(DUO_CLASSES):
            m = mask[ci]
            mmin, mmax = float(m.min()), float(m.max())
            if mmax - mmin < 1e-6:
                continue
            m01 = (m - mmin) / (mmax - mmin)
            for (x, y, w, h, score) in masks_to_boxes(m01, args.sim_thresh, args.min_area):
                detections.append({
                    "image_id": int(img_id),
                    "category_id": int(catname2id[cname]),
                    "bbox": [x, y, w, h],
                    # confidence = component mean similarity scaled by raw max
                    "score": score * mmax,
                })
        if (n + 1) % 100 == 0:
            print(f"{n+1}/{len(img_ids)} images, {len(detections)} dets", flush=True)

    with open(args.out, "w") as f:
        json.dump(detections, f)
    print(f"Saved {len(detections)} detections -> {args.out}")

    if not detections:
        print("No detections; mAP=0")
        return

    coco_dt = coco.loadRes(args.out)
    ev = COCOeval(coco, coco_dt, "bbox")
    ev.params.imgIds = img_ids
    ev.evaluate()
    ev.accumulate()
    ev.summarize()

    print("\nPer-class AP@[.5:.95] / AP@.5:")
    prec = ev.eval["precision"]  # [T, R, K, A, M]
    for cname in DUO_CLASSES:
        k = ev.params.catIds.index(catname2id[cname])
        p_all = prec[:, :, k, 0, -1]; p_all = p_all[p_all > -1]
        p_50 = prec[0, :, k, 0, -1]; p_50 = p_50[p_50 > -1]
        print(f"  {cname:12s}: {p_all.mean()*100 if p_all.size else 0:6.2f} / {p_50.mean()*100 if p_50.size else 0:6.2f}")


if __name__ == "__main__":
    main()
