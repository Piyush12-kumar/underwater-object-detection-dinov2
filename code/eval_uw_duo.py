"""
Evaluate UW-Talk2DINO on DUO test split with the SAME detection protocol as the
baseline eval (threshold -> connected components -> boxes -> COCO mAP).

  python eval_uw_duo.py --duo-root ~/marine/data/DUO --weights work_dirs/uw_talk2dino/best.pth
"""
import argparse
import json
import os

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from uw_model import UWTalk2DINO

DUO_CLASSES = ["holothurian", "echinus", "scallop", "starfish"]
PROMPTS = ["sea cucumber", "sea urchin", "scallop", "starfish"]
MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)


def masks_to_boxes(prob, thresh, min_area=64):
    import cv2
    binary = (prob >= thresh).astype(np.uint8)
    if binary.sum() == 0:
        return []
    num, labels, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
    out = []
    for i in range(1, num):
        x, y, w, h, area = stats[i]
        if area < min_area:
            continue
        out.append((float(x), float(y), float(w), float(h), float(prob[labels == i].mean())))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--duo-root", required=True)
    ap.add_argument("--split", default="test")
    ap.add_argument("--weights", default="work_dirs/uw_talk2dino/best.pth")
    ap.add_argument("--img-size", type=int, default=518)
    ap.add_argument("--thresh", type=float, default=0.5)
    ap.add_argument("--min-area", type=int, default=64)
    ap.add_argument("--max-images", type=int, default=0)
    ap.add_argument("--out", default="duo_dets_uw.json")
    args = ap.parse_args()

    device = "cuda"
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval

    coco = COCO(os.path.join(args.duo_root, "annotations", f"instances_{args.split}.json"))
    img_dir = os.path.join(args.duo_root, "images", args.split)
    cats = coco.loadCats(coco.getCatIds())
    catname2id = {c["name"]: c["id"] for c in cats}

    model = UWTalk2DINO().to(device)
    sd = torch.load(args.weights, map_location="cpu")
    missing, unexpected = model.load_state_dict(sd, strict=False)
    print(f"loaded {args.weights}; missing(frozen)={len(missing)} unexpected={len(unexpected)}")
    model.eval()
    text_clip = model.encode_text(PROMPTS, device=device)

    mean_t = torch.tensor(MEAN).view(3, 1, 1)
    std_t = torch.tensor(STD).view(3, 1, 1)

    img_ids = sorted(coco.getImgIds())
    if args.max_images:
        img_ids = img_ids[: args.max_images]

    dets = []
    for n, img_id in enumerate(img_ids):
        info = coco.loadImgs(img_id)[0]
        img = Image.open(os.path.join(img_dir, info["file_name"])).convert("RGB")
        W0, H0 = img.size
        x = torch.from_numpy(
            np.array(img.resize((args.img_size, args.img_size), Image.BICUBIC))
        ).float().permute(2, 0, 1) / 255.0
        x = ((x - mean_t) / std_t).unsqueeze(0).to(device)

        with torch.no_grad():
            logits, _ = model.similarity_maps(x, text_clip)   # [1, M, h, w]
            prob = torch.sigmoid(logits)
            prob = F.interpolate(prob, size=(H0, W0), mode="bilinear", align_corners=False)[0]
        prob = prob.cpu().numpy()

        for ci, cname in enumerate(DUO_CLASSES):
            for (bx, by, bw, bh, score) in masks_to_boxes(prob[ci], args.thresh, args.min_area):
                dets.append({
                    "image_id": int(img_id),
                    "category_id": int(catname2id[cname]),
                    "bbox": [bx, by, bw, bh],
                    "score": score,
                })
        if (n + 1) % 100 == 0:
            print(f"{n+1}/{len(img_ids)} images, {len(dets)} dets", flush=True)

    with open(args.out, "w") as f:
        json.dump(dets, f)
    print(f"Saved {len(dets)} detections -> {args.out}")
    if not dets:
        print("No detections; mAP=0")
        return

    coco_dt = coco.loadRes(args.out)
    ev = COCOeval(coco, coco_dt, "bbox")
    ev.params.imgIds = img_ids
    ev.evaluate(); ev.accumulate(); ev.summarize()

    print("\nPer-class AP@[.5:.95] / AP@.5:")
    prec = ev.eval["precision"]
    for cname in DUO_CLASSES:
        k = ev.params.catIds.index(catname2id[cname])
        p_all = prec[:, :, k, 0, -1]; p_all = p_all[p_all > -1]
        p_50 = prec[0, :, k, 0, -1]; p_50 = p_50[p_50 > -1]
        print(f"  {cname:12s}: {p_all.mean()*100 if p_all.size else 0:6.2f} / {p_50.mean()*100 if p_50.size else 0:6.2f}")


if __name__ == "__main__":
    main()
