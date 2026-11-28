"""
Train UW-Talk2DINO on DUO with dense box-mask supervision.

Boxes are rasterized into per-class binary masks at DINO patch resolution and the
per-class logit maps are trained with BCE + Dice. Backbones stay frozen; only
psi + GatedHeadFusion + 3 scalars are trained (~2M params, fits easily on 1 GPU).

Usage:
  python train_uw.py --duo-root ~/marine/data/DUO --epochs 20 --batch-size 8
"""
import argparse
import json
import math
import os
import random
import time

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader, Dataset

from uw_model import UWTalk2DINO

DUO_CLASSES = ["holothurian", "echinus", "scallop", "starfish"]
PROMPTS = ["sea cucumber", "sea urchin", "scallop", "starfish"]

MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)


class DUOBoxMask(Dataset):
    def __init__(self, duo_root, split, img_size=518, patch=14, augment=False):
        from pycocotools.coco import COCO
        self.coco = COCO(os.path.join(duo_root, "annotations", f"instances_{split}.json"))
        self.img_dir = os.path.join(duo_root, "images", split)
        self.ids = sorted(self.coco.getImgIds())
        self.img_size = img_size
        self.grid = img_size // patch
        self.augment = augment
        cats = self.coco.loadCats(self.coco.getCatIds())
        # category id -> class index 0..3
        self.catid2idx = {c["id"]: DUO_CLASSES.index(c["name"]) for c in cats}

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, i):
        img_id = self.ids[i]
        info = self.coco.loadImgs(img_id)[0]
        img = Image.open(os.path.join(self.img_dir, info["file_name"])).convert("RGB")
        W0, H0 = img.size
        img = img.resize((self.img_size, self.img_size), Image.BICUBIC)

        flip = self.augment and random.random() < 0.5
        if flip:
            img = img.transpose(Image.FLIP_LEFT_RIGHT)

        x = torch.from_numpy(np.array(img)).float().permute(2, 0, 1) / 255.0
        x = (x - torch.tensor(MEAN).view(3, 1, 1)) / torch.tensor(STD).view(3, 1, 1)

        # rasterize boxes to patch-grid masks
        target = torch.zeros(len(DUO_CLASSES), self.grid, self.grid)
        sx, sy = self.grid / W0, self.grid / H0
        for ann in self.coco.loadAnns(self.coco.getAnnIds(imgIds=img_id)):
            ci = self.catid2idx[ann["category_id"]]
            bx, by, bw, bh = ann["bbox"]
            x0, y0 = int(bx * sx), int(by * sy)
            x1, y1 = int(math.ceil((bx + bw) * sx)), int(math.ceil((by + bh) * sy))
            x0, y0 = max(0, x0), max(0, y0)
            x1, y1 = min(self.grid, max(x1, x0 + 1)), min(self.grid, max(y1, y0 + 1))
            if flip:
                x0, x1 = self.grid - x1, self.grid - x0
            target[ci, y0:y1, x0:x1] = 1.0
        return x, target


def dice_loss(logits, target, eps=1.0):
    p = torch.sigmoid(logits)
    num = 2 * (p * target).sum(dim=(-2, -1)) + eps
    den = p.sum(dim=(-2, -1)) + target.sum(dim=(-2, -1)) + eps
    return 1 - (num / den).mean()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--duo-root", required=True)
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--img-size", type=int, default=518)
    ap.add_argument("--num-workers", type=int, default=4)
    ap.add_argument("--talk2dino-weights", default="weights/vitb_mlp_infonce.pth")
    ap.add_argument("--work-dir", default="work_dirs/uw_talk2dino")
    ap.add_argument("--val-frac", type=float, default=0.1)
    ap.add_argument("--pos-weight", type=float, default=3.0)
    args = ap.parse_args()

    os.makedirs(args.work_dir, exist_ok=True)
    device = "cuda"
    torch.manual_seed(42); random.seed(42); np.random.seed(42)

    model = UWTalk2DINO(talk2dino_weights=args.talk2dino_weights).to(device)
    text_clip = model.encode_text(PROMPTS, device=device)  # frozen CLIP text embs

    full = DUOBoxMask(args.duo_root, "train", args.img_size, augment=True)
    n_val = int(len(full) * args.val_frac)
    idx = list(range(len(full))); random.shuffle(idx)
    val_idx, train_idx = idx[:n_val], idx[n_val:]
    train_set = torch.utils.data.Subset(full, train_idx)
    val_plain = DUOBoxMask(args.duo_root, "train", args.img_size, augment=False)
    val_set = torch.utils.data.Subset(val_plain, val_idx)

    tl = DataLoader(train_set, batch_size=args.batch_size, shuffle=True,
                    num_workers=args.num_workers, pin_memory=True, drop_last=True)
    vl = DataLoader(val_set, batch_size=args.batch_size, shuffle=False,
                    num_workers=args.num_workers, pin_memory=True)

    params = model.trainable_parameters()
    n_train = sum(p.numel() for p in params)
    print(f"Trainable params: {n_train/1e6:.2f}M")
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs * len(tl))
    pos_w = torch.tensor(args.pos_weight, device=device)

    best_val = 1e9
    for ep in range(args.epochs):
        model.fusion.train(); model.psi_in.train(); model.psi_hidden.train()
        t0, tot = time.time(), 0.0
        for bi, (x, y) in enumerate(tl):
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            logits, _ = model.similarity_maps(x, text_clip)
            loss = F.binary_cross_entropy_with_logits(logits, y, pos_weight=pos_w) \
                   + dice_loss(logits, y)
            opt.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step(); sched.step()
            tot += loss.item()
            if bi % 50 == 0:
                print(f"ep{ep} it{bi}/{len(tl)} loss {loss.item():.4f}", flush=True)
        tr_loss = tot / len(tl)

        model.eval(); vtot = 0.0
        with torch.no_grad():
            for x, y in vl:
                x, y = x.to(device), y.to(device)
                logits, _ = model.similarity_maps(x, text_clip)
                vtot += (F.binary_cross_entropy_with_logits(logits, y, pos_weight=pos_w)
                         + dice_loss(logits, y)).item()
        v_loss = vtot / max(1, len(vl))
        print(f"[ep {ep}] train {tr_loss:.4f} val {v_loss:.4f} ({time.time()-t0:.0f}s)", flush=True)

        state = {k: v for k, v in model.state_dict().items()
                 if not (k.startswith("dino.") or k.startswith("clip."))}
        torch.save(state, os.path.join(args.work_dir, "latest.pth"))
        if v_loss < best_val:
            best_val = v_loss
            torch.save(state, os.path.join(args.work_dir, "best.pth"))
            print(f"  saved best (val {v_loss:.4f})")

    with open(os.path.join(args.work_dir, "train_config.json"), "w") as f:
        json.dump(vars(args), f, indent=2)
    print("TRAIN_DONE")


if __name__ == "__main__":
    main()
