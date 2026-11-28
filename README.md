# Text-Guided Underwater Object Detection with Frozen DINOv2 and CLIP Features

Turning **Talk2DINO** (a text-guided *segmentation* model) into a true underwater **object detector**
on the **DUO** dataset, then comparing three detection heads (FCOS, SSD, DETR) on the same frozen
vision–language features.

**Course project — B.Tech Semester 7, IIIT Guwahati**
Author: Piyush Kumar (Roll 2301145) · [GitHub](https://github.com/Piyush12-kumar)

---

## Overview

The starting point is Talk2DINO, which aligns CLIP text embeddings into DINOv2's patch space and
produces *soft masks* for arbitrary class names. Underwater imagery (colour cast, scattering, low
contrast) plus a segmentation-only output make it a poor detector out of the box: zero-shot on DUO it
scores **0.70 mAP / 2.00 AP50**.

This project keeps the DINOv2 + CLIP backbones **completely frozen** and adds a small trainable
stack on top — a multi-scale feature pyramid, a lightweight visual adapter, and a detection head —
training on **~3M parameters** to reach **42.09 mAP / 72.80 AP50**.

Along the way the study isolates *why* performance changes, which produces the main finding:

> The large jump from ~5 mAP to ~40 mAP is caused by replacing mask-to-box conversion with a
> detection head (FCOS), **not** by the feature pyramid. The pyramid is worth only about 0.6 mAP.

---

## Results

All numbers are COCO-style box AP (%) on the 1,111-image DUO test split, single seed (42).

### Headline progression

| Stage | Test mAP | AP50 |
|---|---:|---:|
| Zero-shot Talk2DINO (mask → box, no DUO training) | 0.70 | 2.00 |
| First custom model: gated attention-head fusion, still mask → box | 5.20 | 15.30 |
| Best mask-based model (gated fusion + focal loss) | 5.54 | 15.59 |
| FCOS detection head on frozen features | 41.45 | 73.12 |
| FCOS + visual adapter (simplest strong model) | **42.09** | **72.80** |

### Why it improves: FCOS vs. pyramid (isolation study)

Same 20-epoch recipe and seed for every row, so only the head/pyramid differ.

| Model | Detection head | Feature pyramid | Trainable params | Test mAP | AP50 |
|---|:-:|:-:|---:|---:|---:|
| DINOv2 + single linear layer | – | – | 3,076 | 4.52 | 13.44 |
| Conv mask head | – | – | 247K | 5.06 | 16.28 |
| Conv mask head + pyramid | – | ✓ | 838K | 5.81 | 19.12 |
| FCOS, single scale | ✓ | – | 848K | 39.83 | 69.97 |
| FCOS + pyramid | ✓ | ✓ | 1.44M | **40.47** | **71.52** |

Adding FCOS is worth **≈ +35 mAP**; adding the pyramid on top of FCOS is worth **≈ +0.6 mAP**.

### Detection-head comparison (FCOS vs. SSD vs. DETR)

| Head | Epochs | Adapter | Test mAP | AP50 | AP75 | Small AP |
|---|---:|:-:|---:|---:|---:|---:|
| **FCOS** | 20 | ✓ | **42.09** | **72.80** | **44.43** | 19.53 |
| SSD | 20 | – | 26.07 | 59.79 | 18.87 | 15.61 |
| SSD | 20 | ✓ | 27.52 | 61.79 | 20.19 | 15.58 |
| DETR | 60 | – | 28.73 | 64.87 | 20.46 | 13.00 |
| DETR | 60 | ✓ | 29.97 | 66.60 | 22.56 | 10.08 |

FCOS wins by 12–15 mAP even though DETR was trained for three times as many epochs — consistent with
DETR's known appetite for very long schedules or large-scale pretraining, neither available here.

---

## Method

```
        image ──► DINOv2-B/14 + registers (frozen) ──┐
                                                      ├──► feature pyramid ──► visual adapter ──► detection head ──► boxes
  class names ──► CLIP text encoder (frozen) ──► ψ ───┘        (1→5 scales)       (residual        (FCOS / SSD / DETR)
                                                     text classifier                768→128→768)
```

Only the pyramid, adapter, head and (optional) text-projection layers are trained; DINOv2 (~86M) and
CLIP stay frozen. DINOv2 patch features are **pre-computed and cached to disk once**, so every
training run reads cached tensors instead of re-running the backbone — this is what made a 31-run
ablation sweep feasible on a shared GPU cluster.

### Components

- **Feature pyramid** — one 1×1 projection to 128 channels, then bilinear resampling to five scales
  (2, 1, 0.5, 0.25, 0.125) with a 3×3 refinement conv per level.
- **Visual adapter** — LayerNorm → 768→128 → GELU → 128→768, applied residually with a learnable
  scalar, zero-initialised so training starts identical to the no-adapter model. ~199K parameters.
- **FCOS head** — reused from torchvision (anchor-free, per-point distance regression, centerness).
  Chosen for DUO's many small, irregular objects.
- **SSD head** — torchvision SSD with custom default boxes (scales 0.025–0.6, aspect ratios 2 and 3),
  because stock SSD's smallest box (~67 px) would miss most DUO objects.
- **DETR head** — 2-layer encoder + 6-layer decoder, 300 learnable reference boxes refined
  layer-by-layer (DAB-DETR style), Hungarian matching, auxiliary losses at every decoder layer.

---

## Repository layout

```
code/     model, data cache, training, evaluation and experiment definitions
scripts/  server setup, dataset download, and a training launcher
docs/     detailed experiment protocol and math notes (EXPERIMENTS.md)
report/   full LaTeX report (compile on Overleaf)
```

Key files:

| File | Purpose |
|---|---|
| `code/uw_cache.py` | Frozen-feature cache, deterministic splits, box→mask targets |
| `code/uw_model.py` | Original UW-Talk2DINO model (frozen backbones + gated head fusion) |
| `code/uw_experiments.py` | All experiment configurations + model builders |
| `code/uw_heads.py` | SSD and DETR heads on cached DINOv2 features |
| `code/train_uw_experiment.py` | Trainer; selects checkpoints by **validation** AP only |
| `code/eval_uw_duo.py` | DUO evaluation, mask→box conversion, COCO metrics |
| `code/run_uw_sweep.py` | Resource-bounded supervisor for the 22-screen + 9-confirm sweep |
| `code/test_uw_model.py` | Unit tests for data, metrics, heads, gating and scheduler logic |

---

## Reproducing

**1. Environment** — PyTorch 2.1 (CUDA 11.8), torchvision 0.16, plus the Talk2DINO repo and its
pretrained `ψ` weights.

```bash
bash scripts/setup_talk2dino.sh
```

**2. Data** — DUO is downloaded by the user; it is **not** redistributed here.

```bash
bash scripts/download_duo.sh     # 6,671 train / 1,111 test images, 4 classes
```

**3. Cache frozen features** (once, ~23 GB for both views).

```bash
python code/uw_cache.py --cache <cache-dir> --duo-root <duo-root> --weights <psi-weights>
```

**4. Train and evaluate.**

```bash
python code/train_uw_experiment.py --cache <cache-dir> --experiment det_fcos_adapter \
    --output runs/det_fcos_adapter --epochs 20 --batch-size 16 --lr 3e-4 --evaluate-test
```

**5. Inspect a finished run.**

```bash
python code/print_result.py runs/det_fcos_adapter/result.json
```

**6. Tests.**

```bash
python -m unittest test_uw_model      # from inside code/
```

---

## Dataset — DUO

- 6,671 train / 1,111 test images; deterministic 90/10 train–validation split (seed 42).
- 4 classes: holothurian (sea cucumber), echinus (sea urchin), scallop, starfish.
- Severe imbalance, ~25:1 (echinus 42,955 boxes vs. scallop 1,707).
- Small targets: median box side ≈ 33 px at 448 px input, up to 98 objects per image.

## Evaluation protocol

- Model selection uses **validation AP only**; the test split is never used to choose a checkpoint.
- Every completed run is evaluated on all 1,111 test images.
- Metrics: COCO AP / AP50 / AP75, AP by object size, and per-class AP / AP50.

---

## Honest caveats

- **Single seed.** Differences below ~1 mAP are not statistically established. The ~35 mAP FCOS effect
  is far too large to be noise; the 0.6 mAP pyramid effect is not proven.
- **Four known classes.** No open-vocabulary generalisation is claimed.
- **No external detector baseline** (e.g. YOLO, Faster R-CNN) was trained on this split, so no
  state-of-the-art claim is made.
- **The gated attention-head fusion — the project's original idea — shows no mAP benefit** once its
  numerical defects were repaired. It is reported as an unproven hypothesis, not a finding.
- **The visual adapter helps detectors but hurts mask models** (+1.45 SSD, +1.24 DETR, negative for
  every mask variant). The reason for this interaction is still open.
- Comparisons against the Talk2DINO paper are **not** like-for-like: that paper reports segmentation
  results on different benchmarks.

## Report

The full report is in [`report/Underwater_Detection_Report.tex`](report/Underwater_Detection_Report.tex)
(compile on Overleaf; all figures are TikZ, no external images needed).

## References

- Talk2DINO — *Talking to DINO: Bridging Self-Supervised Vision Backbones with Language for
  Open-Vocabulary Segmentation*, arXiv:2411.19331
- DINOv2 — arXiv:2304.07193 · CLIP — arXiv:2103.00020
- FCOS — arXiv:1904.01355 · SSD — arXiv:1512.02325 · DETR — arXiv:2005.12872
- CLIP-Adapter — arXiv:2110.04544 · Focal Loss — arXiv:1708.02002 · LVIS — arXiv:1908.03195
- DUO dataset — *Rethinking Object Detection in Underwater Environments*

## License

Course project code is released under the MIT License (see `LICENSE`). The DINOv2, CLIP, torchvision
and Talk2DINO components retain their own licenses; the DUO dataset is not included.
