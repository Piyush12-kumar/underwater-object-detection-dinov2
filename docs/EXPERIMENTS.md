# Underwater Detection Experiments

## Scope and Research Question

This suite investigates why a Talk2DINO-derived underwater mask-to-box model has
weak detection performance, and whether corrected head fusion, visual adaptation,
imbalance-aware training, and explicit instance detection improve DUO results.

It is a bounded exploratory study, not an exhaustive search over every possible
architecture. Improvements over a zero-shot mask-to-box baseline do not establish
superiority over Talk2DINO's published segmentation benchmarks.

## Changes

### Numerical Repairs

- [uw_model.py](uw_model.py): normalize CLS-to-patch attention once, after removing
  global tokens. Previously a second softmax flattened the spatial distribution.
- Normalize gated attention in log space:
  `softmax(scores + logsigmoid(gate_logits))`. Previously small sigmoid gates
  divided by `sum + 1e-6` could produce almost-zero total weight.
- [uw_experiments.py](uw_experiments.py): normalize pooled head and text embeddings
  before head fusion, and retain a separate explicit no-prior control.

### Shared Frozen Features

- [uw_cache.py](uw_cache.py): extract frozen DINOv2 ViT-B/14-register patch features
  and corrected attention maps once. Cache extraction uses CUDA float16 autocast;
  features and attention are stored as float16 and converted to float32 for heads.
- Input size is 448 by 448, producing a 32 by 32 patch grid. This is different from
  the historical model's 518 by 518 input, so historical scores are reference
  points rather than an otherwise-identical ablation.
- Cache actual forward passes for original and horizontally flipped training
  images. Do not approximate a flipped backbone by flipping cached feature maps.
- Keep frozen CLIP text embeddings and the pretrained Talk2DINO text projection.
  No new external training dataset or detector checkpoint is introduced.
- A configuration manifest, annotation hashes, source hash, progress file, and
  completion marker guard against mixing caches from different settings.

### Sixteen Mask Variants

The full factorial mask matrix is 4 fusion choices x 2 adapters x 2 losses:

| Factor | Values | Purpose |
| --- | --- | --- |
| Head fusion | none, mean, hard, gated | Is learned head selection useful? |
| Visual adapter | absent, residual bottleneck | Can a small visual module reduce domain shift? |
| Classification loss | weighted BCE, focal | Does foreground/background imbalance matter? |

All mask variants also use Dice loss and the same box-rasterized class targets.
The hard-head control is a supervised comparison within this pipeline, not a
reproduction of the original paper's caption-based training objective.

The residual adapter is LayerNorm -> 768-to-128 linear -> GELU -> 128-to-768
linear, with a zero-initialized output and a learnable residual strength.
BCE uses positive weight 3. Focal loss uses alpha 0.75 and gamma 2.

Mask detections still use thresholding and connected components. This can merge
nearby instances; repairing fusion does not remove that representation limitation.

### Six Detector Variants

The detection engine is torchvision FCOS: its existing target matching, focal
classification loss, generalized IoU box loss, centerness loss, decoding, and NMS
are reused. The model learns individual instance boxes rather than class masks.

| Run | Change Relative to Previous Relevant Control |
| --- | --- |
| det_single_linear | Frozen DINO patches with a standard fixed-class FCOS classifier |
| det_pyramid_linear | Add a simple feature pyramid at strides 7, 14, 28, 56, 112 |
| det_pyramid_text | Replace fixed-class logits with learned visual/text cosine scores |
| det_pyramid_text_gated | Add corrected text-conditioned attention as a spatial log-prior |
| det_pyramid_text_gated_balanced | Add repeat-factor-inspired image sampling |
| det_pyramid_text_gated_balanced_adapter | Also add the residual visual adapter |

The name `linear` distinguishes the fixed-class classifier from the text-guided
classifier; the FCOS head still contains convolutional feature-processing layers.
The pyramid resamples a single DINO feature map. It is not multi-resolution DINO
inference and cannot recover visual detail absent from the original patch grid.

Sampling weights use class image frequencies from the training partition only.
The repeat factor is `max(1, sqrt(0.25 / frequency))`, capped at 5; each image uses
its largest class factor. Each epoch retains the same number of sampled images.

## Training and Selection Protocol

- Official DUO training split: 6,671 images; deterministic seed-42 partition into
  6,004 training images and 667 validation images.
- Official test split: 1,111 images. No test labels enter optimization, threshold
  selection, checkpoint selection, or automatic model promotion.
- Four epochs for every screening configuration. This is a short comparison,
  not evidence that every model has converged.
- AdamW, weight decay 0.01; main learning rate 0.0003 and pretrained text-projection
  learning rate 0.00003. Warmup for at most 100 steps, then cosine decay to 5%.
- Mask batch size 32; detector batch size 16. Frozen DINO/CLIP are not optimized.
- Validation uses full bounding-box COCO AP every two epochs and at the final
  epoch. Best checkpoints maximize validation AP@[0.50:0.95], not mask loss.
- Mask thresholds 0.35, 0.50, and 0.65 are compared on validation only. The selected
  checkpoint and threshold are frozen before its test evaluation.
- FCOS uses score threshold 0.05, NMS IoU 0.6, and at most 100 detections per image.
  The COCO evaluator uses the standard maximum of 100 per image/category.
- Promote the best mask configuration plus its four matched fusion controls.
  Promote the best detector plus the relevant fixed-class, text, and gating controls.
  Promotion considers validation AP only, even though screening test scores are saved.
- Confirmation runs restart from the same pretrained initialization for 20 epochs;
  they are not an extra 20 epochs on top of the screening weights.
- This first suite uses one seed. Independent seeds, unseen-category evaluation,
  and external underwater datasets remain necessary for broader research claims.

## Server Execution

The original server model, checkpoints, and logs remain untouched. New code and
artifacts live under:

`~/marine/UW-Talk2DINO/experiments/20261009_v1/`

[run_uw_sweep.py](run_uw_sweep.py) runs at most two child jobs, initially on GPUs 6
and 5. Each training process caps PyTorch GPU allocation at 14% of its GPU's total
memory. The supervisor checks free memory plus 1.5 GiB of headroom before each job.
It does not kill other users' processes or assume exclusive GPU access.

On 9 October, the original supervisor and its last child stopped before the suite
finished. GPU 5 had also become memory-blocked. Six completed screening results and
the interrupted run's checkpoints were preserved. A separate recovery version at
`~/marine/UW-Talk2DINO/experiments/20261009_v1_recovery1/` copies those artifacts,
reuses the immutable cache, and changes only queue handling and its regression test.
The model, training, evaluation, and data code remain unchanged.

The recovery uses the existing system `at` scheduler, initially on GPU 2. A
memory-blocked worker now returns its claimed job to the queue and retires, leaving
the remaining jobs available to other workers rather than marking them all blocked.

A second recovery at `~/marine/UW-Talk2DINO/experiments/20261009_v1_recovery2/`
preserves seven completed results. It corrects a verified device-numbering mismatch:
CUDA ordinal 2 selected an A100, whereas physical GPU 2 in `nvidia-smi` is a V100.
The supervisor now passes the physical GPU UUID to `CUDA_VISIBLE_DEVICES`, ensuring
the memory check and the training process select the same device. This is an
execution repair, not an architectural change. A full-batch detector smoke test
passed on the correct V100 before the second recovery was scheduled.

Each run stores configuration, epoch history, best/latest checkpoints, state,
validation metrics, test metrics, and test predictions. Optimizer, scheduler, and
random-number states are saved for epoch-boundary resume. Changing configuration
or code requires a new experiment version.

Detached SSH processes alone did not provide reliable persistence in the first
attempt; the server reports `Linger=no`. The recovery is launched by the system
scheduler independently of SSH. No login policy or administrator setting is changed.
Incomplete screening prevents automatic promotion; successful runs are reused on
restart. The supervisor does not silently claim partial success.

Useful PowerShell commands:

```powershell
ssh <user>@<gpu-server> "cat ~/marine/UW-Talk2DINO/experiments/20261009_v1_recovery2/sweep_status.json"
ssh <user>@<gpu-server> "tail -n 12 ~/marine/UW-Talk2DINO/experiments/20261009_v1_recovery2/sweep.log"
ssh <user>@<gpu-server> "cat ~/marine/UW-Talk2DINO/experiments/20261009_v1_recovery2/results.csv"
```

## Verification

[test_uw_model.py](test_uw_model.py) covers one-time spatial normalization,
saturated-gate stability, finite gradients, normalized-product equivalence,
deterministic disjoint splits, box flipping, empty boxes, COCO perfect/empty
predictions, category/coordinate conversion, validation-only promotion, and
preservation of pending jobs when a GPU becomes unavailable, and UUID-based device
selection. All twelve tests pass in the server's existing PyTorch 2.1 /
torchvision 0.16 environment.

All 22 architectures passed real-feature forward/backward/prediction smoke tests.
Full-batch mask training and detector checkpoint/evaluation workflows were also
checked. Tiny smoke-run scores are not scientific results.

## Final Completed Results (verified 20 October 2026)

The recovery2 sweep finished: all 22 four-epoch screens and all 9 selected 20-epoch
confirmations completed. Model selection used validation AP only; test scores were
reported after selection. All runs used seed 42, so differences of a fraction of an
AP point should not be interpreted as statistically established.

| 20-epoch Confirmation | Validation AP | Test AP | Test AP50 | Scallop AP |
| --- | ---: | ---: | ---: | ---: |
| Pyramid text-guided, gated, balanced, visual adapter | **43.01** | **41.45** | **73.12** | **38.29** |
| Pyramid text-guided, gated, balanced | 41.83 | 40.88 | 72.16 | 37.18 |
| Pyramid text-guided, gated | 42.17 | 41.22 | 72.53 | 36.76 |
| Pyramid text-guided | 42.66 | 41.30 | 71.77 | 35.93 |
| Pyramid fixed-class control | 42.44 | 40.47 | 71.52 | 33.30 |
| Mask, gated, focal | 5.43 | 5.54 | 15.59 | 0.00 |
| Mask, hard-head, focal | 5.31 | 5.45 | 15.53 | 0.00 |
| Mask, mean-head, focal | 5.33 | 5.44 | 15.32 | 0.00 |
| Mask, no-fusion, focal | 5.27 | 5.33 | 15.37 | 0.00 |

The detector family substantially outperforms all mask variants. Within the
detectors, the adapter variant has the highest validation AP and test AP, but its
margin over the ungated and fixed-class controls is about one point and must be
confirmed with repeated seeds. Among mask models, gated fusion did not produce a
clear advantage over hard, mean, or no fusion.

## Initial Results

These are completed four-epoch screening results, not the final suite ranking.
All AP scores below use a 0-100 scale and the full 1,111-image test split.

| Model | AP50:95 | AP50 | AP75 | Small AP | Scallop AP |
| --- | ---: | ---: | ---: | ---: | ---: |
| Historical zero-shot Talk2DINO mask-to-box | 0.7 | 2.0 | 0.5 | 0.4 | 0.19 |
| Historical 20-epoch UW mask model | 5.2 | 15.3 | 2.3 | 1.6 | 0.00 |
| New single-scale DINO + FCOS control | 34.45 | 65.63 | 32.24 | 14.44 | 28.54 |
| New pyramid DINO + FCOS control | 35.09 | 66.88 | 32.37 | 16.81 | 29.26 |

The early evidence supports direct instance-box learning. It does not yet show
that language, gating, or the adapter improves a matched detector control.

The completed text-guided pyramid control subsequently reached test AP 35.42,
AP50 66.94, AP75 33.57, and scallop AP 31.10. Its validation AP was 36.54 versus
36.58 for the fixed-class pyramid control. Thus even this small test improvement
is not evidence of a reliable language-module advantage, and model promotion must
still follow validation rather than test ranking.

At approximately 18:24 IST, the first UUID-corrected gated detector also completed:
validation AP 36.50, test AP 35.14, and test AP50 67.13. Its test mAP is slightly
below the ungated text detector's 35.42, despite a slightly higher AP50. This is
not evidence of a gating benefit, and a single-seed difference is not a reliable
statistical conclusion. Eight screening configurations were then complete.

## Measured Runtime and Budget

Timing snapshot: 9 October 2026, approximately 18:13 IST. Seven of the 22 screening
configurations had complete results. The remaining 15 need training after the
GPU-selection repair; no confirmation run had started.

| Completed Four-Epoch Run | Training Only | Including Validation and Test |
| --- | ---: | ---: |
| Mask, no fusion, frozen visual features, BCE | 2.9 min | 56.3 min |
| Mask, no fusion, frozen visual features, focal | 2.9 min | 63.0 min |
| Mask, no fusion, visual adapter, BCE | 2.9 min | 58.3 min |
| Single-scale fixed-class detector | 24.9 min | 31.8 min |
| Pyramid fixed-class detector | 15.8 min | 24.2 min |
| Pyramid text-guided detector | 36.9 min | 51.0 min |

Use the supervisor's complete-job duration for these measurements. The result
field `elapsed_seconds` is populated before test evaluation and is reset after a
restart, so it is not the total lifetime of a resumed experiment.

The planned study is 22 four-epoch screens, followed by 6-9 selected/control runs
of 20 epochs. It is NOT 20 epochs for all 22 models, and it is not an exhaustive
architecture search. Confirmation begins from the original initialization.

The useful accounting equation is

$$
T_{\mathrm{work}} = T_{\mathrm{cache}} + \sum_{r\in\mathrm{runs}}
\left(E_r t_{\mathrm{train},r} + N_{\mathrm{val},r}t_{\mathrm{val},r}
+ t_{\mathrm{test},r}\right).
$$

Here $E_r$ is the epoch count, $N_{\mathrm{val},r}$ is the number of full validation
passes, and the three $t$ terms are the corresponding measured durations. Validation
happens every two epochs, hence 2 passes for a four-epoch run and 10 for a 20-epoch
run. Wall time is this work divided approximately by the number of effective
workers, plus resource waiting, failed attempts, restarts, and worker imbalance.

Using the existing timings as a rough linear projection:

- A 20-epoch mask confirmation: about 3.5-4 hours, mostly evaluation.
- A 20-epoch detector confirmation: about 1.7-3.8 hours for the tested controls.
- Remaining screening on one worker: roughly 12-16 hours.
- Remaining confirmation on one worker: roughly 18-35 hours, depending on which
  controls are selected and the performance of the unmeasured variants.
- Plan for roughly 30-50 additional hours of uninterrupted one-GPU availability,
  or about 36-60 GPU-hours for the complete study from scratch including the
  already completed runs. These are planning ranges, not finish-time guarantees.

Two continuously available GPUs could reduce remaining wall time to approximately
18-30 hours, but CPU evaluation and shared-server contention prevent assuming an
exact twofold speedup. The actual GPU mapping has now changed to match the stated
physical device, so timings must be refined as new healthy runs finish. Interruptions
and time spent developing/debugging are not included in these compute estimates.

At 18:21 IST, the UUID-bound gated detector was healthy and training epoch 4; its
third epoch took about 47 seconds. That is substantially faster than the earlier
contended detector runs. The 30-50-hour budget is conservative, based on older
end-to-end timings, and should not be treated as a newly measured runtime for the
corrected queue. A complete mask evaluation is needed to refine the dominant cost.
At 18:24 IST, eight screens were complete, one mask run was active, and thirteen
were pending. Thus fourteen screening runs remained unfinished at that snapshot.

## Mathematical Walkthrough

### 1. Symbols and What Stays Frozen

An embedding is a vector of numbers describing an image patch or a text label.
The purpose of alignment is to make image and text vectors comparable.

| Symbol | Meaning in This Implementation |
| --- | --- |
| $p$ | A spatial patch position, among $P=32\times32=1024$ positions |
| $h$ | A DINO attention head, among $H=12$ heads |
| $c$ | A DUO class, among $C=4$ classes |
| $v_p\in\mathbb R^{768}$ | Frozen DINO patch embedding |
| $t_c\in\mathbb R^{512}$ | Frozen CLIP text embedding for class $c$ |
| $z_c\in\mathbb R^{768}$ | Trainable projection of the text embedding |
| $A_{hp}$ | Normalized attention from head $h$ to patch $p$ |
| $w_{ch}$ | Weight assigned to head $h$ for class $c$ |
| $P_{cp}$ | Fused spatial attention prior for class $c$ |
| $\sigma(x)$ | Sigmoid, $1/(1+e^{-x})$ |
| $\operatorname{norm}(x)$ | Unit-length normalization, $x/\|x\|$ |

DINOv2 and CLIP weights are frozen. Projection, fusion, adapter, and detector-head
parameters are trainable when that variant includes them. Cached features remove
repeated backbone inference; they do not create extra labeled training data.

### 2. Text-to-DINO Projection: Inherited, Not New

In [uw_experiments.py](uw_experiments.py), `TextAlignment` implements

$$
z_c = W_2\tanh(W_1t_c+b_1)+b_2.
$$

$W_1$ maps 512 text dimensions to 768 visual dimensions, and $W_2$ maps 768 to 768.
The biases shift the outputs; tanh adds a nonlinear mapping. Initialization comes
from Talk2DINO's pretrained projection. This projection architecture is inherited
from the paper, not a new contribution. Our training objective uses DUO boxes
rather than reproducing the paper's image-caption contrastive training.

The basic patch/class similarity is

$$
s_{cp}=\cos(v'_p,z_c)=\frac{(v'_p)^\top z_c}{\|v'_p\|\,\|z_c\|}.
$$

$v'_p$ is either the original feature or the adapted feature described below.
Cosine similarity measures direction rather than vector magnitude. A larger score
means stronger compatibility with the class text; it is not yet a calibrated
probability or a bounding box.

### 3. Attention Repair: Normalize Once

For each DINO head, let $r_{hp}$ be the CLS-query/patch-key compatibility score:

$$
r_{hp}=\frac{(q_h^{\mathrm{CLS}})^\top k_{hp}}{\sqrt{64}},\qquad
A_{hp}=\frac{e^{r_{hp}}}{\sum_{u\in\mathrm{patches}}e^{r_{hu}}}.
$$

Each head has 64 dimensions because $768/12=64$. The divisor controls dot-product
scale. The denominator includes patch tokens only, after dropping the CLS and
four register tokens. Each head's patch weights therefore sum to one.

The old implementation applied another softmax to attention probabilities. For
example, softmax applied to $[0.9,0.1]$ produces approximately $[0.69,0.31]$:
the distinction becomes weaker. With 1,024 small probabilities, a second softmax
can make the map almost uniform. The old checkpoint diagnostic confirmed this.

The repair uses one spatial softmax. Cached float16 maps are subsequently divided
by their sum to correct rounding; division by the sum is not another softmax.
This is a correctness repair, not a paper novelty claim.

### 4. Head Fusion: None, Mean, Hard, or Gated

Each head first pools a visual representation using its spatial attention:

$$
u_h=\operatorname{norm}\left(\sum_p A_{hp}v'_p\right).
$$

This summarizes the regions emphasized by that head. The four controls are:

- None: use patch/text similarity without an attention prior.
- Mean: give each head weight $1/H$.
- Hard: choose $h^*=\arg\max_h\cos(u_h,z_c)$ and assign it weight one, with zero
  weight for the other heads.
- Gated: learn class- and image-conditioned weights over all heads.

The original paper also uses hard head selection during training, but the hard
control above belongs to our shared DUO-supervised pipeline and is not an exact
reproduction of the paper's training/inference procedure.

For gated fusion, define 256-dimensional queries and keys:

$$
q_c=W_q\operatorname{norm}(z_c)+b_q,\qquad k_h=W_ku_h+b_k.
$$

The class asks which head representation is compatible with it. The score is

$$
a_{ch}=\tau\frac{q_c^\top k_h}{\sqrt{256}}
-\beta\left(1-\cos(q_c,k_h)\right).
$$

The first term measures learned compatibility. The second discourages directional
mismatch while $\beta$ is positive. In this code $\tau$ MULTIPLIES the dot-product
term; it is not a denominator temperature. Both $\tau$ and $\beta$ are unconstrained
learnable scalars, so positivity or a particular limiting behavior is not guaranteed.

A second learned scalar measures the usefulness of each text/head pair:

$$
g_{ch}=w_g^\top[q_c;k_h]+b_g.
$$

$[q_c;k_h]$ means concatenation. The sigmoid of $g_{ch}$ is a scalar pair gate,
not a separate gate for each of the 768 visual channels.

The normalized weight can be written in two mathematically equivalent forms:

$$
w_{ch}=\frac{e^{a_{ch}}\sigma(g_{ch})}
{\sum_j e^{a_{cj}}\sigma(g_{cj})}
=\operatorname{softmax}_h\left(a_{ch}+\log\sigma(g_{ch})\right).
$$

The implementation uses the right-hand, log-space form. The old code divided tiny
gate products by their sum PLUS $10^{-6}$. If the sum was much smaller than that
epsilon, the final weights nearly vanished. Log-sigmoid and stable softmax avoid
that collapse and keep $\sum_h w_{ch}=1$, even with very negative gate logits.

The class-specific spatial prior is

$$
P_{cp}=\sum_h w_{ch}A_{hp}.
$$

Example: weights $[0.7,0.2,0.1]$ combine three head maps in those proportions.
Unlike hard selection, one imperfect winning head need not determine the entire
prior. This is a motivation to test, not proof that soft fusion is always better.
The logged gate entropy checks concentration; it is not an additional loss term.

### 5. Combining Similarity and Attention in the Mask Models

The prior is peak-normalized to make its strongest location approximately one:

$$
\widetilde P_{cp}=\frac{P_{cp}}{\max(\max_u P_{cu},10^{-8})},\qquad
\lambda=\sigma(\eta).
$$

The mask logit and foreground probability are

$$
\ell_{cp}=\omega\left[\lambda s_{cp}+(1-\lambda)\widetilde P_{cp}\right]+b,
\qquad \widehat y_{cp}=\sigma(\ell_{cp}).
$$

$\lambda$ lies between zero and one and controls the balance between text
similarity and spatial attention. It is one global learned scalar, not a
per-image underwater-quality estimator. $\omega$ and $b$ learn output scale and
offset. The no-fusion control instead uses $\ell_{cp}=\omega s_{cp}+b$.

The motivation is to combine "what class matches this feature?" with "which
locations are emphasized by relevant heads?" These remain class masks, however;
they do not encode separate identities for two touching objects of the same class.

### 6. Lightweight Visual Adaptation

`VisualAdapter` applies a residual bottleneck to each patch:

$$
v'_p=v_p+\rho\left[W_{\mathrm{up}}\operatorname{GELU}
\left(W_{\mathrm{down}}\operatorname{LN}(v_p)+b_{\mathrm{down}}\right)
+b_{\mathrm{up}}\right].
$$

LayerNorm normalizes channels within each patch embedding. The down-projection
compresses 768 dimensions to 128; GELU is a smooth nonlinear activation; the
up-projection returns to 768 dimensions. The residual adds a learned correction
instead of replacing the pretrained feature. $\rho$ starts at 0.1 and is trainable.
The up-projection starts at zero, so initially $v'_p=v_p$ exactly.

The hypothesis is that a small feature correction may adapt frozen terrestrial
features to underwater appearances more cheaply than updating the whole DINO
backbone. It is NOT an image-dehazing or color-restoration model. Residual adapters
are established techniques; their usefulness here requires a matched ablation.

### 7. Mask Supervision and Losses

Every annotated box is filled on the patch grid. For class $c$,

$$
y_{cp}=\mathbf 1\{p\text{ lies inside at least one annotated box of class }c\}.
$$

This label is a union of boxes, not a true foreground segmentation mask. It can
include background inside boxes and can merge neighboring instances.

The weighted binary cross-entropy variant uses

$$
\mathcal L_{\mathrm{BCE}}=-\operatorname{mean}_{b,c,p}
\left[3y_{bcp}\log\widehat y_{bcp}+(1-y_{bcp})\log(1-\widehat y_{bcp})\right].
$$

The positive weight 3 increases the penalty for missed foreground. The code uses
the numerically stable logits implementation rather than taking these logs directly.

For the focal variant, set $p_t=\widehat y$ when $y=1$ and $p_t=1-\widehat y$ when
$y=0$. Let $\alpha_t=0.75$ for positives and $0.25$ for negatives. Then

$$
\mathcal L_{\mathrm{focal}}=-\operatorname{mean}\left[
\alpha_t(1-p_t)^2\log p_t\right].
$$

For an easy correctly classified location with $p_t=0.99$, the focusing factor
is $0.01^2=0.0001$. For a difficult location with $p_t=0.5$, it is $0.25$.
This reduces easy-background dominance; it does not explicitly rebalance the
four foreground classes.

Both variants add Dice loss, computed per image and class and then averaged:

$$
\mathcal L_{\mathrm{Dice}}=1-\operatorname{mean}_{b,c}
\frac{2\sum_p\widehat y_{bcp}y_{bcp}+1}
{\sum_p\widehat y_{bcp}+\sum_p y_{bcp}+1}.
$$

Dice encourages foreground overlap. The added ones stabilize empty/small masks.
The total is BCE + Dice OR focal + Dice, with unit weight on each term. Neither
loss directly optimizes instance bounding-box coordinates.

### 8. Explicit Instance Detection and the Feature Pyramid

The detector predicts a separate box at candidate feature locations. This changes
the supervised problem from recovering class-mask components to fitting object
instances. It addresses a limitation that attention repairs alone cannot remove.

The cached patch grid is projected to 128 channels. Five detector feature levels
are then formed using bilinear resizing and separate convolutional refinement:

$$
F_j=\operatorname{ReLU}\left(\operatorname{GN}\left(
\operatorname{Conv}_{3\times3,j}(\operatorname{Resize}_{r_j}(F))\right)\right),
\quad r_j\in\{2,1,1/2,1/4,1/8\}.
$$

The spatial sizes are 64, 32, 16, 8, and 4, corresponding to strides 7, 14, 28,
56, and 112 in a 448-pixel image. GN denotes GroupNorm. The single-scale control
uses only the 32 by 32 level. The motivation is to offer prediction locations
appropriate for differently sized objects. Upsampling does not invent new image
detail: these levels all originate from one DINO feature grid, not multiple
input resolutions or independently extracted DINO layers.

### 9. Text-Guided Detector Scores

The fixed-class detector learns ordinary convolutional class logits. In the
text-guided detector, a learned text projection maps $z_c$ to a normalized
128-dimensional vector $\bar z_c$. The classification tower produces a normalized
visual vector $u_{jp}$ at level $j$, location $p$.

Without gating, the score is

$$
L_{jcp}=\gamma\,u_{jp}^{\top}\bar z_c+b_c,\qquad
\gamma=\min(e^\kappa,100).
$$

$\gamma$ starts at 10. Each class bias starts at $-\log99$, corresponding to a
low initial foreground probability near 0.01 when the cosine contribution is zero.
This initialization helps when most candidate locations are background.

The gated version adds a spatial log-prior:

$$
B_{cp}=\operatorname{clip}\left(\log(\max(1024P_{cp},10^{-6})),-4,4\right),
\qquad L_{jcp}=\gamma u_{jp}^{\top}\bar z_c+b_c
+\alpha\,[\operatorname{Resize}_j(B_c)]_p.
$$

The learnable prior strength $\alpha$ starts at 0.1. For uniform attention,
$P_{cp}=1/1024$, so the added prior is zero. Above-uniform attention produces a
positive term and below-uniform attention a negative term, provided $\alpha$
remains positive. Clipping prevents an extreme prior from dominating the logit.
Unlike the mask model's convex blend, this is an additive bias in detector logits.

The hypothesis is that language-conditioned spatial evidence can suppress
irrelevant regions without discarding the detector's learned box-localization
ability. Its benefit is not yet established by the completed controls.

### 10. FCOS Boxes, Centerness, and Loss

FCOS predicts nonnegative distances to the four box sides. At a candidate point
$(x,y)$, this implementation decodes normalized distances using the side length
$a_j$ of its square reference box:

$$
\widehat B=(x-a_j\widehat l,\ y-a_j\widehat t,
x+a_j\widehat r,\ y+a_j\widehat b).
$$

Torchvision's reference-box generator rounds coordinates. The actual reference
side lengths are 8, 14, 28, 56, and 112; the sampling strides are 7, 14, 28, 56,
and 112. Thus the first level's decoding scale is 8, not exactly its stride 7.
These reference boxes support the library's point/distance API; this is still
FCOS rather than a search over hand-designed box aspect ratios.

The matching code assigns foreground locations to ground-truth boxes using the
standard FCOS center and scale rules. Regression is trained on matched positives.
The detector loss is

$$
\mathcal L_{\mathrm{det}}=\mathcal L_{\mathrm{focal,cls}}
+\mathcal L_{\mathrm{GIoU}}+\mathcal L_{\mathrm{BCE,center}}.
$$

These are torchvision's existing losses, normalized by the foreground count
(with a minimum denominator of one). Detector focal loss uses torchvision's
default alpha 0.25 and gamma 2, unlike the mask focal variant's alpha 0.75.

For a predicted box $B$, target $B^*$, and their smallest enclosing rectangle $C$,

$$
\operatorname{IoU}=\frac{|B\cap B^*|}{|B\cup B^*|},\qquad
\mathcal L_{\mathrm{GIoU}}=1-\left(\operatorname{IoU}
-\frac{|C|-|B\cup B^*|}{|C|}\right).
$$

IoU measures overlap. GIoU additionally penalizes the unused area of the enclosing
rectangle, providing a localization signal even when the boxes do not overlap.

The centerness target uses the ground-truth side distances:

$$
c^*=\sqrt{\frac{\min(l^*,r^*)}{\max(l^*,r^*)}
\frac{\min(t^*,b^*)}{\max(t^*,b^*)}}.
$$

A point near the box center has balanced distances and centerness near one.
A point near an edge has a smaller value. The final candidate confidence combines
class probability and predicted centerness by their geometric mean. Class-wise
NMS at IoU 0.6 removes overlapping duplicate predictions; at most 100 survive per image.

### 11. Rare-Class Sampling

Let $f_c$ be the fraction of TRAINING images containing class $c$. Define

$$
r_c=\min\left(5,\max\left(1,\sqrt{\frac{0.25}{\max(f_c,10^{-6})}}\right)\right),
\quad r_i=\max_{c\in\mathrm{image}\ i}r_c,
\quad \Pr(i)=\frac{r_i}{\sum_jr_j}.
$$

An image containing a rare class gets a larger sampling probability. For example,
if a class appears in 1% of training images, its factor is
$\sqrt{0.25/0.01}=5$. Sampling is with replacement and uses 6,004 samples per epoch,
so epoch length stays fixed. This is not a guarantee of exactly balanced class
counts, and it uses image presence rather than the number of object boxes.

### 12. What AP and the Ablations Prove

AP50 evaluates detections at IoU 0.50. The reported COCO mAP averages AP over four
classes and ten IoU thresholds:

$$
\operatorname{mAP}=\frac{1}{4\cdot10}\sum_{c=1}^{4}
\sum_{u\in\{0.50,0.55,\ldots,0.95\}}\operatorname{AP}(c,u).
$$

AP itself summarizes the precision-recall curve, using COCO's 101 recall samples.
Thus a large AP50 but small AP75 can indicate that boxes approximately locate
objects without fitting them accurately. Lower training loss is not enough to
claim better detection; selection uses held-out validation AP.

The strongest completed test score, 35.42 mAP, comes from the text-guided detector
WITHOUT gating. The fixed-class pyramid control is close at 35.09, and slightly
higher on validation. The first gated detector reached 35.14 mAP, not an improvement
over the ungated text control. The large jump from the historical 5.2 is evidence in favor
of explicit instance detection in this setup, not proof of a new gating method.

Only a matched comparison can isolate a component: same data, supervision,
optimizer protocol, resolution, detector, and evaluation, changing one factor.
This suite uses one seed; repeat seeds and uncertainty estimates are needed before
arguing that a small difference such as 0.33 AP is meaningful. Four seen classes
also do not establish open-vocabulary generalization.

## Research Sources and Claims

- [Talk2DINO](https://arxiv.org/abs/2411.19331): frozen DINO/CLIP alignment and
  head-guided localization. Its published task is open-vocabulary segmentation.
- [FCOS](https://arxiv.org/abs/1904.01355): direct anchor-free box detection,
  centerness, and instance-level training.
- [ViTDet](https://arxiv.org/abs/2203.16527): motivation for a simple feature pyramid
  on a plain vision transformer. This suite is not an exact ViTDet reproduction.
- [CLIP-Adapter](https://arxiv.org/abs/2110.04544): residual feature adaptation.
  Our visual adapter acts on DINO patches, not the original CLIP visual branch.
- [Focal Loss](https://arxiv.org/abs/1708.02002): suppress easy-background dominance;
  this alone does not guarantee rare-class recovery.
- [LVIS](https://arxiv.org/abs/1908.03195): long-tail detection and sampling motivation.
- [BoxInst](https://arxiv.org/abs/2012.02310): why box supervision should not be
  confused with true object masks. Its projection/pairwise losses are not implemented here.

Potential later work includes higher-resolution/tiled inference for small objects,
quality-conditioned raw/enhanced-image fusion, region-text contrastive supervision,
or limited backbone adaptation. These are untested follow-ups, not completed runs.
They require separate compute budgets, controls, and literature checks.

## Professor Explanation

"My objective is underwater object detection using DINO visual features and
language information from CLIP. Talk2DINO originally predicts semantic masks, so
I first evaluated a mask-to-box adaptation on DUO. That zero-shot baseline achieved
0.7 mAP. Our initial DUO-supervised mask model reached 5.2 mAP, but still missed
scallops and localized objects poorly.

I identified two numerical defects: repeated softmax flattened attention, and
unstable gate normalization made the learned spatial prior vanish. I repaired
those defects and added regression tests. Separately, I tested a standard FCOS
detector on the frozen DINO features so boxes are trained directly. After four
epochs, the pyramid control achieved 35.09 mAP and the text-guided version achieved
35.42 on the test set. The first gated version achieved 35.14. Their validation
scores are also close, so I am not claiming an advantage from language or gating.

The current study compares 16 mask variants and six detector controls. My research
hypothesis is that a stable text-conditioned spatial prior, possibly with a small
visual adapter, can improve underwater instance detection over the strong detector
control. I will select models on validation AP, run longer confirmation experiments,
and report negative results as well. The final claim must be supported by matched
ablations and repeated runs, not just a large improvement over a weak baseline."

### Likely Questions

| Professor's Question | Defensible Answer |
| --- | --- |
| What is new? | The text-conditioned fusion/adaptation combination is a candidate contribution. Numerical repairs and the FCOS/pyramid/adapter ingredients are not new individually. Novelty needs a literature review and matched evidence. |
| Why not just use FCOS? | The fixed-class FCOS control is already strong. The text-guided extension must improve accuracy, robustness, or generalization over it to justify its extra complexity. |
| Why keep DINO and CLIP frozen? | It reduces gradient memory and allows shared feature caching. Whether it limits adaptation must be tested against a controlled unfrozen/adapter comparison. |
| Why use boxes rather than box-filled masks? | Filled class masks discard instance identity and contain background. Direct box regression optimizes the actual detection target. |
| Does the 35.42 score prove the gating works? | No. That completed run has no gating; its validation score is also marginally below the fixed-class control. |
| Is this open-vocabulary detection? | Not yet demonstrated. These experiments train/evaluate four seen classes and have class-specific head parameters. Unseen-class experiments and suitable inference support are still needed. |
| Are these better than the paper's published results? | Not a like-for-like claim: the paper studies segmentation, while we evaluate a supervised DUO detection adaptation. |
| Why does the suite take so long? | It contains 22 screens plus 6-9 longer controls, and full-resolution mask evaluation dominates the mask variants. Shared GPU availability also varies. |
| Is SAN integrated? | No. Previous SAN work inspired the gating idea, but these runs contain DINOv2, optional CLIP-text alignment, and the specified trainable heads. |

The current suite contains no SAN module. Earlier SAN work inspired the gating
idea. Four seen DUO classes do not prove open-vocabulary generalization, and a
combination of known techniques is not automatically a novel paper contribution.