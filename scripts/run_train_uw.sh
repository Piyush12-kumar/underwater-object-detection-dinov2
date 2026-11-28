#!/bin/bash
set -e
source ~/miniconda3/etc/profile.d/conda.sh
conda activate talk2dino
mkdir -p ~/marine/UW-Talk2DINO
cd ~/marine/UW-Talk2DINO
# link Talk2DINO weights dir for psi init
[ -e weights ] || ln -s ~/marine/Talk2DINO/weights weights

BEST=$(nvidia-smi --query-gpu=index,memory.free --format=csv,noheader,nounits | awk -F', ' '{print $2, $1}' | sort -rn | head -1 | awk '{print $2}')
export CUDA_VISIBLE_DEVICES=$BEST
echo "Using GPU $BEST"

# quick sanity: 1 epoch on small subset first if SMOKE=1
if [ "$1" == "smoke" ]; then
  python - <<'EOF'
import torch
from uw_model import UWTalk2DINO
m = UWTalk2DINO(talk2dino_weights='weights/vitb_mlp_infonce.pth').cuda()
t = m.encode_text(["sea cucumber","sea urchin","scallop","starfish"], device='cuda')
x = torch.randn(2,3,518,518).cuda()
logits, gates = m.similarity_maps(x, t)
print("logits", logits.shape, "gates", gates.shape)
n = sum(p.numel() for p in m.trainable_parameters())
print(f"trainable {n/1e6:.2f}M params")
loss = logits.mean(); loss.backward()
g = m.fusion.q_proj.weight.grad
print("grad ok:", g is not None and torch.isfinite(g).all().item())
print("MODEL_SMOKE_OK")
EOF
else
  python train_uw.py --duo-root ~/marine/data/DUO --epochs 20 --batch-size 8
fi
