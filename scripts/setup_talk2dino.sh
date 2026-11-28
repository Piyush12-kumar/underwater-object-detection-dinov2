#!/bin/bash
# Setup Talk2DINO on the GPU server
set -e
source ~/miniconda3/etc/profile.d/conda.sh

cd ~/marine
if [ ! -d Talk2DINO ]; then
  git clone https://github.com/lorebianchi98/Talk2DINO.git
fi
cd Talk2DINO

# Create env only if missing
if ! conda env list | grep -q '^talk2dino '; then
  conda create -y --name talk2dino python=3.10 -c conda-forge
fi
conda activate talk2dino

# PyTorch 2.1 + cu118 (matches README MMCV interface)
pip install torch==2.1.0 torchvision==0.16.0 torchaudio==2.1.0 --index-url https://download.pytorch.org/whl/cu118

pip install -r requirements.txt
pip install -U openmim
mim install mmengine
pip install mmcv-full==1.7.2 -f https://download.openmmlab.com/mmcv/dist/cu118/torch2.1.0/index.html
pip install mmsegmentation==0.30.0
pip install yapf==0.40.1  # avoid mmcv yapf incompat

echo "=== VERIFY ==="
python -c "import torch; print('torch', torch.__version__, 'cuda', torch.cuda.is_available())"
python -c "import mmcv; print('mmcv', mmcv.__version__)"
python -c "import mmseg; print('mmseg', mmseg.__version__)"
echo SETUP_DONE
