#!/bin/bash
# Download DUO (Detecting Underwater Objects) dataset
set -e
source ~/miniconda3/etc/profile.d/conda.sh
conda activate base
pip install -q gdown 2>/dev/null || true

mkdir -p ~/marine/data
cd ~/marine/data

if [ -d DUO/images ]; then echo "DUO already present"; exit 0; fi

# DUO official Google Drive (from https://github.com/chongweiliu/DUO README)
gdown --fuzzy 'https://drive.google.com/file/d/1w-bWevH7jFs7A1bIBlAOvXOxe2OFSHHs/view?usp=sharing' -O DUO.zip

unzip -q DUO.zip -d .
ls -la
find . -maxdepth 3 -type d | head -20
echo DOWNLOAD_DONE
