# ProtoPNet for ISIC 2016 Skin Cancer Classification (PyTorch)

This repository provides a clean PyTorch implementation of **ProtoPNet** for binary skin lesion classification on **ISIC 2016**.

## What is included

- `protopnet_skin/model.py`: ProtoPNet architecture with:
  - ResNet-50 feature extractor
  - Add-on projection layers
  - Learnable prototype vectors
  - Prototype-to-class linear layer
- `protopnet_skin/dataset.py`: ISIC 2016 dataset loader from CSV split files
- `train.py`: end-to-end training script with prototype regularization losses

## Dataset format

Create split CSV files with columns:

- `image`: image file stem or filename
- `label`: `0` (benign) or `1` (malignant)

Example (`train.csv`):

```csv
image,label
ISIC_0000000,0
ISIC_0000001,1
```

## Setup

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Train

```bash
python train.py \
  --train-images /path/to/ISBI2016_ISIC_Part3_Training_Data \
  --val-images /path/to/ISBI2016_ISIC_Part3_Test_Data \
  --train-csv /path/to/train.csv \
  --val-csv /path/to/val.csv \
  --batch-size 16 \
  --epochs 20 \
  --device cuda
```

Saved checkpoints:

- `checkpoints/best_protopnet.pt`
- `checkpoints/last_protopnet.pt`
