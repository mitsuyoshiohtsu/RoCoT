# RoCoT: Robust Co-Training for Noisy Semantic Segmentation

RoCoT is a PyTorch implementation of a **"A Robust Co-Training Framework to Handle Noisy Labels for Remote Sensing Image Segmentation"**.
The method is designed for **remote sensing (RS) pixel-wise prediction tasks**, such as land-cover and building segmentation, where annotations are often **coarse, weak, or noisy**.
The framework jointly trains two segmentation networks and incorporates a **trainable pixel-wise filtering mechanism** to reduce the influence of uncertain or noisy labels during training.

This repository provides the **core training and evaluation code** used in our experiments, together with dataset utilities and reproducible evaluation protocols.

---

## Abstract (condensed)

Learning robust semantic segmentation models from noisy labels is a critical challenge in remote sensing.
High-quality pixel-wise annotations are expensive to obtain, while large-scale datasets often contain label noise due to coarse annotation, temporal mismatch, or sensor limitations.

We propose a **robust co-training framework for semantic segmentation** that integrates a **trainable filtering mechanism** to mitigate the negative impact of noisy labels. The main contributions are:

1. A **trainable pixel-wise filter** that identifies uncertain regions during training.
2. A **weighted multi-loss formulation** that adaptively down-weights unreliable pixels.
3. A **collaborative update strategy** where two co-trained networks exchange information to refine filtering decisions.

We evaluate the approach on the DeepGlobe land-cover dataset, a self-constructed mangrove dataset, and the Massachusetts building dataset, demonstrating improved robustness compared to several noise-robust baselines.

---

## Key features

- Dual-network **co-training** framework for noisy semantic segmentation.
- **Trainable filtering gate** that modulates pixel contributions to the loss.
- Co-teaching-style loss design with gated regularization.
- Patch-based / tiled inference for large remote-sensing images.
- Dataset utilities compatible with **DeepGlobe-style metadata layouts**.
- Evaluation using **dataset-level confusion matrix accumulation** (mIoU, Dice).

---

## Requirements

Minimum tested environment (exact versions should be pinned for full reproducibility):

- Python ≥ 3.8
- PyTorch (GPU recommended)
- torchvision
- numpy
- tqdm
- ml-collections
- torchmetrics
- segmentation-models-pytorch
- albumentations
- pandas
- scikit-learn
- rasterio
- transformers (optional, only required if enabled in configs)

---

### Installation

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

---

## Repository layout

The repository is organized as follows:

## Repository Structure

```text
.
├── train.py                # Co-training entry point 
├── evaluate.py             # Validation / tiled inference 
├── main.sh                 # Training launcher 
│ 
├── tile_id/                # Dataset split files 
│   ├── train.txt 
│   ├── crossvali.txt 
│   └── test.txt 
│ 
├── utils/ 
│   ├── data_loading_deepglobe.py 
│   ├── gatedcrf.py 
│   ├── loss_coteaching.py 
│   └── transforms.py 
│ 
└── checkpoints/            # Model checkpoints (ignored by git)
```

- `train.py` implements the robust co-training framework.
- `evaluate.py` provides validation and tiled inference utilities.
- `tile_id/` contains predefined train / validation / test splits.
- `utils/` includes dataset loading, loss functions, and data transforms.
- `checkpoints/` is created automatically during training and is not tracked by git.

---

## Dataset downloading (DeepGlobe)

This codebase is designed to work with the **DeepGlobe Land Cover Classification Dataset**.
The dataset is expected to be placed **one directory above the repository root**, at `../deepglobe`.

```bash
bash download.sh
```

---

## Training

Once the dataset is prepared, training can be started with:

```bash
bash main.sh
```

By default, this will:

- load the DeepGlobe dataset from ../deepglobe
- train two DeepLabV3+ models using the proposed robust co-training strategy
- save checkpoints under ./checkpoints/

### Citation

```
@ARTICLE{10976438,
  author  = {Otsu, Mitsuyoshi and Zhou, Jun and Han, Bo and Accad, Arnon and Pan, Shirui},
  journal = {IEEE Transactions on Geoscience and Remote Sensing},
  title   = {A Robust Co-Training Framework to Handle Noisy Labels for Remote Sensing Image Segmentation},
  year    = {2025},
  volume  = {63},
  pages   = {1--14},
  doi     = {10.1109/TGRS.2025.3563922}
}
```

### License
This project is released under the MIT License.