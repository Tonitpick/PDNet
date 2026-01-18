# Generative Spatiotemporal Refinement Network (Stage 2)

This repository contains the implementation of the **Stage 2: Refinement Module** for the spatiotemporal downscaling framework submitted to **IJCAI 202X**.

## 1. Introduction

While Stage 1 focuses on physical evolution and motion, **Stage 2** aims to reconstruct high-frequency details and correct texture biases using a Generative Adversarial Network (GAN) paradigm.

This stage introduces a cascaded architecture:

1. **Coarse Reconstruction**: A **SwinIR** backbone enhanced with a novel **Spatiotemporal Decoupled Geospatial Feature Modulation (ST-GFM)** module to handle complex meteorological interactions.
2. **Fine Refinement**: A U-Net-based **RefineNet** that injects high-resolution topographic details and residual corrections.
3. **Adversarial Training**: A discriminator ensures the output distribution matches realistic precipitation patterns.

## 2. Project Structure

```text
.
├── main.py             # Entry point for training
├── models.py           # SwinIR, ST-GFM, RefineNet, and Discriminator architectures
├── layers.py           # Basic blocks (DoubleConv, NoiseProjector, etc.)
├── dataset.py          # Data loader for paired Low-Res/High-Res data
├── solver.py           # Training logic and loss calculation
├── utils.py            # EMA, Logger, and Gradient Loss utilities
└── README.md           # This file

```

## 3. Environment Requirements

* Python 3.8+
* PyTorch 1.8+ (CUDA support recommended)
* NetCDF4
* NumPy

Install dependencies:

```bash
pip install torch numpy netCDF4

```

## 4. Data Preparation

The model requires paired low-resolution (input) and high-resolution (target) data in NetCDF format.

### Directory Layout

Expected structure in `./data` (configurable via args):

```text
./data/
  ├── data.nc          # Low-Res Inputs (45 climate variables)
  ├── pre.nc           # High-Res Target (Precipitation)
  ├── dem.nc           # Low-Res Elevation
  ├── dem_high.nc      # High-Res Elevation
  └── region_map.npy   # Region classification map (for ST-GFM)

```

### Input Channels Construction

The `GANRefineDataset` automatically constructs a **57-channel input tensor** for the SwinIR backbone:

* **Channels 0-44**: Climate Variables (from `data.nc`)
* **Channel 45**: Low-Res DEM (from `dem.nc`)
* **Channels 46-51**: Region One-Hot Encoding (from `region_map.npy`)
* **Channels 52-54**: Quality Flags
* **Channels 55-56**: Time Embeddings (Sin/Cos of Day-of-Year)

## 5. Model Architecture

### A. SwinIR with ST-GFM (`models.py`)

We adapt the Swin Transformer for Image Restoration (SwinIR) by inserting **ST-GFM** blocks after each Residual Swin Transformer Block (RSTB).

* **ST-GFM** decouples feature modulation into:
* *Spatial Branch*: Modulates features based on local topography and region types.
* *Mode Branch*: Modulates features based on global quality flags and time.



### B. RefineNet

A lightweight U-Net that takes the upscaled output from SwinIR, concatenates it with High-Res DEM and Climate priors, and predicts a residual map to sharpen details.

## 6. Training

To train the model using Adversarial Loss (GAN) and Gradient Loss:

### Basic Command

```bash
python main.py --batch_size 16 --epochs 200 --data_folder ./data

```

### Key Arguments

* `--lr_g`: Generator learning rate (default: `2e-4`).
* `--lr_d`: Discriminator learning rate (default: `2e-5`).
* `--lambda_adv`: Weight for adversarial loss (default: `0.1`).
* `--nx`, `--ny`: Input patch size (Low-Res). Output size will be `scale * nx`.
* `--resume`: Path to `.pth` checkpoint to resume training.

### Loss Function

The total loss is a weighted sum of:

1. **L1 Loss**: Pixel-wise accuracy.
2. **Gradient Loss**: To preserve spatial gradients and edges.
3. **Adversarial Loss**: To generate realistic high-frequency textures.

## 7. Outputs

* **Logs**: Saved to `./logs/gan_stage2/log.txt`.
* **Checkpoints**: Best model saved as `./logs/gan_stage2/best_model.pth` (contains states for SwinIR, RefineNet, and EMA).

## 8. License

This project is released under the MIT License.