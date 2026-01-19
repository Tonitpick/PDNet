# PDNet: Official Implementation

This repository contains the source code for the paper **"PDNet: A Physics-Embedded Generative Framework for Cross-Variable Precipitation Downscaling"**, submitted to **IJCAI 2026**.

> **Note**: Due to the massive size of the training datasets (ERA5, CMIP6) and model checkpoints, this repository contains **source code only**. The pre-trained weights and data are not included in this submission.

## 📂 Project Structure

The framework is organized into two sequential stages as described in the paper.

```text
.
├── Stage1/                       # [Stage 1] Physics-Guided Temporal Downscaling
│   ├── main.py                   # Entry point for training Stage 1
│   ├── model.py                  # EvoNet wrapper (Physics Adapter + Fusion)
│   ├── evolution_network.py      # Core Dual-Branch U-Net architecture
│   ├── dataset.py                # Data loader for ERA5 input (15 prognostic vars)
│   ├── solver.py                 # Training/Validation loops & Motion constraints
│   └── utils.py                  # Loss functions (Smoothness/Sparsity)
│
├── Stage2/                 # [Stage 2] Coarse-to-Fine Spatial Downscaling
│   ├── main.py                   # Entry point for training Stage 2
│   ├── models.py                 # Core Architectures: SwinIR, ST-GFM, RefineNet
│   ├── layers.py                 # Basic blocks (DoubleConv, NoiseProjector)
│   ├── dataset.py                # Data loader for Paired LR/HR data
│   └── solver.py                 # GAN training logic (RaGAN + Gradient Loss)
│
├── data                         # (Placeholder) Directory for NetCDF data
└── README.md

```
## 🛠️ Environment Dependencies

The code is built on **PyTorch**. Key dependencies include:

* `python >= 3.8`
* `torch >= 1.8.0`
* `numpy`
* `netCDF4` (for data IO)

## 🚀 Training Workflow

Although data is not provided, the following commands illustrate how the modules are trained sequentially:

**1. Train the Temporal Evolution Network (Stage 1)**

```bash
cd Stage1
python main.py --batch_size 32 --save_name evo_stage1
```

**2. Train the Spatial Network (Stage 2)**

```bash
cd ../Stage2
python main.py --batch_size 32 --lr_g 2e-4

```

## 📄 License

This project is released under the **MIT License**.