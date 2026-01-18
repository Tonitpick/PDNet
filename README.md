
# Deep Learning Framework for Spatiotemporal Forecasting

This repository contains the official implementation of the two-stage framework described in the paper submitted to **IJCAI 202X**.

## 1. Overview

Our framework addresses the challenge of high-resolution meteorological downscaling through a coarse-to-fine strategy. The project is divided into two independent but coupled stages:

* **Stage 1: Physics-Guided Evolution (Evo-Net)**
* Focuses on capturing **motion flow** and **physical evolution** (e.g., advection).
* Uses a dual-branch U-Net guided by wind field priors.
* *Located in:* `./EvoNet/`


* **Stage 2: Generative Refinement (RefineNet)**
* Focuses on **texture recovery** and **high-frequency detail reconstruction**.
* Utilizes a SwinIR backbone with Spatiotemporal Feature Modulation (ST-GFM) and GAN-based losses.
* *Located in:* `./CoarsetoFine/`



## 2. Directory Structure

```text
.
├── EvoNet/      # Code for the Physics-Guided Temporal Downscaling
│   ├── main.py
│   ├── model.py
│   └── README.md       # Detailed instructions for Stage 1
│
├── CoarsetoFine/   # Code for the Coarse-to-Fine Spatial Downscaling
│   ├── main.py
│   ├── models.py
│   └── README.md       # Detailed instructions for Stage 2
│
├── data/               # Shared data folder (recommended)
└── README.md           # This file

```

## 3. Environment Setup

Both stages share similar dependencies. You can set up a unified environment for the entire project:

```bash
# Basic requirements
pip install torch numpy netCDF4

# Optional: Visualization tools if needed
pip install matplotlib cartopy

```

* **Python**: 3.8+
* **PyTorch**: 1.8+ (Tested on 1.10)

## 4. Usage Workflow

To reproduce the results reported in the paper, please follow this pipeline:

### Step 1: Train the Evolution Network

Go to the Stage 1 directory to train the physics-guided backbone. This model learns the global spatiotemporal patterns.

```bash
cd Stage1_EvoNet
python main.py --batch_size 64 --save_name evo_stage1

```

### Step 2: Train the Refinement Network

Go to the Stage 2 directory. This stage takes coarse inputs (or outputs from Stage 1) and refines them using the GAN framework.

```bash
cd ../Stage2_RefineNet
python main.py --batch_size 16 --lr_g 2e-4

```

> **Note**: For detailed data preparation and specific arguments, please refer to the `README.md` file inside each sub-directory.

## 5. License

This project is released under the MIT License.


