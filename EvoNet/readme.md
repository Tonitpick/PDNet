

# Physics-Guided Evolution Network (Evo-Net) for Spatiotemporal Forecasting

This repository contains the official PyTorch implementation of the **Evo-Net**, as described in the paper submitted to **IJCAI 202X**.

## 1. Introduction

**Evo-Net** is a deep learning framework designed for high-resolution spatiotemporal forecasting (e.g., meteorological downscaling). It integrates physical priors (such as wind fields) with a dual-branch evolution architecture to model both **motion flow** and **intensity evolution**.

### Key Features
* **Dual-Branch U-Net**: Separates motion estimation and intensity reconstruction.
* **Physics Adapter**: Incorporates mean wind fields to guide the initial motion estimation.
* **Bidirectional Advection**: Utilizes forward and backward warping schemes to ensure temporal consistency.
* **Uncertainty-Weighted Loss**: Automatically balances reconstruction, smoothness, and sparsity constraints.


## 2. Project Structure

The code is organized as follows:

```text
.
├── main.py                 # Entry point for training
├── model.py                # High-level Evo_Net wrapper (Physics Adapter + Fusion)
├── evolution_network.py    # Backbone U-Net architecture
├── dataset.py              # ERA5 Data loader and preprocessing
├── solver.py               # Training and validation loops
├── utils.py                # Loss functions, EMA, logging, and checkpoint utilities
└── README.md               # This file

```

## 3. Environment Requirements

The code is implemented in Python using PyTorch. To reproduce the environment:

* Python 3.8+
* PyTorch 1.8+ (tested on 1.10)
* NumPy
* NetCDF4 (for data reading)

Install dependencies via pip:

```bash
pip install torch numpy netCDF4

```

## 4. Data Preparation

The model expects data in **NetCDF (.nc)** format.

### Directory Layout

By default, the script looks for data in the `./data` folder. You can configure this via command line arguments.

```text
./data/
  ├── data.nc          # Main variable data (e.g., precipitation, wind, etc.)
  └── DEM/
      └── no2.nc       # Digital Elevation Model (Elevation data)

```

### Data Format Specs (`dataset.py`)

* **`data.nc`**:
* Must contain a variable named `'data'`.
* Expected shape: `[15, T, H, W]` (concatenated variables) or `[3, 5, T, H, W]` (before concatenation).
* The model assumes 15 input channels (e.g., multi-level meteorological variables).


* **`no2.nc` (DEM)**:
* Must contain a variable named `'elevation'`.
* Used to generate topographic masks.



## 5. Training

To train the model from scratch, run `main.py`.

### Basic Usage

```bash
python main.py --batch_size 64 --epochs 200 --data_folder ./data

```

### Key Arguments

* `--var_data`: Filename of the input NetCDF file (default: `data.nc`).
* `--dem_path`: Folder containing the DEM file (default: `./data/DEM`).
* `--nt`: Number of time steps in the input sequence (default: `3`).
* `--nx`, `--ny`: Spatial dimensions for cropping (default: `18`, `32`).
* `--lr`: Learning rate (default: `2e-4`).
* `--save_name`: Prefix for saved checkpoints (default: `evo_model`).

### Outputs

* **Logs**: Training logs are saved to `./logs/log.txt`.
* **Checkpoints**: Model weights are saved as `./logs/evo_model_latest.pth` and `./logs/evo_model_best.pth`.

## 6. Method Overview

The `Evo_Net` class (in `model.py`) performs the following steps during the forward pass:

1. **Physics Prior**: Extracts U/V wind components from specific input channels (`u_idxs=[3,8,13]`, `v_idxs=[4,9,14]`) to compute a base motion field.
2. **Evolution Prediction**: Feeds inputs, DEM, and time embeddings into the `Evolution_Network` to predict:
* **Motion Residual**: Refines the physics-based motion.
* **Intensity**: The raw predicted values.


3. **Bidirectional Advection**: Warps the input frames (Time `t`) forward and the target frames (Time `t+2`) backward using the predicted motion.
4. **Fusion**: Combines forward and backward results for the final prediction at Time `t+1`.

## 7. License

This project is released under the MIT License.
