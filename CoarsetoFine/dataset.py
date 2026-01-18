import os
import torch
import numpy as np
import netCDF4 as nc
from torch.utils.data import Dataset, Sampler


class GANRefineDataset(Dataset):
    def __init__(self, args, mode="train"):
        self.var_file = os.path.join(args.data_folder, args.var_data)
        self.pre_file = os.path.join(args.data_folder, args.pre_data)
        self.dem_path = os.path.join(args.data_folder, "dem.nc")  # Low Res
        self.h_dem_path = os.path.join(args.data_folder, "dem_high.nc")  # High Res
        self.region_path = os.path.join(args.data_folder, "region_map.npy")

        self.nx, self.ny = args.nx, args.ny
        self.nt = args.nt
        self.mode = mode

        # 1. Load Data Headers & Metadata
        with nc.Dataset(self.var_file, 'r') as f:
            self.limit_len = len(f.variables['time'])
            if self.mode == 'train': self.limit_len = min(self.limit_len, 20000)

            # Load Quality Flags
            self.quality_flag = f.variables['quality_flag'][:self.limit_len].astype(np.float32)

        # 2. Time Encoding
        self.time_sin, self.time_cos = self._precompute_time_emb(self.limit_len)

        # 3. Load Main Data (Climate)
        self.var_data = self._read_nc(self.var_file, 'data')[:, :self.limit_len]  # [45, T, H, W]

        # 4. Load Target (Precipitation)
        pre_raw = self._read_nc(self.pre_file, 'pre')  # [T, Lat, Lon]
        if pre_raw.ndim == 3: pre_raw = pre_raw[np.newaxis, ...]
        self.pre_data = pre_raw[:, :self.limit_len]  # [1, T, H, W]
        self.mask = (self.pre_data != -9999.0).astype(np.float32)

        # 5. Load DEMs
        self.dem_data = self._read_nc(self.dem_path, 'elevation', expand=True)
        self.h_dem_data = self._read_nc(self.h_dem_path, 'elevation', expand=True)

        # 6. Load Region Map
        if os.path.exists(self.region_path):
            self.region_map = np.load(self.region_path).astype(np.int64)
            self.region_map = np.flipud(self.region_map)
        else:
            self.region_map = np.zeros((18, 32), dtype=np.int64)

        # Scale factor for High Res cropping
        self.scale_xy = self.pre_data.shape[-1] / self.var_data.shape[-1]

        # Generate Indices
        self.indices = self._make_grid(args.step_xy, args.step_t)

    def __getitem__(self, idx):
        t_id, x_id, y_id = self.indices[idx]

        # --- A. Low Res Inputs ---
        # 1. Climate (45)
        clim_crop = self.var_data[:, t_id: t_id + self.nt, x_id: x_id + self.nx, y_id: y_id + self.ny]
        clim_flat = clim_crop.reshape(-1, self.nx, self.ny)  # [45, H, W]

        # 2. DEM (1)
        dem_crop = self.dem_data[:, x_id: x_id + self.nx, y_id: y_id + self.ny]

        # 3. Time (2)
        mid_t = t_id + self.nt // 2
        time_crop = np.zeros((2, self.nx, self.ny), dtype=np.float32)
        time_crop[0] = self.time_sin[mid_t]
        time_crop[1] = self.time_cos[mid_t]

        # 4. Flags (3)
        flags = self.quality_flag[t_id: t_id + self.nt]
        flag_crop = np.broadcast_to(flags[:, None, None], (self.nt, self.nx, self.ny))

        # 5. Region (6) - One Hot
        reg_idx = self.region_map[x_id: x_id + self.nx, y_id: y_id + self.ny]
        reg_onehot = np.eye(6)[reg_idx].transpose(2, 0, 1).astype(np.float32)

        # Concatenate All: 45 + 1 + 6 + 3 + 2 = 57 Channels
        final_input = np.concatenate([clim_flat, dem_crop, reg_onehot, flag_crop, time_crop], axis=0)

        # --- B. High Res Targets ---
        # Coordinates mapping
        hx, hnx = int(x_id * self.scale_xy), int(self.nx * self.scale_xy)
        hy, hny = int(y_id * self.scale_xy), int(self.ny * self.scale_xy)

        h_dem_crop = self.h_dem_data[:, hx:hx + hnx, hy:hy + hny]

        pre_crop = self.pre_data[:, mid_t, hx:hx + hnx, hy:hy + hny]
        mask_crop = self.mask[:, mid_t, hx:hx + hnx, hy:hy + hny]
        pre_crop[mask_crop == 0] = 0.0

        return [torch.from_numpy(x).float() for x in [final_input, h_dem_crop, pre_crop, mask_crop]]

    def _read_nc(self, path, var_name, expand=False):
        with nc.Dataset(path, 'r') as f:
            data = f.variables[var_name][:].astype(np.float32)
            if var_name == 'elevation': data = np.flipud(data)
            data = np.nan_to_num(data, nan=0.0)
            if expand and data.ndim == 2: data = data[np.newaxis, ...]
        return data

    def _precompute_time_emb(self, length):
        # Simplified time embedding (Day of Year)
        days = np.arange(length) % 365
        norm = 2 * np.pi * days / 365.0
        return np.sin(norm).astype(np.float32), np.cos(norm).astype(np.float32)

    def _make_grid(self, step_xy, step_t):
        nt, nx, ny = self.var_data.shape[1:]
        x_r = np.arange(0, nx - self.nx + 1, step_xy)
        y_r = np.arange(0, ny - self.ny + 1, step_xy)
        t_r = np.arange(0, nt - self.nt + 1, step_t)

        # Simple Train/Val split logic
        cycle = 1000
        if self.mode == 'train':
            t_r = [t for t in t_r if (t % cycle) < 900]
        else:
            t_r = [t for t in t_r if (t % cycle) >= 900]

        if len(x_r) == 0: x_r = [0]
        if len(y_r) == 0: y_r = [0]

        grid = np.stack(np.meshgrid(t_r, x_r, y_r, indexing='ij'), axis=-1)
        return grid.reshape([-1, 3])

    def __len__(self):
        return len(self.indices)