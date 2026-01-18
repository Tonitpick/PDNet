import os
import torch
import numpy as np
import netCDF4 as nc
from torch.utils.data import Dataset, Sampler


class ERA5Dataset(Dataset):
    def __init__(self, args, mode="train"):
        self.var_file = os.path.join(args.data_folder, args.var_data)
        self.dem_path = os.path.join(args.dem_path, "no2.nc")
        self.mode = mode

        self.nx, self.ny = args.nx, args.ny
        self.nt = args.nt

        # Load Data
        with nc.Dataset(self.var_file, 'r') as f:
            self.var_data = f.variables['data'][:].astype('float32')  # [3, 5, T, H, W]
            self.var_data = np.concatenate(self.var_data, axis=0)  # [15, T, H, W]

        with nc.Dataset(self.dem_path, 'r') as f:
            dem = np.flipud(f.variables['elevation'][:])
            self.dem_mask = (~np.isnan(dem)).astype(np.float32)
            self.dem_data = np.nan_to_num(dem, nan=0.0)

        # Generate Indices
        nt_data, nx_data, ny_data = self.var_data.shape[-3:]
        self.indices = self._make_grid(nt_data, nx_data, ny_data, args.step_xy, args.step_t)

    def _make_grid(self, nt_d, nx_d, ny_d, step_xy, step_t):
        x_rng = np.arange(0, nx_d - self.nx + 1, step_xy)
        y_rng = np.arange(0, ny_d - self.ny + 1, step_xy)
        t_rng = np.arange(0, nt_d - self.nt + 1, step_t)

        # Simple split: 900 days train, 100 days valid
        cycle, limit = 1000, 900
        if self.mode == "train":
            t_rng = [t for t in t_rng if (t % cycle) < limit]
        elif self.mode == "valid":
            t_rng = [t for t in t_rng if (t % cycle) >= limit]

        if len(x_rng) == 0: x_rng = [0]
        if len(y_rng) == 0: y_rng = [0]

        grid = np.stack(np.meshgrid(t_rng, x_rng, y_rng, indexing='ij'), axis=-1)
        return grid.reshape([-1, 3])

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, idx):
        t, x, y = self.indices[idx]

        # Crop
        var = self.var_data[:, t:t + self.nt, x:x + self.nx, y:y + self.ny]
        dem = self.dem_data[x:x + self.nx, y:y + self.ny][np.newaxis, ...]
        mask = self.dem_mask[x:x + self.nx, y:y + self.ny][np.newaxis, ...]

        # Time Embedding
        norm_time = 2 * np.pi * (t % 365) / 365.0
        time_map = np.zeros((2, self.nx, self.ny), dtype=np.float32)
        time_map[0] = np.sin(norm_time)
        time_map[1] = np.cos(norm_time)

        # Tensors: Input=[T0, T2], Target=[T1]
        inp = np.stack([var[:, 0], var[:, 2]], axis=1)
        tgt = var[:, 1:2]

        return [torch.from_numpy(x) for x in [inp, tgt, dem, mask, time_map]]