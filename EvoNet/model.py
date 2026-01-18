import torch
import torch.nn as nn
from EvoNet.net.utils import warp, make_grid, dewarp
from EvoNet.net.evolution_network import Evolution_Network


class Evo_Net(nn.Module):
    def __init__(self, configs):
        super(Evo_Net, self).__init__()
        self.configs = configs
        self.pred_length = self.configs.pre_len

        # Inputs: 30 (Meteo) + 1 (DEM) + 1 (Mask) + 2 (Time) = 34
        self.context_channels = 4
        evo_in_channels = 15 * 2 + self.context_channels
        motion_channels = self.pred_length * 2

        self.evo_net = Evolution_Network(
            n_channels=evo_in_channels,
            n_classes=self.pred_length * 15,
            motion_channels=motion_channels,
            base_c=32
        )
        self._zero_init_context_weights()

        # Physics Adapter: Maps 6 wind channels (3 levels U/V) to 2D motion
        self.wind_adapter = nn.Conv2d(6, 2, kernel_size=1, bias=False)
        nn.init.constant_(self.wind_adapter.weight, 0.05)

        self.grid = make_grid(torch.zeros(1, 1, configs.nx, configs.ny))
        self.u_idxs = [3, 8, 13]
        self.v_idxs = [4, 9, 14]

    def forward(self, input_frames, dem, dem_mask, time_map):
        batch, num_vars, _, height, width = input_frames.shape

        # 1. Physics Prior (Mean Wind)
        mean_frames = input_frames.mean(dim=2)
        u_layers = mean_frames[:, self.u_idxs, :, :]
        v_layers = mean_frames[:, self.v_idxs, :, :]
        physics_wind = torch.cat([u_layers, v_layers], dim=1)

        base_motion = self.wind_adapter(physics_wind)
        base_motion = base_motion.unsqueeze(1).repeat(1, self.pred_length, 1, 1, 1)
        base_motion = base_motion.reshape(batch, self.pred_length * 2, height, width)

        # 2. Network Prediction
        flat_inputs = input_frames.view(batch, -1, height, width)
        evo_input = torch.cat([flat_inputs, dem, dem_mask, time_map], dim=1)
        intensity, motion_residual = self.evo_net(evo_input)

        # 3. Final Motion
        final_motion = (base_motion + motion_residual).reshape(batch, self.pred_length, 2, height, width)
        intensity_ = intensity.reshape(batch, self.pred_length, num_vars, height, width)

        # 4. Bidirectional Advection
        grid = self.grid.repeat(batch, 1, 1, 1)
        first = input_frames[:, :, 0, :, :]
        last = input_frames[:, :, 1, :, :]

        forward_results, backward_results = [], []

        for i in range(self.pred_length):
            curr_motion = final_motion[:, i]
            curr_int = intensity_[:, i]

            fwd_list, bwd_list = [], []
            for v in range(num_vars):
                v_first = first[:, v:v + 1]
                v_last = last[:, v:v + 1]
                v_int = curr_int[:, v:v + 1]

                # Fwd: Warp(t) + S
                fwd = warp(v_first, curr_motion, grid, mode="bilinear", padding_mode="border") + v_int
                fwd_list.append(fwd)

                # Bwd: Warp(t+2, -v) - S
                bwd = v_last - v_int
                bwd = dewarp(bwd, curr_motion, grid, mode="bilinear", padding_mode="border")
                bwd_list.append(bwd)

            forward_results.append(torch.cat(fwd_list, dim=1))
            backward_results.append(torch.cat(bwd_list, dim=1))

        # 5. Fusion
        mid_preds = [(f + b) / 2 for f, b in zip(forward_results, backward_results)]
        return torch.cat(mid_preds, dim=1), final_motion, intensity_

    def _zero_init_context_weights(self):
        for m in self.evo_net.inc.modules():
            if isinstance(m, nn.Conv2d):
                if m.weight.shape[1] > 30:
                    with torch.no_grad():
                        m.weight[:, 30:, :, :].zero_()
                break