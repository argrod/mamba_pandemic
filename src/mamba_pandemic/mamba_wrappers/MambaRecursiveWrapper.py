"""
Mamba SSM wrapper with dual inference + autoregressive forecasting heads.

Expects the mamba-ssm package to be installed, e.g.:
    pip install --no-build-isolation -e ./mamba

Input shape:  (batch, T, n_compartments)
Outputs:
    - theta_hat : (batch, n_params)                          -- inferred parameters
    - forecast  : (batch, forecast_horizon, n_compartments)  -- future counts
"""

import torch
import torch.nn as nn
from mamba_ssm import Mamba
from mamba_ssm.utils.generation import InferenceParams


class MambaRecursiveWrapper(nn.Module):
    """
    Wraps a stack of Mamba SSM layers with:
      - a linear input projection
      - an inference head  (final hidden state -> theta)
      - an autoregressive forecasting head (step() rollout -> k future steps)

    Each Mamba layer is assigned a layer_idx so InferenceParams can cache
    its (conv_state, ssm_state) separately.

    Args:
        n_compartments  : number of input/output compartments (C)
        n_params        : number of latent parameters to infer
        d_model         : internal model dimension
        n_layers        : number of stacked Mamba blocks
        forecast_horizon: how many future steps to predict (k)
        d_state         : Mamba SSM state size (default 16)
        d_conv          : Mamba conv kernel size (default 4)
        expand          : Mamba expansion factor (default 2)
    """

    def __init__(
        self,
        n_compartments: int,
        n_params: int,
        d_model: int = 64,
        n_layers: int = 4,
        forecast_horizon: int = 10,
        d_state: int = 16,
        d_conv: int = 4,
        expand: int = 2,
    ):
        super().__init__()

        self.forecast_horizon = forecast_horizon
        self.n_compartments = n_compartments
        self.d_model = d_model
        self.n_layers = n_layers

        # --- input projection: compartments -> d_model ---
        self.input_proj = nn.Linear(n_compartments, d_model)

        # --- Mamba backbone ---
        # layer_idx is required so InferenceParams can store each layer's
        # (conv_state, ssm_state) in a separate cache slot
        self.layers = nn.ModuleList([
            Mamba(
                d_model=d_model,
                d_state=d_state,
                d_conv=d_conv,
                expand=expand,
                layer_idx=i,
            )
            for i in range(n_layers)
        ])

        self.norm = nn.LayerNorm(d_model)

        # --- inference head: final timestep hidden state -> theta ---
        self.inference_head = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.GELU(),
            nn.Linear(d_model, n_params),
        )

        # --- forecasting head: d_model hidden state -> next compartment values ---
        # Called once per autoregressive step, so it maps d_model -> C (not k*C)
        self.forecast_head = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.GELU(),
            nn.Linear(d_model, n_compartments),
        )

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _run_backbone(self, h: torch.Tensor, inference_params=None) -> torch.Tensor:
        """
        Run h (B, T, d_model) through all Mamba layers with residual connections.
        If inference_params is provided, each layer caches its state via layer_idx.
        """
        for layer in self.layers:
            h = h + layer(h, inference_params=inference_params)
        return self.norm(h)

    # ------------------------------------------------------------------
    # Forward
    # ------------------------------------------------------------------

    def forward(self, x: torch.Tensor):
        """
        Training-time forward pass.

        Args:
            x : (B, T, C) -- observed compartment counts

        Returns:
            theta_hat : (B, n_params)
            forecast  : (B, forecast_horizon, C)

        The observed sequence is processed in parallel (fast training mode).
        InferenceParams captures the resulting SSM state, which is then used
        to seed an autoregressive rollout for the k forecast steps.
        Each forecast step calls layer.step() internally via seqlen_offset > 0,
        updating conv_state and ssm_state in-place and feeding the previous
        prediction back as the next input.
        """
        B, T, _ = x.shape

        # 1. Project inputs to model dimension
        h_in = self.input_proj(x)                           # (B, T, d_model)

        # 2. Prime the SSM: run the full observed sequence in parallel.
        #    seqlen_offset=0 means layers use the fast parallel scan (training mode).
        #    max_seqlen=T+k allocates enough cache space for the rollout too.
        inference_params = InferenceParams(
            max_seqlen=T + self.forecast_horizon,
            max_batch_size=B,
        )
        h_obs = self._run_backbone(h_in, inference_params)  # (B, T, d_model)

        # 3. Inference head reads from the final observed hidden state
        h_last = h_obs[:, -1, :]                            # (B, d_model)
        theta_hat = self.inference_head(h_last)             # (B, n_params)

        # 4. Autoregressive forecast rollout.
        #    Setting seqlen_offset=T tells each layer: "you've seen T steps,
        #    now call .step() for each new token rather than the parallel scan."
        inference_params.seqlen_offset = T

        forecasts = []
        step_input = x[:, -1, :]                            # seed: last observed (B, C)

        for _ in range(self.forecast_horizon):
            # Project single timestep: (B, C) -> (B, 1, d_model)
            step_h = self.input_proj(step_input.unsqueeze(1))

            # Each layer sees seqlen_offset > 0, so it calls .step() internally,
            # updating its conv_state and ssm_state in-place from the cache.
            step_out = self._run_backbone(step_h, inference_params)  # (B, 1, d_model)

            # Predict the next compartment values from the updated hidden state
            y_next = self.forecast_head(step_out[:, 0, :])  # (B, C)
            forecasts.append(y_next)

            # Autoregressive: feed this prediction back as the next input
            step_input = y_next
            inference_params.seqlen_offset += 1

        forecast = torch.stack(forecasts, dim=1)            # (B, k, C)

        return theta_hat, forecast