import torch
import torch.nn as nn
from mamba_ssm import Mamba

class MambaWrapper(nn.Module):
    """
    Wrap stack of Mamba layers with
        - linear input projection
        - an inference head (final hidden state -> θ)
        - a forecasting head (per-timestep hidden state -> next k steps)

    Parameters
    ----------
    n_in_dims : int
        Number of input/output dimensions (C).
    n_params : int
        Number of latent parameters to infer.
    d_model : int
        Internal model dimension.
    n_layers : int
        Number of stacked Mamba blocks.
    forecast_horizon : int
        How many future steps to predict (k).
    d_state : int
        Mamba SSM state size, default 16.
    d_conv : int
        Mamba convolutional kernel size, default 4.
    expand : int
        Mamba expansion factor, default 2.
    """

    def __init__(
        self,
        n_in_dims: int,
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
        self.n_in_dims = n_in_dims
        
        # input projection
        self.input_proj = nn.Linear(n_in_dims, d_model)
        
        # mamba
        self.layers = nn.ModuleList([
            Mamba(
                d_model=d_model,
                d_state=d_state,
                d_conv=d_conv,
                expand=expand,
            )
            for _ in range(n_layers)
        ])

        self.norm = nn.LayerNorm(d_model)
        
        # inference head - final hidden state -> theta
        self.inference_head = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.GELU(),
            nn.Linear(d_model, n_params),
        )
        
        # forecast head - d_model -> next output
        self.forecast_head = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.GELU(),
            nn.Linear(d_model, n_in_dims),
        )

    def _run_backbone(
        self,
        h: torch.Tensor,
        inference_params=None
    ) -> torch.Tensor:
        """
        Run h (n, b, d_model) through all Mamba layers. If in
        """