"""
Mamba SSM emulator wrapper.

Generate time series of compartment counts to emulate pandemic model (e.g.).

Authors: Aran Garrod <aran.garrod@stfc.ac.uk>
Date: Mar 2026
"""

import torch
import torch.nn as nn
from mamba_ssm import Mamba
from mamba_ssm.utils.generation import InferenceParams

class MambaEmulator(nn.Module):
    """
    Wrap stack of Mamba layers with
        - linear input projection
        - an inference head (final hidden state -> θ)
        - a forecasting head (per-timestep hidden state -> next k steps)

    Parameters
    ----------
    n_compartments : int
        Number of output dimensions (e.g. S, I, R, D).
    n_params : int
        Number of conditioning parameters (pandemic model parameters).
    d_model : int, Optional
        Internal model dimension.
    n_layers : int, Optional
        Number of stacked Mamba blocks.
    d_state : int, Optional
        Mamba SSM state size, default 16.
    d_conv : int, Optional
        Mamba convolutional kernel size, default 4.
    expand : int, Optional
        Mamba expansion factor, default 2.
    """

    def __init__(
        self,
        n_compartments: int,
        n_params: int,
        d_model: int = 64,
        n_layers: int = 4,
        d_state: int = 16,
        d_conv: int = 4,
        expand: int = 2,
        constrain_positive: bool = True,
    ):
        super().__init__()

        self.n_compartments = n_compartments
        self.n_params = n_params
        self.d_model = d_model
        self.constrain_positive = constrain_positive

        # input projection #
        # project observed compartment counts into d_model space to go into
        # Mamba layers
        self.input_proj = nn.Linear(self.n_compartments, self.d_model)

        # theta projection #
        # project parameter vector of pandemic model inputs to same d_model
        # space to add theta to each timestep as conditioning signal
        self.theta_proj = nn.Linear(self.n_params, self.d_model)
        
        # mamba #
        # ----- #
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

        # output projection #
        # ----------------- #
        # map hidden state at each timestep back to compartment space
        output_layers = [nn.Linear(d_model, self.n_compartments)]
        if self.constrain_positive:
            # TODO: temporary fix for testing on sine waves
            output_layers.insert(0, nn.GELU())
            output_layers.insert(0, nn.Linear(d_model, d_model))
            output_layers.append(nn.Softplus()) # ensure non-negative
            print("Adding Softplus layer")
        self.output_proj = nn.Sequential(*output_layers)

    def _run_backbone(
        self,
        h: torch.Tensor,
        inference_params=None
    ) -> torch.Tensor:
        """
        Pass h through Mamba layers with residual connections. inference_params
        is None during training, populated during generation.
        """
        for layer in self.layers:
            h = h + layer(h, inference_params=inference_params)
        return self.norm(h)

    def forward(
        self,
        theta: torch.Tensor,
        x: torch.Tensor,
    ) -> torch.Tensor:
        """
        Teacher-forced forward pass for training.
        
        Model given true counts at each timestep, must predict next step.
        
        Parameters
        ----------
        theta : torch.Tensor
            Conditioning parameters, shape [B, s].
        x : torch.Tensor
            Observed counts, shape [B, T, C]. T = timesteps, C = compartments.
            During training, pass sequence offset by one step (x = counts[:,
            :-1, :] and target = counts[:, 1:, :]) for parallel scan.
        
        Returns
        -------
        torch.Tensor
            Predicted counts at each timestep, shape [B, T, C].
        """
        # project counts into model space
        h = self.input_proj(x)

        # project theta to model space ([B,s] to [B,1,s]) and broadcast across
        # timesteps ([B,1,s] to [B,T,s])
        h = h + self.theta_proj(theta).unsqueeze(1)

        # run through Mamba layers
        h = self._run_backbone(h)

        # project back to compartment space at each timestep
        y_hat = self.output_proj(h) # [B, T, C]

        return y_hat

    # autoreg generation (inference)
    @torch.no_grad()
    def generate(
        self,
        theta: torch.Tensor,
        n_steps: int,
        x0: torch.Tensor,
    ) -> torch.Tensor:
        """
        Autoregressively generate count trajectory conditioned on theta.
        
        If seed sequence provided, SSM is primed by running seed through in
        parallel then generating from end of seed. If no seed provided,
        generation starts from learned state with zero input.
        
        Parameters
        ----------
        theta : torch.Tensor
            Conditioning parameters, shape [B, s].
        n_steps : int
            Number of steps to generate.
        x0 : torch.Tensor
            Starting point for count generation. If T_s = 1, treated as initial
            conditions only. If T_s > 1, used to prime SSM state before
            generation.
        
        Returns
        -------
        torch.Tensor
            Predicted count trajectory.
        """
        B = theta.shape[0]
        T_s = x0.shape[1]
        device = theta.device
        h_theta = self.theta_proj(theta).unsqueeze(1) # [B,1,d_model]

        # Allocate cache for the full sequence length
        inference_params = InferenceParams(
            max_seqlen=T_s + n_steps,
            max_batch_size=B,
        )

        # --- Prime the SSM state with the seed if provided ---
        if T_s > 1:
            h_seed = self.input_proj(x0) + h_theta    # [B,T_s,d_model]
            self._run_backbone(h_seed, inference_params)
            # Use the last seed step as the first autoregressive input
            inference_params.seqlen_offset = T_s
        else:
            # No seed: start from zeros
            inference_params.seqlen_offset = 0

        # autoregressive generation
        # first input is always the last step of x0
        step_input = x0[:, -1, :]

        generated = []
        for _ in range(n_steps):
            # Project single step + condition on theta
            h_step = self.input_proj(step_input.unsqueeze(1))  # (B, 1, d_model)
            h_step = h_step + h_theta                           # (B, 1, d_model)

            # Step through the Mamba layers, updating the cached SSM state
            h_out = self._run_backbone(h_step, inference_params)  # (B, 1, d_model)

            # Project to compartment space
            y_next = self.output_proj(h_out[:, 0, :])          # (B, C)
            generated.append(y_next)

            # Feed prediction back as the next input
            step_input = y_next
            inference_params.seqlen_offset += 1

        return torch.stack(generated, dim=1)                    # (B, n_steps, C)
