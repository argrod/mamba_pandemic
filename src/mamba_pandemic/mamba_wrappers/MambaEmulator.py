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
        Number of input dimensions (e.g. S, I, R, D).
    n_outputs : int
        Number of outputs.
    n_params : int | None
        Number of conditioning parameters (pandemic model parameters). If None
        provided, model will not be conditioned on a prior system.
    n_input_steps : int, optional
        Number of input timesteps expected by model (number of steps used to
        condition the predictions). Defaults to 1.
    n_output_steps : int, optional
        Number of output timesteps (i.e. how many steps ahead should model
        predict). Defaults to 1.
    d_model : int, optional
        Internal model dimension.
    n_layers : int, optional
        Number of stacked Mamba blocks.
    d_state : int, optional
        Mamba SSM state size, default 16.
    d_conv : int, optional
        Mamba convolutional kernel size, default 4.
    expand : int, optional
        Mamba expansion factor, default 2.
    constrain_positive : bool, optional
        Option to constrain output to positive only (if using counts or
        proportion data). Defaults to False.
    """

    def __init__(
        self,
        n_compartments: int,
        n_outputs: int,
        n_params: int | None,
        n_input_steps: int = 1,
        n_output_steps: int = 1,
        d_model: int = 64,
        n_layers: int = 4,
        d_state: int = 16,
        d_conv: int = 4,
        expand: int = 2,
        constrain_positive: bool = False,
    ):
        super().__init__()

        self.n_compartments = n_compartments
        self.n_outputs = n_outputs
        self.n_input_steps = n_input_steps
        self.n_output_steps = n_output_steps
        self.n_params = n_params
        self.d_model = d_model
        self.constrain_positive = constrain_positive

        # input projection #
        # project inputs into d_model space for Mamba layers
        self.input_proj = nn.Linear(self.n_compartments * self.n_input_steps, self.d_model)

        # theta projection #
        # project parameter vector of pandemic model inputs to same d_model
        # space to add theta to each timestep as conditioning signal
        if self.n_params is not None:
            self.theta_proj = nn.Linear(self.n_params, self.d_model)
        
        # Mamba layers #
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
        # map hidden state at each timestep back to output space
        output_layers = [nn.Linear(d_model, self.n_outputs * self.n_output_steps)]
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
        inference_params: InferenceParams | None = None,
    ) -> torch.Tensor:
        """
        Pass h through Mamba layers with residual connections. inference_params
        is None during training, populated during generation.
    
        Parameters
        ----------
        h : torch.Tensor
            Input tensor.
        inference_params : InferenceParams | None
            Inference parameters for context calculation during inference.

        Returns
        -------
        torch.Tensor
            Mamba output for given input.
        """
        for layer in self.layers:
            h = h + layer(h, inference_params=inference_params)
        return self.norm(h)

    def _condition(
        self,
        h: torch.Tensor,
        theta: torch.Tensor | None,
    ) -> torch.Tensor:
        """
        Add theta conditioning to h if theta provided. If None, h returned
        unchanged.

        Parameters
        ----------
        h: torch.Tensor
            Model logits.
        theta: torch.Tensor | None
            Conditioning parameters.

        Returns
        -------
        torch.Tensor
            Conditioned model logits (or unchanged if theta is None).
        """
        if theta is None:
            return h
        return h + self.theta_proj(theta).unsqueeze(1)

    def forward(
        self,
        x: torch.Tensor,
        theta: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """
        Teacher-forced forward pass for training.
        
        Model given true counts at each timestep, must predict next step.
        
        Parameters
        ----------
        x : torch.Tensor
            Observed counts, shape [B, T, C]. B = number of trajectories, T =
            timesteps, C = compartments. During training, pass sequence offset
            by one step (x = counts[:, :-1, :] and target = counts[:, 1:, :])
            for parallel scan.
        theta : torch.Tensor | None, optional
            Conditioning parameters, shape [B, s]. Defaults to None.
        
        Returns
        -------
        torch.Tensor
            Predicted counts at each timestep, shape [B, T, C].
        """
        # project counts into model space
        h = self.input_proj(x)

        # project theta to model space ([B,s] to [B,1,s]) and broadcast across
        # timesteps ([B,1,s] to [B,T,s])
        h = self._condition(h, theta)

        # run through Mamba layers
        h = self._run_backbone(h)

        # project to output space at each timestep
        y_hat = self.output_proj(h) # [B, T, C]
        # resize for number of output steps
        batch_size = y_hat.shape[0]
        y_hat = y_hat.reshape(batch_size, self.n_output_steps, -1)

        return y_hat

    def rollout(
        self,
        x0: torch.Tensor,
        n_steps: int,
        theta: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """
        Differentiable autoregressive rollout for training. Retains computation
        graph (unlike generate()) for training. Does not use teacher forcing
        (unlike forward()) so each step conditioned on model's own previous
        prediction.

        Parameters
        ----------
        x0 : torch.Tensor
            Initial conditions (single timestep seed).
        n_steps : int
            Number of steps to roll out.
        theta : torch.Tensor | None, optional
            Conditioning parameters. Defaults to None.

        Returns
        -------
        torch.Tensor
            Predicted trajectory.
        """
        # # prime SSM state from x0, seqlen_offset stays 0
        # inference_params = InferenceParams(
        #     max_seqlen=1 + n_steps,
        #     max_batch_size=x0.shape[0],
        # )

        # h0 = self.input_proj(x0)
        # h0 = self._condition(h0, theta)
        # inference_params.seqlen_offset = 1

        # autoreg rollout with gradients through each step
        predictions = []
        context = x0
        # step_input = x0[:, -1, :]

        for _ in range(n_steps):
            h = self.input_proj(context)
            h = self._condition(h, theta)
            h = self._run_backbone(h)
            # h_step = self._condition(self.input_proj(step_input.unsqueeze(1)), theta)
            # h_out = self._run_backbone(h_step, inference_params)
            y_next = self.output_proj(h[:, -1, :])
            predictions.append(y_next)

            # append prediction to context for next iteration
            context = torch.cat(
                [context, y_next.unsqueeze(1)], dim=1
            )
            # inference_params.seqlen_offset += 1

        return torch.stack(predictions, dim=1)

    # autoreg generation (inference)
    @torch.no_grad()
    def generate(
        self,
        n_steps: int,
        x0: torch.Tensor,
        theta: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """
        Autoregressively generate trajectory, conditioned on theta if provided.
        If not provided, sequences are generated without theta conditioning and
        on state space only.
        
        If seed sequence provided, SSM is primed by running seed through in
        parallel then generating from end of seed. If no seed provided,
        generation starts from learned state with zero input.
        
        Parameters
        ----------
        n_steps : int
            Number of steps to generate.
        x0 : torch.Tensor
            Starting point for count generation. If T_s = 1, treated as initial
            conditions only. If T_s > 1, used to prime SSM state before
            generation.
        theta : torch.Tensor | None, optional
            Conditioning parameters, shape [B, s]. Deafults to None.
        
        Returns
        -------
        torch.Tensor
            Predicted count trajectory.
        """
        if theta is not None:
            B = theta.shape[0]
        else:
            B = x0.shape[0]
        T_s = x0.shape[1]
        if theta is not None:
            h_theta = self.theta_proj(theta).unsqueeze(1) # [B,1,d_model]

        # Allocate cache for the full sequence length
        inference_params = InferenceParams(
            max_seqlen=T_s + n_steps,
            max_batch_size=B,
        )

        # prime the SSM state with the seed if provided
        if T_s > 1:
            if theta is not None:
                h_seed = self.input_proj(x0) + h_theta
            else:
                h_seed = self.input_proj(x0)    # [B,T_s,d_model]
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
            if theta is not None:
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
