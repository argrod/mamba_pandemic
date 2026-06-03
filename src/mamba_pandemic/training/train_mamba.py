"""
Training loop for MambaEpiWrapper.

Assumes a PyTorch Dataset that returns:
    counts : (T, C)       — compartment time-series
    theta  : (n_params,)  — ground-truth parameters
    future : (k, C)       — ground-truth future counts for forecasting target

Authors: Aran Garrod <aran.garrod@stfc.ac.uk>
Date last modified: Jun 2026
"""

import yaml
import argparse
import torch
import torch.nn as nn
from uuid import uuid4
from pathlib import Path
from torch.utils.data import (
    DataLoader, Dataset, random_split, Subset,
)

from mamba_pandemic import PACKAGE_ROOT
from mamba_pandemic.mamba_wrappers.MambaEmulator import MambaEmulator
from mamba_pandemic.diagnostics.training_diagnostics import TrainingDiagnostics
from mamba_pandemic.synth_data_gen.gen_timeseries import TrajectoryTransform

DEFAULT_CONFIG = {
    "data": {
        "n_compartments": 4,       # e.g. S, I, R, D
        "n_params": 3,             # e.g. β, γ, μ
    },
    "model": {
        "d_model": 64,
        "n_layers": 4,
        "d_state": 16,
        "d_conv": 4,
        "expand": 2,
    },
    "training": {
        "batch_size": 64,
        "lr": 1e-3,
        "n_epochs": 50,
        "val_fraction": 0.1,
    },
    "misc": {
        "device": "cpu",
        "seed": 42,
    }
}

def parse_arguments():
    Parser = argparse.ArgumentParser()
    Parser.add_argument(
        "-conf",
        "--config",
        type=Path,
        default=None,
        help="Base directory to save experiment files",
    )
    args = Parser.parse_args()

    return args

def load_config(config_path: Path):
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)

    return config

# Loss

def forecast_loss(
    forecast: torch.Tensor,
    future: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Returns forecast_loss (MSE); counts can be log-scaled upstream if desired.
    """
    l_fore = nn.functional.mse_loss(forecast, future)
    return l_fore

# Input scaling

def compute_norm_stats(
    train_set: Subset,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Calculate per-compartment mean and std of log1p(counts). Calculated over
    Subset without loading all into memory at once.

    Parameters
    ----------
    train_set : Subset
        Training subset of data.

    Returns
    -------
    mu : torch.Tensor
        Training subset mean count per compartment.
    sigma : torch.Tensor
        Training subset standard deviation per compartment.
    """
    n_compartments = train_set.dataset[0][0].shape[-1]
    running_sum = torch.zeros(n_compartments)
    running_sq_sum = torch.zeros(n_compartments)
    n_steps_total = 0

    for idx in train_set.indices:
        counts = train_set.dataset[idx][0]
        log_counts = torch.log1p(counts)
        running_sum += log_counts.sum(dim=0)
        running_sq_sum += (log_counts ** 2).sum(dim=0)
        n_steps_total += counts.shape[0]

    mu = running_sum / n_steps_total
    sigma = ((running_sq_sum / n_steps_total) - mu ** 2).sqrt()
    return mu, sigma

# Training / validation steps

def train_epoch(
    model,
    loader: DataLoader,
    optimiser,
    device = "cuda",
    transform : TrajectoryTransform | None = None,
):
    model.train()
    totals = dict(loss=0.)

    for counts, theta in loader:
        counts = counts.to(device)   # (B, T, C)
        theta  = theta.to(device)    # (B, n_params)
        counts_past = counts[:, :-1, :]
        counts_future = counts[:, 1:, :]

        optimiser.zero_grad()
        forecast = model(x=counts_past, theta=theta)

        loss = forecast_loss(forecast, counts_future)
        loss.backward()
        optimiser.step()

        totals["loss"] += loss.item()

    n = len(loader)
    return {k: v / n for k, v in totals.items()}


@torch.no_grad()
def val_epoch(model, loader, device):
    model.eval()
    totals = dict(loss=0.)

    for counts, theta in loader:
        counts = counts.to(device)
        theta  = theta.to(device)
        counts_past = counts[:, :-1, :]
        counts_future = counts[:, 1:, :]

        forecast = model(theta=theta, x=counts_past)
        loss = forecast_loss(forecast, counts_future)

        totals["loss"] += loss.item()

    n = len(loader)
    return {k: v / n for k, v in totals.items()}

# manual training script

def train(dataset, config: dict = DEFAULT_CONFIG):
    torch.manual_seed(config["seed"])
    device = torch.device(config["device"])

    # --- split dataset ---
    n_val = int(len(dataset) * config["val_fraction"])
    n_test = int(len(dataset) * config["test_fraction"])
    n_train = len(dataset) - n_val - n_test
    train_ds, val_ds, test_ds = random_split(dataset, [n_train, n_val, n_test])
    # TODO: add standardisation

    train_loader = DataLoader(train_ds, batch_size=config["batch_size"], shuffle=True)
    val_loader   = DataLoader(val_ds,   batch_size=config["batch_size"], shuffle=False)

    # --- model ---
    model = MambaEmulator(
        n_compartments=config["data"]["n_compartments"],
        n_params=config["data"]["n_params"],
        d_model=config["model"]["d_model"],
        n_layers=config["model"]["n_layers"],
        d_state=config["model"]["d_state"],
        d_conv=config["model"]["d_conv"],
        expand=config["model"]["expand"],
    ).to(device)

    print(f"Model parameters: {sum(p.numel() for p in model.parameters()):,}")

    optimiser = torch.optim.AdamW(model.parameters(), lr=config["lr"])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimiser, T_max=config["n_epochs"]
    )

    # --- training loop ---
    history = []
    for epoch in range(1, config["n_epochs"] + 1):
        tr = train_epoch(model, train_loader, optimiser, device)
        vl = val_epoch(model, val_loader, device)
        scheduler.step()

        history.append({"epoch": epoch, "train": tr, "val": vl})

        print(
            f"Epoch {epoch:3d}/{config['n_epochs']} | "
            f"train loss {tr['loss']:.4f} "
            f"val loss {vl['loss']:.4f} "
        )

    return model, history


class MambaTrainer:
    """
    Trainer class for training Mamba-based models.

    Parameters
    ----------
    config : dict
        Configuration for Mamba training.
    """
    def __init__(
        self,
        config: dict = DEFAULT_CONFIG,
    ):
        self.config = config
        self.device = torch.device(self.config["device"])
        self.run_name = uuid4()
        self.transform = self.config["data"].get("transform", None)
        self.experiment_dir = PACKAGE_ROOT / (
            f"runs/{self.config["experiment_name"]}/{self.run_name}"
        )
        self.experiment_dir.mkdir(parents=True, exist_ok=True)
        print(f"Experiment save location: {self.experiment_dir}")
        compartment_names = self.config["data"].get("compartment_names", None)
        if compartment_names is None:
            compartment_names = [
                f"channel_{x}" for x in range(self.config["data"]["n_compartments"])
            ]
        if self.config["training"].get("diagnostics", False):
            self.diag = TrainingDiagnostics(
                output_dir=self.experiment_dir / "diagnostics",
                compartment_names=self.config["data"]["compartment_names"],
            )
        else: self.diag = None
        
        # model
        self.model = MambaEmulator(
            n_compartments=self.config["data"]["n_compartments"],
            n_params=self.config["data"]["n_params"],
            n_outputs=self.config["data"].get("n_outputs", self.config["data"]["n_compartments"]),
            n_input_steps=self.config["model"].get("n_input_steps", 1),
            n_output_steps=self.config["model"].get("n_output_steps", 1),
            d_model=self.config["model"]["d_model"],
            n_layers=self.config["model"]["n_layers"],
            d_state=self.config["model"]["d_state"],
            d_conv=self.config["model"]["d_conv"],
            expand=self.config["model"]["expand"],
            constrain_positive=self.config["model"].get("constrain_positive", False),
        ).to(self.device)

        print(f"Model parameters: {sum(p.numel() for p in self.model.parameters()):,}")

        self.optimiser = torch.optim.AdamW(self.model.parameters(), lr=self.config["training"]["lr"])
        self.scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            self.optimiser, T_max=self.config["training"]["n_epochs"]
        )

    def train_epoch(
        self,
        loader: DataLoader,
    ):
        self.model.train()
        totals = dict(loss=0.)

        for counts, theta in loader:
            if self.transform is not None:
                counts_norm = self.transform(counts)
            else:
                counts_norm = counts
            counts_norm = counts_norm.to(self.device)   # (B, T, C)
            theta = theta.to(self.device)    # (B, n_params)
            counts_past = counts_norm[:, :1, :]
            counts_future = counts_norm[:, 1:, :]

            self.optimiser.zero_grad()
            forecast = self.model(x=counts_past, theta=theta)

            loss = forecast_loss(forecast, counts_future)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
            self.optimiser.step()

            totals["loss"] += loss.item()

        n = len(loader)
        return {k: v / n for k, v in totals.items()}


    @torch.no_grad()
    def val_epoch(
        self,
        loader: DataLoader,
    ):
        self.model.eval()
        totals = dict(loss=0.)

        for counts, theta in loader:
            if self.transform is not None:
                counts_norm = self.transform(counts)
            else:
                counts_norm = counts
            counts_norm = counts_norm.to(self.device)
            theta  = theta.to(self.device)
            counts_past = counts_norm[:, :1, :]
            counts_future = counts_norm[:, 1:, :]

            forecast = self.model(x=counts_past, theta=theta)
            loss = forecast_loss(forecast, counts_future)

            totals["loss"] += loss.item()

        n = len(loader)
        return {k: v / n for k, v in totals.items()}

    def train(
        self,
        dataset: Dataset,
    ) -> tuple[dict, dict]:
        torch.manual_seed(self.config["seed"])

        # split dataset
        n_val = int(len(dataset) * self.config['data']["val_fraction"])
        n_test = int(len(dataset) * self.config["data"]["test_fraction"])
        n_train = len(dataset) - n_val - n_test
        train_ds, val_ds, test_ds = random_split(dataset, [n_train, n_val, n_test])
        if self.transform is not None:
            self.mu, self.sigma = compute_norm_stats(train_ds)
            self.transform = TrajectoryTransform(self.mu, self.sigma)
        datasets = {
            "train": train_ds,
            "val": val_ds,
            "test": test_ds,
        }

        train_loader = DataLoader(train_ds, batch_size=self.config["training"]["batch_size"], shuffle=True)
        val_loader = DataLoader(val_ds, batch_size=self.config["training"]["batch_size"], shuffle=False)

        # --- training loop ---
        history = []
        for epoch in range(1, self.config["training"]["n_epochs"] + 1):
            tr = self.train_epoch(train_loader)
            vl = self.val_epoch(val_loader)
            self.scheduler.step()

            history.append({"epoch": epoch, "train": tr, "val": vl})
            if self.diag is not None:
                self.diag.record_epoch(
                    epoch=epoch, train_loss=tr['loss'], val_loss=vl['loss'],
                    model=self.model, val_dataset=val_ds, device=self.device,
                )

            print(
                f"Epoch {epoch:3d}/{self.config['training']['n_epochs']} | "
                f"train loss {tr['loss']:.4f} "
                f"val loss {vl['loss']:.4f} "
            )

        if self.diag is not None: self.diag.save_all()
        return datasets, history

    def save_model(
        self,
        filename: str = "mamba_emulator",
    ):
        """
        Save model to desired output directory.
        """
        torch.save(
            {
                "model_state": self.model.state_dict(),
                # "norm_mu": self.mu,
                # "norm_sigma": self.sigma,
            },
            self.experiment_dir / f"{filename}.pt",
        )

class SIRDMambaTrainer(MambaTrainer):
    """
    Trainer class for training Mamba-based models on SIRD data. Models are
    trained to generate descriptors of pandemic SIRD proportions.

    Parameters
    ----------
    config : dict
        Configuration for Mamba training.
    """
    def __init__(
        self,
        config: dict,
    ):
        super().__init__(config)
        self.n_output_steps = self.config["model"]["n_output_steps"]

    def train_epoch(
        self,
        loader: DataLoader,
    ) -> dict[str, float]:
        self.model.train()
        totals = dict(loss=0.)

        for counts_past, descriptor_future in loader:
            counts_past = counts_past.to(self.device) # [batch_size, input_len, n_compartments]
            descriptor_future = descriptor_future.to(self.device) # [batch_size, output_steps, n_descriptors]

            self.optimiser.zero_grad()
            forecast = self.model(x=counts_past, theta=None)

            loss = forecast_loss(forecast, descriptor_future)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
            self.optimiser.step()

            totals["loss"] += loss.item()

        n = len(loader)
        return {k: v / n for k, v in totals.items()}


    @torch.no_grad()
    def val_epoch(
        self,
        loader: DataLoader,
    ):
        self.model.eval()
        totals = dict(loss=0.)
        # n_steps = self.config["training"].get("n_steps", 1)

        for counts_past, descriptor_future in loader:
            counts_past = counts_past.to(self.device)
            descriptor_future = descriptor_future.to(self.device)

            forecast = self.model(x=counts_past, theta=None)

            loss = forecast_loss(forecast, descriptor_future)

            totals["loss"] += loss.item()

        n = len(loader)
        return {k: v / n for k, v in totals.items()}

if __name__ == "__main__":
    # Replace this with your SyntheticEpiDataset
    from mamba_pandemic.synth_data_gen.gen_timeseries import SyntheticDataset

    T, C, P, N = 100, 4, DEFAULT_CONFIG["n_params"], 2000
    dummy_dataset = SyntheticDataset(
        n_trajectories=N,
        T=T,
    )

    # init the trainer
    trainer = MambaTrainer(DEFAULT_CONFIG)
    _, history = trainer.train(dummy_dataset)