"""
Training loop for MambaEpiWrapper.

Assumes a PyTorch Dataset that returns:
    counts : (T, C)       — compartment time-series
    theta  : (n_params,)  — ground-truth parameters
    future : (k, C)       — ground-truth future counts for forecasting target

Usage:
    python train.py
"""

import yaml
import argparse
import torch
import torch.nn as nn
from pathlib import Path
from torch.utils.data import DataLoader, random_split

from mamba_wrapper.mamba_wrappers.MambaWrapper import MambaWrapper

DEFAULT_CONFIG = {
    "data": {
        "n_compartments": 4,       # e.g. S, I, R, D
        "n_params": 3,             # e.g. β, γ, μ
        "forecast_horizon": 10,    # steps ahead to predict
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
        "lambda_inference": 0.5,   # weight on inference loss; forecasting = 1 - λ
    },
    "misc": {
        "device": "cuda" if torch.cuda.is_available() else "cpu",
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

# ---------------------------------------------------------------------------
# Loss
# ---------------------------------------------------------------------------


def combined_loss(
    theta_hat: torch.Tensor,
    theta: torch.Tensor,
    forecast: torch.Tensor,
    future: torch.Tensor,
    lam: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Returns (total_loss, inference_loss, forecast_loss).
    All losses are MSE; counts can be log-scaled upstream if desired.
    """
    l_inf  = nn.functional.mse_loss(theta_hat, theta)
    l_fore = nn.functional.mse_loss(forecast, future)
    total  = lam * l_inf + (1.0 - lam) * l_fore
    return total, l_inf, l_fore

# ---------------------------------------------------------------------------
# Training / validation steps
# ---------------------------------------------------------------------------

def train_epoch(model, loader, optimiser, lam, device):
    model.train()
    totals = dict(loss=0., inf=0., fore=0.)

    for counts, theta, future in loader:
        counts = counts.to(device)   # (B, T, C)
        theta  = theta.to(device)    # (B, n_params)
        future = future.to(device)   # (B, k, C)

        optimiser.zero_grad()
        theta_hat, forecast = model(counts)

        loss, l_inf, l_fore = combined_loss(theta_hat, theta, forecast, future, lam)
        loss.backward()
        optimiser.step()

        totals["loss"] += loss.item()
        totals["inf"]  += l_inf.item()
        totals["fore"] += l_fore.item()

    n = len(loader)
    return {k: v / n for k, v in totals.items()}


@torch.no_grad()
def val_epoch(model, loader, lam, device):
    model.eval()
    totals = dict(loss=0., inf=0., fore=0.)

    for counts, theta, future in loader:
        counts = counts.to(device)
        theta  = theta.to(device)
        future = future.to(device)

        theta_hat, forecast = model(counts)
        loss, l_inf, l_fore = combined_loss(theta_hat, theta, forecast, future, lam)

        totals["loss"] += loss.item()
        totals["inf"]  += l_inf.item()
        totals["fore"] += l_fore.item()

    n = len(loader)
    return {k: v / n for k, v in totals.items()}

# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def train(dataset, config: dict = CONFIG):
    torch.manual_seed(config["seed"])
    device = torch.device(config["device"])

    # --- split dataset ---
    n_val   = int(len(dataset) * config["val_fraction"])
    n_train = len(dataset) - n_val
    train_ds, val_ds = random_split(dataset, [n_train, n_val])

    train_loader = DataLoader(train_ds, batch_size=config["batch_size"], shuffle=True)
    val_loader   = DataLoader(val_ds,   batch_size=config["batch_size"], shuffle=False)

    # --- model ---
    model = MambaEpiWrapper(
        n_compartments   = config["n_compartments"],
        n_params         = config["n_params"],
        d_model          = config["d_model"],
        n_layers         = config["n_layers"],
        forecast_horizon = config["forecast_horizon"],
        d_state          = config["d_state"],
        d_conv           = config["d_conv"],
        expand           = config["expand"],
    ).to(device)

    print(f"Model parameters: {sum(p.numel() for p in model.parameters()):,}")

    optimiser = torch.optim.AdamW(model.parameters(), lr=config["lr"])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimiser, T_max=config["n_epochs"]
    )

    lam = config["lambda_inference"]

    # --- training loop ---
    history = []
    for epoch in range(1, config["n_epochs"] + 1):
        tr = train_epoch(model, train_loader, optimiser, lam, device)
        vl = val_epoch(model, val_loader, lam, device)
        scheduler.step()

        history.append({"epoch": epoch, "train": tr, "val": vl})

        print(
            f"Epoch {epoch:3d}/{config['n_epochs']} | "
            f"train loss {tr['loss']:.4f} "
            f"(inf {tr['inf']:.4f}, fore {tr['fore']:.4f}) | "
            f"val loss {vl['loss']:.4f} "
            f"(inf {vl['inf']:.4f}, fore {vl['fore']:.4f})"
        )

    return model, history


# ---------------------------------------------------------------------------
# Entry point — swap in your real dataset here
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    # Replace this with your SyntheticEpiDataset
    from torch.utils.data import TensorDataset

    T, C, K, P, N = 100, 4, CONFIG["forecast_horizon"], CONFIG["n_params"], 2000
    dummy_dataset = TensorDataset(
        torch.randn(N, T, C),   # counts
        torch.randn(N, P),      # theta
        torch.randn(N, K, C),   # future counts
    )

    model, history = train(dummy_dataset)