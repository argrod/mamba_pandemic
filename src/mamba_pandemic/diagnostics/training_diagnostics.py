"""
Diagnostics and prediction plots for MambaEmulator.

Covers:
  - Training diagnostics: loss curves, gradient norms, TF vs AR gap,
    theta sensitivity — all saved as figures
  - Prediction plots: single trajectory (predicted vs target per compartment),
    multiple trajectories overlaid per compartment, early vs late timestep
    error highlighted
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader

# ---------------------------------------------------------------------------
# Shared style
# ---------------------------------------------------------------------------

STYLE = dict(
    bg        = "#0f1117",
    panel     = "#1a1d27",
    grid      = "#2a2d3a",
    text      = "#e0e0e0",
    subtext   = "#888899",
    pred      = "#50fa7b",   # green  — predictions
    target    = "#ff6e6e",   # red    — targets
    train     = "#8be9fd",   # cyan   — train loss
    val       = "#ffb86c",   # orange — val loss
    early     = "#bd93f9",   # purple — early timestep error
    late      = "#ff79c6",   # pink   — late timestep error
    grad_ok   = "#50fa7b",
    grad_warn = "#ffb86c",
    grad_bad  = "#ff5555",
)

COMPARTMENT_COLOURS = ["#8be9fd", "#ff79c6", "#50fa7b", "#ffb86c"]


def _apply_style(fig: plt.Figure, axes):
    """Apply dark theme to a figure and its axes."""
    fig.patch.set_facecolor(STYLE["bg"])
    for ax in (axes if hasattr(axes, "__iter__") else [axes]):
        ax.set_facecolor(STYLE["panel"])
        ax.tick_params(colors=STYLE["text"], labelsize=8)
        ax.xaxis.label.set_color(STYLE["text"])
        ax.yaxis.label.set_color(STYLE["text"])
        ax.title.set_color(STYLE["text"])
        for spine in ax.spines.values():
            spine.set_edgecolor(STYLE["grid"])
        ax.grid(True, color=STYLE["grid"], linewidth=0.5, alpha=0.6)


def _legend(ax, fontsize: int = 8, **kwargs):
    leg = ax.legend(
        facecolor=STYLE["panel"],
        edgecolor=STYLE["grid"],
        labelcolor=STYLE["text"],
        fontsize=fontsize,
        **kwargs,
    )
    return leg


def _save(fig: plt.Figure, path: Path, tight: bool = True):
    if tight:
        plt.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)


# ---------------------------------------------------------------------------
# Training diagnostics recorder
# ---------------------------------------------------------------------------

class TrainingDiagnostics:
    """
    Records per-epoch training diagnostics and saves them as figures.

    Call record_epoch() at the end of every epoch inside your train loop.
    Call save_all() after training finishes (or at any checkpoint).

    Args:
        output_dir        : directory where figures will be saved
        compartment_names : optional list of compartment name strings
    """

    def __init__(
        self,
        output_dir: Path,
        compartment_names: list[str] | None = None,
    ):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.compartment_names = compartment_names

        # Per-epoch records
        self.epochs:      list[int]   = []
        self.train_losses: list[float] = []
        self.val_losses:   list[float] = []

        # Per-epoch per-layer gradient norms: list of dicts {layer_name: norm}
        self.grad_norms: list[dict[str, float]] = []

        # Per-epoch TF vs AR gap
        self.tf_losses: list[float] = []
        self.ar_losses: list[float] = []

        # Per-epoch theta sensitivity
        self.theta_diffs: list[float] = []

    # ------------------------------------------------------------------
    # Recording
    # ------------------------------------------------------------------

    def record_epoch(
        self,
        epoch: int,
        train_loss: float,
        val_loss: float,
        model: nn.Module,
        val_dataset: Dataset | None = None,
        device: torch.device | None = None,
    ):
        """
        Record all diagnostics for one epoch.

        val_dataset and device are required for TF vs AR gap and theta
        sensitivity diagnostics. If not provided those are skipped.

        Parameters
        ----------
            epoch : int
                Current epoch number.
            train_loss : float
                Mean training loss this epoch.
            val_loss :
                Mean validation loss this epoch.
            model :
                The MambaEmulator instance (after backward pass).
            val_dataset :
                Dataset for AR/TF and sensitivity checks.
            device :
                Torch device.
        """
        self.epochs.append(epoch)
        self.train_losses.append(train_loss)
        self.val_losses.append(val_loss)

        # Gradient norms — collected from whatever gradients exist after
        # the last backward pass of the epoch
        norms = {}
        for name, param in model.named_parameters():
            if param.grad is not None:
                norms[name] = param.grad.norm().item()
        self.grad_norms.append(norms)

        if val_dataset is not None and device is not None:
            tf, ar = _compute_tf_ar_gap(model, val_dataset, device, n_samples=32)
            self.tf_losses.append(tf)
            self.ar_losses.append(ar)

            diff = _compute_theta_sensitivity(model, val_dataset, device)
            self.theta_diffs.append(diff)

    # ------------------------------------------------------------------
    # Saving
    # ------------------------------------------------------------------

    def save_all(self):
        """Save all diagnostic figures to output_dir."""
        self._plot_loss_curves()
        self._plot_grad_norms()
        if self.tf_losses:
            self._plot_tf_ar_gap()
        if self.theta_diffs:
            self._plot_theta_sensitivity()

    def _plot_loss_curves(self):
        fig, ax = plt.subplots(figsize=(9, 4))
        _apply_style(fig, [ax])

        ax.plot(self.epochs, self.train_losses,
                color=STYLE["train"], linewidth=1.5, label="Train loss")
        ax.plot(self.epochs, self.val_losses,
                color=STYLE["val"], linewidth=1.5, label="Val loss", linestyle="--")
        ax.set_xlabel("Epoch")
        ax.set_ylabel("MSE Loss")
        ax.set_title("Loss Curves")
        _legend(ax)

        _save(fig, self.output_dir / "loss_curves.png")

    def _plot_grad_norms(self):
        if not self.grad_norms:
            return

        # Collect all layer names seen across epochs
        all_names = list(self.grad_norms[-1].keys())

        # For readability, only plot one representative norm per Mamba layer
        # and keep the projection layers
        key_layers = [n for n in all_names if any(
            k in n for k in [
                "input_proj", "theta_proj", "output_proj",
                "layers.0", "layers.1", "layers.2", "layers.3"
            ]
        )]

        fig, ax = plt.subplots(figsize=(11, 5))
        _apply_style(fig, [ax])

        for name in key_layers:
            norms_over_time = [
                e.get(name, float("nan")) for e in self.grad_norms
            ]
            # Colour by magnitude of final norm
            final = norms_over_time[-1] if not np.isnan(norms_over_time[-1]) else 0
            colour = (
                STYLE["grad_ok"]   if final > 1e-4 else
                STYLE["grad_warn"] if final > 1e-7 else
                STYLE["grad_bad"]
            )
            ax.plot(self.epochs, norms_over_time,
                    label=name, linewidth=1.0, alpha=0.8, color=colour)

        ax.set_yscale("log")
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Gradient norm (log)")
        ax.set_title(
            "Gradient Norms by Layer\n"
            "(green=healthy, orange=weak, red=vanishing)"
        )
        _legend(ax, loc="upper right", ncol=2)

        _save(fig, self.output_dir / "gradient_norms.png")

    def _plot_tf_ar_gap(self):
        fig, ax = plt.subplots(figsize=(9, 4))
        _apply_style(fig, [ax])

        ax.plot(self.epochs, self.tf_losses,
                color=STYLE["train"], linewidth=1.5, label="Teacher-forced MSE")
        ax.plot(self.epochs, self.ar_losses,
                color=STYLE["val"], linewidth=1.5, label="Autoregressive MSE",
                linestyle="--")

        # Shade the gap to make exposure bias visible
        ax.fill_between(self.epochs, self.tf_losses, self.ar_losses,
                        alpha=0.15, color=STYLE["val"])

        ax.set_xlabel("Epoch")
        ax.set_ylabel("MSE Loss")
        ax.set_title(
            "Teacher-Forced vs Autoregressive Gap\n"
            "(large shaded area = exposure bias)"
        )
        _legend(ax)

        _save(fig, self.output_dir / "tf_ar_gap.png")

    def _plot_theta_sensitivity(self):
        fig, ax = plt.subplots(figsize=(9, 4))
        _apply_style(fig, [ax])

        ax.plot(self.epochs, self.theta_diffs,
                color=STYLE["pred"], linewidth=1.5)
        ax.axhline(
            1e-4, color=STYLE["grad_bad"], linewidth=1.0,
            linestyle=":", label="Sensitivity warning threshold"
        )
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Mean output Δ under theta perturbation")
        ax.set_title(
            "Theta Sensitivity\n"
            "(near zero = model is ignoring conditioning)"
        )
        ax.set_yscale("log")
        _legend(ax)

        _save(fig, self.output_dir / "theta_sensitivity.png")


# ---------------------------------------------------------------------------
# Diagnostic computation helpers
# ---------------------------------------------------------------------------

@torch.no_grad()
def _compute_tf_ar_gap(
    model: nn.Module,
    dataset: Dataset,
    device: torch.device,
    n_samples: int = 32,
) -> tuple[float, float]:
    """
    Compute mean teacher-forced (TF) and auto-regressive (AR) losses over
    n_samples trajectories.
    
    Parameters
    ----------
    model : nn.Module
        Trained model.
    dataset : Dataset
        Validation dataset.
    device : torch.device
        Processing device.
    n_samples : int, optional
        Number of samples to select from validation set. Defaults to 32.
    """
    model.eval()
    tf_losses, ar_losses = [], []

    indices = torch.randperm(len(dataset))[:n_samples]
    for i in indices:
        counts, theta = dataset[i]
        counts = counts.unsqueeze(0).to(device)
        theta  = theta.unsqueeze(0).to(device)
        target = counts[:, 1:, :]

        y_tf = model(theta, counts[:, :-1, :])
        tf_losses.append(nn.functional.mse_loss(y_tf, target).item())

        y_ar = model.generate(
            theta, n_steps=counts.shape[1] - 1,
            x0=counts[:, :1, :]
        )
        ar_losses.append(nn.functional.mse_loss(y_ar, target).item())

    return float(np.mean(tf_losses)), float(np.mean(ar_losses))


@torch.no_grad()
def _compute_theta_sensitivity(
    model: nn.Module,
    dataset: Dataset,
    device: torch.device,
    n_samples: int = 16,
) -> float:
    """
    Measure how much the model output changes under a 50% theta perturbation.
    Near-zero values mean the model is ignoring the conditioning signal.
    
    Parameters
    ----------
    model : nn.Module
        Trained model.
    dataset : Dataset
        Validation dataset.
    device : torch.device
        Processing device.
    n_samples : int, optional
        Number of validation samples. Defaults to 16.
    """
    model.eval()
    diffs = []

    indices = torch.randperm(len(dataset))[:n_samples]
    for i in indices:
        counts, theta = dataset[i]
        counts = counts.unsqueeze(0).to(device)
        theta  = theta.unsqueeze(0).to(device)
        x0     = counts[:, :1, :]
        n_steps = counts.shape[1] - 1

        y_orig = model.generate(theta, n_steps=n_steps, x0=x0)

        theta_perturbed = theta * (1.0 + 0.5 * torch.randn_like(theta))
        y_pert = model.generate(theta_perturbed, n_steps=n_steps, x0=x0)

        diffs.append((y_orig - y_pert).abs().mean().item())

    return float(np.mean(diffs))


# ---------------------------------------------------------------------------
# Prediction plot suite
# ---------------------------------------------------------------------------

@torch.no_grad()
def plot_prediction_suite(
    model: nn.Module,
    dataset: Dataset,
    output_dir: Path,
    device: torch.device,
    compartment_names: list[str] | None = None,
    n_trajectories: int = 10,
    batch_size: int = 64,
    early_cutoff: float = 0.25,
):
    """
    Generate three sets of prediction plots over the dataset:

    1. single_trajectory/  — one figure per trajectory, 2x2 subplots of
                             predicted vs target per compartment
    2. overlaid/           — one figure per compartment, all trajectories
                             overlaid (predictions + targets)
    3. early_late_error/   — per-compartment MSE split into early vs late
                             timesteps to diagnose the late-timestep fitting
                             failure

    Parameters
    ----------
    model : nn.Module
        Trained MambaEmulator.
    dataset : Dataset
        Test Dataset yielding (counts, theta).
    output_dir : Path
        root output directory.
    device : torch.device
        Torch device.
    compartment_names : list[str] | None, optional
        Display names for each compartment.
    n_trajectories : int, optional
        How many trajectories to use (capped at len(dataset)). Defaults to 10.
    batch_size : int, optional
        DataLoader batch size for generation. Defaults to 64.
    early_cutoff :
        Fraction of timesteps considered "early". Defaults to 0.25.
    """
    output_dir = Path(output_dir)
    n_trajectories = min(n_trajectories, len(dataset))
    n_compartments = dataset[0][0].shape[-1]

    if compartment_names is None:
        compartment_names = [f"C{i}" for i in range(n_compartments)]

    # --- collect all predictions and targets ---
    targets, predictions = _collect_predictions(
        model, dataset, device, batch_size, n_trajectories
    )
    # targets, predictions: (N, T, C) numpy arrays

    T = targets.shape[1]
    split = max(1, int(T * early_cutoff))

    # --- 1. single trajectory plots ---
    single_dir = output_dir / "single_trajectory"
    single_dir.mkdir(parents=True, exist_ok=True)
    for i in range(n_trajectories):
        _plot_single_trajectory(
            predictions[i], targets[i],
            compartment_names=compartment_names,
            save_path=single_dir / f"trajectory_{i:04d}.png",
            title=f"Trajectory {i}",
        )

    # --- 2. overlaid trajectories per compartment ---
    overlaid_dir = output_dir / "overlaid"
    overlaid_dir.mkdir(parents=True, exist_ok=True)
    _plot_overlaid(
        predictions, targets,
        compartment_names=compartment_names,
        save_path=overlaid_dir / "all_compartments.png",
    )

    # --- 3. early vs late timestep error ---
    error_dir = output_dir / "early_late_error"
    error_dir.mkdir(parents=True, exist_ok=True)
    _plot_early_late_error(
        predictions, targets,
        compartment_names=compartment_names,
        split=split,
        save_path=error_dir / "early_late_mse.png",
        early_cutoff=early_cutoff,
    )

    print(f"Plots saved to {output_dir}")

def _make_subplots(n_compartments: int, figsize_per_panel: tuple[float] = (5.5, 3.5)):
    """
    Generate subplots for the number of compartments in the dataset.
    
    Parameters
    ----------
    n_compartments : int
        Number of time series compartments.
    figsize_per_panel : tuple[float], optional
        Figure panel size. Defaults to (5.5, 3.5).
    """
    if n_compartments == 1:
        fig, ax = plt.subplots(1, 1, figsize=figsize_per_panel)
        return fig, [ax]

    n_cols = min(n_compartments, 2)
    n_rows = (n_compartments + n_cols - 1) // n_cols
    fig, axes = plt.subplots(
        n_rows, n_cols,
        figsize=(figsize_per_panel[0] * n_cols, figsize_per_panel[1] * n_rows)
    )
    return fig, list(axes.flatten())

def _collect_predictions(
    model: nn.Module,
    dataset: Dataset,
    device: torch.device,
    batch_size: int,
    n_trajectories: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Run generate() over the first n_trajectories items and return numpy arrays."""
    # Use a Subset so DataLoader only iterates the trajectories we want
    from torch.utils.data import Subset
    subset = Subset(dataset, list(range(n_trajectories)))
    loader = DataLoader(subset, batch_size=batch_size, shuffle=False)

    all_targets, all_preds = [], []
    model.eval()

    for counts, theta in loader:
        counts = counts.to(device)
        theta  = theta.to(device)
        x0      = counts[:, :1, :]
        target  = counts[:, 1:, :]
        n_steps = counts.shape[1] - 1

        y_hat = model.generate(theta, n_steps=n_steps, x0=x0)

        all_targets.append(target.cpu().numpy())
        all_preds.append(y_hat.cpu().numpy())

    return (
        np.concatenate(all_targets, axis=0),    # (N, T-1, C)
        np.concatenate(all_preds,   axis=0),    # (N, T-1, C)
    )


def _plot_single_trajectory(
    prediction: np.ndarray,    # (T, C)
    target: np.ndarray,        # (T, C)
    compartment_names: list[str],
    save_path: Path,
    title: str = "",
):
    n_compartments = prediction.shape[1]
    fig, axes_flat = _make_subplots(n_compartments)
    _apply_style(fig, axes_flat)

    fig.suptitle(title, color=STYLE["text"], fontsize=11, y=1.01)

    for idx, ax in enumerate(axes_flat):
        if idx >= n_compartments:
            ax.set_visible(False)
            continue

        colour = COMPARTMENT_COLOURS[idx % len(COMPARTMENT_COLOURS)]
        ax.plot(target[:, idx],
                color=STYLE["target"], linewidth=1.5, label="Target",
                linestyle="--", alpha=0.85)
        ax.plot(prediction[:, idx],
                color=colour, linewidth=1.5, label="Predicted", alpha=0.85)

        # Shade per-timestep absolute error
        error = np.abs(prediction[:, idx] - target[:, idx])
        ax.fill_between(range(len(error)), 0, error,
                        alpha=0.15, color=colour, label="|Error|")

        ax.set_title(compartment_names[idx], fontsize=9)
        ax.set_xlabel("Timestep", fontsize=8)
        ax.set_ylabel("Value", fontsize=8)
        _legend(ax, fontsize=7)

    _save(fig, save_path)


def _plot_overlaid(
    predictions: np.ndarray,   # (N, T, C)
    targets: np.ndarray,       # (N, T, C)
    compartment_names: list[str],
    save_path: Path,
):
    n_compartments = predictions.shape[2]
    fig, axes_flat = _make_subplots(n_compartments)
    _apply_style(fig, axes_flat)
    fig.suptitle(
        "All Trajectories — Predicted vs Target",
        color=STYLE["text"], fontsize=12, y=1.01
    )

    for idx, ax in enumerate(axes_flat):
        if idx >= n_compartments:
            ax.set_visible(False)
            continue

        colour = COMPARTMENT_COLOURS[idx % len(COMPARTMENT_COLOURS)]

        for i in range(predictions.shape[0]):
            ax.plot(targets[i, :, idx],
                    color=STYLE["target"], linewidth=0.6, alpha=0.25,
                    label="Target" if i == 0 else None)
            ax.plot(predictions[i, :, idx],
                    color=colour, linewidth=0.6, alpha=0.25,
                    label="Predicted" if i == 0 else None)

        # Overlay the mean prediction and target in bold
        ax.plot(targets[:, :, idx].mean(axis=0),
                color=STYLE["target"], linewidth=2.0, linestyle="--",
                label="Mean target")
        ax.plot(predictions[:, :, idx].mean(axis=0),
                color=colour, linewidth=2.0,
                label="Mean predicted")

        ax.set_title(compartment_names[idx], fontsize=9)
        ax.set_xlabel("Timestep", fontsize=8)
        ax.set_ylabel("Value", fontsize=8)
        _legend(ax, fontsize=7)

    _save(fig, save_path)


def _plot_early_late_error(
    predictions: np.ndarray,   # (N, T, C)
    targets: np.ndarray,       # (N, T, C)
    compartment_names: list[str],
    split: int,
    save_path: Path,
    early_cutoff: float = 0.25,
):
    """
    For each compartment, plot the per-timestep MSE and clearly mark the
    early vs late boundary. This directly diagnoses the failure mode of
    the model fitting early timesteps well but degrading later.
    """
    n_compartments = predictions.shape[2]
    T = predictions.shape[1]
    timesteps = np.arange(T)

    # Per-timestep MSE averaged over all trajectories: (T, C)
    mse_per_step = ((predictions - targets) ** 2).mean(axis=0)

    fig, axes_flat = _make_subplots(n_compartments)
    _apply_style(fig, axes_flat)
    fig.suptitle(
        f"Per-Timestep MSE — Early (t<{split}) vs Late (t≥{split})\n"
        f"(early = first {early_cutoff:.0%} of sequence)",
        color=STYLE["text"], fontsize=11, y=1.01,
    )

    for idx, ax in enumerate(axes_flat):
        if idx >= n_compartments:
            ax.set_visible(False)
            continue

        mse = mse_per_step[:, idx]

        # Shade early and late regions differently
        ax.fill_between(timesteps[:split], mse[:split],
                        alpha=0.35, color=STYLE["early"], label="Early region")
        ax.fill_between(timesteps[split:], mse[split:],
                        alpha=0.35, color=STYLE["late"], label="Late region")
        ax.plot(timesteps, mse,
                color=STYLE["text"], linewidth=1.2, alpha=0.9)

        # Vertical boundary line
        ax.axvline(
            split, color=STYLE["grid"], linewidth=1.2,
            linestyle=":", alpha=0.8,
        )

        # Annotate mean MSE in each region
        early_mean = mse[:split].mean()
        late_mean  = mse[split:].mean()
        ax.text(split * 0.4, ax.get_ylim()[1] * 0.85,
                f"μ={early_mean:.3f}", color=STYLE["early"], fontsize=8)
        ax.text(split + (T - split) * 0.4, ax.get_ylim()[1] * 0.85,
                f"μ={late_mean:.3f}", color=STYLE["late"], fontsize=8)

        ax.set_title(compartment_names[idx], fontsize=9)
        ax.set_xlabel("Timestep", fontsize=8)
        ax.set_ylabel("MSE", fontsize=8)
        _legend(ax, fontsize=7)

    _save(fig, save_path)