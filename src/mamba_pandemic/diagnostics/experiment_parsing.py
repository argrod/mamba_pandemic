import yaml
import numpy as np
import argparse
import matplotlib.pyplot as plt
import pyplot_prettify
from pathlib import Path

def parse_arguments():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--exp-path",
        type=Path,
        required=True,
        help="Path to experiment directory.",
    )
    args = parser.parse_args()

    return args

def import_history(training_log_path: Path | str) -> dict:
    """
    Import the YAML-formatted training history of a MambaEmulator run.
    
    Parameters
    ----------
    training_log_path : Path | str
        Path to training log file.

    Returns
    -------
    dict
        Training history dictionary.
    """
    with open(training_log_path, "r") as f:
        training_history = yaml.safe_load(f)
    return training_history

def parse_losses(training_history: dict) -> np.ndarray:
    """
    Parse out training loss dictionary from MambaEmulator training.

    Parameters
    ----------
    training_history : dict
        Dictionary of training history losses.

    Returns
    -------
    np.ndarray
        Array of epoch number, training loss, and validation loss.
    """
    epoch_losses = np.vstack([
        np.array(
            [t.get("loss") if isinstance(t, dict) else t for t in train_vals.values()]
        ) for train_vals in training_history
        ])
    return epoch_losses

def plot_training_losses(losses: np.ndarray) -> tuple[plt.Figure, plt.Axes]:
    """
    Plot the training losses of a MambaEmulator experiment.

    Parameters
    ----------
    losses: np.ndarray
        Loss values per epoch as returned by `parse_losses()`.

    Returns
    -------
    plt.Figure, plt.Axes
        Pyplot subfigure and axes of training and validation losses over
        experiment epochs.
    """
    fig, ax = plt.subplots(figsize=(8,6))
    ax.plot(losses[:,0], losses[:,1], label="Train",)
    ax.plot(losses[:,0], losses[:,2], label="Val",)
    ax.legend()
    ax = pyplot_prettify.style_grid(ax)
    ax = pyplot_prettify.style_ticks(ax)
    ax.set_ylabel("Training losses")
    ax.set_xlabel("Epoch")
    return fig, ax