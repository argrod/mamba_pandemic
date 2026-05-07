import pickle
import yaml
import argparse
import torch
import torch.nn as nn
import matplotlib.pyplot as plt
from torch.utils.data import Dataset, DataLoader
from pathlib import Path

from mamba_pandemic.synth_data_gen.gen_timeseries import (
    SyntheticDataset, SinCosDataset, SingleTrajectory,
)
from mamba_pandemic.training.train_mamba import MambaTrainer as Trainer
from mamba_pandemic.diagnostics.training_diagnostics import plot_prediction_suite

DATASETS = {
    "sincos": SinCosDataset,
    "synth": SyntheticDataset,
    "single": SingleTrajectory,
}

def parse_arguments():
    parser = argparse.ArgumentParser("Run Mamba training on synthetic data over specified configuration")
    parser.add_argument(
        "--config-path",
        type=Path,
        required=True,
        help="Path to experiment configuration YAML."
    )
    args = parser.parse_args()

    return args

mse_loss = nn.MSELoss(reduction="sum")

@torch.no_grad()
def generate_timesteps(
    dataset: Dataset,
    model: nn.Module,
    device,
    batch_size: int = 64,
) -> tuple[torch.Tensor, torch.Tensor]:
    targets = []
    predictions = []
    test_loader = DataLoader(dataset, batch_size=batch_size, shuffle=False)
    model.eval()
    for trajectory, theta in test_loader:
        trajectory = trajectory.to(device)
        theta = theta.to(device)
        starting_point = trajectory[:, :1, :]
        # dont count the starting value
        n_steps_to_gen = trajectory.shape[1] - 1
        target = trajectory[:,1:,:]
        # generate a full trajectory
        y_hat = model.generate(
            theta, n_steps=n_steps_to_gen,
            x0=starting_point,
        )

        targets.append(target)
        predictions.append(y_hat)

    targets = torch.cat(targets).cpu()
    predictions = torch.cat(predictions).cpu()
    return targets, predictions

def plot_reconstructed_signal(
    prediction: torch.Tensor,
    target: torch.Tensor,
    save_directory: Path,
    filename: str,
):
    colours = {"prediction": "seagreen", "target": "orangered"}
    if prediction.ndim == 1:
        prediction = prediction.reshape(-1, 1)
    if target.ndim == 1:
        target = target.reshape(-1, 1)
    n_channels = prediction.shape[1]
    fig, ax = plt.subplots(n_channels,1,figsize=(8,11))
    
    print(prediction.shape)
    if n_channels > 1:
        for idx, a in enumerate(ax.flatten()):
            a.plot(
                prediction[:, idx],
                alpha=0.7,
                c=colours["prediction"],
                label="Predicted",
            )
            a.plot(
                target[:, idx],
                alpha=0.7,
                c=colours["target"],
                label="Target",
            )
        a.legend()
    else:
        ax.plot(
            prediction,
            alpha=0.7,
            c=colours["prediction"],
                label="Predicted",
        )
        ax.plot(
            target,
            alpha=0.7,
            c=colours["target"],
            label="Target",
        )
        ax.legend()
    plt.tight_layout()
    plt.savefig(save_directory / f"{filename}.png")
    plt.close()
    
def plot_model_predictions(
    datasets: dict,
    model: nn.Module,
    device,
    output_dir: Path,
    batch_size: int = 64,
) -> float:
    """
    Run predictions over test sets and plot.
    
    Parameters
    ----------
    datasets : dict
        Dictionary of datasets.
    model : nn.Module
        Model to produce predictions.
    device
        Processing device.
    batch_size : int, Optional
        Optional setting of batch size. Defaults to 64.

    Returns
    -------
    float
        Mean MSE loss over all observations.
    """
    test_set = datasets['test']
    targets, predictions = generate_timesteps(
        test_set, model, device, batch_size,
    )

    # make plots directory
    plot_dir = output_dir / "plots"
    plot_dir.mkdir(exist_ok = True)

    if targets.shape[1] != predictions.shape[1]:
        raise ValueError(
            f"Target {targets.shape} and prediction {predictions.shape}"
            "shapes are different in 2nd dimension."
        )
    for trajectory_number in range(targets.shape[0]):
        plot_reconstructed_signal(
            predictions[trajectory_number, :, :],
            targets[trajectory_number, :, :],
            save_directory=plot_dir,
            filename=f"trajectory_{trajectory_number}"
        )

def main():
    args = parse_arguments()

    with open(args.config_path, 'r') as f:
        config = yaml.safe_load(f)

    DATASET_CLASS = DATASETS[config["data"].get("dataset_type").lower()]
    x0 = config["data"].get("x0", None)
    if x0 is not None:
        x0 = torch.tensor(x0)
    dataset = DATASET_CLASS(
        n_trajectories=config["data"]["n_trajectories"],
        T=config["data"]["n_timesteps"],
        theta_low=config["data"].get("theta_low", None),
        theta_high=config["data"].get("theta_high", None),
        x0=x0,
    )

    trainer = Trainer(config)

    split_datasets, history = trainer.train(dataset)

    trainer.save_model()

    # save diagnostics
    with open(trainer.experiment_dir / "diagnostics.pkl", "wb") as f:
        pickle.dump(trainer.diag, f)

    # plotting
    plot_prediction_suite(
        model=trainer.model,
        dataset=split_datasets["test"],
        output_dir=trainer.experiment_dir / "diagnostics",
        device=config["device"],
    )
    plot_model_predictions(
        datasets=split_datasets, model=trainer.model,
        device=config["device"], output_dir=trainer.experiment_dir,
        batch_size=64,
    )

    with open(trainer.experiment_dir / "dataset.pkl", "wb") as f:
        pickle.dump(split_datasets, f)
    with open(trainer.experiment_dir / "experiment_config.yaml", "w") as f:
        yaml.safe_dump(config, f, default_flow_style=False)
    with open(trainer.experiment_dir / "training_history.yaml", "w") as f:
        yaml.safe_dump(history, f, default_flow_style=False)

if __name__ == "__main__":
    main()