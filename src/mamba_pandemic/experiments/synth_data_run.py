import pickle
import yaml
import argparse
import uuid
import pandas as pd
from pathlib import Path

from mamba_pandemic.synth_data_gen.gen_timeseries import SyntheticDataset
from mamba_pandemic.training.train_mamba import MambaTrainer as Trainer

def parse_arguments():
    parser = argparse.ArgumentParser("Run Mamba training on synthetic data over specified configuration")
    parser.add_argument(
        "--config-path",
        type=Path,
        required=True,
        help="Path to experiment configuration YAML."
    )
    parser.add_argument(
        "--experiment-dir",
        type=Path,
        required=True,
        help="Path to experiment output."
    )
    args = parser.parse_args()

    return args

def main():
    args = parse_arguments()

    # run experiment directory setup
    args.experiment_dir.mkdir(exist_ok=True, parents=True)

    # create unique run name
    run_name = uuid.uuid4()
    output_dir = args.experiment_dir / str(run_name)
    output_dir.mkdir()
    print(f"Saving experiment output to {output_dir}")

    with open(args.config_path, 'r') as f:
        config = yaml.safe_load(f)

    dataset = SyntheticDataset(
        n_trajectories=config["data"]["n_trajectories"],
        T=config["data"]["n_timesteps"],
    )

    trainer = Trainer(config)

    split_datasets, history = trainer.train(dataset)

    with open(output_dir / "dataset.pkl", "wb") as f:
        pickle.dump(split_datasets, f)
    with open(output_dir / "experiment_config.yaml", "w") as f:
        yaml.safe_dump(config, f, default_flow_style=False)
    with open(output_dir / "training_history.yaml", "w") as f:
        yaml.safe_dump(history, f, default_flow_style=False)

if __name__ == "__main__":
    main()