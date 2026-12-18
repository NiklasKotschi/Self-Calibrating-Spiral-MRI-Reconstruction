"""Typer CLI application for spiral-selfcal.

Provides commands: download, simulate, train, evaluate, serve.

Usage examples:
    selfcal download --rrsg train
    selfcal simulate --img-size 64 --n-coils 4
    selfcal train --config configs/train_local_128.yaml
    selfcal evaluate --config configs/train_local_128.yaml
    selfcal serve --port 8080
"""

from __future__ import annotations

import sys
from pathlib import Path

import typer

from src.selfcal.config import load_config, SimConfig, TrainConfig
from src.selfcal.data.download import download_rrsg, download_ixi
from src.selfcal.data.simulate import SpiralSimDataset
from src.selfcal.recon.selfcal import SelfCalUnrolled

app = typer.Typer(add_completion=False)


@app.command()
def download(
    split: str = typer.Option("train", help="RRSG split: train or test"),
    target: str = typer.Option("data/raw", help="Target directory"),
) -> None:
    """Download the RRSG spiral MRI dataset from Zenodo."""
    try:
        path = download_rrsg(target, split=split)
        typer.echo(f"Downloaded/verified RRSG {split} data to {path}")
    except NotImplementedError as e:
        typer.echo(f"NotImplementedError: {e}", err=True)
        sys.exit(1)


@app.command()
def simulate(
    img_size: int = typer.Option(64, help="Image size in pixels"),
    n_coils: int = typer.Option(4, help="Number of coils"),
    seed: int = typer.Option(42, help="Random seed"),
) -> None:
    """Simulate spiral k-space data (quick test)."""
    try:
        dataset = SpiralSimDataset(img_size=img_size, n_coils=n_coils, seed=seed)
        kspace, image, traj = dataset[0]
        typer.echo(
            f"Simulated sample: kspace={kspace.shape}, image={image.shape}, "
            f"traj={traj.shape}"
        )
    except NotImplementedError as e:
        typer.echo(f"NotImplementedError: {e}", err=True)
        sys.exit(1)


@app.command()
def train(
    config: str = typer.Option("configs/train_local_128.yaml", help="Path to TrainConfig YAML"),
) -> None:
    """Run a training loop with the given config."""
    try:
        cfg = load_config(config)
        typer.echo(f"Loaded training config: {cfg}")
        typer.echo(f"  n_cascades={cfg.n_cascades}, lr={cfg.lr}, "
                   f"batch={cfg.batch_size}, epochs={cfg.n_epochs}")
        # TODO: actual training loop would go here
        typer.echo("Training loop stub (no actual training performed)")
    except Exception as e:
        typer.echo(f"Error loading config: {e}", err=True)
        sys.exit(1)


@app.command()
def evaluate(
    config: str = typer.Option("configs/train_local_128.yaml", help="Path to TrainConfig YAML"),
) -> None:
    """Evaluate a model over a test set and save metrics/figures."""
    try:
        cfg = load_config(config)
        typer.echo(f"Evaluation config: {cfg}")
        # TODO: run evaluation
        typer.echo("Evaluation stub (no actual evaluation performed)")
    except Exception as e:
        typer.echo(f"Error: {e}", err=True)
        sys.exit(1)


@app.command()
def serve(
    port: int = typer.Option(8080, help="Port for the server"),
) -> None:
    """Start the self-calibration server (passthrough until model exists)."""
    typer.echo(f"Starting selfcal server on port {port}")
    typer.echo("Server stub: passthrough mode until gradient model is implemented")
    # In a full implementation, this would start a uvicorn/fastapi server
    # that handles ISMRMRD MRD protocol and calls the recon function.


if __name__ == "__main__":
    app()
