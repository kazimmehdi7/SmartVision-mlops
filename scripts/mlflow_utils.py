"""MLflow setup shared by the training and evaluation scripts."""

import os
import re

import mlflow


def start_run(name: str) -> mlflow.ActiveRun:
    """Start a run in the smartvision experiment, stored in ./mlflow.db by default."""
    mlflow.set_tracking_uri(os.getenv("MLFLOW_TRACKING_URI", "sqlite:///mlflow.db"))
    mlflow.set_experiment("smartvision")
    return mlflow.start_run(run_name=name)


def clean_metrics(metrics: dict) -> dict[str, float]:
    """MLflow rejects names such as 'metrics/mAP50(B)'."""
    return {re.sub(r"\(.*\)", "", name): float(value) for name, value in metrics.items()}
