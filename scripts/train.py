"""Fine-tune a detector and track the run in MLflow.

python scripts/train.py --data path/to/dataset.yaml --epochs 50

Serve the result with SMARTVISION_WEIGHTS=<path printed at the end>.
"""

import argparse
from pathlib import Path

import mlflow
from mlflow_utils import clean_metrics, start_run
from ultralytics import YOLO


def log_epoch(trainer) -> None:
    mlflow.log_metrics(clean_metrics(trainer.metrics), step=trainer.epoch)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True, help="Ultralytics dataset YAML")
    parser.add_argument("--weights", default="models/yolov8n.pt", help="starting weights")
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--image-size", type=int, default=640)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--device")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    with start_run(f"train-{Path(args.data).stem}"):
        mlflow.log_params(vars(args))
        model = YOLO(args.weights)
        model.add_callback("on_fit_epoch_end", log_epoch)
        model.train(
            data=args.data,
            epochs=args.epochs,
            imgsz=args.image_size,
            batch=args.batch,
            device=args.device,
            seed=args.seed,
        )
        best = Path(model.trainer.best)
        mlflow.log_artifact(str(best), "weights")
        mlflow.log_artifact(str(best.parent.parent / "results.csv"))
    print(f"Best weights: {best}")


if __name__ == "__main__":
    main()
