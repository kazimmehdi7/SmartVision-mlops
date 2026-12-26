"""Measure detection accuracy and log it to MLflow.

python scripts/evaluate.py --weights models/yolov8n.pt --data configs/coco-val2017.yaml
"""

import argparse
from pathlib import Path

import mlflow
from mlflow_utils import clean_metrics, start_run
from ultralytics import YOLO


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", default="models/yolov8n.pt")
    parser.add_argument("--data", default="configs/coco-val2017.yaml")
    parser.add_argument("--image-size", type=int, default=640)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--device")
    args = parser.parse_args()

    with start_run(f"evaluate-{Path(args.weights).stem}"):
        mlflow.log_params(vars(args))
        results = YOLO(args.weights, task="detect").val(
            data=args.data,
            imgsz=args.image_size,
            batch=args.batch,
            device=args.device,
            plots=False,
        )
        metrics = clean_metrics(results.results_dict)
        mlflow.log_metrics(metrics)
    for name, value in metrics.items():
        print(f"{name}: {value:.4f}")


if __name__ == "__main__":
    main()
