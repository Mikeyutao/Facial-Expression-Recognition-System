"""Command-line entry point for unified YOLO/CNN evaluation."""

from __future__ import annotations

import argparse
from datetime import datetime
from pathlib import Path

from .core import evaluate_samples, save_report
from .dataset import collect_image_samples
from .predictors import CnnPredictor, OnnxPredictor, YoloPredictor


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description="Evaluate a YOLO, timm/CNN, or ONNX model with one metric definition"
    )
    parser.add_argument("--backend", required=True, choices=("yolo", "cnn", "onnx"))
    parser.add_argument("--weights", required=True, help="Model checkpoint")
    parser.add_argument("--data", required=True, help="One split containing seven class folders")
    parser.add_argument("--output", help="Report directory")
    parser.add_argument("--model-name", help="Name stored in report metadata")
    parser.add_argument("--dataset-name", help="Dataset/split name stored in report metadata")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--image-size", type=int, default=224)
    parser.add_argument("--device", default="auto", help="auto, cpu, mps, cuda, or cuda:N")
    parser.add_argument("--architecture", help="Required for CNN, e.g. mobilenetv3_large_100")
    parser.add_argument("--drop-rate", type=float, default=0.0, help="CNN architecture dropout")
    return parser.parse_args(argv)


def build_predictor(args):
    if args.backend == "yolo":
        return YoloPredictor(args.weights, args.image_size, args.device)
    if args.backend == "onnx":
        return OnnxPredictor(args.weights, args.image_size, args.device)
    if not args.architecture:
        raise ValueError("--architecture is required when --backend cnn")
    return CnnPredictor(
        args.weights,
        args.architecture,
        args.image_size,
        args.device,
        args.drop_rate,
    )


def main(argv=None):
    args = parse_args(argv)
    samples = collect_image_samples(args.data)
    predictor = build_predictor(args)
    result, predictions, probabilities = evaluate_samples(samples, predictor, args.batch_size)

    timestamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    output = args.output or str(Path("runs") / "evaluation" / f"{args.backend}-{timestamp}")
    report_dir = save_report(
        result,
        samples,
        predictions,
        probabilities,
        output,
        metadata={
            "backend": args.backend,
            "model_name": args.model_name or args.architecture or Path(args.weights).stem,
            "weights": str(Path(args.weights).expanduser().resolve()),
            "dataset": args.dataset_name or Path(args.data).name,
            "data_dir": str(Path(args.data).expanduser().resolve()),
            "image_size": args.image_size,
            "batch_size": args.batch_size,
            "device": args.device,
        },
    )
    print(f"Samples:      {result.sample_count}")
    print(f"Accuracy:     {result.accuracy:.4f}")
    print(f"Macro Recall: {result.macro_recall:.4f}")
    print(f"Macro F1:     {result.macro_f1:.4f}")
    print(f"Report:       {report_dir}")
    return result


if __name__ == "__main__":
    main()
