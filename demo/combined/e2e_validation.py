"""Create reproducible image/video artifacts for the P3 end-to-end check."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import platform
from typing import Sequence

from demo.combined.backend.runner import UnifiedRunner
from demo.combined.gradio_app import GradioController


def _require_artifact(path: str | Path, label: str) -> Path:
    artifact = Path(path)
    if not artifact.is_file() or artifact.stat().st_size == 0:
        raise RuntimeError(f"{label} was not created: {artifact}")
    return artifact


def _classified_face_count(image_summary: dict) -> int:
    return sum("expression" in face for face in image_summary.get("faces", []))


def build_parser() -> argparse.ArgumentParser:
    from demo.combined.gradio_app import build_parser as build_gradio_parser

    parent = build_gradio_parser()
    parser = argparse.ArgumentParser(
        description="Run P3 end-to-end validation without starting a web server",
        parents=[parent],
        add_help=False,
    )
    parser.add_argument("--image", required=True)
    parser.add_argument("--video")
    return parser


def main(argv: Sequence[str] | None = None) -> dict:
    args = build_parser().parse_args(argv)
    output = Path(args.output_dir).expanduser().resolve() / "e2e"
    output.mkdir(parents=True, exist_ok=True)
    runner = UnifiedRunner.from_args(args)
    controller = GradioController(runner, output_dir=output, vis_thres=args.vis_thres)

    image_summary = runner.run_image(args.image, output / "annotated-image.jpg")
    _require_artifact(image_summary["output_path"], "annotated image")
    if _classified_face_count(image_summary) == 0:
        raise RuntimeError("End-to-end image check produced no classified faces")
    report = {
        "status": "passed",
        "python": platform.python_version(),
        "platform": platform.platform(),
        "detector_weights": str(Path(args.trained_model).expanduser().resolve()),
        "expression_backend": args.expression_backend,
        "expression_weights": str(Path(args.expression_weights).expanduser().resolve()),
        "image": image_summary,
        "video": None,
    }
    if args.video:
        _, report["video"] = controller.process_video(args.video)
        _require_artifact(report["video"]["output_path"], "annotated demonstration video")
        _require_artifact(report["video"]["results_path"], "video JSONL results")
        if int(report["video"].get("faces", 0)) == 0:
            raise RuntimeError("End-to-end video check produced no detected faces")
    report_path = output / "e2e-report.json"
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"End-to-end validation passed: {report_path}")
    return report


if __name__ == "__main__":
    main()
