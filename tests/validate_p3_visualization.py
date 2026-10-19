"""Real RetinaFace + P3 rendering validation; expression labels are explicitly synthetic.

This validates P2 FrameResult consumption and pixel rendering with the local
RetinaFace checkpoint.  It does not validate an M3/M4 expression checkpoint.
"""

from argparse import Namespace
import json
from pathlib import Path
from time import perf_counter

import cv2

from demo.combined.backend.face_detection import prepare_detector
from demo.combined.backend.pipeline import process_image_input
from demo.combined.backend.result_mapping import build_visible_face_pairs, render_frame_result


ROOT = Path(__file__).resolve().parents[1]
CHECKPOINT = ROOT / "Pytorch_Retinaface" / "trained_models" / "mobilenet0.25_Final.pth"
IMAGE_DIR = ROOT / "demo" / "test_data"
OUTPUT_DIR = ROOT / "validation_outputs" / "p3_m2"
IMAGE_NAMES = ("image.png", "multiface.png", "multiface_small.png")
LABELS = ("Neutral", "Happy", "Sad", "Surprise", "Fear", "Disgust", "Anger")


def make_args():
    return Namespace(network="mobile0.25", trained_model=str(CHECKPOINT), cpu=True, confidence_threshold=0.02, top_k=5000, nms_threshold=0.4, keep_top_k=750, vis_thres=0.6, min_face_side_expression=20, frame_interval=2, camera_id=0)


def main():
    if not CHECKPOINT.is_file():
        raise FileNotFoundError(f"RetinaFace checkpoint not found: {CHECKPOINT}")
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    args = make_args()
    net, cfg, device = prepare_detector(args)
    report = {"device": str(device), "expression_source": "synthetic labels for renderer validation only; no M3/M4 expression checkpoint", "images": []}
    for image_name in IMAGE_NAMES:
        pipeline_started = perf_counter()
        result = process_image_input(net, cfg, device, args, image_path=IMAGE_DIR / image_name)
        pipeline_seconds = perf_counter() - pipeline_started
        expressions = {
            face["detection_index"]: {"top_class": LABELS[face["detection_index"] % len(LABELS)], "confidence": 0.5 + 0.05 * (face["detection_index"] % 5), "all_scores": {}}
            for face in result["faces"]
        }
        render_started = perf_counter()
        pairs, mapping_errors = build_visible_face_pairs(result, expressions, vis_thres=args.vis_thres)
        annotated = render_frame_result(result, expressions, vis_thres=args.vis_thres)
        render_seconds = perf_counter() - render_started
        output_path = OUTPUT_DIR / f"{Path(image_name).stem}_annotated_synthetic_expression.png"
        if not cv2.imwrite(str(output_path), annotated):
            raise OSError(f"Could not write {output_path}")
        report["images"].append({"name": image_name, "detections": int(len(result["detections"])), "p3_visible_pairs": len(pairs), "mapping_errors": mapping_errors, "p1_p2_pipeline_seconds": round(pipeline_seconds, 4), "p3_mapping_and_render_seconds": round(render_seconds, 4), "output": str(output_path.relative_to(ROOT))})
        print(report["images"][-1])
    manifest = OUTPUT_DIR / "results.json"
    manifest.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"results: {manifest}")


if __name__ == "__main__":
    main()
