# Unified Backend Runner (M5 P2)

The backend runner connects the P2 media pipeline to a seven-class YOLO, timm/CNN, or ONNX expression classifier. It supports images, videos, and a local webcam without importing Gradio.

Every mode requires a RetinaFace checkpoint and an expression checkpoint. The expression output order is always:

```text
Neutral, Happy, Sad, Surprise, Fear, Disgust, Anger
```

Native YOLO class names are converted automatically. CNN and ONNX checkpoints must have been trained/exported in the project order.

## Image

```powershell
python -m demo.combined.backend.runner `
  --mode image `
  --input demo/test_data/image.jpg `
  --output runs/inference/image-result.jpg `
  --detector-weights Pytorch_Retinaface/trained_models/mobilenet0.25_Final.pth `
  --expression-backend yolo `
  --expression-weights runs/yolo/rafdb/weights/best.pt
```

The runner writes the annotated image and a neighboring `.json` result.

## Video

```powershell
python -m demo.combined.backend.runner `
  --mode video `
  --input input.mp4 `
  --output runs/inference/video-result.mp4 `
  --frame-interval 2 `
  --detector-weights Pytorch_Retinaface/trained_models/mobilenet0.25_Final.pth `
  --expression-backend onnx `
  --expression-weights models/expression.onnx
```

The annotated video has a neighboring `.jsonl` file containing results for every decoded frame. Frames skipped by `--frame-interval` are preserved but are not assigned fabricated detections.

An `.mp4` output is first rendered by OpenCV and then atomically converted by the bundled FFmpeg to H.264 with `yuv420p` pixel format and fast-start metadata. If the input has audio, its first audio stream is copied into the delivery artifact as AAC. This avoids the browser playback failure caused by OpenCV's `mp4v` output and does not require a system FFmpeg installation. Non-MP4 outputs keep the original OpenCV writer behavior.

## Webcam

```powershell
python -m demo.combined.backend.runner `
  --mode webcam `
  --camera-id 0 `
  --detector-weights Pytorch_Retinaface/trained_models/mobilenet0.25_Final.pth `
  --expression-backend cnn `
  --expression-weights runs/cnn/models/best_model.pth `
  --architecture mobilenetv3_large_100 `
  --drop-rate 0.5
```

Press `q` to stop the OpenCV preview. For a headless smoke test, add `--no-display --max-frames 100`; add `--output result.mp4` to record it.

## Backend-specific options

- `yolo`: an Ultralytics classification checkpoint; class probabilities are reordered automatically.
- `cnn`: a timm checkpoint plus matching `--architecture`, `--drop-rate`, and `--image-size`.
- `onnx`: a single-input model producing `(N, 7)` logits or probabilities in project order. Dynamic and fixed batch models are supported.

The command-line runner performs inference only. Gradio integration belongs to P3.
