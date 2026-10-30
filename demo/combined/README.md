# Complete Gradio demo and P3 acceptance

The Gradio application is a UI adapter around `UnifiedRunner`. It does not contain a second inference implementation or hard-coded machine paths. Supply one RetinaFace checkpoint and any supported deployable expression checkpoint when launching it. Each application process loads one configured expression model; changing the backend and checkpoint arguments switches models without changing the application code.

## Launch

```powershell
python -m demo.combined.gradio_app `
  --detector-weights Pytorch_Retinaface/trained_models/mobilenet0.25_Final.pth `
  --expression-backend onnx `
  --expression-weights emotion_recognition/ONNX_models/ONNX_dann/best_model.onnx `
  --expression-device cuda `
  --server-name 127.0.0.1 `
  --server-port 7860
```

Use `--expression-backend yolo` with a classification `.pt` checkpoint, or `--expression-backend cnn` with `--architecture` and the matching PyTorch checkpoint. Image and webcam components exchange RGB arrays with Gradio; the boundary adapter converts them correctly for the BGR backend. Videos are written to unique files under `runs/gradio/` and transcoded with the bundled FFmpeg to H.264/yuv420p MP4 with fast-start metadata. The first input audio stream is retained when present, so the result can be played directly by common browsers.

`launch_app()` is the shared launch entry point. It passes the theme and CSS to `launch()` as required by Gradio 6, including programmatic launches that use `prevent_thread_lock=True`. It also pins Gradio's built-in text to English in the served page, so browsers set to another language do not mix languages in the interface.

## Switching expression models

The sidebar's **Expression model** dropdown switches the classifier used by the Image, Video and Webcam tabs while the app runs. Its entries come from `evaluation/model_candidates.json` (override with `--model-manifest`, or pass an empty value to disable switching); entries whose weights are not present locally are left out. The model given by `--expression-backend`/`--expression-weights` is selected at startup and added to the list if the manifest does not contain it.

Only the expression classifier changes: the RetinaFace detector stays loaded. Each model loads on first selection (well under two seconds per model on the reference GPU machine) and stays in memory, so switching back is instant. If a model fails to load, a warning is shown and the previous model stays active. The model card shows the active model, backend and weights file.

## Webcam modes

The Webcam tab offers two modes:

- **High frame rate** (default): the browser shows the camera preview at its native frame rate and draws boxes, labels and probability cards on top. Frames are downscaled to at most 640 px, JPEG-encoded and posted one at a time to `POST /fer/live/frame`, which returns detections as JSON without sending an image back. The preview therefore stays smooth while the overlay updates as fast as the backend can analyze frames. The panel shows camera FPS, analysis FPS, round-trip latency and the face count. `launch_app(..., controller=controller)` mounts this endpoint; `main()` does so automatically.
- **Standard**: Gradio's streaming image component, which sends each analyzed frame back to the browser as an annotated image.

Browsers only allow camera access on `localhost`/`127.0.0.1` or over HTTPS. The camera is released when **Stop** is pressed or the panel is hidden.

RetinaFace prior boxes are cached per frame size in the detector, because generating them in Python dominated per-frame detection time for camera and video input.

## End-to-end acceptance and demonstration video

The acceptance command runs the same production path without opening a web browser. When `--video` is supplied, the annotated output is the demonstration video.

```powershell
python -m demo.combined.e2e_validation `
  --detector-weights Pytorch_Retinaface/trained_models/mobilenet0.25_Final.pth `
  --expression-backend onnx `
  --expression-weights emotion_recognition/ONNX_models/ONNX_dann/best_model.onnx `
  --expression-device cuda `
  --image demo/test_data/multiface.png `
  --video demo/test_data/video.mp4 `
  --output-dir runs/p3-acceptance
```

Successful execution writes:

- `e2e/annotated-image.jpg` and its JSON result;
- a uniquely named annotated demonstration video and JSONL frame results;
- `e2e/e2e-report.json` containing the exact model paths, environment and summaries.

The acceptance command fails if the annotated files are empty, the image has no
classified face, or the demonstration video has no detected faces. Use media
that visibly contains at least one face.

The repository does not include licensed datasets or trained weights, so real accuracy figures and meaningful demo artifacts require the configured checkpoints. Tests use controlled doubles for camera lifecycle and UI contracts rather than claiming a physical-camera result.
