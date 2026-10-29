# M5 P3 real end-to-end acceptance

Status: **passed** on 2026-10-28.

This check used the production M5 path rather than test doubles:

- RetinaFace MobileNet0.25 detector on CUDA;
- the `cnn-dann` ONNX model as the reference expression model for this acceptance run;
- the shared image, video, webcam and Gradio integration code.

## Results

| Check | Result |
| --- | --- |
| Checkpoint compatibility | 300 detector tensors used, 0 missing, 0 unused |
| Multi-face image | 6 faces detected and classified; annotated image and JSON written |
| Demonstration video | 30 frames written; 15 detection frames; 90 face results; H.264 output |
| Physical webcam | 10 frames processed; 5 detection frames; 5 face results |
| Gradio launch | Models loaded; local application returned HTTP 200 |
| Automated tests | 105 passed with `python -m unittest discover -s tests -v` |

The image inference time in the raw report includes initial ONNX CUDA session
warm-up and is not used as a steady-state latency figure. The separate M5 GPU
benchmark remains the source for model latency and throughput claims.

This acceptance run validates one configured model through the complete media
and UI path. It does not exclude the other YOLO, CNN or ONNX models supported by
the shared runner.

Generated media and detailed raw reports are retained locally under
`runs/m5-p3-acceptance/`. Model weights and test media remain local and are not
tracked by Git. Portable identifiers, hashes and raw acceptance counts are in
[`acceptance.json`](acceptance.json).
