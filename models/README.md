# Local model inventory

Model binaries are supplied separately and ignored by Git. This inventory records
the model mapping and paths used by the demonstration and unified evaluation tools.
Do not treat a folder name or a training metric as a comparable benchmark;
all candidates must be evaluated on the same local splits with
`evaluation.cli`.

The root of the submitted `Models.zip` directly contains the original
`RetinaFace_model`, `ONNX_models`, and `YOLO_models` directories. There is no
additional Models directory inside the archive. Extract it separately from the
code archive, then follow the model-path mapping and PowerShell copy commands in
the root `README.md`. This keeps the three extracted model folders unchanged.
Keep every `.onnx.data` file beside its matching `.onnx` file.

## Face detectors

| Detector | Local path | Use |
| --- | --- | --- |
| RetinaFace MobileNet0.25 | `Pytorch_Retinaface/trained_models/mobilenet0.25_Final.pth` | Default detector; launch with `--network mobile0.25`. |
| RetinaFace ResNet50 | `Pytorch_Retinaface/trained_models/Resnet50_Final.pth` | Optional larger detector; launch with `--network resnet50`. |

## Candidates

| Family | Candidate | Local path | Artifact details |
| --- | --- | --- | --- |
| Fusion | Stacked fusion ONNX | `models/fusion/best_model.onnx` | Embedded metadata describes four CNN outputs plus a balanced MLP. |
| CNN/ONNX | ONNX 65.8 | `emotion_recognition/ONNX_models/ONNX_65_8/best_model.onnx` | External tensor data must remain beside the ONNX file. |
| CNN/ONNX | ONNX DANN | `emotion_recognition/ONNX_models/ONNX_dann/best_model.onnx` | External tensor data must remain beside the ONNX file. |
| CNN/ONNX | ONNX fine-tune 96 | `emotion_recognition/ONNX_models/ONNX_finetune_96/best_model.onnx` | AffectNet training followed by Emotion-Domestic fine-tuning. |
| CNN/ONNX | RAF-DB 85 | `emotion_recognition/ONNX_models/RAF_DB_85/best_model.onnx` | Self-contained ONNX model. |
| YOLO | RAF-DB YOLO11m | `runs/yolo/emotion_yolo11m_2026-03-27_19-30-21/weights/best.pt` | `args.yaml` names RAF-DB as the training data and an image size of 320. |
| YOLO | AffectNet YOLO11m enhanced | `runs/yolo/emotion_yolo11m_enhance_2026-01-16_15-34-13/weights/best.pt` | `args.yaml` names AffectNet as the training data and an image size of 224. |

The complete YOLO run directories are retained under `runs/yolo/`, including
`last.pt`, training arguments, curves, and validation confusion matrices.  CNN
models are stored under `emotion_recognition/ONNX_models/`, matching the export
configuration.

## Runtime validation

Each candidate has been loaded from its configured local path and run once through
the project's predictor adapter.  Every candidate produced a finite `(1, 7)`
probability result whose row sums to one.  The YOLO adapters also normalized
their source-specific class names and ordering into the project order:

`Neutral, Happy, Sad, Surprise, Fear, Disgust, Anger`.

## SHA-256 checksums

```text
2979b33ffafda5d74b6948cd7a5b9a7a62f62b949cef24e95fd15d2883a65220  Pytorch_Retinaface/trained_models/mobilenet0.25_Final.pth
6d1de9c2944f2ccddca5f5e010ea5ae64a39845a86311af6fdf30841b0a5a16d  Pytorch_Retinaface/trained_models/Resnet50_Final.pth
95946a638f8c08e816742d7c9994a97c992e8db2feec17b34947dd0f61a97e16  models/fusion/best_model.onnx
664f00771e987ef1a51c54709bf3fa8d0aff117b3d96a4795c322d0a86c7f1cd  emotion_recognition/ONNX_models/ONNX_65_8/best_model.onnx
9b8935da01e877eabc4e124a4a9d12d1b80519605270714f479ece80a735c60b  emotion_recognition/ONNX_models/ONNX_65_8/best_model.onnx.data
2e611c11bdda009ec199d24a2066d88f0917527631ff5e46c748bac557c79c43  emotion_recognition/ONNX_models/ONNX_dann/best_model.onnx
a1e8b6d2fe406099196e6726b17eee3f05aee003fb541eade56cffed8f307836  emotion_recognition/ONNX_models/ONNX_dann/best_model.onnx.data
590ae7454e1857ae752e91c42ad37592326fe20f0040ee662e14d4f63bdeebe4  emotion_recognition/ONNX_models/ONNX_finetune_96/best_model.onnx
0e46167b0e9969a5049d43e59f7721c8787d3b0a22b725f59f69b1991784262d  emotion_recognition/ONNX_models/ONNX_finetune_96/best_model.onnx.data
760961f5894bd9104b33048fe101b13f65077543cc0f6194ad3942c6f3452fb0  emotion_recognition/ONNX_models/RAF_DB_85/best_model.onnx
274b317a4b059efacfba3782505ec68128c74d461ae9dac2684f679866847530  runs/yolo/emotion_yolo11m_2026-03-27_19-30-21/weights/best.pt
aee3686de630cd3bd3bd845afdecc93e876a156487aec4d4ed11bb5be1286154  runs/yolo/emotion_yolo11m_enhance_2026-01-16_15-34-13/weights/best.pt
```
