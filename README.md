# Cross-Cultural Facial Expression Recognition System

This repository contains the group implementation of a seven-class facial-expression recognition system. The pipeline detects and aligns faces with RetinaFace and classifies each aligned face with a configured YOLO, CNN or ONNX expression model. The supported deployable models share one backend interface and remain available for comparison and demonstration.

The repository is being developed in four rounds. P0 established the environment and module boundaries. P1 added training and unified evaluation. P2 added portable model inference and the unified backend runner. P3 adds multi-model result consolidation, multi-face visualization, and a complete Gradio application.

## Current components

| Owner | Component | Current location |
| --- | --- | --- |
| M1 | Dataset guidance, cleaning, balancing and statistics | `daaset/` |
| M2 | RetinaFace network, detection, cropping and alignment | `Pytorch_Retinaface/`, `demo/combined/backend/` |
| M3 | YOLO training, class-imbalance experiments, inference and ONNX export | `emotion_recognition/YOLO_train/` |
| M4 | CNN training, fine-tuning and domain adaptation | `emotion_recognition/backbone_train/` |
| Fusion | Four frozen CNNs, balanced MLP stacking, evaluation and complete ONNX export | `model_fusion/` |
| M5 | Environment, unified evaluation, model comparison, backend runner and Gradio integration | `env_check.py`, `evaluation/`, `demo/combined/backend/runner.py`, `demo/combined/gradio_app.py` |

## Shared model interface

Every training, export, evaluation, and inference component must use this class order:

| Class ID | Label |
| ---: | --- |
| 0 | Neutral |
| 1 | Happy |
| 2 | Sad |
| 3 | Surprise |
| 4 | Fear |
| 5 | Disgust |
| 6 | Anger |

Changing the order in one component without updating the others produces incorrect labels even when the program runs successfully. YOLO folder order must therefore be converted with `emotion_recognition.YOLO_train.labels.reorder_probs`.

## Repository layout

```text
Facial-Expression-Recognition-System/
├── Pytorch_Retinaface/                 # M2: detector network and configuration
├── daaset/                              # M1: dataset documentation (data is not committed)
├── emotion_recognition/
│   ├── YOLO_train/                      # M3: YOLO training and inference
│   └── backbone_train/                  # M4: CNN training and adaptation
├── evaluation/                          # M5: common metrics and model adapters
├── model_fusion/                        # Four-CNN fusion training and ONNX export
├── tests/                               # Unit and integration-interface checks
├── env_check.py                         # M5: environment and module diagnostics
├── requirements.txt                     # M5: P0 Python dependencies
└── README.md
```

Datasets, trained weights, training runs, and private annotations are intentionally excluded from Git. See `daaset/data_readme.md` for the expected local data layout.

## Supported environment

- Python 3.10 or 3.11
- Windows 11 with NVIDIA CUDA or CPU
- Linux with NVIDIA CUDA or CPU
- macOS Apple Silicon with MPS or CPU

The dependency file keeps the PyTorch build platform-neutral. Install the
appropriate PyTorch build for the target machine before installing the remaining
requirements. The platform-specific ONNX Runtime package provides the available
hardware execution providers together with a CPU fallback.

## Installation

### Windows 11 with NVIDIA GPU

The recommended Windows setup uses a Conda prefix environment stored in
`.venv`. From Windows PowerShell in the repository root:

```powershell
conda create --prefix .\.venv python=3.11 -y
conda activate .\.venv
python -m pip install --upgrade pip
python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements.txt
python env_check.py
```

When the prefix already exists, only `conda activate .\.venv` is required.
This Conda prefix does not contain `.venv\Scripts\Activate.ps1`; that path only
exists for an environment created with Python's built-in `venv` module.

### Standard Python virtual environment

On Linux or macOS, from the repository root:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Alternatively, a standard Windows virtual environment can be created with the
built-in launcher. The GPU-enabled ONNX Runtime package also provides a CPU
fallback when CUDA is unavailable:

```powershell
py -3.10 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

The OpenCV package includes desktop/video support needed by the later webcam interface. On a display-free training server, the dependency resolver may also install the headless OpenCV variant required by Albumentations.

## Verification

Run the environment and import check:

```bash
python env_check.py
```

The command reports the Python version, operating system, PyTorch accelerator, dependency versions, and import status for the integrated modules. It exits with a non-zero status when a required package or module cannot be imported.

Run the repository tests:

```bash
python -m unittest discover -s tests -v
```

The integration baseline is accepted when dependency installation succeeds, `env_check.py` reports `PASS`, and the test suite passes.

## Unified evaluation (M5 P1)

Both model families use one class order and one definition of Accuracy, Macro Recall, Macro F1 and the confusion matrices. Point `--data` at a single seven-class split.

```powershell
# YOLO
python -m evaluation.cli --backend yolo --weights best.pt `
  --data daaset/RAF-DB/test --output runs/evaluation/yolo-rafdb

# timm/CNN
python -m evaluation.cli --backend cnn --weights best_model.pth `
  --architecture mobilenetv3_large_100 --drop-rate 0.5 `
  --data daaset/RAF-DB/test --output runs/evaluation/cnn-rafdb
```

Each run saves machine-readable metrics, per-sample predictions, per-class metrics, and raw/normalized confusion matrices. See `evaluation/README.md` for supported checkpoints and complete examples.

## Unified backend runner (M5 P2)

The command-line backend connects RetinaFace detection and five-point alignment to a YOLO, timm/CNN, or ONNX expression classifier. It supports a single image, a complete video, or a local webcam without Gradio:

```bash
python -m demo.combined.backend.runner --help
```

Annotated media and structured JSON/JSONL results can be written under `runs/inference/`. MP4 output is delivered as browser-compatible H.264/yuv420p with fast-start metadata; the bundled FFmpeg also retains the input audio track when one exists. See `demo/combined/backend/README.md` for complete commands and backend-specific requirements.

## Gradio demonstration (M5 P3)

The Gradio interface supports uploaded images, uploaded videos and browser webcam input, including a high-frame-rate webcam mode that keeps the camera preview in the browser and overlays the latest detections. The expression model can be switched at runtime from the models listed in `evaluation/model_candidates.json`. It uses the same detector, classifier and multi-face result mapping as the command-line runner. All launch paths apply the project theme and CSS through Gradio 6's `launch()` API:

```powershell
python -m demo.combined.gradio_app `
  --detector-weights Pytorch_Retinaface/trained_models/mobilenet0.25_Final.pth `
  --expression-backend onnx `
  --expression-weights emotion_recognition/ONNX_models/ONNX_dann/best_model.onnx `
  --expression-device cuda
```

Run `python -m demo.combined.e2e_validation --help` for the reproducible image/video acceptance command. Full examples are documented in `demo/combined/README.md`.

## Four-CNN fusion

The [fusion module](model_fusion/README.md) combines four frozen CNNs with a class-balanced MLP and exports the complete image-to-logits pipeline as one ONNX model. It provides data auditing, cached prediction extraction, thirteen validation comparisons, final testing and export validation. Its README includes environment setup, configurable relative data/weight paths and staged run commands.

On the local audited, filtered FER2013 test split (3,557 images), the final fusion achieves **Accuracy 59.04%, Macro F1 52.11% and Macro Recall 57.55%**. These scores use the fusion protocol documented in the [technical document](model_fusion/FUSION_TECHNICAL_DOCUMENTATION.md). The [development guide](model_fusion/FUSION_DEVELOPMENT_GUIDE.md) describes module responsibilities and interface contracts.

## Current limitations

- Dataset files are not included and must be obtained under their respective licences.
- Model weights are not included.
- The CNN training baseline still contains experiment-machine dataset and GPU settings. Update them before training.
- P1 provides the evaluation code but no claimed benchmark numbers without the corresponding licensed datasets and trained checkpoints.
- The CNN, DANN, YOLO and Fusion results are recorded in `evaluation/REFERENCE_MODEL_RESULTS.md`. Fusion scores use the separate filtered FER2013 held-out test protocol described above and should not be directly ranked against results from different datasets or splits.
- The checked cross-dataset and GPU runs are supplementary M5 benchmarks. They do not choose a single deployment model: every configured ONNX or YOLO artifact remains deployable through the common backend.
- Expression predictions describe visible facial appearance and must not be treated as a reliable measurement of a person's internal emotional state.

## Development rounds

| Round | M5 responsibility |
| --- | --- |
| P0 | README, dependencies, environment verification |
| P1 | Unified model evaluation code |
| P2 | Unified backend runner for image, video, and webcam inference without Gradio |
| P3 | Multi-model result consolidation, Gradio integration, and end-to-end testing |

