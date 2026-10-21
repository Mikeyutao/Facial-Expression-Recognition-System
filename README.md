# Cross-Cultural Facial Expression Recognition System

This repository contains the group implementation of a seven-class facial-expression recognition system. The planned pipeline detects and aligns faces with RetinaFace, classifies each aligned face with either YOLO11 or a transfer-learning CNN, and later exposes the selected model through a unified application.

The repository is being developed in four rounds. P0 established the environment and module boundaries. P1 added training and unified evaluation. P2 adds portable model inference and M5's unified image/video/webcam backend runner. The Gradio application remains P3 work.

## Current components

| Owner | Component | Current location |
| --- | --- | --- |
| M1 | Dataset guidance, cleaning, balancing and statistics | `daaset/` |
| M2 | RetinaFace network, detection, cropping and alignment | `Pytorch_Retinaface/`, `demo/combined/backend/` |
| M3 | YOLO training, class-imbalance experiments, inference and ONNX export | `emotion_recognition/YOLO_train/` |
| M4 | CNN training, fine-tuning and domain adaptation | `emotion_recognition/backbone_train/` |
| M5 | Environment, unified evaluation, and backend runner | `env_check.py`, `evaluation/`, `demo/combined/backend/runner.py` |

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
├── tests/                               # Unit and integration-interface checks
├── env_check.py                         # M5: environment and module diagnostics
├── requirements.txt                     # M5: P0 Python dependencies
└── README.md
```

Datasets, trained weights, training runs, and private annotations are intentionally excluded from Git. See `daaset/data_readme.md` for the expected local data layout.

## Supported environment

- Python 3.10 or 3.11
- macOS Apple Silicon using MPS or CPU
- Linux or Windows using NVIDIA CUDA or CPU

The dependency file is platform-neutral. It does not contain the CUDA-only `+cu121` wheels from the earlier backup project, so it can also be installed on Apple Silicon. For an NVIDIA training server, install the appropriate PyTorch build for that server before installing the remaining requirements.

## Installation

From the repository root:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Windows PowerShell activation:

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

```bash
# YOLO
python -m evaluation.cli --backend yolo --weights best.pt \
  --data daaset/RAF-DB/test --output runs/evaluation/yolo-rafdb

# timm/CNN
python -m evaluation.cli --backend cnn --weights best_model.pth \
  --architecture mobilenetv3_large_100 --drop-rate 0.5 \
  --data daaset/RAF-DB/test --output runs/evaluation/cnn-rafdb
```

Each run saves machine-readable metrics, per-sample predictions, per-class metrics, and raw/normalized confusion matrices. See `evaluation/README.md` for supported checkpoints and complete examples.

## Unified backend runner (M5 P2)

The command-line backend connects RetinaFace detection and five-point alignment to a YOLO, timm/CNN, or ONNX expression classifier. It supports a single image, a complete video, or a local webcam without Gradio:

```bash
python -m demo.combined.backend.runner --help
```

Annotated media and structured JSON/JSONL results can be written under `runs/inference/`. See `demo/combined/backend/README.md` for complete commands and backend-specific requirements.

## Current limitations

- Dataset files are not included and must be obtained under their respective licences.
- Model weights are not included.
- The CNN training baseline still contains experiment-machine dataset and GPU settings. Update them before training.
- P1 provides the evaluation code but no claimed benchmark numbers without the corresponding licensed datasets and trained checkpoints.
- Final model selection, Gradio integration, and end-to-end demonstration are scheduled for P3.
- Expression predictions describe visible facial appearance and must not be treated as a reliable measurement of a person's internal emotional state.

## Development rounds

| Round | M5 responsibility |
| --- | --- |
| P0 | README, dependencies, environment verification |
| P1 | Unified model evaluation code |
| P2 | Unified backend runner for image, video, and webcam inference without Gradio |
| P3 | Final evaluation, model selection, Gradio integration, and end-to-end testing |

