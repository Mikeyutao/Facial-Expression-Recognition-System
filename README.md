# Cross-Cultural Facial Expression Recognition System

This repository contains the group implementation of a seven-class facial-expression recognition system. The planned pipeline detects and aligns faces with RetinaFace, classifies each aligned face with either YOLO11 or a transfer-learning CNN, and later exposes the selected model through a unified application.

The repository is being developed in four rounds. The current `M5` contribution is the P0 environment and integration baseline: installation instructions, dependency definitions, and an executable environment check. Model evaluation, unified inference, and the Gradio interface belong to P1-P3 and are not implemented in this round.

## Current P0 components

| Owner | Component | Current location |
| --- | --- | --- |
| M1 | Dataset guidance and the shared label convention | `daaset/data_readme.md` |
| M2 | RetinaFace network structure and backbone configuration | `Pytorch_Retinaface/` |
| M3 | YOLO class mapping and training configuration | `emotion_recognition/YOLO_train/` |
| M4 | CNN dataset loader and training baseline | `emotion_recognition/backbone_train/` |
| M5 | Project setup, dependencies, and environment verification | `README.md`, `requirements.txt`, `env_check.py` |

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
│   ├── YOLO_train/                      # M3: YOLO label/config baseline
│   └── backbone_train/                  # M4: CNN training baseline
├── tests/                               # Import and interface checks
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

## P0 verification

Run the environment and import check:

```bash
python env_check.py
```

The command reports the Python version, operating system, PyTorch accelerator, dependency versions, and import status for the M1-M4 modules. It exits with a non-zero status when a required package or module cannot be imported.

Run the repository tests:

```bash
python -m unittest discover -s tests -v
```

P0 is accepted when dependency installation succeeds, `env_check.py` reports `PASS`, and the test suite passes.

## Current limitations

- Dataset files are not included and must be obtained under their respective licences.
- Model weights are not included in P0.
- The CNN training baseline still contains experiment-machine dataset and GPU settings. Update them before training.
- YOLO training, unified evaluation, model export, inference runners, and Gradio integration are scheduled for later rounds.
- Expression predictions describe visible facial appearance and must not be treated as a reliable measurement of a person's internal emotional state.

## Development rounds

| Round | M5 responsibility |
| --- | --- |
| P0 | README, dependencies, environment verification |
| P1 | Unified model evaluation code |
| P2 | Unified backend runner for image, video, and webcam inference without Gradio |
| P3 | Final evaluation, model selection, Gradio integration, and end-to-end testing |

