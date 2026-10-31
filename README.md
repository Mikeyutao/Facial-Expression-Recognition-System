# Facial Expression Recognition System

This repository contains a seven-class facial-expression recognition system for images, videos and live webcam input. The pipeline detects and aligns faces with RetinaFace, runs a selected YOLO, CNN, DANN or Fusion expression model, and returns annotated media together with per-face probabilities and structured results. All deployable models use one class order and one backend contract, allowing the application to switch classifiers without changing the detection or media-processing pipeline.

## Current components

| Owner | Component | Current location |
| --- | --- | --- |
| M1 | Dataset guidance, cleaning, balancing and statistics | `daaset/` |
| M2 | RetinaFace network, detection, cropping and alignment | `Pytorch_Retinaface/`, `demo/combined/backend/` |
| M3 | YOLO training, class-imbalance experiments, inference, Gradio interface and runtime model selection | `emotion_recognition/YOLO_train/`, `demo/combined/gradio_app.py` |
| M4 | CNN training, fine-tuning and domain adaptation | `emotion_recognition/backbone_train/` |
| Fusion | Four frozen CNNs, balanced MLP stacking, evaluation and complete ONNX export | `model_fusion/` |
| M5 | Environment verification, unified evaluation, model comparison, GPU benchmarking, backend validation and end-to-end acceptance | `env_check.py`, `evaluation/`, `demo/combined/backend/runner.py` |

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
├── demo/combined/                       # Integrated command-line and Gradio application
├── evaluation/                          # M5: common metrics and model adapters
├── model_fusion/                        # Four-CNN fusion training and ONNX export
├── models/                              # Local deployable model inventory
├── tests/                               # Unit and integration-interface checks
├── env_check.py                         # M5: environment and module diagnostics
├── requirements.txt                     # Shared Python dependencies
└── README.md
```

Datasets, trained weights, training runs, and private annotations are intentionally excluded from Git. See `daaset/data_readme.md` for the expected local data layout. The separately submitted `Models` package contains the deployable weights used by the application.

## Quick start

The demonstration requires model weights but does not require the training datasets. In the submitted package, the code archive is stored under `Code/`, while `Models.zip` is stored at the submission root. The root of `Models.zip` directly contains `ONNX_models/`, `RetinaFace_model/`, and `YOLO_models/`; there is no additional Models directory inside the archive. Extract both archives first and keep these three model folders unchanged.

Copy the model folders into the extracted repository using the following mapping:

| Models package source | Repository destination |
| --- | --- |
| `RetinaFace_model/trained_models/*` | `Pytorch_Retinaface/trained_models/` |
| `ONNX_models/ONNX_65_8/` | `emotion_recognition/ONNX_models/ONNX_65_8/` |
| `ONNX_models/ONNX_66/` | `emotion_recognition/ONNX_models/ONNX_66/` |
| `ONNX_models/ONNX_dann/` | `emotion_recognition/ONNX_models/ONNX_dann/` |
| `ONNX_models/ONNX_domestic_95/` | `emotion_recognition/ONNX_models/ONNX_domestic_95/` |
| `ONNX_models/ONNX_finetune_96/` | `emotion_recognition/ONNX_models/ONNX_finetune_96/` |
| `ONNX_models/RAF_DB_85/` | `emotion_recognition/ONNX_models/RAF_DB_85/` |
| `ONNX_models/model_fusion/` | `models/fusion/` |
| `YOLO_models/emotion_yolo11m/` | `runs/yolo/emotion_yolo11m_2026-03-27_19-30-21/` |
| `YOLO_models/emotion_yolo11m_enhance/` | `runs/yolo/emotion_yolo11m_enhance_2026-01-16_15-34-13/` |

The same installation can be completed from Windows PowerShell. Set `$models` to the extracted directory that directly contains the three model folders, then run these commands:

```powershell
$repo = "C:\path\to\Code\Facial-Expression-Recognition-System"
$models = "C:\path\to\the-extracted-model-directory"

New-Item -ItemType Directory -Force "$repo\Pytorch_Retinaface\trained_models" | Out-Null
Copy-Item "$models\RetinaFace_model\trained_models\*" "$repo\Pytorch_Retinaface\trained_models" -Recurse -Force

$onnxNames = "ONNX_65_8", "ONNX_66", "ONNX_dann", "ONNX_domestic_95", "ONNX_finetune_96", "RAF_DB_85"
foreach ($name in $onnxNames) {
  New-Item -ItemType Directory -Force "$repo\emotion_recognition\ONNX_models\$name" | Out-Null
  Copy-Item "$models\ONNX_models\$name\*" "$repo\emotion_recognition\ONNX_models\$name" -Recurse -Force
}

New-Item -ItemType Directory -Force "$repo\models\fusion" | Out-Null
Copy-Item "$models\ONNX_models\model_fusion\*" "$repo\models\fusion" -Recurse -Force

New-Item -ItemType Directory -Force "$repo\runs\yolo\emotion_yolo11m_2026-03-27_19-30-21" | Out-Null
Copy-Item "$models\YOLO_models\emotion_yolo11m\*" "$repo\runs\yolo\emotion_yolo11m_2026-03-27_19-30-21" -Recurse -Force

New-Item -ItemType Directory -Force "$repo\runs\yolo\emotion_yolo11m_enhance_2026-01-16_15-34-13" | Out-Null
Copy-Item "$models\YOLO_models\emotion_yolo11m_enhance\*" "$repo\runs\yolo\emotion_yolo11m_enhance_2026-01-16_15-34-13" -Recurse -Force
```

The copy should create the following required files:

```text
Pytorch_Retinaface/trained_models/mobilenet0.25_Final.pth
emotion_recognition/ONNX_models/ONNX_65_8/best_model.onnx
emotion_recognition/ONNX_models/ONNX_dann/best_model.onnx
emotion_recognition/ONNX_models/ONNX_finetune_96/best_model.onnx
emotion_recognition/ONNX_models/RAF_DB_85/best_model.onnx
models/fusion/best_model.onnx
runs/yolo/emotion_yolo11m_2026-03-27_19-30-21/weights/best.pt
runs/yolo/emotion_yolo11m_enhance_2026-01-16_15-34-13/weights/best.pt
```

The Models package also installs `Pytorch_Retinaface/trained_models/Resnet50_Final.pth` for the optional ResNet50 detector configuration and retains the additional supplied ONNX checkpoints. ONNX models that include a matching `.onnx.data` file must keep that file beside the `.onnx` file. The deployable expression-model inventory and SHA-256 checksums are listed in `models/README.md`.

After installing the environment as described below, verify the installation:

```powershell
python env_check.py
python -m unittest discover -s tests -v
python -X utf8 -m unittest discover -s model_fusion -p test_cnn4.py -v
```

Launch the Gradio application with the DANN model on an NVIDIA GPU:

```powershell
python -m demo.combined.gradio_app `
  --detector-weights Pytorch_Retinaface/trained_models/mobilenet0.25_Final.pth `
  --expression-backend onnx `
  --expression-weights emotion_recognition/ONNX_models/ONNX_dann/best_model.onnx `
  --expression-device cuda
```

For CPU execution, add `--cpu` and change `--expression-device cuda` to `--expression-device cpu`. Open `http://127.0.0.1:7860` in a browser, select an available expression model, and use the image, video or webcam input.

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

The OpenCV package includes desktop/video support needed by the webcam interface. On a display-free training server, the dependency resolver may also install the headless OpenCV variant required by Albumentations.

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

The installation is verified when dependency installation succeeds, `env_check.py` reports `PASS`, and the test suite passes.

Run the Fusion module regression tests separately:

```bash
python -X utf8 -m unittest discover -s model_fusion -p test_cnn4.py -v
```

## Unified evaluation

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

## Unified backend runner

The command-line backend connects RetinaFace detection and five-point alignment to a YOLO, timm/CNN, or ONNX expression classifier. It supports a single image, a complete video, or a local webcam without Gradio:

```bash
python -m demo.combined.backend.runner --help
```

Annotated media and structured JSON/JSONL results can be written under `runs/inference/`. MP4 output is delivered as browser-compatible H.264/yuv420p with fast-start metadata; the bundled FFmpeg also retains the input audio track when one exists. See `demo/combined/backend/README.md` for complete commands and backend-specific requirements.

## Gradio demonstration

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
- Model weights are supplied separately and must be copied into the documented repository paths before inference.
- Training and evaluation require the corresponding licensed datasets and locally supplied checkpoints.
- The CNN, DANN, YOLO and Fusion results are recorded in `evaluation/REFERENCE_MODEL_RESULTS.md`. Fusion scores use the separate filtered FER2013 held-out test protocol described above and should not be directly ranked against results from different datasets or splits.
- The checked cross-dataset and GPU runs are supplementary M5 benchmarks. They do not choose a single deployment model: every configured ONNX or YOLO artifact remains deployable through the common backend.
- Expression predictions describe visible facial appearance and must not be treated as a reliable measurement of a person's internal emotional state.

