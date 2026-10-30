# Four-CNN Facial Expression Fusion

This module trains a **class-balanced MLP stacking head** on predictions from four frozen PyTorch CNNs and exports the complete image-to-logits pipeline as one self-contained ONNX model. Equal averaging, learned averaging, logistic regression and an unweighted MLP provide experimental comparisons. The final model is fixed to `stack_mlp/balanced=True`.

On the audited, filtered FER2013 test split, the final fusion achieves **Accuracy 59.04%, Macro F1 52.11% and Macro Recall 57.55%**. These results describe the local filtered protocol and are not directly interchangeable with unfiltered official FER2013 scores.

See the [technical document](FUSION_TECHNICAL_DOCUMENTATION.md) for model and dataset provenance, training details, all thirteen validation comparisons and result analysis, and the [development guide](FUSION_DEVELOPMENT_GUIDE.md) for implementation contracts.

## Environment and configuration

Run the commands below from the repository root with your Python environment activated. Install a PyTorch build appropriate for your device, then install the fusion dependencies:

```powershell
python -m pip install -r model_fusion/requirements_cnn4.txt
```

The dependency file uses `onnxruntime-gpu` for CUDA inference. For a CPU-only installation, replace that dependency with `onnxruntime`; install only one ONNX Runtime package. Activate the environment before running GPU inference so that its CUDA/cuDNN libraries are available. The PowerShell launcher uses `python` from `PATH` by default and accepts an explicit interpreter with `-Python`.

Edit [cnn4_config.json](cnn4_config.json) to match your data and checkpoint locations:

| Setting | Default | Resolution |
|---|---|---|
| `dataset_root` | `../datasets` | Relative to the configuration file; defaults to the repository's `datasets/` directory |
| `weights_root` | `../weights` | Relative to the configuration file; defaults to the repository's `weights/` directory |
| `dataset` | `FER2013/images_by_split` | Relative to `dataset_root` |
| `exclude_datasets` | `AffectNet_2026`, `emotion-domestic`, `RAF-DB` | Reference directories under `dataset_root` for overlap filtering |
| `models[].checkpoint` | See the checkpoint table below | Relative to `weights_root`, unless absolute |
| `output_dir` | `runs/cnn4` | Relative to `model_fusion/` |
| `cache_dir` | `runs/cnn4/_cache` | Relative to `model_fusion/` |

Absolute data and weight roots are also supported for private local configurations. The committed roots are example locations: datasets and trained weights must be supplied separately. Keep the actual base-model training-data references in `exclude_datasets` when changing the fusion dataset. External inputs are read-only; outputs must stay in a repository subdirectory.

Expected data layout:

```text
datasets/
├── FER2013/images_by_split/
│   ├── train/<class>/<image>
│   ├── val/<class>/<image>
│   └── test/<class>/<image>
├── AffectNet_2026/<split>/<class>/<image>
├── emotion-domestic/<split>/<class>/<image>
└── RAF-DB/<split>/<class>/<image>
```

Class aliases such as Happy/Happiness, Sad/Sadness and Angry/Anger are normalized to the fixed label order; folder alphabetical order does not define class IDs.

## Run the pipeline

```powershell
# Validate paths, load each CNN and check batch=2 inference.
.\model_fusion\run_cnn4.ps1 -Stage check -Device cuda

# Audit, extract predictions, train, evaluate and export ONNX.
.\model_fusion\run_cnn4.ps1 -Device cuda

# Train and evaluate without automatic ONNX export.
.\model_fusion\run_cnn4.ps1 -Device cuda -SkipExport

# Small pipeline check: eight images per class per split by default.
.\model_fusion\run_cnn4.ps1 -Smoke -Device cuda

# Use an explicit interpreter or an alternative configuration.
.\model_fusion\run_cnn4.ps1 -Python .\.venv\Scripts\python.exe -Config .\model_fusion\cnn4_config.json -Device cpu
```

If PowerShell execution policy prevents running the launcher, use the Python entry point:

```powershell
python -u model_fusion/run_cnn4.py --device cuda
```

`-Device auto` selects CUDA when available, otherwise CPU. Explicitly requesting CUDA fails if PyTorch cannot use it. Dataset scanning and hashing use CPU and disk; CNN extraction and MLP training use the selected device; logistic regression and averaging-weight optimization use CPU. ONNX tracing runs on CPU, followed by CPU validation and an additional CUDA check when requested.

The default CNN image batch size is 8, with DataLoader workers set to 0 and four hashing/PyTorch threads. Change the image batch size with `-BatchSize`; it is separate from the MLP feature batch size of 256. Smoke runs use a reduced audit, cannot establish experimental results and cannot be exported as formal models.

## Staged runs, resuming and prediction

```powershell
.\model_fusion\run_cnn4.ps1 -Stage prepare
.\model_fusion\run_cnn4.ps1 -Stage extract -Device cuda
.\model_fusion\run_cnn4.ps1 -Stage train -Device cuda
.\model_fusion\run_cnn4.ps1 -Stage evaluate
.\model_fusion\run_cnn4.ps1 -Stage export -Device cuda

# Export a specific completed experiment without training again.
.\model_fusion\run_cnn4.ps1 -Stage export -RunDir .\model_fusion\runs\cnn4\20261027_123757_446601_FER2013 -Device cuda

# Predict an already cropped face using a trained .pth fusion bundle.
.\model_fusion\run_cnn4.ps1 -Stage predict -RunDir .\model_fusion\runs\cnn4\20261027_123757_446601_FER2013 -Image .\face.jpg -Device cpu
```

`prepare` starts an experiment. Subsequent stages default to the latest run for the same dataset and mode; `-RunDir` selects an exact run. Unless `-Config` is supplied, continuation uses that run's configuration snapshot. Repeating training on a trained or partially trained run creates a new experiment and reuses audited inputs where applicable. The `train` stage itself does not export: follow it with `evaluate` and `export`.

All full runs and exports use separate UTC+8 timestamps with microseconds and collision protection. Logs record each invocation, configuration overrides, errors and interruptions. Continuation checks can mark a terminated process as `aborted`. Matching model, sample and preprocessing signatures allow prediction reuse across experiments.

## Models and training

The following checkpoint paths are relative to `weights_root`:

| ID | Backbone | Training source | Checkpoint |
|---|---|---|---|
| `affectnet66` | `convnext_tiny` | AffectNet | `Efficientnet_train/runs/20260311-175736(66)/models/best_model.pth` |
| `finetune96` | `tf_efficientnetv2_s` | AffectNet, then Domestic fine-tuning | `Efficientnet_train/runs/20260313-173452_ft_domestic_96/models/best_model.pth` |
| `dann` | `tf_efficientnetv2_s` | Supervised AffectNet/Domestic domain-adversarial training | `Efficientnet_train/runs/20260415-184053_domain_adaption/models/best_model.pth` |
| `raf85` | `mobilenetv3_large_100` | RAF-DB | `Efficientnet_train/runs/20260112-152619_85%/models/best_model.pth` |

All CNNs remain in evaluation mode with gradients disabled. Extraction loads one CNN at a time and uses only the DANN classification backbone. Loading checks parameter names and shapes, without importing external training scripts or downloading pretrained weights.

```text
Cropped face -> RGB / resize 224 / ImageNet normalization
             -> four frozen CNNs -> four seven-class logits
             -> separate softmax -> concatenate 28 probabilities
             -> balanced MLP: Linear(28,32), GELU, Dropout(0.3), Linear(32,7)
```

The MLP uses AdamW with learning rate 0.001, weight decay 0.001, at most 100 epochs and early-stopping patience 12. Validation Macro F1 selects its checkpoint. Training cross-entropy is weighted by `N / (7 * class_count)`, without additional balanced sampling; validation and test distributions stay intact.

Thirteen fusion configurations are compared: one equal average, two learned averages, eight logistic regressions (`C=0.01, 0.1, 1, 10`, each unweighted/balanced), and two MLPs. `best_fusion.pth` is always the balanced MLP. `validation_report.json` distinguishes `selected` from `comparison_best`; test scores do not select a method or checkpoint. This is holdout stacking/blending with pretrained frozen experts. Target-domain CNN fine-tuning would require independent meta-training data or out-of-fold predictions.

## Data audit and final experiment

The audit scans the base-data reference directories and fusion splits. It uses source filenames, file hashes and decoded-pixel hashes to filter recognized overlap and conflicting labels. Fusion duplicates are retained in the priority order test, validation, training. Images are excluded from manifests rather than deleted. Missing reference directories or unreadable reference images stop formal preparation.

| FER2013 split | Before audit | Retained in the reported experiment | Purpose |
|---|---:|---:|---|
| train | 28,709 | 26,912 | Fit fusion heads |
| val | 3,589 | 3,508 | Compare candidates and select MLP epochs |
| test | 3,589 | 3,557 | Evaluate the frozen final head and four baselines |

Counts for a new run are recorded in `data_audit.json`. Audit conflict detection reads test labels, although fitting, early stopping and method selection do not use them. Source grouping can exclude valid faces from the same photograph and does not establish identity independence across different crops or encodings. FER2013's mostly 48x48 grayscale images are enlarged to 224x224 without recovering detail. Small MMAFEDB samples are also low resolution; changing dataset names alone does not resolve this limitation.

| Model | Accuracy | Macro F1 | Macro Recall |
|---|---:|---:|---:|
| AffectNet66 | 32.81% | 30.44% | 36.53% |
| Fine-tune96 | 51.36% | 44.80% | 48.74% |
| DANN | 53.11% | 46.62% | 51.49% |
| RAF85 | 40.99% | 37.06% | 39.67% |
| **Balanced MLP fusion** | **59.04%** | **52.11%** | **57.55%** |

The fusion improves accuracy by 5.93 percentage points over DANN on the same filtered test set. Source-domain identifiers such as 66, 85 and 96 do not describe FER2013 performance. Class balancing trades overall accuracy against class coverage; the model does not establish universal cross-dataset superiority.

![Validation curves](docs/fusion_validation_curves.png)

![Test comparison](docs/fusion_test_comparison.png)

## ONNX and demo contract

The exported graph includes **all four CNNs and the fusion head**, with embedded weights and no external `.pth` dependency.

| Interface | Contract |
|---|---|
| Input `input` | float32, dynamic `[N,3,224,224]`, RGB with ImageNet normalization already applied |
| Output `output` | float32, dynamic `[N,7]`, raw fusion logits |
| Class order | Neutral, Happy, Sad, Surprise, Fear, Disgust, Anger |
| Final softmax | Applied once by the demo backend, outside ONNX |
| Outside the graph | Face detection/alignment, resize, color conversion and normalization |

Export uses opset 17, FP32 and a dynamic batch axis. It validates graph structure, CPU random batches 1/2, real validation-face batches 1/2/7, PyTorch/ORT and sequential-fusion numerical equivalence, and the actual [CNN demo backend](../demo/combined/backend/expression_recognition.py). CUDA checks confirm actual provider activation and numerical agreement; an unavailable provider is recorded explicitly, and numerical mismatch fails validation. Only validated artifacts receive the published filename and latest-export pointer.

The recorded model is 289,580,302 bytes (about 290 MB). CPU checks have maximum logit error about `4.77e-6` and maximum probability error about `7.75e-7`; real demo-backend CPU and GPU inference have been verified. GPU diagnostic settings and latency limits are documented in the [technical document](FUSION_TECHNICAL_DOCUMENTATION.md#13-gpu-validation-and-integration-boundaries). Provider availability alone does not demonstrate GPU execution.

The contract matches the demo's CNN branch. The Gradio frontend supports runtime model switching through `evaluation/model_candidates.json`. Place the complete validated export at `models/fusion/best_model.onnx` to use its configured Fusion entry; the dropdown lists models whose weights are available locally. See the [demo guide](../demo/combined/README.md#switching-expression-models). The exporter validates the backend without launching the UI. Four CNNs remain part of inference, even when packaged as a single ONNX file.

## Outputs and source files

```text
model_fusion/runs/cnn4/
├── <timestamp>_FER2013/
│   ├── config.snapshot.json / config.resolved.json / training_config.json
│   ├── environment.json / models.json / run_info.json
│   ├── logs/
│   ├── candidates/ / histories/
│   ├── predictions/
│   ├── *.manifest.json / data_audit.json / excluded.json
│   ├── best_fusion.pth / stack_lr.pth
│   ├── validation_report.json / test_report.json / test_confusion.png
│   ├── latest_export.json
│   └── exports/<timestamp>_balanced_mlp/
│       ├── best_model.onnx
│       ├── export_report.json
│       └── model_contract.json
├── latest_FER2013.json
└── _cache/
```

Run artifacts are local and excluded from Git. The two documentation figures and [diagnostic summary](docs/fusion_document_diagnostics.json) are committed. Its `source_run` is relative to the repository root.

| File | Purpose |
|---|---|
| [run_cnn4.ps1](run_cnn4.ps1), [run_cnn4.py](run_cnn4.py) | Launcher and stage orchestration |
| [cnn4_config.json](cnn4_config.json) | Dataset, weight, batch and experiment settings |
| [cnn4_data.py](cnn4_data.py), [cnn4_runs.py](cnn4_runs.py) | Read-only audit, timestamped runs, caches and logs |
| [cnn4_runtime.py](cnn4_runtime.py) | Frozen CNNs, fusion heads and `.pth` prediction |
| [cnn4_export.py](cnn4_export.py) | Complete ONNX export, numerical and demo-backend validation |
| [config.py](config.py) | Label aliases/order and normalization constants; side-effect-free import |
| [test_cnn4.py](test_cnn4.py) | Regression checks |
| [requirements_cnn4.txt](requirements_cnn4.txt) | Dependencies |
| [docs/build_fusion_document_assets.py](docs/build_fusion_document_assets.py) | Rebuild figures from local experiment reports |

Run the regression tests from the repository root:

```powershell
python -X utf8 -m unittest discover -s model_fusion -p test_cnn4.py -v
```

Small substitute CNNs test the dynamic ONNX contract. Real four-model numerical validation belongs to the export stage.
