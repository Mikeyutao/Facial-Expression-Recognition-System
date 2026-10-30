# Model Fusion Development Guide

The CNN4 pipeline uses four frozen CNNs, cached prediction features, a class-balanced MLP final model and a complete ONNX export. See the [README](README.md) for setup and commands and the [technical document](FUSION_TECHNICAL_DOCUMENTATION.md) for experimental evidence.

## Module responsibilities

| Module | Responsibility |
|---|---|
| [config.py](config.py) | Seven-class labels, aliases, ImageNet constants and final-candidate name; importing creates no files |
| [cnn4_config.json](cnn4_config.json) | Data/weight locations, batches, seed, threads and LR comparison strengths |
| [cnn4_data.py](cnn4_data.py) | Scanning, source grouping, file/pixel hashing, filtering and read-only manifests |
| [cnn4_runs.py](cnn4_runs.py) | Unique timestamped directories, latest-run indices, shared caches, snapshots and invocation logs |
| [cnn4_runtime.py](cnn4_runtime.py) | Strict frozen-CNN loading, MLP construction, `.pth` loading and sequential inference |
| [run_cnn4.py](run_cnn4.py) | `check/prepare/extract/train/evaluate/export/predict/all` orchestration |
| [cnn4_export.py](cnn4_export.py) | Four-CNN/MLP graph, ONNX export, interface and numerical validation |
| [test_cnn4.py](test_cnn4.py) | Audit, cache, run isolation, selection-policy and ONNX-interface regression tests |

## Training flow and selection policy

1. `prepare` scans train/val/test and base-model reference data, producing disjoint manifests and an audit.
2. `extract` loads one frozen CNN at a time, performs FP32 inference and caches `[N,7]` logits per model/split.
3. Separate softmax operations produce four probability blocks, concatenated in fixed model order into `[N,28]`; labels are `[N]` integer class IDs.
4. `train` compares thirteen configurations, with `stack_mlp/balanced=True` fixed as the final model.
5. `evaluate` tests the frozen final head and the four individual baselines. Test scores do not select methods.
6. `export` combines all four CNNs and the same balanced MLP weights into an image-to-logits ONNX graph.

Base-model and meta-model training are separate. Cache extraction uses `inference_mode`, `requires_grad=False` and `eval`. The MLP learns combinations from target training labels while all CNN parameters remain fixed.

The head is `Linear(28,32) -> GELU -> Dropout(0.3) -> Linear(32,7)`. Class weights are `N / (7 * n_class)`; multiply unreduced per-sample cross-entropy by those weights, then take the batch arithmetic mean. Unweighted and balanced MLPs differ only in loss weights. Validation and test distributions remain intact. Validation Macro F1 determines the saved epoch.

`final_model` supports `stack_mlp/balanced=True`. The validation report's `comparison_best` records the strongest comparison by validation Macro F1, even when it differs from `selected`. A stronger comparison must not silently replace the configured final model.

This is holdout stacking with pretrained experts. If a CNN is fine-tuned on the fusion training domain, arrange independent meta-training data or out-of-fold predictions before fitting the head.

## Configuration and paths

`load_config` resolves relative `dataset_root` and `weights_root` values against the configuration file's parent directory. The committed values `../datasets` and `../weights` point to repository-root directories. Absolute roots remain supported. Relative checkpoint paths are joined to `weights_root`; `dataset` and `exclude_datasets` are joined to `dataset_root`.

`output_dir` and `cache_dir` remain relative to `model_fusion/`, including when an alternative configuration is supplied. Continuation defaults to the run snapshot; resolved input paths are saved so that continuation does not depend on the working directory. All outputs pass through `local_output`, which restricts writes to repository subdirectories. External data and checkpoints remain read-only.

The PowerShell launcher resolves `python` from the active environment's `PATH`. `-Python` accepts an interpreter path or application name. It forwards stage, device, batch, smoke, export, image, run, configuration and worker arguments to the Python entry point, and reports a nonzero process exit as a failure.

## Labels and preprocessing

Class IDs 0 through 6 always mean:

```text
Neutral, Happy, Sad, Surprise, Fear, Disgust, Anger
```

`canonicalize_label` maps aliases such as Happy/Happiness, Sad/Sadness and Angry/Anger; alphabetical order does not define labels. Model order comes from saved `bundle.models`/`bundle.ids`. The DANN loader takes `backbone.*`, including the complete classifier, and excludes the domain-discriminator branch.

Preprocessing is RGB, `cv2.INTER_LINEAR` resize to 224, float32 division by 255, subtraction of `(0.485,0.456,0.406)`, division by `(0.229,0.224,0.225)`, then NCHW. NumPy arrays passed to the `.pth` predictor must be RGB. Cropped faces passed into the demo CNN branch are BGR; that backend converts them to RGB. Any preprocessing change requires a new `PREPROCESS_VERSION` and re-extraction of affected predictions.

## Cache integrity and traceability

Cache signatures cover base-model metadata/weight SHA-256, the complete ordered manifest and preprocessing version. Each CNN's logits can be reused independently. Combined features include model order, sample paths, labels and a signature. Extraction checks source file sizes and modification times; modified images require `prepare` again.

Each experiment retains its own prediction copies alongside signature-keyed shared caches. File metadata checks cannot establish identity independence, recognize every crop relationship or defend against deliberate timestamp preservation.

Each invocation appends logs and `run_info`. The initial `config.snapshot` and `config.resolved` remain available; per-invocation configuration records capture overrides, and training also saves `training_config`. Retraining a trained or partially trained experiment creates a new directory. `check` and `export` do not change the latest training-run index.

## ONNX design

`CNN4BalancedMLP.forward` computes:

```python
features = torch.cat([
    torch.softmax(backbone(image), dim=1)
    for backbone in self.backbones
], dim=1)
return self.head(features)
```

The four internal softmax operations reproduce training features; the final output remains raw logits. `require_balanced_mlp` checks the head, and export verifies all four checkpoint hashes and state dictionaries. Export uses `torch.onnx.export`, opset 17, evaluation mode, FP32 and constant folding. Input/output naming follows the [backbone exporter](../emotion_recognition/backbone_train/export_onnx.py); only the batch axis is dynamic. Weights are embedded, without external-data sidecar files.

| Name | Type/shape | Meaning |
|---|---|---|
| `input` | float32 `[N,3,224,224]` | RGB, already normalized outside the graph |
| `output` | float32 `[N,7]` | Raw logits in the canonical class order |

Interface metadata is embedded in ONNX and saved separately as `model_contract.json`. The demo CNN branch accepts images, so the complete export includes the CNNs. Preprocessing stays outside ONNX and the demo applies final softmax once.

## Validation and publication

`export_run` first writes `best_model.pending.onnx`. It publishes `best_model.onnx` and updates `latest_export.json` only after these checks:

- `onnx.checker` and embedded-weight validation.
- ORT input/output names, dtypes, fixed channels/spatial dimensions and dynamic batch.
- CPU random batches 1/2 and real validation-face batches 1/2/7, with one face per class.
- PyTorch/ORT raw logits and probabilities using `atol=1e-4`, `rtol=1e-4`, plus top-1 agreement.
- Probability agreement with the sequential fusion predictor.
- Actual `predict_expression` calls through the [demo backend](../demo/combined/backend/expression_recognition.py), checking BGR preprocessing, softmax, labels and confidence without launching Gradio.
- When CUDA is requested, actual CUDA provider activation followed by numerical checks; unavailability and numerical failure have distinct statuses.

`export_report` records the source-head hash, contract, software versions, errors, actual providers and file hash/size. A CPU-validated graph can be published when CUDA libraries are unavailable, with CUDA explicitly marked `unavailable`. A CUDA numerical mismatch fails validation. ONNX Runtime library availability is separate from PyTorch CUDA availability.

Inference still runs four CNNs. A single ONNX container does not reduce the model to one lightweight network. To configure the frontend, use the validated CNN interface, `model_type=CNN`, `cnn_image_size=224`, canonical labels and the exported ONNX path.

## Verification

From the repository root with the Python environment activated:

```powershell
python -X utf8 -m unittest discover -s model_fusion -p test_cnn4.py -v
.\model_fusion\run_cnn4.ps1 -Smoke -Device cuda
.\model_fusion\run_cnn4.ps1 -Stage export -RunDir .\model_fusion\runs\cnn4\20261027_123757_446601_FER2013 -Device cuda
```

Unit tests use small substitute CNNs for dynamic image-input and raw-logit checks. Real four-model validation requires the export stage. Smoke runs cannot be published as formal exports, and export validation uses validation faces without tuning on test labels.
