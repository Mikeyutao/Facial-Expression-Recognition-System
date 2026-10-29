# Supplementary multi-model benchmark protocol

Every exported expression model remains part of the system. The project accuracies for the six non-Fusion models are consolidated in `REFERENCE_MODEL_RESULTS.md`. The Fusion row remains pending.

`evaluation.model_comparison` is retained for an additional like-for-like benchmark on common local splits. Its metric leader is calculated by:

1. highest mean cross-dataset Macro F1;
2. highest worst-dataset Macro F1;
3. highest mean Accuracy;
4. lowest median single-face inference latency;
5. smallest checkpoint size.

Macro F1 is primary because the seven expression classes are imbalanced. Worst-dataset Macro F1 rewards cross-dataset robustness instead of allowing one strong in-domain score to hide weak transfer performance. Latency, FPS and size are deployment tie-breakers rather than substitutes for recognition quality.

Latency and FPS measure expression-classifier preprocessing plus inference for
one aligned face. Model size is the expression checkpoint size; the shared
RetinaFace detector is excluded because it is identical for every candidate.

This supplementary ordering must not be described as selection of a final deployment model. It is separate from the reference results and does not affect whether a model can be deployed. Accuracy is never inferred from a checkpoint filename: the benchmark accepts only real `metrics.json` reports.

```powershell
python -m evaluation.model_comparison `
  --manifest evaluation/model_candidates.json `
  --output runs/cross-dataset-benchmark
```

Copy `model_candidates.example.json` to `model_candidates.json`, replace the example paths with real artifacts, and keep the generated `README.md`, `model_comparison.csv`, and `comparison.json` with the supplementary experiment deliverables.
