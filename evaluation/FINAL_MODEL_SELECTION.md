# Final model selection protocol

The final expression model must be selected from real, like-for-like reports. Run every candidate on the same named test splits with `evaluation.cli`, then use `evaluation.model_selection` to generate the comparison table and decision.

The selection order is:

1. highest mean cross-dataset Macro F1;
2. highest worst-dataset Macro F1;
3. highest mean Accuracy;
4. lowest median single-face inference latency;
5. smallest checkpoint size.

Macro F1 is primary because the seven expression classes are imbalanced. Worst-dataset Macro F1 rewards cross-dataset robustness instead of allowing one strong in-domain score to hide weak transfer performance. Latency, FPS and size are deployment tie-breakers rather than substitutes for recognition quality.

Latency and FPS measure expression-classifier preprocessing plus inference for
one aligned face. Model size is the expression checkpoint size; the shared
RetinaFace detector is excluded because it is identical for every candidate.

No final model is named in the repository until the required checkpoints, licensed datasets and `metrics.json` reports exist. This prevents placeholder values or filenames from being presented as experimental evidence.

```powershell
python -m evaluation.model_selection `
  --manifest evaluation/model_candidates.json `
  --output runs/final-selection
```

Copy `model_candidates.example.json` to `model_candidates.json`, replace the example paths with real artifacts, and keep the generated `README.md`, `model_comparison.csv`, and `selection.json` with the experiment deliverables.
