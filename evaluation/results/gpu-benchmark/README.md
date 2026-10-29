# RTX 5080 GPU multi-model benchmark

All accuracy values come from `evaluation.cli` reports. Latency is the median
single-face inference time on the machine that generated this report.

> Status: **benchmark**. Latency and FPS were measured with device=cuda on an NVIDIA GeForce RTX 5080 Laptop GPU using 10 warm-up runs and the median of 100 measured single-image runs. Explicit CUDA execution is validated for every candidate; the benchmark fails instead of silently accepting an ONNX CPU fallback. These common-split measurements are separate from the reference results. The metric leader is descriptive only; all configured models remain deployable through the common backend.

## Aggregate comparison

| Model | Backend | Mean Accuracy | Mean Macro F1 | Worst Macro F1 | Size (MB) | Latency (ms) | FPS |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| fusion | onnx | 0.7866 | 0.7245 | 0.6169 | 276.17 | 23.16 | 43.17 |
| cnn-65-8 | onnx | 0.3266 | 0.2955 | 0.0905 | 77.85 | 7.94 | 125.92 |
| cnn-dann | onnx | 0.8049 | 0.7568 | 0.6490 | 77.85 | 8.33 | 119.99 |
| cnn-finetune-96 | onnx | 0.7573 | 0.7087 | 0.5280 | 77.85 | 7.93 | 126.11 |
| cnn-rafdb-85 | onnx | 0.5843 | 0.4739 | 0.1890 | 16.06 | 3.29 | 304.33 |
| yolo-rafdb | yolo | 0.7302 | 0.6503 | 0.4353 | 19.93 | 5.77 | 173.30 |
| yolo-affectnet-enhanced | yolo | 0.2794 | 0.2548 | 0.0597 | 19.93 | 5.72 | 174.86 |

## Cross-dataset results

| Model | RAF-DB-test Accuracy / Macro F1 | AffectNet-val Accuracy / Macro F1 | Emotion-Domestic-val Accuracy / Macro F1 |
| --- | ---: | ---: | ---: |
| fusion | 0.8198 / 0.7245 | 0.6214 / 0.6169 | 0.9186 / 0.8321 |
| cnn-65-8 | 0.1656 / 0.1389 | 0.6586 / 0.6572 | 0.1556 / 0.0905 |
| cnn-dann | 0.8041 / 0.7099 | 0.6509 / 0.6490 | 0.9596 / 0.9115 |
| cnn-finetune-96 | 0.7780 / 0.6809 | 0.5326 / 0.5280 | 0.9614 / 0.9173 |
| cnn-rafdb-85 | 0.8501 / 0.7705 | 0.3037 / 0.1890 | 0.5990 / 0.4621 |
| yolo-rafdb | 0.8797 / 0.8157 | 0.4563 / 0.4353 | 0.8546 / 0.7000 |
| yolo-affectnet-enhanced | 0.1079 / 0.0764 | 0.6340 / 0.6283 | 0.0964 / 0.0597 |

## Benchmark metric leader: cnn-dann

`cnn-dann` ranks first by mean cross-dataset Macro F1 (0.7568). The deterministic tie-break order is worst-dataset Macro F1, mean Accuracy, latency, model size, then name.

This is a descriptive benchmark result, not selection of a final deployment model. All compared models remain available through the common backend.
