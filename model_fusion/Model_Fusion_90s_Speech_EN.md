# Model Fusion — English Video Script

Target duration: approximately 90 seconds.

Narration: approximately 206 words; read at around 135–140 words per minute with brief pauses. Rehearse once with a timer. The script describes the recorded filtered-FER2013 experiment, not a guarantee on unseen datasets.

## Narration

This module combines pretrained CNNs for seven-class facial expression recognition.

We use four models: an AffectNet-trained ConvNeXt, a fine-tuned EfficientNet, a domain-adapted EfficientNet, and a RAF-DB-trained MobileNet. The two EfficientNets also learn from our local Emotion-Domestic dataset.

All four networks stay frozen. We audit duplicates and training-data overlap, then run each network once to cache its seven logits. After softmax, we concatenate the results into a twenty-eight-dimensional feature vector.

Caching keeps GPU memory manageable and avoids repeating expensive CNN inference when we train different fusion heads.

Using FER2013, we compare thirteen configurations, including voting, weighted averaging, logistic regression, and multilayer perceptrons.

Our final fusion head is a class-balanced MLP with thirty-two hidden units. We train it using weighted cross-entropy and AdamW, with dropout and weight decay for regularization. Validation macro-F1 determines early stopping and the best checkpoint; test labels never select the model.

On our filtered test set, fusion achieves fifty-nine percent accuracy and fifty-two point one percent macro-F1, improving accuracy by five point nine percentage points over the strongest individual CNN.

Finally, we export all four CNNs and the fusion head as one GPU-capable ONNX model, matching the demo’s existing image-to-logits interface.

Fusion helps, but low resolution, ambiguous labels, and domain shift remain important limitations.

## Visual cues — not spoken

| Approximate time | Suggested visual |
|---|---|
| 0–15 s | Four CNNs and their AffectNet, Emotion-Domestic and RAF-DB sources |
| 15–35 s | Frozen networks, duplicate audit, seven logits each, 28-dimensional cached vector |
| 35–60 s | Thirteen comparisons; balanced 28→32→7 MLP; validation-based checkpoint selection |
| 60–75 s | Filtered-FER2013 test results: 59.0% accuracy, 52.1% macro-F1, +5.9 percentage points |
| 75–90 s | One ONNX file, existing CNN interface, GPU support, remaining domain-shift limitations |

## Presenter notes — not spoken

- “Fusion” means output-level stacking, not CNN parameter averaging or distillation.
- The MLP is the only newly trained neural network; the four CNNs remain frozen.
- The test set is duplicate-filtered (N=3,557), so do not call these official unfiltered benchmark scores.
- Validation selected the balanced MLP in the recorded experiment; current code fixes this method as the final model and retains other methods as comparisons.
- Test labels are not used for model selection, but the data audit reads labels to detect duplicate-label conflicts.
- ONNX compatibility has been tested against the actual demo CNN backend. The model has not yet been added to the frontend menu.
- GPU execution was confirmed on 2026-10-28 after fully activating conda yolo. The older export report still records its initial CPU-only verification state.
- Full implementation, provenance, hyperparameters and evidence: [模型Fusion技术文档](E:/Grade4/Final_design/codes/model_fusion/模型Fusion技术文档.md).
