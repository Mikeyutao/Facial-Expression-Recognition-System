# P1-M2 local RetinaFace validation

The real-inference validation needs local assets that are deliberately not part
of the source commit:

- `Pytorch_Retinaface/trained_models/mobilenet0.25_Final.pth`
- `demo/test_data/image.png`
- `demo/test_data/multiface.png`
- `demo/test_data/multiface_small.png`
- `demo/test_data/stronng.png`

Obtain the checkpoint and images only where their licences permit their use.
The checkpoint is ignored by `.gitignore`; test images are also intentionally
left out of the P1-M2 source commit until their redistribution status is known.

From the repository root, run:

```powershell
.\.venv\Scripts\python.exe -m tests.validate_p1_real_inference
.\.venv\Scripts\python.exe -m pytest tests\test_retinaface_import.py tests\test_retinaface_detection.py -q
```

The validation writes local overlays, crops, aligned 224x224 BGR images, and a
JSON manifest to `validation_outputs/p1_m2/`. Those generated artifacts are
review outputs and are not included in the P1-M2 source commit.
