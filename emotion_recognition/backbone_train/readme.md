# Facial Expression Recognition Training

This directory contains scripts for training facial expression classification models using backbones such as EfficientNet, ResNet, and MobileNet. These scripts do not use YOLO.

## Training Workflow

1. Use `preprocess.py` to load and prepare the dataset.
2. Use `train.py` to train a model.
3. Use `test.py` to evaluate the trained model on the test set.

Each training run creates a timestamped directory under `runs/`. It contains the training outputs, including:

- Trained model files, saved under `models/`
- A log file (`*.log`)
- Visualizations of training samples (`*.png`)
- TensorBoard data for training and evaluation curves
- Confusion matrices, including a normalized confusion matrix, for evaluation on the validation set

## Viewing TensorBoard Logs

### Training on your local machine

Run:

```bash
tensorboard --logdir=runs --port=6006
```

Open the URL printed by TensorBoard in your browser.

### Training on a remote server

Start TensorBoard on the server:

```bash
tensorboard --logdir=runs --port=6006
```

Then, on your local machine, create an SSH tunnel:

```bash
ssh -p <server-port> -L 6006:localhost:6006 <username>@<server-ip>
```

Replace `<server-port>`, `<username>`, and `<server-ip>` with your server's connection details. Once connected, open the URL printed by TensorBoard in your local browser.
