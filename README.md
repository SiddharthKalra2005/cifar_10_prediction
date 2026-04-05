# CIFAR-10 CNN Classifier

A beginner-friendly Convolutional Neural Network (CNN) for image classification on the [CIFAR-10](https://www.cs.toronto.edu/~kriz/cifar.html) dataset, with built-in hyperparameter tuning via `RandomizedSearchCV`.

## Overview

This project trains a 3-block CNN to classify 32×32 color images into 10 categories: airplane, automobile, bird, cat, deer, dog, frog, horse, ship, and truck.

**Key features:**

- Data augmentation (random flip, rotation, zoom, translation)
- Batch normalization and dropout for regularization
- Learning rate scheduling and early stopping
- Automated hyperparameter tuning with `RandomizedSearchCV`
- Confusion matrix and prediction visualizations
- Single-image prediction mode for custom images

## Model Architecture

```
Input (32×32×3)
  → [Conv2D(f1) + BatchNorm + ReLU] ×2 → MaxPool → Dropout
  → [Conv2D(f2) + BatchNorm + ReLU] ×2 → MaxPool → Dropout
  → Conv2D(f3) + BatchNorm + ReLU → Dropout
  → Flatten → Dense(512) → Dense(128) → Dense(10, softmax)
```

**Expected accuracy:** 80–88% (depending on tuning and training duration).

## Setup

### Prerequisites

- Python 3.9+
- A CUDA-compatible GPU is recommended but not required

### Installation

```bash
git clone https://github.com/<your-username>/cifar10-cnn.git
cd cifar10-cnn
pip install -r requirements.txt
```

## Usage

### Train the full pipeline (base model + hyperparameter tuning)

```bash
python cifar10_cnn.py
```

### Train without hyperparameter tuning (faster)

```bash
python cifar10_cnn.py --skip-tuning
```

### Customize training

```bash
python cifar10_cnn.py --epochs 50 --batch-size 64
```

### Predict on a custom image

```bash
python cifar10_cnn.py --predict path/to/your/image.jpg
```

The image can be any size — it will be resized to 32×32 automatically.

## Outputs

All outputs are saved to the `outputs/` directory:

| File                        | Description                              |
| --------------------------- | ---------------------------------------- |
| `best_cifar10_model.keras`  | Best model weights (saved during training) |
| `cifar10_samples.png`       | Grid of sample training images           |
| `base_training_curves.png`  | Accuracy/loss curves for the base model  |
| `tuned_training_curves.png` | Accuracy/loss curves for the tuned model |
| `predictions.png`           | Sample predictions vs ground truth       |
| `confusion_matrix.png`      | 10×10 confusion matrix                   |
| `prediction_result.png`     | Result of `--predict` mode               |

## Project Structure

```
cifar10-cnn/
├── cifar10_cnn.py        # Main script (train, tune, predict)
├── requirements.txt      # Python dependencies
├── README.md             # This file
├── .gitignore            # Git ignore rules
└── outputs/              # Generated outputs (created at runtime)
```

## Key Concepts

| Concept              | What it does                                                   |
| -------------------- | -------------------------------------------------------------- |
| **Conv2D**           | Learns spatial patterns (edges, textures) via sliding filters  |
| **BatchNorm**        | Normalizes layer outputs for stable, faster training           |
| **MaxPooling**       | Downsamples feature maps, adds translation invariance          |
| **Dropout**          | Randomly disables neurons during training to reduce overfitting|
| **Data Augmentation**| Creates new training examples via image transformations        |
| **RandomizedSearchCV**| Efficiently searches hyperparameter space via random sampling |

## License

This project is released under the [MIT License](https://opensource.org/licenses/MIT).
