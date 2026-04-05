#!/usr/bin/env python3
"""
CIFAR-10 CNN Classifier — With RandomSearchCV Fine-Tuning
==========================================================
A beginner-friendly CNN project for image classification on CIFAR-10.
Covers: data loading, preprocessing, model building, training,
evaluation, hyperparameter tuning, and prediction on custom images.

Usage:
    python cifar10_cnn.py                       # Full pipeline (train + tune)
    python cifar10_cnn.py --skip-tuning         # Train only, skip RandomSearchCV
    python cifar10_cnn.py --predict image.jpg   # Predict on a custom image
"""

import os
import argparse
import numpy as np
import matplotlib

matplotlib.use("Agg")  # Non-interactive backend (no display required)
import matplotlib.pyplot as plt

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, models
from tensorflow.keras.datasets import cifar10
from tensorflow.keras.utils import to_categorical
from PIL import Image

# ── Constants ─────────────────────────────────────────────────
CLASS_NAMES = [
    "airplane", "automobile", "bird", "cat", "deer",
    "dog", "frog", "horse", "ship", "truck",
]

OUTPUT_DIR = "outputs"
BEST_MODEL_PATH = os.path.join(OUTPUT_DIR, "best_cifar10_model.keras")


# ── Data Loading & Preprocessing ─────────────────────────────
def load_and_preprocess_data():
    """
    Load CIFAR-10 and normalize pixel values to [0, 1].

    Returns:
        Tuple of (X_train, y_train, y_train_cat, X_test, y_test, y_test_cat)
    """
    (X_train, y_train), (X_test, y_test) = cifar10.load_data()

    print("Training images shape:", X_train.shape)
    print("Test images shape:    ", X_test.shape)

    # Normalize pixel values from [0, 255] -> [0.0, 1.0]
    X_train = X_train.astype("float32") / 255.0
    X_test = X_test.astype("float32") / 255.0

    # One-hot encode labels for categorical cross-entropy loss
    y_train_cat = to_categorical(y_train, num_classes=10)
    y_test_cat = to_categorical(y_test, num_classes=10)

    return X_train, y_train, y_train_cat, X_test, y_test, y_test_cat


# ── Visualization Helpers ─────────────────────────────────────
def show_sample_images(X, y, n=10):
    """Display and save a grid of sample images with their labels."""
    fig, axes = plt.subplots(2, 5, figsize=(12, 5))
    fig.suptitle("CIFAR-10 Sample Images", fontsize=14)
    for i, ax in enumerate(axes.flat):
        ax.imshow(X[i])
        ax.set_title(CLASS_NAMES[y[i][0]], fontsize=10)
        ax.axis("off")
    plt.tight_layout()
    path = os.path.join(OUTPUT_DIR, "cifar10_samples.png")
    plt.savefig(path, dpi=100)
    plt.close()
    print(f"Saved: {path}")


def plot_training_history(history, filename="training_curves.png"):
    """Plot and save accuracy/loss curves for training and validation."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

    ax1.plot(history.history["accuracy"], label="Train", linewidth=2)
    ax1.plot(history.history["val_accuracy"], label="Validation", linewidth=2)
    ax1.set(title="Model Accuracy", xlabel="Epoch", ylabel="Accuracy")
    ax1.legend()
    ax1.grid(alpha=0.3)

    ax2.plot(history.history["loss"], label="Train", linewidth=2)
    ax2.plot(history.history["val_loss"], label="Validation", linewidth=2)
    ax2.set(title="Model Loss", xlabel="Epoch", ylabel="Loss")
    ax2.legend()
    ax2.grid(alpha=0.3)

    plt.tight_layout()
    path = os.path.join(OUTPUT_DIR, filename)
    plt.savefig(path, dpi=100)
    plt.close()
    print(f"Saved: {path}")


def show_predictions(model, X, y_true, n=12):
    """Show and save model predictions vs ground truth."""
    indices = np.random.choice(len(X), n, replace=False)
    X_sample = X[indices]
    y_sample = y_true[indices].ravel()

    preds = model.predict(X_sample, verbose=0)
    pred_classes = np.argmax(preds, axis=1)

    fig, axes = plt.subplots(3, 4, figsize=(14, 9))
    fig.suptitle("Predictions (green = correct, red = wrong)", fontsize=13)
    for i, ax in enumerate(axes.flat):
        ax.imshow(X_sample[i])
        true_label = CLASS_NAMES[y_sample[i]]
        pred_label = CLASS_NAMES[pred_classes[i]]
        confidence = preds[i][pred_classes[i]] * 100
        color = "green" if pred_classes[i] == y_sample[i] else "red"
        ax.set_title(
            f"True: {true_label}\nPred: {pred_label} ({confidence:.1f}%)",
            fontsize=8, color=color,
        )
        ax.axis("off")
    plt.tight_layout()
    path = os.path.join(OUTPUT_DIR, "predictions.png")
    plt.savefig(path, dpi=100)
    plt.close()
    print(f"Saved: {path}")


def plot_confusion_matrix(model, X_test, y_test):
    """Generate and save a confusion matrix."""
    from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay

    y_pred = np.argmax(model.predict(X_test, verbose=0), axis=1)
    cm = confusion_matrix(y_test.ravel(), y_pred)

    fig, ax = plt.subplots(figsize=(10, 8))
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=CLASS_NAMES)
    disp.plot(ax=ax, xticks_rotation=45, colorbar=True)
    ax.set_title("Confusion Matrix — CIFAR-10")
    plt.tight_layout()
    path = os.path.join(OUTPUT_DIR, "confusion_matrix.png")
    plt.savefig(path, dpi=100)
    plt.close()
    print(f"Saved: {path}")


# ── Model Architecture ────────────────────────────────────────
def build_cnn(
    num_filters_1=32,
    num_filters_2=64,
    num_filters_3=128,
    dense_units=512,
    dropout_rate=0.3,
    learning_rate=0.001,
):
    """
    Build and compile a CNN for CIFAR-10 classification.

    Architecture:
        Input (32x32x3)
        -> [Conv(f1) + BN + ReLU] x2 + MaxPool + Dropout
        -> [Conv(f2) + BN + ReLU] x2 + MaxPool + Dropout
        -> Conv(f3) + BN + ReLU + Dropout
        -> Flatten -> Dense(dense_units) -> Dense(128) -> Dense(10, softmax)

    Parameters:
        num_filters_1 : int   — Filters in conv block 1
        num_filters_2 : int   — Filters in conv block 2
        num_filters_3 : int   — Filters in conv block 3
        dense_units   : int   — Neurons in the first fully-connected layer
        dropout_rate  : float — Dropout probability (0 = none, 1 = drop all)
        learning_rate : float — Adam optimizer learning rate

    Returns:
        Compiled keras.Model
    """
    model = models.Sequential([
        # Block 1
        layers.Conv2D(num_filters_1, (3, 3), padding="same", input_shape=(32, 32, 3)),
        layers.BatchNormalization(),
        layers.Activation("relu"),
        layers.Conv2D(num_filters_1, (3, 3), padding="same"),
        layers.BatchNormalization(),
        layers.Activation("relu"),
        layers.MaxPooling2D((2, 2)),
        layers.Dropout(dropout_rate / 2),

        # Block 2
        layers.Conv2D(num_filters_2, (3, 3), padding="same"),
        layers.BatchNormalization(),
        layers.Activation("relu"),
        layers.Conv2D(num_filters_2, (3, 3), padding="same"),
        layers.BatchNormalization(),
        layers.Activation("relu"),
        layers.MaxPooling2D((2, 2)),
        layers.Dropout(dropout_rate / 2),

        # Block 3
        layers.Conv2D(num_filters_3, (3, 3), padding="same"),
        layers.BatchNormalization(),
        layers.Activation("relu"),
        layers.Dropout(dropout_rate),

        # Classifier Head
        layers.Flatten(),
        layers.Dense(dense_units, activation="relu"),
        layers.Dropout(dropout_rate),
        layers.Dense(128, activation="relu"),
        layers.Dropout(dropout_rate),
        layers.Dense(10, activation="softmax"),
    ])

    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=learning_rate),
        loss="categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


# ── Data Augmentation Pipeline ────────────────────────────────
def create_data_augmentation():
    """Create a Keras data augmentation pipeline."""
    return keras.Sequential([
        layers.RandomFlip("horizontal"),
        layers.RandomTranslation(0.1, 0.1),
        layers.RandomRotation(0.1),
        layers.RandomZoom(0.1),
    ], name="data_augmentation")


# ── Training ──────────────────────────────────────────────────
def get_callbacks():
    """Return a list of training callbacks."""
    return [
        keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss", factor=0.5, patience=5, min_lr=1e-6, verbose=1,
        ),
        keras.callbacks.EarlyStopping(
            monitor="val_accuracy", patience=10, restore_best_weights=True, verbose=1,
        ),
        keras.callbacks.ModelCheckpoint(
            BEST_MODEL_PATH, monitor="val_accuracy", save_best_only=True, verbose=1,
        ),
    ]


def build_datasets(X_train, y_train_cat, X_test, y_test_cat, batch_size=128):
    """Build tf.data pipelines with augmentation for training."""
    data_augmentation = create_data_augmentation()

    train_ds = (
        tf.data.Dataset.from_tensor_slices((X_train, y_train_cat))
        .shuffle(10000)
        .batch(batch_size)
        .map(
            lambda x, y: (data_augmentation(x, training=True), y),
            num_parallel_calls=tf.data.AUTOTUNE,
        )
        .prefetch(tf.data.AUTOTUNE)
    )

    val_ds = (
        tf.data.Dataset.from_tensor_slices((X_test, y_test_cat))
        .batch(batch_size)
        .prefetch(tf.data.AUTOTUNE)
    )

    return train_ds, val_ds


def train_model(model, train_ds, val_ds, epochs=70):
    """Train the model and return the history object."""
    print("\nStarting training...\n")
    history = model.fit(
        train_ds,
        epochs=epochs,
        validation_data=val_ds,
        callbacks=get_callbacks(),
    )
    return history


# ── Hyperparameter Tuning ─────────────────────────────────────
def run_hyperparameter_tuning(X_train, y_train):
    """
    Run RandomizedSearchCV to find the best hyperparameters.

    Uses a small subset (10,000 images) and 5 iterations for speed.
    Increase n_iter and subset size for better results.
    """
    from sklearn.model_selection import RandomizedSearchCV
    from scikeras.wrappers import KerasClassifier

    print("\nStarting Hyperparameter Tuning with RandomSearchCV...\n")

    keras_clf = KerasClassifier(
        model=build_cnn,
        epochs=15,
        batch_size=64,
        verbose=0,
    )

    param_distributions = {
        "model__num_filters_1": [16, 32, 64],
        "model__num_filters_2": [32, 64, 128],
        "model__num_filters_3": [64, 128, 256],
        "model__dense_units": [128, 256, 512],
        "model__dropout_rate": [0.2, 0.3, 0.4, 0.5],
        "model__learning_rate": [0.0001, 0.0003, 0.001, 0.003],
        "batch_size": [32, 64, 128],
    }

    X_small = X_train[:10000]
    y_small = to_categorical(y_train[:10000]).ravel()

    random_search = RandomizedSearchCV(
        estimator=keras_clf,
        param_distributions=param_distributions,
        n_iter=5,
        cv=3,
        scoring="accuracy",
        n_jobs=1,
        verbose=2,
        random_state=42,
    )

    random_search.fit(X_small, y_small)

    print(f"\nBest CV Score:  {random_search.best_score_:.4f}")
    print(f"Best Params:    {random_search.best_params_}")

    return random_search.best_params_


# ── Single Image Prediction ──────────────────────────────────
def predict_image(img_path, model=None):
    """
    Predict the class of a single image using the trained model.

    Args:
        img_path: Path to the image file (any size, will be resized to 32x32).
        model:    A loaded Keras model. If None, loads from BEST_MODEL_PATH.
    """
    if model is None:
        if not os.path.exists(BEST_MODEL_PATH):
            print(f"Error: No saved model found at '{BEST_MODEL_PATH}'.")
            print("Train the model first by running: python cifar10_cnn.py")
            return
        model = keras.models.load_model(BEST_MODEL_PATH)

    img = Image.open(img_path).convert("RGB")
    img_resized = img.resize((32, 32))

    img_array = np.array(img_resized, dtype="float32") / 255.0
    img_array = np.expand_dims(img_array, axis=0)

    predictions = model.predict(img_array, verbose=0)
    predicted_class = np.argmax(predictions[0])
    confidence = np.max(predictions[0]) * 100

    # Save prediction visualization
    fig, ax = plt.subplots(figsize=(4, 4))
    ax.imshow(img_resized)
    ax.set_title(f"Predicted: {CLASS_NAMES[predicted_class]}\nConfidence: {confidence:.2f}%")
    ax.axis("off")
    path = os.path.join(OUTPUT_DIR, "prediction_result.png")
    plt.savefig(path, dpi=100, bbox_inches="tight")
    plt.close()
    print(f"Saved: {path}")

    # Print all class probabilities
    print(f"\n--- {os.path.basename(img_path)} ---")
    for name, prob in zip(CLASS_NAMES, predictions[0]):
        bar = "█" * int(prob * 30)
        print(f"  {name:12s}: {prob * 100:5.2f}% {bar}")

    return CLASS_NAMES[predicted_class], confidence


# ── Main Pipeline ─────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser(
        description="CIFAR-10 CNN Classifier with Hyperparameter Tuning"
    )
    parser.add_argument(
        "--skip-tuning", action="store_true",
        help="Skip RandomSearchCV hyperparameter tuning",
    )
    parser.add_argument(
        "--predict", type=str, default=None,
        help="Path to an image file to classify (skips training)",
    )
    parser.add_argument(
        "--epochs", type=int, default=70,
        help="Number of training epochs (default: 70)",
    )
    parser.add_argument(
        "--batch-size", type=int, default=128,
        help="Training batch size (default: 128)",
    )
    args = parser.parse_args()

    os.makedirs(OUTPUT_DIR, exist_ok=True)

    # ── Predict-only mode ──
    if args.predict:
        predict_image(args.predict)
        return

    # ── Full training pipeline ──
    X_train, y_train, y_train_cat, X_test, y_test, y_test_cat = load_and_preprocess_data()
    show_sample_images(X_train, y_train)

    # Build datasets
    train_ds, val_ds = build_datasets(
        X_train, y_train_cat, X_test, y_test_cat, batch_size=args.batch_size
    )

    # Step 1: Train the base model
    model = build_cnn()
    model.summary()
    history = train_model(model, train_ds, val_ds, epochs=args.epochs)
    plot_training_history(history, filename="base_training_curves.png")

    test_loss, test_acc = model.evaluate(val_ds, verbose=0)
    print(f"\nBase Model — Test Accuracy: {test_acc:.4f} ({test_acc * 100:.2f}%)")
    print(f"              Test Loss:     {test_loss:.4f}")

    # Step 2: Hyperparameter tuning (optional)
    if not args.skip_tuning:
        best_params = run_hyperparameter_tuning(X_train, y_train)

        final_model = build_cnn(
            num_filters_1=best_params.get("model__num_filters_1", 32),
            num_filters_2=best_params.get("model__num_filters_2", 64),
            num_filters_3=best_params.get("model__num_filters_3", 128),
            dense_units=best_params.get("model__dense_units", 256),
            dropout_rate=best_params.get("model__dropout_rate", 0.4),
            learning_rate=best_params.get("model__learning_rate", 0.001),
        )

        print("\nTraining final model with best hyperparameters...\n")
        final_history = final_model.fit(
            train_ds, epochs=50, validation_data=val_ds, callbacks=get_callbacks(),
        )
        plot_training_history(final_history, filename="tuned_training_curves.png")
    else:
        final_model = model

    # Step 3: Evaluate
    final_loss, final_acc = final_model.evaluate(val_ds, verbose=0)
    print(f"\nFinal Model — Test Accuracy: {final_acc * 100:.2f}%")
    print(f"              Test Loss:     {final_loss:.4f}")

    # Step 4: Visualizations
    show_predictions(final_model, X_test, y_test)
    plot_confusion_matrix(final_model, X_test, y_test)

    print(f"\nAll done! Check the '{OUTPUT_DIR}/' folder for visualizations.")
    print(f"Final accuracy: {final_acc * 100:.2f}%")
    print("(A well-tuned CNN typically reaches 80-90% on CIFAR-10)")


if __name__ == "__main__":
    main()
