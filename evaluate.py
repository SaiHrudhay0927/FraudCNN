"""
Evaluation & Visualization for the trained CNN model.

Generates:
  - Classification metrics (accuracy, precision, recall, F1, AUC-ROC)
  - Confusion matrix heatmap
  - ROC curve (binary)
  - Precision-Recall curve (binary)
  - Training history plots (loss & accuracy)

All plots are saved to the specified output directory.
"""

import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, roc_curve, confusion_matrix, classification_report,
    precision_recall_curve, average_precision_score,
)


def evaluate(model, X_test, y_test, label_encoder=None, plots_dir="plots"):
    """
    Run full evaluation on test data.

    Args:
        model:         Trained Keras model
        X_test:        Test features (samples, features, 1)
        y_test:        True labels
        label_encoder: LabelEncoder for multi-class (None for binary)
        plots_dir:     Directory to save plots

    Returns:
        Dictionary of metric name → value
    """
    print("\n[EVAL] Running evaluation...")
    os.makedirs(plots_dir, exist_ok=True)

    num_classes = len(np.unique(y_test))
    is_binary = num_classes == 2

    # Predict
    raw = model.predict(X_test, verbose=0)

    if is_binary:
        y_prob = raw.flatten()
        y_pred = (y_prob >= 0.5).astype(int)
        class_names = ["Benign", "Attack"]
    else:
        y_prob = np.max(raw, axis=1)
        y_pred = np.argmax(raw, axis=1)
        class_names = (
            [str(c) for c in label_encoder.classes_]
            if label_encoder else [f"Class {i}" for i in range(num_classes)]
        )

    # --- Compute metrics ---
    avg = "binary" if is_binary else "weighted"
    metrics = {
        "Accuracy":  accuracy_score(y_test, y_pred),
        "Precision": precision_score(y_test, y_pred, average=avg, zero_division=0),
        "Recall":    recall_score(y_test, y_pred, average=avg, zero_division=0),
        "F1-Score":  f1_score(y_test, y_pred, average=avg, zero_division=0),
    }
    if is_binary:
        metrics["AUC-ROC"] = roc_auc_score(y_test, y_prob)

    # Print
    print("\n" + "=" * 55)
    print("  EVALUATION RESULTS")
    print("=" * 55)
    for k, v in metrics.items():
        print(f"  {k:.<25s} {v:.4f}")
    print("=" * 55)
    print(f"\n{classification_report(y_test, y_pred, target_names=class_names)}")

    # --- Confusion Matrix ---
    cm = confusion_matrix(y_test, y_pred)
    fig, ax = plt.subplots(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=class_names, yticklabels=class_names, ax=ax)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.set_title("Confusion Matrix", fontweight="bold")
    plt.tight_layout()
    fig.savefig(os.path.join(plots_dir, "confusion_matrix.png"), dpi=150)
    plt.close(fig)

    if is_binary:
        # --- ROC Curve ---
        fpr, tpr, _ = roc_curve(y_test, y_prob)
        fig, ax = plt.subplots(figsize=(8, 6))
        ax.plot(fpr, tpr, color="#2E86AB", lw=2,
                label=f"CNN (AUC = {metrics['AUC-ROC']:.4f})")
        ax.plot([0, 1], [0, 1], "k--", lw=1, label="Random")
        ax.fill_between(fpr, tpr, alpha=0.1, color="#2E86AB")
        ax.set_xlabel("False Positive Rate")
        ax.set_ylabel("True Positive Rate")
        ax.set_title("ROC Curve", fontweight="bold")
        ax.legend(loc="lower right")
        ax.grid(alpha=0.3)
        plt.tight_layout()
        fig.savefig(os.path.join(plots_dir, "roc_curve.png"), dpi=150)
        plt.close(fig)

        # --- Precision-Recall Curve ---
        prec, rec, _ = precision_recall_curve(y_test, y_prob)
        ap = average_precision_score(y_test, y_prob)
        fig, ax = plt.subplots(figsize=(8, 6))
        ax.plot(rec, prec, color="#A23B72", lw=2, label=f"AP = {ap:.4f}")
        ax.set_xlabel("Recall")
        ax.set_ylabel("Precision")
        ax.set_title("Precision-Recall Curve", fontweight="bold")
        ax.legend()
        ax.grid(alpha=0.3)
        plt.tight_layout()
        fig.savefig(os.path.join(plots_dir, "precision_recall.png"), dpi=150)
        plt.close(fig)

    print(f"  Plots saved → {plots_dir}/")
    return metrics


def plot_history(history, plots_dir="plots"):
    """Plot training & validation loss and accuracy curves."""
    os.makedirs(plots_dir, exist_ok=True)

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    axes[0].plot(history.history["loss"], label="Train", color="#2E86AB")
    axes[0].plot(history.history["val_loss"], label="Val", color="#E8451E")
    axes[0].set_title("Loss", fontweight="bold")
    axes[0].set_xlabel("Epoch")
    axes[0].legend()
    axes[0].grid(alpha=0.3)

    axes[1].plot(history.history["accuracy"], label="Train", color="#2E86AB")
    axes[1].plot(history.history["val_accuracy"], label="Val", color="#E8451E")
    axes[1].set_title("Accuracy", fontweight="bold")
    axes[1].set_xlabel("Epoch")
    axes[1].legend()
    axes[1].grid(alpha=0.3)

    plt.tight_layout()
    fig.savefig(os.path.join(plots_dir, "training_history.png"), dpi=150)
    plt.close(fig)
    print(f"  Training history → {plots_dir}/training_history.png")
