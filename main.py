"""
=============================================================================
  main.py — Fraudulent Network Packet Detection using CNN
=============================================================================

This is the entry point. It imports from:
  - preprocessing.py  → data loading, cleaning, feature selection
  - cnn_model.py      → CNN architectures (PacketCNN, AttentionCNN)
  - evaluate.py       → metrics, confusion matrix, ROC, plots

Usage:
  # Train (binary: benign vs attack)
  python main.py --data data/dataset.csv --mode binary --epochs 50

  # Train (multi-class: specific attack types)
  python main.py --data data/dataset.csv --mode multiclass --epochs 100

  # Train with Attention CNN variant
  python main.py --data data/dataset.csv --arch attention --epochs 50

  # Predict on new data
  python main.py --predict --model saved_models/best_model.h5 --test data/test.csv
=============================================================================
"""

import os
import argparse
import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.preprocessing import StandardScaler
from sklearn.utils.class_weight import compute_class_weight

from preprocessing import prepare_data
from cnn_model import PacketCNN, AttentionCNN
from evaluate import evaluate, plot_history


# =============================================================================
# TRAINING
# =============================================================================

def train(args):
    """Full training pipeline."""
    print("\n" + "=" * 55)
    print("  FRAUDULENT NETWORK PACKET DETECTION — CNN")
    print(f"  Mode: {args.mode.upper()} | Arch: {args.arch.upper()}")
    print("=" * 55)

    # --- Data ---
    X_train, X_test, y_train, y_test, label_encoder, scaler, feat_names = prepare_data(
        filepath=args.data,
        label_col=args.label,
        mode=args.mode,
        n_features=args.features,
        use_feature_selection=not args.no_feature_selection,
    )

    # Validation split
    val_size = int(len(X_train) * 0.1)
    X_val, y_val = X_train[:val_size], y_train[:val_size]
    X_train, y_train = X_train[val_size:], y_train[val_size:]

    # Class weights
    classes = np.unique(y_train)
    weights = compute_class_weight("balanced", classes=classes, y=y_train)
    class_weights = {int(c): w for c, w in zip(classes, weights)}
    print(f"\n  Class weights: {class_weights}")

    # --- Build Model ---
    input_shape = (X_train.shape[1], 1)
    num_classes = len(classes)

    if args.arch == "attention":
        builder = AttentionCNN(lr=args.lr)
    else:
        builder = PacketCNN(lr=args.lr)

    model = builder.build(input_shape, num_classes)
    builder.summary()

    # --- Train ---
    os.makedirs("saved_models", exist_ok=True)
    best_path = "saved_models/best_model.h5"

    callbacks = [
        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss", patience=15, restore_best_weights=True, verbose=1
        ),
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss", factor=0.5, patience=5, min_lr=1e-7, verbose=1
        ),
        tf.keras.callbacks.ModelCheckpoint(
            filepath=best_path, monitor="val_loss", save_best_only=True, verbose=1
        ),
    ]

    print(f"\n[TRAIN] {args.epochs} epochs, batch_size={args.batch_size}")
    history = model.fit(
        X_train, y_train,
        validation_data=(X_val, y_val),
        epochs=args.epochs,
        batch_size=args.batch_size,
        class_weight=class_weights,
        callbacks=callbacks,
        verbose=1,
    )

    # --- Evaluate ---
    metrics = evaluate(model, X_test, y_test, label_encoder)
    plot_history(history)

    # Save final
    model.save("saved_models/final_model.h5")
    print(f"\n  Models saved → saved_models/")
    print("\n[DONE] Training complete!\n")

    return model, metrics


# =============================================================================
# PREDICTION
# =============================================================================

def predict(args):
    """Load saved model and predict on new data."""
    print("\n" + "=" * 55)
    print("  CNN PACKET CLASSIFIER — PREDICTION")
    print("=" * 55)

    model = tf.keras.models.load_model(args.model)
    print(f"  Model: {args.model}")

    df = pd.read_csv(args.test, low_memory=False)
    df.columns = df.columns.str.strip()

    # Drop identifiers
    ids = ["Flow ID", "Source IP", "Destination IP", "Timestamp", "id"]
    df.drop(columns=[c for c in ids if c in df.columns], inplace=True, errors="ignore")

    df.replace([np.inf, -np.inf], np.nan, inplace=True)
    df.dropna(inplace=True)

    if args.label in df.columns:
        df.drop(columns=[args.label], inplace=True)

    cat_cols = df.select_dtypes(include=["object"]).columns.tolist()
    if cat_cols:
        df = pd.get_dummies(df, columns=cat_cols, drop_first=True)

    X = df.values.astype(np.float32)

    # Match model input size
    expected = model.input_shape[1]
    if X.shape[1] < expected:
        X = np.hstack([X, np.zeros((X.shape[0], expected - X.shape[1]))])
    elif X.shape[1] > expected:
        X = X[:, :expected]

    X = StandardScaler().fit_transform(X)
    X = X.reshape(X.shape[0], X.shape[1], 1)

    preds = model.predict(X, verbose=1)

    if preds.shape[-1] == 1:
        probs = preds.flatten()
        labels = np.where(probs >= 0.5, "ATTACK", "BENIGN")
    else:
        probs = np.max(preds, axis=1)
        labels = np.argmax(preds, axis=1).astype(str)

    # Summary
    print(f"\n  Total: {len(labels)}")
    for lbl in np.unique(labels):
        n = (labels == lbl).sum()
        print(f"  {lbl}: {n} ({n/len(labels)*100:.1f}%)")

    # Save
    os.makedirs("results", exist_ok=True)
    pd.DataFrame({"Prediction": labels, "Confidence": probs}).to_csv(
        "results/predictions.csv", index=False
    )
    print(f"\n  Saved → results/predictions.csv\n")


# =============================================================================
# CLI
# =============================================================================

def main():
    parser = argparse.ArgumentParser(
        description="Fraudulent Network Packet Detection using CNN"
    )
    parser.add_argument("--data", type=str, default="data/dataset.csv",
                        help="Training dataset CSV path")
    parser.add_argument("--label", type=str, default="Label",
                        help="Label column name")
    parser.add_argument("--mode", type=str, default="binary",
                        choices=["binary", "multiclass"])
    parser.add_argument("--arch", type=str, default="cnn",
                        choices=["cnn", "attention"],
                        help="Model architecture")
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=0.001)
    parser.add_argument("--features", type=int, default=50,
                        help="Number of features to select")
    parser.add_argument("--no-feature-selection", action="store_true")
    parser.add_argument("--predict", action="store_true",
                        help="Run prediction mode")
    parser.add_argument("--model", type=str, default="saved_models/best_model.h5")
    parser.add_argument("--test", type=str, default=None)
    args = parser.parse_args()

    if args.predict:
        args.test = args.test or args.data
        predict(args)
    else:
        train(args)


if __name__ == "__main__":
    main()
