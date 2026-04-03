"""
Data Preprocessing for Network Intrusion Detection.

Handles:
  - CSV loading and cleaning (missing values, infinities, duplicates)
  - Label encoding (binary: benign/attack, multi-class: per attack type)
  - Correlated feature removal
  - Feature selection via mutual information
  - Train/test splitting with stratification
  - StandardScaler normalization
  - Reshaping for Conv1D input

Supports CICIDS2017, NSL-KDD, and UNSW-NB15 datasets.
"""

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.feature_selection import mutual_info_classif


# Columns that are identifiers (not features) — drop before training
IDENTIFIER_COLUMNS = [
    "Flow ID", "Source IP", "Destination IP", "Timestamp",
    "Source Port", "Destination Port", "id", "attack_cat",
]

# Labels considered "benign" across datasets
BENIGN_LABELS = ["BENIGN", "benign", "normal", "Normal", "0", "0.0"]


def load_and_clean(filepath, label_col="Label"):
    """
    Load a CSV dataset and perform cleaning.

    Steps:
      1. Strip whitespace from columns and string values
      2. Drop identifier columns
      3. Replace infinities with NaN, then drop NaN rows
      4. Remove duplicate rows

    Returns:
        Cleaned DataFrame
    """
    print(f"\n[DATA] Loading: {filepath}")
    df = pd.read_csv(filepath, low_memory=False)
    print(f"  Raw: {df.shape[0]} rows × {df.shape[1]} cols")

    df.columns = df.columns.str.strip()
    for col in df.select_dtypes(include=["object"]).columns:
        df[col] = df[col].astype(str).str.strip()

    existing_ids = [c for c in IDENTIFIER_COLUMNS if c in df.columns]
    if existing_ids:
        df.drop(columns=existing_ids, inplace=True)
        print(f"  Dropped identifiers: {existing_ids}")

    df.replace([np.inf, -np.inf], np.nan, inplace=True)
    before = len(df)
    df.dropna(inplace=True)
    df.drop_duplicates(inplace=True)
    print(f"  Cleaned: {before} → {len(df)} rows")

    return df


def encode_labels(df, label_col, mode="binary"):
    """
    Encode the label column.

    Binary mode:  benign → 0, all attacks → 1
    Multi-class:  each attack type gets a unique integer via LabelEncoder

    Returns:
        (DataFrame with encoded labels, LabelEncoder or None)
    """
    print(f"\n[DATA] Encoding labels ({mode})")

    if mode == "binary":
        df[label_col] = df[label_col].apply(
            lambda x: 0 if str(x).strip() in BENIGN_LABELS else 1
        )
        print(f"  Benign: {(df[label_col]==0).sum()}, Attack: {(df[label_col]==1).sum()}")
        return df, None
    else:
        le = LabelEncoder()
        df[label_col] = le.fit_transform(df[label_col])
        print(f"  {len(le.classes_)} classes:")
        for i, c in enumerate(le.classes_):
            print(f"    {i}: {c} ({(df[label_col]==i).sum()})")
        return df, le


def remove_correlated_features(df, label_col, threshold=0.95):
    """Remove features with Pearson correlation > threshold."""
    numeric = df.select_dtypes(include=[np.number]).drop(columns=[label_col], errors="ignore")
    corr = numeric.corr().abs()
    upper = corr.where(np.triu(np.ones(corr.shape), k=1).astype(bool))
    to_drop = [col for col in upper.columns if any(upper[col] > threshold)]
    if to_drop:
        df.drop(columns=to_drop, inplace=True)
        print(f"  Removed {len(to_drop)} correlated features (r > {threshold})")
    return df


def select_features(X, y, feature_names, k=50):
    """
    Select top-k features ranked by mutual information with the target.
    MI captures nonlinear dependencies — important for complex attack patterns.
    """
    print(f"\n[DATA] Selecting top {k} features (mutual information)")
    mi = mutual_info_classif(X, y, random_state=42)
    ranking = sorted(zip(feature_names, mi), key=lambda x: x[1], reverse=True)

    for name, score in ranking[:10]:
        print(f"    {name}: {score:.4f}")

    top_names = [name for name, _ in ranking[:k]]
    top_idx = [feature_names.index(f) for f in top_names]
    return X[:, top_idx], top_names


def prepare_data(filepath, label_col="Label", mode="binary",
                 test_split=0.2, n_features=50, use_feature_selection=True):
    """
    Full preprocessing pipeline.

    Returns:
        X_train, X_test      — Normalized arrays shaped (samples, features, 1)
        y_train, y_test       — Label arrays
        label_encoder         — LabelEncoder (multi-class) or None (binary)
        scaler                — Fitted StandardScaler
        feature_names         — List of selected feature names
    """
    df = load_and_clean(filepath, label_col)
    df = remove_correlated_features(df, label_col)

    # One-hot encode remaining categoricals
    cat_cols = [c for c in df.select_dtypes(include=["object"]).columns if c != label_col]
    if cat_cols:
        df = pd.get_dummies(df, columns=cat_cols, drop_first=True)

    df, label_encoder = encode_labels(df, label_col, mode)

    feature_names = [c for c in df.columns if c != label_col]
    X = df[feature_names].values.astype(np.float32)
    y = df[label_col].values.astype(np.float32)

    if use_feature_selection and X.shape[1] > n_features:
        X, feature_names = select_features(X, y, feature_names, k=n_features)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_split, random_state=42, stratify=y
    )

    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_test = scaler.transform(X_test)

    # Reshape for Conv1D: (samples, features, 1)
    X_train = X_train.reshape(X_train.shape[0], X_train.shape[1], 1)
    X_test = X_test.reshape(X_test.shape[0], X_test.shape[1], 1)

    print(f"\n  Final → Train: {X_train.shape}, Test: {X_test.shape}")
    return X_train, X_test, y_train, y_test, label_encoder, scaler, feature_names
