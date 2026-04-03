# Fraudulent Network Packet Detection using CNN

A deep learning-based **Intrusion Detection System (IDS)** that uses **1D Convolutional Neural Networks** to classify network packets as benign or malicious. Combines CNN-based spatial feature extraction with cybersecurity domain knowledge to detect DoS, DDoS, port scans, brute force, web attacks, and botnet traffic.

---

## Project Structure

```
├── main.py              ← Entry point — runs training or prediction
├── cnn_model.py         ← CNN architectures (PacketCNN + AttentionCNN)
├── preprocessing.py     ← Data loading, cleaning, feature selection
├── evaluate.py          ← Metrics, confusion matrix, ROC curve, plots
├── requirements.txt     ← Python dependencies
└── README.md
```

**4 files do all the work:**

| File | What it does |
|------|-------------|
| `main.py` | Orchestrates everything — parses CLI args, calls preprocessing → model → training → evaluation |
| `cnn_model.py` | Defines two CNN architectures: standard `PacketCNN` and `AttentionCNN` with self-attention |
| `preprocessing.py` | Loads CSV datasets, cleans data, encodes labels, selects features, normalizes, reshapes for Conv1D |
| `evaluate.py` | Computes accuracy/precision/recall/F1/AUC, generates confusion matrix, ROC curve, and training plots |

---

## CNN Architecture

```
Input (n_features, 1)
    │
    ├── Conv1D(64)  → BatchNorm → MaxPool
    ├── Conv1D(128) → BatchNorm → MaxPool
    ├── Conv1D(256) → BatchNorm
    │
    ├── GlobalAveragePooling1D
    ├── Dense(128) → Dropout(0.5)
    ├── Dense(64)  → Dropout(0.3)
    │
    └── Output: Sigmoid (binary) or Softmax (multi-class)
```

The **AttentionCNN** variant adds a self-attention layer between conv blocks 2 and 3, allowing the model to focus on the most discriminative traffic features — useful for detecting subtle attacks like C2 communication or slow scans.

---

## Supported Datasets

| Dataset | Samples | Features | Classes | Download |
|---------|---------|----------|---------|----------|
| CICIDS2017 | 2.8M+ | 78 | 15 | [UNB](https://www.unb.ca/cic/datasets/ids-2017.html) |
| NSL-KDD | 148K | 41 | 5 | [UNB](https://www.unb.ca/cic/datasets/nsl.html) |
| UNSW-NB15 | 2.5M | 49 | 10 | [UNSW](https://research.unsw.edu.au/projects/unsw-nb15-dataset) |

Place your dataset CSV in a `data/` folder.

---

## Installation

```bash
git clone https://github.com/yourusername/fraudulent-network-packet-detection.git
cd fraudulent-network-packet-detection
pip install -r requirements.txt
```

---

## Usage

### Train (binary: benign vs attack)
```bash
python main.py --data data/dataset.csv --mode binary --epochs 50
```

### Train (multi-class: specific attack types)
```bash
python main.py --data data/dataset.csv --mode multiclass --epochs 100
```

### Train with Attention CNN
```bash
python main.py --data data/dataset.csv --arch attention --epochs 50
```

### Predict on new data
```bash
python main.py --predict --model saved_models/best_model.h5 --test data/test.csv
```

### All CLI options
```
--data          Path to training CSV         (default: data/dataset.csv)
--label         Label column name            (default: Label)
--mode          binary | multiclass          (default: binary)
--arch          cnn | attention              (default: cnn)
--epochs        Training epochs              (default: 50)
--batch-size    Batch size                   (default: 64)
--lr            Learning rate                (default: 0.001)
--features      Number of features to keep   (default: 50)
--no-feature-selection   Skip MI selection
--predict       Run prediction mode
--model         Saved model path             (default: saved_models/best_model.h5)
--test          Test CSV path
```

---

## Outputs

After training, the following are generated:

```
saved_models/
├── best_model.h5        ← Best model (by validation loss)
└── final_model.h5       ← Model at end of training

plots/
├── confusion_matrix.png
├── roc_curve.png
├── precision_recall.png
└── training_history.png

results/
└── predictions.csv      ← (prediction mode only)
```

---

## How It Works

1. **Data Preprocessing** (`preprocessing.py`)
   - Loads CSV and drops identifier columns (IPs, timestamps)
   - Removes infinities, NaN, and duplicate rows
   - Removes highly correlated features (r > 0.95)
   - Selects top features using mutual information scoring
   - Normalizes with StandardScaler and reshapes to (samples, features, 1)

2. **CNN Model** (`cnn_model.py`)
   - Three Conv1D blocks with BatchNormalization and MaxPooling
   - Global average pooling → two dense layers with dropout
   - Binary output (sigmoid) or multi-class output (softmax)
   - L2 regularization on conv layers to prevent overfitting

3. **Training** (`main.py`)
   - Balanced class weights for imbalanced attack/benign ratios
   - Early stopping (patience=15) to prevent overfitting
   - ReduceLROnPlateau for adaptive learning rate
   - Model checkpointing saves best weights automatically

4. **Evaluation** (`evaluate.py`)
   - Full classification report with per-class metrics
   - Confusion matrix, ROC curve, and precision-recall plots
   - Training history visualization

---

## Attack Types Detected

- **DoS/DDoS** — Slowloris, Hulk, GoldenEye, LOIC
- **Port Scanning** — SYN, FIN, XMAS, NULL scans
- **Brute Force** — FTP, SSH, HTTP login attacks
- **Web Attacks** — SQL Injection, XSS, Command Injection
- **Botnet** — C2 communication patterns
- **Infiltration** — Lateral movement, data exfiltration

---

## License

MIT License — see LICENSE for details.

---

**Built with** Python · TensorFlow/Keras · scikit-learn
