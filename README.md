# Hybrid Quantum-Classical Financial Sentiment Analysis

A minor research project comparing classical, deep learning, and quantum-hybrid approaches for financial news sentiment classification.

## Models Compared

| Model | Architecture | Test Accuracy (Common Set) |
|---|---|---|
| Logistic Regression | TF-IDF + LR | 70.28% |
| BiLSTM | Embedding + Bidirectional LSTM | 71.22% |
| **Hybrid VQC** | **FinBERT (frozen) → PCA(8) → Variational Quantum Circuit** | **78.96%** |
| FinBERT (fine-tuned) | Transformer fine-tuned on financial text | 82.14% |

> All models evaluated on the same zero-leakage out-of-sample intersection test set (1,383 samples).

## Project Structure

```
minor_project/
├── classical_model.py          # Logistic Regression (TF-IDF)
├── lstm_model.py               # BiLSTM model (Keras/TensorFlow)
├── finbert_model.py            # FinBERT fine-tuning (HuggingFace)
├── hybrid_vqc_pennylane.py     # Hybrid VQC (PennyLane + PyTorch)
├── compare_models.py           # Cross-model comparison & visualization
├── download_datasets.py        # Dataset download script
├── requirements.txt            # Python dependencies
├── data/                       # Dataset (merged_financial_data_v2.csv)
├── models/                     # Saved model weights & metrics JSON
└── outputs/
    ├── comparison/             # Comparison plots & research report
    └── *.png                   # Per-model training analysis plots
```

## Quantum Circuit Design

- **8 qubits**, **2 data re-uploading layers**
- Angle Encoding via RY gates (Pérez-Salinas 2020)
- Hardware-Efficient Ansatz with Ring Entanglement (CNOT gates)
- Local cost function (per-qubit PauliZ) — barren plateau resistant
- Only **419 trainable parameters** — achieves 78.96% accuracy

## Setup

```bash
# 1. Create and activate a virtual environment
python3 -m venv .venv
source .venv/bin/activate

# 2. Install dependencies
pip install -r requirements.txt

# 3. Download datasets
python3 download_datasets.py

# 4. Train models (in order)
python3 classical_model.py
python3 lstm_model.py
python3 finbert_model.py
python3 hybrid_vqc_pennylane.py

# 5. Run comparison
python3 compare_models.py
```

## Key Research Finding

The Hybrid VQC, using only **419 parameters**, outperforms both the Logistic Regression and the BiLSTM (with 390K parameters), demonstrating the potential of quantum representations for NLP tasks in resource-constrained settings.

## Requirements

- Python 3.12+
- TensorFlow / Keras
- PyTorch
- PennyLane
- HuggingFace Transformers
- scikit-learn, pandas, numpy, matplotlib, seaborn

See `requirements.txt` for pinned versions.
