# SVD-LightGBM Regressor Chain for QoS Prediction

A modular implementation of the two-stage **SVD-LightGBM Regressor Chain** pipeline for Quality-of-Service (QoS) prediction on sparse Web Service datasets (e.g., WSDream).

---

## 📌 Architecture Overview

The pipeline addresses **stochastic matrix sparsity** and **cross-metric QoS correlation** (Response Time vs. Throughput) in two stages:

1. **Stage 1: Multi-Start FunkSVD Matrix Factorization** (`svd_stage.py`, `FunkSVD.py`)
   - Custom matrix factorization optimized via Stochastic Gradient Descent (SGD) with **L1 loss**, **L2 regularization**, and a **bold-driver** adaptive learning rate schedule.
   - **Best-of-N Stabilization ($N=5$)**: Mitigates sensitivity to non-convex initialization by training $N$ independently seeded FunkSVD models on the training split and picking the candidate with the lowest validation MAE.
   - Extracts $k$-dimensional latent feature vectors ($p_u, q_s$) for users and services.

2. **Stage 2: Leakage-Aware LightGBM Regressor Chain** (`chain_stage.py`, `data_prep.py`)
   - **Throughput Model**: Predicts throughput using latent factors, geospatial Haversine distance, WSDL TF-IDF text features, and ordinal + target-encoded categorical metadata. Generates **Out-of-Fold (OOF)** predictions to eliminate target leakage.
   - **Response Time Model**: Predicts response time using all base features plus the OOF-predicted throughput feature as an additional regressor feature.

---

## 📂 Repository Layout

```
.
├── .gitignore               # Git ignore rules for datasets, CSV checkpoints, and caches
├── FunkSVD.py               # Custom FunkSVD model (SGD updates + bold-driver adaptation)
├── svd_stage.py             # Stage 1 multi-start FunkSVD training & latent feature extraction
├── chain_stage.py           # Stage 2 LightGBM regressor chain with OOF leakage protection
├── data_prep.py             # Raw WSDream parser, feature engineering & scikit-learn transformers
├── experiment_runner.py     # Density x seed experiment runner with CSV checkpointing
├── reporting.py            # Table generation utilities (MAE, RMSE, stage fit times, ablation)
├── configs.py               # Hyperparameter presets and experiment grid definitions
├── experiment.ipynb         # Reproduction notebook for running and evaluating the pipeline
└── dataset/                 # Dataset directory
    ├── download_dataset#1.py# Automatic downloader for WSDream Dataset #1
    ├── readme.txt           # WSDream dataset specifications
    ├── rtMatrix.txt         # Response Time matrix (339 users x 5825 services)
    ├── tpMatrix.txt         # Throughput matrix (339 users x 5825 services)
    ├── userlist.txt         # User metadata (IP, Country, AS, Latitude, Longitude)
    └── wslist.txt           # Service metadata (WSDL URL, Provider, Country, Coordinates)
```

---

## ⚡ Quick Start

### 1. Requirements

Install required dependencies:

```bash
pip install numpy pandas scikit-learn lightgbm haversine category_encoders nbformat matplotlib
```

*(Optional: Install `numba` for accelerated FunkSVD epoch execution).*

### 2. Dataset Setup

If dataset files are missing, run the downloader:

```bash
python dataset/download_dataset#1.py
```

### 3. Running the Reproduction Notebook

Launch Jupyter Notebook and run `experiment.ipynb`:

```bash
jupyter notebook experiment.ipynb
```

The notebook will:
- Parse raw WSDream matrices (`rtMatrix.txt`, `tpMatrix.txt`, `userlist.txt`, `wslist.txt`).
- Demonstrate Stage 1 multi-start FunkSVD initialization.
- Run the regressor chain across training densities.
- Output comprehensive MAE, fit-time, and ablation tables.
- Generate performance diagnostic plots.

---

## 📊 Key Results & Reporting

- **`comprehensive_mae_table()`**: Summarizes final Response Time MAE ($\text{mean} \pm \text{std}$) across density splits.
- **`fit_time_table()`**: Reports execution time per stage (FunkSVD RT/TP, LightGBM TP/RT).
- **`chain_ablation_table()`**: Highlights performance gains of the proposed regressor chain vs. a no-chain baseline.