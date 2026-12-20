"""
tune_svd_tp.py
==============
Optuna Bayesian optimization script for FunkSVD Throughput (TP) hyperparameters
on log1p-transformed throughput targets.

Optimization Criteria:
  - Model trains on log1p(y_tp)
  - Validation MAE is computed on the UN-NORMALIZED (original) throughput scale via expm1(pred)

Search space:
  - n_factors: [2, 20] (as requested)
  - learning_rate: 0.1 (fixed, dynamic bold-driver schedule handles adaptation)
  - reg_coeff: [1e-4, 0.5] (log scale)
  - bias_strategy: ['median', 'mean']
  - loss_function: ['l1', 'l2']
  - regularization: ['l2', 'l1']
  - n_epochs: [50, 200]
  - stopping_rounds: [5, 20]
"""

from __future__ import annotations

import os
import sys
import time
import json
import argparse
import numpy as np
import pandas as pd
import optuna
from optuna.samplers import TPESampler
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error

current_dir = os.path.dirname(os.path.abspath(__file__))
if current_dir not in sys.path:
    sys.path.insert(0, current_dir)

from data_prep import load_wsdream_raw, split_train_valid
from svd_stage import train_funksvd_multi_start
from FunkSVD import FunkSVD


def run_svd_tp_tuning(
    n_trials: int = 50,
    frac: float = 0.05,
    seed: int = 0,
    n_starts: int = 3,
    output_json: str = "best_svd_tp_params.json",
):
    dataset_dir = os.path.join(os.path.dirname(current_dir), 'dataset')
    if not os.path.exists(dataset_dir):
        dataset_dir = 'dataset'

    print(f"Loading WSDream dataset from {dataset_dir}...", flush=True)
    X_all, y_all, _, _ = load_wsdream_raw(dataset_dir)

    print(f"Preparing split (train_frac={frac:.0%}, seed={seed})...", flush=True)
    X_train_all, X_test, y_train_all, y_test = train_test_split(
        X_all, y_all, train_size=frac, random_state=seed,
    )
    X_train, X_valid, y_train, y_valid = split_train_valid(
        X_train_all, y_train_all, valid_frac=0.05, seed=seed + 1000,
    )

    y_tp_train = y_train["throughput"]
    y_tp_valid = y_valid["throughput"]
    y_tp_test = y_test["throughput"]

    y_tp_train_log = np.log1p(y_tp_train)
    y_tp_valid_log = np.log1p(y_tp_valid)

    print(f"Train rows: {len(X_train)}, Valid rows: {len(X_valid)}, Test rows: {len(X_test)}", flush=True)
    print(f"Starting Optuna search ({n_trials} trials, n_starts={n_starts})...\n", flush=True)

    def objective(trial: optuna.Trial) -> float:
        n_factors = trial.suggest_int("n_factors", 2, 20)
        reg_coeff = trial.suggest_float("reg_coeff", 1e-4, 0.5, log=True)
        bias_strategy = trial.suggest_categorical("bias_strategy", ["median", "mean"])
        loss_function = trial.suggest_categorical("loss_function", ["l1", "l2"])
        regularization = trial.suggest_categorical("regularization", ["l2", "l1"])
        n_epochs = trial.suggest_int("n_epochs", 50, 200, step=25)
        stopping_rounds = trial.suggest_int("stopping_rounds", 5, 20, step=5)

        # Train multi-start SVD on log1p targets
        model, _, _ = train_funksvd_multi_start(
            X_train, y_tp_train_log, X_valid, y_tp_valid_log,
            n_factors=n_factors,
            learning_rate=0.1,  # Fixed as requested
            reg_coeff=reg_coeff,
            n_epochs=n_epochs,
            n_starts=n_starts,
            base_seed=seed,
            bias_strategy=bias_strategy,
            stopping_rounds=stopping_rounds,
            min_learning_rate=1e-4,
            loss_function=loss_function,
            regularization=regularization,
        )

        # Prediction on log1p scale
        raw_pred_valid = model.predict(X_valid)

        # Objective: minimize scaled (log1p) validation MAE directly
        val_mae_scaled = float(mean_absolute_error(y_tp_valid_log, raw_pred_valid))
        return val_mae_scaled

    optuna.logging.set_verbosity(optuna.logging.INFO)
    study = optuna.create_study(direction="minimize", sampler=TPESampler(seed=seed))
    study.optimize(objective, n_trials=n_trials)

    print("\n" + "=" * 60)
    print("=== SVD TP TUNING COMPLETE ===")
    print("=" * 60)
    print(f"Best Trial #{study.best_trial.number}:")
    print(f"  Best Validation MAE (scaled log1p): {study.best_value:.4f}")
    print("\nBest Parameters found:")
    for k, v in study.best_params.items():
        print(f"  {k}: {v}")

    # Evaluate best model on test and valid sets
    best_p = study.best_params
    best_model, _, _ = train_funksvd_multi_start(
        X_train, y_tp_train_log, X_valid, y_tp_valid_log,
        n_factors=best_p["n_factors"],
        learning_rate=0.1,
        reg_coeff=best_p["reg_coeff"],
        n_epochs=best_p["n_epochs"],
        n_starts=5,
        base_seed=seed,
        bias_strategy=best_p["bias_strategy"],
        stopping_rounds=best_p["stopping_rounds"],
        min_learning_rate=1e-4,
        loss_function=best_p["loss_function"],
        regularization=best_p["regularization"],
    )
    raw_pred_val = best_model.predict(X_valid)
    unnorm_pred_val = np.clip(np.expm1(raw_pred_val), 0.0, 1000.0)
    unnorm_val_mae = float(mean_absolute_error(y_tp_valid, unnorm_pred_val))

    raw_pred_test = best_model.predict(X_test)
    unnorm_pred_test = np.clip(np.expm1(raw_pred_test), 0.0, 1000.0)
    test_mae_unnorm = float(mean_absolute_error(y_tp_test, unnorm_pred_test))
    test_mae_scaled = float(mean_absolute_error(np.log1p(y_tp_test), raw_pred_test))

    print(f"\nValidation MAE (un-normalized): {unnorm_val_mae:.4f}")
    print(f"Held-out Test MAE (scaled log1p): {test_mae_scaled:.4f}")
    print(f"Held-out Test MAE (un-normalized): {test_mae_unnorm:.4f}")

    # Format drop-in config for configs.py
    svd_tp_cfg = {
        "n_epochs": int(best_p["n_epochs"]),
        "n_factors": int(best_p["n_factors"]),
        "learning_rate": 0.1,
        "reg_coeff": round(best_p["reg_coeff"], 6),
        "loss_function": best_p["loss_function"],
        "regularization": best_p["regularization"],
        "stopping_rounds": int(best_p["stopping_rounds"]),
    }

    payload = {
        "best_val_mae_scaled": round(study.best_value, 4),
        "best_val_mae_unnormalized": round(unnorm_val_mae, 4),
        "test_mae_scaled": round(test_mae_scaled, 4),
        "test_mae_unnormalized": round(test_mae_unnorm, 4),
        "bias_strategy": best_p["bias_strategy"],
        "SVD_TP_CFG": svd_tp_cfg,
    }

    out_file = os.path.join(current_dir, output_json)
    with open(out_file, "w") as f:
        json.dump(payload, f, indent=2)

    print(f"\nSaved config to: {out_file}")
    print("\n--- Drop-in for configs.py ---")
    print("SVD_TP_CFG = " + json.dumps(svd_tp_cfg, indent=4))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Tune FunkSVD TP hyperparameters on log1p data.")
    parser.add_argument("--trials", type=int, default=40, help="Number of Optuna trials (default: 40)")
    parser.add_argument("--frac", type=float, default=0.05, help="Matrix density fraction (default: 0.05)")
    parser.add_argument("--seed", type=int, default=0, help="Random seed (default: 0)")
    parser.add_argument("--starts", type=int, default=3, help="Multi-starts per trial (default: 3)")
    parser.add_argument("--output", type=str, default="best_svd_tp_params.json", help="Output JSON filename")
    args = parser.parse_args()

    run_svd_tp_tuning(
        n_trials=args.trials,
        frac=args.frac,
        seed=args.seed,
        n_starts=args.starts,
        output_json=args.output,
    )
