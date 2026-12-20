"""
tune_lgbm_rt.py
===============
Fast Optuna Bayesian optimization script for LightGBM Response Time (RT) hyperparameters
on Stage-1 cross-fitted SVD features and Stage-2a chained Throughput predictions.

Optimizes:
  - learning_rate: [0.01, 0.3]
  - num_leaves: [15, 255]
  - max_depth: [3, 16]
  - min_child_samples: [10, 200]
  - subsample: [0.5, 1.0]
  - colsample_bytree: [0.4, 1.0]
  - reg_alpha: [1e-8, 10.0]
  - reg_lambda: [1e-8, 10.0]
  - te_smoothing: [0.5, 100.0]

Speed optimization:
  - Pre-computes Stage-1 SVD cross-fitted features, Stage-2a OOF Throughput chaining,
    TF-IDF, and Ordinal Encoding once.
  - Inside the Optuna search loop, only TargetEncoder and single LightGBM fit are evaluated.
  - Evaluates test set MAE on the best parameters at the end.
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
import category_encoders as ce
from sklearn.feature_extraction.text import TfidfVectorizer
from lightgbm import LGBMRegressor, early_stopping, log_evaluation
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error

# Ensure files directory is in path
current_dir = os.path.dirname(os.path.abspath(__file__))
if current_dir not in sys.path:
    sys.path.insert(0, current_dir)

from data_prep import load_wsdream_raw, split_train_valid, build_feature_frame, CAT_COLS, CAT_INDICES, NUM_FEATURES
from svd_stage import train_funksvd_multi_start, extract_latent_features_df, cross_fit_funksvd_stage
from chain_stage import fit_tp_with_oof, fit_rt_stage
import configs


def prepare_cached_features_rt(frac: float = 0.05, seed: int = 0, valid_frac: float = 0.05, cross_fit_k: int = 5):
    """Pre-compute Stage-1 SVD cross-fitting and Stage-2a TP chained features."""
    dataset_dir = os.path.join(os.path.dirname(current_dir), 'dataset')
    if not os.path.exists(dataset_dir):
        dataset_dir = 'dataset'

    print(f"Loading raw dataset from {dataset_dir}...", flush=True)
    X_all, y_all, users_df, services_df = load_wsdream_raw(dataset_dir)

    print(f"Splitting dataset (frac={frac:.0%}, seed={seed})...", flush=True)
    X_train_all, X_test, y_train_all, y_test = train_test_split(
        X_all, y_all, train_size=frac, random_state=seed,
    )
    X_train, X_valid, y_train, y_valid = split_train_valid(
        X_train_all, y_train_all, valid_frac=valid_frac, seed=seed + 1000,
    )

    y_rt_train, y_tp_train = y_train["response time"], y_train["throughput"]
    y_rt_valid, y_tp_valid = y_valid["response time"], y_valid["throughput"]
    y_rt_test, y_tp_test = y_test["response time"], y_test["throughput"]

    # 1. Full training partition SVD for validation/test sets
    print("Fitting Stage-1 SVD on full training partition...", flush=True)
    svd_rt, _, _ = train_funksvd_multi_start(
        X_train, y_rt_train, X_valid, y_rt_valid,
        n_starts=5, base_seed=seed, bias_strategy="mean",
        **configs.SVD_RT_CFG,
    )
    svd_tp, _, _ = train_funksvd_multi_start(
        X_train, y_tp_train, X_valid, y_tp_valid,
        n_starts=5, base_seed=seed, bias_strategy="median",
        **configs.SVD_TP_CFG,
    )

    # 2. Metadata feature frames
    X_train_feat = build_feature_frame(X_train, y_rt_train, users_df, services_df)
    X_valid_feat = build_feature_frame(X_valid, y_rt_valid, users_df, services_df)
    X_test_feat = build_feature_frame(X_test, y_rt_test, users_df, services_df)

    # 3. Valid & Test latent features
    valid_rt_lat, _ = extract_latent_features_df(X_valid_feat, svd_rt, "rt", "mean")
    test_rt_lat, rt_lat_cols = extract_latent_features_df(X_test_feat, svd_rt, "rt", "mean")
    valid_tp_lat, _ = extract_latent_features_df(X_valid_feat, svd_tp, "tp", "median")
    test_tp_lat, tp_lat_cols = extract_latent_features_df(X_test_feat, svd_tp, "tp", "median")

    def _svd_preds(model, X, target_index):
        return pd.Series(model.predict(X), index=target_index, dtype="float32")

    valid_preds = pd.DataFrame({
        "rt_svd_pred": _svd_preds(svd_rt, X_valid, X_valid_feat.index),
        "tp_svd_pred": _svd_preds(svd_tp, X_valid, X_valid_feat.index),
    })
    test_preds = pd.DataFrame({
        "rt_svd_pred": _svd_preds(svd_rt, X_test, X_test_feat.index),
        "tp_svd_pred": _svd_preds(svd_tp, X_test, X_test_feat.index),
    })

    # 4. Out-of-fold training features via cross-fitting
    print(f"Generating K={cross_fit_k} cross-fitted OOF Stage-1 features...", flush=True)
    train_rt_lat, train_tp_lat, train_rt_pred_s, train_tp_pred_s, _, _ = cross_fit_funksvd_stage(
        X_train, y_rt_train, y_tp_train,
        X_valid, y_rt_valid, y_tp_valid,
        configs.SVD_RT_CFG, configs.SVD_TP_CFG,
        k_folds=cross_fit_k, n_starts=3, base_seed=seed,
    )
    train_rt_lat.index = X_train_feat.index
    train_tp_lat.index = X_train_feat.index
    train_preds = pd.DataFrame({
        "rt_svd_pred": pd.Series(train_rt_pred_s.values, index=X_train_feat.index, dtype="float32"),
        "tp_svd_pred": pd.Series(train_tp_pred_s.values, index=X_train_feat.index, dtype="float32"),
    })

    # 5. Assemble Stage-1 feature frames
    X_train_stg1 = pd.concat([X_train_feat, train_rt_lat, train_tp_lat, train_preds], axis=1)
    X_valid_stg1 = pd.concat([X_valid_feat, valid_rt_lat, valid_tp_lat, valid_preds], axis=1)
    X_test_stg1 = pd.concat([X_test_feat, test_rt_lat, test_tp_lat, test_preds], axis=1)

    num_features_direct = NUM_FEATURES + rt_lat_cols + tp_lat_cols + ["rt_svd_pred", "tp_svd_pred"]

    # 6. Fit Stage-2a TP model with K-fold OOF chaining
    print("Fitting Stage-2a Throughput LightGBM for OOF feature chaining...", flush=True)
    tp_oof_train, tp_pred_valid, tp_pred_test, _ = fit_tp_with_oof(
        X_train_stg1, y_tp_train, X_valid_stg1, y_tp_valid, X_test_stg1,
        num_features_direct, configs.TP_TE_SMOOTHING, configs.TP_LGBM_PARAMS, seed=seed,
    )

    # 7. Construct Stage-2b feature frames with chain_tp_pred
    X_train_stage2 = X_train_stg1.assign(chain_tp_pred=tp_oof_train)
    X_valid_stage2 = X_valid_stg1.assign(chain_tp_pred=tp_pred_valid)
    X_test_stage2 = X_test_stg1.assign(chain_tp_pred=tp_pred_test)
    num_cols = num_features_direct + ["chain_tp_pred"]

    # 8. Pre-encode static TF-IDF and Ordinal features
    print("Pre-encoding static TF-IDF and Ordinal features...", flush=True)
    tfidf = TfidfVectorizer(max_features=2)
    tfidf_train = tfidf.fit_transform(X_train_stage2["WSDL Address"]).toarray().astype(np.float32)
    tfidf_valid = tfidf.transform(X_valid_stage2["WSDL Address"]).toarray().astype(np.float32)
    tfidf_test = tfidf.transform(X_test_stage2["WSDL Address"]).toarray().astype(np.float32)

    ord_enc = ce.OrdinalEncoder(cols=CAT_COLS, handle_unknown="return_nan")
    ord_train = ord_enc.fit_transform(X_train_stage2[CAT_COLS]).values.astype(np.float32)
    ord_valid = ord_enc.transform(X_valid_stage2[CAT_COLS]).values.astype(np.float32)
    ord_test = ord_enc.transform(X_test_stage2[CAT_COLS]).values.astype(np.float32)

    num_train = X_train_stage2[num_cols].values.astype(np.float32)
    num_valid = X_valid_stage2[num_cols].values.astype(np.float32)
    num_test = X_test_stage2[num_cols].values.astype(np.float32)

    # Static matrices ready for fast TargetEncoder + LightGBM evaluation
    static_train_features = np.hstack([ord_train, num_train, tfidf_train])
    static_valid_features = np.hstack([ord_valid, num_valid, tfidf_valid])
    static_test_features = np.hstack([ord_test, num_test, tfidf_test])

    return {
        "X_train_stage2": X_train_stage2,
        "y_rt_train": y_rt_train,
        "X_valid_stage2": X_valid_stage2,
        "y_rt_valid": y_rt_valid,
        "X_test_stage2": X_test_stage2,
        "y_rt_test": y_rt_test,
        "num_cols": num_cols,
        "static_train_features": static_train_features,
        "static_valid_features": static_valid_features,
        "static_test_features": static_test_features,
    }


def run_rt_tuning(
    n_trials: int = 40,
    frac: float = 0.05,
    seed: int = 0,
    output_json: str = "best_rt_params.json",
):
    data = prepare_cached_features_rt(frac=frac, seed=seed)
    print(f"Ready for fast tuning! Training rows: {len(data['X_train_stage2'])}, Validation rows: {len(data['X_valid_stage2'])}\n", flush=True)

    y_train_arr = data["y_rt_train"].values
    y_valid_arr = data["y_rt_valid"].values

    def objective(trial: optuna.Trial) -> float:
        learning_rate = trial.suggest_float("learning_rate", 0.01, 0.3, log=True)
        num_leaves = trial.suggest_int("num_leaves", 15, 255)
        max_depth = trial.suggest_int("max_depth", 3, 16)
        min_child_samples = trial.suggest_int("min_child_samples", 10, 200)
        subsample = trial.suggest_float("subsample", 0.5, 1.0)
        colsample_bytree = trial.suggest_float("colsample_bytree", 0.4, 1.0)
        reg_alpha = trial.suggest_float("reg_alpha", 1e-8, 10.0, log=True)
        reg_lambda = trial.suggest_float("reg_lambda", 1e-8, 10.0, log=True)
        te_smoothing = trial.suggest_float("te_smoothing", 0.5, 100.0, log=True)

        # Fast TargetEncoding
        te = ce.TargetEncoder(cols=CAT_COLS, smoothing=te_smoothing)
        te_train = te.fit_transform(data["X_train_stage2"][CAT_COLS], y_train_arr).values.astype(np.float32)
        te_valid = te.transform(data["X_valid_stage2"][CAT_COLS]).values.astype(np.float32)

        # Combine TargetEncoding with pre-computed static features
        X_tr = np.hstack([data["static_train_features"], te_train])
        X_va = np.hstack([data["static_valid_features"], te_valid])

        model = LGBMRegressor(
            n_estimators=10000,
            objective="regression_l1",
            learning_rate=learning_rate,
            num_leaves=num_leaves,
            max_depth=max_depth,
            min_child_samples=min_child_samples,
            subsample=subsample,
            subsample_freq=1,
            colsample_bytree=colsample_bytree,
            reg_alpha=reg_alpha,
            reg_lambda=reg_lambda,
            random_state=seed + 5000,
            n_jobs=-1,
            verbosity=-1,
        )

        model.fit(
            X_tr, y_train_arr,
            eval_set=[(X_va, y_valid_arr)],
            categorical_feature=CAT_INDICES,
            callbacks=[early_stopping(stopping_rounds=40, verbose=False), log_evaluation(period=0)],
        )

        pred_valid = np.clip(model.predict(X_va).astype(np.float32), 0.0, None)
        val_mae = float(mean_absolute_error(y_valid_arr, pred_valid))
        trial.set_user_attr("best_iteration", int(model.best_iteration_))
        return val_mae

    print(f"=== Starting Optuna Hyperparameter Search ({n_trials} trials) ===", flush=True)
    optuna.logging.set_verbosity(optuna.logging.INFO)
    study = optuna.create_study(direction="minimize", sampler=TPESampler(seed=seed))
    study.optimize(objective, n_trials=n_trials)

    print("\n" + "=" * 60)
    print("=== RT TUNING COMPLETE ===")
    print("=" * 60)
    print(f"Best Trial #{study.best_trial.number}:")
    print(f"  Best Validation MAE: {study.best_value:.4f}")
    print(f"  Best Iteration: {study.best_trial.user_attrs.get('best_iteration', 'N/A')}")

    print("\nBest Parameters found:")
    for k, v in study.best_params.items():
        print(f"  {k}: {v}")

    best_p = study.best_params
    best_te_smoothing = best_p["te_smoothing"]
    best_lgbm_params = {
        "learning_rate": round(best_p["learning_rate"], 4),
        "num_leaves": int(best_p["num_leaves"]),
        "max_depth": int(best_p["max_depth"]),
        "min_child_samples": int(best_p["min_child_samples"]),
        "subsample": round(best_p["subsample"], 4),
        "subsample_freq": 1,
        "colsample_bytree": round(best_p["colsample_bytree"], 4),
        "reg_alpha": round(best_p["reg_alpha"], 6),
        "reg_lambda": round(best_p["reg_lambda"], 6),
    }

    # Evaluate full pipeline RT model on held-out test set
    print("\nEvaluating full RT model on held-out Test set with best parameters...", flush=True)
    pred_test, rt_fit_time = fit_rt_stage(
        X_train_df=data["X_train_stage2"],
        y_train=data["y_rt_train"],
        X_valid_df=data["X_valid_stage2"],
        y_valid=data["y_rt_valid"],
        X_test_df=data["X_test_stage2"],
        num_cols=data["num_cols"],
        te_smoothing=best_te_smoothing,
        lgbm_params=best_lgbm_params,
        seed=seed,
        stopping_rounds=40,
    )

    test_mae = float(mean_absolute_error(data["y_rt_test"], pred_test))
    print(f"  -> Held-out Test RT MAE: {test_mae:.4f} (fit time: {rt_fit_time:.2f}s)")

    result_payload = {
        "best_trial_number": study.best_trial.number,
        "best_val_mae": round(study.best_value, 4),
        "test_mae": round(test_mae, 4),
        "RT_TE_SMOOTHING": round(best_te_smoothing, 4),
        "RT_LGBM_PARAMS": best_lgbm_params,
    }

    out_path = os.path.join(current_dir, output_json)
    with open(out_path, "w") as f:
        json.dump(result_payload, f, indent=2)

    print(f"\nSaved best configuration to: {out_path}")
    print("\n--- Drop-in config for configs.py ---")
    print(f"RT_TE_SMOOTHING = {result_payload['RT_TE_SMOOTHING']}")
    print("RT_LGBM_PARAMS = " + json.dumps(best_lgbm_params, indent=4))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Tune LightGBM Response Time (RT) hyperparameters via Optuna.")
    parser.add_argument("--trials", type=int, default=40, help="Number of Optuna trials (default: 40)")
    parser.add_argument("--frac", type=float, default=0.05, help="Matrix density fraction (default: 0.05)")
    parser.add_argument("--seed", type=int, default=0, help="Random seed for train split (default: 0)")
    parser.add_argument("--output", type=str, default="best_rt_params.json", help="Output JSON file name")
    args = parser.parse_args()

    run_rt_tuning(n_trials=args.trials, frac=args.frac, seed=args.seed, output_json=args.output)
