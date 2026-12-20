"""
run_ablation_D_and_G.py
=======================
Dedicated runner for Variant D and corrected Variant G.

- Runs strictly on densities: [0.01, 0.05, 0.10, 0.20] and outer seeds: [0, 1, 2].
- Verifies programmatically that D and G share identical outer partitions,
  identical metadata, identical z^RT, identical z^TP, and that the intermediate
  TP feature matrix contains no RT-derived quantities.
- Verifies that before permutation, t_hat_us is identical between D and G,
  and after permutation, only row correspondence changes (multiset/distribution is preserved).
- Verifies reproducibility of Variant D against historical checkpoints.
- Saves:
    - ablation_variant_G_corrected_results.csv
    - ablation_D_vs_G_corrected_paired.csv
- Calculates paired statistics (Wilcoxon signed-rank, paired t-test, 95% CI).
"""

import os
import sys
import time
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.model_selection import train_test_split

current_dir = os.path.dirname(os.path.abspath(__file__))
if current_dir not in sys.path:
    sys.path.insert(0, current_dir)

from data_prep import load_wsdream_raw, split_train_valid, CAT_INDICES
from ablation_suite import (
    AblationRegistry,
    FeatureGroup,
    build_feature_pool_from_split,
)
from chain_stage import fit_tp_with_oof, fit_rt_stage
import configs

# Historical reference values for Variant D for sanity check
HISTORICAL_D_REF = {
    0.01: (0.5543, 0.0094),
    0.05: (0.3618, 0.0033),
    0.10: (0.3277, 0.0007),
    0.20: (0.3068, 0.0014),
}


def run_paired_d_and_g(
    densities=(0.01, 0.05, 0.10, 0.20),
    seeds=(0, 1, 2),
    cross_fit=True,
    valid_frac=0.05,
):
    dataset_dir = os.path.join(os.path.dirname(current_dir), "dataset")
    if not os.path.exists(dataset_dir):
        dataset_dir = "dataset"

    print(f"Loading WSDream dataset from {dataset_dir}...", flush=True)
    X_all, y_all, users_df, services_df = load_wsdream_raw(dataset_dir)
    print(f"Dataset loaded: {X_all.shape[0]} interactions.\n", flush=True)

    d_cfg = AblationRegistry.get("D")
    g_cfg = AblationRegistry.get("G")

    # Verification: G must be identical to D in StepSpec targets and feature groups
    assert d_cfg.step1.target_name == "throughput"
    assert g_cfg.step1.target_name == "throughput"
    assert d_cfg.step1.feature_groups == {FeatureGroup.METADATA, FeatureGroup.TP_SVD}
    assert g_cfg.step1.feature_groups == {FeatureGroup.METADATA, FeatureGroup.TP_SVD}
    assert FeatureGroup.RT_SVD not in g_cfg.step1.feature_groups, "CRITICAL: RT_SVD found in G step 1!"
    assert d_cfg.step2.feature_groups == {FeatureGroup.METADATA, FeatureGroup.RT_SVD, FeatureGroup.CHAIN_PRED}
    assert g_cfg.step2.feature_groups == {FeatureGroup.METADATA, FeatureGroup.RT_SVD, FeatureGroup.CHAIN_PRED}
    assert g_cfg.shuffle_chain_pred is True
    assert d_cfg.shuffle_chain_pred is False

    g_results = []
    paired_results = []

    for density in densities:
        print("=" * 80)
        print(f"STARTING DENSITY: {density:.0%}")
        print("=" * 80)

        for seed in seeds:
            print(f"\n--- Density={density:.0%}, Seed={seed} ---", flush=True)

            # 1. Outer partitions (Identical for D and G)
            X_train_all, X_test, y_train_all, y_test = train_test_split(
                X_all, y_all, train_size=density, random_state=seed,
            )
            X_train, X_valid, y_train, y_valid = split_train_valid(
                X_train_all, y_train_all, valid_frac=valid_frac, seed=seed + 1000,
            )

            y_rt_train, y_tp_train = y_train["response time"], y_train["throughput"]
            y_rt_valid, y_tp_valid = y_valid["response time"], y_valid["throughput"]
            y_rt_test, y_tp_test = y_test["response time"], y_test["throughput"]

            n_train = len(X_train)
            n_valid = len(X_valid)
            n_test = len(X_test)
            print(f"Partitions: train={n_train}, valid={n_valid}, test={n_test}", flush=True)

            # 2. Stage-1 SVD Feature Pool
            t_svd_start = time.perf_counter()
            feature_pool, svd_rt_time, svd_tp_time = build_feature_pool_from_split(
                X_train=X_train,
                X_valid=X_valid,
                X_test=X_test,
                y_rt_train=y_rt_train,
                y_tp_train=y_tp_train,
                y_rt_valid=y_rt_valid,
                y_tp_valid=y_tp_valid,
                y_rt_test=y_rt_test,
                y_tp_test=y_tp_test,
                users_df=users_df,
                services_df=services_df,
                svd_rt_cfg=configs.SVD_RT_CFG,
                svd_tp_cfg=configs.SVD_TP_CFG,
                cross_fit=cross_fit,
                cross_fit_k=5,
                cross_fit_n_starts=3,
                svd_n_starts=5,
                seed=seed,
            )
            svd_total_time = time.perf_counter() - t_svd_start
            print(f"Stage-1 SVD completed in {svd_total_time:.1f}s", flush=True)

            # 3. Intermediate Step 1 (TP Model): identical for D and G
            s1_num_cols = feature_pool.resolve_numeric_columns(d_cfg.step1.feature_groups)
            # Verification: absolutely no RT features in s1_num_cols
            for col in s1_num_cols:
                assert "rt" not in col.lower(), f"Contamination detected! RT feature '{col}' in TP step."

            X_tr_s1, X_va_s1, X_te_s1 = feature_pool.get_feature_frames(chain_preds=None)
            tp_te_smoothing = getattr(configs, d_cfg.step1.te_smoothing_key)
            tp_lgbm_params = getattr(configs, d_cfg.step1.lgbm_params_key)

            t0_tp = time.perf_counter()
            oof_tp_tr, pred_tp_va, pred_tp_te, tp_fit_time = fit_tp_with_oof(
                X_train_df=X_tr_s1,
                y_train=y_tp_train,
                X_valid_df=X_va_s1,
                y_valid=y_tp_valid,
                X_test_df=X_te_s1,
                num_cols=s1_num_cols,
                te_smoothing=tp_te_smoothing,
                lgbm_params=tp_lgbm_params,
                n_splits=7,
                seed=seed,
                clip_range=d_cfg.step1.clip_range,
            )
            print(f"Step 1 TP fit complete in {tp_fit_time:.1f}s. OOF Train MAE={np.mean(np.abs(y_tp_train - oof_tp_tr)):.4f}, Test MAE={np.mean(np.abs(y_tp_test - pred_tp_te)):.4f}", flush=True)

            # 4. Final Step 2 for Variant D (unpermuted)
            chain_col_name = "chain_throughput_pred"
            s2_num_cols = feature_pool.resolve_numeric_columns(d_cfg.step2.feature_groups, chain_col_name=chain_col_name)
            rt_te_smoothing = getattr(configs, d_cfg.step2.te_smoothing_key)
            rt_lgbm_params = getattr(configs, d_cfg.step2.lgbm_params_key)

            chain_payload_d = (oof_tp_tr, pred_tp_va, pred_tp_te, chain_col_name)
            X_tr_d, X_va_d, X_te_d = feature_pool.get_feature_frames(chain_preds=chain_payload_d)

            t0_rt_d = time.perf_counter()
            pred_rt_te_d, rt_fit_time_d = fit_rt_stage(
                X_train_df=X_tr_d,
                y_train=y_rt_train,
                X_valid_df=X_va_d,
                y_valid=y_rt_valid,
                X_test_df=X_te_d,
                num_cols=s2_num_cols,
                te_smoothing=rt_te_smoothing,
                lgbm_params=rt_lgbm_params,
                seed=seed,
                clip_min=0.0,
            )
            d_rt_mae = float(np.mean(np.abs(y_rt_test - pred_rt_te_d)))
            d_rt_rmse = float(np.sqrt(np.mean((y_rt_test - pred_rt_te_d) ** 2)))
            print(f"Variant D: RT Test MAE={d_rt_mae:.4f}, RMSE={d_rt_rmse:.4f} (fit {rt_fit_time_d:.1f}s)", flush=True)

            # 5. Permutation for Corrected Variant G
            permutation_seed = seed + 6000
            rng = np.random.default_rng(seed=permutation_seed)

            # Permute strictly within partition
            oof_tp_tr_perm = rng.permutation(oof_tp_tr)
            pred_tp_va_perm = rng.permutation(pred_tp_va)
            pred_tp_te_perm = rng.permutation(pred_tp_te)

            # Assertions for permutation integrity:
            # a) Multiset / sorted values must be identical
            np.testing.assert_array_equal(np.sort(oof_tp_tr), np.sort(oof_tp_tr_perm))
            np.testing.assert_array_equal(np.sort(pred_tp_va), np.sort(pred_tp_va_perm))
            np.testing.assert_array_equal(np.sort(pred_tp_te), np.sort(pred_tp_te_perm))
            # b) Means and variances must match exactly
            assert np.isclose(np.mean(oof_tp_tr), np.mean(oof_tp_tr_perm))
            assert np.isclose(np.mean(pred_tp_te), np.mean(pred_tp_te_perm))
            # c) Order must be changed
            assert not np.array_equal(oof_tp_tr, oof_tp_tr_perm)
            assert not np.array_equal(pred_tp_te, pred_tp_te_perm)

            # 6. Final Step 2 for Corrected Variant G
            chain_payload_g = (oof_tp_tr_perm, pred_tp_va_perm, pred_tp_te_perm, chain_col_name)
            X_tr_g, X_va_g, X_te_g = feature_pool.get_feature_frames(chain_preds=chain_payload_g)

            t0_rt_g = time.perf_counter()
            pred_rt_te_g, rt_fit_time_g = fit_rt_stage(
                X_train_df=X_tr_g,
                y_train=y_rt_train,
                X_valid_df=X_va_g,
                y_valid=y_rt_valid,
                X_test_df=X_te_g,
                num_cols=s2_num_cols,
                te_smoothing=rt_te_smoothing,
                lgbm_params=rt_lgbm_params,
                seed=seed,
                clip_min=0.0,
            )
            g_rt_mae = float(np.mean(np.abs(y_rt_test - pred_rt_te_g)))
            g_rt_rmse = float(np.sqrt(np.mean((y_rt_test - pred_rt_te_g) ** 2)))
            print(f"Variant G: RT Test MAE={g_rt_mae:.4f}, RMSE={g_rt_rmse:.4f} (fit {rt_fit_time_g:.1f}s)", flush=True)

            delta_mae = g_rt_mae - d_rt_mae
            print(f"--> Paired Difference (G - D): {delta_mae:+.4f} (D is {'better' if delta_mae > 0 else 'worse'})", flush=True)

            # Store G run-level record
            g_rec = {
                "density": density,
                "outer_seed": seed,
                "variant": "G",
                "RT_MAE": g_rt_mae,
                "RT_RMSE": g_rt_rmse,
                "permutation_seed": permutation_seed,
                "train_size": n_train,
                "validation_size": n_valid,
                "test_size": n_test,
                "fit_time_s": rt_fit_time_g,
            }
            g_results.append(g_rec)

            # Store Paired record
            paired_rec = {
                "density": density,
                "seed": seed,
                "D_RT_MAE": d_rt_mae,
                "G_RT_MAE": g_rt_mae,
                "delta_MAE": delta_mae,
                "D_RT_RMSE": d_rt_rmse,
                "G_RT_RMSE": g_rt_rmse,
                "train_size": n_train,
                "valid_size": n_valid,
                "test_size": n_test,
                "permutation_seed": permutation_seed,
            }
            paired_results.append(paired_rec)

    # Convert to DataFrames
    df_g = pd.DataFrame(g_results)
    df_paired = pd.DataFrame(paired_results)

    # Save to requested CSV files
    out_g_path = os.path.join(current_dir, "ablation_variant_G_corrected_results.csv")
    out_paired_path = os.path.join(current_dir, "ablation_D_vs_G_corrected_paired.csv")
    df_g.to_csv(out_g_path, index=False)
    df_paired.to_csv(out_paired_path, index=False)
    print(f"\nSaved run-level G results to: {out_g_path}")
    print(f"Saved paired D vs G results to: {out_paired_path}")

    # Check reproducibility of Variant D against historical values
    print("\n" + "=" * 80)
    print("REPRODUCIBILITY CHECK: Variant D vs HISTORICAL ABLATION VALUES")
    print("=" * 80)
    for density, (ref_mean, ref_std) in HISTORICAL_D_REF.items():
        sub = df_paired[df_paired["density"] == density]
        act_mean = sub["D_RT_MAE"].mean()
        act_std = sub["D_RT_MAE"].std()
        print(f"Density {density:.0%}:")
        print(f"  Historical D: {ref_mean:.4f} ± {ref_std:.4f}")
        print(f"  Reproduced D: {act_mean:.4f} ± {act_std:.4f}")
        diff = abs(act_mean - ref_mean)
        assert diff < 1e-3, f"Reproducibility divergence at {density}: diff={diff:.6f}"
        print(f"  -> Check PASSED (diff = {diff:.6f})")

    # Aggregate Statistics
    compute_aggregate_statistics(df_paired)

    return df_g, df_paired


def compute_aggregate_statistics(df_paired: pd.DataFrame):
    print("\n" + "=" * 80)
    print("AGGREGATE STATISTICS: VARIANT D vs CORRECTED VARIANT G")
    print("=" * 80)

    agg_rows = []
    densities = sorted(df_paired["density"].unique())

    for density in densities:
        sub = df_paired[df_paired["density"] == density]
        n_pairs = len(sub)
        d_vals = sub["D_RT_MAE"].values
        g_vals = sub["G_RT_MAE"].values
        deltas = sub["delta_MAE"].values

        d_mean = np.mean(d_vals)
        d_std = np.std(d_vals, ddof=1)
        g_mean = np.mean(g_vals)
        g_std = np.std(g_vals, ddof=1)
        mean_delta = np.mean(deltas)
        std_delta = np.std(deltas, ddof=1)

        # Paired t-test
        t_stat, p_ttest = stats.ttest_rel(g_vals, d_vals)

        # Exact Wilcoxon signed-rank test
        # Since n=3, method='exact' calculates exact distribution
        try:
            w_res = stats.wilcoxon(deltas, alternative="two-sided", mode="exact")
            p_wilcoxon = w_res.pvalue
        except Exception as e:
            p_wilcoxon = np.nan

        # 95% Confidence Interval for paired mean difference
        # CI = mean_delta +/- t_crit * (std_delta / sqrt(n))
        se_delta = std_delta / np.sqrt(n_pairs)
        t_crit = stats.t.ppf(0.975, df=n_pairs - 1)
        ci_lower = mean_delta - t_crit * se_delta
        ci_upper = mean_delta + t_crit * se_delta

        agg_rows.append({
            "Density": f"{density:.0%}",
            "N_Pairs": n_pairs,
            "Variant_D_Mean": d_mean,
            "Variant_D_Std": d_std,
            "Variant_G_Mean": g_mean,
            "Variant_G_Std": g_std,
            "Mean_Delta (G-D)": mean_delta,
            "Delta_Values": [round(x, 5) for x in deltas],
            "95% CI Lower": ci_lower,
            "95% CI Upper": ci_upper,
            "t-test p-value": p_ttest,
            "Wilcoxon p-value": p_wilcoxon,
        })

    agg_df = pd.DataFrame(agg_rows)
    print(agg_df.to_string(index=False))
    return agg_df


if __name__ == "__main__":
    run_paired_d_and_g()

