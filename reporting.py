"""
reporting.py
============
Turns a raw results_checkpoint.csv (one row per density x seed cell)
into the summary tables that appear in the paper:

- comprehensive_mae_table
- fit_time_table
- stabilisation_table
- chain_ablation_table
"""

from __future__ import annotations

import ast

import numpy as np
import pandas as pd


def _agg(df: pd.DataFrame, col: str) -> pd.DataFrame:
    g = df.groupby("train_frac")[col].agg(["mean", "std"])
    g.columns = [f"{col}_mean", f"{col}_std"]
    return g


def comprehensive_mae_table(results_df: pd.DataFrame) -> pd.DataFrame:
    """Mean +/- std of the final response-time MAE per density --
    the 'Proposed Chain' row of the comprehensive MAE table."""
    out = _agg(results_df, "lgbm_rt_mae")
    out["formatted"] = out.apply(
        lambda r: f"{r['lgbm_rt_mae_mean']:.3f} ± {r['lgbm_rt_mae_std']:.4f}", axis=1
    )
    return out


def fit_time_table(results_df: pd.DataFrame) -> pd.DataFrame:
    """Stage-by-stage active fit-time breakdown."""
    stages = ["svd_rt_fit_time_s", "svd_tp_fit_time_s", "lgbm_tp_fit_time_s", "lgbm_rt_fit_time_s"]
    parts = [_agg(results_df, s) for s in stages]
    out = pd.concat(parts, axis=1)

    total_per_row = results_df[stages].sum(axis=1)
    total_by_density = results_df.assign(total=total_per_row).groupby("train_frac")["total"]
    out["total_mean"] = total_by_density.mean()
    out["total_std"] = total_by_density.std()
    return out


def stabilisation_table(results_no_stab: pd.DataFrame, results_with_stab: pd.DataFrame) -> pd.DataFrame:
    """Produces the table: final LightGBM RT MAE with vs. without
    multi-start SVD stabilisation. Pass results from two runs of
    run_experiment(): one with svd_n_starts=1, one with svd_n_starts=5."""
    no_stab = _agg(results_no_stab, "lgbm_rt_mae").rename(
        columns={"lgbm_rt_mae_mean": "without_mean", "lgbm_rt_mae_std": "without_std"}
    )
    with_stab = _agg(results_with_stab, "lgbm_rt_mae").rename(
        columns={"lgbm_rt_mae_mean": "with_mean", "lgbm_rt_mae_std": "with_std"}
    )
    return no_stab.join(with_stab, how="outer")


def svd_stabilisation_diagnostic(results_df: pd.DataFrame) -> pd.DataFrame:
    """Per-split distribution of SVD validation MAE across the
    individual multi-start seeds. The `svd_rt_val_mae_all_starts`
    column is stored as a stringified list when round-tripped 
    through CSV, so it's parsed back here."""
    def _parse(cell):
        return ast.literal_eval(cell) if isinstance(cell, str) else cell

    records = []
    for _, row in results_df.iterrows():
        for v in _parse(row["svd_rt_val_mae_all_starts"]):
            records.append({"train_frac": row["train_frac"], "seed": row["seed"], "rt_svd_val_mae": v})
    return pd.DataFrame(records)


def chain_ablation_table(results_df: pd.DataFrame) -> pd.DataFrame:
    """Chained vs. No-Chain response-time MAE per density."""
    chained = _agg(results_df, "lgbm_rt_mae").rename(
        columns={"lgbm_rt_mae_mean": "chained_mean", "lgbm_rt_mae_std": "chained_std"}
    )
    if "lgbm_rt_mae_no_chain" not in results_df.columns:
        raise ValueError(
            "results_df has no 'lgbm_rt_mae_no_chain' column -- re-run with "
            "run_no_chain_ablation=True."
        )
    no_chain = _agg(results_df, "lgbm_rt_mae_no_chain").rename(
        columns={"lgbm_rt_mae_no_chain_mean": "no_chain_mean", "lgbm_rt_mae_no_chain_std": "no_chain_std"}
    )
    out = chained.join(no_chain, how="outer")
    out["relative_improvement_pct"] = 100 * (out["no_chain_mean"] - out["chained_mean"]) / out["no_chain_mean"]
    return out