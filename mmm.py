"""
mmm.py — CLI entry point (uses model_core.py)
Run: python mmm.py
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import arviz as az
import pymc as pm
import warnings

warnings.filterwarnings("ignore")

from model_core import (
    TACTIC_CONFIGS, get_config, generate_sample_data,
    build_model, extract_params,
    optimize_budget, predict_total_sales,
    channel_response,
)

if __name__ == "__main__":
    print("=" * 60)
    print("  Bayesian MMM — CLI")
    print("=" * 60)

    print("\n[1/4] Generating sample data…")
    df = generate_sample_data(n_weeks=104)
    print(df.describe().round(0).to_string())

    channels     = list(TACTIC_CONFIGS.keys())
    media_col_map = {ch: f"{ch}_spend" for ch in channels}
    control_cols = ["geo_generative_engine_optimization_ai_visibility_pct"]

    print(f"\n[2/4] Building model with {len(channels)} channels…")
    model = build_model(df, channels, media_col_map, control_cols)

    print("\n[3/4] Fitting via ADVI (~30s)…")
    with model:
        approx = pm.fit(n=30_000, method="advi", progressbar=True)
        trace  = approx.sample(1000)
    az.to_netcdf(trace, "mmm_trace.nc")

    print("\n[4/4] Results…")
    params = extract_params(trace, df, channels, media_col_map, control_cols)

    print("\nPosterior means:")
    for ch in channels:
        cfg = get_config(ch)
        print(f"  {cfg['label']:<30s}  decay={params[f'{ch}__decay']:.3f}  "
              f"alpha={params[f'{ch}__alpha']:.3f}  K={params[f'{ch}__K']:.3f}  "
              f"coef={params[f'{ch}__coef']:,.0f}")

    total_budget = df[[f"{ch}_spend" for ch in channels]].sum().sum()
    result = optimize_budget(total_budget, params, channels, n_weeks=52)

    print("\nOptimized annual allocation:")
    for ch in channels:
        cfg = get_config(ch)
        print(f"  {cfg['label']:<30s}  ${result['annual_allocation'][ch]:>10,.0f}"
              f"  ROI={result['roi_per_channel'][ch]:.3f}×")

    print(f"\nPredicted revenue: ${result['total_predicted_sales']:,.0f}")
    print("Trace saved to mmm_trace.nc")
