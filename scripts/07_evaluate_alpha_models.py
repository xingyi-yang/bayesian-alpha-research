import pandas as pd
from config.path import MODEL_PREDICTIONS_PATH, MODEL_IC_PATH, MODEL_IC_SUMMARY_PATH
from src.evaluation.ic_analysis import compute_rank_ic_multi_horizon, summarize_ic, compute_rolling_ic
from src.evaluation.plotting import plot_rolling_ic_by_feature_and_target
ALPHA_COLS = [
    # Factor alphas
    "alpha_score_zscore",
    "alpha_score_ic_weighted",
    "alpha_score_dynamic_ic",

    # ML alphas
    "ridge_alpha",
    "lasso_alpha",
    "elastic_net_alpha",
    "xgboost_alpha",
]

TARGET_COLS = [
    "fwd_ret_21d"
]

def main():
    data = pd.read_parquet(MODEL_PREDICTIONS_PATH)

    ic = compute_rank_ic_multi_horizon(
        data=data,
        feature_cols=ALPHA_COLS,
        target_cols=TARGET_COLS,
    )
    ic = compute_rolling_ic(ic, window=126)
    summary = summarize_ic(ic)

    ic.to_parquet(MODEL_IC_PATH)
    summary.to_csv(MODEL_IC_SUMMARY_PATH, index=False)

    mean_ic_table = (
        summary.pivot(
            index="feature",
            columns="target",
            values="mean"
        )
    )
    print("\nMean IC:")
    print(mean_ic_table)

    ranked_models = (
        summary
        .query("target == 'fwd_ret_21d'")
        .sort_values("mean", ascending=False)
    )

    print("\nModel Ranking (Mean IC):")
    print(
        ranked_models[
            ["feature", "mean", "icir", "ic_tstat"]
        ]
    )

    icir_table = (
        summary.pivot(
            index="feature",
            columns="target",
            values="icir"
        )
    )
    print("\nICIR:")
    print(icir_table)

    tstat_table = (
        summary.pivot(
            index="feature",
            columns="target",
            values="ic_tstat"
        )
    )
    print("\nIC t-stat:")
    print(tstat_table)

    plot_rolling_ic_by_feature_and_target(
        ic,
        feature_cols=ALPHA_COLS,
        target_cols=TARGET_COLS,
        metric="rolling_ic_mean",
    )

if __name__ == "__main__":
    main()

