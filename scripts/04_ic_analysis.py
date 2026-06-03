import pandas as pd
from config.path import MODEL_DATASET_PATH, RANK_IC_PATH, RANK_IC_SUMMARY_PATH
from src.evaluation.ic_analysis import compute_rank_ic, summarize_ic, compute_rolling_ic, compute_rank_ic_multi_horizon
from src.evaluation.plotting import plot_rolling_ic_by_feature_and_target
pd.set_option('display.max_columns', None)
MODEL_COLS = [
    # Original factor features
    "momentum_252_21_zscore",
    "vol_zscore",
    "reversal_21_zscore_flipped",
    "rsi_14_zscore_flipped",
    "log_dollar_volume_21_zscore_flipped",

    # Expanded factor features
    "momentum_126_21_zscore",
    "momentum_63_21_zscore",
    "vol_63_zscore",
    "vol_ratio_21_63_zscore",
    "distance_to_200dma_zscore",
    "distance_to_52w_high_zscore",
    "volume_surprise_21_63_zscore",

    # Alpha scores
    "alpha_score_zscore",
    "alpha_score_ic_weighted",
    "alpha_score_dynamic_ic",
]

TARGET_COLS = [
    "fwd_ret_1d",
    "fwd_ret_5d",
    "fwd_ret_10d",
    "fwd_ret_21d",
    "fwd_ret_63d"
]

def main():
    data = pd.read_parquet(MODEL_DATASET_PATH)

    ic = compute_rank_ic_multi_horizon(
        data=data,
        feature_cols=MODEL_COLS,
        target_cols =TARGET_COLS,
    )
    ic = compute_rolling_ic(ic, window=126)
    summary = summarize_ic(ic)
    ic.to_parquet(RANK_IC_PATH)
    summary.to_csv(RANK_IC_SUMMARY_PATH, index=False)

    mean_ic_table = (
        summary.pivot(
            index="feature",
            columns="target",
            values="mean"
        )
    )
    print("\nMean IC:")
    print(mean_ic_table)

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

    # plot_rolling_ic_by_feature_and_target(
    #     ic,
    #     feature_cols = MODEL_COLS,
    #     target_cols = TARGET_COLS,
    #     metric="rolling_ic_mean",
    # )


if __name__ == "__main__":
    main()
