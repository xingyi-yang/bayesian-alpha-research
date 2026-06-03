import pandas as pd

from config.path import MODEL_PREDICTIONS_PATH

from src.evaluation.quantile_analysis import (
    compute_cumulative_spread,
    summarize_quantile_returns,
    compute_quantile_returns,
    compute_long_short_spread,
)

from src.evaluation.plotting import plot_cumulative_spread_by_feature


FEATURE_COLS = [
    "alpha_score_zscore",
    "alpha_score_ic_weighted",
    "alpha_score_dynamic_ic",
    "ridge_alpha",
    "lasso_alpha",
    "elastic_net_alpha",
    "xgboost_alpha",
]

TARGET_COL = "fwd_ret_21d"


def main():
    data = pd.read_parquet(MODEL_PREDICTIONS_PATH)

    quantile_returns = []

    for feature in FEATURE_COLS:
        qret = compute_quantile_returns(
            data=data,
            feature_col=feature,
            target_col=TARGET_COL,
            n_quantiles=5,
            rebalance_step=21,
        )
        quantile_returns.append(qret)

    quantile_returns = pd.concat(quantile_returns, ignore_index=True)

    summary = summarize_quantile_returns(quantile_returns)

    spread = compute_long_short_spread(
        quantile_returns=quantile_returns,
        n_quantiles=5,
    )

    cumulative_spread = compute_cumulative_spread(spread)

    print("\nQuantile Return Summary:")
    print(summary)

    print("\nLong-Short Spread:")
    print(spread.groupby("feature")["long_short_spread"].mean())

    plot_cumulative_spread_by_feature(
        feature_cols=FEATURE_COLS,
        cumulative_spread=cumulative_spread,
        target_col=TARGET_COL,
    )

if __name__ == "__main__":
    main()