import pandas as pd

def add_equal_weight_alpha(
    panel: pd.DataFrame,
) -> pd.DataFrame:

    panel = panel.copy()

    panel["alpha_score_zscore"] = (
        panel[
            [
                "momentum_252_21_zscore",
                "vol_zscore",
                "reversal_21_zscore_flipped",
                "rsi_14_zscore_flipped",
                "log_dollar_volume_21_zscore_flipped",
            ]
        ].mean(axis=1)
    )

    panel["alpha_score_zscore"] = (
        panel.groupby("date")["alpha_score_zscore"]
        .transform(lambda x: (x - x.mean()) / x.std())
    )

    return panel

def add_ic_weighted_alpha(
    panel: pd.DataFrame,
) -> pd.DataFrame:

    panel = panel.copy()

    panel["alpha_score_ic_weighted"] = (
        0.40 * panel["vol_zscore"]
        + 0.20 * panel["reversal_21_zscore_flipped"]
        + 0.16 * panel["log_dollar_volume_21_zscore_flipped"]
        + 0.13 * panel["rsi_14_zscore_flipped"]
        + 0.12 * panel["momentum_252_21_zscore"]
    )

    panel["alpha_score_ic_weighted"] = (
        panel.groupby("date")["alpha_score_ic_weighted"]
        .transform(lambda x: (x - x.mean()) / x.std())
    )

    return panel



