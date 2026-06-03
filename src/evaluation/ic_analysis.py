import numpy as np
import pandas as pd

def compute_rank_ic(
        data:pd.DataFrame,
        feature_cols: list[str],
        target_col: str
)->pd.DataFrame:
    results = []
    for feature in feature_cols:
        ic_by_date = (
            data.groupby("date")
            .apply(
                lambda df: df[feature].corr(
                    df[target_col],
                    method="spearman"
                )
            )
            .reset_index(name="rank_ic")
        )

        ic_by_date["feature"] = feature

        results.append(ic_by_date)

    return pd.concat(results, ignore_index=True)

def compute_rank_ic_multi_horizon(
    data: pd.DataFrame,
    feature_cols: list[str],
    target_cols: list[str],
) -> pd.DataFrame:
    results = []

    for target_col in target_cols:
        ic = compute_rank_ic(
            data=data,
            feature_cols=feature_cols,
            target_col=target_col,
        )

        ic["target"] = target_col
        results.append(ic)

    return pd.concat(results, ignore_index=True)

def summarize_ic(
        ic_df:pd.DataFrame,
)-> pd.DataFrame:
    return(
        ic_df.groupby(["feature", "target"])["rank_ic"]
        .agg(["mean", "std", "count"])
        .assign(
            icir=lambda x: x["mean"] / x["std"],
            ic_tstat= lambda x: x["mean"] / x["std"] * np.sqrt(x["count"]))
        .reset_index()
        .sort_values(["target", "ic_tstat"], ascending=[True, False])
    )

def compute_rolling_ic(ic_df:pd.DataFrame, window = 126):
    out =  ic_df.copy()
    out = out.sort_values(["feature", "target", "date"])

    rolling_group = (
        out.groupby(["feature", "target"])["rank_ic"]
    )
    out["rolling_ic_mean"] = (
        rolling_group
        .rolling(window, min_periods=window // 2)
        .mean()
        .reset_index(level=[0, 1], drop=True)
    )

    out["rolling_ic_std"] = (
        rolling_group
        .rolling(window, min_periods=window // 2)
        .std()
        .reset_index(level=[0, 1], drop=True)
    )

    out["rolling_icir"] = (
            out["rolling_ic_mean"] / out["rolling_ic_std"]
    )

    out["rolling_ic_mean_lag1"] = (
        out.groupby(["feature", "target"])["rolling_ic_mean"]
        .shift(1)
    )

    return out