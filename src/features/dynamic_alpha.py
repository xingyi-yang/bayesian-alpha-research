import pandas as pd
from numpy.ma.core import outer


def compute_dynamic_ic_weights(
    ic: pd.DataFrame,
    feature_cols: list[str],
    target_col: str = "fwd_ret_21d",
    rolling_col: str = "rolling_ic_mean_lag1",
) -> pd.DataFrame:

    weights = ic[
        (ic["target"] == target_col)
        & (ic["feature"].isin(feature_cols))
    ].copy()

    weights = weights.dropna(subset=[rolling_col])

    weights["abs_ic"] = weights[rolling_col].abs()

    weights["abs_ic_sum"] = (
        weights.groupby("date")["abs_ic"]
        .transform("sum")
    )

    weights["weight"] = (
        weights[rolling_col] / weights["abs_ic_sum"]
    )

    weights = weights.dropna(subset=["weight"])

    return weights[
        ["date", "feature", "target", "weight"]
    ]


def add_dynamic_ic_weighted_alpha(
        panel: pd.DataFrame,
        ic_weights: pd.DataFrame,
        feature_cols: list[str],
        alpha_col: str = "alpha_score_dynamic_ic",
)-> pd.DataFrame:

    out = panel.copy()

    weights_wide = (ic_weights.pivot_table(
        index = "date",
        columns = "feature",
        values = "weight"
    )
    .reset_index()
    )

    print(weights_wide.columns)

    weight_cols = {
        feature: f"{feature}_weight"
        for feature in feature_cols
    }

    weights_wide = weights_wide.rename(columns=weight_cols)

    out = out.merge(
        weights_wide,
        on="date",
        how="left",
    )
    out[alpha_col] = 0.0

    for feature in feature_cols:
        weight_col = f"{feature}_weight"

        out[alpha_col] = out[alpha_col] + (
                out[feature] * out[weight_col]
        )

    out[alpha_col] = (
        out.groupby("date")[alpha_col]
        .transform(lambda x: (x - x.mean()) / x.std())
    )

    weight_columns_to_drop = [
        f"{feature}_weight"
        for feature in feature_cols
    ]

    out = out.drop(columns=weight_columns_to_drop)

    return out










