import pandas as pd
from src.data.data_process import select_rebalance_dates
def assign_quantiles(
        data: pd.DataFrame,
        feature_col: str,
        n_quantiles: int = 5,
        rebalance_step: int = 21,
) -> pd.DataFrame:
    """Assign cross-sectional quantiles on rebalance date.
    Q1 = lowest feature values
    QN = highest feature values """
    rebalance_dates = select_rebalance_dates(
        dates=data["date"],
        step=rebalance_step,
    )
    out = data[ data["date"].isin(rebalance_dates)].copy()
    out['quantile'] = (
        out.groupby("date")[feature_col]
        .transform(
            lambda x: pd.qcut(x, n_quantiles, labels=False, duplicates='drop') +1
        )
    )
    return out

def compute_quantile_returns(
        data: pd.DataFrame,
        feature_col: str,
        target_col: str,
        n_quantiles: int = 5,
        rebalance_step: int = 21,
)-> pd.DataFrame:
    """Compute quantile returns for given feature and target  across stocks"""
    df = assign_quantiles(
        data = data,
        feature_col = feature_col,
        n_quantiles = n_quantiles,
        rebalance_step=rebalance_step,
    )

    quantile_returns = (
        df.dropna(subset = ["quantile", target_col])
        .groupby(["date", "quantile"])[target_col]
        .mean()
        .reset_index(name = f"mean_{target_col}")
    )
    quantile_returns["feature"] = feature_col
    quantile_returns["target"] = target_col

    return quantile_returns

def summarize_quantile_returns(
        quantile_returns: pd.DataFrame,
) -> pd.DataFrame:
    """
      Summarize average return by quantile across all dates.
    """
    target_col = quantile_returns["target"].iloc[0]
    mean_col_name = f"mean_{target_col}"
    summary = (
        quantile_returns.groupby(["feature", "target", "quantile"])[mean_col_name]
        .mean()
        .reset_index()
    )
    return summary


def compute_long_short_spread(
        quantile_returns: pd.DataFrame,
        n_quantiles: int = 5,
)-> pd.DataFrame:
    """Compute long-short spread by date. Spread = top quantile return - bottom quantile return.
    """
    target_col = quantile_returns["target"].iloc[0]
    mean_col_name = f"mean_{target_col}"
    wide = quantile_returns.pivot_table(
        index = ["date", "feature", "target"],
        columns = ["quantile"],
        values = mean_col_name,
    ).reset_index()

    wide["long_short_spread"] = wide[n_quantiles] - wide[1]

    return wide[
        ["date", "feature", "target", "long_short_spread"]
    ]

def compute_cumulative_spread(
        spread_df: pd.DataFrame,
)-> pd.DataFrame:
    """
      Compute cumulative long-short spread return over time.
    """
    out = spread_df.sort_values(["feature", "target", "date"]).copy()

    out["cumulative_spread_return"] = (
        out.groupby(["feature", "target"])["long_short_spread"]
        .transform(lambda x: (1+x).cumprod()-1)
    )
    return out







