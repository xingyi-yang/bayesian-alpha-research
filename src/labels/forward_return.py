import pandas as pd

def add_forward_return(
        panel: pd.DataFrame,
        horizons: list[int] = [1, 5, 10, 21, 63],  # create a list to store two time windows: 5 business day(a week) and 21 business day(a month)
) -> pd.DataFrame:
    """
    Calculates forward-looking returns for specified time horizons.
    Commonly used as the target variable for predictive modeling. Note that
    this introduces 'look-ahead bias' if used as a feature during training.
    Args:
        panel: DataFrame containing at least ['ticker', 'date', 'close'] columns.
        horizons: List of integers representing future days to calculate returns for.
    """
    panel = panel.sort_values(by=["ticker", "date"]).copy()

    grouped_close = panel.groupby("ticker")["close"]

    for h in horizons:
        panel[f"fwd_ret_{h}d"] = (
                grouped_close.shift(-h) / panel["close"] - 1
        )

    return panel



