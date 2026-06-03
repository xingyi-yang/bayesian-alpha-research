import pandas as pd

def add_momentum(
        panel: pd.DataFrame,
        lookback: int =  252,   #one year ago
        skip: int = 21,   # one trading month, skip the most recent 21 days
) -> pd.DataFrame:
    """
    Calculates the intermediate-term momentum (12-1 momentum) for each ticker.
    This measures the total return from 'lookback' periods ago to 'skip' periods ago.
    By skipping the most recent periods, it filters out short-term reversal noise.
    Args:
        panel: DataFrame containing at least ['ticker', 'Date', 'close'] columns.
        lookback: The total window size in trading days (default 252 for 1 year).
        skip: The number of recent trading days to exclude (default 21 for 1 month).

    """
    panel = panel.sort_values(by=["ticker", "date"]).copy()

    grouped_close = panel.groupby("ticker")["close"]

    panel[f"momentum_{lookback}_{skip}"] = grouped_close.shift(skip) / grouped_close.shift(lookback) - 1

    return panel
