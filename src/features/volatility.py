import pandas as pd

def add_volatility(
        panel: pd.DataFrame,
        window: int = 21,
) -> pd.DataFrame:
    """
    Calculates rolling annualized volatility.
    Volatility is the standard deviation of daily returns,
    """

    panel = panel.sort_values(by=["ticker", "date"]).copy()

    panel["daily_ret"] = panel.groupby("ticker")["close"].pct_change()

    panel["vol"] = panel.groupby("ticker")["daily_ret"].rolling(window).std().reset_index(0, drop=True)

    return panel

