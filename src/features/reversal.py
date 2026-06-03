import pandas as pd
from pandas.core.interchange.dataframe_protocol import DataFrame

def add_reversal(
        panel: pd.DataFrame,
        lookback: int =21,
) -> DataFrame:
    """
    Calculates the short-term price reversal factor for each ticker.
    Reversal is typically measured as the total return over the most recent
    trading month (approx. 21 days), under the assumption that recent
    outperformers may mean-revert.
    Args:
        panel: DataFrame containing at least ['ticker', 'date', 'close'] columns.
        lookback: The window size for the reversal calculation (default 21 days).
    """
    panel = panel.sort_values(by=["ticker", "date"]).copy()

    panel[f"reversal_{lookback}"] = panel.groupby("ticker")["close"].pct_change(lookback)

    return panel