import pandas as pd
import numpy as np

def add_liquidity(
        panel: pd.DataFrame,
        window: int = 21,
) -> pd.DataFrame:
    """
        Calculates the average daily dollar volume (ADDV) and its logarithm.

        Liquidity is a proxy for how easily an asset can be traded without
        causing significant price impact. This function computes the dollar
        value of traded shares and smooths it over a rolling window.

        Args:
            panel: DataFrame containing at least ['ticker', 'date', 'close', 'volume'] columns.
            window: The number of trading days for the rolling average (default 21).

        Returns:
            pd.DataFrame: The original DataFrame with added columns:
                - 'dollar_volume': Raw daily value traded (Price * Volume).
                - 'dollar_volume_{window}': Rolling average of dollar volume.
                - 'log_dollar_volume_{window}': Natural log of the rolling average.
        """
    panel = panel.sort_values(["ticker", "date"]).copy()

    panel["dollar_volume"] = (
        panel["close"] * panel["volume"]
    )

    panel[f"dollar_volume_{window}"] = (
        panel.groupby("ticker")["dollar_volume"].rolling(window=window).mean().reset_index(level = 0, drop=True)
    )

    # Log transformation helps normalize the wide range of liquidity values
    # (e.g., small caps vs. mega caps) for machine learning models.
    panel[f"log_dollar_volume_{window}"] = np.log1p(panel[f"dollar_volume_{window}"])

    return panel