import pandas as pd

def add_rsi(
        panel: pd.DataFrame,
        window: int = 14,
) -> pd.DataFrame:
    """
        Calculates the Relative Strength Index (RSI) for a panel of assets.

        RSI is a momentum oscillator that measures the speed and magnitude of recent
        price changes to evaluate overbought or oversold conditions. It scales
        price velocity into a range of 0 to 100 based on the ratio of average
        gains to average losses over a specific lookback period.

        The calculation follows these logical steps:
        1. Compute the raw daily price differences.
        2. Separate differences into upward moves (gains) and downward moves (losses).
        3. Calculate the rolling mean of gains and losses within each ticker group.
        4. Compute the Relative Strength (RS) ratio.
        5. Normalize the RS into the 0-100 RSI scale.

        Args:
            panel: A pandas DataFrame containing at least 'ticker', 'date', and 'close' columns.
            window: The lookback period for the rolling average (standard is 14).

        Returns:
            pd.DataFrame: The original DataFrame with an added column 'rsi_{window}'.
                - Values > 70 generally indicate an overbought condition.
                - Values < 30 generally indicate an oversold condition.
                - A value of 50 indicates neutral momentum (equal gains and losses).
        Note:
            The first (window) rows for each ticker will contain NaN values as the
            rolling average requires a complete window to calculate.
        """
    panel = panel.sort_values(["ticker", "date"]).copy()

    #Calculate price changes between today and the day before
    returns = panel.groupby("ticker")["close"].diff()

    # If the difference is greater than 0, keep it. Else, set to 0.

    # If the difference is less than 0, keep it. Else, set to 0.
    # We then multiply by -1 to make it a positive "loss" value.
    gains = returns.clip(lower=0)
    losses = -returns.clip(upper=0)

    avg_gain = gains.groupby(panel["ticker"]).rolling(window=window).mean().reset_index(0, drop=True)
    avg_loss = losses.groupby(panel["ticker"]).rolling(window=window).mean().reset_index(0, drop=True)

    rs = avg_gain/avg_loss

    panel[f"rsi_{window}"] = 100 - (100 / (1 + rs))

    return panel

