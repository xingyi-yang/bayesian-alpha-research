# src/features/expanded_features.py

import numpy as np
import pandas as pd


def add_expanded_features(
        panel: pd.DataFrame
) -> pd.DataFrame:

    panel = panel.sort_values(["ticker", "date"]).copy()

    g = panel.groupby("ticker", group_keys=False)

    # Momentum with skip period
    panel["momentum_126_21"] = g["close"].transform(
        lambda x: x.shift(21) / x.shift(126) - 1
    )

    panel["momentum_63_21"] = g["close"].transform(
        lambda x: x.shift(21) / x.shift(63) - 1
    )

    # Daily returns
    panel["daily_ret"] = g["close"].pct_change()

    # Longer-term volatility
    panel["vol_63"] = g["daily_ret"].transform(
        lambda x: x.rolling(63).std()
    )

    # Volatility regime feature
    panel["vol_ratio_21_63"] = panel["vol"] / panel["vol_63"]

    # Distance to moving average
    panel["ma_200"] = g["close"].transform(
        lambda x: x.rolling(200).mean()
    )

    panel["distance_to_200dma"] = panel["close"] / panel["ma_200"] - 1

    # Distance to 52-week high
    panel["high_252"] = g["close"].transform(
        lambda x: x.rolling(252).max()
    )

    panel["distance_to_52w_high"] = panel["close"] / panel["high_252"] - 1

    # Volume surprise
    panel["volume_21"] = g["volume"].transform(
        lambda x: x.rolling(21).mean()
    )

    panel["volume_63"] = g["volume"].transform(
        lambda x: x.rolling(63).mean()
    )

    panel["volume_surprise_21_63"] = panel["volume_21"] / panel["volume_63"] - 1

    return panel