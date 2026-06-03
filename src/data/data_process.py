import pandas as pd

def price_to_long_panel(raw_prices: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for ticker in raw_prices.columns.get_level_values(0).unique():
        try:
            df = raw_prices[ticker].copy()
            df["ticker"] = ticker
            df["date"] = df.index
            rows.append(df)
        except Exception:
            continue

    panel = pd.concat(rows, ignore_index=True)
    panel = panel.rename(
        columns={
            "Open": "open",
            "High": "high",
            "Low": "low",
            "Close": "close",
            "Volume": "volume",
        }
    )
    panel = panel.dropna(subset=["close", "volume"])
    panel = panel.sort_values(["ticker", "date"]).reset_index(drop=True)
    return panel


def select_rebalance_dates(
        dates: pd.Series,
        step: int,
) -> pd.Series:
    """ Select rebalance dates every `step` trading days.
    Example: step=21 -> rebalance every 21 trading days """
    unique_dates = (
        pd.Series(sorted(dates.unique()))
        .reset_index(drop=True)
    )
    rebalance_dates = unique_dates.iloc[::step]
    return rebalance_dates
