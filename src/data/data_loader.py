from pathlib import Path
import pandas as pd
import yfinance as yf


def download_price_data(
        tickers: list[str],
        start_date: str,
        end_date: str | None = None,
        output_path: str | Path = "data/raw/prices.parquet",
) -> pd.DataFrame:
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    data = yf.download(
        tickers = tickers,
        start=start_date,
        end=end_date,
        auto_adjust=True,
        group_by="ticker",
        threads=True,
        progress=True
    )
    data.to_parquet(output_path)
    return data

# sp500 = get_sp500_tickers()
# data = download_price_data(sp500, "2016-01-01", None,  "data/raw/prices.parquet")
#
#
# data = pd.read_parquet("data/raw/prices.parquet")
# print(data.head())