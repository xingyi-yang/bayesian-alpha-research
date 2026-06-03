import pandas as pd
from src.data.data_loader import download_price_data
from src.data.data_universe import get_sp500_tickers
from src.data.data_process import price_to_long_panel
from pathlib import Path
from config.path import PRICE_DATA_PATH, PRICE_PANEL_PATH

def main():

    sp500 = get_sp500_tickers()
    print(len(sp500))

    raw_prices = download_price_data(
        tickers = sp500,
        start_date = "2016-01-01",
        end_date = None,
        output_path = PRICE_DATA_PATH,
    )

    panel = price_to_long_panel(raw_prices)
    panel.to_parquet(PRICE_PANEL_PATH)

    print(panel.head())
    print(panel.tail())

if __name__ == "__main__":
    main()