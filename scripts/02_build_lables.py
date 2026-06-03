import pandas as pd
from src.labels.forward_return import add_forward_return
from pathlib import Path
from config.path import PRICE_DATA_PATH, PRICE_PANEL_PATH, PRICE_PANEL_WITH_LABEL_PATH

def main():
    panel = pd.read_parquet(PRICE_PANEL_PATH)

    panel = add_forward_return(panel, horizons = [1, 5, 10, 21, 63])

    panel.to_parquet(PRICE_PANEL_WITH_LABEL_PATH)

    print(panel.head())
    print(panel[["fwd_ret_1d", "fwd_ret_5d", "fwd_ret_21d", "fwd_ret_63d"]].describe())

if __name__ == "__main__":
    main()

