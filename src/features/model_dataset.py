import pandas as pd

def make_model_dataset(
        panel: pd.DataFrame,
        feature_cols: list[str],
        target_cols: list[str],
)-> pd.DataFrame:

    required_cols = ["date", "ticker"] + target_cols + feature_cols

    dataset = panel[required_cols].copy()

    dataset = dataset.dropna(
        subset=feature_cols + target_cols
    )

    dataset = dataset.sort_values(["date", "ticker"]).reset_index(drop=True)

    return dataset
