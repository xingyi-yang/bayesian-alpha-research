import pandas as pd

def add_cross_sectional_zscores(
        panel: pd.DataFrame,
        feature_cols: list[str],
) -> pd.DataFrame:

    panel = panel.copy()
    for col in feature_cols:
        mean = panel.groupby("date")[col].transform("mean")
        std = panel.groupby("date")[col].transform("std")
        panel[f"{col}_zscore"] = (panel[col] - mean) / std

    return panel
