from config.path import PRICE_PANEL_WITH_LABEL_PATH, FEATURE_PANEL_PATH, MODEL_DATASET_PATH, RANK_IC_PATH
from src.features.feature_pipeline import build_features
from src.features.model_dataset import make_model_dataset
from src.features.alpha import (
    add_equal_weight_alpha,
    add_ic_weighted_alpha,
)
from src.features.dynamic_alpha import compute_dynamic_ic_weights, add_dynamic_ic_weighted_alpha

import pandas as pd

TARGET_COLS = [
    "fwd_ret_1d",
    "fwd_ret_5d",
    "fwd_ret_10d",
    "fwd_ret_21d",
    "fwd_ret_63d",
]

# Features used to construct the original dynamic IC alpha
DYNAMIC_FEATURE_COLS = [
    "momentum_252_21_zscore",
    "vol_zscore",
    "reversal_21_zscore_flipped",
    "rsi_14_zscore_flipped",
    "log_dollar_volume_21_zscore_flipped",
]

# Features saved into the final modeling dataset
MODEL_FEATURES = [
    "momentum_252_21_zscore",
    "vol_zscore",
    "reversal_21_zscore_flipped",
    "rsi_14_zscore_flipped",
    "log_dollar_volume_21_zscore_flipped",

    "momentum_126_21_zscore",
    "vol_63_zscore",
    "distance_to_52w_high_zscore_flipped",

    "alpha_score_zscore",
    "alpha_score_ic_weighted",
    "alpha_score_dynamic_ic",
]
def main():
    panel = pd.read_parquet(PRICE_PANEL_WITH_LABEL_PATH)
    feature_panel = build_features(panel)

    # Flip features with negative IC direction
    feature_panel["reversal_21_zscore_flipped"] = -feature_panel["reversal_21_zscore"]
    feature_panel["rsi_14_zscore_flipped"] = -feature_panel["rsi_14_zscore"]
    feature_panel["log_dollar_volume_21_zscore_flipped"] = (
        -feature_panel["log_dollar_volume_21_zscore"]
    )
    feature_panel["distance_to_52w_high_zscore_flipped"] = (
        -feature_panel["distance_to_52w_high_zscore"]
    )
    # Static alpha models
    feature_panel = add_ic_weighted_alpha(feature_panel)
    feature_panel = add_equal_weight_alpha(feature_panel)

    # Dynamic IC-weighted alpha
    ic = pd.read_parquet(RANK_IC_PATH)
    ic_weights = compute_dynamic_ic_weights(
        ic=ic,
        feature_cols=DYNAMIC_FEATURE_COLS,
        target_col="fwd_ret_21d",
        rolling_col="rolling_ic_mean_lag1",
    )
    weight_summary = (
        ic_weights
        .groupby("feature")["weight"]
        .agg(["mean", "std", "min", "max"])
    )
    print("\nDynamic IC Weight Summary:")
    print(weight_summary)

    feature_panel = add_dynamic_ic_weighted_alpha(
        panel=feature_panel,
        ic_weights=ic_weights,
        feature_cols=DYNAMIC_FEATURE_COLS,
        alpha_col="alpha_score_dynamic_ic",
    )

    # Save full feature panel
    feature_panel.to_parquet(FEATURE_PANEL_PATH)

    # Save modeling dataset
    model_dataset = make_model_dataset(
        feature_panel,
        feature_cols=MODEL_FEATURES,
        target_cols=TARGET_COLS,
    )
    model_dataset.to_parquet(MODEL_DATASET_PATH)

if __name__ == "__main__":
    main()