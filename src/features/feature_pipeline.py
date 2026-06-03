from src.features.momentum import add_momentum
from src.features.reversal import add_reversal
from src.features.volatility import add_volatility
from src.features.dollar_volumn_21 import add_liquidity
from src.features.relative_strength_index import add_rsi
from src.features.normalization import add_cross_sectional_zscores
from src.features.expanded_features import add_expanded_features

FEATURE_COLS = [
    "momentum_252_21",
    "reversal_21",
    "vol",
    "log_dollar_volume_21",
    "rsi_14",

    "momentum_126_21",
    "momentum_63_21",
    "vol_63",
    "vol_ratio_21_63",
    "distance_to_200dma",
    "distance_to_52w_high",
    "volume_surprise_21_63",
]

def build_features(panel):
    panel = add_momentum(panel)
    panel = add_reversal(panel)
    panel = add_volatility(panel)
    panel = add_liquidity(panel)
    panel = add_rsi(panel)
    panel = add_expanded_features(panel)
    panel = add_cross_sectional_zscores(panel, FEATURE_COLS)
    return panel