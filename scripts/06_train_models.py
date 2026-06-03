import pandas as pd
from config.path import MODEL_DATASET_PATH, MODEL_PREDICTIONS_PATH
from src.models.linear_models import train_ridge, train_elastic_net, train_lasso_optimized
from src.models.tree_models import train_xgboost_cv

pd.set_option('display.max_columns', None)

FEATURE_COLS = [
    "momentum_252_21_zscore",
    "vol_zscore",
    "reversal_21_zscore_flipped",
    "rsi_14_zscore_flipped",
    "log_dollar_volume_21_zscore_flipped",
    "momentum_126_21_zscore",
    "vol_63_zscore",
    "distance_to_52w_high_zscore_flipped"
]

TARGET_COL =  "fwd_ret_21d"

def main():
    data = pd.read_parquet(MODEL_DATASET_PATH)
    print(data.head())
    data = data.dropna(subset=FEATURE_COLS + [TARGET_COL]).copy()

    train = data[data["date"] < "2023-01-01"].copy()
    test = data[data["date"] >= "2023-01-01"].copy()

    X_train = train[FEATURE_COLS]
    y_train = train[TARGET_COL]
    X_test = test[FEATURE_COLS]

    ridge = train_ridge(X_train, y_train)
    lasso = train_lasso_optimized(X_train, y_train)
    elastic_net = train_elastic_net(X_train, y_train)
    xgboost = train_xgboost_cv(X_train, y_train)

    test["ridge_alpha"] = ridge.predict(X_test)
    test["lasso_alpha"] = lasso.predict(X_test)
    test["elastic_net_alpha"] = elastic_net.predict(X_test)
    test["xgboost_alpha"] = xgboost.predict(X_test)

    prediction_cols = [
        "date",
        "ticker",
        TARGET_COL,
        "alpha_score_zscore",
        "alpha_score_ic_weighted",
        "alpha_score_dynamic_ic",
        "ridge_alpha",
        "lasso_alpha",
        "elastic_net_alpha",
        "xgboost_alpha",
    ]

    test[prediction_cols].to_parquet(MODEL_PREDICTIONS_PATH, index=False)

    importance_df = pd.DataFrame({
        "feature": FEATURE_COLS,
        "xgboost_importance": xgboost.feature_importances_,
    }).sort_values(
        "xgboost_importance",
        ascending=False
    )

    print("\nXGBoost Feature Importance:")
    print(importance_df)

    coef_df = pd.DataFrame({
        "feature": FEATURE_COLS,
        "ridge_coef": ridge.coef_,
        "lasso_coef": lasso.coef_,
        "elastic_net_coef": elastic_net.coef_,
    })
    print(coef_df)

if __name__ == "__main__":
    main()




