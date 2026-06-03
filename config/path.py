from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]

RAW_DATA_DIR = PROJECT_ROOT / "data" / "raw"
PROCESSED_DATA_DIR = PROJECT_ROOT / "data" / "processed"
REPORT_DIR = PROJECT_ROOT / "report"
FIGURES_DIR = REPORT_DIR / "figures"

FIGURES_DIR.mkdir(parents=True, exist_ok=True)
RAW_DATA_DIR.mkdir(parents=True, exist_ok=True)
PROCESSED_DATA_DIR.mkdir(parents=True, exist_ok=True)

PRICE_DATA_PATH = RAW_DATA_DIR / "prices.parquet"
PRICE_PANEL_PATH = PROCESSED_DATA_DIR / "price_panel.parquet"

PRICE_PANEL_WITH_LABEL_PATH = PROCESSED_DATA_DIR / "price_panel_with_labels.parquet"

FEATURE_PANEL_PATH = PROCESSED_DATA_DIR / "price_panel_with_features.parquet"

MODEL_DATASET_PATH = PROCESSED_DATA_DIR / "model_dataset.parquet"

RANK_IC_PATH = PROCESSED_DATA_DIR / "rank_ic_by_date.parquet"

RANK_IC_SUMMARY_PATH = REPORT_DIR/"ic_summary.csv"

MODEL_PREDICTIONS_PATH = REPORT_DIR/"model_predictions.parquet"

MODEL_IC_PATH = REPORT_DIR/"model_ic.csv"

MODEL_IC_SUMMARY_PATH = REPORT_DIR/"model_ic_summary.csv"