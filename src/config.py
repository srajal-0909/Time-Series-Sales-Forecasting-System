from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
SQL_DIR = PROJECT_ROOT / "sql"
MODELS_DIR = PROJECT_ROOT / "models"
REPORTS_DIR = PROJECT_ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"

DB_PATH = DATA_DIR / "sales.db"
SCHEMA_SQL = SQL_DIR / "schema.sql"
EDA_SQL = SQL_DIR / "eda_queries.sql"
DAILY_SALES_SQL = SQL_DIR / "daily_sales_query.sql"

RANDOM_STATE = 42
TEST_HORIZON_DAYS = 90
VAL_HORIZON_DAYS = 60
FORECAST_HORIZON_DAYS = 30
LSTM_SEQ_LEN = 28
