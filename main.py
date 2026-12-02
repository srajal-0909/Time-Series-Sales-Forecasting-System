import argparse

from src.config import DB_PATH, EDA_SQL
from src.db import run_sql_eda
from src.generate_data import build_sales_database
from src.train import run_training_and_forecast


def cmd_eda() -> None:
    for title, df in run_sql_eda(db_path=DB_PATH, sql_path=EDA_SQL):
        print(f"\n=== {title} ===")
        print(df.to_string(index=False))


def main() -> None:
    parser = argparse.ArgumentParser(description="Time-Series Sales Forecasting CLI")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("init-db", help="Generate SuperStore-style SQLite sales database.")
    sub.add_parser("eda", help="Run SQL exploratory sales queries.")
    sub.add_parser("train", help="Train Linear/RF/XGBoost + PyTorch LSTM and forecast 30 days.")
    sub.add_parser("run-all", help="Build DB, run EDA, train models, and forecast.")

    args = parser.parse_args()
    if args.command == "init-db":
        stats = build_sales_database()
        print(f"Built {stats['db_path']} ({stats['orders']} orders, {stats['days']} days).")
    elif args.command == "eda":
        cmd_eda()
    elif args.command == "train":
        run_training_and_forecast()
    elif args.command == "run-all":
        stats = build_sales_database()
        print(f"Built {stats['db_path']} ({stats['orders']} orders, {stats['days']} days).")
        cmd_eda()
        run_training_and_forecast()


if __name__ == "__main__":
    main()
