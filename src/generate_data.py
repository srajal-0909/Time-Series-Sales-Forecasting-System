import argparse

import numpy as np
import pandas as pd

from src.config import DB_PATH, RANDOM_STATE
from src.db import get_connection, init_schema

REGIONS = [
    ("West", "California", "Consumer"),
    ("West", "Washington", "Corporate"),
    ("East", "New York", "Consumer"),
    ("East", "Massachusetts", "Corporate"),
    ("Central", "Illinois", "Home Office"),
    ("Central", "Texas", "Consumer"),
    ("South", "Florida", "Home Office"),
    ("South", "Georgia", "Corporate"),
]

PRODUCTS = [
    ("Technology", "Laptops", 340.0),
    ("Technology", "Monitors", 210.0),
    ("Technology", "Accessories", 65.0),
    ("Furniture", "Chairs", 190.0),
    ("Furniture", "Desks", 260.0),
    ("Furniture", "Bookcases", 145.0),
    ("Office Supplies", "Paper & Binders", 34.0),
    ("Office Supplies", "Storage", 72.0),
    ("Office Supplies", "Labels & Envelopes", 26.0),
]


def build_sales_database(
    db_path=DB_PATH,
    start_date: str = "2022-01-01",
    end_date: str = "2024-12-31",
    seed: int = RANDOM_STATE,
) -> dict:
    """Populate SQLite with 3 years of SuperStore-style retail orders."""
    rng = np.random.default_rng(seed)
    dates = pd.date_range(start=start_date, end=end_date, freq="D")

    stores_df = pd.DataFrame(
        [
            {"store_id": i + 1, "region": r, "state": st, "segment": seg}
            for i, (r, st, seg) in enumerate(REGIONS)
        ]
    )
    products_df = pd.DataFrame(
        [
            {"product_id": i + 1, "category": cat, "sub_category": sub, "unit_price": price}
            for i, (cat, sub, price) in enumerate(PRODUCTS)
        ]
    )

    store_ids = stores_df["store_id"].to_numpy()
    prod_ids = products_df["product_id"].to_numpy()
    prod_prices = products_df["unit_price"].to_numpy()
    prod_cats = products_df["category"].to_numpy()

    order_rows: list[tuple] = []
    order_id = 1
    ar_state = 0.0

    for day_idx, dt in enumerate(dates):
        # Smooth upward trend + weekly rhythm + annual cycle + Q4 holiday boost + AR(1) momentum
        trend = 1.0 + 0.14 * (day_idx / len(dates))
        dow = dt.dayofweek
        dow_mult = [0.92, 0.96, 1.00, 1.05, 1.18, 1.24, 1.08][dow]
        doy = dt.dayofyear
        annual = 1.0 + 0.15 * np.sin(2.0 * np.pi * (doy - 230) / 365.25)
        q4_boost = 1.28 if dt.month in (11, 12) else (0.88 if dt.month == 1 else 1.0)
        ar_state = 0.72 * ar_state + float(rng.normal(0.0, 0.045))

        expected_orders = 45.0 * trend * dow_mult * annual * q4_boost * np.exp(ar_state)
        n_orders = max(10, int(rng.poisson(lam=expected_orders)))

        s_choices = rng.choice(store_ids, size=n_orders)
        p_indices = rng.choice(len(prod_ids), size=n_orders, p=[0.08, 0.10, 0.16, 0.10, 0.07, 0.08, 0.20, 0.11, 0.10])
        qtys = rng.integers(1, 6, size=n_orders)
        discounts = np.where(
            rng.random(n_orders) < (0.35 if dt.month in (11, 12) else 0.22),
            rng.choice([0.05, 0.10, 0.15, 0.20], size=n_orders),
            0.0,
        )

        date_str = dt.strftime("%Y-%m-%d")
        for j in range(n_orders):
            p_idx = int(p_indices[j])
            base_price = float(prod_prices[p_idx]) * float(rng.uniform(0.88, 1.15))
            disc = float(discounts[j])
            sales = round(base_price * int(qtys[j]) * (1.0 - disc), 2)
            base_margin = 0.24 if prod_cats[p_idx] == "Technology" else (0.16 if prod_cats[p_idx] == "Office Supplies" else 0.12)
            profit = round(sales * (base_margin - 0.65 * disc + float(rng.normal(0.0, 0.03))), 2)

            order_rows.append(
                (
                    order_id,
                    date_str,
                    int(s_choices[j]),
                    int(prod_ids[p_idx]),
                    int(qtys[j]),
                    disc,
                    sales,
                    profit,
                )
            )
            order_id += 1

    with get_connection(db_path) as conn:
        init_schema(conn)
        stores_df.to_sql("stores", conn, if_exists="append", index=False)
        products_df.to_sql("products", conn, if_exists="append", index=False)
        conn.executemany(
            "INSERT INTO orders (order_id, order_date, store_id, product_id, quantity, discount, sales, profit) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
            order_rows,
        )
        conn.commit()

    return {
        "db_path": str(db_path),
        "days": len(dates),
        "orders": len(order_rows),
        "start_date": start_date,
        "end_date": end_date,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Build SQLite sales database.")
    parser.add_argument("--seed", type=int, default=RANDOM_STATE)
    args = parser.parse_args()
    stats = build_sales_database(seed=args.seed)
    print(f"Built {stats['db_path']}: {stats['orders']} orders across {stats['days']} days.")


if __name__ == "__main__":
    main()
