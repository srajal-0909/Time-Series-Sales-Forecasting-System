-- Normalized SuperStore-style retail schema for time-series sales analytics.

DROP TABLE IF EXISTS orders;
DROP TABLE IF EXISTS products;
DROP TABLE IF EXISTS stores;

CREATE TABLE stores (
    store_id INTEGER PRIMARY KEY,
    region   TEXT NOT NULL,
    state    TEXT NOT NULL,
    segment  TEXT NOT NULL
);

CREATE TABLE products (
    product_id   INTEGER PRIMARY KEY,
    category     TEXT NOT NULL,
    sub_category TEXT NOT NULL,
    unit_price   REAL NOT NULL CHECK (unit_price > 0)
);

CREATE TABLE orders (
    order_id   INTEGER PRIMARY KEY,
    order_date TEXT NOT NULL,
    store_id   INTEGER NOT NULL,
    product_id INTEGER NOT NULL,
    quantity   INTEGER NOT NULL CHECK (quantity > 0),
    discount   REAL NOT NULL CHECK (discount >= 0 AND discount <= 1),
    sales      REAL NOT NULL CHECK (sales >= 0),
    profit     REAL NOT NULL,
    FOREIGN KEY (store_id) REFERENCES stores (store_id),
    FOREIGN KEY (product_id) REFERENCES products (product_id)
);

CREATE INDEX idx_orders_date ON orders (order_date);
CREATE INDEX idx_orders_store ON orders (store_id);
CREATE INDEX idx_orders_product ON orders (product_id);
