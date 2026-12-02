-- Exploratory SQL queries for historical retail sales analysis.

-- 1. Sales and profit by product category
SELECT
    p.category,
    COUNT(*) AS line_items,
    SUM(o.quantity) AS units_sold,
    ROUND(SUM(o.sales), 2) AS total_sales,
    ROUND(SUM(o.profit), 2) AS total_profit,
    ROUND(100.0 * SUM(o.profit) / NULLIF(SUM(o.sales), 0), 2) AS profit_margin_pct
FROM orders o
JOIN products p ON o.product_id = p.product_id
GROUP BY p.category
ORDER BY total_sales DESC;

-- 2. Regional sales breakdown
SELECT
    s.region,
    COUNT(*) AS line_items,
    ROUND(SUM(o.sales), 2) AS total_sales,
    ROUND(AVG(o.sales), 2) AS avg_order_line_sales,
    ROUND(AVG(o.discount) * 100.0, 2) AS avg_discount_pct
FROM orders o
JOIN stores s ON o.store_id = s.store_id
GROUP BY s.region
ORDER BY total_sales DESC;

-- 3. Monthly revenue summary
SELECT
    substr(order_date, 1, 7) AS year_month,
    COUNT(*) AS line_items,
    ROUND(SUM(sales), 2) AS monthly_sales,
    ROUND(SUM(profit), 2) AS monthly_profit
FROM orders
GROUP BY year_month
ORDER BY year_month ASC;

-- 4. Day-of-week sales pattern (0=Sunday .. 6=Saturday)
SELECT
    CAST(strftime('%w', order_date) AS INTEGER) AS day_of_week,
    COUNT(*) AS line_items,
    ROUND(SUM(sales) / COUNT(DISTINCT order_date), 2) AS avg_daily_sales
FROM orders
GROUP BY day_of_week
ORDER BY day_of_week;
