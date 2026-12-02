-- Aggregates order line items into a daily time series with causal SQL window baselines.

WITH daily_agg AS (
    SELECT
        order_date,
        ROUND(SUM(sales), 2) AS total_sales,
        COUNT(*) AS order_count,
        SUM(quantity) AS units_sold,
        ROUND(AVG(discount), 4) AS avg_discount,
        ROUND(SUM(profit), 2) AS total_profit
    FROM orders
    GROUP BY order_date
)
SELECT
    order_date,
    total_sales,
    order_count,
    units_sold,
    avg_discount,
    total_profit,
    LAG(total_sales, 1) OVER (ORDER BY order_date) AS sql_lag_1d,
    LAG(total_sales, 7) OVER (ORDER BY order_date) AS sql_lag_7d,
    ROUND(
        AVG(total_sales) OVER (
            ORDER BY order_date
            ROWS BETWEEN 7 PRECEDING AND 1 PRECEDING
        ),
        2
    ) AS sql_rolling_7d_avg
FROM daily_agg
ORDER BY order_date ASC;
