-- Queries for a Databricks AI/BI dashboard on the Gold tables (schema: workspace.damo630_ecom).
-- Create a dashboard, add one dataset per query, then one visual per dataset.

-- 1. Category health over time (line: neg_share by month; bar: n_reviews)
SELECT review_month, n_reviews, active_customers, new_customers, ROUND(avg_rating, 2) AS avg_rating,
       ROUND(neg_share, 4) AS negative_share
FROM workspace.damo630_ecom.monthly_kpis
WHERE review_month >= '2015-01-01'
ORDER BY review_month;

-- 2. Product watchlist (table, sorted by excess unhappy reviews)
SELECT product_title, platform, recent_reviews, ROUND(unhappy_share, 3) AS unhappy_share,
       ROUND(excess_unhappy, 1) AS excess_unhappy, top_complaint_theme, alerts_12m
FROM workspace.damo630_ecom.product_watchlist
ORDER BY excess_unhappy DESC
LIMIT 50;

-- 3. Early-warning alerts (table / timeline)
SELECT week_start, product_title, platform, n_reviews, n_unhappy, ROUND(p0, 3) AS baseline_share,
       ROUND(unhappy_share, 3) AS unhappy_share, ROUND(z, 1) AS z_score
FROM workspace.damo630_ecom.stream_alerts
ORDER BY week_start DESC, z DESC;

-- 4. Retention segments (bar: customers by segment; counter: personalised share)
SELECT segment, COUNT(*) AS customers, ROUND(AVG(return_prob_12m), 3) AS avg_return_probability,
       ROUND(AVG(CASE WHEN offer_type = 'personalised' THEN 1 ELSE 0 END), 3) AS personalised_share
FROM workspace.damo630_ecom.retention_targets
GROUP BY segment
ORDER BY segment;

-- 5. Complaint themes among unhappy reviews, last 24 months (bar)
SELECT theme, SUM(mentions) AS unhappy_reviews_mentioning
FROM (
  SELECT stack(10,
    'Defective / stopped working', CAST(asp_defect AS INT), 'Controller drift / buttons', CAST(asp_controls AS INT),
    'Shipping / packaging', CAST(asp_shipping AS INT), 'Not as described / used / fake', CAST(asp_notasdesc AS INT),
    'Digital code / download', CAST(asp_digital AS INT), 'Compatibility / region', CAST(asp_compat AS INT),
    'Price / value', CAST(asp_value AS INT), 'Seller / returns / service', CAST(asp_service AS INT),
    'Gameplay / bugs / content', CAST(asp_gameplay AS INT), 'Battery / charging', CAST(asp_battery AS INT)
  ) AS (theme, mentions)
  FROM workspace.damo630_ecom.review_sentiment
  WHERE text_negative AND event_date >= date_sub((SELECT MAX(event_date) FROM workspace.damo630_ecom.review_sentiment), 730)
)
GROUP BY theme
ORDER BY unhappy_reviews_mentioning DESC;
