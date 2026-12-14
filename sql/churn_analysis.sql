-- name: overview
SELECT COUNT(*) AS customers,
       ROUND(AVG(CHURNED) * 100, 1) AS churn_rate_pct,
       ROUND(SUM(CASE WHEN CHURNED = 1 THEN MonthlyCharges ELSE 0 END), 0) AS monthly_revenue_lost
FROM customers;

-- name: churn_by_contract
SELECT Contract,
       COUNT(*) AS customers,
       ROUND(AVG(CHURNED) * 100, 1) AS churn_rate_pct,
       ROUND(AVG(MonthlyCharges), 2) AS avg_monthly_charge
FROM customers
GROUP BY Contract
ORDER BY churn_rate_pct DESC;

-- name: churn_by_tenure
SELECT TENURE_BAND,
       COUNT(*) AS customers,
       ROUND(AVG(CHURNED) * 100, 1) AS churn_rate_pct
FROM customers
GROUP BY TENURE_BAND
ORDER BY MIN(tenure);

-- name: churn_by_internet_and_support
SELECT InternetService,
       HAS_SUPPORT_BUNDLE,
       COUNT(*) AS customers,
       ROUND(AVG(CHURNED) * 100, 1) AS churn_rate_pct
FROM customers
GROUP BY InternetService, HAS_SUPPORT_BUNDLE
ORDER BY InternetService, HAS_SUPPORT_BUNDLE;

-- name: churn_by_payment
SELECT PaymentMethod,
       COUNT(*) AS customers,
       ROUND(AVG(CHURNED) * 100, 1) AS churn_rate_pct
FROM customers
GROUP BY PaymentMethod
ORDER BY churn_rate_pct DESC;

-- name: riskiest_segments
-- Segments with 100+ customers, ranked by churn lift over the overall rate
WITH seg AS (
    SELECT Contract, InternetService, TENURE_BAND,
           COUNT(*) AS customers,
           AVG(CHURNED) AS churn_rate
    FROM customers
    GROUP BY Contract, InternetService, TENURE_BAND
    HAVING COUNT(*) >= 100
),
overall AS (SELECT AVG(CHURNED) AS r FROM customers)
SELECT Contract, InternetService, TENURE_BAND, customers,
       ROUND(churn_rate * 100, 1) AS churn_rate_pct,
       ROUND(churn_rate / overall.r, 2) AS lift,
       RANK() OVER (ORDER BY churn_rate DESC) AS risk_rank
FROM seg, overall
ORDER BY risk_rank
LIMIT 8;
