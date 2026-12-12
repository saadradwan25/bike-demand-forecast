-- Business questions answered in SQL (SQLite, table: hourly)
-- Loaded by src/bike_demand_forecast.py from the UCI hour.csv

-- Which hours carry the working-day demand?
-- Used to decide how many staff and bikes to place at rush hour.
WITH wd AS (
    SELECT hr, SUM(cnt) AS rides
    FROM hourly
    WHERE yr = 1 AND workingday = 1
    GROUP BY hr
)
SELECT hr,
       rides,
       ROUND(100.0 * rides / (SELECT SUM(rides) FROM wd), 2) AS pct_of_working_day_rides
FROM wd
ORDER BY rides DESC
LIMIT 6;

-- The same hour means different things on a working day and a weekend.
SELECT hr,
       ROUND(AVG(CASE WHEN workingday = 1 THEN cnt END), 1) AS avg_working_day,
       ROUND(AVG(CASE WHEN workingday = 0 THEN cnt END), 1) AS avg_weekend_or_holiday
FROM hourly
WHERE yr = 1
GROUP BY hr
ORDER BY hr;

-- Is the system growing, and does growth change the seasonal shape?
SELECT mnth,
       ROUND(AVG(CASE WHEN yr = 0 THEN cnt END), 1) AS avg_hourly_2011,
       ROUND(AVG(CASE WHEN yr = 1 THEN cnt END), 1) AS avg_hourly_2012,
       ROUND(100.0 * (AVG(CASE WHEN yr = 1 THEN cnt END)
                      / AVG(CASE WHEN yr = 0 THEN cnt END) - 1), 1) AS pct_change
FROM hourly
GROUP BY mnth
ORDER BY mnth;

-- How much demand is lost to bad weather, in real units?
SELECT weathersit,
       COUNT(*) AS hours,
       ROUND(AVG(cnt), 1) AS avg_cnt,
       ROUND(AVG(temp) * 47 - 8, 1) AS avg_temp_c,
       ROUND(AVG(hum) * 100, 1) AS avg_humidity_pct
FROM hourly
GROUP BY weathersit
ORDER BY weathersit;
