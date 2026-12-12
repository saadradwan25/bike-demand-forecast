# Hourly bike demand forecasting

Forecasting how many bikes will be rented in each hour of the next day, with
prediction intervals and an explicit statement of when the forecast is fit to
use and when it is not.

The data is the public UCI Bike Sharing dataset: hourly rentals from the
Capital Bikeshare system in Washington DC, 2011-01-01 to 2012-12-31, 17,379
records and 3,292,679 rides. No login, no scraping, one CSV.

**Headline result.** On the last six months of data (4,309 scored hours,
1 July to 31 December 2012), the model reaches **MAE 32.1 rides per hour,
RMSE 52.0, R² 0.944, WAPE 12.6%**. The strong free baseline, "same hour and
weekday last week", gets MAE 62.6 on the same hours. That is a **48.6% cut in
average error**. The 80% prediction interval covers 75.9% of hours overall and
66.7% on holidays, which is the honest limit of the method and is discussed
below.

![Forecast against actual](figures/fig3_forecast_vs_actual.png)

---

## 1. The problem

A bike-share operator has to decide, hour by hour, how many bikes to have
ready at each station and how many staff to schedule. Being short means empty
docks and lost rides. Being long means idle bikes and idle staff. A point
forecast alone does not answer that question, because the two errors do not
cost the same. The useful output is a range: "we expect 520 rides at 17:00,
and we are 80% sure it is between 430 and 610".

So the task is a supervised regression on hourly counts, plus a calibrated
uncertainty band, plus a rule for when the output should and should not be
used.

## 2. Data

| Item | Value |
|---|---|
| Source | UCI Machine Learning Repository, Bike Sharing Dataset (id 275) |
| URL | https://archive.ics.uci.edu/dataset/275/bike+sharing+dataset |
| Period | 2011-01-01 00:00 to 2012-12-31 23:00 |
| Records in file | 17,379 hourly rows |
| Total rides | 3,292,679 |
| Target | `cnt` (total rentals in the hour) |
| Features | calendar (hour, weekday, month, season, holiday, working day), weather (temperature, felt temperature, humidity, wind speed, weather situation) |

The script downloads the zip itself, so the repository has no data dependency.

### Data quality: what I actually found

Four things needed a decision, and each one is visible in the code:

1. **165 missing hours (0.94% of the period).** The file is not a contiguous
   hourly series. Most gaps are in the first weeks of 2011, when the system
   was starting up, and the longest gap is **36 consecutive hours on 29-30
   October 2012**, the Hurricane Sandy shutdown. I rebuilt a complete hourly
   grid instead of pretending the series is contiguous, because a lag of 24
   rows must mean "same hour yesterday", not "24 observations earlier".
   Missing targets are excluded from training and from scoring; missing
   weather stays as NaN, which gradient boosting handles natively and the
   linear model imputes.
2. **67 test hours have no comparable history** (their "yesterday" or "last
   week" value falls inside a gap). The naive baselines cannot be computed
   there, so every model is scored on the same 4,309 comparable hours. This
   is stated rather than hidden.
3. **`weathersit = 4` (heavy rain or snow) appears in only 3 hours in two
   years.** The model cannot learn a regime with three examples. It is kept
   in the data and flagged as a known failure mode.
4. **The weather columns are min-max normalised.** They are converted back to
   Celsius, percent and km/h, because feature reasoning only works in real
   units: "a 5 °C morning costs demand" is a sentence an operations team can
   act on, "temp = 0.24" is not.

## 3. What the data says

![Hourly profile](figures/fig1_hourly_profile.png)

- Working days have two peaks: **17:00 (525 rides on average)** and 08:00.
  Weekends and holidays have one broad afternoon hump, peaking at **13:00
  (373 rides)**. These are two different businesses sharing one fleet.
- **51.5%** of all working-day rides fall in the two commute windows
  (07:00-09:59 and 17:00-19:59).
- Weather matters, but less than the calendar: correlation with temperature
  is 0.41, with humidity -0.32, with wind speed only 0.09. Rain is the
  clearest signal: mean demand is 204.9 rides per hour in clear weather,
  175.2 in mist, and **111.6 in light rain or snow, a 46% drop**.

![Monthly growth](figures/fig2_monthly_growth.png)

- The system was growing fast. Monthly average hourly demand rose between
  **41% and 153%** from 2011 to 2012 (June +41%, March +153%). Any model
  trained on 2011 alone would badly under-forecast 2012, which is exactly
  what the "train mean" baseline shows below: R² of **-0.16** on the test
  period.

## 4. Method

### Split

Train: 2011-01-01 to 2012-06-30, **13,003 hours**.
Test: 2012-07-01 to 2012-12-31, **4,309 scored hours**.

The split is strictly by time, never random. A random split would put 11:00
and 12:00 of the same day on both sides of the split, and the lag features
would read the answer off the neighbouring row. The score would look great and
mean nothing. The test period also contains conditions the training period
does not: the second half of 2012 has different weather and a higher demand
level (mean 255.6 rides per hour in test versus 167.7 in train).

### Features, and the reasoning behind each group

| Group | Features | Why |
|---|---|---|
| Calendar | hour, weekday, month, season, holiday, working day | Demand is a human routine, and the routine is the strongest structure in the data (figure 1) |
| Cyclical | sin/cos of hour, weekday, month, day of year | 23:00 and 00:00 are one hour apart but 23 integers apart. The encoding keeps that distance |
| Weather | temperature, felt temperature, humidity, wind, weather situation, bad-weather flag | Rain and heat change how many people choose a bike (46% drop in rain) |
| Flags | morning rush, evening rush, night, weekend | Gives the model the commute interaction directly instead of asking it to discover 7-9 and 17-19 from raw integers |
| History | counts 1h, 2h, 24h and 168h ago, rolling 24h mean and max, rolling 168h mean | The level of demand yesterday and last week is the strongest short-horizon predictor |

**Every history feature is shifted by at least one hour.** A lag built without
the shift leaks the current hour into its own features and makes the test
score meaningless. This is the one rule that matters most in time-series
feature engineering, and it is enforced in one place in the code.

One honest consequence of using history: this is a **short-horizon forecast**.
It assumes the previous hours are observed, which is realistic for staffing
decisions made in the morning for the same day. To show the cost of losing
that assumption, the same model is also trained **without** any history
features, which is the setting for "forecast next week".

### Models, from dumb to strong

1. **Train mean**: predict the average of the training period. The floor.
2. **Seasonal naive 24h**: same hour yesterday.
3. **Seasonal naive 168h**: same hour and weekday last week. This is a hard
   baseline, because it already carries the weekly rhythm.
4. **Ridge regression** on the same features, so the comparison isolates the
   model class rather than the feature set.
5. **LightGBM without history**: calendar and weather only.
6. **LightGBM with history**: the main model. 63 leaves, learning rate 0.05,
   early stopping on the last 8 weeks of train (best iteration 140), then
   refit on the whole training period.

**Target transform.** The model is trained on `log1p(cnt)` because demand is
skewed and the errors that matter are relative. Inverting a log model with
`expm1` predicts the *median*, not the mean, so the forecast ran about 6% low.
I corrected it with **Duan's smearing estimator**, a single factor measured on
the validation weeks (out of sample): **1.06**. That took MAE from 34.08 to
32.13 and removed the bias (mean forecast minus actual went from -15.0 to
-0.5 rides).

**Metrics.** MAE (in rides, so it is explainable), RMSE (punishes large
misses), R², and **WAPE** (sum of absolute errors divided by total actual
demand). WAPE is included because MAPE explodes at night, where the true
count is 1 or 2 rides and any error looks like 100%.

## 5. Results

All numbers on the same 4,309 test hours:

| Model | MAE | RMSE | R² | WAPE |
|---|---|---|---|---|
| Train mean | 178.02 | 236.91 | -0.159 | 69.7% |
| Seasonal naive, same hour yesterday | 79.69 | 133.25 | 0.633 | 31.2% |
| Seasonal naive, same hour last week | 62.57 | 106.46 | 0.766 | 24.5% |
| Ridge, same features | 89.30 | 162.45 | 0.455 | 34.9% |
| LightGBM, calendar and weather only | 62.11 | 92.87 | 0.822 | 24.3% |
| LightGBM with history, median | 34.08 | 55.83 | 0.936 | 13.3% |
| **LightGBM with history, mean (final)** | **32.13** | **51.96** | **0.944** | **12.6%** |

Three things worth saying out loud:

- **Ridge is worse than the free baseline** (89.30 versus 62.57). A linear
  model on the same features cannot represent the interaction between hour
  and working day that the naive baseline gets for free. That is why the
  model class matters here, not just the features.
- **Without history, gradient boosting only just beats the naive baseline**
  (62.11 versus 62.57). All the accuracy comes from knowing the recent level
  of demand. This is the real cost of forecasting a week ahead.
- Feature importance agrees: `cnt_lag_1` (51% of total gain), `cnt_lag_168`
  (36%), then hour of day (4.6%).

![Error by hour](figures/fig5_error_by_hour.png)

![Feature importance](figures/fig7_feature_importance.png)

## 6. Uncertainty

Quantile LightGBM (10th and 90th percentiles for an 80% band, 5th and 95th
for a 90% band) gives an interval that changes with the features: narrow at
4am, wide at 6pm. On its own it is **too narrow**: raw coverage of the nominal
80% band was **67.8%**.

The fix is **split conformal prediction**: measure how far outside the
interval the model fell on weeks it never saw (the last weeks of the training
period), then widen every interval by that amount. The widening is applied on
the log scale, because a fixed number of rides is far too wide at 4am and far
too narrow at 6pm. The calibration factor is small (×1.04 for the 80% band),
and it does most of the work:

| Nominal | Raw quantile coverage | After conformal calibration | Mean width after |
|---|---|---|---|
| 80% | 67.8% (raw width 112.4) | **75.9%** | 132.3 rides |
| 90% | 79.8% (raw width 159.5) | **87.5%** | 188.8 rides |

![Prediction interval](figures/fig4_prediction_interval.png)

**Coverage by segment**, which is where the interesting failure shows up:

| Segment | Hours | 80% coverage | Mean width | MAE |
|---|---|---|---|---|
| Night, 00:00-05:59 | 1,065 | 77.6% | 26.8 | 8.07 |
| Weekend | 876 | 76.1% | 145.8 | 37.90 |
| Working day | 2,037 | 75.3% | 174.4 | 38.05 |
| Bad weather | 223 | 77.6% | 189.1 | 61.59 |
| **Holiday** | **108** | **66.7%** | 153.5 | 50.22 |

![Coverage by segment](figures/fig6_interval_coverage.png)

Two honest statements, rather than a claim that the intervals are calibrated:

1. The band is **2 to 5 points short of nominal** in the bulk. Conformal
   calibration guarantees coverage under exchangeability, and a time series
   is not exchangeable: the calibration window is May-June 2012, the test
   window is July-December 2012, with a different season and a higher demand
   level. A rolling recalibration (recalibrate on the last 8 weeks every
   month) is the obvious next step.
2. **Holidays are clearly worse** (66.7%). Only 142 holiday hours exist in the
   test period and the holiday calendar is not fully represented in training,
   so the model treats them like ordinary weekends. For holiday planning the
   90% band, or a holiday-specific offset, is the right input.

## 7. When the forecast is fit for use, and when it is not

A metric only means something attached to a decision. I tested one concrete
decision: **stage capacity at the upper bound of the 80% interval**.

| Staging rule | Hours running short | Mean unused capacity |
|---|---|---|
| Point forecast | 47.5% | -0.5 rides |
| Upper bound of the 80% interval | **17.0%** | 41.2 rides |
| Target (upper bound is the 90th percentile) | 10% | |

Using the interval instead of the point forecast cuts shortfall hours from
roughly one in two to one in six, at a cost of about 41 idle rides per hour.
That is a real trade the operations team can price. It is also 7 points above
the 10% target, so the band should be widened slightly before it is used as a
hard staffing rule.

**Where the model adds value over the free baseline** (MAE versus the "same
hour last week" baseline, on the test period):

| Segment | Model MAE | Baseline MAE | Improvement |
|---|---|---|---|
| 00:00-05:59 night | 8.07 | 12.77 | 36.8% |
| 06:00-09:59 morning peak | 33.03 | 69.49 | 52.5% |
| 10:00-15:59 daytime | 39.86 | 76.92 | 48.2% |
| 16:00-19:59 evening peak | 59.77 | 116.33 | 48.6% |
| 20:00-23:59 evening | 27.48 | 53.82 | 48.9% |
| Clear weather | 30.74 | 56.11 | 45.2% |
| Mist | 31.07 | 63.70 | 51.2% |
| Light rain or snow | 50.40 | 120.84 | 58.3% |
| Holidays | 40.44 | 147.67 | 72.6% |

So the point forecast is fit for use in every segment tested. The **interval**
is the part that is not uniformly fit for use.

**Where I would not trust it:**

- **Holidays.** The interval covers 66.7% instead of 80%, and the holiday
  calendar in the test period is thin. Widen the band, or fall back to a
  human plan.
- **Extreme weather.** `weathersit = 4` occurs in 3 hours out of 17,379. The
  model has no idea what to do with a snowstorm, and should not be asked.
- **Relative decisions at night.** Absolute error at 00:00-05:59 is tiny
  (8 rides), but WAPE there is 23.5% against 11-13% during the day. Do not
  use the night forecast for revenue or percentage targets.
- **Any hour whose recent history is missing.** The Hurricane Sandy shutdown
  is the case in the data: with no previous day, the forecast has no anchor.
- **A change of regime or scale.** Trees cannot extrapolate. Growth within the
  training range is carried by the lag features; a sudden doubling of the
  fleet, a fare change, or a new competitor would need a retrain, not a
  tweak.
- **Weather forecasts instead of observed weather.** The model is given the
  weather *at that hour*. In production the planner has a weather forecast,
  which is itself uncertain, so the real error would be higher than these
  numbers. This is the single most important caveat for deployment.

## 8. SQL

Four questions a planner would actually ask, answered in SQLite over the raw
table (`sql/analysis_queries.sql`, results in `results/sql_*.csv`):

1. **Which hours carry the working-day demand?** 17:00 is 11.38% of all
   working-day rides, 18:00 is 10.70%, 08:00 is 10.44%. Three hours carry a
   third of the volume. This is the staffing answer, and it comes straight out
   of a `GROUP BY`.
2. **Does the same hour mean the same thing every day?** 08:00 averages 366.5
   rides on a working day and 54.6 on a weekend, a factor of 6.7. Any single
   hourly average across all days is a meaningless number.
3. **How fast is the system growing?** Year over year, monthly average hourly
   demand rose 41.3% (June) to 152.9% (March).
4. **What does bad weather cost?** Mean demand falls from 204.9 rides per hour
   in clear weather to 111.6 in rain or snow, and the average temperature
   is only 2.5 °C lower (16.0 °C versus 13.5 °C), so the drop is driven by the rain
   and not by the cold.

## 9. Limitations

- One city, two years, and a system that was growing fast throughout. The
  model is not evidence about another city.
- One-step-ahead with observed history. Recursive multi-step forecasting
  (feeding predictions back in) was not tested, and it degrades.
- No exogenous events: station openings, closures, strikes, road works.
- Observed weather, not forecast weather (see above).
- Holiday intervals are miscalibrated (66.7% coverage for a nominal 80%).
- The 4,309 scored hours exclude 67 test hours with no comparable history.

## 10. How to run

```bash
pip install -r requirements.txt
python src/bike_demand_forecast.py
```

The script downloads the data if it is not there, then writes `figures/`,
`results/metrics.json`, `results/predictions.csv` and `results/sql_*.csv`.
It runs in about 10 seconds on a laptop, with a fixed seed, so the numbers
above reproduce exactly.

## 11. What I would do next

1. **Rolling recalibration** of the intervals, and a holiday-specific offset.
2. **Recursive multi-step evaluation**, so the "next week" claim is measured
   rather than argued.
3. **Weather forecast features** instead of observed weather, to get a real
   deployment estimate.
4. **Per-station modelling** with a hierarchical model, since the fleet
   decision is made per station, not per city.

## Repository layout

```
bike-demand-forecast/
├── README.md                       this file
├── README.pdf                      same content as a PDF
├── EXPLAINER_AR.pdf                one-page summary in Egyptian Arabic
├── requirements.txt
├── src/
│   └── bike_demand_forecast.py     the whole pipeline, one runnable file
├── sql/
│   └── analysis_queries.sql        the four business questions
├── figures/                        every chart in this README, generated by the script
├── results/
│   ├── metrics.json                every number quoted here
│   ├── predictions.csv             test-period forecast with intervals
│   └── sql_*.csv                   SQL answers
└── data/
    ├── raw/                        downloaded source file
    └── processed/                  modelling table and SQLite database
```
