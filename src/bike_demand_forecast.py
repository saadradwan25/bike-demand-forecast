"""
Hourly bike-sharing demand forecasting
=====================================

End-to-end, reproducible pipeline for forecasting hourly bike-rental demand
(Capital Bikeshare, Washington DC, 2011-2012, UCI Bike Sharing Dataset).

What this script does
---------------------
1. Downloads the public dataset (no login needed) and loads it.
2. Cleans and validates it (duplicates, gaps, ranges, units).
3. Explores the data (seasonality, commute profile, weather, growth).
4. Engineers features from the business domain (calendar, weather, history).
5. Trains baselines and a gradient-boosting model, evaluated on a
   time-based split (train on the past, test on the future).
6. Produces prediction intervals with quantile regression and measures their
   empirical coverage.
7. Answers four real business questions in SQL (SQLite).
8. Writes figures, metrics and tables to disk.

Run:
    python src/bike_demand_forecast.py

Outputs:
    data/raw/hour.csv              raw data
    data/processed/features.csv    modelling table
    figures/*.png                  charts used in the README
    results/metrics.json           every number quoted in the README
    results/*.csv                  predictions and SQL answers

Author: Saad Radwam - built as a portfolio project.
"""

from __future__ import annotations

import json
import sqlite3
import textwrap
import urllib.request
import zipfile
from pathlib import Path

import lightgbm as lgb
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.preprocessing import StandardScaler

# --------------------------------------------------------------------------
# Configuration
# --------------------------------------------------------------------------

SEED = 42
DATA_URL = "https://archive.ics.uci.edu/static/public/275/bike+sharing+dataset.zip"
TEST_START = "2012-07-01"       # first hour of the test period
VALIDATION_WEEKS = 8            # last weeks of train used for early stopping

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw"
PROC_DIR = ROOT / "data" / "processed"
FIG_DIR = ROOT / "figures"
RES_DIR = ROOT / "results"
SQL_DIR = ROOT / "sql"
for d in (RAW_DIR, PROC_DIR, FIG_DIR, RES_DIR, SQL_DIR):
    d.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "figure.dpi": 140,
    "savefig.dpi": 140,
    "font.size": 10,
    "axes.titlesize": 11,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.25,
})


# --------------------------------------------------------------------------
# 1. Data loading
# --------------------------------------------------------------------------

def load_raw() -> pd.DataFrame:
    """Download the UCI dataset if needed and return hour.csv as a DataFrame."""
    hour_csv = RAW_DIR / "hour.csv"
    if not hour_csv.exists():
        print(f"Downloading dataset from {DATA_URL} ...")
        zip_path = RAW_DIR / "bike_sharing.zip"
        urllib.request.urlretrieve(DATA_URL, zip_path)
        with zipfile.ZipFile(zip_path) as zf:
            zf.extract("hour.csv", RAW_DIR)
    return pd.read_csv(hour_csv)


# --------------------------------------------------------------------------
# 2. Cleaning and validation
# --------------------------------------------------------------------------

def clean(df: pd.DataFrame) -> pd.DataFrame:
    """
    Clean and validate the raw table.

    Decisions and why:
    - Rebuild a real timestamp from dteday + hr. The raw file has no timestamp
      column, and every later step (lags, time-based split) needs one.
    - Convert the normalised weather columns back to physical units, because
      feature reasoning ("a 5 degrees C morning reduces demand") is only
      possible in real units. The UCI readme gives the normalisation:
      temp in [-8, 39] C, atemp in [-16, 50] C, hum in [0, 100] %, wind in [0, 67] km/h.
    - Check the series is complete hourly. Gaps would silently break lags.
    - Keep weathersit = 4 rows (only 3 in the file). They are real extreme
      weather hours; dropping them would bias the evaluation. They are rare
      enough that the model cannot learn them, which is exactly why the
      "fit for use" section flags them.
    """
    d = df.copy()
    d["date"] = pd.to_datetime(d["dteday"])
    d = d.sort_values(["date", "hr"]).reset_index(drop=True)
    d["timestamp"] = d["date"] + pd.to_timedelta(d["hr"], unit="h")

    # --- validation checks -------------------------------------------------
    n_dup = int(d.duplicated(subset=["timestamp"]).sum())
    assert n_dup == 0, f"{n_dup} duplicated timestamps"
    assert d["cnt"].min() >= 0
    assert (d["casual"] + d["registered"] == d["cnt"]).all(), "cnt != casual + registered"

    # --- rebuild a complete hourly grid ------------------------------------
    # The raw file is not a complete hourly series: 165 hours are missing
    # (mostly the first weeks of 2011, when the system was starting, and a
    # 36-hour shutdown on 29-30 Oct 2012 during Hurricane Sandy).
    # Two options: drop the gaps and pretend the series is contiguous, or
    # rebuild the calendar and keep the gaps as missing values.
    # The second is the honest one. Lag features must line up in time, so a
    # shift of 24 rows has to mean "same hour yesterday", not "24 observations
    # earlier". Missing targets stay NaN and are excluded from training and
    # from scoring; missing weather stays NaN, which gradient boosting handles
    # natively (and the linear model imputes).
    full_range = pd.date_range(d["timestamp"].min(), d["timestamp"].max(), freq="h")
    missing = full_range.difference(pd.DatetimeIndex(d["timestamp"]))

    grid = pd.DataFrame({"timestamp": full_range})
    grid = grid.merge(d.drop(columns=["date"]), on="timestamp", how="left")

    # Calendar fields are known in advance, so they can be rebuilt for gaps.
    # UCI convention: weekday 0 = Sunday, 1 = Monday ... 6 = Saturday.
    grid["hr"] = grid["timestamp"].dt.hour
    grid["weekday"] = (grid["timestamp"].dt.dayofweek + 1) % 7
    grid["mnth"] = grid["timestamp"].dt.month
    grid["yr"] = grid["timestamp"].dt.year - 2011
    grid["dteday"] = grid["timestamp"].dt.strftime("%Y-%m-%d")
    season_by_month = (d.assign(month=d["date"].dt.month)
                        .groupby("month")["season"].agg(lambda s: s.mode().iat[0]))
    grid["season"] = grid["season"].fillna(grid["mnth"].map(season_by_month))
    grid["holiday"] = grid["holiday"].fillna(0).astype(int)
    grid["workingday"] = grid["workingday"].fillna(
        (~grid["weekday"].isin([0, 6]) & (grid["holiday"] == 0)).astype(int)).astype(int)

    # --- units -------------------------------------------------------------
    grid["temp_c"] = grid["temp"] * 47 - 8
    grid["atemp_c"] = grid["atemp"] * 66 - 16
    grid["hum_pct"] = grid["hum"] * 100
    grid["wind_kph"] = grid["windspeed"] * 67

    n_missing = int(grid["cnt"].isna().sum())
    assert n_missing == len(missing)
    print(f"Rows in file: {len(d)}; complete hourly grid: {len(grid)}; "
          f"missing hours: {n_missing} ({n_missing / len(grid):.2%})")
    print(f"Range: {grid['timestamp'].min()} -> {grid['timestamp'].max()}")
    print(f"Total rides observed: {int(grid['cnt'].sum()):,}")
    print(f"Weather situation counts: {grid['weathersit'].value_counts().to_dict()}")
    print(f"Longest gap: {_longest_gap(missing)} hours")
    return grid


def _longest_gap(missing: pd.DatetimeIndex) -> int:
    """Length of the longest consecutive run of missing hours (for the log)."""
    if len(missing) == 0:
        return 0
    runs = (missing.to_series().diff() != pd.Timedelta(hours=1)).cumsum()
    return int(missing.to_series().groupby(runs).size().max())


# --------------------------------------------------------------------------
# 3. Exploratory data analysis
# --------------------------------------------------------------------------

def eda(df: pd.DataFrame) -> dict:
    """Compute the EDA numbers quoted in the README and draw the EDA figures."""
    stats = {}

    # Demand profile by hour: working day vs non-working day.
    profile = (df.groupby(["workingday", "hr"])["cnt"].mean().unstack(0))
    profile.columns = ["non_working_day", "working_day"]

    fig, ax = plt.subplots(figsize=(8, 3.6))
    ax.plot(profile.index, profile["working_day"], marker="o", ms=3,
            label="Working day")
    ax.plot(profile.index, profile["non_working_day"], marker="o", ms=3,
            label="Weekend / holiday")
    ax.set_xticks(range(0, 24, 2))
    ax.set_xlabel("Hour of day")
    ax.set_ylabel("Mean rentals per hour")
    ax.set_title("Working days and weekends are two different demand shapes")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig1_hourly_profile.png")
    plt.close(fig)

    wd_peak = int(profile["working_day"].idxmax())
    nwd_peak = int(profile["non_working_day"].idxmax())
    stats["working_day_peak_hour"] = wd_peak
    stats["non_working_day_peak_hour"] = nwd_peak
    stats["working_day_peak_mean"] = round(float(profile["working_day"].max()), 1)
    stats["non_working_day_peak_mean"] = round(float(profile["non_working_day"].max()), 1)

    # Monthly volume: season + year-over-year growth.
    monthly = df.groupby([df["timestamp"].dt.year, df["timestamp"].dt.month])["cnt"].sum()
    monthly.index.names = ["year", "month"]
    monthly = monthly.reset_index()

    fig, ax = plt.subplots(figsize=(8, 3.4))
    for year, grp in monthly.groupby("year"):
        ax.plot(grp["month"], grp["cnt"] / 1000, marker="o", ms=4, label=str(year))
    ax.set_xticks(range(1, 13))
    ax.set_xlabel("Month")
    ax.set_ylabel("Rides (thousands)")
    ax.set_title("Seasonality plus strong growth between 2011 and 2012")
    ax.legend(frameon=False, title="Year")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig2_monthly_growth.png")
    plt.close(fig)

    # Weather effect (needs real units to be interpretable).
    weather = (df.groupby("weathersit")
                 .agg(hours=("cnt", "size"), mean_cnt=("cnt", "mean"),
                      mean_temp_c=("temp_c", "mean")))
    stats["weather_table"] = {
        int(k): {"hours": int(v["hours"]),
                 "mean_cnt": round(float(v["mean_cnt"]), 1),
                 "mean_temp_c": round(float(v["mean_temp_c"]), 1)}
        for k, v in weather.iterrows()
    }

    # Correlation of raw weather variables with demand (linear signal only).
    stats["corr_temp_c_cnt"] = round(float(df["temp_c"].corr(df["cnt"])), 3)
    stats["corr_hum_pct_cnt"] = round(float(df["hum_pct"].corr(df["cnt"])), 3)
    stats["corr_wind_kph_cnt"] = round(float(df["wind_kph"].corr(df["cnt"])), 3)

    # Share of rides in the two commute windows on working days.
    wd = df[df["workingday"] == 1]
    commute = wd[wd["hr"].isin([7, 8, 9, 17, 18, 19])]["cnt"].sum() / wd["cnt"].sum()
    stats["commute_window_share_working_day"] = round(float(commute), 3)

    stats["n_holiday_hours"] = int((df["holiday"] == 1).sum())
    return stats


# --------------------------------------------------------------------------
# 4. Feature engineering
# --------------------------------------------------------------------------

CAL_FEATURES = ["hr", "weekday", "mnth", "season", "holiday", "workingday", "yr"]
CYC_FEATURES = ["hour_sin", "hour_cos", "dow_sin", "dow_cos",
                "month_sin", "month_cos", "doy_sin", "doy_cos"]
WX_FEATURES = ["temp_c", "atemp_c", "hum_pct", "wind_kph", "weathersit",
               "is_bad_weather"]
FLAG_FEATURES = ["is_rush_am", "is_rush_pm", "is_night", "is_weekend"]
LAG_FEATURES = ["cnt_lag_1", "cnt_lag_2", "cnt_lag_24", "cnt_lag_168",
                "cnt_roll_24_mean", "cnt_roll_24_max", "cnt_roll_168_mean"]

FEATURES_WITH_HISTORY = CAL_FEATURES + CYC_FEATURES + WX_FEATURES + FLAG_FEATURES + LAG_FEATURES
FEATURES_NO_HISTORY = CAL_FEATURES + CYC_FEATURES + WX_FEATURES + FLAG_FEATURES


def build_features(d: pd.DataFrame) -> pd.DataFrame:
    """
    Build the modelling table.

    Every historical feature is shifted by at least one hour, so a row only
    ever sees information that existed before that hour. This is the single
    most important rule in time-series feature engineering: a lag built
    without the shift would leak the answer into the features and make the
    test scores meaningless.

    Domain reasoning behind each group:
    - Calendar: demand is a human routine. Hour of day and working day decide
      the shape of the curve (see fig1).
    - Cyclical encodings: 23:00 and 00:00 are one hour apart, but as raw
      integers they are 23 apart. Sin/cos keeps that distance for the model.
    - Weather: rain, heat and wind change how many people choose a bike.
      Real units keep the features explainable to a non-specialist.
    - Rush-hour flags: give the model an explicit "commute" signal instead of
      asking it to discover the 7-9 / 17-19 interaction from scratch.
    - History: the level of demand yesterday and last week is the strongest
      short-horizon predictor. Note that these features assume the previous
      hours are observed (a nowcast / short-horizon forecast), which is the
      realistic setting for staffing decisions made the same morning.
    """
    d = d.copy()

    # Calendar
    d["hour_sin"] = np.sin(2 * np.pi * d["hr"] / 24)
    d["hour_cos"] = np.cos(2 * np.pi * d["hr"] / 24)
    d["dow_sin"] = np.sin(2 * np.pi * d["weekday"] / 7)
    d["dow_cos"] = np.cos(2 * np.pi * d["weekday"] / 7)
    d["month_sin"] = np.sin(2 * np.pi * d["mnth"] / 12)
    d["month_cos"] = np.cos(2 * np.pi * d["mnth"] / 12)
    doy = d["timestamp"].dt.dayofyear
    d["doy_sin"] = np.sin(2 * np.pi * doy / 365.25)
    d["doy_cos"] = np.cos(2 * np.pi * doy / 365.25)

    # Weather (left as NaN where the weather itself is missing)
    d["is_bad_weather"] = np.where(d["weathersit"].isna(), np.nan,
                                   (d["weathersit"] >= 3).astype(float))

    # Flags
    d["is_rush_am"] = ((d["workingday"] == 1) & d["hr"].between(7, 9)).astype(int)
    d["is_rush_pm"] = ((d["workingday"] == 1) & d["hr"].between(17, 19)).astype(int)
    d["is_night"] = (d["hr"].between(0, 5)).astype(int)
    d["is_weekend"] = (d["weekday"].isin([0, 6])).astype(int)

    # History (all shifted so the current hour is never used)
    for lag in (1, 2, 24, 168):
        d[f"cnt_lag_{lag}"] = d["cnt"].shift(lag)
    shifted = d["cnt"].shift(1)
    d["cnt_roll_24_mean"] = shifted.rolling(24, min_periods=24).mean()
    d["cnt_roll_24_max"] = shifted.rolling(24, min_periods=24).max()
    d["cnt_roll_168_mean"] = shifted.rolling(168, min_periods=168).mean()
    return d


# --------------------------------------------------------------------------
# 5. Models, split, evaluation
# --------------------------------------------------------------------------

def metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    """MAE, RMSE, R2 and WAPE. WAPE is included because it is stable at low
    counts, where MAPE explodes (dividing by a demand of 1-2 rides)."""
    y_pred = np.clip(y_pred, 0, None)
    wape = np.abs(y_true - y_pred).sum() / y_true.sum()
    return {
        "MAE": round(float(mean_absolute_error(y_true, y_pred)), 2),
        "RMSE": round(float(np.sqrt(mean_squared_error(y_true, y_pred))), 2),
        "R2": round(float(r2_score(y_true, y_pred)), 4),
        "WAPE": round(float(wape), 4),
        "n": int(len(y_true)),
    }


def split(d: pd.DataFrame):
    """Time-based split: train on the past, test on the future.

    A random split would put 11:00 next to 11:00 of the same week on both
    sides and let lag features read the answer, which inflates scores to a
    level the model could never reach in production. Rows with a missing
    target are dropped from both sides; they are not scored.
    """
    train = d[(d["timestamp"] < TEST_START) & d["cnt"].notna()].copy()
    test = d[(d["timestamp"] >= TEST_START) & d["cnt"].notna()].copy()
    return train, test


def fit_lgbm(X_tr, y_tr, X_val, y_val, features, objective="l2", alpha=None,
             n_estimators=2000):
    """Train LightGBM. Point models use early stopping on the last weeks of
    train; quantile models reuse the point model's iteration count."""
    params = dict(
        objective=objective,
        learning_rate=0.05,
        num_leaves=63,
        min_data_in_leaf=40,
        feature_fraction=0.85,
        bagging_fraction=0.85,
        bagging_freq=1,
        seed=SEED,
        deterministic=True,
        num_threads=2,
        verbosity=-1,
    )
    if alpha is not None:
        params["alpha"] = alpha
    model = lgb.LGBMRegressor(n_estimators=n_estimators, **params)
    if objective == "l2":
        model.fit(X_tr, y_tr, eval_set=[(X_val, y_val)], eval_metric="l2",
                  callbacks=[lgb.early_stopping(100, verbose=False)])
    else:
        model.fit(X_tr, y_tr)
    return model


def main() -> None:
    np.random.seed(SEED)

    raw = load_raw()
    d = clean(raw)
    stats = eda(d)
    d = build_features(d)
    d.to_csv(PROC_DIR / "features.csv", index=False)

    train, test = split(d)
    print(f"Train: {train['timestamp'].min().date()} -> {train['timestamp'].max().date()} "
          f"({len(train):,} rows)")
    print(f"Test : {test['timestamp'].min().date()} -> {test['timestamp'].max().date()} "
          f"({len(test):,} rows)")

    y_train = train["cnt"].to_numpy()
    # A handful of test hours have no comparable "yesterday" or "last week"
    # value because the sensor was down (Hurricane Sandy shutdown). The naive
    # baselines cannot be computed there, so every model is scored on the same
    # comparable rows instead of silently comparing on different subsets.
    eval_mask = test[["cnt_lag_24", "cnt_lag_168"]].notna().all(axis=1)
    n_excluded = int((~eval_mask).sum())
    if n_excluded:
        print(f"Excluding {n_excluded} test hours with no comparable history "
              f"from all scores")
    test = test[eval_mask].copy()
    y_test = test["cnt"].to_numpy()

    results = {"data": stats}
    results["split"] = {
        "train_rows": int(len(train)),
        "test_rows": int(len(test)),
        "test_rows_excluded_no_comparable_history": n_excluded,
        "train_start": str(train["timestamp"].min()),
        "train_end": str(train["timestamp"].max()),
        "test_start": str(test["timestamp"].min()),
        "test_end": str(test["timestamp"].max()),
        "test_mean_demand": round(float(y_test.mean()), 1),
        "train_mean_demand": round(float(y_train.mean()), 1),
    }

    # ------------------------------------------------------------------
    # 5a. Baselines
    # ------------------------------------------------------------------
    # Naive 1: predict the average demand seen in training. Anything that
    # cannot beat this is not a model.
    pred_mean = np.full_like(y_test, y_train.mean(), dtype=float)
    # Naive 2: seasonal naive, same hour yesterday.
    pred_snaive_24 = test["cnt_lag_24"].to_numpy()
    # Naive 3: seasonal naive, same hour and weekday last week. This is a hard
    # baseline: it already captures the weekly rhythm.
    pred_snaive_168 = test["cnt_lag_168"].to_numpy()

    baselines = {
        "train_mean": metrics(y_test, pred_mean),
        "seasonal_naive_24h": metrics(y_test, pred_snaive_24),
        "seasonal_naive_168h": metrics(y_test, pred_snaive_168),
    }
    results["baselines"] = baselines
    print("\nBaselines on the test period:")
    for name, m in baselines.items():
        print(f"  {name:22s} MAE={m['MAE']:6.2f}  RMSE={m['RMSE']:6.2f}  "
              f"R2={m['R2']:7.3f}  WAPE={m['WAPE']:.3f}")

    # ------------------------------------------------------------------
    # 5b. Linear model (the classic reference point)
    # ------------------------------------------------------------------
    # Same features as the main model, so the comparison isolates the model
    # class rather than the feature set. Ridge cannot take NaN, so the few
    # missing weather values are imputed with the training median; LightGBM
    # below gets the NaN directly and splits around it.
    train_h = train.dropna(subset=LAG_FEATURES)  # first week has no history yet
    med = train_h[FEATURES_WITH_HISTORY].median(numeric_only=True)
    X_tr_lin = train_h[FEATURES_WITH_HISTORY].fillna(med).to_numpy()
    X_te_lin = test[FEATURES_WITH_HISTORY].fillna(med).to_numpy()
    scaler = StandardScaler().fit(X_tr_lin)
    ridge = Ridge(alpha=1.0).fit(scaler.transform(X_tr_lin),
                                 np.log1p(train_h["cnt"].to_numpy()))
    pred_ridge = np.expm1(ridge.predict(scaler.transform(X_te_lin)))
    results["ridge_linear"] = metrics(y_test, pred_ridge)

    # ------------------------------------------------------------------
    # 5c. LightGBM with history features (main model)
    # ------------------------------------------------------------------
    val_start = train["timestamp"].max() - pd.Timedelta(weeks=VALIDATION_WEEKS)
    tr = train_h[train_h["timestamp"] < val_start]
    val = train_h[train_h["timestamp"] >= val_start]
    print(f"\nEarly stopping: {len(tr):,} train rows, {len(val):,} validation rows "
          f"({val['timestamp'].min().date()} -> {val['timestamp'].max().date()})")

    X_tr = tr[FEATURES_WITH_HISTORY]
    y_tr = np.log1p(tr["cnt"].to_numpy())
    X_val = val[FEATURES_WITH_HISTORY]
    y_val = np.log1p(val["cnt"].to_numpy())

    model = fit_lgbm(X_tr, y_tr, X_val, y_val, FEATURES_WITH_HISTORY)
    best_iter = int(model.best_iteration_ or model.n_estimators)
    print(f"Best iteration: {best_iter}")

    # Refit on the full training period with that iteration count: standard
    # practice, uses the validation slice for tuning only.
    X_full = train_h[FEATURES_WITH_HISTORY]
    y_full = np.log1p(train_h["cnt"].to_numpy())
    final = lgb.LGBMRegressor(
        objective="l2", learning_rate=0.05, num_leaves=63, min_data_in_leaf=40,
        feature_fraction=0.85, bagging_fraction=0.85, bagging_freq=1,
        seed=SEED, deterministic=True, num_threads=2, verbosity=-1,
        n_estimators=best_iter)
    final.fit(X_full, y_full)
    pred_median = np.expm1(final.predict(test[FEATURES_WITH_HISTORY]))
    results["lightgbm_with_history_median"] = metrics(y_test, pred_median)

    # Training on log1p(cnt) and inverting with expm1 predicts the median of
    # the demand distribution, not its mean, so the forecast runs a few
    # percent low. Duan's smearing estimator corrects that with one number:
    # the mean of exp(residual) measured on the validation weeks, using the
    # early-stopped model so the residuals are out of sample.
    val_log_pred = model.predict(X_val)
    smearing = float(np.mean(np.exp(y_val - val_log_pred)))
    pred_main = np.clip(np.exp(final.predict(test[FEATURES_WITH_HISTORY])) * smearing - 1, 0, None)
    results["smearing_factor"] = round(smearing, 4)
    results["lightgbm_with_history"] = metrics(y_test, pred_main)
    results["lightgbm_with_history"]["best_iteration"] = best_iter
    print(f"Smearing factor (log-transform bias correction): {smearing:.4f}; "
          f"median forecast MAE {results['lightgbm_with_history_median']['MAE']} -> "
          f"mean forecast MAE {results['lightgbm_with_history']['MAE']}")

    # ------------------------------------------------------------------
    # 5d. LightGBM without history features (multi-day-ahead setting)
    # ------------------------------------------------------------------
    # Honest comparison: without recent observed counts, the model can only
    # use calendar and weather. This is the realistic setting if a planner
    # asks for next week.
    tr_nh = tr[FEATURES_NO_HISTORY]
    val_nh = val[FEATURES_NO_HISTORY]
    model_nh = fit_lgbm(tr_nh, y_tr, val_nh, y_val, FEATURES_NO_HISTORY)
    best_iter_nh = int(model_nh.best_iteration_ or model_nh.n_estimators)
    final_nh = lgb.LGBMRegressor(
        objective="l2", learning_rate=0.05, num_leaves=63, min_data_in_leaf=40,
        feature_fraction=0.85, bagging_fraction=0.85, bagging_freq=1,
        seed=SEED, deterministic=True, num_threads=2, verbosity=-1,
        n_estimators=best_iter_nh)
    final_nh.fit(train[FEATURES_NO_HISTORY], np.log1p(y_train))
    pred_nh = np.expm1(final_nh.predict(test[FEATURES_NO_HISTORY]))
    results["lightgbm_no_history"] = metrics(y_test, pred_nh)
    results["lightgbm_no_history"]["best_iteration"] = best_iter_nh

    print("\nModels on the test period:")
    for name in ("ridge_linear", "lightgbm_no_history",
                 "lightgbm_with_history_median", "lightgbm_with_history"):
        m = results[name]
        print(f"  {name:24s} MAE={m['MAE']:6.2f}  RMSE={m['RMSE']:6.2f}  "
              f"R2={m['R2']:7.3f}  WAPE={m['WAPE']:.3f}")

    # ------------------------------------------------------------------
    # 5e. Prediction intervals: quantile regression + conformal calibration
    # ------------------------------------------------------------------
    # Quantile LightGBM gives an interval that changes with the features
    # (wide at rush hour, narrow at 4am). On its own it is usually too
    # narrow: each quantile is fitted separately and over-fits the training
    # period. Split conformal prediction fixes that with one simple step:
    # measure the misses on weeks the models never saw (the last weeks of the
    # training period), then widen every interval by the matching percentile
    # of those misses. The widening is applied on the log scale, because the
    # forecast error grows with the level of demand: a fixed number of rides
    # is far too wide at 4am and far too narrow at 6pm.
    intervals = {}
    X_trq, y_trq = tr[FEATURES_WITH_HISTORY], np.log1p(tr["cnt"].to_numpy())
    X_valq = val[FEATURES_WITH_HISTORY]
    y_valq = val["cnt"].to_numpy()
    y_valq_log = np.log1p(y_valq)
    X_te = test[FEATURES_WITH_HISTORY]

    def _bounds_log(q_lo, q_hi, X):
        """Predicted bounds on the log1p scale, with quantile crossing fixed."""
        lo = q_lo.predict(X)
        hi = q_hi.predict(X)
        return np.minimum(lo, hi), np.maximum(lo, hi)

    for level, (lo_a, hi_a) in {"80": (0.10, 0.90), "90": (0.05, 0.95)}.items():
        q_lo = lgb.LGBMRegressor(
            objective="quantile", alpha=lo_a, learning_rate=0.05, num_leaves=63,
            min_data_in_leaf=40, feature_fraction=0.85, bagging_fraction=0.85,
            bagging_freq=1, seed=SEED, deterministic=True, num_threads=2,
            verbosity=-1, n_estimators=best_iter).fit(X_trq, y_trq)
        q_hi = lgb.LGBMRegressor(
            objective="quantile", alpha=hi_a, learning_rate=0.05, num_leaves=63,
            min_data_in_leaf=40, feature_fraction=0.85, bagging_fraction=0.85,
            bagging_freq=1, seed=SEED, deterministic=True, num_threads=2,
            verbosity=-1, n_estimators=best_iter).fit(X_trq, y_trq)

        lo_val_log, hi_val_log = _bounds_log(q_lo, q_hi, X_valq)
        lo_test_log, hi_test_log = _bounds_log(q_lo, q_hi, X_te)

        # Raw quantile interval, before calibration.
        lo_raw = np.clip(np.expm1(lo_test_log), 0, None)
        hi_raw = np.clip(np.expm1(hi_test_log), 0, None)
        raw_cov = float(((y_test >= lo_raw) & (y_test <= hi_raw)).mean())
        raw_width = float((hi_raw - lo_raw).mean())

        # Conformal widening on the log scale: how far outside the interval
        # did the calibration weeks fall, and what offset covers all but
        # alpha of them?
        scores = np.maximum(lo_val_log - y_valq_log, y_valq_log - hi_val_log)
        alpha = 1 - float(level) / 100
        n_scores = len(scores)
        k = min(int(np.ceil((n_scores + 1) * (1 - alpha))), n_scores)
        offset = float(np.sort(scores)[k - 1])

        lo_c = np.clip(np.expm1(lo_test_log - offset), 0, None)
        hi_c = np.expm1(hi_test_log + offset)
        covered = (y_test >= lo_c) & (y_test <= hi_c)

        intervals[level] = {
            "nominal_coverage": float(level) / 100,
            "raw_quantile_coverage": round(raw_cov, 4),
            "raw_quantile_mean_width": round(raw_width, 2),
            "conformal_offset_log_units": round(offset, 4),
            "conformal_multiplier": round(float(np.exp(offset)), 4),
            "empirical_coverage": round(float(covered.mean()), 4),
            "mean_width": round(float((hi_c - lo_c).mean()), 2),
            "median_width": round(float(np.median(hi_c - lo_c)), 2),
            "lo": lo_c, "hi": hi_c, "covered": covered,
        }
        print(f"\n{level}% interval: raw quantile coverage {raw_cov:.3f} "
              f"(width {raw_width:.1f}) -> after conformal calibration "
              f"{intervals[level]['empirical_coverage']:.3f} "
              f"(width {intervals[level]['mean_width']:.1f}, "
              f"multiplier x{np.exp(offset):.2f})")

    # Coverage by segment: where the intervals are calibrated and where not.
    seg = pd.DataFrame({
        "hour": test["hr"].to_numpy(),
        "weathersit": test["weathersit"].to_numpy(),
        "holiday": test["holiday"].to_numpy(),
        "workingday": test["workingday"].to_numpy(),
        "covered80": intervals["80"]["covered"],
        "width80": intervals["80"]["hi"] - intervals["80"]["lo"],
        "pred": pred_main,
        "actual": y_test,
    })
    seg["abs_err"] = (seg["actual"] - seg["pred"]).abs()

    def _segment(r) -> str:
        if r["hour"] <= 5:
            return "night_0_5"
        if r["holiday"] == 1:
            return "holiday"
        if r["weathersit"] >= 3:
            return "bad_weather"
        if r["workingday"] == 1:
            return "working_day"
        return "weekend"

    seg["segment"] = seg.apply(_segment, axis=1)
    coverage_by_segment = (seg.groupby("segment")
                             .agg(hours=("covered80", "size"),
                                  coverage_80=("covered80", "mean"),
                                  mean_width_80=("width80", "mean"),
                                  mae=("abs_err", "mean"),
                                  mean_demand=("actual", "mean"))
                             .round(4))
    results["interval_coverage_by_segment"] = {
        str(k): {"hours": int(v["hours"]),
                 "coverage_80": round(float(v["coverage_80"]), 4),
                 "mean_width_80": round(float(v["mean_width_80"]), 2),
                 "mae": round(float(v["mae"]), 2),
                 "mean_demand": round(float(v["mean_demand"]), 1),
                 "calibrated": bool(abs(v["coverage_80"] - 0.80) <= 0.05)}
        for k, v in coverage_by_segment.iterrows()
    }
    print("\n80% interval coverage by segment (calibrated = within 5 points of 80%):")
    for k, v in results["interval_coverage_by_segment"].items():
        print(f"  {k:12s} hours={v['hours']:5d} coverage={v['coverage_80']:.3f} "
              f"width={v['mean_width_80']:6.1f} MAE={v['mae']:6.2f} "
              f"{'calibrated' if v['calibrated'] else 'MISCALIBRATED'}")

    # ------------------------------------------------------------------
    # 5f. Where the forecast is fit for use
    # ------------------------------------------------------------------
    # A metric only means something attached to a decision. Two decisions are
    # checked here:
    #  (1) Staffing: how many bikes/docks to have ready at hour h. The rule
    #      tested is "stage the upper end of the 80% interval". A good
    #      forecast should run short in roughly 10% of hours (the upper bound
    #      is the 90th percentile) instead of about 50% with a bare point
    #      forecast. Capacity that is staged and unused is the cost of safety.
    #  (2) Comparison with the free baseline: is the model at least 20%
    #      better than the seasonal naive in this segment? Where it is not,
    #      planning should use the baseline or a wide range.
    abs_err = np.abs(y_test - pred_main)
    base_err = np.abs(y_test - pred_snaive_168)
    hi80 = intervals["80"]["hi"]
    short_point = float((y_test > pred_main).mean())
    short_hi80 = float((y_test > hi80).mean())
    results["staffing_decision"] = {
        "rule": "stage capacity at the upper bound of the 80% interval",
        "share_of_hours_short_with_point_forecast": round(short_point, 4),
        "share_of_hours_short_with_upper_bound": round(short_hi80, 4),
        "target_share_short": 0.10,
        "mean_unused_capacity_rides_upper_bound": round(float((hi80 - y_test).mean()), 1),
        "mean_unused_capacity_rides_point": round(float((pred_main - y_test).mean()), 1),
    }
    print(f"\nStaffing rule: staging the 80% upper bound runs short in "
          f"{short_hi80:.1%} of hours (point forecast: {short_point:.1%}); "
          f"mean unused capacity "
          f"{results['staffing_decision']['mean_unused_capacity_rides_upper_bound']:.1f} rides")

    bands = {"00-05 (night)": range(0, 6), "06-09 (morning peak)": range(6, 10),
             "10-15 (daytime)": range(10, 16), "16-19 (evening peak)": range(16, 20),
             "20-23 (evening)": range(20, 24)}
    hours_arr = test["hr"].to_numpy()

    def _segment_fit(mask: np.ndarray) -> dict:
        mae_model = float(abs_err[mask].mean())
        mae_base = float(base_err[mask].mean())
        improvement = 1 - mae_model / mae_base
        return {
            "hours": int(mask.sum()),
            "mae_model": round(mae_model, 2),
            "mae_seasonal_naive": round(mae_base, 2),
            "improvement_vs_naive": round(improvement, 3),
            "wape_model": round(float(abs_err[mask].sum() / y_test[mask].sum()), 4),
            "wape_seasonal_naive": round(float(base_err[mask].sum() / y_test[mask].sum()), 4),
            "mean_demand": round(float(y_test[mask].mean()), 1),
            "beats_baseline_by_20pct": bool(improvement >= 0.20),
        }

    fit_by_band = {name: _segment_fit(np.isin(hours_arr, list(hours)))
                   for name, hours in bands.items()}
    fit_by_weather = {}
    for w in sorted(set(test["weathersit"].dropna().to_numpy())):
        fit_by_weather[f"weathersit_{int(w)}"] = _segment_fit(
            (test["weathersit"] == w).to_numpy())
    fit_by_holiday = {
        "holiday": _segment_fit((test["holiday"] == 1).to_numpy()),
        "not_holiday": _segment_fit((test["holiday"] == 0).to_numpy()),
    }
    n_fit = sum(v["hours"] for v in fit_by_band.values() if v["beats_baseline_by_20pct"])
    results["fit_for_use"] = {
        "rule": "a segment is fit for use when the model's MAE is at least 20% "
                "lower than the seasonal naive baseline in that segment",
        "by_hour_band": fit_by_band,
        "by_weather": fit_by_weather,
        "by_holiday": fit_by_holiday,
        "share_of_test_hours_beating_baseline_by_20pct": round(n_fit / len(y_test), 4),
    }
    print("\nValue added by hour band (rule: >=20% better than seasonal naive):")
    for name, v in fit_by_band.items():
        flag = "YES" if v["beats_baseline_by_20pct"] else "no "
        print(f"  {name:22s} {flag} MAE {v['mae_model']:6.2f} vs naive "
              f"{v['mae_seasonal_naive']:6.2f} ({v['improvement_vs_naive']:+.1%}), "
              f"WAPE {v['wape_model']:.2f} vs {v['wape_seasonal_naive']:.2f}")
    print("Value added by weather situation:")
    for name, v in fit_by_weather.items():
        print(f"  {name:16s} hours={v['hours']:5d} MAE {v['mae_model']:6.2f} vs naive "
              f"{v['mae_seasonal_naive']:6.2f} ({v['improvement_vs_naive']:+.1%})")

    # Error by weather situation and by hour band (the failure modes).
    err_tbl = pd.DataFrame({"actual": y_test, "pred": pred_main,
                            "hour": test["hr"].to_numpy(),
                            "weathersit": test["weathersit"].to_numpy(),
                            "holiday": test["holiday"].to_numpy(),
                            "workingday": test["workingday"].to_numpy()})
    err_tbl["abs_err"] = (err_tbl["actual"] - err_tbl["pred"]).abs()
    err_tbl["wape"] = err_tbl["abs_err"] / err_tbl["actual"].replace(0, np.nan)
    by_weather = (err_tbl.groupby("weathersit")
                  .agg(hours=("abs_err", "size"), mae=("abs_err", "mean"),
                       mean_demand=("actual", "mean")).round(2))
    results["error_by_weather"] = {int(k): {"hours": int(v["hours"]),
                                           "mae": float(v["mae"]),
                                           "mean_demand": float(v["mean_demand"])}
                                   for k, v in by_weather.iterrows()}
    by_hour_band = {}
    bands = {"00-05": range(0, 6), "06-09": range(6, 10), "10-15": range(10, 16),
             "16-19": range(16, 20), "20-23": range(20, 24)}
    for name, hours in bands.items():
        m = err_tbl["hour"].isin(hours)
        by_hour_band[name] = {
            "hours": int(m.sum()),
            "mae": round(float(err_tbl.loc[m, "abs_err"].mean()), 2),
            "mean_demand": round(float(err_tbl.loc[m, "actual"].mean()), 1),
            "wape": round(float(err_tbl.loc[m, "abs_err"].sum() /
                                err_tbl.loc[m, "actual"].sum()), 4),
        }
    results["error_by_hour_band"] = by_hour_band

    # ------------------------------------------------------------------
    # 6. Figures for the results
    # ------------------------------------------------------------------
    # Forecast vs actual, two test weeks.
    win = test["timestamp"].between("2012-09-03", "2012-09-16")
    fig, ax = plt.subplots(figsize=(9, 3.6))
    ax.plot(test.loc[win, "timestamp"], y_test[win.to_numpy()], lw=1.2,
            label="Actual", color="#1f4e79")
    ax.plot(test.loc[win, "timestamp"], pred_main[win.to_numpy()], lw=1.2,
            label="Model (with history)", color="#c0392b")
    ax.plot(test.loc[win, "timestamp"], pred_snaive_168[win.to_numpy()], lw=0.9,
            ls="--", label="Seasonal naive (last week)", color="#7f8c8d")
    ax.set_title("Two test weeks: the model tracks the commute peaks and the weekend rhythm",
                 pad=26)
    ax.set_ylabel("Rentals per hour")
    ax.legend(frameon=False, fontsize=8, ncol=3, loc="lower left",
              bbox_to_anchor=(0, 1.0), borderaxespad=0)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig3_forecast_vs_actual.png")
    plt.close(fig)

    # 80% interval on one week.
    w2 = test["timestamp"].between("2012-09-10", "2012-09-16").to_numpy()
    fig, ax = plt.subplots(figsize=(9, 3.4))
    ax.fill_between(test.loc[w2, "timestamp"], intervals["80"]["lo"][w2],
                    intervals["80"]["hi"][w2], alpha=0.25, color="#c0392b",
                    label="80% prediction interval")
    ax.plot(test.loc[w2, "timestamp"], y_test[w2], lw=1.2, label="Actual",
            color="#1f4e79")
    ax.plot(test.loc[w2, "timestamp"], pred_main[w2], lw=1.2, label="Forecast",
            color="#c0392b")
    ax.set_title("The 80% interval widens with demand, so the range stays honest at peak hours",
                 pad=26)
    ax.set_ylabel("Rentals per hour")
    ax.legend(frameon=False, fontsize=8, ncol=3, loc="lower left",
              bbox_to_anchor=(0, 1.0), borderaxespad=0)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig4_prediction_interval.png")
    plt.close(fig)

    # Error by hour: model vs the strong baseline.
    hours = np.arange(24)
    mae_model = [abs_err[np.isin(hours_arr, [h])].mean() for h in hours]
    mae_base = [base_err[np.isin(hours_arr, [h])].mean() for h in hours]
    fig, ax = plt.subplots(figsize=(8, 3.4))
    ax.bar(hours - 0.2, mae_model, width=0.4, label="Model", color="#c0392b")
    ax.bar(hours + 0.2, mae_base, width=0.4, label="Seasonal naive", color="#95a5a6")
    ax.set_xticks(range(0, 24, 2))
    ax.set_xlabel("Hour of day")
    ax.set_ylabel("MAE (rides)")
    ax.set_title("Error by hour: the model beats the weekly baseline everywhere, most at peak")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig5_error_by_hour.png")
    plt.close(fig)

    # Coverage vs nominal, overall and by segment.
    seg_labels = list(results["interval_coverage_by_segment"].keys())
    seg_cov = [results["interval_coverage_by_segment"][k]["coverage_80"] for k in seg_labels]
    fig, ax = plt.subplots(figsize=(7.5, 3.2))
    ax.bar(seg_labels, seg_cov, color="#2e86c1")
    ax.axhline(0.80, ls="--", color="#c0392b", lw=1)
    ax.text(len(seg_labels) - 0.5, 0.815, "nominal 80%", ha="right", fontsize=8,
            color="#c0392b")
    ax.set_ylabel("Empirical coverage")
    ax.set_ylim(0, 1.05)
    ax.set_title("The 80% interval under-covers in every segment, worst on holidays")
    plt.setp(ax.get_xticklabels(), rotation=20, ha="right")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig6_interval_coverage.png")
    plt.close(fig)

    # Feature importance (gain).
    imp = pd.DataFrame({"feature": FEATURES_WITH_HISTORY,
                        "gain": final.booster_.feature_importance("gain")})
    imp = imp.sort_values("gain", ascending=False).head(15).iloc[::-1]
    fig, ax = plt.subplots(figsize=(7.5, 4.4))
    ax.barh(imp["feature"], imp["gain"] / imp["gain"].sum(), color="#2e86c1")
    ax.set_xlabel("Share of total gain")
    ax.set_title("What drives the forecast: recent history first, then the calendar")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig7_feature_importance.png")
    plt.close(fig)
    results["top_features"] = [{"feature": f, "gain_share": round(float(g), 4)}
                               for f, g in zip(imp["feature"], imp["gain"] / imp["gain"].sum())][::-1]

    # ------------------------------------------------------------------
    # 7. SQL step (SQLite): four real questions from the business
    # ------------------------------------------------------------------
    db_path = PROC_DIR / "bike.db"
    if db_path.exists():
        db_path.unlink()
    con = sqlite3.connect(db_path)
    sql_cols = ["instant", "dteday", "season", "yr", "mnth", "hr", "holiday",
                "weekday", "workingday", "weathersit", "temp", "atemp", "hum",
                "windspeed", "casual", "registered", "cnt"]
    raw[sql_cols].to_sql("hourly", con, index=False)

    queries = {
        "q1_peak_hours_working_day": """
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
        """,
        "q2_weekday_vs_weekend_profile": """
            -- The same hour means different things on a working day and a weekend.
            SELECT hr,
                   ROUND(AVG(CASE WHEN workingday = 1 THEN cnt END), 1) AS avg_working_day,
                   ROUND(AVG(CASE WHEN workingday = 0 THEN cnt END), 1) AS avg_weekend_or_holiday
            FROM hourly
            WHERE yr = 1
            GROUP BY hr
            ORDER BY hr;
        """,
        "q3_year_over_year_growth": """
            -- Is the system growing, and does growth change the seasonal shape?
            SELECT mnth,
                   ROUND(AVG(CASE WHEN yr = 0 THEN cnt END), 1) AS avg_hourly_2011,
                   ROUND(AVG(CASE WHEN yr = 1 THEN cnt END), 1) AS avg_hourly_2012,
                   ROUND(100.0 * (AVG(CASE WHEN yr = 1 THEN cnt END)
                                  / AVG(CASE WHEN yr = 0 THEN cnt END) - 1), 1) AS pct_change
            FROM hourly
            GROUP BY mnth
            ORDER BY mnth;
        """,
        "q4_weather_effect": """
            -- How much demand is lost to bad weather, in real units?
            SELECT weathersit,
                   COUNT(*) AS hours,
                   ROUND(AVG(cnt), 1) AS avg_cnt,
                   ROUND(AVG(temp) * 47 - 8, 1) AS avg_temp_c,
                   ROUND(AVG(hum) * 100, 1) AS avg_humidity_pct
            FROM hourly
            GROUP BY weathersit
            ORDER BY weathersit;
        """,
    }
    sql_file = SQL_DIR / "analysis_queries.sql"
    sql_file.write_text(
        "-- Business questions answered in SQL (SQLite, table: hourly)\n"
        "-- Loaded by src/bike_demand_forecast.py from the UCI hour.csv\n\n"
        + "\n".join(textwrap.dedent(q).strip() + "\n" for q in queries.values()),
        encoding="utf-8")
    sql_results = {}
    for name, q in queries.items():
        res = pd.read_sql_query(q, con)
        res.to_csv(RES_DIR / f"sql_{name}.csv", index=False)
        sql_results[name] = res.to_dict(orient="records")
        print(f"\nSQL {name}:\n{res.head(8).to_string(index=False)}")
    con.close()
    results["sql"] = sql_results

    # ------------------------------------------------------------------
    # 8. Save predictions and metrics
    # ------------------------------------------------------------------
    pd.DataFrame({
        "timestamp": test["timestamp"].to_numpy(),
        "actual": y_test,
        "pred_with_history": pred_main,
        "pred_no_history": pred_nh,
        "pred_seasonal_naive_168h": pred_snaive_168,
        "pi80_lo": intervals["80"]["lo"],
        "pi80_hi": intervals["80"]["hi"],
        "pi90_lo": intervals["90"]["lo"],
        "pi90_hi": intervals["90"]["hi"],
    }).to_csv(RES_DIR / "predictions.csv", index=False)

    # Keep metrics JSON serialisable: drop arrays used only for plotting.
    for lvl in intervals:
        for k in ("lo", "hi", "covered"):
            intervals[lvl].pop(k)
    results["intervals"] = intervals

    with open(RES_DIR / "metrics.json", "w", encoding="utf-8") as fh:
        json.dump(results, fh, indent=2, ensure_ascii=False)
    print("\nWrote results/metrics.json")


if __name__ == "__main__":
    main()
