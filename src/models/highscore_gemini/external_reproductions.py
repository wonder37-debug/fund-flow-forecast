"""Route B4: Strictly causal reproductions of external Tianchi high-score solutions.

Every function strictly masks/slices `daily_df` to `<= cutoff` before fitting any
parameter, factor, decomposition, or residual adjustment.

Sources reproduced:
1. ChuanyuXue `03.时间序列规则.ipynb` (Debiased Multiplicative Periodic Factor)
2. BruceQD (`tianchi.aliyun.com/notebook/38018`) / AndyWDH (Weekly-Normalized Median Weekday Factor)
3. Roge-hyj `phase3_statistical_baseline_tutorial_en.ipynb` (Lag/Roll base x EB-smoothed dow/day ratios;
   explicitly excludes the manual September leaderboard-probing overrides in `STRATEGY_153.md`)
4. Top-4 2015 Defense PPT (`inspired reconstruction`: 2-stage iterative STL freq=7 -> 31d->30d align ->
   freq=30 + holiday residual scrubbing + re-STL + multiplicative recomposition)
5. kfeng123/romantic `ROCK.R` (STL freq=7 robust + deseasonalized OLS + consume/transfer STL split)
6. peizhe/Pur_Red_forecast `PRF5.r` (log-space Holt-Winters) & `example code for ODPS.R` (SARIMAX/ARIMAX)
"""
from __future__ import annotations

import warnings
from typing import Sequence

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from statsmodels.tsa.holtwinters import ExponentialSmoothing
from statsmodels.tsa.seasonal import STL
from statsmodels.tsa.statespace.sarimax import SARIMAX

from src.models.chuanyu_reconstructed import HOLIDAY_SPANS_2014, MAKEUP_WORKDAYS_2014, P_COL, R_COL

ALL_HOLIDAY_SPANS: list[tuple[str, str]] = [
    ("2013-09-19", "2013-09-21"),
    ("2013-10-01", "2013-10-07"),
    ("2014-01-01", "2014-01-01"),
    ("2014-01-31", "2014-02-06"),
    *HOLIDAY_SPANS_2014,
]
ALL_MAKEUP_WORKDAYS: set[pd.Timestamp] = {
    pd.Timestamp(d)
    for d in [
        "2013-09-22", "2013-09-29", "2013-10-12",
        "2014-01-26", "2014-02-08",
        *MAKEUP_WORKDAYS_2014,
    ]
}


def _holiday_set() -> set[pd.Timestamp]:
    hol: set[pd.Timestamp] = set()
    for a, b in ALL_HOLIDAY_SPANS:
        hol.update(pd.date_range(a, b))
    return hol


def _slice_history(
    daily_df: pd.DataFrame,
    *,
    cutoff: str | pd.Timestamp,
    train_start: str | pd.Timestamp,
) -> pd.DataFrame:
    df = daily_df.copy()
    df.index = pd.to_datetime(df.index)
    df = df.sort_index()
    return df.loc[pd.Timestamp(train_start) : pd.Timestamp(cutoff)].copy()


def predict_chuanyu_periodic_factor(
    daily_df: pd.DataFrame,
    *,
    cutoff: str | pd.Timestamp,
    pred_dates: Sequence[pd.Timestamp] | pd.DatetimeIndex,
    train_start: str = "2014-03-01",
    use_median: bool = False,
) -> pd.DataFrame:
    """ChuanyuXue `03.时间序列规则.ipynb` Debiased Multiplicative Periodic Factor.

    Computes weekday factor `w_k = agg(y | dow=k) / agg(y)`, then de-biases each
    day-of-month `d` by dividing its raw mean by the average weekday factor of the
    historical dates that fell on day `d`. Prediction = `day_base[d] * w[dow]`.
    """
    hist = _slice_history(daily_df, cutoff=cutoff, train_start=train_start)
    pred_idx = pd.DatetimeIndex(pred_dates)
    hist["dow"] = hist.index.dayofweek
    hist["day"] = hist.index.day
    n_months = max(hist.index.to_period("M").nunique(), 1)

    out = pd.DataFrame(index=pred_idx)
    agg_fn = "median" if use_median else "mean"
    for col in (P_COL, R_COL):
        overall = float(getattr(hist[col], agg_fn)())
        w_factor = getattr(hist.groupby("dow")[col], agg_fn)() / overall

        # Expected weekday factor weight on each day-of-month across observed months
        counts = hist.groupby(["day", "dow"]).size().rename("n").reset_index()
        counts["wf"] = counts["dow"].map(w_factor)
        day_weight = (counts["n"] * counts["wf"]).groupby(counts["day"]).sum() / n_months
        day_raw = getattr(hist.groupby("day")[col], agg_fn)()
        day_base = (day_raw / day_weight.reindex(day_raw.index).replace(0, np.nan)).fillna(overall)

        preds = []
        for dt in pred_idx:
            db = float(day_base.get(dt.day, overall))
            wf = float(w_factor.get(dt.dayofweek, 1.0))
            preds.append(max(db * wf, 1.0))
        out[col] = preds
    return out


def predict_bruce_median_pf(
    daily_df: pd.DataFrame,
    *,
    cutoff: str | pd.Timestamp,
    pred_dates: Sequence[pd.Timestamp] | pd.DatetimeIndex,
    train_start: str = "2013-07-01",
    level_weeks: int = 4,
) -> pd.DataFrame:
    """BruceQD (`tianchi.aliyun.com/notebook/38018`) weekly-normalized median weekday factor.

    Divides each day by its ISO-week mean, takes the median ratio per weekday across
    history, and multiplies by the recent level anchor (last `level_weeks` mean).
    """
    hist = _slice_history(daily_df, cutoff=cutoff, train_start=train_start)
    pred_idx = pd.DatetimeIndex(pred_dates)
    iso = hist.index.isocalendar()
    hist["yw"] = iso.year.astype(str) + "-" + iso.week.astype(str).str.zfill(2)
    hist["dow"] = hist.index.dayofweek

    out = pd.DataFrame(index=pred_idx)
    for col in (P_COL, R_COL):
        week_mean = hist.groupby("yw")[col].transform("mean")
        ratio = hist[col] / week_mean.replace(0, np.nan)
        med_wf = ratio.groupby(hist["dow"]).median()
        med_wf = med_wf / med_wf.mean()
        recent_level = float(hist[col].tail(7 * level_weeks).mean())
        out[col] = [max(recent_level * float(med_wf.get(dt.dayofweek, 1.0)), 1.0) for dt in pred_idx]
    return out


def predict_roge_eb_calibration(
    daily_df: pd.DataFrame,
    *,
    cutoff: str | pd.Timestamp,
    pred_dates: Sequence[pd.Timestamp] | pd.DatetimeIndex,
    train_start: str = "2014-03-01",
    strength: int = 6,
) -> pd.DataFrame:
    """Roge-hyj `phase3_statistical_baseline_tutorial_en.ipynb` causal EB calibration.

    Uses strictly causal lag30/lag35/roll7_30/roll28_30 weighted base (weights 0.35, 0.25,
    0.25, 0.15) multiplied by Empirical-Bayes smoothed weekday & day-of-month median ratios
    (`(median_ratio * n + global_factor * strength) / (n + strength)`).
    """
    full = _slice_history(daily_df, cutoff=cutoff, train_start="2013-07-01")
    pred_idx = pd.DatetimeIndex(pred_dates)
    cutoff_ts = pd.Timestamp(cutoff)
    start_ts = pd.Timestamp(train_start)

    def _base_at(series: pd.Series, dt: pd.Timestamp) -> float:
        def _lag(k: int) -> float:
            t = dt - pd.Timedelta(days=k)
            return float(series.loc[t]) if t in series.index else np.nan

        def _roll(win: int, shift: int) -> float:
            end = dt - pd.Timedelta(days=shift)
            beg = end - pd.Timedelta(days=win - 1)
            sub = series.loc[beg:end]
            return float(sub.mean()) if len(sub) >= max(3, win // 2) else np.nan

        vals = np.array([_lag(30), _lag(35), _roll(7, 30), _roll(28, 30)], dtype=float)
        wts = np.array([0.35, 0.25, 0.25, 0.15], dtype=float)
        mask = np.isfinite(vals)
        if not mask.any():
            return float(series.tail(28).mean())
        return float(np.average(vals[mask], weights=wts[mask]))

    def _eb_factors(df_r: pd.DataFrame, key: str, global_f: float) -> dict[int, float]:
        factors: dict[int, float] = {}
        for k, grp in df_r.groupby(key):
            n = len(grp)
            med = float(grp["ratio"].median())
            factors[int(k)] = (med * n + global_f * strength) / (n + strength)
        return factors

    out = pd.DataFrame(index=pred_idx)
    for col in (P_COL, R_COL):
        s = full[col]
        train_dates = s.loc[start_ts:cutoff_ts].index
        rows = []
        for dt in train_dates:
            b = _base_at(s, dt)
            if np.isfinite(b) and b > 0:
                rows.append({"dow": dt.dayofweek, "day": dt.day, "ratio": float(s.loc[dt]) / b})
        rf = pd.DataFrame(rows)
        gf = float(rf["ratio"].median()) if not rf.empty else 1.0
        dow_f = _eb_factors(rf, "dow", gf)
        # Residual ratio after weekday factor for day-of-month
        rf["rem_ratio"] = rf["ratio"] / rf["dow"].map(dow_f)
        rf_day = rf[["day", "rem_ratio"]].rename(columns={"rem_ratio": "ratio"})
        day_f = _eb_factors(rf_day, "day", 1.0)

        preds = []
        for dt in pred_idx:
            # Strictly causal: for dates > cutoff, only use history <= cutoff
            b = _base_at(s.loc[:cutoff_ts], dt)
            f_val = dow_f.get(dt.dayofweek, gf) * day_f.get(dt.day, 1.0)
            preds.append(max(b * f_val, 1.0))
        out[col] = preds
    return out


def predict_top4_stl_multiplicative(
    daily_df: pd.DataFrame,
    *,
    cutoff: str | pd.Timestamp,
    pred_dates: Sequence[pd.Timestamp] | pd.DatetimeIndex,
    train_start: str = "2014-03-01",
    month_window_start: str = "2014-04-01",
) -> pd.DataFrame:
    """Inspired reconstruction of 2015 Top-4 Defense PPT iterative 2-stage STL multiplicative model.

    Pipeline (strictly <= cutoff):
    1. Log-transform series (turning multiplicative `f1 * S_week * S_month * f_feast * I` into additive STL).
    2. Stage 1 STL with `period=7, robust=True` -> initial weekly seasonal `s_week_1`.
    3. Remove `s_week_1`, align 31-day months to 30 days (`day30' = (day30 + day31)/2`),
       compute monthly seasonal `s_month_1` on `month_window_start..cutoff`.
    4. Compute holiday residuals on statutory holidays (Qingming / Labor / Dragon Boat <= cutoff)
       and scrub holiday outliers from history.
    5. Re-run Stage 2 STL (`period=7` + `day-of-month` seasonal) on scrubbed history to obtain
       clean `S_week`, `S_month`, and holiday factor `f_feast`.
    6. Level anchor `f1` = damped recent monthly mean (random-walk / ARIMA(0,1,0) equivalent = last
       complete 28-30d mean), recomposing `f1 * S_week * S_month * f_feast`.
    """
    hist = _slice_history(daily_df, cutoff=cutoff, train_start=train_start)
    pred_idx = pd.DatetimeIndex(pred_dates)
    hol_set = _holiday_set()
    cutoff_ts = pd.Timestamp(cutoff)

    out = pd.DataFrame(index=pred_idx)
    for col in (P_COL, R_COL):
        log_y = np.log(np.maximum(hist[col].to_numpy(dtype=float), 1.0))
        s_log = pd.Series(log_y, index=hist.index)

        # Stage 1: weekly STL
        stl1 = STL(s_log, period=7, robust=True).fit()
        deseas_w1 = s_log - stl1.seasonal

        # Estimate holiday residuals on weekday statutory holidays in history
        is_hol_wd = pd.Series(
            [(dt in hol_set) and (dt.dayofweek < 5) for dt in hist.index], index=hist.index
        )
        hol_res = deseas_w1[is_hol_wd] - stl1.trend[is_hol_wd]
        hol_shift = float(hol_res.median()) if len(hol_res) > 0 else 0.0

        # Scrub holiday anomalies before Stage 2 STL
        scrubbed = s_log.copy()
        if len(hol_res) > 0:
            scrubbed.loc[is_hol_wd] = scrubbed.loc[is_hol_wd] - hol_shift

        # Stage 2: clean weekly STL
        stl2 = STL(scrubbed, period=7, robust=True).fit()
        w_season = pd.Series(stl2.seasonal, index=hist.index).groupby(hist.index.dayofweek).median()
        w_season = w_season - w_season.mean()

        # Monthly seasonal on aligned 30-day months (from month_window_start..cutoff)
        rem_after_w = (scrubbed - stl2.trend - pd.Series(stl2.seasonal, index=hist.index))
        sub_m = rem_after_w.loc[max(pd.Timestamp(month_window_start), hist.index.min()) : cutoff_ts]
        # Align 31st into 30th per Top-4 PPT rule
        aligned_days = sub_m.index.day.to_numpy().copy()
        aligned_days = np.where(aligned_days == 31, 30, aligned_days)
        m_df = pd.DataFrame({"day": aligned_days, "val": sub_m.to_numpy()})
        # Empirical-Bayes shrink month-day seasonal toward 0 (n / (n + 3))
        m_season: dict[int, float] = {}
        for d_val, grp in m_df.groupby("day"):
            n = len(grp)
            m_season[int(d_val)] = float(grp["val"].median()) * (n / (n + 3.0))
        m_mean = float(np.mean(list(m_season.values()))) if m_season else 0.0
        m_season = {k: v - m_mean for k, v in m_season.items()}

        # Level anchor f1: ARIMA(0,1,0) on monthly mean -> recent 30-day scrubbed trend level
        f1_log = float(stl2.trend.tail(30).mean())

        preds = []
        for dt in pred_idx:
            d_key = 30 if dt.day == 31 else dt.day
            lp = f1_log + float(w_season.get(dt.dayofweek, 0.0)) + m_season.get(d_key, 0.0)
            if (dt in hol_set) and (dt.dayofweek < 5):
                lp += hol_shift
            preds.append(max(float(np.exp(lp)), 1.0))
        out[col] = preds
    return out


def predict_kfeng_stl_lm(
    daily_df: pd.DataFrame,
    *,
    cutoff: str | pd.Timestamp,
    pred_dates: Sequence[pd.Timestamp] | pd.DatetimeIndex,
    train_start: str = "2014-03-01",
    channel_df: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Faithful Python translation of `kfeng123/romantic/ROCK.R` (2015 Season 1 & 2).

    - Purchase: `STL(period=7, robust=True)` on `train_start..cutoff`, fit OLS on deseasonalized
      series `y - seasonal` using `[is_weekday_holiday, is_makeup, day_of_month, is_month_start]`,
      and add back periodic weekly seasonal.
    - Redeem: if `consume_amt` and `transfer_amt` are provided in `channel_df`, runs separate
      robust STL forecasts on each and sums them, then applies historical residual-based additive
      holiday and makeup-workday deltas (otherwise runs on total redeem).
    """
    hist = _slice_history(daily_df, cutoff=cutoff, train_start=train_start)
    pred_idx = pd.DatetimeIndex(pred_dates)
    hol_set = _holiday_set()
    cutoff_ts = pd.Timestamp(cutoff)

    def _design(idx: pd.DatetimeIndex) -> np.ndarray:
        hol_wd = np.array([(dt in hol_set) and (dt.dayofweek < 5) for dt in idx], dtype=float)
        makeup = np.array([dt in ALL_MAKEUP_WORKDAYS for dt in idx], dtype=float)
        dom = idx.day.to_numpy(dtype=float)
        mstart = np.asarray(idx.day == 1, dtype=float)
        return np.column_stack([hol_wd, makeup, dom, mstart])

    # Purchase branch
    p_s = hist[P_COL].astype(float)
    stl_p = STL(p_s, period=7, robust=True).fit()
    w_seas_p = pd.Series(stl_p.seasonal, index=hist.index).groupby(hist.index.dayofweek).median()
    deseas_p = (p_s - stl_p.seasonal).to_numpy(dtype=float)
    lm_p = LinearRegression().fit(_design(hist.index), deseas_p)
    p_pred = lm_p.predict(_design(pred_idx)) + np.array([float(w_seas_p[dt.dayofweek]) for dt in pred_idx])

    # Redeem branch: consume + transfer split if available
    if channel_df is not None and {"consume_amt", "transfer_amt"}.issubset(channel_df.columns):
        ch = _slice_history(channel_df, cutoff=cutoff_ts, train_start=train_start)
        r_pred = np.zeros(len(pred_idx), dtype=float)
        res_sum = np.zeros(len(ch), dtype=float)
        for c_col in ("consume_amt", "transfer_amt"):
            cs = ch[c_col].astype(float)
            stl_c = STL(cs, period=7, robust=True).fit()
            ws = pd.Series(stl_c.seasonal, index=ch.index).groupby(ch.index.dayofweek).median()
            trend_level = float(stl_c.trend.tail(14).mean())
            r_pred += trend_level + np.array([float(ws[dt.dayofweek]) for dt in pred_idx])
            res_sum += stl_c.resid.to_numpy(dtype=float)
        r_idx = ch.index
    else:
        r_s = hist[R_COL].astype(float)
        stl_r = STL(r_s, period=7, robust=True).fit()
        ws = pd.Series(stl_r.seasonal, index=hist.index).groupby(hist.index.dayofweek).median()
        trend_level = float(stl_r.trend.tail(14).mean())
        r_pred = trend_level + np.array([float(ws[dt.dayofweek]) for dt in pred_idx])
        res_sum = stl_r.resid.to_numpy(dtype=float)
        r_idx = hist.index

    # Historical residual deltas for weekday holiday & makeup workday (from ROCK.R)
    hol_mask = np.array([(dt in hol_set) and (dt.dayofweek < 5) for dt in r_idx])
    mk_mask = np.array([dt in ALL_MAKEUP_WORKDAYS for dt in r_idx])
    hol_delta = float(np.median(res_sum[hol_mask])) if hol_mask.any() else 0.0
    mk_delta = float(np.median(res_sum[mk_mask])) if mk_mask.any() else 0.0
    for i, dt in enumerate(pred_idx):
        if (dt in hol_set) and (dt.dayofweek < 5):
            r_pred[i] += hol_delta
        if dt in ALL_MAKEUP_WORKDAYS:
            r_pred[i] += mk_delta

    return pd.DataFrame(
        {P_COL: np.maximum(p_pred, 1.0), R_COL: np.maximum(r_pred, 1.0)},
        index=pred_idx,
    )


def predict_peizhe_log_holtwinters(
    daily_df: pd.DataFrame,
    *,
    cutoff: str | pd.Timestamp,
    pred_dates: Sequence[pd.Timestamp] | pd.DatetimeIndex,
    train_start: str = "2014-03-01",
) -> pd.DataFrame:
    """Faithful Python reproduction of `peizhe/Pur_Red_forecast/PRF5.r` (log-space Holt-Winters)."""
    hist = _slice_history(daily_df, cutoff=cutoff, train_start=train_start)
    pred_idx = pd.DatetimeIndex(pred_dates)
    h = len(pred_idx)

    out = pd.DataFrame(index=pred_idx)
    for col in (P_COL, R_COL):
        log_y = np.log(np.maximum(hist[col].to_numpy(dtype=float), 1.0))
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            model = ExponentialSmoothing(
                log_y,
                trend="add",
                damped_trend=True,
                seasonal="add",
                seasonal_periods=7,
            ).fit(optimized=True)
            fc = model.forecast(h)
        out[col] = np.maximum(np.exp(fc), 1.0)
    return out


def predict_peizhe_arimax(
    daily_df: pd.DataFrame,
    *,
    cutoff: str | pd.Timestamp,
    pred_dates: Sequence[pd.Timestamp] | pd.DatetimeIndex,
    train_start: str = "2014-03-01",
) -> pd.DataFrame:
    """Reproduction of `peizhe/Pur_Red_forecast/example code for ODPS.R` (ARIMAX with calendar xreg)."""
    hist = _slice_history(daily_df, cutoff=cutoff, train_start=train_start)
    pred_idx = pd.DatetimeIndex(pred_dates)
    hol_set = _holiday_set()

    def _xreg(idx: pd.DatetimeIndex) -> np.ndarray:
        cols = [np.asarray(idx.dayofweek == d, dtype=float) for d in range(6)]
        cols.append(np.array([(dt in hol_set) and (dt.dayofweek < 5) for dt in idx], dtype=float))
        cols.append(np.array([dt in ALL_MAKEUP_WORKDAYS for dt in idx], dtype=float))
        cols.append(np.asarray(idx.day == 1, dtype=float))
        cols.append(np.asarray(idx.day >= 28, dtype=float))
        return np.column_stack(cols)

    x_tr = _xreg(hist.index)
    x_te = _xreg(pred_idx)
    out = pd.DataFrame(index=pred_idx)
    for col in (P_COL, R_COL):
        y_tr = hist[col].to_numpy(dtype=float) / 1e8  # scale to million yuan for numeric stability
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            try:
                res = SARIMAX(
                    y_tr,
                    exog=x_tr,
                    order=(1, 0, 1),
                    enforce_stationarity=False,
                    enforce_invertibility=False,
                ).fit(disp=False, maxiter=100)
                fc = res.forecast(steps=len(pred_idx), exog=x_te) * 1e8
            except Exception:
                lm = LinearRegression().fit(x_tr, y_tr * 1e8)
                fc = lm.predict(x_te)
        out[col] = np.maximum(np.asarray(fc, dtype=float), 1.0)
    return out
