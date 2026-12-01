"""Chronos-2 zero-shot forecasting wrapper reusing the project's point-in-time data interfaces."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.data.champion import calendar_inputs
from src.models.calendar_adjustment import makeup_forecast
from src.models.champion import ChampionBaseline, forecast_users

MODEL_ID = "amazon/chronos-2"
SCALE = 1e8  # Forecast in 1e8 cents (亿分) for numerical stability, then convert back to cents.
STABLE_START = pd.Timestamp("2014-03-01")

CALENDAR_COV_COLS = (
    "weekday",
    "is_weekend",
    "is_holiday",
    "is_makeup_workday",
    "is_workday",
    "is_pre_holiday",
    "is_post_holiday",
    "days_to_holiday",
    "days_since_holiday",
)

PAST_BUSINESS_COLS = (
    "users",
    "balance",
    "consume",
    "transfer",
)

MACRO_COLS = (
    "mfd_7daily_yield",
    "Interest_O_N",
    "Interest_1_W",
)


def load_macro_series(raw_dir: Path) -> pd.DataFrame:
    """Load daily Yu'e Bao yield and Shibor tables aligned by report_date (past-only)."""
    interest_path = raw_dir / "mfd_day_share_interest.csv"
    shibor_path = raw_dir / "mfd_bank_shibor.csv"
    frames = []
    if interest_path.exists():
        df_i = pd.read_csv(interest_path)
        df_i["report_date"] = pd.to_datetime(df_i["mfd_date"], format="%Y%m%d")
        frames.append(df_i.set_index("report_date")[["mfd_7daily_yield"]])
    if shibor_path.exists():
        df_s = pd.read_csv(shibor_path)
        df_s["report_date"] = pd.to_datetime(df_s["mfd_date"], format="%Y%m%d")
        frames.append(df_s.set_index("report_date")[["Interest_O_N", "Interest_1_W"]])
    if not frames:
        return pd.DataFrame()
    macro = pd.concat(frames, axis=1).sort_index()
    full_idx = pd.date_range(macro.index.min(), macro.index.max(), name="report_date")
    return macro.reindex(full_idx).ffill().bfill()


def load_chronos2_pipeline(model_id: str = MODEL_ID, device: str | None = None):
    """Load real pretrained Chronos-2 weights on GPU if available, else CPU."""
    import torch
    from chronos import Chronos2Pipeline

    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    return Chronos2Pipeline.from_pretrained(model_id, device_map=device)


def _encode_calendar_df(cal: pd.DataFrame) -> dict[str, np.ndarray]:
    """Convert calendar DataFrame into numeric float32 covariate arrays."""
    out: dict[str, np.ndarray] = {}
    for col in CALENDAR_COV_COLS:
        if col not in cal.columns:
            continue
        vals = pd.to_numeric(cal[col], errors="coerce").fillna(0.0).to_numpy(dtype=np.float32)
        if col in ("days_to_holiday", "days_since_holiday"):
            vals = np.clip(vals, 0.0, 30.0)
        out[col] = vals
    return out


def periodic_median_base(
    series: pd.Series,
    hist_cal: pd.DataFrame,
    fut_cal: pd.DataFrame,
    *,
    stable_start: pd.Timestamp = STABLE_START,
    holiday_alpha: float = 0.55,
) -> tuple[pd.Series, pd.Series]:
    """Point-in-time median periodic factor base (weekday x day-of-month + holiday/makeup).

    Returns (hist_base, fut_base) strictly fitted on `series` (<= cutoff).
    """
    s = series.astype(float).clip(lower=1.0)
    train_mask = s.index >= stable_start
    if train_mask.sum() < 60:
        train_mask = pd.Series(True, index=s.index)
    s_tr = s.loc[train_mask]
    cal_tr = hist_cal.loc[s_tr.index]

    # Exclude statutory holidays and makeup workdays when estimating pure weekday/day factors
    normal_mask = (~cal_tr["is_holiday"].astype(bool)) & (~cal_tr["is_makeup_workday"].astype(bool))
    s_norm = s_tr.loc[normal_mask] if normal_mask.sum() >= 35 else s_tr
    cal_norm = cal_tr.loc[s_norm.index]

    # Trim extreme outliers via 5%-95% quantile clipping
    lo, hi = s_norm.quantile(0.05), s_norm.quantile(0.95)
    s_clip = s_norm.clip(lower=lo, upper=hi)
    global_med = float(s_clip.median())

    # Weekday median factor
    wd_med = s_clip.groupby(cal_norm["weekday"]).median()
    wd_factor = (wd_med / global_med).reindex(range(7), fill_value=1.0)

    # Day-of-month residual median factor (shrunk toward 1.0 to prevent overfitting short windows)
    deseason = s_clip / cal_norm["weekday"].map(wd_factor)
    dom_med = deseason.groupby(s_clip.index.day).median()
    dom_raw = (dom_med / float(deseason.median())).reindex(range(1, 32), fill_value=1.0)
    dom_factor = 0.5 * dom_raw + 0.5 * 1.0  # 50% shrinkage toward neutral

    # Statutory holiday factor (ratio vs normal weekday)
    hol_mask = cal_tr["is_holiday"].astype(bool)
    if hol_mask.sum() >= 3:
        hol_expected = global_med * cal_tr.loc[hol_mask, "weekday"].map(wd_factor)
        hol_ratio = float(np.clip((s_tr.loc[hol_mask] / hol_expected).median(), 0.45, 1.15))
    else:
        hol_ratio = 0.72
    hol_mult = 1.0 + holiday_alpha * (hol_ratio - 1.0)

    # Makeup workday: shift weekday factor halfway toward Mon-Fri mean
    wkdy_mean_f = float(wd_factor.loc[0:4].mean())

    def _eval_base(idx: pd.DatetimeIndex, cal: pd.DataFrame) -> pd.Series:
        wf = cal["weekday"].map(wd_factor).to_numpy(dtype=float)
        df_ = pd.Series(idx.day, index=idx).map(dom_factor).to_numpy(dtype=float)
        # Apply makeup workday adjustment
        makeup = cal["is_makeup_workday"].astype(bool).to_numpy()
        if makeup.any():
            wf = np.where(makeup, np.sqrt(wf * wkdy_mean_f), wf)
        # Apply statutory holiday adjustment
        hol = cal["is_holiday"].astype(bool).to_numpy()
        h_arr = np.where(hol, hol_mult, 1.0)
        return pd.Series(global_med * wf * df_ * h_arr, index=idx).clip(lower=1.0)

    return _eval_base(s.index, hist_cal), _eval_base(fut_cal.index, fut_cal)


@dataclass(frozen=True)
class Chronos2Config:
    """Configuration for a single Chronos-2 ablation variant."""
    mode: str = "multivariate"  # "univariate", "multivariate", "split_redeem"
    grouped: bool = False
    clean: bool = True
    per_capita: bool = False
    use_calendar: bool = False
    use_business: bool = False
    use_macro: bool = False
    transform: str = "direct"  # "direct", "log", "resid_periodic", "resid_champion"
    history_window: str = "stable"  # "all", "stable", "recent120", "recent90"
    quantile: float = 0.50  # 0.50, 0.45, 0.40, or -1.0 for mean
    cross_learning: bool = False
    holiday_alpha: float = 0.55

    def slice_history(self, df: pd.DataFrame) -> pd.DataFrame:
        if self.history_window == "all":
            return df
        if self.history_window == "stable":
            sub = df.loc[df.index >= STABLE_START]
            return sub if len(sub) >= 60 else df
        if self.history_window == "recent120":
            return df.tail(120)
        if self.history_window == "recent90":
            return df.tail(90)
        raise ValueError(f"Unknown history_window: {self.history_window}")


class Chronos2Forecaster:
    """Point-in-time Chronos-2 forecaster compatible with the repository's panel interface."""

    def __init__(self, pipeline: Any, config: Chronos2Config, macro_df: pd.DataFrame | None = None):
        self.pipeline = pipeline
        self.config = config
        self.macro_df = macro_df

    @property
    def grouped(self) -> bool:
        return self.config.grouped

    @property
    def clean(self) -> bool:
        return self.config.clean

    def _extract_point(self, q_tensor, m_tensor, q_levels: list[float]) -> np.ndarray:
        """Extract (n_targets, horizon) point forecast from Chronos-2 output."""
        if self.config.quantile < 0:
            return m_tensor.detach().cpu().numpy().astype(float)
        idx = q_levels.index(self.config.quantile)
        return q_tensor[:, :, idx].detach().cpu().numpy().astype(float)

    def _build_covariates(
        self,
        seg_df: pd.DataFrame,
        hist_cal: pd.DataFrame,
        fut_cal: pd.DataFrame,
        target_cols: list[str],
    ) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
        past_covs: dict[str, np.ndarray] = {}
        fut_covs: dict[str, np.ndarray] = {}

        if self.config.use_calendar:
            hc = _encode_calendar_df(hist_cal)
            fc = _encode_calendar_df(fut_cal)
            past_covs.update(hc)
            fut_covs.update(fc)

        if self.config.use_business:
            for col in PAST_BUSINESS_COLS:
                if col in target_cols or col not in seg_df.columns:
                    continue
                vals = seg_df[col].to_numpy(dtype=np.float32)
                if col != "users":
                    vals = vals / SCALE
                past_covs[f"biz_{col}"] = vals

        if self.config.use_macro and self.macro_df is not None and not self.macro_df.empty:
            aligned = self.macro_df.reindex(seg_df.index).ffill().bfill()
            for col in MACRO_COLS:
                if col in aligned.columns:
                    past_covs[f"macro_{col}"] = aligned[col].to_numpy(dtype=np.float32)

        return past_covs, fut_covs

    def _prepare_series_and_base(
        self,
        seg_df: pd.DataFrame,
        full_panel: pd.DataFrame,
        hist_cal: pd.DataFrame,
        fut_cal: pd.DataFrame,
        dates: pd.DatetimeIndex,
        target_cols: list[str],
    ) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray], np.ndarray | None]:
        """Prepare transformed target arrays and inverse-transform bases."""
        users_fut = None
        raw_targets: dict[str, pd.Series] = {}
        for col in target_cols:
            s = seg_df[col].astype(float)
            if self.config.per_capita:
                s = s / seg_df["users"].clip(lower=1.0)
            raw_targets[col] = s

        if self.config.per_capita:
            users_fut = forecast_users(seg_df["users"], dates)

        transformed: dict[str, np.ndarray] = {}
        fut_bases: dict[str, np.ndarray] = {}

        if self.config.transform == "direct":
            scale = 1.0 if self.config.per_capita else SCALE
            for col in target_cols:
                transformed[col] = (raw_targets[col].to_numpy(dtype=np.float32) / scale)
                fut_bases[col] = np.full(len(dates), scale, dtype=float)

        elif self.config.transform == "log":
            for col in target_cols:
                transformed[col] = np.log1p(np.maximum(raw_targets[col].to_numpy(dtype=np.float64), 0.0)).astype(np.float32)
                fut_bases[col] = np.ones(len(dates), dtype=float)

        elif self.config.transform == "resid_periodic":
            for col in target_cols:
                hb, fb = periodic_median_base(
                    raw_targets[col], hist_cal, fut_cal, holiday_alpha=self.config.holiday_alpha
                )
                resid = np.log(np.maximum(raw_targets[col].to_numpy(dtype=float), 1.0) / hb.to_numpy(dtype=float))
                transformed[col] = np.clip(resid, -1.5, 1.5).astype(np.float32)
                fut_bases[col] = fb.to_numpy(dtype=float)

        elif self.config.transform == "resid_champion":
            # Use repaired ChampionBaseline as statistical base for purchase/redeem
            champ = ChampionBaseline(grouped=self.config.grouped)
            pred_fut, _ = champ.predict(full_panel, dates)
            # For historical base, use periodic_median_base calibrated to champ level on future
            for col in target_cols:
                hb, fb = periodic_median_base(
                    raw_targets[col], hist_cal, fut_cal, holiday_alpha=self.config.holiday_alpha
                )
                if col in pred_fut.columns and not self.config.grouped and not self.config.per_capita:
                    fb = pred_fut[col].clip(lower=1.0)
                resid = np.log(np.maximum(raw_targets[col].to_numpy(dtype=float), 1.0) / hb.to_numpy(dtype=float))
                transformed[col] = np.clip(resid, -1.5, 1.5).astype(np.float32)
                fut_bases[col] = fb.to_numpy(dtype=float)
        else:
            raise ValueError(f"Unknown transform: {self.config.transform}")

        return transformed, fut_bases, users_fut

    def _invert(self, pred_arr: np.ndarray, fut_base: np.ndarray, users_fut: np.ndarray | None) -> np.ndarray:
        if self.config.transform == "direct":
            out = pred_arr * fut_base
        elif self.config.transform == "log":
            out = np.expm1(pred_arr)
        elif self.config.transform in ("resid_periodic", "resid_champion"):
            out = fut_base * np.exp(np.clip(pred_arr, -1.2, 1.2))
        else:
            raise ValueError(f"Unknown transform: {self.config.transform}")
        if users_fut is not None:
            out = out * users_fut
        return np.maximum(out, 0.0)

    def predict(self, panel: pd.DataFrame, dates: pd.DatetimeIndex) -> tuple[pd.DataFrame, pd.DataFrame]:
        """Predict purchase and redeem over `dates` strictly from `panel` (<= cutoff)."""
        hist_cal_full, fut_cal = calendar_inputs(panel, dates)
        horizon = len(dates)
        q_levels = sorted({0.1, 0.5, 0.9, *([self.config.quantile] if self.config.quantile > 0 else [])})

        if self.config.mode == "split_redeem":
            target_cols = ["purchase", "consume", "transfer"]
        else:
            target_cols = ["purchase", "redeem"]

        segments = list(panel.index.get_level_values("segment").unique())
        tasks: list[dict[str, Any]] = []
        meta: list[tuple[str, list[str], dict[str, np.ndarray], np.ndarray | None]] = []

        for seg in segments:
            seg_full = panel.xs(seg, level="segment").sort_index()
            seg_df = self.config.slice_history(seg_full)
            hist_cal = hist_cal_full.loc[seg_df.index]

            transformed, fut_bases, users_fut = self._prepare_series_and_base(
                seg_df, panel, hist_cal, fut_cal, dates, target_cols
            )
            past_covs, fut_covs = self._build_covariates(seg_df, hist_cal, fut_cal, target_cols)

            if self.config.mode == "univariate":
                for col in target_cols:
                    item: dict[str, Any] = {"target": transformed[col]}
                    if past_covs:
                        item["past_covariates"] = past_covs
                    if fut_covs:
                        item["future_covariates"] = fut_covs
                    tasks.append(item)
                    meta.append((seg, [col], {col: fut_bases[col]}, users_fut))
            else:
                mat = np.stack([transformed[c] for c in target_cols], axis=0)
                item = {"target": mat}
                if past_covs:
                    item["past_covariates"] = past_covs
                if fut_covs:
                    item["future_covariates"] = fut_covs
                tasks.append(item)
                meta.append((seg, target_cols, fut_bases, users_fut))

        quantiles, means = self.pipeline.predict_quantiles(
            inputs=tasks,
            prediction_length=horizon,
            quantile_levels=q_levels,
            cross_learning=self.config.cross_learning,
        )

        # Reconstruct per-segment predictions and aggregate to total purchase / redeem
        detail_cols: dict[str, np.ndarray] = {}
        total_purchase = np.zeros(horizon, dtype=float)
        total_redeem = np.zeros(horizon, dtype=float)

        for (seg, cols, fut_bases, users_fut), q_t, m_t in zip(meta, quantiles, means):
            pts = self._extract_point(q_t, m_t, q_levels)  # (len(cols), horizon)
            for idx, col in enumerate(cols):
                val = self._invert(pts[idx], fut_bases[col], users_fut)
                detail_cols[f"{seg}_{col}"] = val
                if col == "purchase":
                    total_purchase += val
                elif col in ("redeem", "consume", "transfer"):
                    total_redeem += val

        pred = pd.DataFrame({"purchase": total_purchase, "redeem": total_redeem}, index=dates)
        pred.index.name = "report_date"
        detail = pd.DataFrame(detail_cols, index=dates)
        detail.index.name = "report_date"
        return pred, detail
