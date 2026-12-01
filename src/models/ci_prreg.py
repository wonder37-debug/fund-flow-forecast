"""Stage 6.3: Channel-Independent (CI), Channel-Dependent (CD) & PRReg linear forecasters.

Implements deterministic, torch-free multi-step linear time-series models:
- CI-NLinear, CI-DLinear, CI-RLinear (Zeng et al., AAAI 2023; Li et al., 2023)
- Matched CD-NLinear, CD-DLinear, CD-RLinear channel-dependent controls
- Original PRReg: Predict Residuals with Regularization (Han et al., IEEE TKDE 2024)

Reuses the repository's point-in-time `calendar_inputs`, `align_macro_strictly_past`,
`periodic_median_base`, and `champion_consistent_base` without future data leakage.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from sklearn.linear_model import HuberRegressor, Ridge

from src.data.champion import calendar_inputs
from src.models.chronos2 import (
    MACRO_COLS,
    SCALE,
    STABLE_START,
    align_macro_strictly_past,
    champion_consistent_base,
    periodic_median_base,
)


def moving_average_decompose(x: np.ndarray, kernel_size: int = 7) -> tuple[np.ndarray, np.ndarray]:
    """DLinear-style centered moving average decomposition with edge padding.

    Args:
        x: Array of shape (..., L).
        kernel_size: Odd moving average window length (default 7 for weekly cycle).
    Returns:
        (seasonal, trend) each of shape (..., L).
    """
    k = max(1, int(kernel_size))
    if k % 2 == 0:
        k += 1
    pad_l = (k - 1) // 2
    pad_r = k - 1 - pad_l
    padded = np.pad(x, [(0, 0)] * (x.ndim - 1) + [(pad_l, pad_r)], mode="edge")
    csum = np.cumsum(np.pad(padded, [(0, 0)] * (x.ndim - 1) + [(1, 0)]), axis=-1)
    trend = (csum[..., k:] - csum[..., :-k]) / float(k)
    seasonal = x - trend
    return seasonal, trend


def _build_calendar_matrix(cal: pd.DataFrame) -> np.ndarray:
    """Encode known calendar covariates into a compact numeric feature matrix (T, F_cal)."""
    n = len(cal)
    wd = pd.to_numeric(cal["weekday"], errors="coerce").fillna(0).to_numpy(dtype=int)
    wd_oh = np.eye(7, dtype=float)[np.clip(wd, 0, 6)]  # 7 cols
    flags = []
    for col in ("is_weekend", "is_holiday", "is_makeup_workday", "is_pre_holiday", "is_post_holiday"):
        if col in cal.columns:
            flags.append(pd.to_numeric(cal[col], errors="coerce").fillna(0.0).to_numpy(dtype=float)[:, None])
        else:
            flags.append(np.zeros((n, 1), dtype=float))
    d2h = np.clip(pd.to_numeric(cal.get("days_to_holiday", 30.0), errors="coerce").fillna(30.0).to_numpy(dtype=float), 0.0, 30.0) / 30.0
    dom_sin = np.sin(2.0 * np.pi * cal.index.day.to_numpy(dtype=float) / 31.0)[:, None]
    dom_cos = np.cos(2.0 * np.pi * cal.index.day.to_numpy(dtype=float) / 31.0)[:, None]
    return np.hstack([wd_oh, *flags, d2h[:, None], dom_sin, dom_cos])


def _extract_lag_trend_features(window_x: np.ndarray) -> np.ndarray:
    """Extract compact causal lag/trend summary stats from a lookback window (C, L)."""
    feats = []
    C, L = window_x.shape
    for c in range(C):
        s = window_x[c]
        m7 = float(np.mean(s[-min(7, L):]))
        m14 = float(np.mean(s[-min(14, L):]))
        m28 = float(np.mean(s[-min(28, L):]))
        slope = (m7 - m28) / (abs(m28) + 1e-4)
        ratio = m7 / (m14 + 1e-4) - 1.0 if abs(m14) > 1e-4 else 0.0
        std7 = float(np.std(s[-min(7, L):]))
        feats.extend([m7, m14, m28, slope, ratio, std7])
    return np.asarray(feats, dtype=float)


@dataclass(frozen=True)
class CIPRRegConfig:
    """Configuration for CI-NLinear / CI-DLinear / CI-RLinear / CD / PRReg models."""
    backbone: str = "nlinear"  # "nlinear", "dlinear", "rlinear", "linear"
    strategy: str = "ci"  # "ci", "cd", "prreg"
    lookback: int = 28
    alpha: float = 10.0  # L2 regularization strength (key lever for PRReg & small-sample control)
    loss: str = "ridge"  # "ridge" (L2) or "huber" (robust L1/L2)
    kernel_size: int = 7  # DLinear moving average kernel
    history_window: str = "stable"  # "all", "stable", "recent120"
    use_calendar: bool = False
    use_lag_trend: bool = False
    use_macro: bool = False
    mode: str = "multivariate"  # "multivariate" (purchase, redeem) or "split_redeem" (purchase, consume, transfer)
    grouped: bool = False
    clean: bool = True
    transform: str = "direct"  # "direct", "resid_periodic", "resid_champion"
    holiday_alpha: float = 0.55

    def slice_history(self, df: pd.DataFrame) -> pd.DataFrame:
        if self.history_window == "all":
            return df
        if self.history_window == "stable":
            sub = df.loc[df.index >= STABLE_START]
            return sub if len(sub) >= max(self.lookback + 35, 60) else df
        if self.history_window == "recent120":
            return df.tail(max(120, self.lookback + 35))
        raise ValueError(f"Unknown history_window: {self.history_window}")


def _encode_window_backbone(
    x_win: np.ndarray,
    backbone: str,
    strategy: str,
    kernel_size: int = 7,
    is_residual_target: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Apply backbone normalization/decomposition to a lookback window (C, L).

    Returns:
        feat_per_channel: (C, D_ch) encoded temporal features per channel.
        shift: (C,) additive anchor to restore output (x_last for NLinear/PRReg, mean for RLinear, 0 for DLinear/Linear).
        scale: (C,) multiplicative scale to restore output (std for RLinear, 1 otherwise).
    """
    C, L = x_win.shape
    if is_residual_target:
        # Target is already a zero-centered stationary residual over a statistical base;
        # avoid double-subtracting single-day cutoff noise x_last.
        shift = np.zeros(C, dtype=float)
        scale = np.ones(C, dtype=float)
        if backbone == "dlinear":
            seas, trend = moving_average_decompose(x_win, kernel_size)
            return np.concatenate([seas, trend], axis=1), shift, scale
        return x_win.copy(), shift, scale

    if strategy == "prreg":
        # Han et al. TKDE 2024 PRReg: subtract last value to predict residuals under regularized CD
        shift = x_win[:, -1].copy()
        scale = np.ones(C, dtype=float)
        x_res = x_win - shift[:, None]
        if backbone == "dlinear":
            seas, trend = moving_average_decompose(x_res, kernel_size)
            feat = np.concatenate([seas, trend], axis=1)
        else:
            feat = x_res
        return feat, shift, scale

    if backbone == "nlinear":
        shift = x_win[:, -1].copy()
        scale = np.ones(C, dtype=float)
        return x_win - shift[:, None], shift, scale

    if backbone == "dlinear":
        shift = np.zeros(C, dtype=float)
        scale = np.ones(C, dtype=float)
        seas, trend = moving_average_decompose(x_win, kernel_size)
        return np.concatenate([seas, trend], axis=1), shift, scale

    if backbone == "rlinear":
        # RevIN: reversible per-instance, per-channel standardization
        shift = np.mean(x_win, axis=1)
        scale = np.std(x_win, axis=1) + 1e-4
        return (x_win - shift[:, None]) / scale[:, None], shift, scale

    if backbone == "linear":
        return x_win.copy(), np.zeros(C, dtype=float), np.ones(C, dtype=float)

    raise ValueError(f"Unknown backbone: {backbone}")


def _fit_predict_regressor(
    X_tr: np.ndarray,
    Y_tr: np.ndarray,
    x_te: np.ndarray,
    *,
    alpha: float,
    loss: str,
) -> np.ndarray:
    """Fit regularized linear model on (N, D) -> (N, H) and predict (H,) for x_te (1, D)."""
    # Standardize features strictly on training samples for well-conditioned L2 regularization
    mu = X_tr.mean(axis=0, keepdims=True)
    sd = X_tr.std(axis=0, keepdims=True)
    sd = np.where(sd < 1e-6, 1.0, sd)
    Xs = (X_tr - mu) / sd
    xt = (x_te - mu) / sd

    if loss == "ridge":
        reg = Ridge(alpha=float(alpha), fit_intercept=True)
        reg.fit(Xs, Y_tr)
        return np.asarray(reg.predict(xt), dtype=float).ravel()

    if loss == "huber":
        # Per-horizon Huber regression for robustness to single-day spikes
        H = Y_tr.shape[1]
        out = np.zeros(H, dtype=float)
        for h in range(H):
            reg = HuberRegressor(alpha=float(alpha), max_iter=300, epsilon=1.35)
            try:
                reg.fit(Xs, Y_tr[:, h])
                out[h] = float(reg.predict(xt)[0])
            except Exception:
                fb = Ridge(alpha=float(alpha), fit_intercept=True).fit(Xs, Y_tr[:, h])
                out[h] = float(fb.predict(xt)[0])
        return out

    raise ValueError(f"Unknown loss: {loss}")


class CIPRRegForecaster:
    """Point-in-time CI / CD / PRReg multi-step forecaster."""

    def __init__(self, config: CIPRRegConfig, macro_df: pd.DataFrame | None = None):
        self.config = config
        self.macro_df = macro_df

    @property
    def grouped(self) -> bool:
        return self.config.grouped

    @property
    def clean(self) -> bool:
        return self.config.clean

    def _prepare_targets(
        self,
        seg_full: pd.DataFrame,
        seg_df: pd.DataFrame,
        hist_cal_full: pd.DataFrame,
        hist_cal: pd.DataFrame,
        fut_cal: pd.DataFrame,
        dates: pd.DatetimeIndex,
        target_cols: list[str],
    ) -> tuple[np.ndarray, dict[str, np.ndarray]]:
        """Build (C, T) transformed training matrix and future inverse-transform bases."""
        T = len(seg_df)
        C = len(target_cols)
        mat = np.zeros((C, T), dtype=float)
        fut_bases: dict[str, np.ndarray] = {}

        for idx, col in enumerate(target_cols):
            s = seg_df[col].astype(float)
            s_full = seg_full[col].astype(float)
            if self.config.transform == "direct":
                mat[idx] = s.to_numpy(dtype=float) / SCALE
                fut_bases[col] = np.full(len(dates), SCALE, dtype=float)
            elif self.config.transform == "resid_periodic":
                hb, fb = periodic_median_base(s, hist_cal, fut_cal, holiday_alpha=self.config.holiday_alpha)
                mat[idx] = np.clip(np.log(np.maximum(s.to_numpy(dtype=float), 1.0) / hb.to_numpy(dtype=float)), -1.5, 1.5)
                fut_bases[col] = fb.to_numpy(dtype=float)
            elif self.config.transform == "resid_champion":
                hb, fb = champion_consistent_base(
                    s_full, hist_cal_full, fut_cal, seg_df.index, grouped=self.config.grouped
                )
                mat[idx] = np.clip(np.log(np.maximum(s.to_numpy(dtype=float), 1.0) / hb.to_numpy(dtype=float)), -1.5, 1.5)
                fut_bases[col] = fb.to_numpy(dtype=float)
            else:
                raise ValueError(f"Unknown transform: {self.config.transform}")
        return mat, fut_bases

    def _invert(self, pred_arr: np.ndarray, fut_base: np.ndarray) -> np.ndarray:
        if self.config.transform == "direct":
            out = pred_arr * fut_base
        elif self.config.transform in ("resid_periodic", "resid_champion"):
            out = fut_base * np.exp(np.clip(pred_arr, -1.2, 1.2))
        else:
            raise ValueError(f"Unknown transform: {self.config.transform}")
        return np.maximum(out, 0.0)

    def _fit_and_predict_segment(
        self,
        mat: np.ndarray,
        hist_cal: pd.DataFrame,
        fut_cal: pd.DataFrame,
        macro_aligned: np.ndarray | None,
        horizon: int,
    ) -> np.ndarray:
        """Train on sliding windows within `mat` (C, T) and predict next `horizon` steps -> (C, horizon)."""
        C, T = mat.shape
        L = min(self.config.lookback, max(7, T - horizon - 5))
        n_samples = T - L - horizon + 1
        if n_samples < 5:
            # Fallback for very short synthetic series
            return np.repeat(mat[:, -7:].mean(axis=1, keepdims=True), horizon, axis=1)

        cal_all = _build_calendar_matrix(pd.concat([hist_cal, fut_cal])) if self.config.use_calendar else None

        # Pre-extract sliding windows
        # For each sample i in 0..n_samples-1: lookback = [i : i+L], target = [i+L : i+L+horizon]
        X_enc_list, shift_list, scale_list, Y_norm_list = [], [], [], []
        extra_tr_list = []

        for i in range(n_samples):
            xw = mat[:, i : i + L]
            yw = mat[:, i + L : i + L + horizon]
            is_res = self.config.transform != 'direct'
            feat_c, sh, sc = _encode_window_backbone(xw, self.config.backbone, self.config.strategy, self.config.kernel_size, is_residual_target=is_res)
            yn = (yw - sh[:, None]) / sc[:, None]
            X_enc_list.append(feat_c)
            shift_list.append(sh)
            scale_list.append(sc)
            Y_norm_list.append(yn)

            extras = []
            if self.config.use_lag_trend:
                extras.append(_extract_lag_trend_features(xw))
            if macro_aligned is not None:
                m_end = macro_aligned[i + L - 1]
                m_prev = macro_aligned[max(0, i + L - 8)]
                extras.append(np.concatenate([m_end, m_end - m_prev]))
            extra_tr_list.append(np.concatenate(extras) if extras else np.empty(0, dtype=float))

        # Test window: last L steps of history
        xw_te = mat[:, T - L : T]
        feat_te_c, sh_te, sc_te = _encode_window_backbone(
            xw_te, self.config.backbone, self.config.strategy, self.config.kernel_size, is_residual_target=(self.config.transform != 'direct')
        )
        extras_te = []
        if self.config.use_lag_trend:
            extras_te.append(_extract_lag_trend_features(xw_te))
        if macro_aligned is not None:
            m_end = macro_aligned[T - 1]
            m_prev = macro_aligned[max(0, T - 8)]
            extras_te.append(np.concatenate([m_end, m_end - m_prev]))
        extra_te = np.concatenate(extras_te) if extras_te else np.empty(0, dtype=float)

        X_enc = np.asarray(X_enc_list, dtype=float)  # (N, C, D_ch)
        Y_norm = np.asarray(Y_norm_list, dtype=float)  # (N, C, H)
        Extra_tr = np.asarray(extra_tr_list, dtype=float)  # (N, D_ext)

        preds_out = np.zeros((C, horizon), dtype=float)

        if self.config.use_calendar and cal_all is not None:
            # Per-horizon direct regression incorporating exact known future calendar of target day t+h
            for c in range(C):
                if self.config.strategy == "ci":
                    X_base = X_enc[:, c, :]
                    x_te_base = feat_te_c[c : c + 1, :]
                else:
                    X_base = X_enc.reshape(n_samples, -1)
                    x_te_base = feat_te_c.reshape(1, -1)
                if Extra_tr.shape[1] > 0:
                    X_base = np.hstack([X_base, Extra_tr])
                    x_te_base = np.hstack([x_te_base, extra_te[None, :]])

                # Pool across all (sample, horizon) pairs so calendar effects learn from all N*H target days
                # while keeping direct horizon step encoding (h / horizon)
                h_feats_tr, y_pool_tr = [], []
                for h in range(horizon):
                    cal_h = cal_all[L + h : L + h + n_samples]  # (N, F_cal)
                    step_col = np.full((n_samples, 1), h / float(max(horizon - 1, 1)), dtype=float)
                    h_feats_tr.append(np.hstack([X_base, cal_h, step_col]))
                    y_pool_tr.append(Y_norm[:, c, h])
                X_pool = np.vstack(h_feats_tr)
                y_pool = np.concatenate(y_pool_tr)[:, None]

                X_te_h = np.vstack([
                    np.hstack([x_te_base, cal_all[T + h : T + h + 1], np.array([[h / float(max(horizon - 1, 1))]])])
                    for h in range(horizon)
                ])
                # Standardize on X_pool and predict all H target days
                mu = X_pool.mean(axis=0, keepdims=True)
                sd = X_pool.std(axis=0, keepdims=True)
                sd = np.where(sd < 1e-6, 1.0, sd)
                Xs = (X_pool - mu) / sd
                Xt = (X_te_h - mu) / sd
                if self.config.loss == "huber":
                    reg = HuberRegressor(alpha=float(self.config.alpha), max_iter=300, epsilon=1.35)
                    try:
                        reg.fit(Xs, y_pool.ravel())
                        pred_norm = np.asarray(reg.predict(Xt), dtype=float)
                    except Exception:
                        reg = Ridge(alpha=float(self.config.alpha), fit_intercept=True).fit(Xs, y_pool.ravel())
                        pred_norm = np.asarray(reg.predict(Xt), dtype=float)
                else:
                    reg = Ridge(alpha=float(self.config.alpha), fit_intercept=True).fit(Xs, y_pool.ravel())
                    pred_norm = np.asarray(reg.predict(Xt), dtype=float)
                preds_out[c] = pred_norm * sc_te[c] + sh_te[c]
            return preds_out

        # Pure time-series direct multi-step (no future calendar): exact CI vs CD vs PRReg
        if self.config.strategy == "ci":
            for c in range(C):
                Xc = X_enc[:, c, :]
                xt = feat_te_c[c : c + 1, :]
                if Extra_tr.shape[1] > 0:
                    Xc = np.hstack([Xc, Extra_tr])
                    xt = np.hstack([xt, extra_te[None, :]])
                pred_norm = _fit_predict_regressor(
                    Xc, Y_norm[:, c, :], xt, alpha=self.config.alpha, loss=self.config.loss
                )
                preds_out[c] = pred_norm * sc_te[c] + sh_te[c]
        else:
            # CD or PRReg: flattened multivariate lookback (N, C * D_ch) -> predict all channels jointly
            X_cd = X_enc.reshape(n_samples, -1)
            xt_cd = feat_te_c.reshape(1, -1)
            if Extra_tr.shape[1] > 0:
                X_cd = np.hstack([X_cd, Extra_tr])
                xt_cd = np.hstack([xt_cd, extra_te[None, :]])
            for c in range(C):
                pred_norm = _fit_predict_regressor(
                    X_cd, Y_norm[:, c, :], xt_cd, alpha=self.config.alpha, loss=self.config.loss
                )
                preds_out[c] = pred_norm * sc_te[c] + sh_te[c]

        return preds_out

    def predict(self, panel: pd.DataFrame, dates: pd.DatetimeIndex) -> tuple[pd.DataFrame, pd.DataFrame]:
        """Predict purchase and redeem over `dates` strictly from `panel` (<= cutoff)."""
        hist_cal_full, fut_cal = calendar_inputs(panel, dates)
        horizon = len(dates)
        target_cols = ["purchase", "consume", "transfer"] if self.config.mode == "split_redeem" else ["purchase", "redeem"]
        segments = list(panel.index.get_level_values("segment").unique())

        total_purchase = np.zeros(horizon, dtype=float)
        total_redeem = np.zeros(horizon, dtype=float)
        detail_cols: dict[str, np.ndarray] = {}

        for seg in segments:
            seg_full = panel.xs(seg, level="segment").sort_index()
            seg_df = self.config.slice_history(seg_full)
            hist_cal = hist_cal_full.loc[seg_df.index]
            cutoff = seg_df.index[-1]

            mat, fut_bases = self._prepare_targets(
                seg_full, seg_df, hist_cal_full, hist_cal, fut_cal, dates, target_cols
            )
            macro_aligned = None
            if self.config.use_macro and self.macro_df is not None and not self.macro_df.empty:
                aligned_df = align_macro_strictly_past(self.macro_df, seg_full.index, seg_df.index, cutoff)
                cols_present = [c for c in MACRO_COLS if c in aligned_df.columns]
                if cols_present:
                    macro_aligned = aligned_df[cols_present].to_numpy(dtype=float)

            preds_seg = self._fit_and_predict_segment(mat, hist_cal, fut_cal, macro_aligned, horizon)
            for idx, col in enumerate(target_cols):
                val = self._invert(preds_seg[idx], fut_bases[col])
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
