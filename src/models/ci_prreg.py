"""Stage 6.3: Channel-Independent (CI), Channel-Dependent (CD) & PRReg linear forecasters.

Implements deterministic, torch-free multi-step linear time-series models:
- CI-NLinear, CI-DLinear, CI-RLinear (Zeng et al., AAAI 2023; Li et al., 2023)
- Matched CD-NLinear, CD-DLinear, CD-RLinear controls under identical regularization
- PRReg: Predict Residuals with Regularization (Han et al., IEEE TKDE 2024)
- Pure statistical base baselines (`periodic_only`, `champion_only`) & causal forward-origin residuals

Reuses the repository's point-in-time `calendar_inputs`, `align_macro_strictly_past`,
`periodic_median_base`, and `champion_consistent_base` without future data leakage.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.linear_model import HuberRegressor, Ridge

from src.data.reference import calendar_inputs
from src.models.chronos2 import (
    MACRO_COLS,
    SCALE,
    STABLE_START,
    align_macro_strictly_past,
    champion_consistent_base,
    periodic_median_base,
)


def moving_average_decompose(x: np.ndarray, kernel_size: int = 7) -> tuple[np.ndarray, np.ndarray]:
    """DLinear-style centered moving average decomposition with edge padding."""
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
    wd_oh = np.eye(7, dtype=float)[np.clip(wd, 0, 6)]
    flags = []
    for col in ("is_weekend", "is_holiday", "is_makeup_workday", "is_pre_holiday", "is_post_holiday"):
        if col in cal.columns:
            flags.append(pd.to_numeric(cal[col], errors="coerce").fillna(0.0).to_numpy(dtype=float)[:, None])
        else:
            flags.append(np.zeros((n, 1), dtype=float))
    d2h = np.clip(
        pd.to_numeric(cal.get("days_to_holiday", 30.0), errors="coerce").fillna(30.0).to_numpy(dtype=float),
        0.0, 30.0,
    ) / 30.0
    dom_sin = np.sin(2.0 * np.pi * cal.index.day.to_numpy(dtype=float) / 31.0)[:, None]
    dom_cos = np.cos(2.0 * np.pi * cal.index.day.to_numpy(dtype=float) / 31.0)[:, None]
    return np.hstack([wd_oh, *flags, d2h[:, None], dom_sin, dom_cos])


def _extract_lag_trend_per_channel(window_x: np.ndarray) -> np.ndarray:
    """Extract causal lag/trend summary stats per channel -> shape (C, 6).

    Keeping features separated by channel guarantees CI models never leak cross-channel statistics.
    """
    C, L = window_x.shape
    out = np.zeros((C, 6), dtype=float)
    for c in range(C):
        s = window_x[c]
        m7 = float(np.mean(s[-min(7, L):]))
        m14 = float(np.mean(s[-min(14, L):]))
        m28 = float(np.mean(s[-min(28, L):]))
        slope = (m7 - m28) / (abs(m28) + 1e-4)
        ratio = m7 / (m14 + 1e-4) - 1.0 if abs(m14) > 1e-4 else 0.0
        std7 = float(np.std(s[-min(7, L):]))
        out[c] = [m7, m14, m28, slope, ratio, std7]
    return out


def causal_forward_periodic_base(
    s_full: pd.Series,
    hist_cal_full: pd.DataFrame,
    fut_cal: pd.DataFrame,
    target_index: pd.DatetimeIndex,
    *,
    holiday_alpha: float = 0.55,
    step_days: int = 14,
) -> tuple[pd.Series, pd.Series]:
    """Construct historical periodic base via strict expanding-origin forward forecasts.

    Every historical day `t` uses strictly prior observations (`< t`):
    - During the initial 21-day warm-up inside the active regime, day `t` uses the
      strictly prior 28-day median (`s_full.loc[s_full.index < t].tail(28).median()`).
      If no strictly prior observation exists (`t == s_full.index.min()`), `hist_base[t]`
      is left as `NaN` so downstream training excludes any window touching day 0.
    - After warm-up, each 14-day block `[origin+1 .. origin+step_days]` is forecast
      forward from a periodic base fitted strictly on `regime_start <= date <= origin`.
    """
    _, fut_base = periodic_median_base(s_full, hist_cal_full, fut_cal, holiday_alpha=holiday_alpha)
    regime_start = target_index.min()
    s_reg = s_full.loc[s_full.index >= regime_start]
    cal_reg = hist_cal_full.loc[s_reg.index]
    hist_base = pd.Series(np.nan, index=s_reg.index, dtype=float)

    # Strictly causal warm-up: day t only sees observations strictly before t (< t)
    warmup = min(21, len(s_reg))
    for i in range(warmup):
        dt = s_reg.index[i]
        prior = s_full.loc[s_full.index < dt]
        if len(prior) > 0:
            hist_base.iloc[i] = max(float(prior.tail(28).median()), 1.0)

    pos = warmup
    while pos < len(s_reg):
        end_pos = min(pos + step_days, len(s_reg))
        sub_s = s_reg.iloc[:pos]
        sub_hcal = cal_reg.iloc[:pos]
        sub_fcal = cal_reg.iloc[pos:end_pos]
        _, blk_pred = periodic_median_base(
            sub_s, sub_hcal, sub_fcal, stable_start=regime_start, holiday_alpha=holiday_alpha
        )
        hist_base.iloc[pos:end_pos] = np.maximum(blk_pred.to_numpy(dtype=float), 1.0)
        pos = end_pos

    return hist_base.loc[target_index], fut_base.clip(lower=1.0)


@dataclass(frozen=True)
class CIPRRegConfig:
    """Configuration for CI / CD / PRReg / statistical-base models."""
    backbone: str = "nlinear"  # "nlinear", "dlinear", "rlinear", "linear", "base_only"
    strategy: str = "ci"  # "ci", "cd", "prreg"
    decoder: str = "direct"  # "direct" (per-horizon) or "pooled" (shared horizon decoder for fair calendar ablation)
    lookback: int = 28
    alpha: float = 10.0  # L2 regularization strength
    loss: str = "ridge"  # "ridge" or "huber"
    kernel_size: int = 7  # DLinear moving average kernel
    history_window: str = "stable"  # "all", "stable", "recent120"
    use_calendar: bool = False
    use_lag_trend: bool = False
    use_macro: bool = False
    mode: str = "multivariate"  # "multivariate" (purchase, redeem) or "split_redeem" (purchase, consume, transfer)
    grouped: bool = False
    clean: bool = True
    transform: str = "direct"  # "direct", "resid_periodic", "resid_champion"
    causal_base: bool = True  # Use strict forward-origin historical base for resid_periodic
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

    Crucially, `rlinear` ALWAYS applies RevIN (even on residual targets) so RLinear residual
    models genuinely test RevIN + Linear rather than bypassing RevIN.
    """
    C, L = x_win.shape

    if backbone == "rlinear":
        # Always apply RevIN: per-instance, per-channel standardization & de-normalization
        shift = np.mean(x_win, axis=1)
        scale = np.std(x_win, axis=1) + 1e-4
        return (x_win - shift[:, None]) / scale[:, None], shift, scale

    if backbone == "dlinear":
        shift = np.zeros(C, dtype=float)
        scale = np.ones(C, dtype=float)
        seas, trend = moving_average_decompose(x_win, kernel_size)
        return np.concatenate([seas, trend], axis=1), shift, scale

    if strategy == "prreg" or backbone == "nlinear":
        if is_residual_target:
            # Target is already a stationary residual over a statistical base; skip noisy single-day x_last shift
            return x_win.copy(), np.zeros(C, dtype=float), np.ones(C, dtype=float)
        shift = x_win[:, -1].copy()
        return x_win - shift[:, None], shift, np.ones(C, dtype=float)

    if backbone == "linear":
        return x_win.copy(), np.zeros(C, dtype=float), np.ones(C, dtype=float)

    raise ValueError(f"Unknown backbone: {backbone}")


def _fit_predict_regressor(
    X_tr: np.ndarray,
    Y_tr: np.ndarray,
    X_te: np.ndarray,
    *,
    alpha: float,
    loss: str,
) -> np.ndarray:
    """Fit regularized linear model on (N, D) -> (N, H) and predict (M, H) for X_te (M, D)."""
    mu = X_tr.mean(axis=0, keepdims=True)
    sd = X_tr.std(axis=0, keepdims=True)
    sd = np.where(sd < 1e-6, 1.0, sd)
    Xs = (X_tr - mu) / sd
    Xt = (X_te - mu) / sd

    if loss == "ridge":
        reg = Ridge(alpha=float(alpha), fit_intercept=True)
        reg.fit(Xs, Y_tr)
        return np.asarray(reg.predict(Xt), dtype=float)

    if loss == "huber":
        if Y_tr.ndim == 1 or Y_tr.shape[1] == 1:
            y1 = Y_tr.ravel()
            reg = HuberRegressor(alpha=float(alpha), max_iter=300, epsilon=1.35)
            try:
                reg.fit(Xs, y1)
                return np.asarray(reg.predict(Xt), dtype=float)
            except Exception:
                return np.asarray(Ridge(alpha=float(alpha), fit_intercept=True).fit(Xs, y1).predict(Xt), dtype=float)
        H = Y_tr.shape[1]
        out = np.zeros((Xt.shape[0], H), dtype=float)
        for h in range(H):
            reg = HuberRegressor(alpha=float(alpha), max_iter=300, epsilon=1.35)
            try:
                reg.fit(Xs, Y_tr[:, h])
                out[:, h] = reg.predict(Xt)
            except Exception:
                out[:, h] = Ridge(alpha=float(alpha), fit_intercept=True).fit(Xs, Y_tr[:, h]).predict(Xt)
        return out

    raise ValueError(f"Unknown loss: {loss}")


class CIPRRegForecaster:
    """Point-in-time CI / CD / PRReg / statistical-base forecaster."""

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
        target_cols: list[str],
    ) -> tuple[np.ndarray, dict[str, np.ndarray]]:
        T = len(seg_df)
        C = len(target_cols)
        mat = np.zeros((C, T), dtype=float)
        fut_bases: dict[str, np.ndarray] = {}

        for idx, col in enumerate(target_cols):
            s = seg_df[col].astype(float)
            s_full = seg_full[col].astype(float)
            if self.config.transform == "direct":
                mat[idx] = s.to_numpy(dtype=float) / SCALE
                fut_bases[col] = np.full(len(fut_cal), SCALE, dtype=float)
            elif self.config.transform == "resid_periodic":
                if self.config.causal_base:
                    hb, fb = causal_forward_periodic_base(
                        s_full, hist_cal_full, fut_cal, seg_df.index, holiday_alpha=self.config.holiday_alpha
                    )
                else:
                    hb, fb = periodic_median_base(s, hist_cal, fut_cal, holiday_alpha=self.config.holiday_alpha)
                hb_arr = hb.to_numpy(dtype=float)
                with np.errstate(invalid="ignore", divide="ignore"):
                    res_arr = np.where(np.isfinite(hb_arr), np.clip(np.log(np.maximum(s.to_numpy(dtype=float), 1.0) / np.maximum(hb_arr, 1.0)), -1.5, 1.5), np.nan)
                mat[idx] = res_arr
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
        C, T = mat.shape
        if self.config.backbone == "base_only":
            # Pure statistical base control: zero residual forecast
            return np.zeros((C, horizon), dtype=float)

        L = min(self.config.lookback, max(7, T - horizon - 5))
        n_samples = T - L - horizon + 1
        if n_samples < 5:
            return np.repeat(mat[:, -7:].mean(axis=1, keepdims=True), horizon, axis=1)

        is_res = self.config.transform != "direct"
        cal_all = _build_calendar_matrix(pd.concat([hist_cal, fut_cal])) if self.config.use_calendar else None

        X_enc_list, Y_norm_list = [], []
        lt_tr_list, mac_tr_list = [], []

        valid_origins: list[int] = []
        for i in range(n_samples):
            xw = mat[:, i : i + L]
            yw = mat[:, i + L : i + L + horizon]
            if not (np.isfinite(xw).all() and np.isfinite(yw).all()):
                continue
            valid_origins.append(i)
            feat_c, sh, sc = _encode_window_backbone(
                xw, self.config.backbone, self.config.strategy, self.config.kernel_size, is_residual_target=is_res
            )
            X_enc_list.append(feat_c)
            Y_norm_list.append((yw - sh[:, None]) / sc[:, None])
            if self.config.use_lag_trend:
                lt_tr_list.append(_extract_lag_trend_per_channel(xw))  # (C, 6)
            if macro_aligned is not None:
                m_end = macro_aligned[i + L - 1]
                m_prev = macro_aligned[max(0, i + L - 8)]
                mac_tr_list.append(np.concatenate([m_end, m_end - m_prev]))
        if len(valid_origins) < 5:
            return np.zeros((C, horizon), dtype=float)

        xw_te = np.nan_to_num(mat[:, T - L : T], nan=0.0)
        feat_te_c, sh_te, sc_te = _encode_window_backbone(
            xw_te, self.config.backbone, self.config.strategy, self.config.kernel_size, is_residual_target=is_res
        )
        lt_te = _extract_lag_trend_per_channel(xw_te) if self.config.use_lag_trend else None
        mac_te = None
        if macro_aligned is not None:
            m_end = macro_aligned[T - 1]
            m_prev = macro_aligned[max(0, T - 8)]
            mac_te = np.concatenate([m_end, m_end - m_prev])

        X_enc = np.asarray(X_enc_list, dtype=float)  # (N, C, D_ch)
        Y_norm = np.asarray(Y_norm_list, dtype=float)  # (N, C, H)
        LT_tr = np.asarray(lt_tr_list, dtype=float) if lt_tr_list else None  # (N, C, 6)
        MAC_tr = np.asarray(mac_tr_list, dtype=float) if mac_tr_list else None  # (N, D_m)

        def _assemble_base_features(c: int) -> tuple[np.ndarray, np.ndarray]:
            """Assemble strictly CI (channel-c only) or CD/PRReg (all channels) base features."""
            if self.config.strategy == "ci":
                parts_tr = [X_enc[:, c, :]]
                parts_te = [feat_te_c[c : c + 1, :]]
                if LT_tr is not None and lt_te is not None:
                    # Strictly channel-c lag/trend only -> preserves Channel Independence!
                    parts_tr.append(LT_tr[:, c, :])
                    parts_te.append(lt_te[c : c + 1, :])
            else:
                parts_tr = [X_enc.reshape(len(valid_origins), -1)]
                parts_te = [feat_te_c.reshape(1, -1)]
                if LT_tr is not None and lt_te is not None:
                    parts_tr.append(LT_tr.reshape(len(valid_origins), -1))
                    parts_te.append(lt_te.reshape(1, -1))
            if MAC_tr is not None and mac_te is not None:
                parts_tr.append(MAC_tr)
                parts_te.append(mac_te[None, :])
            return np.hstack(parts_tr), np.hstack(parts_te)

        preds_out = np.zeros((C, horizon), dtype=float)
        use_pooled = self.config.decoder == "pooled" or self.config.use_calendar

        if use_pooled:
            for c in range(C):
                X_base, x_te_base = _assemble_base_features(c)
                h_feats_tr, y_pool_tr, h_feats_te = [], [], []
                for h in range(horizon):
                    step_val = h / float(max(horizon - 1, 1))
                    step_tr = np.full((len(valid_origins), 1), step_val, dtype=float)
                    step_te = np.array([[step_val]], dtype=float)
                    if self.config.use_calendar and cal_all is not None:
                        h_feats_tr.append(np.hstack([X_base, cal_all[np.asarray(valid_origins, dtype=int) + L + h], step_tr]))
                        h_feats_te.append(np.hstack([x_te_base, cal_all[T + h : T + h + 1], step_te]))
                    else:
                        h_feats_tr.append(np.hstack([X_base, step_tr]))
                        h_feats_te.append(np.hstack([x_te_base, step_te]))
                    y_pool_tr.append(Y_norm[:, c, h])

                X_pool = np.vstack(h_feats_tr)
                y_pool = np.concatenate(y_pool_tr)
                X_te_h = np.vstack(h_feats_te)
                pred_norm = _fit_predict_regressor(
                    X_pool, y_pool, X_te_h, alpha=self.config.alpha, loss=self.config.loss
                ).ravel()
                preds_out[c] = pred_norm * sc_te[c] + sh_te[c]
            return preds_out

        # Direct multi-step decoder (one independent weight vector per horizon h)
        for c in range(C):
            X_base, x_te_base = _assemble_base_features(c)
            pred_norm = _fit_predict_regressor(
                X_base, Y_norm[:, c, :], x_te_base, alpha=self.config.alpha, loss=self.config.loss
            ).ravel()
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
                seg_full, seg_df, hist_cal_full, hist_cal, fut_cal, target_cols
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
