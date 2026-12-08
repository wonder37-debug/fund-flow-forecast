"""Stage 6.5: Official & small-sample adapted iTransformer (ICLR 2024) forecaster.

Implements Liu et al., "iTransformer: Inverted Transformers Are Effective for Time Series
Forecasting" (ICLR 2024; https://github.com/thuml/iTransformer) in PyTorch with lazy torch
imports so core CI tests run without requiring torch installed.

Key architectural fidelity & controlled ablations:
- Official iTransformer: Non-stationary Transformer per-instance normalization (`use_norm`),
  inverted variate-token embedding (`(B, L, N) -> (B, N, d_model)`), Encoder-only Multi-Head
  Cross-Variate Self-Attention + Position-wise FFN + LayerNorm, and linear horizon projection.
- Same-capacity No-Attention control (`use_attention=False`): applies an exact diagonal
  attention mask (`attn_mask[i, j] = -inf` for `i != j`), preserving 100% identical parameter
  count while strictly eliminating cross-variate interaction.
- Enhanced iTransformer: embeds strictly-causal past business/financial covariates as inverted
  variate tokens (`Linear(L, d_model)`) and future-known calendar covariates as inverted
  future-horizon tokens (`Linear(S, d_model)`), reusing `src.data.reference`,
  `align_macro_strictly_past`, `causal_forward_periodic_base`, and `champion_consistent_base`.
"""
from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from src.data.reference import calendar_inputs
from src.models.chronos2 import (
    MACRO_COLS,
    PAST_BUSINESS_COLS,
    SCALE,
    STABLE_START,
    align_macro_strictly_past,
    champion_consistent_base,
)
from src.models.ci_prreg import _build_calendar_matrix, causal_forward_periodic_base


@dataclass(frozen=True)
class ITransformerConfig:
    """Configuration for a single iTransformer ablation variant."""
    # Architecture
    d_model: int = 32
    n_heads: int = 2
    e_layers: int = 1
    d_ff: int = 64
    dropout: float = 0.2
    use_norm: bool = True
    use_attention: bool = True  # Legacy flag: False maps to attention_mode="diagonal"
    attention_mode: str = "full"  # "full", "no_cross_target" (blocks target<->target, keeps calendar), or "diagonal"
    # Training
    lookback: int = 28
    epochs: int = 35
    batch_size: int = 16
    lr: float = 3e-3
    weight_decay: float = 1e-2
    loss: str = "mse"  # "mse" (official) or "huber"
    seed: int = 42
    # Data & Features
    history_window: str = "stable"  # "all", "stable", "recent120"
    use_calendar: bool = False
    use_business: bool = False
    use_macro: bool = False
    mode: str = "multivariate"  # "multivariate" (purchase, redeem) or "split_redeem" (purchase, consume, transfer)
    grouped: bool = False
    clean: bool = True
    transform: str = "direct"  # "direct", "resid_periodic", "resid_champion"
    base_only: bool = False  # Pure statistical base control
    holiday_alpha: float = 0.55

    def effective_attention_mode(self) -> str:
        if self.attention_mode != "full":
            return self.attention_mode
        return "full" if self.use_attention else "diagonal"

    def slice_history(self, df: pd.DataFrame) -> pd.DataFrame:
        if self.history_window == "all":
            return df
        if self.history_window == "stable":
            sub = df.loc[df.index >= STABLE_START]
            return sub if len(sub) >= 60 else df
        if self.history_window == "recent120":
            return df.tail(max(120, self.lookback + 35))
        raise ValueError(f"Unknown history_window: {self.history_window}")


def _build_torch_itransformer(
    seq_len: int,
    pred_len: int,
    n_targets: int,
    n_fut_covs: int,
    cfg: ITransformerConfig,
):
    """Construct faithful PyTorch iTransformer module (lazy torch import)."""
    import torch
    import torch.nn as nn

    class InvertedEncoderLayer(nn.Module):
        def __init__(self, d_model: int, n_heads: int, d_ff: int, dropout: float, attention_mode: str, n_targets: int):
            super().__init__()
            self.attention_mode = attention_mode
            self.n_targets = n_targets
            self.attn = nn.MultiheadAttention(d_model, n_heads, dropout=dropout, batch_first=True)
            self.norm1 = nn.LayerNorm(d_model)
            self.norm2 = nn.LayerNorm(d_model)
            self.drop = nn.Dropout(dropout)
            self.ffn = nn.Sequential(
                nn.Linear(d_model, d_ff),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(d_ff, d_model),
                nn.Dropout(dropout),
            )

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            n_tok = x.shape[1]
            attn_mask = None
            if self.attention_mode == "diagonal":
                # Exact diagonal mask: each variate token attends ONLY to itself
                attn_mask = torch.full((n_tok, n_tok), float("-inf"), device=x.device, dtype=x.dtype)
                attn_mask.fill_diagonal_(0.0)
            elif self.attention_mode == "no_cross_target":
                # Each target token attends to itself + all covariate tokens (j >= n_targets),
                # never to other target tokens; covariate tokens attend only to covariate tokens
                # so multi-layer encoders cannot leak target_i -> covariate -> target_j.
                attn_mask = torch.zeros((n_tok, n_tok), device=x.device, dtype=x.dtype)
                for i in range(min(self.n_targets, n_tok)):
                    for j in range(min(self.n_targets, n_tok)):
                        if i != j:
                            attn_mask[i, j] = float("-inf")
                if n_tok > self.n_targets:
                    attn_mask[self.n_targets :, : self.n_targets] = float("-inf")
            elif self.attention_mode != "full":
                raise ValueError(f"Unknown attention_mode: {self.attention_mode}")
            attn_out, _ = self.attn(x, x, x, attn_mask=attn_mask, need_weights=False)
            x = self.norm1(x + self.drop(attn_out))
            x = self.norm2(x + self.ffn(x))
            return x

    class OfficialITransformer(nn.Module):
        def __init__(self):
            super().__init__()
            self.seq_len = seq_len
            self.pred_len = pred_len
            self.n_targets = n_targets
            self.n_fut_covs = n_fut_covs
            self.use_norm = cfg.use_norm

            # Official DataEmbedding_inverted: maps each variate's L-step series -> d_model token
            self.past_embed = nn.Linear(seq_len, cfg.d_model)
            self.fut_embed = nn.Linear(pred_len, cfg.d_model) if n_fut_covs > 0 else None
            self.embed_drop = nn.Dropout(cfg.dropout)

            self.layers = nn.ModuleList(
                [
                    InvertedEncoderLayer(cfg.d_model, cfg.n_heads, cfg.d_ff, cfg.dropout, cfg.effective_attention_mode(), n_targets)
                    for _ in range(cfg.e_layers)
                ]
            )
            self.final_norm = nn.LayerNorm(cfg.d_model)
            self.projector = nn.Linear(cfg.d_model, pred_len, bias=True)

        def forward(self, x_past: torch.Tensor, x_fut: torch.Tensor | None = None) -> torch.Tensor:
            # x_past: (B, L, N_targets + M_past); x_fut: (B, S, M_fut) or None
            if self.use_norm:
                means = x_past.mean(dim=1, keepdim=True).detach()
                stdev = torch.sqrt(torch.var(x_past, dim=1, keepdim=True, unbiased=False) + 1e-5).detach()
                x_in = (x_past - means) / stdev
            else:
                means, stdev = None, None
                x_in = x_past

            # Invert: (B, L, V) -> (B, V, L) -> (B, V, d_model)
            tokens = self.past_embed(x_in.permute(0, 2, 1))
            if self.fut_embed is not None and x_fut is not None:
                fut_tokens = self.fut_embed(x_fut.permute(0, 2, 1))
                tokens = torch.cat([tokens, fut_tokens], dim=1)
            tokens = self.embed_drop(tokens)

            for layer in self.layers:
                tokens = layer(tokens)
            tokens = self.final_norm(tokens)

            # Project target variates only: (B, N_targets, d_model) -> (B, S, N_targets)
            dec_out = self.projector(tokens[:, : self.n_targets, :]).permute(0, 2, 1)
            if self.use_norm and means is not None and stdev is not None:
                dec_out = dec_out * stdev[:, :, : self.n_targets] + means[:, :, : self.n_targets]
            return dec_out

    return OfficialITransformer()


def count_model_parameters(
    seq_len: int,
    pred_len: int,
    n_targets: int,
    n_fut_covs: int,
    cfg: ITransformerConfig,
) -> int:
    """Return exact trainable parameter count for a given iTransformer configuration."""
    if cfg.base_only:
        return 0
    model = _build_torch_itransformer(seq_len, pred_len, n_targets, n_fut_covs, cfg)
    return int(sum(p.numel() for p in model.parameters() if p.requires_grad))


class ITransformerForecaster:
    """Point-in-time PyTorch iTransformer forecaster compatible with `src.data.reference` panels."""

    def __init__(self, config: ITransformerConfig, macro_df: pd.DataFrame | None = None):
        self.config = config
        self.macro_df = macro_df
        self.last_train_stats: dict[str, Any] = {}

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
                hb, fb = causal_forward_periodic_base(
                    s_full, hist_cal_full, fut_cal, seg_df.index, holiday_alpha=self.config.holiday_alpha
                )
                hb_arr = hb.to_numpy(dtype=float)
                with np.errstate(invalid="ignore", divide="ignore"):
                    mat[idx] = np.where(
                        np.isfinite(hb_arr),
                        np.clip(np.log(np.maximum(s.to_numpy(dtype=float), 1.0) / np.maximum(hb_arr, 1.0)), -1.5, 1.5),
                        np.nan,
                    )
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

    def _build_covariate_arrays(
        self,
        seg_full: pd.DataFrame,
        seg_df: pd.DataFrame,
        hist_cal: pd.DataFrame,
        fut_cal: pd.DataFrame,
        target_cols: list[str],
    ) -> tuple[np.ndarray | None, np.ndarray | None]:
        """Build strictly causal past covariate matrix (T, M_past) and future calendar matrix (T+H, M_fut)."""
        past_parts: list[np.ndarray] = []
        cutoff = seg_df.index[-1]

        if self.config.use_business:
            for col in PAST_BUSINESS_COLS:
                if col in target_cols or col not in seg_df.columns:
                    continue
                vals = seg_df[col].to_numpy(dtype=float)
                if col != "users":
                    vals = vals / SCALE
                else:
                    vals = vals / 10000.0
                past_parts.append(vals[:, None])

        if self.config.use_macro and self.macro_df is not None and not self.macro_df.empty:
            aligned = align_macro_strictly_past(self.macro_df, seg_full.index, seg_df.index, cutoff)
            cols_present = [c for c in MACRO_COLS if c in aligned.columns]
            if cols_present:
                past_parts.append(aligned[cols_present].to_numpy(dtype=float))

        past_cov = np.hstack(past_parts) if past_parts else None
        cal_all = _build_calendar_matrix(pd.concat([hist_cal, fut_cal])) if self.config.use_calendar else None
        return past_cov, cal_all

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
        past_cov: np.ndarray | None,
        cal_all: np.ndarray | None,
        horizon: int,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        C, T = mat.shape
        if self.config.base_only:
            return np.zeros((C, horizon), dtype=float), {
                "param_count": 0, "train_samples": 0, "final_loss": 0.0, "cpu_seconds": 0.0
            }

        import torch
        import torch.nn as nn

        t0 = time.perf_counter()
        torch.manual_seed(self.config.seed)
        np.random.seed(self.config.seed)
        torch.set_num_threads(2)

        L = min(self.config.lookback, max(7, T - horizon - 5))
        n_possible = T - L - horizon + 1
        if n_possible < 5:
            fb = np.nan_to_num(mat[:, -7:], nan=0.0).mean(axis=1, keepdims=True)
            return np.repeat(fb, horizon, axis=1), {
                "param_count": 0, "train_samples": 0, "final_loss": 0.0, "cpu_seconds": 0.0
            }

        # Standardize past covariates strictly on historical window (<= cutoff)
        if past_cov is not None:
            p_mu = past_cov.mean(axis=0, keepdims=True)
            p_sd = np.where(past_cov.std(axis=0, keepdims=True) < 1e-6, 1.0, past_cov.std(axis=0, keepdims=True))
            past_cov_norm = (past_cov - p_mu) / p_sd
            full_past = np.hstack([mat.T, past_cov_norm])  # (T, C + M_past)
        else:
            full_past = mat.T  # (T, C)

        X_past_list, Y_list, X_fut_list = [], [], []
        for i in range(n_possible):
            xw = full_past[i : i + L]
            yw = mat[:, i + L : i + L + horizon].T  # (H, C)
            if not (np.isfinite(xw).all() and np.isfinite(yw).all()):
                continue
            X_past_list.append(xw)
            Y_list.append(yw)
            if cal_all is not None:
                X_fut_list.append(cal_all[i + L : i + L + horizon])

        if len(X_past_list) < 5:
            return np.zeros((C, horizon), dtype=float), {
                "param_count": 0, "train_samples": len(X_past_list), "final_loss": 0.0, "cpu_seconds": 0.0
            }

        X_tr = torch.tensor(np.asarray(X_past_list, dtype=np.float32))  # (N, L, V)
        Y_tr = torch.tensor(np.asarray(Y_list, dtype=np.float32))  # (N, H, C)
        F_tr = torch.tensor(np.asarray(X_fut_list, dtype=np.float32)) if cal_all is not None else None
        n_fut = F_tr.shape[-1] if F_tr is not None else 0

        model = _build_torch_itransformer(L, horizon, C, n_fut, self.config)
        param_count = int(sum(p.numel() for p in model.parameters() if p.requires_grad))

        optimizer = torch.optim.AdamW(model.parameters(), lr=self.config.lr, weight_decay=self.config.weight_decay)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(self.config.epochs, 1))
        criterion = nn.HuberLoss(delta=0.15) if self.config.loss == "huber" else nn.MSELoss()

        n_samples = X_tr.shape[0]
        bs = min(self.config.batch_size, n_samples)
        model.train()
        final_loss = 0.0
        for _ in range(self.config.epochs):
            perm = torch.randperm(n_samples)
            ep_loss = 0.0
            n_batches = 0
            for start in range(0, n_samples, bs):
                idx = perm[start : start + bs]
                xb = X_tr[idx]
                yb = Y_tr[idx]
                fb = F_tr[idx] if F_tr is not None else None
                optimizer.zero_grad(set_to_none=True)
                out = model(xb, fb)
                loss = criterion(out, yb)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                ep_loss += float(loss.item())
                n_batches += 1
            scheduler.step()
            final_loss = ep_loss / max(n_batches, 1)

        model.eval()
        with torch.no_grad():
            x_te = torch.tensor(np.nan_to_num(full_past[T - L : T], nan=0.0)[None, :, :], dtype=torch.float32)
            f_te = torch.tensor(cal_all[T : T + horizon][None, :, :], dtype=torch.float32) if cal_all is not None else None
            pred_t = model(x_te, f_te)[0].cpu().numpy().T  # (C, H)

        stats = {
            "param_count": param_count,
            "train_samples": int(n_samples),
            "final_loss": round(final_loss, 6),
            "cpu_seconds": round(time.perf_counter() - t0, 4),
        }
        return pred_t.astype(float), stats

    def predict(self, panel: pd.DataFrame, dates: pd.DatetimeIndex) -> tuple[pd.DataFrame, pd.DataFrame]:
        """Train point-in-time iTransformer on `panel` (<= cutoff) and forecast `dates`."""
        hist_cal_full, fut_cal = calendar_inputs(panel, dates)
        horizon = len(dates)
        target_cols = ["purchase", "consume", "transfer"] if self.config.mode == "split_redeem" else ["purchase", "redeem"]
        segments = list(panel.index.get_level_values("segment").unique())

        total_purchase = np.zeros(horizon, dtype=float)
        total_redeem = np.zeros(horizon, dtype=float)
        detail_cols: dict[str, np.ndarray] = {}
        seg_stats: list[dict[str, Any]] = []

        for seg in segments:
            seg_full = panel.xs(seg, level="segment").sort_index()
            seg_df = self.config.slice_history(seg_full)
            hist_cal = hist_cal_full.loc[seg_df.index]

            mat, fut_bases = self._prepare_targets(seg_full, seg_df, hist_cal_full, fut_cal, target_cols)
            past_cov, cal_all = self._build_covariate_arrays(seg_full, seg_df, hist_cal, fut_cal, target_cols)

            preds_seg, stats = self._fit_and_predict_segment(mat, past_cov, cal_all, horizon)
            seg_stats.append(stats)

            for idx, col in enumerate(target_cols):
                val = self._invert(preds_seg[idx], fut_bases[col])
                detail_cols[f"{seg}_{col}"] = val
                if col == "purchase":
                    total_purchase += val
                elif col in ("redeem", "consume", "transfer"):
                    total_redeem += val

        self.last_train_stats = {
            "param_count": sum(s["param_count"] for s in seg_stats),
            "train_samples": sum(s["train_samples"] for s in seg_stats),
            "final_loss": round(float(np.mean([s["final_loss"] for s in seg_stats])), 6),
            "cpu_seconds": round(sum(s["cpu_seconds"] for s in seg_stats), 4),
        }

        pred = pd.DataFrame({"purchase": total_purchase, "redeem": total_redeem}, index=dates)
        pred.index.name = "report_date"
        detail = pd.DataFrame(detail_cols, index=dates)
        detail.index.name = "report_date"
        return pred, detail
