"""Tree–Neural Ensemble for redemption, rebuilt from the project's V1 recipe.

NLinear follows Zeng et al. (AAAI 2023). MiniSOFTS adapts Han et al.
(NeurIPS 2024) with uniform core aggregation. The historical V1 script is
not required. Fit the frozen configurations using pre-issue data only.
"""

import numpy as np
import pandas as pd
import torch
from torch import nn

from src.features.calendar import build_calendar
from src.models.chuanyu_reconstructed import HOLIDAY_SPANS_2014, P_COL, R_COL

SEED = 42
DAY = pd.Timedelta(days=1)
HOLIDAY_GROUPS = tuple(pd.date_range(start, periods=4) for start in
                       ("2014-04-05", "2014-05-31", "2014-09-06"))
SUNDAY_MAKEUP = pd.to_datetime(["2014-05-04", "2014-09-28"])


def calendar_matrix(index):
    # V1's known-event table ended after Mid-Autumn, including when it looked ahead seven days.
    cal = build_calendar(index[0] - 7 * DAY, min(index[-1] + 7 * DAY, pd.Timestamp("2014-09-30")))
    calendar = cal.set_index("report_date")
    holiday_dates = calendar.index[calendar.is_holiday]
    makeup_dates = calendar.index[calendar.is_makeup_workday]
    weekday, day = index.weekday, index.day
    holiday, makeup = index.isin(holiday_dates), index.isin(makeup_dates)
    weekend = weekday >= 5
    work = (~weekend & ~holiday) | makeup
    ahead, behind = (np.full(len(index), 7) for _ in range(2))
    for lag in range(7, 0, -1):
        ahead[(index + lag * DAY).isin(holiday_dates)] = lag
        behind[(index - lag * DAY).isin(holiday_dates)] = lag
    return np.column_stack((weekday, day, holiday, makeup, weekend, work,
                            (weekday == 0) & holiday, day <= 3, (day >= 10) & (day <= 20), day >= 26,
                            np.sin(2 * np.pi * weekday / 7), np.cos(2 * np.pi * weekday / 7),
                            np.sin(2 * np.pi * day / 31), np.cos(2 * np.pi * day / 31),
                            ahead, behind, (behind == 1) & ~holiday))


def periodic_level(series, dates):
    weekday = series.index.weekday
    clipped = series.astype(float).copy()
    for day in range(7):
        subset = clipped.loc[weekday == day]
        if len(subset) >= 5:
            clipped.loc[weekday == day] = subset.clip(*subset.quantile([.05, .95]))
    # Retain V1's calendar-year/ISO-week grouping at year boundaries.
    week = series.index.year * 100 + series.index.isocalendar().week.to_numpy(dtype=int)
    relative = clipped / clipped.groupby(week).transform("mean").clip(lower=1)
    factors = relative.groupby(weekday).median()
    factors /= factors.mean()
    weekday_value = factors.loc[weekday].to_numpy()
    day_level = clipped.groupby(series.index.day).median() / pd.Series(weekday_value, index=series.index).groupby(series.index.day).mean()
    return (day_level.reindex(dates.day).fillna(day_level.median()).to_numpy()
            * factors.loc[dates.weekday].to_numpy()), factors


class NLinear(nn.Module):
    def __init__(self):
        super().__init__()
        self.linear = nn.Linear(28, 30)

    def forward(self, values):
        last = values[:, -1:, :].detach()
        return self.linear((values - last).transpose(1, 2)).transpose(1, 2) + last


class MiniSOFTS(nn.Module):
    def __init__(self):
        super().__init__()
        self.embed = nn.Linear(28, 32)
        self.aggregate = nn.Sequential(nn.Linear(32, 16), nn.GELU())
        self.merge = nn.Sequential(nn.Linear(48, 32), nn.GELU(), nn.Dropout(.2))
        self.readout = nn.Linear(32, 30)

    def forward(self, values):
        average = values.mean(dim=1, keepdim=True)
        scale = values.std(dim=1, keepdim=True) + 1e-5
        tokens = self.embed(((values - average) / scale).transpose(1, 2))
        core = self.aggregate(tokens).mean(dim=1, keepdim=True).expand(-1, tokens.size(1), -1)
        fused = tokens + self.merge(torch.cat((tokens, core), dim=-1))
        return self.readout(fused).transpose(1, 2) * scale + average


def fit_neural(values, network_factory, epochs, lr, decay, log):
    windows = np.lib.stride_tricks.sliding_window_view(values, 58, axis=0).transpose(0, 2, 1)
    x = torch.tensor(windows[:, :28].copy(), dtype=torch.float32)
    y = torch.tensor(windows[:, 28:].copy(), dtype=torch.float32)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(SEED)
        net = network_factory()
        opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=decay)
        for epoch in range(epochs):
            opt.zero_grad()
            loss = nn.functional.l1_loss(net(x), y)
            loss.backward()
            if epoch in (0, epochs // 2 - 1, epochs - 1):
                log.append(dict(model=network_factory.__name__, seed=SEED, step=epoch + 1,
                                rows=len(x), loss=loss.item()))
            opt.step()
        net.eval()
        with torch.no_grad():
            return net(torch.tensor(values[-28:][None], dtype=torch.float32))[0, :, 1].numpy()


def calibrate_tne(truth, train_base, dates, base, raw):
    ratios = pd.Series(truth.to_numpy() / np.maximum(train_base, 1), index=truth.index)
    adjusted = pd.Series(raw.copy(), index=dates)
    for peers in (*zip(*HOLIDAY_GROUPS, strict=True), SUNDAY_MAKEUP):
        past = ratios.reindex(peers).dropna()
        future = dates.isin(peers)
        if len(past):
            adjusted.loc[future] = .45 * adjusted.loc[future] + .55 * base[future] * past.median()
    return adjusted.clip(lower=0).to_numpy()


def predict_tne(daily, dates, log):
    import lightgbm as lgb
    from catboost import CatBoostRegressor

    before = daily.loc[daily.index < dates[0]]
    tab = before.loc["2014-03-01":, R_COL].astype(float)
    neural = before.loc["2014-01-01":, [P_COL, R_COL]].astype(float)
    if len(dates) != 30 or len(neural) < 58 or neural.le(0).any().any():
        raise ValueError("TNE 需要 30 天预测跨度和足够的正历史金额")
    history_base, _ = periodic_level(tab, tab.index)
    future_base, factors = periodic_level(tab, dates)
    c_train, c_future = calendar_matrix(tab.index), calendar_matrix(dates)
    mean = max(tab.mean(), 1.0)
    recent_train = tab.shift(30).rolling(28, min_periods=7).mean().div(mean).fillna(1)
    recent_future = np.full(len(dates), tab.tail(28).mean() / mean)
    x_train = np.column_stack((c_train, np.log(history_base), factors.loc[tab.index.weekday], recent_train))
    x_future = np.column_stack((c_future, np.log(future_base), factors.loc[dates.weekday], recent_future))
    cat = CatBoostRegressor(loss_function="MAE", iterations=150, learning_rate=.04, depth=3,
                            l2_leaf_reg=5, random_seed=SEED, verbose=False, allow_writing_files=False,
                            thread_count=2)
    cat.fit(x_train, np.log(tab / history_base))
    p_cat = future_base * np.exp(cat.predict(x_future).clip(-.4, .4))
    light = lgb.LGBMRegressor(objective="mae", n_estimators=80, learning_rate=.05, max_depth=3,
                              num_leaves=7, min_child_samples=8, subsample=.8, colsample_bytree=.8,
                              random_state=SEED, verbosity=-1, n_jobs=2)
    light.fit(c_train, tab)
    p_light = light.booster_.predict(c_future, num_threads=2)
    p_linear = np.exp(fit_neural(np.log(neural.to_numpy()), NLinear, 150, .01, .01, log))
    base_p, _ = periodic_level(before.loc["2014-03-01":, P_COL], neural.index)
    base_r, _ = periodic_level(tab, neural.index)
    log_residual = np.log(neural.to_numpy() / np.column_stack((base_p, base_r)))
    covariates = calendar_matrix(neural.index)[:, [5, 2, 10, 11]]
    log_softs = fit_neural(np.column_stack((log_residual, covariates)), MiniSOFTS, 120, .005, .02, log)
    model_mean = .25 * (p_cat + p_light + p_linear + future_base * np.exp(log_softs.clip(-.4, .4)))
    log.extend([dict(model="CatBoost", seed=SEED, step=cat.tree_count_, rows=len(tab),
                     loss=cat.get_evals_result()["learn"]["MAE"][-1]),
                dict(model="LightGBM", seed=SEED, step=light.n_estimators_, rows=len(tab),
                     loss=float(np.mean(np.abs(light.booster_.predict(c_train, num_threads=2) - tab))))])
    return pd.DataFrame({
        "catboost": p_cat, "lightgbm": p_light, "nlinear": p_linear,
        "minisofts": future_base * np.exp(log_softs.clip(-.4, .4)),
        "equal_mean": model_mean,
        "tne": calibrate_tne(tab, history_base, dates, future_base, model_mean),
    }, index=dates)


def apply_whc(daily, dates, tne):
    cutoff = dates[0] - DAY
    series = daily.loc[:cutoff, R_COL]
    holidays = pd.DatetimeIndex([day for a, b in HOLIDAY_SPANS_2014 for day in pd.date_range(a, b)])
    ratios = []
    for date in holidays.intersection(series.loc["2014-04-01":].index):
        mean = float(series.loc[date - 28 * DAY:date - DAY].mean())
        if mean > 0:
            ratios.append(float(series.loc[date]) / mean)
    output = tne.astype(float, copy=True)
    if ratios:
        estimated = float(np.median(ratios)) * float(series.loc[cutoff - 27 * DAY:cutoff].mean())
        mask = dates.isin(holidays) & (dates.weekday < 5)
        output[mask] = .25 * output[mask] + .75 * estimated
    return np.maximum(output, 1)
