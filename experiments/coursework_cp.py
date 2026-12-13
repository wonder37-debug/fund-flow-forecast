"""Independent calendar regression and nested correction, refit from transactions at every origin."""
import argparse
from pathlib import Path

import pandas as pd
from sklearn.linear_model import LinearRegression

from experiments.coursework_hybrid import read_history
from src.models.cahe_learning import ForwardSearch, check_inputs
from src.models.cahe_purchase_huber import CONFIG, predict_purchase_pair
from src.models.chuanyu_reconstructed import P_COL, R_COL, prepare_chuanyu_window
from src.submission import SUBMISSION_DATES, read_sample


def cp_base(past, dates):
    check_inputs(past, dates)
    history = past.set_axis([P_COL, R_COL], axis=1)
    cutoff = history.index[-1]
    pair, fit = predict_purchase_pair(history, cutoff=cutoff, pred_dates=dates)
    if not fit.converged:
        raise ValueError(f"CP-Huber failed at {cutoff}: {fit.status}")
    train, test = prepare_chuanyu_window(history, cutoff=cutoff, pred_dates=dates, config=CONFIG)
    cols = list(CONFIG.redeem_features)
    model = LinearRegression().fit(train[cols].astype(float), train[R_COL])
    pred = pd.DataFrame({"purchase": pair.cp_huber, "redeem": model.predict(test[cols].astype(float))},
                        index=dates)
    return pred.round().astype("int64")


def preserve_total(base, prediction):
    """Learn the daily allocation while keeping the CP budget exactly, down to the cent."""
    if (not base.index.equals(prediction.index) or not base.columns.equals(prediction.columns)
            or prediction.le(0).any().any() or base.le(0).any().any()):
        raise ValueError("Expected aligned positive forecasts")
    amount = prediction.div(prediction.sum()).mul(base.sum())
    allocated = amount.astype("int64")
    for col, count in (base.sum() - allocated.sum()).items():
        missing = (amount[col] - allocated[col]).nlargest(int(count)).index
        allocated.loc[missing, col] += 1
    if not allocated.sum().equals(base.sum()):
        raise ArithmeticError("Allocation failed to preserve totals")
    return allocated


def run(out, raw=None, weekly=False):
    if out.exists():
        raise FileExistsError(out)
    history = read_history(raw)
    model = ForwardSearch()
    monthly = pd.date_range("2014-05-01", "2014-08-01", freq="MS")
    rolling = pd.date_range(end="2014-08-02", periods=7, freq="7D") if weekly else []
    choices, daily, fits = [], [], []
    for issue in [*monthly, *rolling, SUBMISSION_DATES[0]]:
        dates = pd.date_range(issue, periods=30)
        past = history.loc[history.index < issue]
        actual = history.loc[dates] if issue in monthly else None
        bank, params, count, size = model.predict(past, cp_base(past, dates), actual=actual)
        for method in ("residual", "hybrid", "hybrid_purchase", "hybrid_redeem", "hybrid_lgbm"):
            bank["allocation_" + method] = preserve_total(bank["base"], bank[method])
        fits.append(dict(issue=issue, train_rows=size, estimator_fits=count))
        choices.extend(dict(issue=issue, **r) for r in params)
        daily.extend(frame.rename_axis("date").reset_index().assign(issue=issue, method=name)
                     for name, frame in bank.items())
        print("Completed", issue.date(), flush=True)
    out.mkdir(parents=True)
    for name, frame in [("parameters", pd.DataFrame(choices)), ("fits", pd.DataFrame(fits)),
                        ("predictions", pd.concat(daily))]:
        frame.to_csv(out / f"{name}.csv", index=False, lineterminator="\n")
    for name, frame in bank.items():
        path = out / f"coursework_cp_{name}.csv"
        frame.to_csv(path, header=False, date_format="%Y%m%d", lineterminator="\n")
        if read_sample(path) != 30:
            raise ValueError(f"Invalid output {path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--raw", type=Path)
    parser.add_argument("--weekly", action="store_true", help="Also evaluate overlapping 30-day windows")
    args = parser.parse_args()
    run(args.out, args.raw, args.weekly)
