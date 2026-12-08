"""CAHE course delivery CLI: independent forecasting, neural training, validation, and release replay."""

import argparse
import csv
import io
from pathlib import Path
import re
from tempfile import NamedTemporaryFile

import numpy as np
import pandas as pd
import torch

from cahe.calendar import build_calendar
from cahe.cp import predict_ols
from cahe.data import (
    MACRO,
    TARGETS,
    load_daily,
    weekday_mean_mature,
    weekday_mean_recent28,
)
from cahe.neural import (
    DEFAULT_STEPS,
    model_inputs,
    predict_purchase,
    predict_purchase_from_states,
    train_purchase_networks,
)
from cahe.tne import apply_whc, predict_tne

ROOT = Path(__file__).resolve().parent
RELEASE_DIR = ROOT / "release"
ARCHIVED_SUBMISSION = RELEASE_DIR / "final_mech1_neural_pair_P10.csv"
DEFAULT_WEIGHTS = ROOT / "weights/purchase.pt"
SEPTEMBER = pd.date_range("2014-09-01", periods=30)
PROTECTED_FLAGS = ["is_holiday", "is_makeup_workday", "is_pre_holiday", "is_post_holiday"]
AMOUNT = re.compile(r"[0-9]+(?:\.[0-9]+)?")


def inspect_csv(data, *, template=False):
    if not data.endswith(b"\n"):
        raise ValueError("CSV 必须以 LF 换行结尾")
    rows = list(csv.reader(io.StringIO(data.decode("ascii"), newline=""), strict=True))
    expected = list(SEPTEMBER.strftime("%Y%m%d"))
    expected = expected[: len(rows)] if template else expected
    if (
        not rows
        or len(rows) > 30
        or any(len(row) != 3 for row in rows)
        or [row[0] for row in rows] != expected
        or any(not AMOUNT.fullmatch(amount) for row in rows for amount in row[1:])
    ):
        raise ValueError("CSV 日期范围、表头、列序或非负金额检查失败")
    if not np.isfinite([[float(amount) for amount in row[1:]] for row in rows]).all():
        raise ValueError("CSV 含 NaN 或 Inf")


def calendar_protection(dates):
    return build_calendar(dates[0], dates[-1])[PROTECTED_FLAGS].any(axis=1).to_numpy()


def predict_purchase_branches(daily, dates, device, *, weight_path=DEFAULT_WEIGHTS, weights=None):
    ols = predict_ols(daily, dates)
    if weights is not None:
        inverted, mlp = predict_purchase_from_states(daily, dates, weights, device=device)
    else:
        inverted, mlp = predict_purchase(daily, dates, weight_path, device=device)
    return ols, (inverted + mlp) / 2


def fuse(ols, pair, protected):
    return np.where(protected, ols, 0.9 * ols + 0.1 * pair)


def replay_release(daily, ols, pair, protected):
    """Restore archived intermediate precision after verifying real-time purchase inference."""
    with (RELEASE_DIR / "components.tsv").open(encoding="ascii", newline="") as stream:
        rows = list(csv.DictReader(stream, delimiter="\t"))
    if [row["date"] for row in rows] != list(SEPTEMBER.strftime("%Y%m%d")):
        raise ValueError("归档中间量缺失日期")
    p_ref = [row["cp_ols"] for row in rows]
    pair_ref = [row["neural_pair_on_ordinary_days"] for row in rows]
    ols_ref = np.array(p_ref, dtype=float)
    ordinary = ~protected
    archived_pair = np.array([float(text) for text in np.array(pair_ref)[ordinary]])
    np.testing.assert_allclose(ols, ols_ref, rtol=1e-10, atol=0, err_msg="实时 CP-OLS 与归档值不一致")
    np.testing.assert_allclose(
        pair[ordinary], archived_pair, rtol=1e-6, atol=0, err_msg="神经推理结果与归档值不一致"
    )
    stable_pair = pair.copy()
    stable_pair[ordinary] = archived_pair
    purchase = fuse(ols_ref, stable_pair, protected).astype(str)
    purchase[protected] = np.array(p_ref)[protected]
    tne = np.array([int(row["tne_before_whc"]) for row in rows], dtype=np.int64)
    redeem = apply_whc(daily, SEPTEMBER, tne)
    return purchase, redeem


def model_forecast(daily, dates, device, *, weight_path=DEFAULT_WEIGHTS, weights=None):
    """Run independent end-to-end CAHE forecast (CP-OLS + neural purchase pair + refitted TNE + WHC)."""
    ols, pair = predict_purchase_branches(
        daily, dates, device, weight_path=weight_path, weights=weights
    )
    purchase = fuse(ols, pair, calendar_protection(dates))
    redeem = apply_whc(daily, dates, np.rint(predict_tne(daily, dates)))
    return np.column_stack((purchase, redeem))


def validate(daily, device, *, weight_path=DEFAULT_WEIGHTS):
    """Run 2014-08-01~30 historical validation with B3/mature weekday baselines and leakage check."""
    dates = pd.date_range("2014-08-01", periods=30)
    past = daily.loc[:"2014-07-31"].copy()
    distorted = daily.copy()
    distorted.loc[dates, TARGETS + MACRO] *= 7

    b3_recent28 = weekday_mean_recent28(past, dates)
    b_mature = weekday_mean_mature(past, dates)
    np.testing.assert_array_equal(b3_recent28, weekday_mean_recent28(distorted, dates))
    np.testing.assert_array_equal(b_mature, weekday_mean_mature(distorted, dates))
    np.testing.assert_array_equal(predict_ols(past, dates), predict_ols(distorted, dates))
    for clean, changed in zip(model_inputs(past, dates), model_inputs(distorted, dates), strict=True):
        np.testing.assert_array_equal(clean, changed)
    tne = predict_tne(past, dates)
    np.testing.assert_array_equal(tne, predict_tne(distorted, dates))

    ols, pair = predict_purchase_branches(past, dates, device, weight_path=weight_path)
    cahe_pred = np.column_stack(
        (fuse(ols, pair, calendar_protection(dates)), apply_whc(past, dates, np.rint(tne)))
    )
    np.testing.assert_array_equal(cahe_pred[:, 1], apply_whc(distorted, dates, np.rint(tne)))

    truth = daily.loc[dates, TARGETS].to_numpy()
    print(f"历史验证区间：2014-08-01 至 2014-08-30（训练截止 2014-07-31，神经权重：{weight_path}）")
    print("未来数据扰动检查通过（验证期交易额与利率放大 7 倍后预测输出不变）。")
    for name, prediction in (
        ("B3 最近 28 日同星期均值", b3_recent28),
        ("4 月起同星期均值", b_mature),
        ("CAHE 全模型（重拟合 TNE）", cahe_pred),
    ):
        purchase, redeem = (np.abs(prediction - truth) / np.maximum(np.abs(truth), 1)).mean(axis=0)
        print(f"{name:<22} 申购 {purchase:.4%}  赎回 {redeem:.4%}  加权相对误差 {0.45 * purchase + 0.55 * redeem:.4%}")


def write_csv(path, data):
    if path.resolve() == ARCHIVED_SUBMISSION.resolve():
        raise ValueError("输出路径不能覆盖归档的历史提交文件")
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, delete=False) as stream:
        staged = Path(stream.name)
        try:
            stream.write(data)
            stream.close()
            staged.replace(path)
        finally:
            stream.close()
            staged.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/raw"), help="原始天池数据目录")
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="预测 CSV 输出路径（默认：model/train 写入 outputs/cahe_model_forecast.csv，release 写入 outputs/cahe_release_repro.csv）",
    )
    parser.add_argument(
        "--mode",
        choices=("model", "train", "release"),
        default="model",
        help="model：独立模型预测（默认）；train：从原始数据重新训练神经权重并预测；release：复现已归档的 157.1242 提交",
    )
    parser.add_argument(
        "--issue-date",
        default="2014-09-01",
        help="train 模式下的预测起报日期（YYYY-MM-DD，默认 2014-09-01；可设为 2014-08-01 用于历史验证）",
    )
    parser.add_argument(
        "--weights",
        type=Path,
        default=DEFAULT_WEIGHTS,
        help="加载或保存申购神经网络权重的路径",
    )
    parser.add_argument(
        "--steps",
        type=int,
        default=DEFAULT_STEPS,
        help="train 模式下每个随机种子的梯度更新步数（默认 80）",
    )
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--validate", action="store_true", help="运行 2014 年 8 月 30 天历史验证与防泄漏检查")
    args = parser.parse_args()

    if args.output is None:
        args.output = (
            Path("outputs/cahe_release_repro.csv")
            if args.mode == "release"
            else Path("outputs/cahe_model_forecast.csv")
        )
    if not args.validate and args.output.resolve().is_relative_to(args.data.resolve()):
        parser.error("输出路径必须位于原始数据目录之外")

    torch.set_num_threads(2)
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA 不可用，请使用 CPU 或安装 CUDA 版 PyTorch")

    if args.validate:
        daily = load_daily(args.data, pd.Timestamp("2014-08-31"))
        validate(daily, args.device, weight_path=args.weights)
        return

    if args.mode == "train":
        issue_ts = pd.Timestamp(args.issue_date)
        issue_dates = pd.date_range(issue_ts, periods=30)
        cutoff = issue_ts - pd.Timedelta(days=1)
        if cutoff > pd.Timestamp("2014-08-31"):
            parser.error("起报截止日超出历史数据范围（最晚 2014-08-31）")
        daily = load_daily(args.data, cutoff)
        if args.weights.resolve() == DEFAULT_WEIGHTS.resolve():
            save_weights = Path(f"outputs/trained_purchase_{issue_ts.strftime('%Y-%m-%d')}.pt")
        else:
            save_weights = args.weights
        trained = train_purchase_networks(
            daily, issue_dates, steps=args.steps, device=args.device, save_path=save_weights
        )
        print(f"起报日 {issue_ts.strftime('%Y-%m-%d')} 的 5 种子申购神经网络权重已保存至 {save_weights}")
        if issue_ts != pd.Timestamp("2014-09-01"):
            print(f"可使用以下验证命令评估新权重：python main.py --validate --weights {save_weights}")
            return
        purchase, redeem = model_forecast(daily, SEPTEMBER, args.device, weights=trained).T
    else:
        daily = load_daily(args.data, pd.Timestamp("2014-08-31"))
        template_path = args.data / "comp_predict_table.csv"
        if template_path.exists():
            inspect_csv(template_path.read_bytes(), template=True)
        if args.mode == "release":
            ols, pair = predict_purchase_branches(daily, SEPTEMBER, args.device, weight_path=args.weights)
            purchase, redeem = replay_release(daily, ols, pair, calendar_protection(SEPTEMBER))
        else:
            purchase, redeem = model_forecast(daily, SEPTEMBER, args.device, weight_path=args.weights).T

    data = "".join(
        f"{d},{p},{r}\n" for d, p, r in zip(SEPTEMBER.strftime("%Y%m%d"), purchase, redeem, strict=True)
    ).encode("ascii")
    inspect_csv(data)
    if b"\r" in data:
        raise ValueError("输出 CSV 必须使用 LF 换行")
    if args.mode == "release" and data != ARCHIVED_SUBMISSION.read_bytes():
        raise ValueError("release 模式生成的 CSV 与归档原件不一致")
    write_csv(args.output, data)
    print(f"预测结果已写入 {args.output}")


if __name__ == "__main__":
    main()
