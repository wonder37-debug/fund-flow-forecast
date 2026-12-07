"""Generate or validate the CAHE course delivery."""

import argparse
import csv
from hashlib import sha256
import io
from pathlib import Path
import re
from tempfile import NamedTemporaryFile

import numpy as np
import pandas as pd
import torch

from cahe.calendar import build_calendar
from cahe.cp import predict_ols
from cahe.data import MACRO, TARGETS, load_daily, weekday_mean
from cahe.neural import model_inputs, predict_purchase
from cahe.tne import apply_whc, predict_tne

ROOT = Path(__file__).resolve().parent
RELEASE = ROOT / "release"
CHAMPION = RELEASE / "final_mech1_neural_pair_P10.csv"
CHAMPION_SHA256 = "98e645b44519404a2790536519a61a74327971aa92d3b6aae7a2f96fe759138a"
SEPTEMBER = pd.date_range("2014-09-01", periods=30)
PROTECTED_FLAGS = ["is_holiday", "is_makeup_workday", "is_pre_holiday", "is_post_holiday"]
AMOUNT = re.compile(r"[0-9]+(?:\.[0-9]+)?")


def inspect_csv(data, *, template=False):
    if not data.endswith(b"\n"):
        raise ValueError("CSV 必须以换行结尾")
    rows = list(csv.reader(io.StringIO(data.decode("ascii"), newline=""), strict=True))
    expected = list(SEPTEMBER.strftime("%Y%m%d"))
    expected = expected[:len(rows)] if template else expected
    if (not rows or len(rows) > 30 or any(len(row) != 3 for row in rows)
            or [row[0] for row in rows] != expected
            or any(not AMOUNT.fullmatch(amount) for row in rows for amount in row[1:])):
        raise ValueError("CSV 日期范围、表头、列序或非负金额检查失败")
    if not np.isfinite([[float(amount) for amount in row[1:]] for row in rows]).all():
        raise ValueError("CSV 含 NaN/Inf")


def calendar_protection(dates):
    return build_calendar(dates[0], dates[-1])[PROTECTED_FLAGS].any(axis=1).to_numpy()


def predict_purchase_branches(daily, dates, device):
    ols = predict_ols(daily, dates)
    inverted, mlp = predict_purchase(daily, dates, ROOT / "weights/purchase.pt", device)
    return ols, (inverted + mlp) / 2


def fuse(ols, pair, protected):
    return np.where(protected, ols, .9 * ols + .1 * pair)


def replay_release(daily, ols, pair, protected):
    """Restore published intermediate precision after genuine purchase inference."""
    with (RELEASE / "components.tsv").open(encoding="ascii", newline="") as stream:
        rows = list(csv.DictReader(stream, delimiter="\t"))
    if [row["date"] for row in rows] != list(SEPTEMBER.strftime("%Y%m%d")):
        raise ValueError("冻结中间量缺失日期")
    p_ref = [row["cp_ols"] for row in rows]
    pair_ref = [row["neural_pair_on_ordinary_days"] for row in rows]
    ols_ref = np.array(p_ref, dtype=float)
    ordinary = ~protected
    archived_pair = np.array([float(text) for text in np.array(pair_ref)[ordinary]])
    # CPU/CUDA and LAPACK produce tiny numeric differences. A larger difference is an input error.
    np.testing.assert_allclose(ols, ols_ref, rtol=1e-10, atol=0, err_msg="实时 CP-OLS 与冻结值不同")
    np.testing.assert_allclose(pair[ordinary], archived_pair, rtol=1e-6, atol=0,
                               err_msg="权重推理与冻结神经组合值不同")
    stable_pair = pair.copy()
    stable_pair[ordinary] = archived_pair
    purchase = fuse(ols_ref, stable_pair, protected).astype(str)
    purchase[protected] = np.array(p_ref)[protected]
    tne = np.array([int(row["tne_before_whc"]) for row in rows], dtype=np.int64)
    redeem = apply_whc(daily, SEPTEMBER, tne)
    print(f"申购实时推理已核对。CP-OLS 最大相对差 {max(abs(ols / ols_ref - 1)):.3g}，"
          f"神经组普通日 {max(abs(pair[ordinary] / archived_pair - 1)):.3g}")
    return purchase, redeem


def model_forecast(daily, dates, device):
    ols, pair = predict_purchase_branches(daily, dates, device)
    purchase = fuse(ols, pair, calendar_protection(dates))
    # The V1 submission rounded the calibrated TNE amounts before WHC was applied.
    redeem = apply_whc(daily, dates, np.rint(predict_tne(daily, dates)))
    return np.column_stack((purchase, redeem))


def validate(daily, device):
    dates = pd.date_range("2014-08-01", periods=30)
    past = daily.loc[:"2014-07-31"].copy()
    distorted = daily.copy()
    distorted.loc[dates, TARGETS + MACRO] *= 7
    baseline = weekday_mean(past, dates)
    np.testing.assert_array_equal(baseline, weekday_mean(distorted, dates))
    np.testing.assert_array_equal(predict_ols(past, dates), predict_ols(distorted, dates))
    for clean, changed in zip(model_inputs(past, dates), model_inputs(distorted, dates), strict=True):
        np.testing.assert_array_equal(clean, changed)
    tne = predict_tne(past, dates)
    np.testing.assert_array_equal(tne, predict_tne(distorted, dates))
    ols, pair = predict_purchase_branches(past, dates, device)
    model = np.column_stack((fuse(ols, pair, calendar_protection(dates)), apply_whc(past, dates, np.rint(tne))))
    np.testing.assert_array_equal(model[:, 1], apply_whc(distorted, dates, np.rint(tne)))
    truth = daily.loc[dates, TARGETS].to_numpy()
    print("历史验证 2014-08-01 至 08-30，训练截止 07-31。验证期交易额和利率扰动检查通过。")
    for name, prediction in (("星期均值", baseline), ("CAHE 全模型", model)):
        purchase, redeem = (np.abs(prediction - truth) / np.maximum(np.abs(truth), 1)).mean(axis=0)
        print(f"{name}  申购 {purchase:.4%}  赎回 {redeem:.4%}  加权相对误差 {.45 * purchase + .55 * redeem:.4%}")


def write_csv(path, data):
    if path.resolve() == CHAMPION.resolve():
        raise ValueError("输出路径应与冻结提交原件分开")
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
    parser.add_argument("--data", type=Path, default=Path("data/raw"))
    parser.add_argument("--output", type=Path, default=Path("outputs/comp_predict_table.csv"))
    parser.add_argument("--mode", choices=("release", "model"), default="release")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--validate", action="store_true", help="运行指导书的 8 月 30 天历史验证")
    args = parser.parse_args()
    if not args.validate and args.output.resolve().is_relative_to(args.data.resolve()):
        parser.error("输出必须放在原始数据目录之外")
    torch.set_num_threads(2)
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA 不可用，请使用 CPU 或安装 CUDA 版 PyTorch")
    daily = load_daily(args.data, pd.Timestamp("2014-08-31"))
    if args.validate:
        validate(daily, args.device)
        return
    # The real competition sample is a headerless template. Its values are unused.
    inspect_csv((args.data / "comp_predict_table.csv").read_bytes(), template=True)
    if args.mode == "release":
        ols, pair = predict_purchase_branches(daily, SEPTEMBER, args.device)
        purchase, redeem = replay_release(daily, ols, pair, calendar_protection(SEPTEMBER))
    else:
        purchase, redeem = model_forecast(daily, SEPTEMBER, args.device).T
    data = "".join(f"{d},{p},{r}\n" for d, p, r in zip(
        SEPTEMBER.strftime("%Y%m%d"), purchase, redeem, strict=True
    )).encode("ascii")
    inspect_csv(data)
    if b"\r" in data:
        raise ValueError("输出必须使用 LF")
    digest = sha256(data).hexdigest()
    if args.mode == "release" and (digest != CHAMPION_SHA256 or data != CHAMPION.read_bytes()):
        raise ValueError(f"冠军原件核验失败，生成文件 SHA256 {digest}")
    write_csv(args.output, data)
    mode = "冠军精度复现" if args.mode == "release" else "全模型推理及固定配置重拟合"
    print(f"{mode} · 30 天 · 金额单位分 · {args.output} · SHA256 {digest}")


if __name__ == "__main__":
    main()
