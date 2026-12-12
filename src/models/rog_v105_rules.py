"""The sixteen ordered v105 corrections, reconstructed from the version scripts."""

import numpy as np
import pandas as pd

TARGETS = ("purchase", "redeem")
RULES = (
    "quarter_end_redeem", "working_sunday_purchase", "midmonth_redistribution",
    "payday_15", "weekend_dampen_and_balance", "post_holiday_rebound", "ipo_redeem_dampen",
    "quarter_end_purchase", "preholiday_cashout_shift", "payday_19", "first_day_dampen",
    "working_sunday_both", "saturday_payroll_artifact", "payroll_spillover_11",
    "post_payroll_12", "monday_22",
)


def _scale(frame, days, target, factor):
    frame.loc[days, target] = np.rint(frame.loc[days, target] * factor).astype("int64")


def _allocate(frame, days, target, amount):
    # Original transfers truncate toward zero, including a negative net adjustment in v56.
    frame.loc[days, target] += int(amount / len(days))


def apply_expert_rules(base, *, omit=(), trace=None):
    """Adjust integer cents for September, or transplant DOM rules for a historical stress test.

    ``trace`` receives independent snapshots after each step. ``omit`` is for ablations.
    """
    dates = base.index
    if (not isinstance(dates, pd.DatetimeIndex) or not len(dates)
            or not dates.equals(pd.date_range(dates[0].normalize().replace(day=1),
                                              dates[0] + pd.offsets.MonthEnd(), freq="D"))
            or len(dates) < 30):
        raise ValueError("Expert rules require a complete calendar month with at least 30 days")
    if tuple(base.columns) != TARGETS or any(dtype.kind not in "iu" for dtype in base.dtypes):
        raise ValueError("Expert rules require ordered purchase and redeem columns in integer cents")
    if base.lt(0).any().any():
        raise ValueError("Expert rule input must be nonnegative")
    omitted = set(omit)
    if unknown := omitted.difference(RULES):
        raise ValueError(f"Unknown expert rules: {sorted(unknown)}")

    out = base.astype("int64", copy=True)
    out.index = dates.day
    midweek = [16, 17, 18]
    p, r = TARGETS

    def record(step):
        if trace is not None:
            trace[RULES[step - 1]] = out.set_axis(dates).copy()

    held_r = 0
    if RULES[0] not in omitted:
        held_r = int(out.loc[[29, 30], r].sum() * .05)
        _scale(out, [29, 30], r, .95)
    record(1)

    held_p = 0
    if RULES[1] not in omitted:
        held_p = int(out.at[28, p] * .10)
        _scale(out, [28], p, .90)
    record(2)

    if RULES[2] not in omitted:
        _allocate(out, [15, 16, 17, 18, 19], p, held_p)
        _allocate(out, [15, 16, 17, 18, 19], r, held_r)
    record(3)

    # v56 balances its whole change relative to v53, including the day-15 increase.
    v53_total = out.sum()
    if RULES[3] not in omitted:
        _scale(out, [15], p, 1.10)
    record(4)

    if RULES[4] not in omitted:
        weekends = [13, 14, 20, 21, 27]
        _scale(out, weekends, p, .95)
        _scale(out, weekends, r, .95)
        balance = v53_total - out.sum()
        for target in TARGETS:
            _allocate(out, [16, 17, 18, 19, 22, 23], target, balance[target])
    record(5)

    if RULES[5] not in omitted:
        increase = int(out.at[9, p] * .10)
        _scale(out, [9], p, 1.10)
        _allocate(out, midweek, p, -increase)
    record(6)

    if RULES[6] not in omitted:
        _allocate(out, midweek, r, out.at[24, r] * .05)
        _scale(out, [24], r, .95)
    record(7)

    if RULES[7] not in omitted:
        _allocate(out, midweek, p, out.at[30, p] * .05)
        _scale(out, [30], p, .95)
    record(8)

    if RULES[8] not in omitted:
        out.at[3, r] -= 20_000_000
        out.at[4, r] += 20_000_000
    record(9)

    if RULES[9] not in omitted:
        increase = int(out.at[19, p] * .08)
        out.at[19, p] += increase
        _allocate(out, midweek, p, -increase)
    record(10)

    if RULES[10] not in omitted:
        shave = int(out.at[1, p] * .015)
        out.at[1, p] -= shave
        _allocate(out, midweek, p, shave)
    record(11)

    if RULES[11] not in omitted:
        for target in TARGETS:
            _allocate(out, [25, 26], target, int(out.at[28, target] * .08))
            _scale(out, [28], target, .92)
    record(12)

    if RULES[12] not in omitted:
        _scale(out, [20], p, .85)
        _scale(out, [20], r, 1.15)
    record(13)

    if RULES[13] not in omitted:
        _scale(out, [11], p, .85)
        _scale(out, [11], r, .90)
    record(14)

    if RULES[14] not in omitted:
        _scale(out, [12], p, 1.10)
    record(15)

    if RULES[15] not in omitted:
        _scale(out, [22], p, 1.05)
    record(16)

    if out.lt(0).any().any():
        raise ValueError("Expert transfers produced negative amounts")
    return out.set_axis(dates)
