import numpy as np
import pandas as pd


def test_shift_conserves_each_window_and_respects_forecast_boundary():
    from experiments.stage35_optimization import shift_transfer

    dates = pd.date_range("2014-09-27", "2014-09-30")
    amounts = np.array([100., 120., 240., 360.])
    result = shift_transfer(amounts, dates, [pd.Timestamp("2014-09-28")], fraction=0.05)

    np.testing.assert_allclose(result, [100., 150., 228., 342.])
    np.testing.assert_array_equal(amounts, [100., 120., 240., 360.])
    assert result.sum() == amounts.sum()
    truncated = shift_transfer(amounts[:2], dates[:2], [dates[1]], fraction=0.05)
    np.testing.assert_array_equal(truncated, amounts[:2])


def test_residual_origin_rows_do_not_consume_dates_after_cutoff():
    from experiments.stage35_components import labeled_residual_rows

    dates = pd.date_range("2014-04-01", periods=5)
    rows = pd.DataFrame({
        "origin": [dates[0], dates[0], dates[3]],
        "report_date": [dates[1], dates[4], dates[4]],
        "base": [10., 20., 100.],
    })
    history = pd.DataFrame({"report_date": dates, "redeem": [1., 2., 3., 4., 999.]})
    labeled = labeled_residual_rows(rows, history, "redeem", dates[2])
    assert list(labeled["report_date"]) == [dates[1]]
    assert list(labeled["redeem"]) == [2.]


def test_shape_blend_preserves_total_and_special_day_amounts():
    from experiments.stage35_optimization import ordinary_redeem_blend

    dates = pd.date_range("2014-09-05", periods=4)
    base = pd.DataFrame({"report_date": dates, "purchase": [5., 6., 7., 8.], "redeem": [100., 5., 110., 90.]})
    shape = base.assign(redeem=[5., 300., 5., 50.])
    ordinary = np.array([True, False, True, True])
    forecast = ordinary_redeem_blend(base, shape, ordinary, normalize=True)

    np.testing.assert_array_equal(forecast["redeem"], [62.5, 5., 67.5, 170.])
    np.testing.assert_array_equal(forecast["purchase"], base["purchase"])
    assert forecast["redeem"].sum() == base["redeem"].sum()
