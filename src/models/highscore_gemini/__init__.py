"""Gemini independent research route: external high-score reproductions and causal improvements."""
from src.models.highscore_gemini.channel_and_cohort import (
    aggregate_raw_channels_and_cohorts,
    predict_b2_consume_transfer_huber_r,
    predict_b2_six_channel_huber,
    predict_b3_big_small_50k_huber,
    predict_b3_freq_cohorts_huber,
    predict_b3_per_capita_huber,
)
from src.models.highscore_gemini.event_and_calibration import (
    apply_causal_asymmetric_cliff_shrinkage,
    apply_causal_eb_event_calibration,
    predict_b1_robust_cp_huber,
)
from src.models.highscore_gemini.external_reproductions import (
    predict_bruce_median_pf,
    predict_chuanyu_periodic_factor,
    predict_kfeng_stl_lm,
    predict_peizhe_arimax,
    predict_peizhe_log_holtwinters,
    predict_roge_eb_calibration,
    predict_top4_stl_multiplicative,
)

__all__ = [
    "aggregate_raw_channels_and_cohorts",
    "apply_causal_asymmetric_cliff_shrinkage",
    "apply_causal_eb_event_calibration",
    "predict_b1_robust_cp_huber",
    "predict_b2_consume_transfer_huber_r",
    "predict_b2_six_channel_huber",
    "predict_b3_big_small_50k_huber",
    "predict_b3_freq_cohorts_huber",
    "predict_b3_per_capita_huber",
    "predict_bruce_median_pf",
    "predict_chuanyu_periodic_factor",
    "predict_kfeng_stl_lm",
    "predict_peizhe_arimax",
    "predict_peizhe_log_holtwinters",
    "predict_roge_eb_calibration",
    "predict_top4_stl_multiplicative",
]
