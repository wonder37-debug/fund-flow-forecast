"""Read-only reproduction of the frozen Mech1 release from its archived parent."""
import hashlib

import pandas as pd

from experiments.stage4 import ROOT
from src.models.chuanyu_generalization import apply_causal_weekday_holiday_calibration_r

PARENT = ROOT / 'results/submissions/chuanyu_optimization/chuanyuP_stage52R_hybrid.csv'
RELEASE = ROOT / 'results/submissions/chuanyu_generalization/mech1_chP_s52R_weekdayHolidayCal.csv'
EXPECTED = 'b904b981e9f361fd7fd18d9d131c3bf8342dfbacfc0ee99fa345957546f4929f'


def verify():
    if hashlib.sha256(PARENT.read_bytes()).hexdigest() != 'a43338189dacd3bba11b4a128c108863fb745e8718a3529d7127144adcac90b0':
        raise ValueError('Unexpected parent release')
    frame = pd.read_csv(PARENT, header=None, float_precision='round_trip')
    dates = pd.to_datetime(frame[0].astype(str), format='%Y%m%d')
    daily = pd.read_parquet(ROOT / 'data/processed/daily.parquet').set_index('report_date')
    frame[2] = apply_causal_weekday_holiday_calibration_r(
        daily.loc[:'2014-08-31'], cutoff='2014-08-31', pred_dates=dates, base_redeem_pred=frame[2])
    rebuilt = frame.to_csv(index=False, header=False, lineterminator='\n').encode('ascii')
    if hashlib.sha256(rebuilt).hexdigest() != EXPECTED or RELEASE.read_bytes() != rebuilt:
        raise ValueError('Mech1 reproduction differs from frozen release')
    print(f'Mech1 156.8797  SHA256 {EXPECTED}')


if __name__ == '__main__':
    verify()
