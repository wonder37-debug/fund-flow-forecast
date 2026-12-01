"""Local TabPFN-TS v2 with the upstream temporal transformer and inference worker."""

import os
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd


LABEL = 'target'
CHECKPOINT_SHA256 = 'e2d4a06eeb4521dee71fc68d819e277ffb97614cc3695dc9ac3030dd9da36c21'


class LocalForecast:
    def __init__(self, checkpoint: Path):
        os.environ['TABPFN_DISABLE_TELEMETRY'] = '1'
        os.environ['HF_HUB_OFFLINE'] = '1'
        import torch
        from tabpfn_time_series import FeatureTransformer
        from tabpfn_time_series.features import AutoSeasonalFeature, CalendarFeature, RunningIndexFeature

        if not torch.cuda.is_available():
            raise RuntimeError('Stage 6.1 requires a CUDA-enabled PyTorch environment and GPU')
        torch.set_num_threads(2)
        self.checkpoint = checkpoint.resolve(strict=True)
        self.transformer = FeatureTransformer([RunningIndexFeature(), CalendarFeature(), AutoSeasonalFeature()])

    @lru_cache(maxsize=4)
    def worker(self, estimators, point):
        from tabpfn_time_series.tabpfn_worker import LocalTabPFN

        return LocalTabPFN({
            'tabpfn_internal': {'model_path': self.checkpoint, 'device': 'cuda:0', 'n_estimators': estimators,
                                'n_jobs': 1},
            'tabpfn_output_selection': point,
        }, num_workers_per_gpu=1)

    def prepare(self, history, dates):
        from tabpfn_time_series import TimeSeriesDataFrame

        frame = pd.DataFrame({'item_id': 'series', 'timestamp': history.index.append(dates),
                              LABEL: np.r_[history.to_numpy(dtype=float), np.full(len(dates), np.nan)]})
        data = TimeSeriesDataFrame(frame)
        return self.transformer.transform(data.iloc[:len(history)], data.iloc[len(history):])

    def predict(self, prepared, train_covariates, future_covariates, labels, estimators, point):
        from tabpfn_time_series import TimeSeriesDataFrame

        train, test = (frame.copy() for frame in prepared)
        for frame, extra in [(train, train_covariates), (test, future_covariates)]:
            if not frame.index.get_level_values('timestamp').equals(extra.index):
                raise ValueError('TabPFN-TS covariates must be aligned to their timestamps')
            if len(extra.columns):
                frame[extra.columns] = extra.to_numpy(dtype=float, na_value=np.nan)
        if not labels.index.equals(train_covariates.index) or not np.isfinite(labels).all():
            raise ValueError('TabPFN-TS labels must be finite and aligned to the training dates')
        train[LABEL] = labels.to_numpy(dtype=float)
        prediction = self.worker(estimators, point).predict(TimeSeriesDataFrame(train), TimeSeriesDataFrame(test))
        values = prediction[LABEL].to_numpy(dtype=float)
        if not prediction.index.equals(test.index) or not np.isfinite(values).all():
            raise ValueError('TabPFN-TS produced invalid or unaligned forecasts')
        return values
