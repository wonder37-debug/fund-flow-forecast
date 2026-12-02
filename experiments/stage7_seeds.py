"""Repeat the fixed three-seed iTransformer policy on the shifted origins."""
from dataclasses import replace

from experiments.itransformer import EXPERIMENT_SPECS, MULTISEED_SEEDS, RAW, load_ledger, load_macro_series, run_backtest
from experiments.stage7 import OUT
from experiments.stage7_shifted import shifted_windows


def main():
    config, parent, group = EXPERIMENT_SPECS['a4_resid_periodic_nonorm_no_cross_target']
    specs = {str(seed): (replace(config, seed=seed), parent, group) for seed in MULTISEED_SEEDS}
    ledger, actual = load_ledger(RAW)
    _, predictions, logs = run_backtest(ledger, actual, load_macro_series(RAW), shifted_windows(), specs)
    predictions.reset_index().to_csv(OUT / 'shifted_seeds.csv', index=False)
    logs.to_csv(OUT / 'shifted_training.csv', index=False)


if __name__ == '__main__':
    main()
