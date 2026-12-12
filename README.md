# USD-BDT exchange-rate forecasting: does machine learning beat the random walk?

A reproducible revisit of my B.Sc. thesis, *Evaluating the Forecasting Ability of Deep Learning and
Traditional Machine Learning Algorithms in USD-BDT Exchange Rate Forecasting* (East Delta University,
May 2023; supervisor Kazi Ekramul Hoque).

The thesis compared nine models for forecasting the daily USD-BDT rate one day ahead. It found Bayesian
Ridge Regression best (RMSE 1.18, R² 0.97). It did not compare the models with the standard benchmark in
exchange-rate forecasting, the **random walk** (predict that tomorrow's rate equals today's). This repository
re-runs the original code with pinned 2023-era packages and adds that benchmark.

## Result

**None of the nine models beats the random walk.** The best models, two linear ridge regressions, have
15–17 % higher error than "tomorrow = today". A Diebold–Mariano test cannot tell them apart from the
random walk (p = 0.17–0.23). Every other model is significantly worse.

![Test error relative to the random walk](figures/error_vs_random_walk.png)

| Model | RMSE | MAPE | R² | RMSE ÷ random walk | Diebold–Mariano p vs RW | Thesis RMSE |
|---|---|---|---|---|---|---|
| **Random walk** | **1.110** | **0.50 %** | **0.972** | 1.00 | | (not in the thesis) |
| Kernel ridge (linear) | 1.274 | 0.68 % | 0.962 | 1.15 | 0.23 | 1.274 |
| Bayesian ridge | 1.303 | 0.71 % | 0.961 | 1.17 | 0.17 | 1.183 ¹ |
| ConvLSTM ², mean of 5 seeds | 2.072 | 1.37 % | 0.891 | 1.86 | | 1.696 |
| XGBoost (gblinear) | 2.562 | 1.94 % | 0.848 | 2.31 | <0.001 | 2.696 |
| Decision tree | 11.507 | 9.47 % | −2.07 | 10.37 | <0.001 | 11.507 |
| Random forest | 11.522 | 9.49 % | −2.08 | 10.38 | <0.001 | 11.481 |
| Extra trees | 11.522 | 9.49 % | −2.08 | 10.38 | <0.001 | 11.541 |
| KNN | 11.540 | 9.51 % | −2.09 | 10.40 | <0.001 | 11.540 |
| AdaBoost | 11.584 | 9.57 % | −2.11 | 10.44 | <0.001 | 11.543 |

Test period: 194 trading days, 22 Mar to 30 Dec 2022. The ConvLSTM is scored on 193 of them, against a random walk of
RMSE 1.112 on the same days. R² is high for every sensible model, including the random walk, because the
series trends. That makes R² a poor guide here.

## Why the tree models fail

![Forecasts over the test period](figures/forecasts_test_period.png)

The test period covers the 2022 depreciation of the taka, from about 86 to 105 BDT per USD. A decision
tree, a forest or KNN predicts an average of training targets, so it can never forecast above the highest
rate it was trained on, 86.16. These models draw a flat line while the rate climbs. The linear models can
extrapolate, but in practice they track the previous day's rate, which is what the random walk does
without any training.

This is the long-standing finding of Meese and Rogoff (1983): at short horizons, exchange-rate models
rarely beat a random walk out of sample. A managed float like the taka in 2022, which moved in policy-driven
steps, makes it harder still.

## Reproducibility notes

What matches the thesis and what does not:

- **These reproduce exactly:** Decision tree, KNN and kernel ridge, to 4 decimals.
- **These are close:** Random forest, Extra trees and AdaBoost, within 0.4 %. The original code fixed no
  random seed for them. XGBoost is within 5 %.
- **Bayesian ridge does not reproduce (¹).** The notebook's saved output and the thesis report RMSE 1.1834.
  The same code and data give 1.3030 on scikit-learn 1.0.2, 1.1.3, 1.2.2, 1.3.2 and 1.5.2, and scaling
  changes nothing. The saved output most likely came from an earlier state of the notebook. This
  repository reports the value that can be reproduced.
- **The "LSTM" was a ConvLSTM (²).** The network that ran in the thesis notebook is ConvLSTM2D(64, 1×1
  kernel) → Dense(32) → Dense(1). It is fed a single time step, with the 9 lags as channels, and trained for
  200 epochs. Across 5 seeds its RMSE ranges from 1.54 to 3.28; the thesis reported one run of 1.70.
  The plain LSTM(64) that the thesis text describes does worse, at an RMSE of 3.40–3.89.
- **Small issues kept on purpose to match the original:** the LSTM's MinMax scaler is fitted on the whole
  series, and hyperparameters were chosen by MAPE or RMSE depending on the model.

## Method

- **Data:** daily USD-BDT closing rate, 1 Jan 2019 to 30 Dec 2022, 1,012 trading days. See
  [`data/README.md`](data/README.md) for the columns and their sources.
- **Inputs:** the previous 9 days' rates.
- **Split:** chronological, with the first 80 % for training (809 windows) and the rest for testing (194 windows).
- **Tuning:** `GridSearchCV` with `TimeSeriesSplit(5)` on the training set, using the thesis's grids.
- **Benchmarks:** random walk, and random walk with drift.
- **Test:** Diebold–Mariano with squared-error loss and the Harvey–Leybourne–Newbold correction.

## Run it

Put the dataset at `data/data1.1.csv` (see [`data/README.md`](data/README.md)), then:

```bash
uv venv --python 3.10 .venv
uv pip install --python .venv/bin/python -r requirements.txt
.venv/bin/python reproduce_univariate.py   # about 3 min: 8 models, the benchmarks and the DM tests
.venv/bin/python reproduce_lstm.py         # under 1 min: ConvLSTM and LSTM, 5 seeds each
.venv/bin/python make_figures.py
```

Outputs are written to `results/` and `figures/`.

## Repository layout

| Path | What it is |
|---|---|
| `reproduce_univariate.py`, `reproduce_lstm.py`, `make_figures.py` | This revisit: the re-run, the benchmarks and the figures |
| `results/`, `figures/` | Their outputs |
| `original_2023/` | The thesis as submitted (PDF) and the original Colab notebooks, unchanged |
| `multivariate/` | The multivariate experiment, set aside for now and not yet re-checked ([note](multivariate/README.md)) |
| `data/` | Where the dataset goes ([note](data/README.md)) |

## Next

- A rolling-origin (walk-forward) evaluation, so that the result does not rest on a single split.
- Data extended to 2026, covering the crawling-peg regime the taka moved to in 2024.
- The multivariate experiment, re-run and checked against the thesis.
- Longer forecast horizons, where models might add value over the random walk.
