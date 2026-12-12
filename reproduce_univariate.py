"""Reproduce Table 4.1 (univariate USD-BDT) of the 2023 B.Sc. thesis and add a random-walk baseline.

The pipeline is copied from "Univariate USD-BDT Exchange Rate Forecasting.ipynb" (Colab, 2023):
9-day sliding window, chronological 80/20 split, GridSearchCV over TimeSeriesSplit(5).
The packages are pinned to 2023-era versions (scikit-learn 1.2.2, xgboost 1.7.6) so the same code runs.

Run: .venv/bin/python reproduce_univariate.py
"""

import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.ensemble import AdaBoostRegressor, ExtraTreesRegressor, RandomForestRegressor
from sklearn.kernel_ridge import KernelRidge
from sklearn.linear_model import BayesianRidge
from sklearn.metrics import make_scorer, mean_squared_error, r2_score
from sklearn.model_selection import GridSearchCV, TimeSeriesSplit
from sklearn.neighbors import KNeighborsRegressor
from sklearn.tree import DecisionTreeRegressor
from xgboost import XGBRegressor

warnings.filterwarnings("ignore")
np.random.seed(1000)  # as in the notebook; RF, ET and AdaBoost had no random_state there

HERE = Path(__file__).parent
DATA = HERE / "data" / "data1.1.csv"
OUT = HERE / "results"

# Table 4.1 as printed in the thesis (RMSE, MAPE %, R2)
THESIS = {
    "DT": (11.5070, 9.47, -2.0681),
    "KNN": (11.5396, 9.51, -2.0855),
    "RF": (11.4812, 9.44, -2.0544),
    "BRR": (1.1834, 0.63, 0.9717),
    "KRR": (1.2740, 0.68, 0.9624),
    "XGBoost": (2.6960, 2.08, 0.8316),
    "AdaBoost": (11.5426, 9.52, -2.0871),
    "Extra Tree": (11.5410, 9.51, -2.0863),
    "LSTM": (1.6958, 1.12, 0.9333),
}


def mape_raw(actual, predict):
    return np.mean(np.abs((np.array(predict) - np.array(actual)) / np.array(actual)))


def rmse_raw(actual, predict):
    return np.sqrt(np.mean((np.array(predict) - np.array(actual)) ** 2))


mape_score = make_scorer(mape_raw, greater_is_better=False)
rmse_score = make_scorer(rmse_raw, greater_is_better=False)


def evaluate(y_true, y_pred):
    return (
        float(np.sqrt(mean_squared_error(y_true, y_pred))),
        float(np.mean(np.abs((y_true - y_pred) / y_true)) * 100),
        float(r2_score(y_true, y_pred)),
    )


def diebold_mariano(y, pred_a, pred_b):
    """DM test (squared-error loss, h=1). Negative stat = model a has lower loss than b."""
    d = (y - pred_a) ** 2 - (y - pred_b) ** 2
    n = len(d)
    stat = d.mean() / np.sqrt(d.var(ddof=0) / n)
    # Harvey, Leybourne & Newbold (1997) small-sample correction for h=1
    stat *= np.sqrt((n - 1) / n)
    p = 2 * stats.t.sf(abs(stat), df=n - 1)
    return float(stat), float(p)


# Models and grids exactly as in the notebook
MODELS = {
    "DT": (
        DecisionTreeRegressor(random_state=1000),
        {
            "splitter": ["best", "random"],
            "max_features": ["auto", "sqrt", "log2"],
            "min_samples_split": [2, 4, 6, 8],
            "min_samples_leaf": [1, 2, 3, 5],
            "criterion": ["poisson", "friedman_mse", "absolute_error", "squared_error"],
        },
        mape_score,
    ),
    "KNN": (
        KNeighborsRegressor(),
        {"algorithm": ["auto", "ball_tree", "kd_tree", "brute"], "n_neighbors": [2, 5, 10, 15]},
        mape_score,
    ),
    "RF": (
        RandomForestRegressor(),
        {
            "n_estimators": [100, 300, 500],
            "max_features": ["auto", "sqrt", "log2"],
            "min_samples_leaf": [1, 2, 4, 6],
            "bootstrap": [True, False],
            "max_depth": [None, 5, 10, 20],
        },
        mape_score,
    ),
    "BRR": (
        BayesianRidge(),
        {
            "lambda_1": [1e-8, 1e-7, 1e-6, 0.01, 0.1],
            "lambda_2": [1e-8, 1e-7, 1e-6, 0.01, 0.1],
            "tol": [1e-6, 1e-5, 1e-4, 0.01, 0.1],
            "compute_score": [True, False],
        },
        mape_score,
    ),
    "KRR": (
        KernelRidge(),
        {"alpha": [0.001, 0.01, 0.1, 1, 10, 100, 1000], "kernel": ["linear", "poly", "rbf", "sigmoid"]},
        mape_score,
    ),
    "XGBoost": (
        XGBRegressor(),
        {
            "n_estimators": [100, 200, 300, 500],
            "learning_rate": [0.1, 0.2, 0.3, 0.5, 1, 1.5],
            "booster": ["gbtree", "gblinear", "dart"],
        },
        rmse_score,
    ),
    "AdaBoost": (
        AdaBoostRegressor(),
        {
            "n_estimators": [50, 100, 200, 300, 500],
            "learning_rate": [0.5, 1.0, 1.2, 1.4, 1.6, 1.8, 2.0, 2.2, 2.4, 2.6, 2.8, 3],
            "base_estimator": [DecisionTreeRegressor(max_depth=5), DecisionTreeRegressor(max_depth=10)],
        },
        mape_score,
    ),
    "Extra Tree": (
        ExtraTreesRegressor(),
        {
            "n_estimators": [50, 100, 300, 500],
            "max_features": ["auto", "sqrt", "log2"],
            "min_samples_split": [2, 4, 6, 8],
            "bootstrap": [True, False],
        },
        rmse_score,
    ),
}


def main():
    df = pd.read_csv(DATA)
    price = df["Price"].astype(float).to_numpy()
    dates = pd.to_datetime(df["Date"]).to_numpy()

    max_len = 9
    x = np.array([price[i : i + max_len] for i in range(len(price) - max_len)])
    y = np.array([price[i + max_len] for i in range(len(price) - max_len)])
    target_dates = dates[max_len:]

    split = int(len(df) * 0.8)  # the notebook uses len(data), not len(x): 809 train / 194 test
    X_train, X_test, y_train, y_test = x[:split], x[split:], y[:split], y[split:]
    print(f"rows={len(df)} windows={len(x)} train={len(X_train)} test={len(X_test)}")
    print(f"train targets {pd.Timestamp(target_dates[0]).date()} .. {pd.Timestamp(target_dates[split-1]).date()}"
          f"  range {y_train.min():.2f}-{y_train.max():.2f}")
    print(f"test targets  {pd.Timestamp(target_dates[split]).date()} .. {pd.Timestamp(target_dates[-1]).date()}"
          f"  range {y_test.min():.2f}-{y_test.max():.2f}")

    preds = {}
    best_params = {}
    tscv = TimeSeriesSplit(5)
    for name, (model, grid, scorer) in MODELS.items():
        gs = GridSearchCV(model, grid, cv=tscv, scoring=scorer, n_jobs=-1)
        gs.fit(X_train, y_train)
        preds[name] = np.asarray(gs.best_estimator_.predict(X_test)).ravel()
        best_params[name] = {k: str(v) for k, v in gs.best_params_.items()}
        print(f"  {name:10s} done  {best_params[name]}")

    # Baselines the thesis did not have
    preds["Random walk"] = X_test[:, -1]  # tomorrow = today
    drift = np.mean(np.diff(price[: split + max_len]))  # mean daily change in the training period
    preds["Random walk + drift"] = X_test[:, -1] + drift

    rw = preds["Random walk"]
    rw_rmse = rmse_raw(y_test, rw)
    rows = []
    for name, p in preds.items():
        rmse, mape, r2 = evaluate(y_test, p)
        t = THESIS.get(name)
        dm, dm_p = (np.nan, np.nan) if name == "Random walk" else diebold_mariano(y_test, p, rw)
        rows.append(
            {
                "Model": name,
                "RMSE": round(rmse, 4),
                "MAPE %": round(mape, 2),
                "R2": round(r2, 4),
                "Thesis RMSE": t[0] if t else None,
                "Thesis MAPE %": t[1] if t else None,
                "Thesis R2": t[2] if t else None,
                "RMSE / RW": round(rmse / rw_rmse, 3),
                "DM vs RW": round(dm, 2),
                "DM p": round(dm_p, 3),
            }
        )
    table = pd.DataFrame(rows)

    OUT.mkdir(exist_ok=True)
    table.to_csv(OUT / "univariate_table.csv", index=False)
    pd.DataFrame({"date": target_dates[split:], "actual": y_test, **preds}).to_csv(
        OUT / "univariate_predictions.csv", index=False
    )
    (OUT / "univariate_best_params.json").write_text(json.dumps(best_params, indent=2))
    with pd.option_context("display.width", 200, "display.max_columns", 20):
        print(table.to_string(index=False))


if __name__ == "__main__":
    main()
