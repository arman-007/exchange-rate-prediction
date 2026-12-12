"""Re-run the thesis "LSTM" (univariate) and compare it with the random walk on the same test windows.

The code is copied from " Univariate LSTM.ipynb" (Colab, 2023). The model that actually ran there is
ConvLSTM2D(64, kernel 1x1) -> Flatten -> Dense(32) -> Dense(1), fed one time step with the 9 lags as channels,
trained for 200 epochs with Adam/MSE. The MinMax scaler is fitted on the whole series, which is a small
leak. The test windows are built from the last 20 % alone, giving 193 windows with targets from 22 Mar to
29 Dec 2022: the same days as the other models, except that the last day (30 Dec) is dropped.

This script also runs the plain LSTM(64) -> Dense(32) -> Dense(1) left commented out in the notebook,
because that is what the thesis text describes. Each model is run with several seeds, because a single
neural-network run is not repeatable.

Run: .venv/bin/python reproduce_lstm.py
"""

import json
import os
import random
from pathlib import Path

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"

import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.preprocessing import MinMaxScaler
from tensorflow.keras.layers import LSTM, ConvLSTM2D, Dense, Flatten
from tensorflow.keras.models import Sequential

HERE = Path(__file__).parent
SEEDS = [0, 1, 2, 3, 4]
EPOCHS = 200
SEQ = 9


def to_sequences(data, seq_size):  # as in the notebook, including its "-1" that drops the last window
    x, y = [], []
    for i in range(len(data) - seq_size - 1):
        x.append(data[i : i + seq_size, 0])
        y.append(data[i + seq_size, 0])
    return np.array(x), np.array(y)


def evaluate(y, p):
    return (
        float(np.sqrt(mean_squared_error(y, p))),
        float(np.mean(np.abs((y - p) / y)) * 100),
        float(r2_score(y, p)),
    )


def build(kind):
    m = Sequential()
    if kind == "ConvLSTM2D (as run)":
        m.add(ConvLSTM2D(filters=64, kernel_size=(1, 1), activation="relu", input_shape=(1, 1, 1, SEQ)))
        m.add(Flatten())
    else:  # "LSTM (as described)"
        m.add(LSTM(64, input_shape=(None, SEQ)))
    m.add(Dense(32))
    m.add(Dense(1))
    m.compile(optimizer="adam", loss="mean_squared_error")
    return m


def main():
    df = pd.read_csv(HERE / "data" / "data1.1.csv")
    raw = df[["Price"]].values.astype("float32")
    scaler = MinMaxScaler(feature_range=(0, 1))
    data = scaler.fit_transform(raw)

    train_size = int(len(data) * 0.8)
    train, test = data[:train_size], data[train_size:]
    trainX, trainY = to_sequences(train, SEQ)
    testX, testY = to_sequences(test, SEQ)
    y_true = scaler.inverse_transform(testY.reshape(-1, 1)).ravel()
    dates = pd.to_datetime(df["Date"]).iloc[train_size + SEQ : train_size + SEQ + len(testY)]
    print(f"train windows {trainX.shape}, test windows {testX.shape}, "
          f"test targets {dates.iloc[0].date()} .. {dates.iloc[-1].date()}")

    # The random walk on exactly these test windows: the last value of each window
    rw = scaler.inverse_transform(testX[:, -1].reshape(-1, 1)).ravel()
    rows = [{"Model": "Random walk", "seed": "-", **dict(zip(["RMSE", "MAPE %", "R2"], evaluate(y_true, rw)))}]
    preds = {"date": dates.dt.date.values, "actual": y_true, "Random walk": rw}

    shapes = {
        "ConvLSTM2D (as run)": lambda a: a.reshape((a.shape[0], 1, 1, 1, SEQ)),
        "LSTM (as described)": lambda a: a.reshape((a.shape[0], 1, SEQ)),
    }
    for kind, reshape in shapes.items():
        for seed in SEEDS:
            random.seed(seed)
            np.random.seed(seed)
            tf.random.set_seed(seed)
            model = build(kind)
            model.fit(reshape(trainX), trainY, epochs=EPOCHS, verbose=0)
            p = scaler.inverse_transform(model.predict(reshape(testX), verbose=0)).ravel()
            rmse, mape, r2 = evaluate(y_true, p)
            rows.append({"Model": kind, "seed": seed, "RMSE": rmse, "MAPE %": mape, "R2": r2})
            preds[f"{kind} seed{seed}"] = p
            print(f"  {kind:22s} seed {seed}: RMSE {rmse:.4f}  MAPE {mape:.2f}%  R2 {r2:.4f}")

    runs = pd.DataFrame(rows)
    summary = (
        runs[runs.Model != "Random walk"]
        .groupby("Model")[["RMSE", "MAPE %", "R2"]]
        .agg(["mean", "std", "min", "max"])
        .round(4)
    )
    out = HERE / "results"
    out.mkdir(exist_ok=True)
    runs.round(4).to_csv(out / "lstm_runs.csv", index=False)
    pd.DataFrame(preds).to_csv(out / "lstm_predictions.csv", index=False)
    (out / "lstm_setup.json").write_text(json.dumps(
        {"epochs": EPOCHS, "seeds": SEEDS, "tensorflow": tf.__version__, "test_windows": int(len(testY)),
         "thesis": {"RMSE": 1.6958, "MAPE %": 1.12, "R2": 0.9333}}, indent=2))
    print("\nRandom walk on the same windows: RMSE %.4f  MAPE %.2f%%  R2 %.4f" % tuple(runs.iloc[0][["RMSE", "MAPE %", "R2"]]))
    with pd.option_context("display.width", 200):
        print(summary)


if __name__ == "__main__":
    main()
