"""Draw the README figures from results/*.csv. Run after the two reproduce_*.py scripts.

Run: .venv/bin/python make_figures.py
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import pandas as pd

HERE = Path(__file__).parent
RES = HERE / "results"
FIG = HERE / "figures"

INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"  # reference palette slots 1-3, validated (light)

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 10, "axes.edgecolor": INK2, "axes.labelcolor": INK2,
    "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
})


def forecasts():
    uni = pd.read_csv(RES / "univariate_predictions.csv", parse_dates=["date"])
    data = pd.read_csv(HERE / "data" / "data1.1.csv", parse_dates=["Date"])
    train_max = data["Price"].iloc[: int(len(data) * 0.8) + 9 - 1].max()

    fig, ax = plt.subplots(figsize=(8, 4.6), dpi=160)
    ax.plot(uni.date, uni.actual, color=INK, lw=1.2, label="Actual rate", zorder=4)
    series = [("Random walk", BLUE), ("KRR", ORANGE), ("RF", AQUA)]
    names = {"Random walk": "Random walk (tomorrow = today)", "KRR": "Kernel ridge (best model)", "RF": "Random forest"}
    for col, c in series:
        ax.plot(uni.date, uni[col], color=c, lw=2, label=names[col], zorder=3)
    ax.axhline(train_max, color=INK2, lw=0.8, ls=(0, (4, 3)), zorder=1)
    ax.text(pd.Timestamp("2022-07-01"), train_max + 0.5, f"highest rate in training data: {train_max:.2f}",
            color=INK2, fontsize=8.5)

    # Direct labels at the right end
    end = uni.date.iloc[-1] + pd.Timedelta(days=4)
    ax.text(end, uni.RF.iloc[-1] - 0.9, "Random forest", color=INK, va="center", fontsize=9)
    ax.text(end, uni.actual.iloc[-1] + 1.6, "Actual, random walk\nand kernel ridge", color=INK,
            va="center", fontsize=9)

    ax.set_xlim(uni.date.iloc[0], uni.date.iloc[-1] + pd.Timedelta(days=60))
    ax.xaxis.set_major_locator(mdates.MonthLocator(interval=2))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
    ax.set_ylabel("BDT per USD")
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    ax.legend(loc="upper left", frameon=False, fontsize=8.5)
    ax.set_title("USD-BDT test period (22 Mar – 30 Dec 2022): actual rate and one-day-ahead forecasts",
                 loc="left", fontsize=10.5, color=INK)
    fig.text(0.01, 0.01, "Tree models cannot predict above the highest value they were trained on, "
             "so they stay flat while the taka falls.", fontsize=8, color=INK2)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(FIG / "forecasts_test_period.png")
    plt.close(fig)


def relative_error():
    tab = pd.read_csv(RES / "univariate_table.csv").set_index("Model")
    lstm = pd.read_csv(RES / "lstm_runs.csv")
    rw_lstm = lstm.loc[lstm.Model == "Random walk", "RMSE"].iloc[0]
    conv = lstm.loc[lstm.Model == "ConvLSTM2D (as run)", "RMSE"]

    rows = {
        "Kernel ridge (KRR)": tab.loc["KRR", "RMSE / RW"],
        "Bayesian ridge (BRR)": tab.loc["BRR", "RMSE / RW"],
        "ConvLSTM, mean of 5 seeds": conv.mean() / rw_lstm,
        "XGBoost": tab.loc["XGBoost", "RMSE / RW"],
        "Decision tree": tab.loc["DT", "RMSE / RW"],
        "Random forest": tab.loc["RF", "RMSE / RW"],
        "Extra trees": tab.loc["Extra Tree", "RMSE / RW"],
        "KNN": tab.loc["KNN", "RMSE / RW"],
        "AdaBoost": tab.loc["AdaBoost", "RMSE / RW"],
    }
    s = pd.Series(rows).sort_values()

    fig, ax = plt.subplots(figsize=(8, 4.2), dpi=160)
    y = range(len(s))[::-1]
    ax.barh(list(y), s.values, height=0.62, color=BLUE, edgecolor="white", linewidth=2)
    for yi, v in zip(y, s.values):
        ax.text(v + 0.12, yi, f"{v:.2f}×", va="center", fontsize=9, color=INK)
    ax.set_yticks(list(y))
    ax.set_yticklabels(s.index, color=INK)
    ax.axvline(1, color=INK, lw=1.2)
    ax.set_ylim(-0.6, len(s) - 0.1)
    ax.text(1.08, len(s) - 0.45, "random walk = 1", fontsize=8.5, color=INK)
    ax.set_xlim(0, s.max() * 1.12)
    ax.set_xlabel("Test RMSE ÷ random-walk RMSE (lower is better)")
    ax.grid(axis="x", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0)
    ax.set_title("Test error of each thesis model relative to the random walk (univariate)",
                 loc="left", fontsize=10.5, color=INK)
    fig.text(0.01, 0.01, f"ConvLSTM ranges from {conv.min()/rw_lstm:.2f}× to {conv.max()/rw_lstm:.2f}× across seeds; "
             "the thesis reported one run (1.53×).", fontsize=8, color=INK2)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(FIG / "error_vs_random_walk.png", bbox_inches="tight", pad_inches=0.15)
    plt.close(fig)


if __name__ == "__main__":
    FIG.mkdir(exist_ok=True)
    forecasts()
    relative_error()
    print("wrote", *sorted(p.name for p in FIG.glob("*.png")))
