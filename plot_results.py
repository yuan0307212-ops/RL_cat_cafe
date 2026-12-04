import argparse
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import pandas as pd
import numpy as np
from evaluate import METRICS, POLICIES
from environment import SCENARIOS

COLORS = ("#a67662", "#b57c20", "#687c9d", "#317667")

def prepare(title, xlabel, ylabel):
    fig, ax = plt.subplots(figsize=(7.4, 4.4), layout="constrained")
    fig.patch.set_facecolor("#fbf6ec")
    ax.set_facecolor("#fffdf8")
    ax.set_title(title, loc="left", fontweight="bold", color="#263b33", pad=16)
    ax.set(xlabel=xlabel, ylabel=ylabel)
    ax.spines[["top", "right"]].set_visible(False)
    ax.set_axisbelow(True)
    ax.grid(axis="y", color="#e7ded0")
    return fig, ax

def save(fig, directory, name):
    fig.savefig(directory / f"{name}.png", dpi=170)
    plt.close(fig)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, default=Path("results"))
    parser.add_argument("--out", type=Path, default=Path("results/plots"))
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    training = pd.read_csv(args.input / "training.csv")
    summary = pd.read_csv(args.input / "evaluation_summary.csv", index_col=["scenario", "policy"])
    for key, label in [("reward", "Episode reward"), ("loss", "Mean training loss")]:
        series = training[key]
        fig, ax = prepare(f"DQN training · {label}", "Episode", label)
        ax.plot(training.episode, series, color=COLORS[-1], alpha=0.25, label="Per episode")
        ax.plot(training.episode, series.rolling(50, min_periods=1).mean(),
                color=COLORS[-1], label="Rolling mean (50 episodes)")
        ax.legend(frameon=False)
        save(fig, args.out, f"training_{key}")
    for key, label in METRICS.items():
        fig, ax = prepare(f"{label} by policy", "", label)
        mean, std = summary[f"{key}_mean"], summary[f"{key}_std"]
        positions = np.arange(len(SCENARIOS))
        width = 0.19
        for i, policy in enumerate(POLICIES):
            ax.bar(positions + (i - 1.5) * width, mean.xs(policy, level="policy").loc[list(SCENARIOS)],
                   yerr=std.xs(policy, level="policy").loc[list(SCENARIOS)],
                   width=width, capsize=3, color=COLORS[i], label=policy)
        ax.set_xticks(positions, ["Normal", "Lunch rush", "Checkout rush"])
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.09), frameon=False, ncols=4, fontsize=8)
        if key.endswith("rate") or key in ("average_pet_happiness", "average_cleanliness"):
            ax.yaxis.set_major_formatter(PercentFormatter(1))
        ax.set_ylim(bottom=min(0, float((mean - std).min()) * 1.05))
        save(fig, args.out, key)
    print(f"Saved {2 + len(METRICS)} plots to {args.out}")

if __name__ == "__main__":
    main()

