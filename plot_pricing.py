"""Charts for the isolated daily-pricing experiment."""
import argparse
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from environment import DEMAND_LABELS, PRICES, SCENARIOS
from evaluate_pricing import POLICIES

COLORS = ("#ac774c", "#557da0", "#377865")

def chart(title, y):
    fig, axis = plt.subplots(figsize=(8.0, 4.6), layout="constrained")
    fig.patch.set_facecolor("#faf5eb")
    axis.set_facecolor("#fffaf1")
    axis.set_title(title, loc="left", color="#294838", fontweight="bold")
    axis.set_ylabel(y)
    axis.spines[["top", "right"]].set_visible(False)
    axis.grid(axis="y", alpha=.22)
    axis.set_axisbelow(True)
    return fig, axis

def save(fig, destination, name):
    fig.savefig(destination / f"{name}.png", dpi=150)
    plt.close(fig)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, default=Path("results"))
    parser.add_argument("--out", type=Path, default=Path("results/pricing_plots"))
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    summary = pd.read_csv(args.input / "pricing_summary.csv", index_col=["scenario", "policy"])
    daily = pd.read_csv(args.input / "pricing_days.csv")
    validation = pd.read_csv(args.input / "pricing_validation.csv")
    training = pd.read_csv(args.input / "pricing_training.csv")
    fig, ax = chart("Net profit by traffic scenario", "Mean 30-day profit ($)")
    labels = ["Normal", "Lunch rush", "Evening checkout rush"]
    x = np.arange(len(labels))
    for i, name in enumerate(POLICIES):
        row = summary.xs(name, level="policy").loc[list(SCENARIOS)]
        ax.bar(x + (i - 1) * .23, row.total_profit_mean, width=.22, yerr=row.total_profit_std,
               capsize=3, label=name, color=COLORS[i])
    ax.axhline(0, color="#725548", linewidth=.8)
    ax.set_xticks(x, labels)
    ax.legend(loc="upper center", bbox_to_anchor=(.5, -.09), ncols=3, frameon=False)
    save(fig, args.out, "profit")

    if "rest_days_mean" in summary:
        fig, (cats, stars) = plt.subplots(1, 2, figsize=(9, 4.5), layout="constrained")
        fig.patch.set_facecolor("#faf5eb")
        for i, name in enumerate(POLICIES):
            row = summary.xs(name, level="policy").loc[list(SCENARIOS)]
            cats.bar(x + (i - 1) * .23, 100 * row.average_pet_happiness_mean, width=.22,
                     yerr=100 * row.average_pet_happiness_std, capsize=3, color=COLORS[i], label=name)
            stars.bar(x + (i - 1) * .23, row.store_rating_mean, width=.22,
                      yerr=row.store_rating_std, capsize=3, color=COLORS[i], label=name)
        cats.set(title="Cat happiness", ylabel="30-day average (%)", ylim=(0, 105))
        stars.set(title="Store rating", ylabel="Final stars", ylim=(0, 5))
        for axis in (cats, stars):
            axis.set_xticks(x, ["Normal", "Lunch rush", "Checkout rush"])
            axis.grid(axis="y", alpha=.2)
            axis.spines[["top", "right"]].set_visible(False)
        cats.legend(frameon=False, loc="lower center", fontsize=8)
        save(fig, args.out, "welfare_rating")

    fig, ax = chart("DQN price choices by forecast", "Share of days (%)")
    selected = daily[daily.policy == "DQN pricing"]
    table = pd.crosstab(selected.forecast, selected.price, normalize="index").reindex(
        index=DEMAND_LABELS, columns=PRICES, fill_value=0) * 100
    bottom = np.zeros(len(DEMAND_LABELS))
    for price, color in zip(PRICES, ("#d5b478", "#a3b87f", "#5eaa93", "#507d9a", "#655d8b")):
        ax.bar(DEMAND_LABELS, table[price], bottom=bottom, label=f"${price}", color=color, width=.55)
        bottom += table[price].to_numpy()
    ax.set_ylim(0, 100)
    ax.legend(loc="upper center", bbox_to_anchor=(.5, -.09), ncols=5, frameon=False)
    save(fig, args.out, "forecast_choices")

    fig, ax = chart("Validation: choosing the fixed price", "Mean 30-day profit ($)")
    means = validation.groupby("price").total_profit.mean().reindex(PRICES)
    ax.bar([f"${price}" for price in PRICES], means, color=["#ae8668" if p != means.idxmax() else COLORS[-1] for p in PRICES])
    ax.axhline(0, color="#725548", linewidth=.8)
    save(fig, args.out, "validation_prices")

    fig, ax = chart("Pricing DQN training", "30-day net profit ($)")
    ax.plot(training.episode, training.profit, alpha=.15, color=COLORS[-1])
    ax.plot(training.episode, training.profit.rolling(60, min_periods=1).mean(), color=COLORS[-1], label="60-run mean")
    ax.set_xlabel("Training episode")
    ax.legend(frameon=False)
    save(fig, args.out, "training_profit")

    if "potential_after" in daily and (daily.demand_multiplier != 1).any():
        example = selected[selected.scenario == "lunch-rush"]
        first_seed = example.seed.iloc[0]
        days = example[example.seed == first_seed].sort_values("day")
        fig, axes = plt.subplots(3, 1, sharex=True, figsize=(8, 7), layout="constrained")
        fig.patch.set_facecolor("#faf5eb")
        fig.suptitle("How recent reviews change later traffic", x=.07, ha="left", fontweight="bold", color="#294838")
        axes[0].plot(days.day, days.recent_rating_close, color=COLORS[-1], label="Recent rating at close")
        axes[0].axhline(4, color="#a3927f", linestyle=":", linewidth=1)
        axes[0].set_ylabel("Recent stars")
        axes[1].plot(days.day, days.demand_multiplier, color=COLORS[1])
        axes[1].axhline(1, color="#a3927f", linestyle=":", linewidth=1)
        axes[1].set_ylabel("Traffic multiplier")
        axes[2].plot(days.day, days.potential_before, "--", color=COLORS[0], label="Before reputation")
        axes[2].plot(days.day, days.potential_after, color=COLORS[1], label="After reputation")
        axes[2].plot(days.day, days.arrivals, color=COLORS[-1], label="Entered at chosen price")
        axes[2].set(xlabel="Day", ylabel="Guests")
        axes[2].legend(ncols=3, fontsize=8, frameon=False)
        for ax in axes:
            ax.set_facecolor("#fffaf1")
            ax.grid(axis="y", alpha=.22)
            ax.spines[["top", "right"]].set_visible(False)
        save(fig, args.out, "reputation_traffic")
    print(f"Saved pricing charts to {args.out}.")

if __name__ == "__main__":
    main()

