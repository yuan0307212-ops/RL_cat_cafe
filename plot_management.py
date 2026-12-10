"""Render ten figures directly from the management experiment CSV files."""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ORDER = ["Fixed", "Rule-based", "V1", "V2", "V3", "PPO-V3"]
PALETTE = dict(zip(ORDER, ("#997652", "#5979a2", "#886592", "#427f8a", "#245949", "#b15a48")))

def format_axis(ax, label):
    ax.set_ylabel(label)
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", alpha=.2)
    ax.set_axisbelow(True)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, default=Path("results/management"))
    args = parser.parse_args()
    root = args.input
    out = root / "plots"
    out.mkdir(exist_ok=True)
    trials = pd.read_csv(root / "evaluation.csv")
    daily = pd.read_csv(root / "daily.csv")
    runs = pd.read_csv(root / "training_runs.csv")
    familiar = trials[trials.split == "familiar"]
    labels = [name for name in ORDER if name in set(trials.policy)]

    def layout(title, rows=1):
        fig, axs = plt.subplots(rows, figsize=(9, 4.6 if rows == 1 else 6.6),
                                layout="constrained", squeeze=False)
        fig.suptitle(title, x=.09, ha="left", fontweight="bold", color="#23483d")
        return fig, axs[:, 0]

    def save(fig, name):
        fig.savefig(out / f"{name}.png", dpi=155)
        plt.close(fig)

    fig, (ax,) = layout("Learning curves across training seeds")
    for version, group in runs.groupby("version", sort=False):
        series = []
        for seed in group.seed:
            train = pd.read_csv(root / version / f"seed-{seed}" / "training.csv")
            series.append(train.set_index("steps").reward.rolling(20, min_periods=1).mean())
        curves = pd.concat(series, axis=1)
        x, mean, sigma = curves.index, curves.mean(axis=1), curves.std(axis=1).fillna(0)
        ax.plot(x, mean, label=version, color=PALETTE[version])
        ax.fill_between(x, mean-sigma, mean+sigma, alpha=.16, color=PALETTE[version])
    format_axis(ax, "Episode reward, rolling 20")
    ax.set_xlabel("Daily training decisions")
    ax.legend(frameon=False)
    save(fig, "01_learning_curves")

    positions = np.arange(len(labels))
    for title, metric, unit, name in [
            ("Net profit over 30 days", "total_profit", "Net profit ($)", "02_profit"),
            ("Final store rating", "store_rating", "Stars", "03_rating"),
            ("Average cat happiness", "average_pet_happiness", "Happiness (%)", "04_cat_happiness")]:
        fig, (ax,) = layout(title)
        for j, split in enumerate(("familiar", "unseen")):
            grouped = trials[trials.split == split].groupby("policy")[metric].agg(["mean", "std"]).reindex(labels)
            scale = 100 if metric == "average_pet_happiness" else 1
            ax.bar(positions + (j-.5)*.38, grouped["mean"]*scale, .34, yerr=grouped["std"]*scale,
                   capsize=3, label=split.title(), color=("#356f62", "#b38a57")[j])
        ax.set_xticks(positions, labels)
        format_axis(ax, unit)
        ax.set_ylim(bottom=0) if metric != "total_profit" else ax.axhline(0, color="#888")
        ax.legend(frameon=False)
        save(fig, name)

    example_seed = daily[(daily.split == "familiar") & (daily.scenario == "lunch-rush")].market_seed.iloc[0]
    version = runs.version.iloc[-1]
    example = daily[(daily.market_seed == example_seed) & (daily.policy == "Rule-based")]
    for label in ("V3", "PPO-V3") if version == "PPO-V3" and "V3" in labels else (version,):
        first_seed = runs.loc[runs.version == label, "seed"].iloc[0]
        example = pd.concat([example, daily[(daily.market_seed == example_seed)
                                             & (daily.policy == label)
                                             & (daily.model_seed == first_seed)]])
    shock = int(example.loc[example.market_changed == 1, "day"].iloc[0])
    for title, fields, units, name in [
            ("Roster and customer arrivals", ("actual_staff", "arrivals"), ("Staff on duty", "Arrivals"), "05_staff_arrivals"),
            ("Stock ordered and stock on hand", ("pending_stock", "stock"), ("Ordered for tomorrow", "Closing stock"), "06_stock_replenishment"),
            ("Daily price and realized demand", ("price", "arrivals"), ("Price ($)", "Arrivals"), "07_price_demand")]:
        fig, axs = layout(title + " on one matched market", 2)
        for ax, field, unit in zip(axs, fields, units):
            for label, part in example.groupby("policy"):
                ax.step(part.day, part[field], where="mid", label=label, color=PALETTE[label])
                if name == "07_price_demand" and field == "arrivals":
                    ax.plot(part.day, part.potential_demand, "--", alpha=.55, color=PALETTE[label],
                            label=f"{label} potential")
            ax.axvline(shock, color="#ad6c69", linestyle=":", label="Market changes" if field == fields[0] else None)
            format_axis(ax, unit)
        axs[0].legend(frameon=False, ncols=3)
        if name == "07_price_demand":
            axs[-1].legend(frameon=False, ncols=2, fontsize=8)
        axs[-1].set_xlabel("Day")
        save(fig, name)

    fig, (ax,) = layout("Profit in the seven days before and after market change")
    for j, (field, label) in enumerate((("profit_before_shock", "Before"), ("profit_after_shock", "After"))):
        grouped = familiar.groupby("policy")[field].agg(["mean", "std"]).reindex(labels)
        ax.bar(positions + (j-.5)*.36, grouped["mean"], .33, yerr=grouped["std"], capsize=3,
               color=("#8da3a0", "#356f62")[j], label=label)
    ax.set_xticks(positions, labels)
    format_axis(ax, "Net profit ($)")
    ax.legend(frameon=False)
    save(fig, "08_market_change")

    fig, axs = layout("Training efficiency by policy and action count" if "PPO-V3" in labels
                      else "Action space size and training efficiency", 2)
    groups = runs.groupby(["actions", "version"], sort=True)
    axis_labels = [f"{v} / {n} actions" for n, v in groups.groups]
    summaries = groups.training_seconds.agg(["mean", "std"])
    axs[0].bar(axis_labels, summaries["mean"], yerr=summaries["std"].fillna(0), color="#356f62", capsize=4)
    format_axis(axs[0], "Training seconds")
    for index, (_, group) in enumerate(groups):
        reached = group.target_steps.dropna()
        if len(reached):
            axs[1].scatter([index]*len(reached), reached, s=55, color="#356f62")
        budget = group.steps.iloc[0]
        axs[1].text(index, budget*1.03, f"{len(reached)}/{len(group)} reached", ha="center", fontsize=9)
        axs[1].scatter([index]*(len(group)-len(reached)), [budget]*(len(group)-len(reached)),
                       marker="x", color="#b26b59")
    axs[1].set_xticks(range(len(axis_labels)), axis_labels)
    axs[1].set_ylim(0, runs.steps.max()*1.17)
    format_axis(axs[1], "Steps to validation target")
    save(fig, "09_training_efficiency")

    fig, (ax,) = layout("Revenue and operating costs on familiar markets")
    costs = familiar.groupby("policy")[["revenue", "payroll", "restock_cost", "holding_cost", "other_cost"]].mean().reindex(labels)
    ax.bar(positions-.19, costs["revenue"], .34, color="#356f62", label="Revenue")
    bottom = np.zeros(len(labels))
    for col, caption, color in (("payroll", "Wages", "#647aa0"), ("restock_cost", "Orders", "#b68a58"),
                               ("holding_cost", "Holding", "#ae6e65"), ("other_cost", "Other", "#8e829e")):
        ax.bar(positions+.19, costs[col], .34, bottom=bottom, color=color, label=caption)
        bottom += costs[col].to_numpy()
    ax.set_xticks(positions, labels)
    format_axis(ax, "Average amount ($)")
    ax.legend(frameon=False, ncols=5, fontsize=8)
    save(fig, "10_costs_revenue")
    print(f"Saved 10 figures in {out}")

if __name__ == "__main__":
    main()

