"""Measure frozen intermediate policies on the same unseen market seeds."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from dqn_agent import greedy_action, load_network
from environment import PRICES, SCENARIOS
from evaluate_pricing import cases, simulate
from pricing import JOINT_ACTIONS, PRICE_FEATURES

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, default=Path("results"))
    parser.add_argument("--episodes", type=int, default=60, help="Held-out markets per traffic scenario.")
    parser.add_argument("--seed", type=int, default=20263)
    args = parser.parse_args()
    if args.episodes < 2:
        parser.error("Use at least two held-out markets per scenario.")
    torch.set_num_threads(1)
    paths = sorted((args.input / "learning_checkpoints").glob("*.pt"), key=lambda p: int(p.stem))
    if len(paths) < 2 or int(paths[0].stem):
        parser.error("Training checkpoints, including episode 0, are required.")
    matched = cases(args.seed, args.episodes)
    example = next(case for case in matched if case[0] == "lunch-rush")
    rows, trace = [], []
    for path in paths:
        stage = int(path.stem)
        model = load_network(path, torch.device("cpu"), inputs=PRICE_FEATURES, actions=JOINT_ACTIONS)
        for scenario, seed in matched:
            metrics, days = simulate((scenario, seed), lambda state: greedy_action(model, state))
            rows.append(dict(episodes=stage, scenario=scenario, seed=seed,
                             **{metric: metrics[metric] for metric in (
                                 "total_profit", "store_rating", "average_pet_happiness", "service_rate")}))
            if (scenario, seed) == example:
                trace.extend(dict(episodes=stage, scenario=scenario, seed=seed, day=day, **event)
                             for day, event in enumerate(days, 1))
        print(f"Compared checkpoint {stage} on {len(matched)} unseen markets.", flush=True)
    frame = pd.DataFrame(rows)
    history = pd.DataFrame(trace)
    stats = frame.groupby("episodes").agg(mean_profit=("total_profit", "mean"),
                                         std_profit=("total_profit", "std"),
                                         mean_rating=("store_rating", "mean"),
                                         mean_happiness=("average_pet_happiness", "mean"),
                                         mean_service=("service_rate", "mean"))
    stats["profitable_rate"] = frame.assign(profitable=frame.total_profit > 0).groupby("episodes").profitable.mean()
    paired = frame.pivot(index=["scenario", "seed"], columns="episodes", values="total_profit")
    rng = np.random.default_rng(624)
    for stage in stats.index:
        difference = paired[stage] - paired[0]
        strata = [difference.xs(scenario).to_numpy() for scenario in SCENARIOS]
        bootstrap = np.mean([rng.choice(group, size=(4000, len(group))).mean(axis=1) for group in strata], axis=0)
        stats.loc[stage, ["gain_over_initial", "gain_ci_low", "gain_ci_high"]] = (
            difference.mean(), *np.quantile(bootstrap, [.025, .975]))
    frame.to_csv(args.input / "learning_trials.csv", index=False)
    stats.to_csv(args.input / "learning_summary.csv")
    history.to_csv(args.input / "learning_example.csv", index=False)

    plots = args.input / "pricing_plots"
    plots.mkdir(exist_ok=True)
    fig, (profit, quality) = plt.subplots(2, 1, sharex=True, figsize=(8, 6), layout="constrained")
    colors = ("#b0714e", "#567caa", "#776799")
    for scenario, color in zip(SCENARIOS, colors):
        means = frame[frame.scenario == scenario].groupby("episodes").total_profit.mean()
        profit.plot(means.index, means, "o--", linewidth=1.2, color=color, label=scenario)
    profit.plot(stats.index, stats.mean_profit, "o-", color="#286957", linewidth=2.4, label="All markets")
    profit.axhline(0, color="#8f8376", linewidth=.8)
    profit.set_ylabel("Mean 30-day profit ($)")
    profit.legend(ncols=2, frameon=False)
    quality.plot(stats.index, stats.mean_service * 100, "o-", label="Service rate", color="#2b7365")
    quality.plot(stats.index, stats.mean_happiness * 100, "s-", label="Cat happiness", color="#9f643e")
    quality.set(xlabel="Training episodes completed", ylabel="Mean (%)", ylim=(0, 100))
    quality.set_xticks(stats.index)
    quality.legend(ncols=2, frameon=False)
    fig.suptitle("Learning progression on identical unseen markets", fontweight="bold")
    for ax in (profit, quality):
        ax.grid(axis="y", alpha=.25)
        ax.spines[["top", "right"]].set_visible(False)
    fig.savefig(plots / "learning_progress.png", dpi=155)
    plt.close(fig)

    fig, (price, arrival, rating) = plt.subplots(3, 1, sharex=True, figsize=(8, 6), layout="constrained")
    for stage, color in [(stats.index[0], "#b0714e"), (stats.index[-1], "#286957")]:
        sample = history[history.episodes == stage]
        label = f"After {stage} training episodes"
        price.step(sample.day, sample.price, where="mid", label=label, color=color)
        arrival.plot(sample.day, sample.arrivals, color=color)
        rating.plot(sample.day, sample.recent_rating_close, color=color)
    price.set(ylabel="Price ($)", yticks=PRICES)
    price.legend(ncols=2, frameon=False)
    arrival.set_ylabel("Guests entered")
    rating.set(xlabel="Day", ylabel="Recent stars", ylim=(1, 5))
    fig.suptitle("Earlier and later policies on the same lunch-rush market", fontweight="bold")
    for ax in (price, arrival, rating):
        ax.grid(axis="y", alpha=.25)
        ax.spines[["top", "right"]].set_visible(False)
    fig.savefig(plots / "learning_example.png", dpi=155)
    plt.close(fig)
    print(stats.round(2).to_string(), flush=True)

if __name__ == "__main__":
    main()

