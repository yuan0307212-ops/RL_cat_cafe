"""Replay a completed manager trial and compare frozen V3 models on its market."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import torch

from dqn_agent import greedy_action, load_network
from environment import DAYS
from management import CONFIG, FEATURES
from manager_trial import new_market, play_day, read_trial, replay
from ppo_agent import load_ppo


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trial", type=Path)
    parser.add_argument("--models", type=Path, default=Path("results/ppo_smoke"))
    args = parser.parse_args()
    torch.set_num_threads(1)
    manifest, decisions = read_trial(args.trial)
    if len(decisions) != DAYS or not decisions[-1]["completed"]:
        parser.error("A complete 30-day trial is required.")
    training = json.loads((args.models / "training_manifest.json").read_text(encoding="utf-8"))
    if (training["config"] != CONFIG or tuple(training["features"]) != FEATURES
            or "V3" not in training["versions"] or not training.get("ppo")):
        parser.error("Choose compatible DQN V3 and PPO V3 models trained together.")
    manager = {"assistant": "Assistant manager", "formal": "Human manager",
               "practice": "Practice manager"}[manifest["kind"]]
    key = dict(scenario=manifest["scenario"], market_seed=manifest["seed"])
    rows, daily = [], []

    def record(label, seed, engine, days):
        rows.append(dict(policy=label, model_seed=seed, **key, **engine.metrics()))
        daily.extend(dict(policy=label, model_seed=seed, **key, **day["outcome"],
                          requested_rest=day["action"][1], requested_staff=day["action"][2],
                          requested_order=day["action"][3]) for day in days)

    engine, _ = replay(manifest, decisions)
    record(manager, None, engine, decisions)
    for label, directory, load in (("DQN V3", "V3", load_network), ("PPO V3", "PPO-V3", load_ppo)):
        for seed in training["seeds"]:
            engine, state = new_market(manifest)
            path = args.models / directory / f"seed-{seed}"
            network = load(path / "model.pt", torch.device("cpu"), inputs=len(FEATURES), actions=90)
            days = []
            for _ in range(DAYS):
                plan = engine.actions[greedy_action(network, state)]
                state, day = play_day(engine, state, plan)
                days.append(day)
            record(label, seed, engine, days)

    frame = pd.DataFrame(rows)
    frame["market_seed"] = str(manifest["seed"])
    timeline = pd.DataFrame(daily)
    prefix = args.trial.with_suffix("")
    frame.to_csv(prefix.with_name(prefix.name + "_comparison.csv"), index=False)
    timeline.to_csv(prefix.with_name(prefix.name + "_daily.csv"), index=False)
    groups = frame.groupby("policy", sort=False)
    metrics = ["total_profit", "store_rating", "average_pet_happiness"]
    print(groups[metrics].mean().to_string())
    labels = list(groups.groups)
    colors = ["#997652", "#245949", "#b15a48"]
    fig, axes = plt.subplots(2, 3, figsize=(11, 6.5), layout="constrained")
    fig.suptitle(f"One matched 30-day market | {manifest['scenario']} | seed {manifest['seed']}",
                 fontweight="bold")
    for ax, metric, title, scale in zip(axes[0], metrics,
                                        ("Net profit ($)", "Store rating", "Cat happiness (%)"),
                                        (1, 1, 100)):
        for i, (label, color) in enumerate(zip(labels, colors)):
            values = groups.get_group(label)[metric] * scale
            ax.bar(i, values.mean(), color=color, alpha=.8)
            ax.scatter([i] * len(values), values, color="#202820", zorder=3, s=14)
        ax.set_title(title)
        ax.set_xticks(range(len(labels)), labels, rotation=14)
        ax.axhline(0, color="#888", lw=.6)
    for ax, metric, title in zip(axes[1], ("total_profit", "rating", "cat_happiness"),
                                 ("Cumulative net profit ($)", "Daily rating", "Daily cat happiness")):
        for label, color in zip(labels, colors):
            values = timeline[timeline.policy == label].groupby("day")[metric].mean()
            ax.plot(values.index, values, color=color)
        ax.set_title(title)
        ax.set_xlabel("Day")
    fig.supxlabel("Bars and lines show policy means. Dots show individual runs on this market.")
    fig.savefig(prefix.with_name(prefix.name + "_comparison.png"), dpi=150)
    plt.close(fig)

    fig, axes = plt.subplots(1, 3, figsize=(11, 3.6), layout="constrained")
    fig.suptitle("Frozen-policy validation during training | mean ± SD across training seeds")
    for label, directory, color in zip(("DQN V3", "PPO V3"), ("V3", "PPO-V3"), colors[1:]):
        validations = pd.concat(pd.read_csv(args.models / directory / f"seed-{seed}" / "validation.csv")
                                for seed in training["seeds"]).groupby("steps")
        for ax, metric, title, scale in zip(axes, ("profit", "rating", "happiness"),
                                            ("Net profit ($)", "Store rating", "Cat happiness (%)"),
                                            (1, 1, 100)):
            scores = validations[metric].agg(["mean", "std"]).fillna(0) * scale
            ax.plot(scores.index, scores["mean"], marker="o", label=label, color=color)
            ax.fill_between(scores.index, scores["mean"] - scores["std"],
                            scores["mean"] + scores["std"], color=color, alpha=.15)
            ax.set_title(title)
            ax.set_xlabel("Daily training decisions")
    axes[0].legend(frameon=False)
    fig.savefig(prefix.with_name(prefix.name + "_validation.png"), dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    main()
