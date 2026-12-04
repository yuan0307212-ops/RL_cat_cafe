"""Replay price policies on one market and plot the measured daily results."""
import argparse
from pathlib import Path
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
from dqn_agent import greedy_action, load_network
from environment import PRICES, SCENARIOS
from pricing import JOINT_ACTIONS, PRICE_FEATURES, PricingEnv, forecast_policy

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--scenario", choices=SCENARIOS, default="lunch-rush")
    parser.add_argument("--out", type=Path, default=Path("results"))
    parser.add_argument("--model", type=Path, default=Path("results/pricing_dqn.pt"))
    args = parser.parse_args()
    torch.set_num_threads(1)
    model = load_network(args.model, torch.device("cpu"),
                         inputs=PRICE_FEATURES, actions=JOINT_ACTIONS)
    rows = []
    for label, policy in [("Forecast rule", forecast_policy), ("Trained DQN", lambda s: greedy_action(model, s))]:
        env = PricingEnv()
        state = env.reset(args.seed, args.scenario)
        done = False
        while not done:
            before = env.cafe.profit
            state, _, done, info = env.step(policy(state))
            rows.append(dict(policy=label, seed=args.seed, scenario=args.scenario,
                             day=env.cafe.day, price=info["price"], arrivals=info["arrivals"],
                             rest=info["rest"], cat_happiness=info["cat_happiness"],
                             market_changed=info["market_changed"], complaints=info["complaints"],
                             abandoned=info["abandoned"],
                             daily_profit=env.cafe.profit - before, cumulative_profit=env.cafe.profit,
                             rating=env.cafe.rating))
    args.out.mkdir(parents=True, exist_ok=True)
    stem = f"replay_{args.scenario}_{args.seed}"
    csv_path = args.out / f"{stem}.csv"
    pd.DataFrame(rows).to_csv(csv_path, index=False)
    data = pd.read_csv(csv_path)
    price_wide = data.pivot(index="day", columns="policy", values="price")
    rest_wide = data.pivot(index="day", columns="policy", values="rest")
    different = (price_wide.iloc[:, 0] != price_wide.iloc[:, 1]) | (rest_wide.iloc[:, 0] != rest_wide.iloc[:, 1])
    fork = int(different[different].index[0]) if different.any() else None
    change_days = data.loc[data.market_changed == 1, "day"]
    shock = int(change_days.iloc[0]) if len(change_days) else None
    fig, axes = plt.subplots(5, 1, sharex=True, figsize=(9, 10), layout="constrained")
    for (policy, group), color in zip(data.groupby("policy", sort=False), ("#496d9a", "#28705d")):
        axes[0].plot(group.day, group.cumulative_profit, label=policy, color=color, linewidth=2)
        axes[1].step(group.day, group.price, where="mid", color=color)
        rest = group[group.rest == 1]
        axes[1].scatter(rest.day, rest.price, marker="s", facecolors="white", edgecolors=color, zorder=3)
        axes[2].plot(group.day, group.arrivals, color=color, alpha=.85)
        axes[3].plot(group.day, 100 * group.cat_happiness, color=color)
        axes[4].plot(group.day, group.rating, color=color)
        print(f"{policy}: final net profit ${group.cumulative_profit.iloc[-1]:+d}")
    axes[0].axhline(0, linewidth=.8, color="#958578")
    axes[0].legend(frameon=False)
    axes[1].set_title("Square marker = cat lounge resting", loc="left", fontsize=9)
    for axis, label in zip(axes, ("Cumulative profit ($)", "Coffee price ($)", "Guests entered",
                                  "Cat happiness (%)", "Store rating (/5)")):
        axis.set_ylabel(label)
        axis.grid(alpha=.2)
        axis.spines[["top", "right"]].set_visible(False)
        for day, tone, name in ((fork, "#8e633c", "First different decision"),
                                (shock, "#a34760", "Market changes")):
            if day is not None:
                axis.axvline(day, color=tone, linewidth=1, linestyle=":",
                             label=name if axis is axes[0] else None)
    axes[0].legend(frameon=False, ncols=2, fontsize=8)
    axes[-1].set_xlabel("Day")
    fig.suptitle(f"Decision divergence - {args.scenario}, seed {args.seed}", fontweight="bold")
    fig.savefig(args.out / f"decision_fork_{args.scenario}_{args.seed}.png", dpi=160)
    plt.close(fig)
    print(f"Decision divergence: day {fork}; hidden market change: day {shock}. Data: {csv_path}")

if __name__ == "__main__":
    main()

