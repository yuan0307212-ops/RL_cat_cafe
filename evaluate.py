import argparse
from collections import Counter
from pathlib import Path
import numpy as np
import pandas as pd
from baseline import RandomPolicy, fixed_policy, rule_based
from environment import ACTIONS, CafeEnv, SCENARIOS, STEPS

METRICS = {
    "total_profit": "Total profit ($)", "service_rate": "Customer service rate",
    "average_pet_happiness": "Average pet happiness", "stockout_rate": "Stockout rate",
    "cumulative_reward": "Cumulative reward", "store_rating": "Store rating (out of 5)",
    "average_wait": "Average waiting shifts per customer",
    "unserved_lost": "Guests leaving before ordering",
    "unpaid_lost": "Guests leaving before paying",
    "average_cleanliness": "Average cleanliness",
    "profitable_rate": "Profitable runs",
    "cat_visits": "Guest play sessions with cats",
}
POLICIES = ["Random", "Fixed staffing", "Queue rules", "DQN"]

def summarize(results):
    stats = results.groupby(["scenario", "policy"])[list(METRICS)].agg(["mean", "std"])
    stats = stats.reindex(pd.MultiIndex.from_product([SCENARIOS, POLICIES], names=["scenario", "policy"]))
    stats.columns = [f"{metric}_{stat}" for metric, stat in stats.columns]
    return stats

def main():
    import torch
    from dqn_agent import greedy_action, load_network, resolve_device

    parser = argparse.ArgumentParser()
    parser.add_argument("--episodes", type=int, default=100, help="Episodes per policy and scenario.")
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--model", type=Path, default=Path("results/dqn.pt"))
    parser.add_argument("--out", type=Path, default=Path("results"))
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    args = parser.parse_args()
    if args.episodes < 2 or not 0 <= args.seed < 2**63:
        parser.error("Use at least 2 episodes and a seed in [0, 2**63).")
    torch.set_num_threads(1)
    model = load_network(args.model, resolve_device(args.device))
    seeds = np.random.default_rng(args.seed)
    rows = []
    for scenario in SCENARIOS:
        for episode in range(1, args.episodes + 1):
            seed, exploration = map(int, seeds.integers(0, 2**63, size=2))
            policies = (RandomPolicy(len(ACTIONS), exploration), fixed_policy, rule_based,
                        lambda state: greedy_action(model, state))
            reference = None
            for name, policy in zip(POLICIES, policies):
                env = CafeEnv()
                state, _ = env.reset(seed=seed, options={"scenario": scenario})
                events = (env.arrivals, env.needs, env.patience)
                if reference is None:
                    reference = events
                assert all(np.array_equal(a, b) for a, b in zip(events, reference))
                actions = Counter()
                for _ in range(STEPS):
                    action = policy(state)
                    actions[action] += 1
                    state, _, done, truncated, info = env.step(action)
                assert done and not truncated
                info["profitable_rate"] = int(info["total_profit"] > 0)
                rows.append(dict(scenario=scenario, policy=name, episode=episode, scenario_seed=seed,
                                 arrivals=env.total_arrivals,
                                 **{key: info[key] for key in METRICS},
                                 **{f"action_{i}": actions[i] for i in range(len(ACTIONS))}))
    results = pd.DataFrame(rows)
    stats = summarize(results)
    args.out.mkdir(parents=True, exist_ok=True)
    results.to_csv(args.out / "evaluation.csv", index=False)
    stats.to_csv(args.out / "evaluation_summary.csv")
    print(stats.round(4).to_string())

if __name__ == "__main__":
    main()

