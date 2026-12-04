"""Evaluate dynamic pricing on disjoint validation and test days."""
import argparse
import csv
import json
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from dqn_agent import greedy_action, load_network, resolve_device
from environment import DEMAND_LABELS, PRICES, SCENARIOS
from pricing import (HAPPINESS_TARGET, JOINT_ACTIONS, LEGACY_PRICE_FEATURES, PRICE_FEATURES,
                     RATING_TARGET, PricingEnv, forecast_policy, rest_action)

POLICIES = ("Fixed price", "Forecast rule", "DQN pricing")
METRICS = ("total_profit", "store_rating", "average_pet_happiness", "service_rate",
           "profitable", "meets_quality", "rest_days", "rest_disappointed", "post_change_profit_7d")

def cases(master_seed, episodes):
    rng = np.random.default_rng(master_seed)
    return [(scenario, int(seed)) for scenario in SCENARIOS for seed in rng.integers(2**63, size=episodes)]

def simulate(case, policy, *, reputation_feedback=True, hidden_market=True, lounge_control=True):
    scenario, seed = case
    pricing = PricingEnv(reputation_feedback=reputation_feedback, hidden_market=hidden_market,
                         lounge_control=lounge_control)
    state = pricing.reset(seed, scenario)
    done, days = False, []
    while not done:
        state, _, done, info = pricing.step(policy(state))
        days.append(info)
    metrics = pricing.cafe.metrics()
    metrics.update(profitable=int(metrics["total_profit"] > 0),
                   meets_quality=int(metrics["store_rating"] >= RATING_TARGET and
                                     metrics["average_pet_happiness"] >= HAPPINESS_TARGET))
    change = pricing.cafe.market_change_day
    metrics["post_change_profit_7d"] = (sum(day["daily_profit"] for day in days[change:change + 7])
                                        if change is not None else None)
    return metrics, days

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--validation-episodes", type=int, default=40, help="Per traffic scenario.")
    parser.add_argument("--test-episodes", type=int, default=100, help="Per traffic scenario and policy.")
    parser.add_argument("--validation-seed", type=int, default=20261)
    parser.add_argument("--test-seed", type=int, default=20262)
    parser.add_argument("--model", type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--no-reputation-feedback", action="store_true")
    parser.add_argument("--device", choices=["cpu", "cuda", "auto"], default="cpu")
    args = parser.parse_args()
    if min(args.validation_episodes, args.test_episodes) < 2 or args.validation_seed == args.test_seed:
        parser.error("Use at least two episodes per scenario, and distinct validation and test seeds.")
    torch.set_num_threads(1)
    feedback = not args.no_reputation_feedback
    folder = Path("results" if feedback else "results/pricing_no_feedback")
    args.out = args.out or folder
    features = PRICE_FEATURES if feedback else LEGACY_PRICE_FEATURES
    network = load_network(args.model or folder / "pricing_dqn.pt", resolve_device(args.device),
                           inputs=features, actions=JOINT_ACTIONS if feedback else len(PRICES))
    validation = cases(args.validation_seed, args.validation_episodes)
    test = cases(args.test_seed, args.test_episodes)
    assert not {seed for _, seed in validation} & {seed for _, seed in test}
    sweep = []
    for index, price in enumerate(PRICES):
        for case in validation:
            metrics, _ = simulate(case, lambda state: rest_action(state, index), reputation_feedback=feedback)
            sweep.append(dict(price=price, scenario=case[0], seed=case[1], **metrics))
    sweep_frame = pd.DataFrame(sweep)
    fixed = int(sweep_frame.groupby("price")["total_profit"].mean().idxmax())
    rules = (lambda state: rest_action(state, PRICES.index(fixed)), forecast_policy,
             lambda state: greedy_action(network, state))
    trials, daily = [], []
    for case in test:
        scenario, seed = case
        for name, policy in zip(POLICIES, rules):
            metrics, days = simulate(case, policy, reputation_feedback=feedback)
            trials.append(dict(scenario=scenario, seed=seed, policy=name, **metrics))
            daily.extend(dict(scenario=scenario, seed=seed, policy=name, day=day,
                              **{**record, "forecast": DEMAND_LABELS[record["forecast"]]})
                         for day, record in enumerate(days, start=1))
    frame = pd.DataFrame(trials)
    daily_frame = pd.DataFrame(daily)
    args.out.mkdir(parents=True, exist_ok=True)
    frame.to_csv(args.out / "pricing_test.csv", index=False)
    daily_frame.to_csv(args.out / "pricing_days.csv", index=False)
    sweep_frame.to_csv(args.out / "pricing_validation.csv", index=False)
    total = frame.assign(scenario="all")
    stats = pd.concat([frame, total], ignore_index=True).groupby(["scenario", "policy"])[list(METRICS)].agg(["mean", "std"])
    stats.columns = ["_".join(col) for col in stats.columns]
    stats["bottom_10pct_profit"] = (pd.concat([frame, total], ignore_index=True)
        .groupby(["scenario", "policy"]).total_profit
        .agg(lambda values: values.nsmallest(max(1, int(np.ceil(.1 * len(values))))).mean()))
    stats.to_csv(args.out / "pricing_summary.csv")
    pivot = frame.pivot(index=["scenario", "seed"], columns="policy", values="total_profit")
    rng = np.random.default_rng(812161)
    contrasts = []
    for baseline in POLICIES[:2]:
        for scenario in ("all", *SCENARIOS):
            sample = pivot if scenario == "all" else pivot.xs(scenario)
            difference = (sample["DQN pricing"] - sample[baseline]).to_numpy()
            if scenario == "all":
                groups = [difference[pivot.index.get_level_values("scenario") == group] for group in SCENARIOS]
                bootstrap = np.mean([rng.choice(values, size=(4000, len(values))).mean(axis=1)
                                     for values in groups], axis=0)
            else:
                bootstrap = rng.choice(difference, size=(4000, len(difference))).mean(axis=1)
            low, high = np.quantile(bootstrap, [.025, .975])
            contrasts.append(dict(scenario=scenario, baseline=baseline, count=len(sample),
                                  mean_difference=difference.mean(), ci_low=low, ci_high=high))
    with (args.out / "pricing_paired_profit.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(contrasts[0]))
        writer.writeheader()
        writer.writerows(contrasts)
    (args.out / "pricing_experiment.json").write_text(json.dumps(dict(best_fixed_price=fixed,
        validation_seed=args.validation_seed, test_seed=args.test_seed,
        validation_episodes_per_scenario=args.validation_episodes, test_episodes_per_scenario=args.test_episodes,
        rating_target=RATING_TARGET, happiness_target=HAPPINESS_TARGET,
        reputation_feedback=feedback, lounge_control=feedback), indent=2), encoding="utf-8")
    print(f"Best fixed price on validation: ${fixed}", flush=True)
    print(stats[[f"{key}_mean" for key in ("total_profit", "store_rating", "average_pet_happiness",
                                          "meets_quality")]].round(3).to_string(), flush=True)

if __name__ == "__main__":
    main()

