"""Matched-market evaluation of fixed and rule strategies plus frozen DQN runs."""
import argparse
import json
from pathlib import Path
import pandas as pd
import torch

from dqn_agent import greedy_action, load_network
from environment import PRICES, SCENARIOS
from management import CONFIG, FEATURES, HOLDOUT, ManagementEnv, cases
from ppo_agent import load_ppo
from train_management import rollout

METRICS = ("total_profit", "revenue", "store_rating", "average_pet_happiness", "average_wait",
           "service_rate", "lost_rate", "payroll", "inventory_cost", "restock_cost",
           "holding_cost", "other_cost", "shortages", "profitable", "episode_reward",
           "profit_before_shock", "profit_after_shock")

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, default=Path("results/management"))
    parser.add_argument("--market-seeds", type=int, default=60, help="Familiar markets per scenario.")
    parser.add_argument("--holdout-seeds", type=int, default=60)
    args = parser.parse_args()
    if min(args.market_seeds, args.holdout_seeds) < 2:
        parser.error("Each scenario needs at least two matched market seeds.")
    torch.set_num_threads(1)
    root = args.input
    manifest = json.loads((root / "training_manifest.json").read_text(encoding="utf-8"))
    if manifest["config"] != CONFIG or tuple(manifest["features"]) != FEATURES:
        parser.error("Current configuration must match the saved training configuration.")
    validation = cases(2, manifest["validation_seed"], manifest["validation_markets"], SCENARIOS)
    test = cases(3, 20263, args.market_seeds, SCENARIOS)
    holdout = cases(4, 20264, args.holdout_seeds, [HOLDOUT])
    cases_frame = pd.DataFrame([dict(split=split, scenario=sc, market_seed=seed)
                                for split, group in (("validation", validation), ("familiar", test), ("unseen", holdout))
                                for sc, seed in group])
    cases_frame.to_csv(root / "markets.csv", index=False)
    env = ManagementEnv("V1")
    validation_rows = []
    for price in PRICES:
        for case in validation:
            metrics, _ = rollout(env, case, lambda state: env.rule_plan(price=price))
            validation_rows.append(dict(price=price, scenario=case[0], market_seed=case[1],
                                        total_profit=metrics["total_profit"]))
    scan = pd.DataFrame(validation_rows)
    scan.to_csv(root / "fixed_price_validation.csv", index=False)
    best = int(scan.groupby("price").total_profit.mean().idxmax())
    rows, daily_rows, run_rows = [], [], []
    policies = [("Fixed", -1, env, lambda state: env.rule_plan(price=best)),
                ("Rule-based", -1, env, lambda state: env.rule_plan())]
    labels = manifest["versions"] + (["PPO-V3"] if manifest.get("ppo") else [])
    for label in labels:
        is_ppo = label == "PPO-V3"
        for seed in manifest["seeds"]:
            path = root / label / f"seed-{seed}"
            report = json.loads((path / "run.json").read_text())
            assert report["steps"] == manifest["daily_steps"]
            run_rows.append(report)
            engine = ManagementEnv("V3" if is_ppo else label)
            loader = load_ppo if is_ppo else load_network
            network = loader(path / "model.pt", torch.device("cpu"), inputs=len(FEATURES),
                             actions=engine.action_space.n)
            policies.append((label, seed, engine,
                             lambda state, engine=engine, network=network:
                             engine.decode(greedy_action(network, state))))
    for name, seed, engine, policy in policies:
        for split, bag in (("familiar", test), ("unseen", holdout)):
            for scenario, market in bag:
                metrics, days = rollout(engine, (scenario, market), policy)
                shock = engine.cafe.market_change_day
                keys = dict(policy=name, model_seed=seed, split=split, scenario=scenario, market_seed=market)
                rows.append(dict(**keys, **metrics, episode_reward=sum(d["daily_reward"] for d in days),
                                 profit_before_shock=sum(d["daily_profit"] for d in days[shock-7:shock]),
                                 profit_after_shock=sum(d["daily_profit"] for d in days[shock:shock+7])))
                for day in days:
                    names = ("day", "price", "forecast", "lounge_resting", "forced_rest", "planned_staff",
                             "actual_staff", "inventory_decision", "pending_stock", "arrived_stock", "stock",
                             "arrivals", "served", "lost", "waiting", "shortages", "rating", "cat_happiness",
                             "market_changed", "daily_profit", "total_profit", "daily_reward", "revenue", "potential_demand",
                             "payroll", "restock_cost", "holding_cost", "other_cost")
                    daily_rows.append(dict(**keys, **{k: day[k] for k in names}))
        print(f"Evaluated {name} seed {seed} on {len(test) + len(holdout)} matched markets", flush=True)
    frame = pd.DataFrame(rows)
    frame.to_csv(root / "evaluation.csv", index=False)
    pd.DataFrame(daily_rows).to_csv(root / "daily.csv", index=False)
    pd.DataFrame(run_rows).to_csv(root / "training_runs.csv", index=False)
    seed_stats = frame.groupby(["split", "policy", "model_seed"])[list(METRICS)].mean()
    seed_stats.to_csv(root / "seed_means.csv")
    summary = frame.groupby(["split", "policy"])[list(METRICS)].agg(["mean", "std"])
    summary.columns = ["_".join(pair) for pair in summary.columns]
    seeds = seed_stats.groupby(level=["split", "policy"]).std().add_suffix("_training_seed_std")
    summary.join(seeds).to_csv(root / "summary.csv")
    meta = dict(fixed_price=best, test_seed=20263, holdout_seed=20264,
                familiar_markets=len(test), unseen_markets=len(holdout),
                budget=manifest["daily_steps"])
    (root / "evaluation_manifest.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(summary[["total_profit_mean", "store_rating_mean", "average_pet_happiness_mean"]].round(2))

if __name__ == "__main__":
    main()

