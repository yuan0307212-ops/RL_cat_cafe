"""Train each management DQN with the same number of daily transitions."""
import argparse
import csv
import json
from pathlib import Path
import time

import numpy as np
import torch

from dqn_agent import DQNAgent, greedy_action, load_network, resolve_device
from environment import DAYS, SCENARIOS
from management import CONFIG, FEATURES, VERSIONS, ManagementEnv, cases
from ppo_agent import PPOAgent, load_ppo

def rollout(env, case, policy):
    scenario, seed = case
    state, _ = env.reset(seed=seed, options={"scenario": scenario})
    days = []
    for _ in range(DAYS):
        plan = policy(state)
        state, _, done, _, info = env.run_day(plan)
        days.append(info)
    assert done
    return env.metrics(), days

def validation(env, network, markets):
    rows = [rollout(env, case, lambda state: env.decode(greedy_action(network, state)))[0]
            for case in markets]
    return tuple(float(np.mean([row[key] for row in rows])) for key in
                 ("total_profit", "store_rating", "average_pet_happiness"))

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--versions", nargs="+", choices=VERSIONS, default=list(VERSIONS))
    parser.add_argument("--ppo", action="store_true", help="Also train PPO on the V3 action space.")
    parser.add_argument("--episodes", type=int, default=1200)
    parser.add_argument("--seeds", nargs="+", type=int, default=[42, 43, 44])
    parser.add_argument("--validation-markets", type=int, default=10, help="Per familiar scenario.")
    parser.add_argument("--eval-every", type=int, default=100)
    parser.add_argument("--target-profit", type=float, default=0)
    parser.add_argument("--device", choices=["cpu", "cuda", "auto"], default="cpu")
    parser.add_argument("--out", type=Path, default=Path("results/management"))
    args = parser.parse_args()
    if min(args.episodes, args.validation_markets, args.eval_every) <= 0 or DAYS * args.episodes < 256:
        parser.error("Use at least nine episodes and positive evaluation settings.")
    torch.set_num_threads(1)
    device = resolve_device(args.device)
    markets = cases(2, 20262, args.validation_markets, SCENARIOS)
    args.out.mkdir(parents=True, exist_ok=True)
    manifest = dict(versions=args.versions, seeds=args.seeds, episodes=args.episodes,
                    daily_steps=args.episodes * DAYS, validation_seed=20262,
                    validation_markets=args.validation_markets, eval_every=args.eval_every,
                    target_profit=args.target_profit, config=CONFIG, features=FEATURES)
    manifest_path = args.out / "training_manifest.json"
    if args.ppo:
        manifest["ppo"] = {"version": "V3", "rollout_episodes": 4, "gae_lambda": .95,
                           "clip": .2, "epochs": 4, "batch_size": 64, "learning_rate": 3e-4,
                           "entropy_weight": .01, "value_weight": .5}
    canon = json.dumps(manifest, indent=2)
    if manifest_path.exists() and manifest_path.read_text(encoding="utf-8") != canon:
        parser.error("Choose a new --out directory for different experiment settings.")
    manifest_path.write_text(canon, encoding="utf-8")

    for label in args.versions + (["PPO-V3"] if args.ppo else []):
        is_ppo = label == "PPO-V3"
        version = "V3" if is_ppo else label
        for seed in args.seeds:
            path = args.out / label / f"seed-{seed}"
            path.mkdir(parents=True, exist_ok=True)
            env = ManagementEnv(version)
            validator = ManagementEnv(version)
            agent_class = PPOAgent if is_ppo else DQNAgent
            agent = agent_class(len(FEATURES), env.action_space.n, seed, device, gamma=CONFIG["gamma"])
            rng = np.random.default_rng(seed)
            steps, elapsed = 0, 0.0
            reached = None
            with (path / "training.csv").open("w", newline="") as file, (
                    path / "validation.csv").open("w", newline="") as valid_file:
                log, check = csv.writer(file), csv.writer(valid_file)
                log.writerow(["episode", "steps", "seed", "scenario", "market_seed", "reward",
                              "profit", "epsilon", "loss", "updates", "training_seconds"])
                check.writerow(["episode", "steps", "profit", "rating", "happiness", "target_met"])
                initial = validation(validator, agent.online, markets)
                initial_hit = (initial[0] >= args.target_profit and
                               initial[1] >= CONFIG["reward"]["rating_target"] and
                               initial[2] >= CONFIG["reward"]["happiness_target"])
                reached = 0 if initial_hit else None
                check.writerow([0, 0, *initial, int(initial_hit)])
                for episode in range(1, args.episodes + 1):
                    start = time.perf_counter()
                    scenario = SCENARIOS[(episode - 1) % len(SCENARIOS)]
                    market = 2**60 + int(rng.integers(2**60))
                    state, _ = env.reset(seed=market, options={"scenario": scenario})
                    epsilon = max(.06, 1 - (episode - 1) / max(1, args.episodes * .78))
                    rewarded, losses = 0., []
                    for _ in range(DAYS):
                        if is_ppo:
                            action, log_prob, value = agent.sample(state)
                        else:
                            action = agent.act(state, epsilon)
                        upcoming, reward, done, _, _ = env.step(action)
                        if is_ppo:
                            agent.buffer.append((state, action, log_prob, value, reward, done))
                        else:
                            agent.replay.add(state, action, reward, upcoming, done)
                            if steps % 2 == 0:
                                loss = agent.learn()
                                if loss is not None:
                                    losses.append(loss)
                        steps += 1
                        rewarded += reward
                        state = upcoming
                    evaluate_now = episode % args.eval_every == 0 or episode == args.episodes
                    if is_ppo and (len(agent.buffer) >= 4 * DAYS or evaluate_now):
                        losses.append(agent.learn())
                    elapsed += time.perf_counter() - start
                    log.writerow([episode, steps, seed, scenario, market, rewarded, env.cafe.profit,
                                  "" if is_ppo else epsilon, np.mean(losses) if losses else "",
                                  agent.updates, elapsed])
                    if evaluate_now:
                        scores = validation(validator, agent.online, markets)
                        hit = (scores[0] >= args.target_profit and scores[1] >= CONFIG["reward"]["rating_target"]
                               and scores[2] >= CONFIG["reward"]["happiness_target"])
                        if hit and reached is None:
                            reached = steps
                        check.writerow([episode, steps, *scores, int(hit)])
                        file.flush()
                        valid_file.flush()
                assert agent.updates > 0
            agent.save(path / "model.pt")
            loader = load_ppo if is_ppo else load_network
            restored = loader(path / "model.pt", device, inputs=len(FEATURES), actions=env.action_space.n)
            assert greedy_action(restored, state) == greedy_action(agent.online, state)
            report = dict(version=label, seed=seed, actions=int(env.action_space.n), steps=steps,
                          updates=agent.updates, target_steps=reached, training_seconds=elapsed)
            (path / "run.json").write_text(json.dumps(report), encoding="utf-8")
            print(report, flush=True)

if __name__ == "__main__":
    main()

