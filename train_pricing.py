import argparse
import csv
from pathlib import Path
import numpy as np
import torch
from dqn_agent import DQNAgent, load_network, resolve_device
from environment import PRICES, SCENARIOS
from pricing import JOINT_ACTIONS, LEGACY_PRICE_FEATURES, PRICE_FEATURES, PricingEnv

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--episodes", type=int, default=1200)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", choices=["cpu", "cuda", "auto"], default="cpu")
    parser.add_argument("--out", type=Path)
    parser.add_argument("--no-reputation-feedback", action="store_true")
    args = parser.parse_args()
    if args.episodes < 10:
        parser.error("Use at least 10 episodes.")
    torch.set_num_threads(1)
    device = resolve_device(args.device)
    seeds = np.random.default_rng(args.seed)
    env = PricingEnv(reputation_feedback=not args.no_reputation_feedback)
    args.out = args.out or Path("results/pricing_no_feedback" if args.no_reputation_feedback else "results")
    features = LEGACY_PRICE_FEATURES if args.no_reputation_feedback else PRICE_FEATURES
    actions = len(PRICES) if args.no_reputation_feedback else JOINT_ACTIONS
    agent = DQNAgent(features, actions, args.seed, device, gamma=.98)
    before = next(agent.online.parameters()).detach().clone()
    args.out.mkdir(parents=True, exist_ok=True)
    milestones = {0, min(100, args.episodes), args.episodes // 4, args.episodes // 2,
                  3 * args.episodes // 4, args.episodes}
    checkpoint_dir = args.out / "learning_checkpoints"
    agent.save(checkpoint_dir / "0000.pt")
    count = 0
    with (args.out / "pricing_training.csv").open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["episode", "scenario", "profit", "reward", "loss", "updates", "seed", "epsilon"])
        for episode in range(1, args.episodes + 1):
            scenario = SCENARIOS[(episode - 1) % len(SCENARIOS)]
            state = env.reset(int(seeds.integers(2**63)), scenario)
            epsilon = max(.06, 1 - (episode - 1) / max(1, args.episodes * .78))
            reward_sum, losses, done = 0, [], False
            while not done:
                action = agent.act(state, epsilon)
                next_state, reward, done, _ = env.step(action)
                agent.replay.add(state, action, reward, next_state, done)
                loss = agent.learn() if count % 2 == 0 else None
                if loss is not None:
                    losses.append(loss)
                count += 1
                reward_sum += reward
                state = next_state
            writer.writerow([episode, scenario, env.cafe.profit, reward_sum,
                             float(np.mean(losses)) if losses else "", agent.updates, args.seed, epsilon])
            if episode in milestones:
                agent.save(checkpoint_dir / f"{episode:04d}.pt")
            if episode % 100 == 0 or episode == args.episodes:
                handle.flush()
                print(f"{episode}: {scenario}, profit {env.cafe.profit}, updates {agent.updates}", flush=True)
    assert not torch.equal(before, next(agent.online.parameters()))
    path = args.out / "pricing_dqn.pt"
    agent.save(path)
    reloaded = load_network(path, device, inputs=features, actions=actions)
    probe = torch.as_tensor(state, device=device)
    with torch.inference_mode():
        torch.testing.assert_close(reloaded(probe), agent.online(probe), rtol=0, atol=0)
    print("Pricing checkpoint verified.", flush=True)

if __name__ == "__main__":
    main()

