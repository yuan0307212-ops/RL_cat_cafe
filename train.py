import argparse
import csv
import os
from pathlib import Path
import numpy as np
import torch
from environment import CafeEnv, SCENARIOS
from dqn_agent import DQNAgent, load_network, resolve_device

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--episodes", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument("--out", type=Path, default=Path("results"))
    args = parser.parse_args()
    if args.episodes < 9 or not 0 <= args.seed < 2**63:
        parser.error("Use at least 9 episodes and a seed in [0, 2**63).")
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    device = resolve_device(args.device)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    seeds = np.random.default_rng(args.seed)
    env = CafeEnv()
    agent = DQNAgent(env.observation_space.shape[0], env.action_space.n, args.seed, device)
    initial = [parameter.detach().clone() for parameter in agent.online.parameters()]
    args.out.mkdir(parents=True, exist_ok=True)
    print(f"Training {args.episodes} episodes on {device}, seed={args.seed}", flush=True)
    step_count = 0
    with (args.out / "training.csv").open("w", newline="") as results:
        writer = csv.writer(results)
        writer.writerow(["episode", "reward", "loss", "epsilon", "updates", "seed", "device", "scenario"])
        for episode in range(1, args.episodes + 1):
            scenario = SCENARIOS[(episode - 1) % len(SCENARIOS)]
            state, _ = env.reset(seed=int(seeds.integers(0, 2**63)), options={"scenario": scenario})
            epsilon = max(0.05, 1 - 0.95 * (episode - 1) / max(1, args.episodes * 0.7))
            losses = []
            done = False
            while not done:
                action = agent.act(state, epsilon)
                next_state, reward, done, truncated, info = env.step(action)
                agent.replay.add(state, action, reward, next_state, done)
                loss = agent.learn() if step_count % 2 == 0 else None
                step_count += 1
                if loss is not None:
                    losses.append(loss)
                state = next_state
                done = done or truncated
            writer.writerow([episode, info["cumulative_reward"],
                             float(np.mean(losses)) if losses else "", epsilon,
                             agent.updates, args.seed, device.type, scenario])
            if episode % 100 == 0 or episode == args.episodes:
                results.flush()
                print(f"Episode {episode}: reward={info['cumulative_reward']:.1f}, "
                      f"updates={agent.updates}", flush=True)
    if not any(not torch.equal(old, new) for old, new in zip(initial, agent.online.parameters())):
        raise RuntimeError("Training did not update model parameters.")
    checkpoint = args.out / "dqn.pt"
    agent.save(checkpoint)
    loaded = load_network(checkpoint, device)
    with torch.inference_mode():
        probe = torch.as_tensor(state, device=device)
        torch.testing.assert_close(loaded(probe), agent.online(probe), rtol=0, atol=0)
    print(f"Parameter update and checkpoint round-trip verified: {checkpoint}", flush=True)

if __name__ == "__main__":
    main()

