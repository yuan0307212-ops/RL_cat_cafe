"""Categorical PPO for the same discrete actions used by management DQN."""
import numpy as np
import torch
from torch import nn
from torch.distributions import Categorical


class ActorCritic(nn.Module):
    def __init__(self, inputs, actions):
        super().__init__()
        self.encoder = nn.Sequential(nn.Linear(inputs, 64), nn.Tanh(),
                                     nn.Linear(64, 64), nn.Tanh())
        self.actor = nn.Linear(64, actions)
        self.critic = nn.Linear(64, 1)

    def forward(self, states):
        return self.actor(self.encoder(states))

    def evaluate(self, states):
        features = self.encoder(states)
        return Categorical(logits=self.actor(features)), self.critic(features).squeeze(-1)


class PPOAgent:
    def __init__(self, inputs, actions, seed, device, gamma):
        torch.manual_seed(seed)
        self.online = ActorCritic(inputs, actions).to(device)
        self.optimizer = torch.optim.Adam(self.online.parameters(), lr=3e-4)
        self.inputs, self.actions = int(inputs), int(actions)
        self.device, self.gamma = device, gamma
        self.buffer = []
        self.updates = 0

    @torch.no_grad()
    def sample(self, state):
        policy, value = self.online.evaluate(torch.as_tensor(state, device=self.device))
        action = policy.sample()
        return int(action.item()), policy.log_prob(action).item(), value.item()

    def learn(self):
        states, actions, old_log_probs, values, rewards, terminals = zip(*self.buffer)
        # All collection batches end at a 30-day terminal. GAE resets at each terminal.
        assert terminals[-1]
        advantages = np.empty(len(rewards), dtype=np.float32)
        advantage = next_value = 0.
        for i in reversed(range(len(rewards))):
            continuation = 1 - terminals[i]
            delta = rewards[i] + self.gamma * next_value * continuation - values[i]
            advantage = delta + self.gamma * .95 * continuation * advantage
            advantages[i] = advantage
            next_value = values[i]
        states, actions, old_log_probs, advantages, returns = (
            torch.as_tensor(array, device=self.device) for array in
            (np.stack(states), actions, np.float32(old_log_probs), advantages,
             advantages + np.float32(values)))
        advantages = (advantages - advantages.mean()) / (advantages.std(unbiased=False) + 1e-8)
        losses = []
        for _ in range(4):
            for batch in torch.randperm(len(states), device=self.device).split(64):
                policy, predicted = self.online.evaluate(states[batch])
                ratio = (policy.log_prob(actions[batch]) - old_log_probs[batch]).exp()
                weighted = ratio * advantages[batch]
                clipped = ratio.clamp(.8, 1.2) * advantages[batch]
                actor_loss = -torch.minimum(weighted, clipped).mean()
                critic_loss = nn.functional.mse_loss(predicted, returns[batch])
                loss = actor_loss + .5 * critic_loss - .01 * policy.entropy().mean()
                self.optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(self.online.parameters(), .5)
                self.optimizer.step()
                self.updates += 1
                losses.append(loss.item())
        self.buffer.clear()
        return float(np.mean(losses))

    def save(self, path):
        torch.save(dict(algorithm="ppo", inputs=self.inputs, actions=self.actions,
                        weights=self.online.state_dict()), path)


def load_ppo(path, device, inputs, actions):
    checkpoint = torch.load(path, map_location=device, weights_only=True)
    if (checkpoint.get("algorithm"), checkpoint.get("inputs"), checkpoint.get("actions")) != (
            "ppo", inputs, actions):
        raise ValueError(f"Incompatible PPO checkpoint: {path}")
    model = ActorCritic(inputs, actions).to(device)
    model.load_state_dict(checkpoint["weights"])
    return model.eval()
