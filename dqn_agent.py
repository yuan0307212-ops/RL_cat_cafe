from pathlib import Path
import random
import torch
from torch import nn
from replay_buffer import ReplayBuffer
from environment import ACTIONS, OBS_SIZE

class QNetwork(nn.Sequential):
    def __init__(self, inputs, actions):
        super().__init__(nn.Linear(inputs, 64), nn.ReLU(), nn.Linear(64, 64), nn.ReLU(),
                         nn.Linear(64, actions))

def resolve_device(device):
    if device == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requires a CUDA-enabled PyTorch build and compatible GPU.")
    return torch.device(device)

@torch.inference_mode()
def action_values(network, state):
    tensor = torch.as_tensor(state, device=next(network.parameters()).device)
    return network(tensor)

def greedy_action(network, state):
    return int(action_values(network, state).argmax().item())

class DQNAgent:
    def __init__(self, inputs, actions, seed, device, gamma=0.97, batch_size=64):
        torch.manual_seed(seed)
        self.rng = random.Random(seed)
        self.inputs, self.actions = int(inputs), int(actions)
        self.device, self.gamma, self.batch_size = device, gamma, batch_size
        self.online = QNetwork(inputs, actions).to(device)
        self.target = QNetwork(inputs, actions).to(device)
        self.target.load_state_dict(self.online.state_dict())
        self.target.requires_grad_(False).eval()
        self.optimizer = torch.optim.Adam(self.online.parameters(), lr=0.001)
        self.loss_fn = nn.SmoothL1Loss()
        self.replay = ReplayBuffer(30_000, seed + 1)
        self.updates = 0

    def act(self, state, epsilon):
        if self.rng.random() < epsilon:
            return self.rng.randrange(self.actions)
        return greedy_action(self.online, state)

    def learn(self):
        if len(self.replay) < 256:
            return None
        batch = (torch.as_tensor(array, device=self.device)
                 for array in self.replay.sample(self.batch_size))
        states, actions, rewards, next_states, dones = batch
        predicted = self.online(states).gather(1, actions.long().unsqueeze(1)).squeeze(1)
        # Bellman target y = r + gamma * (1 - terminal) * max_a Q_target(s', a).
        with torch.no_grad():
            expected = rewards + self.gamma * (1 - dones) * self.target(next_states).amax(dim=1)
        loss = self.loss_fn(predicted, expected)
        self.optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(self.online.parameters(), 5.0)
        self.optimizer.step()
        self.updates += 1
        if self.updates % 200 == 0:
            self.target.load_state_dict(self.online.state_dict())
        return float(loss.item())

    def save(self, path):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(dict(inputs=self.inputs, actions=self.actions,
                        weights=self.online.state_dict()), path)

def load_network(path, device, *, inputs=OBS_SIZE, actions=len(ACTIONS)):
    checkpoint = torch.load(path, map_location=device, weights_only=True)
    if (checkpoint["inputs"], checkpoint["actions"]) != (inputs, actions):
        raise ValueError("This checkpoint belongs to a different cafe version. Train a new model.")
    network = QNetwork(checkpoint["inputs"], checkpoint["actions"]).to(device)
    network.load_state_dict(checkpoint["weights"])
    return network.eval()

