from collections import deque
import random
import numpy as np

class ReplayBuffer:
    def __init__(self, capacity, seed):
        self.items = deque(maxlen=capacity)
        self.rng = random.Random(seed)

    def add(self, state, action, reward, next_state, done):
        self.items.append((state.copy(), action, reward, next_state.copy(), done))

    def sample(self, size):
        states, actions, rewards, next_states, dones = zip(*self.rng.sample(self.items, size))
        return (np.stack(states), np.asarray(actions), np.asarray(rewards, dtype=np.float32),
                np.stack(next_states), np.asarray(dones, dtype=np.float32))

    def __len__(self):
        return len(self.items)

