"""
Deep Q-Network (DQN) Reinforcement Learning Agent for the 2D Self-Driving Car Simulator.
Implements:
- QNetwork: Linear(8, 64) -> ReLU -> Linear(64, 64) -> ReLU -> Linear(64, 4)
- ReplayBuffer: Fast NumPy circular buffer (capacity = 20,000)
- DQNAgent: Epsilon-greedy policy (1.0 -> 0.05), Double/Standard DQN target update,
            periodic target network sync, Adam optimizer (lr=1e-3), SmoothL1Loss.
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim


class QNetwork(nn.Module):
    """Feed-forward MLP mapping 8-D sensor/velocity state to 4 action Q-values."""

    def __init__(self, state_dim: int = 8, action_dim: int = 4) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(state_dim, 64),
            nn.ReLU(),
            nn.Linear(64, 64),
            nn.ReLU(),
            nn.Linear(64, action_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class ReplayBuffer:
    """Fixed-size circular replay buffer backed by pre-allocated NumPy arrays."""

    def __init__(self, capacity: int = 20000, state_dim: int = 8) -> None:
        self.capacity = capacity
        self.states = np.zeros((capacity, state_dim), dtype=np.float32)
        self.actions = np.zeros(capacity, dtype=np.int64)
        self.rewards = np.zeros(capacity, dtype=np.float32)
        self.next_states = np.zeros((capacity, state_dim), dtype=np.float32)
        self.dones = np.zeros(capacity, dtype=np.float32)
        self.ptr = 0
        self.size = 0

    def push(
        self,
        state: np.ndarray,
        action: int,
        reward: float,
        next_state: np.ndarray,
        done: bool,
    ) -> None:
        idx = self.ptr
        self.states[idx] = state
        self.actions[idx] = action
        self.rewards[idx] = reward
        self.next_states[idx] = next_state
        self.dones[idx] = 1.0 if done else 0.0
        self.ptr = (self.ptr + 1) % self.capacity
        if self.size < self.capacity:
            self.size += 1

    def sample(self, batch_size: int) -> tuple[np.ndarray, ...]:
        indices = np.random.randint(0, self.size, size=batch_size)
        return (
            self.states[indices],
            self.actions[indices],
            self.rewards[indices],
            self.next_states[indices],
            self.dones[indices],
        )

    def __len__(self) -> int:
        return self.size


class DQNAgent:
    """PyTorch DQN Agent with Experience Replay and Target Network."""

    def __init__(
        self,
        state_dim: int = 8,
        action_dim: int = 4,
        lr: float = 1e-3,
        gamma: float = 0.99,
        epsilon_start: float = 1.0,
        epsilon_min: float = 0.05,
        epsilon_decay: float = 0.9988,
        buffer_capacity: int = 20000,
        batch_size: int = 64,
        target_sync_steps: int = 200,
    ) -> None:
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.lr = lr
        self.gamma = gamma
        self.epsilon_start = epsilon_start
        self.epsilon = epsilon_start
        self.epsilon_min = epsilon_min
        self.epsilon_decay = epsilon_decay
        self.buffer_capacity = buffer_capacity
        self.batch_size = batch_size
        self.target_sync_steps = target_sync_steps

        self.device = torch.device("cpu")
        self.policy_net = QNetwork(state_dim, action_dim).to(self.device)
        self.target_net = QNetwork(state_dim, action_dim).to(self.device)
        self.target_net.load_state_dict(self.policy_net.state_dict())
        self.target_net.eval()

        self.optimizer = optim.Adam(self.policy_net.parameters(), lr=self.lr)
        self.loss_fn = nn.SmoothL1Loss()
        self.replay_buffer = ReplayBuffer(capacity=buffer_capacity, state_dim=state_dim)

        self.learn_steps = 0
        self.last_loss = 0.0
        self.last_q_values = np.zeros(action_dim, dtype=np.float32)

    def reset(self) -> None:
        """Reset network weights, optimizer, replay buffer, and epsilon."""
        self.policy_net = QNetwork(self.state_dim, self.action_dim).to(self.device)
        self.target_net = QNetwork(self.state_dim, self.action_dim).to(self.device)
        self.target_net.load_state_dict(self.policy_net.state_dict())
        self.target_net.eval()
        self.optimizer = optim.Adam(self.policy_net.parameters(), lr=self.lr)
        self.replay_buffer = ReplayBuffer(
            capacity=self.buffer_capacity, state_dim=self.state_dim
        )
        self.epsilon = self.epsilon_start
        self.learn_steps = 0
        self.last_loss = 0.0
        self.last_q_values = np.zeros(self.action_dim, dtype=np.float32)

    def select_action(self, state: np.ndarray, greedy: bool = False) -> int:
        if (not greedy) and (np.random.random() < self.epsilon):
            return int(np.random.randint(0, self.action_dim))

        with torch.no_grad():
            s_t = torch.as_tensor(state, dtype=torch.float32, device=self.device).unsqueeze(0)
            q_vals = self.policy_net(s_t).squeeze(0)
            self.last_q_values = q_vals.cpu().numpy()
            return int(torch.argmax(q_vals).item())

    def store_transition(
        self,
        state: np.ndarray,
        action: int,
        reward: float,
        next_state: np.ndarray,
        done: bool,
    ) -> None:
        self.replay_buffer.push(state, action, reward, next_state, done)

    def train_step(self) -> float | None:
        if len(self.replay_buffer) < max(self.batch_size, 256):
            return None

        states, actions, rewards, next_states, dones = self.replay_buffer.sample(self.batch_size)

        states_t = torch.as_tensor(states, dtype=torch.float32, device=self.device)
        actions_t = torch.as_tensor(actions, dtype=torch.int64, device=self.device).unsqueeze(1)
        rewards_t = torch.as_tensor(rewards, dtype=torch.float32, device=self.device).unsqueeze(1)
        next_states_t = torch.as_tensor(next_states, dtype=torch.float32, device=self.device)
        dones_t = torch.as_tensor(dones, dtype=torch.float32, device=self.device).unsqueeze(1)

        # Current Q(s, a)
        q_pred = self.policy_net(states_t).gather(1, actions_t)

        # Target Q = r + gamma * max_a' Q_target(s', a') * (1 - done)
        with torch.no_grad():
            max_next_q = self.target_net(next_states_t).max(dim=1, keepdim=True)[0]
            q_target = rewards_t + self.gamma * max_next_q * (1.0 - dones_t)

        loss = self.loss_fn(q_pred, q_target)
        self.optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(self.policy_net.parameters(), max_norm=5.0)
        self.optimizer.step()

        self.learn_steps += 1
        self.last_loss = float(loss.item())

        # Decay epsilon smoothly toward epsilon_min
        if self.epsilon > self.epsilon_min:
            self.epsilon = max(self.epsilon_min, self.epsilon * self.epsilon_decay)

        # Periodic target network synchronization
        if self.learn_steps % self.target_sync_steps == 0:
            self.target_net.load_state_dict(self.policy_net.state_dict())

        return self.last_loss
