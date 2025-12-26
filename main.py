import argparse
import random
from dataclasses import dataclass
from typing import Tuple

import gymnasium as gym
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.distributions import Categorical


@dataclass
class PPOConfig:
    env_id: str = "CartPole-v1"
    total_timesteps: int = 200000
    rollout_steps: int = 200
    num_epochs: int = 10
    mini_batch_size: int = 64
    gamma: float = 0.99
    gae_lambda: float = 0.95
    clip_coef: float = 0.2
    value_coef: float = 0.5
    entropy_coef: float = 0.01
    learning_rate: float = 3e-4
    max_grad_norm: float = 0.5
    seed: int = 42
    eval_episodes: int = 5


def parse_config() -> PPOConfig:
    parser = argparse.ArgumentParser(description="Minimal PPO for CartPole-v1")
    parser.add_argument("--total-timesteps", type=int, default=200_000)
    parser.add_argument("--rollout-steps", type=int, default=2048)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    cfg = PPOConfig(
        total_timesteps=args.total_timesteps,
        rollout_steps=args.rollout_steps,
        seed=args.seed,
    )
    return cfg


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


class ActorCritic(nn.Module):
    def __init__(self, obs_dim: int, act_dim: int) -> None:
        super().__init__()
        hidden_size = 64
        self.feature_extractor = nn.Sequential(
            nn.Linear(obs_dim, hidden_size),
            nn.Tanh(),
            nn.Linear(hidden_size, hidden_size),
            nn.Tanh(),
        )
        self.policy_head = nn.Linear(hidden_size, act_dim)
        self.value_head = nn.Linear(hidden_size, 1)

    def forward(self, obs: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        single_obs = False
        if obs.dim() == 1:
            obs = obs.unsqueeze(0)
            single_obs = True

        features = self.feature_extractor(obs)
        logits = self.policy_head(features)
        value = self.value_head(features).squeeze(-1)

        if single_obs:
            logits = logits.squeeze(0)
            value = value.squeeze(0)

        return logits, value

    def act(self, obs: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        logits, value = self.forward(obs)
        distribution = Categorical(logits=logits)
        action = distribution.sample()
        log_prob = distribution.log_prob(action)
        return action, log_prob, value

    def evaluate_actions(
        self, obs: torch.Tensor, actions: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        logits, value = self.forward(obs)
        distribution = Categorical(logits=logits)
        log_probs = distribution.log_prob(actions)
        entropy = distribution.entropy()
        return log_probs, entropy, value


class RolloutBuffer:
    def __init__(self, rollout_steps: int, obs_dim: int) -> None:
        self.rollout_steps = rollout_steps
        self.obs_dim = obs_dim
        self.reset()

    def reset(self) -> None:
        self.states = np.zeros((self.rollout_steps, self.obs_dim), dtype=np.float32)
        self.actions = np.zeros((self.rollout_steps,), dtype=np.int64)
        self.log_probs = np.zeros((self.rollout_steps,), dtype=np.float32)
        self.rewards = np.zeros((self.rollout_steps,), dtype=np.float32)
        self.dones = np.zeros((self.rollout_steps,), dtype=np.float32)
        self.values = np.zeros((self.rollout_steps,), dtype=np.float32)
        self.ptr = 0

    def add(
        self,
        state: np.ndarray,
        action: int,
        log_prob: float,
        reward: float,
        done: bool,
        value: float,
    ) -> None:
        idx = self.ptr
        self.states[idx] = state
        self.actions[idx] = action
        self.log_probs[idx] = log_prob
        self.rewards[idx] = reward
        self.dones[idx] = float(done)
        self.values[idx] = value
        self.ptr += 1

    def get(self) -> Tuple[torch.Tensor, ...]:
        assert self.ptr == self.rollout_steps, "RolloutBuffer is not full yet"
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        states = torch.from_numpy(self.states).to(device)
        actions = torch.from_numpy(self.actions).to(device)
        log_probs = torch.from_numpy(self.log_probs).to(device)
        rewards = torch.from_numpy(self.rewards).to(device)
        dones = torch.from_numpy(self.dones).to(device)
        values = torch.from_numpy(self.values).to(device)
        return states, actions, log_probs, rewards, dones, values


def collect_rollout(
    env: gym.Env,
    policy: ActorCritic,
    buffer: RolloutBuffer,
    cfg: PPOConfig,
    state: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, bool, float]:
    buffer.reset()
    device = next(policy.parameters()).device
    rollout_reward = 0.0
    last_state_for_gae = state
    last_done = False

    for _ in range(cfg.rollout_steps):
        state_tensor = torch.as_tensor(state, dtype=torch.float32, device=device)
        with torch.no_grad():
            action, log_prob, value = policy.act(state_tensor)

        next_state, reward, terminated, truncated, _ = env.step(action.item())
        done = terminated or truncated

        buffer.add(
            state=state,
            action=action.item(),
            log_prob=log_prob.item(),
            reward=reward,
            done=done,
            value=value.item(),
        )

        rollout_reward += reward
        last_state_for_gae = next_state
        last_done = done

        if done:
            state, _ = env.reset()
        else:
            state = next_state

    return state, last_state_for_gae, last_done, rollout_reward


def compute_gae(
    buffer: RolloutBuffer,
    last_state: np.ndarray,
    last_done: bool,
    policy: ActorCritic,
    cfg: PPOConfig,
) -> Tuple[torch.Tensor, torch.Tensor]:
    device = next(policy.parameters()).device
    states, _, _, rewards, dones, values = buffer.get()

    with torch.no_grad():
        if last_done:
            last_value = torch.zeros(1, device=device)
        else:
            last_state_tensor = torch.as_tensor(last_state, dtype=torch.float32, device=device)
            _, last_value = policy.forward(last_state_tensor)
    advantages = torch.zeros(cfg.rollout_steps, device=device)
    last_advantage = 0.0

    for t in reversed(range(cfg.rollout_steps)):
        if t == cfg.rollout_steps - 1:
            next_value = last_value
            next_non_terminal = 1.0 - float(last_done)
        else:
            next_value = values[t + 1]
            next_non_terminal = 1.0 - dones[t + 1]

        delta = rewards[t] + cfg.gamma * next_value * next_non_terminal - values[t]
        last_advantage = delta + cfg.gamma * cfg.gae_lambda * next_non_terminal * last_advantage
        advantages[t] = last_advantage

    returns = advantages + values
    advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)
    return advantages, returns


def ppo_update(
    policy: ActorCritic,
    optimizer: optim.Optimizer,
    buffer: RolloutBuffer,
    advantages: torch.Tensor,
    returns: torch.Tensor,
    cfg: PPOConfig,
) -> Tuple[float, float, float]:
    device = next(policy.parameters()).device
    states, actions, log_probs_old, _, _, _ = buffer.get()

    num_batches = cfg.rollout_steps // cfg.mini_batch_size
    indices = np.arange(cfg.rollout_steps)

    assert cfg.rollout_steps % cfg.mini_batch_size == 0, "rollout_steps 必须被 mini_batch_size 整除"

    policy.train()
    policy_loss_accum = 0.0
    value_loss_accum = 0.0
    entropy_accum = 0.0
    updates = 0

    for _ in range(cfg.num_epochs):
        np.random.shuffle(indices)
        for i in range(num_batches):
            batch_idx = indices[i * cfg.mini_batch_size : (i + 1) * cfg.mini_batch_size]

            batch_states = states[batch_idx]
            batch_actions = actions[batch_idx]
            batch_advantages = advantages[batch_idx]
            batch_returns = returns[batch_idx]
            batch_old_log_probs = log_probs_old[batch_idx]

            new_log_probs, entropy, values = policy.evaluate_actions(batch_states, batch_actions)
            ratio = torch.exp(new_log_probs - batch_old_log_probs)

            surrogate1 = ratio * batch_advantages
            surrogate2 = torch.clamp(ratio, 1.0 - cfg.clip_coef, 1.0 + cfg.clip_coef) * batch_advantages
            policy_loss = -torch.min(surrogate1, surrogate2).mean()

            value_loss = 0.5 * (batch_returns - values).pow(2).mean()
            entropy_loss = entropy.mean()

            loss = policy_loss + cfg.value_coef * value_loss - cfg.entropy_coef * entropy_loss

            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(policy.parameters(), cfg.max_grad_norm)
            optimizer.step()

            policy_loss_accum += policy_loss.item()
            value_loss_accum += value_loss.item()
            entropy_accum += entropy_loss.item()
            updates += 1

    return (
        policy_loss_accum / max(updates, 1),
        value_loss_accum / max(updates, 1),
        entropy_accum / max(updates, 1),
    )


def evaluate_policy(env: gym.Env, policy: ActorCritic, cfg: PPOConfig) -> float:
    device = next(policy.parameters()).device
    policy.eval()
    rewards = []

    for _ in range(cfg.eval_episodes):
        state, _ = env.reset()
        done = False
        total_reward = 0.0
        with torch.no_grad():
            while not done:
                state_tensor = torch.as_tensor(state, dtype=torch.float32, device=device)
                logits, _ = policy.forward(state_tensor)
                action = torch.argmax(logits).item()
                state, reward, terminated, truncated, _ = env.step(action)
                done = terminated or truncated
                total_reward += reward
        rewards.append(total_reward)

    return float(np.mean(rewards))


def main() -> None:
    cfg = parse_config()
    set_seed(cfg.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    env = gym.make(cfg.env_id)
    eval_env = gym.make(cfg.env_id)

    obs_dim = env.observation_space.shape[0]
    act_dim = env.action_space.n

    policy = ActorCritic(obs_dim, act_dim).to(device)
    optimizer = optim.Adam(policy.parameters(), lr=cfg.learning_rate, eps=1e-5)
    buffer = RolloutBuffer(cfg.rollout_steps, obs_dim)

    num_updates = cfg.total_timesteps // cfg.rollout_steps
    global_step = 0
    state, _ = env.reset(seed=cfg.seed)

    for update in range(1, num_updates + 1):
        (
            state,
            last_state_for_gae,
            last_done,
            rollout_reward,
        ) = collect_rollout(env, policy, buffer, cfg, state)
        global_step += cfg.rollout_steps

        advantages, returns = compute_gae(
            buffer, last_state_for_gae, last_done, policy, cfg
        )
        policy_loss, value_loss, entropy = ppo_update(
            policy, optimizer, buffer, advantages, returns, cfg
        )

        if update % 10 == 0 or update == num_updates:
            eval_return = evaluate_policy(eval_env, policy, cfg)
            print(
                f"迭代 {update}/{num_updates} | 全局步数 {global_step} | "
                f"策略损失 {policy_loss:.3f} | 价值损失 {value_loss:.3f} | "
                f"熵 {entropy:.3f} | rollout回报 {rollout_reward:.1f} | "
                f"评估回报 {eval_return:.1f}"
            )

    torch.save(policy.state_dict(), "ppo_cartpole.pt")
    env.close()
    eval_env.close()


if __name__ == "__main__":
    main()
