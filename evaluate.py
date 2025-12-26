import argparse
import random

import torch
import gymnasium as gym
import numpy as np
from gymnasium.spaces import Discrete

from main import PPOConfig, ActorCritic  # 复用 main.py 中的类


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="PPO 模型对抗式评估")
    parser.add_argument("--model-path", type=str, default="ppo_cartpole.pt")
    parser.add_argument("--episodes", type=int, default=5)
    parser.add_argument("--render", action="store_true", help="是否渲染动画")
    parser.add_argument("--seed", type=int, default=123, help="评估随机种子")
    parser.add_argument(
        "--adversary-prob",
        type=float,
        default=0.0,
        help="每个时间步触发对抗扰动的概率",
    )
    parser.add_argument(
        "--adversary-mode",
        type=str,
        default="flip",
        choices=["flip", "random"],
        help="对抗扰动方式：flip=翻转动作；random=随机动作",
    )
    return parser.parse_args()


def load_policy(model_path: str, obs_dim: int, act_dim: int, device: torch.device) -> ActorCritic:
    model = ActorCritic(obs_dim, act_dim).to(device)
    state_dict = torch.load(model_path, map_location=device)
    model.load_state_dict(state_dict)
    model.eval()
    return model


def adversarial_override(
    base_action: int,
    act_dim: int,
    adversary_mode: str,
    rng: random.Random,
) -> int:
    if adversary_mode == "flip" and act_dim == 2:
        return 1 - base_action

    candidates = list(range(act_dim))
    if base_action in candidates:
        candidates.remove(base_action)
    if not candidates:
        return base_action
    return rng.choice(candidates)


def evaluate(
    model_path: str,
    episodes: int = 5,
    render: bool = False,
    seed: int = 123,
    adversary_prob: float = 0.0,
    adversary_mode: str = "flip",
) -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cfg = PPOConfig()
    render_mode = "human" if render else None
    env = gym.make(cfg.env_id, render_mode=render_mode)

    if not isinstance(env.action_space, Discrete):
        raise ValueError(f"仅支持离散动作环境，对应 {cfg.env_id} 的动作空间为 {env.action_space}")

    obs_dim = env.observation_space.shape[0]
    act_dim = env.action_space.n
    model = load_policy(model_path, obs_dim, act_dim, device)

    rng = random.Random(seed)
    torch.manual_seed(seed)

    returns = []
    adversary_counts = []

    for ep in range(episodes):
        state, _ = env.reset(seed=seed + ep)
        done = False
        total_reward = 0.0
        adversary_steps = 0

        while not done:
            state_tensor = torch.as_tensor(state, dtype=torch.float32, device=device)
            with torch.no_grad():
                logits, _ = model(state_tensor)
                action = torch.argmax(logits).item()

            attacked = False
            final_action = action
            if adversary_prob > 0.0 and rng.random() < adversary_prob:
                final_action = adversarial_override(action, act_dim, adversary_mode, rng)
                attacked = final_action != action

            state, reward, terminated, truncated, _ = env.step(final_action)
            done = terminated or truncated
            total_reward += reward

            if attacked:
                adversary_steps += 1

        returns.append(total_reward)
        adversary_counts.append(adversary_steps)
        print(
            f"Episode {ep + 1}: reward = {total_reward:.1f} | "
            f"对抗干预 {adversary_steps} 次"
        )

    env.close()

    print(
        f"\n平均回报: {np.mean(returns):.1f} ± {np.std(returns):.1f} | "
        f"平均干预次数: {np.mean(adversary_counts):.1f}"
    )


if __name__ == "__main__":
    args = parse_args()
    evaluate(
        model_path=args.model_path,
        episodes=args.episodes,
        render=args.render,
        seed=args.seed,
        adversary_prob=args.adversary_prob,
        adversary_mode=args.adversary_mode,
    )
