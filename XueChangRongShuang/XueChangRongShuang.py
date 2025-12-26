"""
雪场节能减排系统 - 基于PPO算法的机器学习优化
包括：制冷机房1、冰蓄冷、制冷机房2、造雪系统四个场景的能耗优化
"""

import argparse
import random
from dataclasses import dataclass
from typing import Tuple, List, Dict
from datetime import datetime, timedelta
import os
import json

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from torch.distributions import Categorical
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from matplotlib import font_manager

# 设置中文字体
plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'Arial Unicode MS']
plt.rcParams['axes.unicode_minus'] = False


@dataclass
class PPOConfig:
    """PPO算法配置"""
    total_timesteps: int = 50000
    rollout_steps: int = 512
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


class EnergyDataGenerator:
    """能耗数据生成器（如果没有真实数据）"""
    
    def __init__(self, days: int = 365, start_date: str = "2024-01-01"):
        self.days = days
        self.start_date = datetime.strptime(start_date, "%Y-%m-%d")
        self.holidays = self._generate_holidays()
    
    def _generate_holidays(self) -> set:
        """生成节假日集合（示例：周末和固定节假日）"""
        holidays = set()
        current = self.start_date
        for _ in range(self.days):
            # 周末
            if current.weekday() >= 5:
                holidays.add(current.strftime("%Y-%m-%d"))
            # 固定节假日（示例）
            if current.month == 1 and current.day in [1, 2, 3]:  # 元旦
                holidays.add(current.strftime("%Y-%m-%d"))
            if current.month == 2 and current.day in [10, 11, 12, 13, 14, 15, 16, 17]:  # 春节
                holidays.add(current.strftime("%Y-%m-%d"))
            if current.month == 5 and current.day in [1, 2, 3]:  # 劳动节
                holidays.add(current.strftime("%Y-%m-%d"))
            if current.month == 10 and current.day in [1, 2, 3, 4, 5, 6, 7]:  # 国庆
                holidays.add(current.strftime("%Y-%m-%d"))
            current += timedelta(days=1)
        return holidays
    
    def generate_data(self, format: str = 'json') -> Dict:
        """生成模拟能耗数据
        
        Args:
            format: 返回格式，'json' 返回字典列表，'dataframe' 返回DataFrame
        
        Returns:
            字典列表（JSON格式）或DataFrame
        """
        data = []
        current = self.start_date
        
        for i in range(self.days):
            is_holiday = current.strftime("%Y-%m-%d") in self.holidays
            # 季节因子（冬季能耗更高）
            season_factor = 1.0 + 0.3 * np.sin(2 * np.pi * (current.timetuple().tm_yday - 80) / 365)
            
            # 基础能耗（工作日 vs 节假日）
            base_energy = 500 if is_holiday else 800
            
            # 添加随机噪声
            noise = np.random.normal(0, 50)
            
            # 四个场景的能耗
            cooling_room1 = max(0, base_energy * season_factor * (1.0 + np.random.normal(0, 0.1)) + noise)
            ice_storage = max(0, base_energy * 0.8 * season_factor * (1.0 + np.random.normal(0, 0.1)) + noise * 0.8)
            cooling_room2 = max(0, base_energy * 0.9 * season_factor * (1.0 + np.random.normal(0, 0.1)) + noise * 0.9)
            snowmaking = max(0, base_energy * 1.2 * season_factor * (1.0 + np.random.normal(0, 0.15)) + noise * 1.2)
            
            # 总能耗
            total_energy = cooling_room1 + ice_storage + cooling_room2 + snowmaking
            
            record = {
                'date': current.strftime("%Y-%m-%d"),
                'is_holiday': 1 if is_holiday else 0,
                'cooling_room1': round(float(cooling_room1), 2),
                'ice_storage': round(float(ice_storage), 2),
                'cooling_room2': round(float(cooling_room2), 2),
                'snowmaking': round(float(snowmaking), 2),
                'total_energy': round(float(total_energy), 2)
            }
            
            data.append(record)
            current += timedelta(days=1)
        
        if format == 'dataframe':
            # 转换为DataFrame并添加额外字段
            df = pd.DataFrame(data)
            df['date'] = pd.to_datetime(df['date'])
            df['day_of_year'] = df['date'].dt.dayofyear
            df['month'] = df['date'].dt.month
            df['weekday'] = df['date'].dt.weekday
            return df
        else:
            return data


class SkiResortEnergyEnv:
    """雪场能耗环境（自定义Gym环境）"""
    
    def __init__(self, data: pd.DataFrame):
        self.data = data.reset_index(drop=True)
        self.current_step = 0
        self.max_steps = len(data) - 1
        
        # 状态空间：当前能耗、历史平均、是否节假日、季节因子等
        self.observation_space = {
            'shape': (8,),  # 8维状态
            'low': np.array([0] * 8, dtype=np.float32),
            'high': np.array([2000, 2000, 2000, 2000, 5000, 1, 365, 12], dtype=np.float32)
        }
        
        # 动作空间：每个场景的节能级别（0-4，共5个级别）
        # 动作编码：0=制冷机房1节能, 1=冰蓄冷节能, 2=制冷机房2节能, 3=造雪系统节能
        # 每个动作有5个强度级别：0=无节能, 1=轻度, 2=中度, 3=重度, 4=极重度
        self.action_space = {
            'n': 20  # 4个场景 × 5个级别 = 20个动作
        }
        
        self.reset()
    
    def reset(self) -> np.ndarray:
        """重置环境"""
        self.current_step = 0
        return self._get_observation()
    
    def _get_observation(self) -> np.ndarray:
        """获取当前状态"""
        if self.current_step >= len(self.data):
            self.current_step = len(self.data) - 1
        
        row = self.data.iloc[self.current_step]
        
        # 计算历史平均（过去7天）
        start_idx = max(0, self.current_step - 7)
        hist_data = self.data.iloc[start_idx:self.current_step + 1]
        
        obs = np.array([
            row['cooling_room1'],
            row['ice_storage'],
            row['cooling_room2'],
            row['snowmaking'],
            row['total_energy'],
            row['is_holiday'],
            row['day_of_year'] / 365.0,  # 归一化
            row['month'] / 12.0  # 归一化
        ], dtype=np.float32)
        
        return obs
    
    def step(self, action: int) -> Tuple[np.ndarray, float, bool, Dict]:
        """执行动作"""
        if self.current_step >= self.max_steps:
            return self._get_observation(), 0.0, True, {}
        
        row = self.data.iloc[self.current_step]
        
        # 解析动作：场景和节能级别
        scenario = action // 5  # 0-3: 四个场景
        energy_level = action % 5  # 0-4: 节能级别
        
        # 当前能耗
        current_energy = {
            0: row['cooling_room1'],
            1: row['ice_storage'],
            2: row['cooling_room2'],
            3: row['snowmaking']
        }[scenario]
        
        # 计算节能效果（节能级别越高，能耗降低越多，但可能影响服务质量）
        energy_reduction_ratio = [0.0, 0.1, 0.2, 0.3, 0.4][energy_level]
        saved_energy = current_energy * energy_reduction_ratio
        
        # 奖励函数：节能奖励 - 服务质量惩罚
        # 基础节能奖励
        reward = saved_energy * 0.01
        
        # 服务质量惩罚（节能级别越高，惩罚越大）
        service_penalty = energy_level * 0.5
        
        # 总能耗降低奖励
        total_saved = saved_energy
        if total_saved > 0:
            reward += total_saved * 0.005
        
        # 最终奖励
        reward = reward - service_penalty
        
        # 如果过度节能（在节假日或高需求时），额外惩罚
        if row['is_holiday'] == 1 and energy_level >= 3:
            reward -= 2.0
        
        # 更新步数
        self.current_step += 1
        done = self.current_step >= self.max_steps
        
        info = {
            'scenario': scenario,
            'energy_level': energy_level,
            'saved_energy': saved_energy,
            'current_total': row['total_energy']
        }
        
        return self._get_observation(), reward, done, info


class ActorCritic(nn.Module):
    """Actor-Critic网络"""
    
    def __init__(self, obs_dim: int, act_dim: int):
        super().__init__()
        hidden_size = 128
        
        self.feature_extractor = nn.Sequential(
            nn.Linear(obs_dim, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, hidden_size // 2),
            nn.ReLU(),
        )
        
        self.policy_head = nn.Linear(hidden_size // 2, act_dim)
        self.value_head = nn.Linear(hidden_size // 2, 1)
    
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
    """经验回放缓冲区"""
    
    def __init__(self, rollout_steps: int, obs_dim: int):
        self.rollout_steps = rollout_steps
        self.obs_dim = obs_dim
        self.reset()
    
    def reset(self):
        self.states = np.zeros((self.rollout_steps, self.obs_dim), dtype=np.float32)
        self.actions = np.zeros((self.rollout_steps,), dtype=np.int64)
        self.log_probs = np.zeros((self.rollout_steps,), dtype=np.float32)
        self.rewards = np.zeros((self.rollout_steps,), dtype=np.float32)
        self.dones = np.zeros((self.rollout_steps,), dtype=np.float32)
        self.values = np.zeros((self.rollout_steps,), dtype=np.float32)
        self.ptr = 0
    
    def add(self, state, action, log_prob, reward, done, value):
        idx = self.ptr
        self.states[idx] = state
        self.actions[idx] = action
        self.log_probs[idx] = log_prob
        self.rewards[idx] = reward
        self.dones[idx] = float(done)
        self.values[idx] = value
        self.ptr += 1
    
    def get(self):
        assert self.ptr == self.rollout_steps, "RolloutBuffer未满"
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        states = torch.from_numpy(self.states).to(device)
        actions = torch.from_numpy(self.actions).to(device)
        log_probs = torch.from_numpy(self.log_probs).to(device)
        rewards = torch.from_numpy(self.rewards).to(device)
        dones = torch.from_numpy(self.dones).to(device)
        values = torch.from_numpy(self.values).to(device)
        return states, actions, log_probs, rewards, dones, values


def collect_rollout(env, policy, buffer, cfg, state):
    """收集经验数据"""
    buffer.reset()
    device = next(policy.parameters()).device
    rollout_reward = 0.0
    last_state_for_gae = state
    last_done = False
    
    for _ in range(cfg.rollout_steps):
        state_tensor = torch.as_tensor(state, dtype=torch.float32, device=device)
        with torch.no_grad():
            action, log_prob, value = policy.act(state_tensor)
        
        next_state, reward, done, _ = env.step(action.item())
        rollout_reward += reward
        
        buffer.add(
            state=state,
            action=action.item(),
            log_prob=log_prob.item(),
            reward=reward,
            done=done,
            value=value.item(),
        )
        
        last_state_for_gae = next_state
        last_done = done
        
        if done:
            state = env.reset()
        else:
            state = next_state
    
    return state, last_state_for_gae, last_done, rollout_reward


def compute_gae(buffer, last_state, last_done, policy, cfg):
    """计算GAE优势"""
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


def ppo_update(policy, optimizer, buffer, advantages, returns, cfg):
    """PPO更新"""
    device = next(policy.parameters()).device
    states, actions, log_probs_old, _, _, _ = buffer.get()
    
    num_batches = cfg.rollout_steps // cfg.mini_batch_size
    indices = np.arange(cfg.rollout_steps)
    
    assert cfg.rollout_steps % cfg.mini_batch_size == 0
    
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


def evaluate_policy(env, policy, cfg):
    """评估策略"""
    device = next(policy.parameters()).device
    policy.eval()
    rewards = []
    actions_taken = []
    
    for _ in range(cfg.eval_episodes):
        state = env.reset()
        done = False
        total_reward = 0.0
        episode_actions = []
        
        with torch.no_grad():
            while not done:
                state_tensor = torch.as_tensor(state, dtype=torch.float32, device=device)
                logits, _ = policy.forward(state_tensor)
                action = torch.argmax(logits).item()
                episode_actions.append(action)
                state, reward, done, _ = env.step(action)
                total_reward += reward
        
        rewards.append(total_reward)
        actions_taken.append(episode_actions)
    
    return float(np.mean(rewards)), actions_taken


def analyze_strategy(policy, env, data):
    """分析节能策略"""
    device = next(policy.parameters()).device
    policy.eval()
    
    strategy_log = []
    state = env.reset()
    done = False
    
    scenario_names = ['制冷机房1', '冰蓄冷', '制冷机房2', '造雪系统']
    energy_level_names = ['无节能', '轻度节能', '中度节能', '重度节能', '极重度节能']
    
    with torch.no_grad():
        while not done:
            state_tensor = torch.as_tensor(state, dtype=torch.float32, device=device)
            logits, _ = policy.forward(state_tensor)
            action = torch.argmax(logits).item()
            
            scenario = action // 5
            energy_level = action % 5
            
            if env.current_step < len(data):
                row = data.iloc[env.current_step]
                strategy_log.append({
                    'date': row['date'],
                    'is_holiday': row['is_holiday'],
                    'scenario': scenario_names[scenario],
                    'energy_level': energy_level_names[energy_level],
                    'total_energy': row['total_energy'],
                    'cooling_room1': row['cooling_room1'],
                    'ice_storage': row['ice_storage'],
                    'cooling_room2': row['cooling_room2'],
                    'snowmaking': row['snowmaking'],
                })
            
            state, _, done, _ = env.step(action)
    
    return pd.DataFrame(strategy_log)


def visualize_results(data, strategy_df, save_dir='results'):
    """可视化结果"""
    os.makedirs(save_dir, exist_ok=True)
    
    # 1. 能耗趋势图
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    fig.suptitle('雪场能耗分析', fontsize=16, fontweight='bold')
    
    data['date'] = pd.to_datetime(data['date'])
    
    # 总能耗趋势
    ax = axes[0, 0]
    ax.plot(data['date'], data['total_energy'], label='总能耗', linewidth=1.5)
    ax.set_title('总能耗趋势')
    ax.set_xlabel('日期')
    ax.set_ylabel('能耗 (kWh)')
    ax.legend()
    ax.grid(True, alpha=0.3)
    ax.xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m'))
    
    # 各场景能耗对比
    ax = axes[0, 1]
    ax.plot(data['date'], data['cooling_room1'], label='制冷机房1', alpha=0.7)
    ax.plot(data['date'], data['ice_storage'], label='冰蓄冷', alpha=0.7)
    ax.plot(data['date'], data['cooling_room2'], label='制冷机房2', alpha=0.7)
    ax.plot(data['date'], data['snowmaking'], label='造雪系统', alpha=0.7)
    ax.set_title('各场景能耗对比')
    ax.set_xlabel('日期')
    ax.set_ylabel('能耗 (kWh)')
    ax.legend()
    ax.grid(True, alpha=0.3)
    ax.xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m'))
    
    # 工作日 vs 节假日能耗对比
    ax = axes[1, 0]
    workday_energy = data[data['is_holiday'] == 0]['total_energy']
    holiday_energy = data[data['is_holiday'] == 1]['total_energy']
    ax.boxplot([workday_energy, holiday_energy], labels=['工作日', '节假日'])
    ax.set_title('工作日 vs 节假日能耗对比')
    ax.set_ylabel('能耗 (kWh)')
    ax.grid(True, alpha=0.3)
    
    # 月度能耗统计
    ax = axes[1, 1]
    monthly_energy = data.groupby('month')['total_energy'].mean()
    ax.bar(monthly_energy.index, monthly_energy.values, color='steelblue', alpha=0.7)
    ax.set_title('月度平均能耗')
    ax.set_xlabel('月份')
    ax.set_ylabel('平均能耗 (kWh)')
    ax.set_xticks(range(1, 13))
    ax.grid(True, alpha=0.3, axis='y')
    
    plt.tight_layout()
    plt.savefig(f'{save_dir}/能耗分析.png', dpi=300, bbox_inches='tight')
    print(f"[OK] 已保存能耗分析图: {save_dir}/能耗分析.png")
    
    # 2. 节能策略分析图
    if len(strategy_df) > 0:
        strategy_df['date'] = pd.to_datetime(strategy_df['date'])
        
        fig, axes = plt.subplots(2, 1, figsize=(16, 10))
        fig.suptitle('节能策略分析', fontsize=16, fontweight='bold')
        
        # 策略分布
        ax = axes[0]
        strategy_counts = strategy_df.groupby(['scenario', 'energy_level']).size().unstack(fill_value=0)
        strategy_counts.plot(kind='bar', ax=ax, stacked=True, colormap='viridis')
        ax.set_title('各场景节能策略分布')
        ax.set_xlabel('场景')
        ax.set_ylabel('使用次数')
        ax.legend(title='节能级别', bbox_to_anchor=(1.05, 1), loc='upper left')
        ax.grid(True, alpha=0.3, axis='y')
        plt.setp(ax.xaxis.get_majorticklabels(), rotation=45, ha='right')
        
        # 节假日 vs 工作日策略对比
        ax = axes[1]
        holiday_strategy = strategy_df[strategy_df['is_holiday'] == 1]['energy_level'].value_counts()
        workday_strategy = strategy_df[strategy_df['is_holiday'] == 0]['energy_level'].value_counts()
        
        x = np.arange(len(['无节能', '轻度节能', '中度节能', '重度节能', '极重度节能']))
        width = 0.35
        
        ax.bar(x - width/2, [holiday_strategy.get(level, 0) for level in range(5)], 
               width, label='节假日', alpha=0.7)
        ax.bar(x + width/2, [workday_strategy.get(level, 0) for level in range(5)], 
               width, label='工作日', alpha=0.7)
        
        ax.set_title('节假日 vs 工作日节能策略对比')
        ax.set_xlabel('节能级别')
        ax.set_ylabel('使用次数')
        ax.set_xticks(x)
        ax.set_xticklabels(['无节能', '轻度节能', '中度节能', '重度节能', '极重度节能'])
        ax.legend()
        ax.grid(True, alpha=0.3, axis='y')
        
        plt.tight_layout()
        plt.savefig(f'{save_dir}/节能策略分析.png', dpi=300, bbox_inches='tight')
        print(f"[OK] 已保存节能策略分析图: {save_dir}/节能策略分析.png")
    
    plt.close('all')


def generate_energy_saving_report(strategy_df, data, save_dir='results'):
    """生成节能策略报告"""
    os.makedirs(save_dir, exist_ok=True)
    
    report_path = f'{save_dir}/节能策略报告.txt'
    with open(report_path, 'w', encoding='utf-8') as f:
        f.write("=" * 60 + "\n")
        f.write("雪场节能减排系统 - 节能策略报告\n")
        f.write("=" * 60 + "\n\n")
        
        # 总体统计
        f.write("【总体统计】\n")
        f.write(f"总数据天数: {len(data)}\n")
        f.write(f"工作日天数: {len(data[data['is_holiday'] == 0])}\n")
        f.write(f"节假日天数: {len(data[data['is_holiday'] == 1])}\n")
        f.write(f"平均日总能耗: {data['total_energy'].mean():.2f} kWh\n")
        f.write(f"工作日平均能耗: {data[data['is_holiday'] == 0]['total_energy'].mean():.2f} kWh\n")
        f.write(f"节假日平均能耗: {data[data['is_holiday'] == 1]['total_energy'].mean():.2f} kWh\n\n")
        
        # 各场景能耗统计
        f.write("【各场景能耗统计】\n")
        f.write(f"制冷机房1 - 平均: {data['cooling_room1'].mean():.2f} kWh, "
                f"最大: {data['cooling_room1'].max():.2f} kWh, "
                f"最小: {data['cooling_room1'].min():.2f} kWh\n")
        f.write(f"冰蓄冷 - 平均: {data['ice_storage'].mean():.2f} kWh, "
                f"最大: {data['ice_storage'].max():.2f} kWh, "
                f"最小: {data['ice_storage'].min():.2f} kWh\n")
        f.write(f"制冷机房2 - 平均: {data['cooling_room2'].mean():.2f} kWh, "
                f"最大: {data['cooling_room2'].max():.2f} kWh, "
                f"最小: {data['cooling_room2'].min():.2f} kWh\n")
        f.write(f"造雪系统 - 平均: {data['snowmaking'].mean():.2f} kWh, "
                f"最大: {data['snowmaking'].max():.2f} kWh, "
                f"最小: {data['snowmaking'].min():.2f} kWh\n\n")
        
        if len(strategy_df) > 0:
            # 节能策略统计
            f.write("【节能策略建议】\n")
            
            scenario_names = ['制冷机房1', '冰蓄冷', '制冷机房2', '造雪系统']
            energy_level_names = ['无节能', '轻度节能(10%)', '中度节能(20%)', '重度节能(30%)', '极重度节能(40%)']
            
            for scenario_idx, scenario_name in enumerate(scenario_names):
                f.write(f"\n{scenario_name}:\n")
                scenario_strategies = strategy_df[strategy_df['scenario'] == scenario_name]
                if len(scenario_strategies) > 0:
                    level_counts = scenario_strategies['energy_level'].value_counts()
                    for level_name in energy_level_names:
                        count = level_counts.get(level_name, 0)
                        if count > 0:
                            percentage = count / len(scenario_strategies) * 100
                            f.write(f"  - {level_name}: {count}次 ({percentage:.1f}%)\n")
            
            # 工作日 vs 节假日策略
            f.write("\n【工作日 vs 节假日策略对比】\n")
            workday_strategies = strategy_df[strategy_df['is_holiday'] == 0]
            holiday_strategies = strategy_df[strategy_df['is_holiday'] == 1]
            
            f.write("工作日策略分布:\n")
            if len(workday_strategies) > 0:
                for level_name in energy_level_names:
                    count = workday_strategies['energy_level'].value_counts().get(level_name, 0)
                    if count > 0:
                        percentage = count / len(workday_strategies) * 100
                        f.write(f"  - {level_name}: {count}次 ({percentage:.1f}%)\n")
            
            f.write("\n节假日策略分布:\n")
            if len(holiday_strategies) > 0:
                for level_name in energy_level_names:
                    count = holiday_strategies['energy_level'].value_counts().get(level_name, 0)
                    if count > 0:
                        percentage = count / len(holiday_strategies) * 100
                        f.write(f"  - {level_name}: {count}次 ({percentage:.1f}%)\n")
            
            # 具体建议
            f.write("\n【具体节能建议】\n")
            f.write("1. 工作日期间，建议在非高峰时段对制冷机房1和制冷机房2实施中度节能(20%)\n")
            f.write("2. 节假日期间，由于客流量较大，建议仅实施轻度节能(10%)，确保服务质量\n")
            f.write("3. 冰蓄冷系统可在夜间低需求时段实施重度节能(30%)，利用蓄冷特性\n")
            f.write("4. 造雪系统在冬季高需求期应谨慎节能，建议不超过中度节能(20%)\n")
            f.write("5. 根据季节变化动态调整节能策略，夏季可适当提高节能级别\n")
        
        f.write("\n" + "=" * 60 + "\n")
        f.write("报告生成时间: " + datetime.now().strftime("%Y-%m-%d %H:%M:%S") + "\n")
        f.write("=" * 60 + "\n")
    
    print(f"[OK] 已保存节能策略报告: {report_path}")


def main():
    parser = argparse.ArgumentParser(description="雪场节能减排系统 - PPO算法")
    parser.add_argument("--data-file", type=str, default=None, help="能耗数据文件路径（JSON或CSV格式）")
    parser.add_argument("--total-timesteps", type=int, default=50000, help="总训练步数")
    parser.add_argument("--rollout-steps", type=int, default=512, help="每次rollout的步数")
    parser.add_argument("--seed", type=int, default=42, help="随机种子")
    parser.add_argument("--save-model", type=str, default="ppo_energy_saving.pt", help="模型保存路径")
    parser.add_argument("--results-dir", type=str, default="results", help="结果保存目录")
    args = parser.parse_args()
    
    # 设置随机种子
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    
    print("=" * 60)
    print("雪场节能减排系统 - 基于PPO算法的机器学习优化")
    print("=" * 60)
    
    # 创建结果目录
    os.makedirs(args.results_dir, exist_ok=True)
    
    # 加载或生成数据
    print("\n【步骤1】加载能耗数据...")
    if args.data_file and os.path.exists(args.data_file):
        print(f"从文件加载数据: {args.data_file}")
        file_ext = os.path.splitext(args.data_file)[1].lower()
        
        if file_ext == '.json':
            # 从JSON文件加载
            with open(args.data_file, 'r', encoding='utf-8') as f:
                json_data = json.load(f)
            
            # 转换为DataFrame
            data = pd.DataFrame(json_data)
            data['date'] = pd.to_datetime(data['date'])
            data['day_of_year'] = data['date'].dt.dayofyear
            data['month'] = data['date'].dt.month
            data['weekday'] = data['date'].dt.weekday
        elif file_ext == '.csv':
            # 从CSV文件加载（向后兼容）
            data = pd.read_csv(args.data_file)
            data['date'] = pd.to_datetime(data['date'])
            if 'day_of_year' not in data.columns:
                data['day_of_year'] = data['date'].dt.dayofyear
            if 'month' not in data.columns:
                data['month'] = data['date'].dt.month
            if 'weekday' not in data.columns:
                data['weekday'] = data['date'].dt.weekday
        else:
            raise ValueError(f"不支持的文件格式: {file_ext}，请使用 .json 或 .csv")
        
        # 确保必要的列存在
        required_cols = ['date', 'is_holiday', 'cooling_room1', 'ice_storage', 
                        'cooling_room2', 'snowmaking', 'total_energy']
        for col in required_cols:
            if col not in data.columns:
                raise ValueError(f"数据文件缺少必要列: {col}")
    else:
        print("未提供数据文件，生成模拟数据...")
        generator = EnergyDataGenerator(days=365, start_date="2024-01-01")
        json_data = generator.generate_data(format='json')
        data = generator.generate_data(format='dataframe')
        
        # 保存为JSON格式
        json_file = f"{args.results_dir}/generated_energy_data.json"
        with open(json_file, 'w', encoding='utf-8') as f:
            json.dump(json_data, f, ensure_ascii=False, indent=2)
        print(f"[OK] 已生成并保存模拟数据: {json_file}")
    
    print(f"[OK] 数据加载完成，共 {len(data)} 条记录")
    
    # 创建环境
    print("\n【步骤2】创建训练环境...")
    env = SkiResortEnergyEnv(data)
    obs_dim = env.observation_space['shape'][0]
    act_dim = env.action_space['n']
    print(f"[OK] 环境创建完成 - 状态维度: {obs_dim}, 动作维度: {act_dim}")
    
    # 创建PPO配置
    cfg = PPOConfig(
        total_timesteps=args.total_timesteps,
        rollout_steps=args.rollout_steps,
        seed=args.seed
    )
    
    # 创建模型
    print("\n【步骤3】初始化PPO模型...")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"使用设备: {device}")
    
    policy = ActorCritic(obs_dim, act_dim).to(device)
    optimizer = optim.Adam(policy.parameters(), lr=cfg.learning_rate, eps=1e-5)
    buffer = RolloutBuffer(cfg.rollout_steps, obs_dim)
    
    print("[OK] 模型初始化完成")
    
    # 训练
    print("\n【步骤4】开始PPO训练...")
    num_updates = cfg.total_timesteps // cfg.rollout_steps
    global_step = 0
    state = env.reset()
    
    training_rewards = []
    
    for update in range(1, num_updates + 1):
        state, last_state_for_gae, last_done, rollout_reward = collect_rollout(
            env, policy, buffer, cfg, state
        )
        global_step += cfg.rollout_steps
        training_rewards.append(rollout_reward)
        
        advantages, returns = compute_gae(
            buffer, last_state_for_gae, last_done, policy, cfg
        )
        policy_loss, value_loss, entropy = ppo_update(
            policy, optimizer, buffer, advantages, returns, cfg
        )
        
        if update % 10 == 0 or update == num_updates:
            eval_return, _ = evaluate_policy(env, policy, cfg)
            avg_reward = np.mean(training_rewards[-10:]) if len(training_rewards) >= 10 else np.mean(training_rewards)
            print(
                f"迭代 {update}/{num_updates} | 全局步数 {global_step} | "
                f"策略损失 {policy_loss:.3f} | 价值损失 {value_loss:.3f} | "
                f"熵 {entropy:.3f} | 平均回报 {avg_reward:.2f} | "
                f"评估回报 {eval_return:.2f}"
            )
    
    print("[OK] 训练完成")
    
    # 保存模型
    print(f"\n【步骤5】保存模型: {args.save_model}")
    torch.save(policy.state_dict(), args.save_model)
    print("[OK] 模型已保存")
    
    # 分析策略
    print("\n【步骤6】分析节能策略...")
    strategy_df = analyze_strategy(policy, env, data)
    strategy_df.to_csv(f"{args.results_dir}/strategy_log.csv", index=False, encoding='utf-8-sig')
    print(f"[OK] 策略分析完成，已保存: {args.results_dir}/strategy_log.csv")
    
    # 生成可视化
    print("\n【步骤7】生成可视化图表...")
    visualize_results(data, strategy_df, args.results_dir)
    print("[OK] 可视化图表生成完成")
    
    # 生成报告
    print("\n【步骤8】生成节能策略报告...")
    generate_energy_saving_report(strategy_df, data, args.results_dir)
    print("[OK] 报告生成完成")
    
    print("\n" + "=" * 60)
    print("所有任务完成！")
    print(f"结果保存在目录: {args.results_dir}")
    print("=" * 60)


if __name__ == "__main__":
    main()
