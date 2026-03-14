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


def load_actual_energy_data(json_file_path: str) -> pd.DataFrame:
    """加载实际能耗数据并转换为标准格式
    
    Args:
        json_file_path: JSON文件路径
        
    Returns:
        转换后的DataFrame，包含日期、设备分类能耗、总能耗等字段
    """
    with open(json_file_path, 'r', encoding='utf-8') as f:
        raw_data = json.load(f)
    
    # 提取数据部分
    device_records = raw_data.get('data', [])
    
    if not device_records:
        raise ValueError("数据文件中没有找到有效数据")
    
    # 设备分类映射
    device_categories = {
        '制冷主机': ['制冷主机1', '制冷主机2', '制冷主机3', '制冷主机4', '制冷主机5'],
        '蒸发冷': ['1#蒸发冷', '2#蒸发冷', '3#蒸发冷', '4#蒸发冷', '5#蒸发冷'],
        '循环泵': ['P5-P8冷乙二醇循环泵', 'P9-P12热乙二醇循环泵', 
                 'P37-P40冷乙二醇循环泵', 'P41-P43冷冻水循环泵'],
        '造雪系统': ['P13-P16高区造雪水泵']
    }
    
    # 按日期和设备分类聚合数据
    daily_data = {}
    
    for record in device_records:
        date_str = record.get('consumption_date', '')
        device_name = record.get('device_name', '')
        daily_energy = float(record.get('daily_energy', 0.0))
        is_holiday = bool(record.get('is_holiday', False))
        
        if date_str not in daily_data:
            daily_data[date_str] = {
                'date': date_str,
                'is_holiday': 1 if is_holiday else 0,
                'chiller_hosts': 0.0,      # 制冷主机
                'evaporative_cooling': 0.0,  # 蒸发冷
                'circulation_pumps': 0.0,    # 循环泵
                'snowmaking': 0.0,          # 造雪系统
                'device_details': {}         # 详细设备信息
            }
        
        # 分类累加能耗
        if device_name in device_categories['制冷主机']:
            daily_data[date_str]['chiller_hosts'] += daily_energy
        elif device_name in device_categories['蒸发冷']:
            daily_data[date_str]['evaporative_cooling'] += daily_energy
        elif device_name in device_categories['循环泵']:
            daily_data[date_str]['circulation_pumps'] += daily_energy
        elif device_name in device_categories['造雪系统']:
            daily_data[date_str]['snowmaking'] += daily_energy
        
        # 保存设备详细信息
        if device_name not in daily_data[date_str]['device_details']:
            daily_data[date_str]['device_details'][device_name] = daily_energy
    
    # 转换为DataFrame
    records = []
    for date_str, data in daily_data.items():
        total_energy = (data['chiller_hosts'] + data['evaporative_cooling'] + 
                       data['circulation_pumps'] + data['snowmaking'])
        
        record = {
            'date': date_str,
            'is_holiday': data['is_holiday'],
            'chiller_hosts': round(data['chiller_hosts'], 2),
            'evaporative_cooling': round(data['evaporative_cooling'], 2),
            'circulation_pumps': round(data['circulation_pumps'], 2),
            'snowmaking': round(data['snowmaking'], 2),
            'total_energy': round(total_energy, 2),
            'device_details': data['device_details']
        }
        records.append(record)
    
    df = pd.DataFrame(records)
    df['date'] = pd.to_datetime(df['date'])
    df['day_of_year'] = df['date'].dt.dayofyear
    df['month'] = df['date'].dt.month
    df['weekday'] = df['date'].dt.weekday
    
    # 为了兼容原代码，添加旧字段名
    df['cooling_room1'] = df['chiller_hosts']  # 制冷主机对应原cooling_room1
    df['ice_storage'] = df['evaporative_cooling']  # 蒸发冷对应原ice_storage
    df['cooling_room2'] = df['circulation_pumps']  # 循环泵对应原cooling_room2
    # snowmaking保持不变
    
    return df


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
        # 更新为实际设备分类：制冷主机、蒸发冷、循环泵、造雪系统
        # 10维状态：[制冷主机, 蒸发冷, 循环泵, 造雪系统, 总能耗, 是否节假日, 日期归一化, 月份归一化, 历史制冷主机, 历史总能耗]
        self.observation_space = {
            'shape': (10,),  # 10维状态（增加历史平均和趋势）
            'low': np.array([0.0] * 10, dtype=np.float32),
            'high': np.array([1.0] * 10, dtype=np.float32)  # 所有值都已归一化到0-1
        }
        
        # 动作空间：每个场景的节能级别（0-4，共5个级别）
        # 动作编码：0=制冷主机节能, 1=蒸发冷节能, 2=循环泵节能, 3=造雪系统节能
        # 每个动作有5个强度级别：0=无节能, 1=轻度, 2=中度, 3=重度, 4=极重度
        self.action_space = {
            'n': 20  # 4个场景 × 5个级别 = 20个动作
        }
        
        # 设备分类名称
        self.scenario_names = ['制冷主机', '蒸发冷', '循环泵', '造雪系统']
        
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
        
        # 使用实际设备分类字段
        chiller_hosts = row.get('chiller_hosts', row.get('cooling_room1', 0))
        evaporative_cooling = row.get('evaporative_cooling', row.get('ice_storage', 0))
        circulation_pumps = row.get('circulation_pumps', row.get('cooling_room2', 0))
        snowmaking = row.get('snowmaking', 0)
        total_energy = row.get('total_energy', 0)
        
        # 计算历史平均值（过去7天）
        hist_chiller = hist_data.get('chiller_hosts', hist_data.get('cooling_room1', 0)).mean() if len(hist_data) > 0 else chiller_hosts
        hist_total = hist_data['total_energy'].mean() if len(hist_data) > 0 else total_energy
        
        # 归一化能耗值（基于最大值）
        max_chiller = max(30000, chiller_hosts, hist_chiller * 1.5)
        max_total = max(40000, total_energy, hist_total * 1.5)
        
        obs = np.array([
            chiller_hosts / max_chiller,  # 制冷主机能耗（归一化）
            evaporative_cooling / 3000.0,  # 蒸发冷能耗（归一化）
            circulation_pumps / 6000.0,    # 循环泵能耗（归一化）
            snowmaking / 1000.0,           # 造雪系统能耗（归一化）
            total_energy / max_total,      # 总能耗（归一化）
            float(row['is_holiday']),      # 是否节假日
            row['day_of_year'] / 365.0,    # 一年中的第几天（归一化）
            row['month'] / 12.0,           # 月份（归一化）
            hist_chiller / max_chiller if max_chiller > 0 else 0,  # 历史平均制冷主机能耗
            hist_total / max_total if max_total > 0 else 0        # 历史平均总能耗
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
        
        # 当前能耗（使用实际设备分类字段）
        current_energy = {
            0: row.get('chiller_hosts', row.get('cooling_room1', 0)),      # 制冷主机
            1: row.get('evaporative_cooling', row.get('ice_storage', 0)),  # 蒸发冷
            2: row.get('circulation_pumps', row.get('cooling_room2', 0)),  # 循环泵
            3: row.get('snowmaking', 0)                                    # 造雪系统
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


def get_daily_strategy_recommendation(policy, daily_data: dict):
    """根据当天的能耗数据给出策略建议
    
    Args:
        policy: 训练好的PPO策略模型
        daily_data: 当天的能耗数据字典，包含：
            - chiller_hosts: 制冷主机能耗
            - evaporative_cooling: 蒸发冷能耗
            - circulation_pumps: 循环泵能耗
            - snowmaking: 造雪系统能耗
            - total_energy: 总能耗
            - is_holiday: 是否节假日
            - date: 日期字符串
    
    Returns:
        策略建议字典
    """
    device = next(policy.parameters()).device
    policy.eval()
    
    scenario_names = ['制冷主机', '蒸发冷', '循环泵', '造雪系统']
    energy_level_names = ['无节能', '轻度节能(10%)', '中度节能(20%)', '重度节能(30%)', '极重度节能(40%)']
    
    # 构建状态向量（需要归一化）
    chiller = daily_data.get('chiller_hosts', 0)
    evaporative = daily_data.get('evaporative_cooling', 0)
    pumps = daily_data.get('circulation_pumps', 0)
    snow = daily_data.get('snowmaking', 0)
    total = daily_data.get('total_energy', chiller + evaporative + pumps + snow)
    is_holiday = daily_data.get('is_holiday', 0)
    
    # 计算归一化因子（使用历史平均值或当前值）
    max_chiller = max(30000, chiller * 1.5)
    max_total = max(40000, total * 1.5)
    
    # 解析日期
    try:
        date_obj = pd.to_datetime(daily_data.get('date', datetime.now().strftime('%Y-%m-%d')))
        day_of_year = date_obj.timetuple().tm_yday
        month = date_obj.month
    except:
        day_of_year = datetime.now().timetuple().tm_yday
        month = datetime.now().month
    
    # 构建状态向量（10维）
    state = np.array([
        chiller / max_chiller if max_chiller > 0 else 0,
        evaporative / 3000.0 if evaporative > 0 else 0,
        pumps / 6000.0 if pumps > 0 else 0,
        snow / 1000.0 if snow > 0 else 0,
        total / max_total if max_total > 0 else 0,
        float(is_holiday),
        day_of_year / 365.0,
        month / 12.0,
        chiller / max_chiller if max_chiller > 0 else 0,  # 历史平均（简化）
        total / max_total if max_total > 0 else 0  # 历史平均（简化）
    ], dtype=np.float32)
    
    with torch.no_grad():
        state_tensor = torch.as_tensor(state, dtype=torch.float32, device=device).unsqueeze(0)
        logits, value = policy.forward(state_tensor)
        action = torch.argmax(logits).item()
        action_probs = torch.softmax(logits, dim=-1).cpu().numpy()[0]
    
    scenario = action // 5
    energy_level = action % 5
    
    # 获取所有场景的建议（按概率排序）
    all_recommendations = []
    for i in range(20):
        s = i // 5
        l = i % 5
        all_recommendations.append({
            'scenario': scenario_names[s],
            'energy_level': energy_level_names[l],
            'probability': float(action_probs[i])
        })
    
    # 按概率排序
    all_recommendations.sort(key=lambda x: x['probability'], reverse=True)
    
    return {
        'date': daily_data.get('date', datetime.now().strftime('%Y-%m-%d')),
        'is_holiday': bool(is_holiday),
        'recommended_scenario': scenario_names[scenario],
        'recommended_energy_level': energy_level_names[energy_level],
        'state_value': float(value.item()),
        'top_recommendations': all_recommendations[:5],  # Top 5建议
        'current_energy': {
            'chiller_hosts': chiller,
            'evaporative_cooling': evaporative,
            'circulation_pumps': pumps,
            'snowmaking': snow,
            'total': total
        }
    }


def incremental_learning(model_path: str, new_data_file: str, 
                        learning_rate: float = 1e-4, epochs: int = 5):
    """增量学习：使用新数据更新模型
    
    Args:
        model_path: 已有模型路径
        new_data_file: 新的数据文件路径
        learning_rate: 学习率（增量学习通常使用较小的学习率）
        epochs: 训练轮数
    
    Returns:
        更新后的模型
    """
    print(f"\n【增量学习】加载模型: {model_path}")
    print(f"【增量学习】新数据文件: {new_data_file}")
    
    # 加载已有模型
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # 加载数据
    if new_data_file.endswith('.json'):
        with open(new_data_file, 'r', encoding='utf-8') as f:
            json_data = json.load(f)
        if 'export_info' in json_data and 'data' in json_data:
            data = load_actual_energy_data(new_data_file)
        else:
            data = pd.DataFrame(json_data)
            data['date'] = pd.to_datetime(data['date'])
    else:
        data = pd.read_csv(new_data_file)
        data['date'] = pd.to_datetime(data['date'])
    
    # 检查数据量
    if len(data) < 1:
        raise ValueError(f"数据量不足，至少需要1天的数据，当前只有{len(data)}天")
    
    # 如果数据量太少，给出警告
    if len(data) < 7:
        print(f"[警告] 数据量较少（{len(data)}天），建议至少7天以上的数据进行增量学习")
        print("[警告] 数据量过少可能导致训练不稳定")
    
    # 创建环境
    env = SkiResortEnergyEnv(data)
    obs_dim = env.observation_space['shape'][0]
    act_dim = env.action_space['n']
    
    # 加载模型
    policy = ActorCritic(obs_dim, act_dim).to(device)
    if os.path.exists(model_path):
        try:
            policy.load_state_dict(torch.load(model_path, map_location=device))
            print(f"[OK] 已加载模型: {model_path}")
        except Exception as e:
            print(f"[警告] 加载模型失败: {e}，将从头训练")
    else:
        print(f"[警告] 模型文件不存在，将从头训练")
    
    # 创建优化器（使用较小的学习率）
    optimizer = optim.Adam(policy.parameters(), lr=learning_rate, eps=1e-5)
    
    # 增量训练配置
    # 确保rollout_steps能被mini_batch_size整除
    # 对于少量数据，使用较小的rollout_steps
    rollout_steps = min(10, max(1, len(data)))
    mini_batch_size = 64
    
    # 如果数据量太少，调整mini_batch_size
    if rollout_steps < mini_batch_size:
        # 找到能整除rollout_steps的最大mini_batch_size
        for bs in [32, 16, 8, 4, 2, 1]:
            if rollout_steps % bs == 0:
                mini_batch_size = bs
                break
        # 如果还是不能整除，使用rollout_steps本身作为batch_size
        if rollout_steps % mini_batch_size != 0:
            mini_batch_size = rollout_steps
    
    # 对于单条数据，需要特殊处理
    if rollout_steps == 1:
        # 单条数据时，重复数据来创建足够的batch
        rollout_steps = 8  # 使用8步，可以分成多个batch
        mini_batch_size = 4
        print(f"[调整] 数据量过少，调整rollout_steps为{rollout_steps}，mini_batch_size为{mini_batch_size}")
    
    cfg = PPOConfig(
        total_timesteps=min(len(data) * epochs * rollout_steps, 5000),
        rollout_steps=rollout_steps,
        mini_batch_size=mini_batch_size,
        num_epochs=min(epochs, 5),  # 限制epoch数量避免过度训练
        learning_rate=learning_rate
    )
    
    buffer = RolloutBuffer(cfg.rollout_steps, obs_dim)
    state = env.reset()
    
    print(f"\n【增量学习】开始训练，数据量: {len(data)}天，训练轮数: {epochs}")
    print(f"【增量学习】rollout_steps: {cfg.rollout_steps}, mini_batch_size: {cfg.mini_batch_size}")
    
    for epoch in range(epochs):
        # 重置环境
        state = env.reset()
        
        # 收集rollout数据（如果数据量少，会重复使用）
        for step in range(cfg.rollout_steps):
            if env.current_step >= len(data):
                env.current_step = 0  # 循环使用数据
            
            state_tensor = torch.as_tensor(state, dtype=torch.float32, device=device)
            with torch.no_grad():
                action, log_prob, value = policy.act(state_tensor)
            
            next_state, reward, done, _ = env.step(action.item())
            
            buffer.add(
                state=state,
                action=action.item(),
                log_prob=log_prob.item(),
                reward=reward,
                done=done,
                value=value.item(),
            )
            
            state = next_state
            if done:
                state = env.reset()
        
        # 计算GAE
        last_state_for_gae = state
        last_done = False
        
        advantages, returns = compute_gae(
            buffer, last_state_for_gae, last_done, policy, cfg
        )
        
        # 检查是否有NaN
        if torch.isnan(advantages).any() or torch.isnan(returns).any():
            print(f"[警告] 检测到NaN值，跳过本轮训练")
            buffer.reset()
            continue
        
        policy_loss, value_loss, entropy = ppo_update(
            policy, optimizer, buffer, advantages, returns, cfg
        )
        
        # 检查损失是否为NaN
        if np.isnan(policy_loss) or np.isnan(value_loss):
            print(f"[警告] 损失为NaN，跳过本轮训练")
            buffer.reset()
            continue
        
        print(f"  轮次 {epoch+1}/{epochs} | 策略损失: {policy_loss:.3f} | "
              f"价值损失: {value_loss:.3f} | 熵: {entropy:.3f}")
        
        buffer.reset()
    
    print("[OK] 增量学习完成")
    return policy


def analyze_strategy(policy, env, data):
    """分析节能策略"""
    device = next(policy.parameters()).device
    policy.eval()

    strategy_log = []
    state = env.reset()
    done = False

    scenario_names = ['制冷主机', '蒸发冷', '循环泵', '造雪系统']
    energy_level_names = ['无节能', '轻度节能(10%)', '中度节能(20%)', '重度节能(30%)', '极重度节能(40%)']

    with torch.no_grad():
        while not done:
            state_tensor = torch.as_tensor(state, dtype=torch.float32, device=device)
            logits, _ = policy.forward(state_tensor)

            # 获取所有20个动作的概率
            probs = torch.softmax(logits, dim=-1)

            if env.current_step < len(data):
                row = data.iloc[env.current_step]

                # 为每个场景选择最优的节能策略
                for scenario_idx, scenario_name in enumerate(scenario_names):
                    # 获取该场景的所有动作（5个节能级别）
                    scenario_actions = [scenario_idx * 5 + level for level in range(5)]
                    scenario_probs = probs[scenario_actions]

                    # 选择概率最高的节能级别
                    best_level_idx = torch.argmax(scenario_probs).item()
                    best_action_idx = scenario_actions[best_level_idx]

                    strategy_log.append({
                        'date': row['date'],
                        'is_holiday': row['is_holiday'],
                        'scenario': scenario_name,
                        'energy_level': energy_level_names[best_level_idx],
                        'action_prob': scenario_probs[best_level_idx].item(),
                        'total_energy': row['total_energy'],
                        'chiller_hosts': row.get('chiller_hosts', row.get('cooling_room1', 0)),
                        'evaporative_cooling': row.get('evaporative_cooling', row.get('ice_storage', 0)),
                        'circulation_pumps': row.get('circulation_pumps', row.get('cooling_room2', 0)),
                        'snowmaking': row.get('snowmaking', 0),
                    })

            # 使用原始的最优动作更新环境状态
            action = torch.argmax(logits).item()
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
    # 使用新的设备分类字段，如果不存在则使用旧字段
    chiller = data.get('chiller_hosts', data.get('cooling_room1', 0))
    evaporative = data.get('evaporative_cooling', data.get('ice_storage', 0))
    pumps = data.get('circulation_pumps', data.get('cooling_room2', 0))
    snow = data.get('snowmaking', 0)
    
    ax.plot(data['date'], chiller, label='制冷主机', alpha=0.7)
    ax.plot(data['date'], evaporative, label='蒸发冷', alpha=0.7)
    ax.plot(data['date'], pumps, label='循环泵', alpha=0.7)
    ax.plot(data['date'], snow, label='造雪系统', alpha=0.7)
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


def _extract_device_info_from_json(json_file_path: str):
    """从JSON文件中提取唯一设备信息（按设备名去重）
    
    Args:
        json_file_path: JSON文件路径
        
    Returns:
        device_info字典，包含每个类别的唯一设备列表和统计信息
    """
    device_info = {
        'chiller_hosts': {
            'devices': ['制冷主机1', '制冷主机2', '制冷主机3', '制冷主机4', '制冷主机5'],
            'count': 0,
            'names': [],
            'historical_data': {}  # 存储每个设备的历史能耗数据
        },
        'evaporative_cooling': {
            'devices': ['1#蒸发冷', '2#蒸发冷', '3#蒸发冷', '4#蒸发冷', '5#蒸发冷'],
            'count': 0,
            'names': [],
            'historical_data': {}
        },
        'circulation_pumps': {
            'devices': ['P5-P8冷乙二醇循环泵', 'P9-P12热乙二醇循环泵', 
                       'P37-P40冷乙二醇循环泵', 'P41-P43冷冻水循环泵'],
            'count': 0,
            'names': [],
            'historical_data': {}
        },
        'snowmaking': {
            'devices': ['P13-P16高区造雪水泵'],
            'count': 0,
            'names': [],
            'historical_data': {}
        }
    }
    
    try:
        with open(json_file_path, 'r', encoding='utf-8') as f:
            raw_data = json.load(f)
        
        device_records = raw_data.get('data', [])
        
        # 提取唯一设备名（去重）
        unique_devices = {}
        for record in device_records:
            device_name = record.get('device_name', '')
            daily_energy = float(record.get('daily_energy', 0.0))
            date_str = record.get('consumption_date', '')
            
            if device_name:
                if device_name not in unique_devices:
                    unique_devices[device_name] = {
                        'energies': [],
                        'dates': [],
                        'total_energy': 0.0,
                        'active_days': 0  # 能耗>0的天数
                    }
                unique_devices[device_name]['energies'].append(daily_energy)
                unique_devices[device_name]['dates'].append(date_str)
                unique_devices[device_name]['total_energy'] += daily_energy
                if daily_energy > 0:
                    unique_devices[device_name]['active_days'] += 1
        
        # 按类别分类设备
        for category in device_info:
            category_devices = []
            for device_name in unique_devices.keys():
                # 检查设备名是否属于当前类别
                if any(keyword in device_name for keyword in device_info[category]['devices']):
                    category_devices.append(device_name)
                    # 存储历史数据
                    device_info[category]['historical_data'][device_name] = {
                        'total_energy': unique_devices[device_name]['total_energy'],
                        'avg_energy': unique_devices[device_name]['total_energy'] / len(unique_devices[device_name]['energies']) if unique_devices[device_name]['energies'] else 0,
                        'max_energy': max(unique_devices[device_name]['energies']) if unique_devices[device_name]['energies'] else 0,
                        'min_energy': min(unique_devices[device_name]['energies']) if unique_devices[device_name]['energies'] else 0,
                        'active_days': unique_devices[device_name]['active_days'],
                        'total_days': len(unique_devices[device_name]['energies']),
                        'active_ratio': unique_devices[device_name]['active_days'] / len(unique_devices[device_name]['energies']) if unique_devices[device_name]['energies'] else 0
                    }
            
            device_info[category]['names'] = sorted(category_devices)
            device_info[category]['count'] = len(category_devices)
    
    except Exception as e:
        print(f"[警告] 无法从JSON文件提取设备信息: {e}")
    
    return device_info


def _extract_device_info_from_data(data):
    """从数据中提取设备信息（兼容旧版本）"""
    device_info = {
        'chiller_hosts': {
            'devices': ['制冷主机1', '制冷主机2', '制冷主机3', '制冷主机4', '制冷主机5'],
            'count': 5,
            'names': []
        },
        'evaporative_cooling': {
            'devices': ['1#蒸发冷', '2#蒸发冷', '3#蒸发冷', '4#蒸发冷', '5#蒸发冷'],
            'count': 5,
            'names': []
        },
        'circulation_pumps': {
            'devices': ['P5-P8冷乙二醇循环泵', 'P9-P12热乙二醇循环泵', 
                       'P37-P40冷乙二醇循环泵', 'P41-P43冷冻水循环泵'],
            'count': 4,
            'names': []
        },
        'snowmaking': {
            'devices': ['P13-P16高区造雪水泵'],
            'count': 1,
            'names': []
        }
    }
    
    # 如果数据中有device_details字段，提取实际设备名称
    if 'device_details' in data.columns and len(data) > 0:
        first_row_details = data.iloc[0].get('device_details', {})
        if isinstance(first_row_details, dict):
            all_device_names = list(first_row_details.keys())
            
            # 更新设备列表
            for category in device_info:
                device_info[category]['names'] = [
                    name for name in all_device_names 
                    if any(d in name for d in device_info[category]['devices'])
                ]
                if device_info[category]['names']:
                    device_info[category]['count'] = len(device_info[category]['names'])
    
    return device_info


def generate_energy_saving_report(strategy_df, data, save_dir='results', data_file=None):
    """生成节能策略报告
    
    Args:
        strategy_df: 策略数据DataFrame（可能为空）
        data: 能耗数据DataFrame
        save_dir: 保存目录
        data_file: 原始数据文件路径（可选，用于提取设备信息）
    """
    os.makedirs(save_dir, exist_ok=True)
    
    # 优先从JSON文件提取唯一设备信息（按设备名去重）
    if data_file and os.path.exists(data_file):
        try:
            device_info = _extract_device_info_from_json(data_file)
            print(f"[OK] 已从JSON文件提取唯一设备信息")
        except Exception as e:
            print(f"[警告] 无法从JSON文件提取设备信息: {e}，使用备用方法")
            device_info = _extract_device_info_from_data(data)
    else:
        device_info = _extract_device_info_from_data(data)
    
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
        # 使用新的设备分类字段，如果不存在则使用旧字段
        chiller = data.get('chiller_hosts', data.get('cooling_room1', pd.Series([0])))
        evaporative = data.get('evaporative_cooling', data.get('ice_storage', pd.Series([0])))
        pumps = data.get('circulation_pumps', data.get('cooling_room2', pd.Series([0])))
        snow = data.get('snowmaking', pd.Series([0]))
        
        f.write(f"制冷主机 - 平均: {chiller.mean():.2f} kWh, "
                f"最大: {chiller.max():.2f} kWh, "
                f"最小: {chiller.min():.2f} kWh, "
                f"占比: {chiller.sum() / data['total_energy'].sum() * 100:.2f}%\n")
        f.write(f"蒸发冷 - 平均: {evaporative.mean():.2f} kWh, "
                f"最大: {evaporative.max():.2f} kWh, "
                f"最小: {evaporative.min():.2f} kWh, "
                f"占比: {evaporative.sum() / data['total_energy'].sum() * 100:.2f}%\n")
        f.write(f"循环泵 - 平均: {pumps.mean():.2f} kWh, "
                f"最大: {pumps.max():.2f} kWh, "
                f"最小: {pumps.min():.2f} kWh, "
                f"占比: {pumps.sum() / data['total_energy'].sum() * 100:.2f}%\n")
        f.write(f"造雪系统 - 平均: {snow.mean():.2f} kWh, "
                f"最大: {snow.max():.2f} kWh, "
                f"最小: {snow.min():.2f} kWh, "
                f"占比: {snow.sum() / data['total_energy'].sum() * 100:.2f}%\n\n")
        
        # 能耗分布分析
        f.write("【能耗分布分析】\n")
        f.write(f"总能耗: {data['total_energy'].sum():.2f} kWh\n")
        f.write(f"日均能耗: {data['total_energy'].mean():.2f} kWh\n")
        f.write(f"能耗标准差: {data['total_energy'].std():.2f} kWh\n")
        f.write(f"能耗变异系数: {data['total_energy'].std() / data['total_energy'].mean() * 100:.2f}%\n\n")
        
        # 设备数据统计（每个设备365天的数据记录数）
        f.write("【设备数据统计】\n")
        # 从数据文件中统计实际设备数量和数据记录数
        total_device_records = 0
        if data_file and os.path.exists(data_file):
            try:
                with open(data_file, 'r', encoding='utf-8') as f_temp:
                    raw_data = json.load(f_temp)
                device_records = raw_data.get('data', [])
                # 统计每个类别的数据记录数
                chiller_records = len([r for r in device_records 
                                     if any(d in r.get('device_name', '') 
                                           for d in device_info['chiller_hosts']['devices'])])
                evaporative_records = len([r for r in device_records 
                                         if any(d in r.get('device_name', '') 
                                               for d in device_info['evaporative_cooling']['devices'])])
                pump_records = len([r for r in device_records 
                                  if any(d in r.get('device_name', '') 
                                        for d in device_info['circulation_pumps']['devices'])])
                snow_records = len([r for r in device_records
                                  if any(d in r.get('device_name', '')
                                        for d in device_info['snowmaking']['devices'])])
                
                # 统计唯一设备数量（按设备名去重）
                unique_chiller_devices = set()
                unique_evaporative_devices = set()
                unique_pump_devices = set()
                unique_snow_devices = set()
                
                for r in device_records:
                    device_name = r.get('device_name', '')
                    if any(d in device_name for d in device_info['chiller_hosts']['devices']):
                        unique_chiller_devices.add(device_name)
                    elif any(d in device_name for d in device_info['evaporative_cooling']['devices']):
                        unique_evaporative_devices.add(device_name)
                    elif any(d in device_name for d in device_info['circulation_pumps']['devices']):
                        unique_pump_devices.add(device_name)
                    elif any(d in device_name for d in device_info['snowmaking']['devices']):
                        unique_snow_devices.add(device_name)
                
                f.write(f"制冷主机系统: {len(unique_chiller_devices)}台设备, {chiller_records}条数据记录（每台设备365条）\n")
                if unique_chiller_devices:
                    f.write(f"  设备列表: {', '.join(sorted(unique_chiller_devices))}\n")
                f.write(f"蒸发冷系统: {len(unique_evaporative_devices)}台设备, {evaporative_records}条数据记录（每台设备365条）\n")
                if unique_evaporative_devices:
                    f.write(f"  设备列表: {', '.join(sorted(unique_evaporative_devices))}\n")
                f.write(f"循环泵系统: {len(unique_pump_devices)}台设备, {pump_records}条数据记录（每台设备365条）\n")
                if unique_pump_devices:
                    f.write(f"  设备列表: {', '.join(sorted(unique_pump_devices))}\n")
                f.write(f"造雪系统: {len(unique_snow_devices)}台设备, {snow_records}条数据记录（每台设备365条）\n")
                if unique_snow_devices:
                    f.write(f"  设备列表: {', '.join(sorted(unique_snow_devices))}\n")
                
                total_unique_devices = len(unique_chiller_devices) + len(unique_evaporative_devices) + len(unique_pump_devices) + len(unique_snow_devices)
                total_device_records = chiller_records + evaporative_records + pump_records + snow_records
                f.write(f"\n总设备数量: {total_unique_devices}台设备\n")
                f.write(f"总数据记录数: {total_device_records}条（{len(data)}天 × {total_unique_devices}台设备 = {len(data) * total_unique_devices}条，实际{total_device_records}条）\n")
            except Exception as e:
                f.write(f"[警告] 无法统计详细数据记录数: {e}\n")
                f.write(f"制冷主机系统: {device_info['chiller_hosts']['count']}台设备\n")
                f.write(f"蒸发冷系统: {device_info['evaporative_cooling']['count']}台设备\n")
                f.write(f"循环泵系统: {device_info['circulation_pumps']['count']}台设备\n")
                f.write(f"造雪系统: {device_info['snowmaking']['count']}台设备\n")
        else:
            f.write(f"制冷主机系统: {device_info['chiller_hosts']['count']}台设备\n")
            f.write(f"蒸发冷系统: {device_info['evaporative_cooling']['count']}台设备\n")
            f.write(f"循环泵系统: {device_info['circulation_pumps']['count']}台设备\n")
            f.write(f"造雪系统: {device_info['snowmaking']['count']}台设备\n")
        f.write("\n")
        
        if len(strategy_df) > 0:
            # 节能策略统计
            f.write("【节能策略建议】\n")
            
            scenario_names = ['制冷主机', '蒸发冷', '循环泵', '造雪系统']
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
            
            # 动态策略建议（基于模型预测）
            f.write("\n【动态节能策略建议】\n")
            f.write("【策略生成方式】基于PPO模型推理 + 历史数据分析 + 实时优化\n\n")

            # 计算各场景的平均策略倾向
            for scenario_name in scenario_names:
                scenario_data = strategy_df[strategy_df['scenario'] == scenario_name]

                if len(scenario_data) > 0:
                    # 计算策略分布
                    level_counts = scenario_data['energy_level'].value_counts()

                    # 找到最常用的策略
                    most_common_level = level_counts.index[0]
                    most_common_count = level_counts.iloc[0]
                    most_common_ratio = most_common_count / len(scenario_data)

                    f.write(f"{scenario_name}策略分析：\n")
                    f.write(f"   - 推荐策略：{most_common_level}（使用率：{most_common_ratio:.1f}）\n")

                    # 基于使用率给出动态建议
                    if most_common_ratio > 0.7:
                        f.write("   - 评估：策略高度一致，适合标准化执行\n")
                    elif most_common_ratio > 0.5:
                        f.write("   - 评估：策略相对稳定，可根据实时条件微调\n")
                    else:
                        f.write("   - 评估：策略多样化，建议结合实时数据动态调整\n")

                    # 分析历史数据给出设备建议
                    if scenario_name == '制冷主机' and 'historical_data' in device_info['chiller_hosts']:
                        hist_data = device_info['chiller_hosts']['historical_data']
                        active_devices = [name for name, stats in hist_data.items() if stats['active_ratio'] > 0.5]
                        if len(active_devices) > 1:
                            f.write(f"   - 最少设备建议：优先开启 {len(active_devices)} 台主要设备\n")
                        else:
                            f.write("   - 最少设备建议：1台设备即可满足基本需求\n")

                    elif scenario_name == '蒸发冷' and 'historical_data' in device_info['evaporative_cooling']:
                        hist_data = device_info['evaporative_cooling']['historical_data']
                        low_active_devices = [name for name, stats in hist_data.items() if stats['active_ratio'] < 0.3]
                        if low_active_devices:
                            f.write(f"   - 优化建议：{len(low_active_devices)} 台设备活跃度低，可考虑关闭\n")

                    f.write("\n")
        else:
            # 即使没有策略数据，也提供基础建议（强调最少设备原则）
            f.write("\n【基础节能建议（基于最少设备原则）】\n")
            f.write("（注：由于数据量不足，未进行PPO训练。以下为基础建议）\n")
            f.write("【核心目标】尽可能开启最少的设备，达到雪场内温度条件要求\n\n")
            f.write("1. 制冷主机系统：工作日期间，优先开启1-2台设备，在非高峰时段实施中度节能(20%)\n")
            f.write("2. 蒸发冷系统：优先开启1-2台设备，可在夜间低需求时段实施重度节能(30%)\n")
            f.write("3. 循环泵系统：优先运行主泵，根据实际负荷动态调整，在低负荷时段实施中度节能(20%)\n")
            f.write("4. 造雪系统：1台设备即可满足需求，在冬季高需求期应谨慎节能，建议不超过中度节能(20%)\n")
            f.write("5. 节假日期间，建议仅实施轻度节能(10%)，但仍遵循最少设备原则，确保服务质量\n")
            f.write("6. 结合往日正常运行数据，识别最常使用的设备，优先开启这些设备\n")
        
        # 设备开闭策略建议（无论是否有策略数据都显示）
        f.write("\n【设备开闭策略建议】\n")
        f.write("【策略目标】尽可能开启最少的设备，达到雪场内温度条件要求\n")
        f.write("【策略依据】基于历史正常运行数据分析，结合往日设备运行模式\n\n")
        
        f.write("一、制冷主机系统开闭策略：\n")
        f.write(f"  系统配置：共{device_info['chiller_hosts']['count']}台制冷主机（每台设备有365条历史数据记录）\n")
        if device_info['chiller_hosts']['names']:
            f.write(f"  设备列表：{', '.join(device_info['chiller_hosts']['names'])}\n")
        
        # 基于历史数据分析设备运行模式
        if 'historical_data' in device_info['chiller_hosts'] and device_info['chiller_hosts']['historical_data']:
            hist_data = device_info['chiller_hosts']['historical_data']
            # 按平均能耗和活跃度排序
            device_stats = []
            for name, stats in hist_data.items():
                device_stats.append({
                    'name': name,
                    'avg_energy': stats['avg_energy'],
                    'active_ratio': stats['active_ratio'],
                    'total_energy': stats['total_energy']
                })
            device_stats.sort(key=lambda x: (x['active_ratio'], x['avg_energy']), reverse=True)
            
            f.write("  1. 基于历史数据的主备机配置：\n")
            # 识别经常运行的设备（活跃度>50%）
            active_devices = [d for d in device_stats if d['active_ratio'] > 0.5]
            inactive_devices = [d for d in device_stats if d['active_ratio'] <= 0.5]
            
            if active_devices:
                f.write(f"     - 主要运行设备（历史活跃度>50%）：\n")
                for dev in active_devices[:min(3, len(active_devices))]:
                    f.write(f"       * {dev['name']}: 平均能耗{dev['avg_energy']:.2f} kWh/天，活跃度{dev['active_ratio']*100:.1f}%\n")
                f.write(f"     - 建议策略：优先开启{len(active_devices[:min(2, len(active_devices))])}台主要设备，其他作为备用\n")
            
            if inactive_devices:
                f.write(f"     - 备用设备（历史活跃度≤50%）：\n")
                for dev in inactive_devices:
                    f.write(f"       * {dev['name']}: 平均能耗{dev['avg_energy']:.2f} kWh/天，活跃度{dev['active_ratio']*100:.1f}%\n")
                f.write(f"     - 建议策略：仅在高峰时段或主设备故障时启用\n")
        else:
            f.write("  1. 主备机配置：\n")
            if device_info['chiller_hosts']['count'] >= 3:
                f.write("     - 建议采用'两主一备'或'三主两备'的运行模式\n")
            else:
                f.write("     - 建议采用'一主一备'的运行模式\n")
            f.write("  2. 最少设备运行策略（基于历史数据）：\n")
            if 'historical_data' in device_info['chiller_hosts'] and device_info['chiller_hosts']['historical_data']:
                hist_data = device_info['chiller_hosts']['historical_data']
                # 计算历史平均总能耗
                avg_total_energy = sum(stats['avg_energy'] for stats in hist_data.values()) / len(hist_data) if hist_data else 0
                # 找出能耗效率最高的设备（平均能耗高但活跃度适中）
                efficient_devices = sorted(hist_data.items(), 
                                          key=lambda x: (x[1]['avg_energy'] / max(x[1]['active_ratio'], 0.01)), 
                                          reverse=True)
                
                if efficient_devices:
                    f.write(f"     - 历史平均总能耗：{avg_total_energy:.2f} kWh/天\n")
                    f.write(f"     - 建议最少开启设备数：根据历史数据，通常开启{min(2, len(efficient_devices))}台即可满足需求\n")
                    f.write(f"     - 推荐设备组合：{', '.join([d[0] for d in efficient_devices[:2]])}\n")
            
            f.write("  3. 分时段最少设备运行：\n")
            f.write("     - 高峰时段（8:00-18:00）：运行1-2台主机（优先选择历史活跃度高的设备）\n")
            f.write("     - 平峰时段（18:00-22:00）：运行1台主机，降低运行成本\n")
            f.write("     - 低峰时段（22:00-8:00）：可关闭所有主机或仅运行1台，利用夜间低温\n")
            f.write("  4. 负荷匹配策略（最少设备原则）：\n")
            f.write("     - 当负荷率<30%时：关闭所有主机或仅保留1台运行\n")
            f.write("     - 当负荷率30%-60%时：运行1台主机\n")
            f.write("     - 当负荷率>60%时：运行2台主机（避免同时运行3台以上）\n")
            f.write("  5. 轮换运行：\n")
            f.write("     - 定期轮换主备机，避免单台设备过度磨损\n")
            f.write("     - 建议每周轮换一次，确保设备均衡使用\n")
            
            f.write("\n二、蒸发冷系统开闭策略：\n")
            f.write(f"  系统配置：共{device_info['evaporative_cooling']['count']}台蒸发冷设备（每台设备有365条历史数据记录）\n")
            if device_info['evaporative_cooling']['names']:
                f.write(f"  设备列表：{', '.join(device_info['evaporative_cooling']['names'])}\n")
            
            # 基于历史数据分析
            if 'historical_data' in device_info['evaporative_cooling'] and device_info['evaporative_cooling']['historical_data']:
                hist_data = device_info['evaporative_cooling']['historical_data']
                device_stats = []
                for name, stats in hist_data.items():
                    device_stats.append({
                        'name': name,
                        'avg_energy': stats['avg_energy'],
                        'active_ratio': stats['active_ratio']
                    })
                device_stats.sort(key=lambda x: x['active_ratio'], reverse=True)
                
                active_devices = [d for d in device_stats if d['active_ratio'] > 0.3]
                inactive_devices = [d for d in device_stats if d['active_ratio'] <= 0.3]
                
                f.write("  1. 基于历史数据的最少设备运行策略：\n")
                if active_devices:
                    f.write(f"     - 主要运行设备（历史活跃度>30%）：\n")
                    for dev in active_devices[:min(3, len(active_devices))]:
                        f.write(f"       * {dev['name']}: 平均能耗{dev['avg_energy']:.2f} kWh/天，活跃度{dev['active_ratio']*100:.1f}%\n")
                    f.write(f"     - 建议策略：优先开启{min(2, len(active_devices))}台主要设备即可满足需求\n")
                
                if inactive_devices:
                    f.write(f"     - 备用设备（历史活跃度≤30%）：\n")
                    for dev in inactive_devices:
                        f.write(f"       * {dev['name']}: 平均能耗{dev['avg_energy']:.2f} kWh/天，活跃度{dev['active_ratio']*100:.1f}%\n")
                    f.write(f"     - 建议策略：仅在高温时段或主设备不足时启用\n")
            else:
                f.write("  1. 季节性运行：\n")
                f.write("     - 冬季（12月-2月）：可关闭部分蒸发冷设备，利用自然低温\n")
                f.write("     - 夏季（6月-8月）：开启1-2台主要设备即可（避免全部开启）\n")
                f.write("     - 春秋季：根据实际温度灵活调整开启数量\n")
            
            f.write("  2. 分时段最少设备运行：\n")
            f.write("     - 白天高温时段：开启1-2台主要设备（优先选择历史活跃度高的设备）\n")
            f.write("     - 夜间低温时段：可关闭所有设备或仅开启1台，利用自然冷却\n")
            f.write("  3. 温度响应策略（最少设备原则）：\n")
            f.write("     - 当室外温度<5℃时：关闭所有蒸发冷设备\n")
            f.write("     - 当室外温度5-15℃时：开启1台蒸发冷设备\n")
            f.write("     - 当室外温度>15℃时：开启1-2台蒸发冷设备（避免同时开启3台以上）\n")
            
            f.write("\n三、循环泵系统开闭策略：\n")
            f.write(f"  系统配置：共{device_info['circulation_pumps']['count']}台循环泵（每台设备有365条历史数据记录）\n")
            if device_info['circulation_pumps']['names']:
                f.write(f"  设备列表：{', '.join(device_info['circulation_pumps']['names'])}\n")
            
            # 基于历史数据分析
            if 'historical_data' in device_info['circulation_pumps'] and device_info['circulation_pumps']['historical_data']:
                hist_data = device_info['circulation_pumps']['historical_data']
                device_stats = []
                for name, stats in hist_data.items():
                    device_stats.append({
                        'name': name,
                        'avg_energy': stats['avg_energy'],
                        'active_ratio': stats['active_ratio']
                    })
                device_stats.sort(key=lambda x: (x['active_ratio'], x['avg_energy']), reverse=True)
                
                f.write("  1. 基于历史数据的主泵配置（最少设备原则）：\n")
                active_pumps = [d for d in device_stats if d['active_ratio'] > 0.4]
                if active_pumps:
                    main_pump = active_pumps[0]
                    f.write(f"     - 主循环泵：{main_pump['name']}（历史活跃度{main_pump['active_ratio']*100:.1f}%，平均能耗{main_pump['avg_energy']:.2f} kWh/天）\n")
                    if len(active_pumps) > 1:
                        aux_pumps = active_pumps[1:]
                        f.write(f"     - 辅助泵：{', '.join([p['name'] for p in aux_pumps[:1]])}（仅在高峰时段启用）\n")
                    
                    inactive_pumps = [d for d in device_stats if d['active_ratio'] <= 0.4]
                    if inactive_pumps:
                        f.write(f"     - 备用泵：{', '.join([p['name'] for p in inactive_pumps])}（历史活跃度低，作为备用）\n")
            else:
                f.write("  1. 主泵配置：\n")
                f.write("     - 选择历史活跃度最高的1台作为主循环泵\n")
                f.write("     - 其他泵作为辅助或备用\n")
            
            f.write("  2. 分时段最少设备运行：\n")
            f.write("     - 高峰时段：运行主泵+1台辅助泵（避免同时运行所有泵）\n")
            f.write("     - 平峰时段：仅运行主泵，降低能耗\n")
            f.write("     - 低峰时段：仅运行主泵，维持基本循环\n")
            f.write("  3. 变频控制（减少设备数量）：\n")
            f.write("     - 建议采用变频控制，根据负荷自动调整泵速\n")
            f.write("     - 低负荷时降低泵速至50-70%，可节省30-50%能耗，减少开启设备数量\n")
            f.write("  4. 备用泵管理：\n")
            f.write("     - 保持1-2台泵作为备用，定期切换运行\n")
            f.write("     - 避免同时运行所有泵，造成过度循环和能耗浪费\n")
            
            f.write("\n四、造雪系统开闭策略：\n")
            if 'historical_data' in device_info['snowmaking'] and device_info['snowmaking']['historical_data']:
                hist_data = device_info['snowmaking']['historical_data']
                for name, stats in hist_data.items():
                    f.write(f"  设备：{name}（每台设备有365条历史数据记录）\n")
                    f.write(f"     - 历史平均能耗：{stats['avg_energy']:.2f} kWh/天\n")
                    f.write(f"     - 历史活跃度：{stats['active_ratio']*100:.1f}%\n")
                    f.write(f"     - 活跃天数：{stats['active_days']}天 / {stats['total_days']}天\n")
            
            f.write("  1. 季节性运行（最少设备原则）：\n")
            f.write("     - 冬季雪季（12月-3月）：根据雪场需求开启，通常1台设备即可满足需求\n")
            f.write("     - 非雪季：完全关闭，节省能耗\n")
            f.write("  2. 分时段运行：\n")
            f.write("     - 夜间造雪（22:00-6:00）：温度低，造雪效率高，优先选择\n")
            f.write("     - 白天补雪（6:00-22:00）：仅在必要时开启，避免高温时段\n")
            f.write("  3. 温度控制：\n")
            f.write("     - 当环境温度<0℃时：开启造雪系统\n")
            f.write("     - 当环境温度0-2℃时：根据雪质需求决定是否开启\n")
            f.write("     - 当环境温度>2℃时：关闭造雪系统（效率低）\n")
            f.write("  4. 雪质管理：\n")
            f.write("     - 根据雪场雪质要求，合理安排造雪时间\n")
            f.write("     - 避免过度造雪，造成能源浪费\n")
            f.write("     - 通常1台造雪设备即可满足雪场需求，无需同时开启多台\n")
            
            f.write("\n五、综合开闭策略：\n")
            f.write("  1. 联动控制：\n")
            f.write("     - 制冷主机与循环泵联动：主机开启时，相应循环泵必须开启\n")
            f.write("     - 蒸发冷与制冷主机联动：高温时优先使用蒸发冷，降低主机负荷\n")
            f.write("     - 造雪系统独立控制：根据雪场需求独立运行\n")
            f.write("  2. 优先级管理：\n")
            f.write("     - 高优先级：制冷主机（核心设备，必须保证运行）\n")
            f.write("     - 中优先级：循环泵（配合主机运行）\n")
            f.write("     - 低优先级：蒸发冷、造雪系统（可根据条件关闭）\n")
            f.write("  3. 节能模式：\n")
            f.write("     - 节能模式：关闭非必要设备，仅保留核心设备运行\n")
            f.write("     - 标准模式：正常运行，平衡能耗和服务质量\n")
            f.write("     - 高性能模式：全部开启，确保最佳服务质量\n")
            f.write("  4. 监控与调整：\n")
            f.write("     - 建立设备运行状态监控系统，实时跟踪设备开闭状态\n")
            f.write("     - 根据实际能耗数据，动态调整开闭策略\n")
            f.write("     - 定期评估策略效果，持续优化设备管理方案\n")
            
        # 潜在节能潜力分析（无论是否有策略数据都显示）
        f.write("\n【潜在节能潜力分析】\n")
        chiller_avg = chiller.mean()
        evaporative_avg = evaporative.mean()
        pumps_avg = pumps.mean()
        snow_avg = snow.mean()
        
        f.write("假设全年应用节能策略的潜在节省：\n")
        f.write(f"  - 轻度节能(10%): {(chiller_avg + evaporative_avg + pumps_avg + snow_avg) * 0.1 * len(data):.2f} kWh\n")
        f.write(f"  - 中度节能(20%): {(chiller_avg + evaporative_avg + pumps_avg + snow_avg) * 0.2 * len(data):.2f} kWh\n")
        f.write(f"  - 重度节能(30%): {(chiller_avg + evaporative_avg + pumps_avg + snow_avg) * 0.3 * len(data):.2f} kWh\n")
        
        f.write("\n" + "=" * 60 + "\n")
        f.write("报告生成时间: " + datetime.now().strftime("%Y-%m-%d %H:%M:%S") + "\n")
        f.write("=" * 60 + "\n")
    
    print(f"[OK] 已保存节能策略报告: {report_path}")


def generate_detailed_energy_analysis(json_file_path: str, save_dir='results'):
    """生成详细的设备级别能耗分析报告"""
    os.makedirs(save_dir, exist_ok=True)
    
    with open(json_file_path, 'r', encoding='utf-8') as f:
        raw_data = json.load(f)
    
    device_records = raw_data.get('data', [])
    export_info = raw_data.get('export_info', {})
    
    report_path = f'{save_dir}/详细能耗分析报告.txt'
    with open(report_path, 'w', encoding='utf-8') as f:
        f.write("=" * 80 + "\n")
        f.write("雪场能耗详细分析报告\n")
        f.write("=" * 80 + "\n\n")
        
        # 数据源信息
        f.write("【数据源信息】\n")
        f.write(f"导出时间: {export_info.get('export_time', 'N/A')}\n")
        f.write(f"总记录数: {export_info.get('total_records', len(device_records))}\n")
        f.write(f"数据源: {export_info.get('data_source', 'N/A')}\n\n")
        
        # 设备分类统计
        device_categories = {
            '制冷主机': ['制冷主机1', '制冷主机2', '制冷主机3', '制冷主机4', '制冷主机5'],
            '蒸发冷': ['1#蒸发冷', '2#蒸发冷', '3#蒸发冷', '4#蒸发冷', '5#蒸发冷'],
            '循环泵': ['P5-P8冷乙二醇循环泵', 'P9-P12热乙二醇循环泵', 
                     'P37-P40冷乙二醇循环泵', 'P41-P43冷冻水循环泵'],
            '造雪系统': ['P13-P16高区造雪水泵']
        }
        
        # 按设备分类统计
        f.write("【设备分类统计】\n")
        total_energy = 0.0
        
        for category, devices in device_categories.items():
            category_energy = 0.0
            device_details = []
            
            for record in device_records:
                device_name = record.get('device_name', '')
                if device_name in devices:
                    energy = float(record.get('daily_energy', 0.0))
                    category_energy += energy
                    device_details.append({
                        'name': device_name,
                        'energy': energy,
                        'is_holiday': record.get('is_holiday', False)
                    })
            
            total_energy += category_energy
            
            f.write(f"\n{category}:\n")
            f.write(f"  总能耗: {category_energy:.2f} kWh\n")
            f.write(f"  设备数量: {len(device_details)}\n")
            
            if device_details:
                f.write(f"  设备详情:\n")
                for device in sorted(device_details, key=lambda x: x['energy'], reverse=True):
                    percentage = (device['energy'] / category_energy * 100) if category_energy > 0 else 0
                    f.write(f"    - {device['name']}: {device['energy']:.2f} kWh ({percentage:.1f}%) "
                           f"[{'节假日' if device['is_holiday'] else '工作日'}]\n")
        
        f.write(f"\n系统总能耗: {total_energy:.2f} kWh\n\n")
        
        # 能耗排名
        f.write("【设备能耗排名（Top 10）】\n")
        all_devices = []
        for record in device_records:
            all_devices.append({
                'name': record.get('device_name', ''),
                'energy': float(record.get('daily_energy', 0.0)),
                'category': next((cat for cat, devices in device_categories.items() 
                                if record.get('device_name', '') in devices), '其他')
            })
        
        top_devices = sorted(all_devices, key=lambda x: x['energy'], reverse=True)[:10]
        for i, device in enumerate(top_devices, 1):
            percentage = (device['energy'] / total_energy * 100) if total_energy > 0 else 0
            f.write(f"{i}. {device['name']} ({device['category']}): "
                   f"{device['energy']:.2f} kWh ({percentage:.2f}%)\n")
        
        f.write("\n")
        
        # 计算各类设备能耗（在if块外定义，确保后续可用）
        chiller_energy = sum(d['energy'] for d in all_devices 
                           if d['category'] == '制冷主机')
        evaporative_energy = sum(d['energy'] for d in all_devices 
                               if d['category'] == '蒸发冷')
        pumps_energy = sum(d['energy'] for d in all_devices 
                         if d['category'] == '循环泵')
        snow_energy = sum(d['energy'] for d in all_devices 
                        if d['category'] == '造雪系统')
        
        # 能耗分析建议
        f.write("【能耗分析建议】\n")
        if total_energy > 0:
            f.write(f"1. 制冷主机系统占比最高 ({chiller_energy/total_energy*100:.1f}%)，"
                   f"是节能优化的重点对象\n")
            f.write(f"2. 蒸发冷系统能耗 {evaporative_energy:.2f} kWh，"
                   f"占比 {evaporative_energy/total_energy*100:.1f}%\n")
            f.write(f"3. 循环泵系统能耗 {pumps_energy:.2f} kWh，"
                   f"占比 {pumps_energy/total_energy*100:.1f}%\n")
            f.write(f"4. 造雪系统能耗 {snow_energy:.2f} kWh，"
                   f"占比 {snow_energy/total_energy*100:.1f}%\n")
            
            # 识别高能耗设备
            high_energy_devices = [d for d in all_devices if d['energy'] > total_energy * 0.1]
            if high_energy_devices:
                f.write(f"\n5. 高能耗设备（占比>10%）:\n")
                for device in high_energy_devices:
                    percentage = device['energy'] / total_energy * 100
                    f.write(f"   - {device['name']}: {device['energy']:.2f} kWh ({percentage:.2f}%)\n")
            
            # 设备开关状态分析
            f.write("\n【设备开关状态分析】\n")
            running_devices = [d for d in all_devices if d['energy'] > 0]
            stopped_devices = [d for d in all_devices if d['energy'] == 0]
            
            f.write(f"运行中设备: {len(running_devices)}台\n")
            f.write(f"已关闭设备: {len(stopped_devices)}台\n\n")
            
            if stopped_devices:
                f.write("已关闭设备列表（建议检查）：\n")
                for device in stopped_devices:
                    f.write(f"  - {device['name']} ({device['category']})\n")
                    f.write(f"    建议：检查设备状态，确认是否为正常关闭或故障停机\n")
            
            # 基于实际状态的设备开闭建议
            f.write("\n【基于实际状态的设备开闭建议】\n")
            
            # 制冷主机建议
            chiller_devices = [d for d in all_devices if d['category'] == '制冷主机']
            chiller_running = [d for d in chiller_devices if d['energy'] > 0]
            chiller_stopped = [d for d in chiller_devices if d['energy'] == 0]
            
            f.write("\n一、制冷主机系统：\n")
            if chiller_running:
                f.write(f"  当前运行：{len(chiller_running)}台\n")
                for d in sorted(chiller_running, key=lambda x: x['energy'], reverse=True):
                    f.write(f"    - {d['name']}: {d['energy']:.2f} kWh\n")
            if chiller_stopped:
                f.write(f"  当前关闭：{len(chiller_stopped)}台\n")
                for d in chiller_stopped:
                    f.write(f"    - {d['name']}: 0 kWh（建议检查设备状态）\n")
            
            # 分析制冷主机运行策略
            if len(chiller_running) >= 2:
                total_chiller_energy = sum(d['energy'] for d in chiller_running)
                f.write(f"\n  运行策略建议：\n")
                f.write(f"    - 当前{len(chiller_running)}台主机运行，总能耗{total_chiller_energy:.2f} kWh\n")
                if len(chiller_running) > 2:
                    f.write(f"    - 建议：在低负荷时段可关闭1-2台主机，预计节省{total_chiller_energy * 0.3:.2f} kWh\n")
                else:
                    f.write(f"    - 建议：当前运行数量合理，保持现状\n")
            
            # 蒸发冷建议
            evaporative_devices = [d for d in all_devices if d['category'] == '蒸发冷']
            evaporative_running = [d for d in evaporative_devices if d['energy'] > 0]
            evaporative_stopped = [d for d in evaporative_devices if d['energy'] == 0]
            
            f.write("\n二、蒸发冷系统：\n")
            if evaporative_running:
                f.write(f"  当前运行：{len(evaporative_running)}台\n")
                for d in sorted(evaporative_running, key=lambda x: x['energy'], reverse=True):
                    f.write(f"    - {d['name']}: {d['energy']:.2f} kWh\n")
            if evaporative_stopped:
                f.write(f"  当前关闭：{len(evaporative_stopped)}台\n")
                for d in evaporative_stopped:
                    f.write(f"    - {d['name']}: 0 kWh\n")
            
            if len(evaporative_stopped) > len(evaporative_running):
                f.write(f"\n  运行策略建议：\n")
                f.write(f"    - 当前{len(evaporative_running)}台运行，{len(evaporative_stopped)}台关闭\n")
                f.write(f"    - 建议：在高温时段可考虑启用部分关闭的蒸发冷设备，提高制冷效率\n")
                f.write(f"    - 注意：需检查关闭设备是否正常，避免故障设备启用\n")
            
            # 循环泵建议
            pump_devices = [d for d in all_devices if d['category'] == '循环泵']
            pump_running = [d for d in pump_devices if d['energy'] > 0]
            pump_stopped = [d for d in pump_devices if d['energy'] == 0]
            
            f.write("\n三、循环泵系统：\n")
            if pump_running:
                f.write(f"  当前运行：{len(pump_running)}台\n")
                for d in sorted(pump_running, key=lambda x: x['energy'], reverse=True):
                    percentage = (d['energy'] / pumps_energy * 100) if pumps_energy > 0 else 0
                    f.write(f"    - {d['name']}: {d['energy']:.2f} kWh ({percentage:.1f}%)\n")
            if pump_stopped:
                f.write(f"  当前关闭：{len(pump_stopped)}台\n")
                for d in pump_stopped:
                    f.write(f"    - {d['name']}: 0 kWh（建议检查设备状态）\n")
            
            if len(pump_running) >= 2:
                f.write(f"\n  运行策略建议：\n")
                f.write(f"    - 当前{len(pump_running)}台泵运行，建议采用变频控制优化能耗\n")
                f.write(f"    - 在低负荷时段可关闭部分循环泵，预计节省20-30%能耗\n")
            
            # 造雪系统建议
            snow_devices = [d for d in all_devices if d['category'] == '造雪系统']
            snow_running = [d for d in snow_devices if d['energy'] > 0]
            snow_stopped = [d for d in snow_devices if d['energy'] == 0]
            
            f.write("\n四、造雪系统：\n")
            if snow_running:
                f.write(f"  当前运行：{len(snow_running)}台\n")
                for d in snow_running:
                    f.write(f"    - {d['name']}: {d['energy']:.2f} kWh\n")
            if snow_stopped:
                f.write(f"  当前关闭：{len(snow_stopped)}台\n")
            
            if snow_running:
                f.write(f"\n  运行策略建议：\n")
                f.write(f"    - 造雪系统正在运行，能耗{snow_energy:.2f} kWh\n")
                f.write(f"    - 建议：在夜间低温时段运行，提高造雪效率，降低能耗\n")
                f.write(f"    - 避免在白天高温时段运行，效率低且能耗高\n")
            
            # 综合优化建议
            f.write("\n【综合设备开闭优化建议】\n")
            f.write("1. 立即行动项：\n")
            f.write("   - 检查所有能耗为0的设备，确认是否为正常关闭或故障\n")
            f.write("   - 对故障设备及时维修，避免影响系统正常运行\n")
            f.write("   - 建立设备运行日志，记录每日开闭状态\n")
            
            f.write("\n2. 短期优化（1周内）：\n")
            f.write("   - 根据负荷情况，调整制冷主机运行数量\n")
            f.write("   - 优化循环泵运行策略，采用变频控制\n")
            f.write("   - 建立分时段运行计划，降低非高峰时段能耗\n")
            
            f.write("\n3. 中期优化（1个月内）：\n")
            f.write("   - 实施设备联动控制，提高系统运行效率\n")
            f.write("   - 建立能耗监控系统，实时跟踪设备状态\n")
            f.write("   - 制定设备轮换运行计划，均衡设备使用\n")
            
            f.write("\n4. 长期优化（3个月以上）：\n")
            f.write("   - 根据历史数据，优化设备开闭策略\n")
            f.write("   - 考虑设备升级改造，提高能效比\n")
            f.write("   - 建立智能控制系统，自动优化设备运行\n")
            
            # 预期节能效果
            if total_energy > 0:
                f.write("\n【预期节能效果】\n")
                f.write("通过优化设备开闭策略，预计可实现以下节能效果：\n")
                f.write(f"  - 优化制冷主机运行：预计节省{chiller_energy * 0.15:.2f} kWh（15%）\n")
                f.write(f"  - 优化循环泵运行：预计节省{pumps_energy * 0.25:.2f} kWh（25%）\n")
                f.write(f"  - 优化蒸发冷运行：预计节省{evaporative_energy * 0.20:.2f} kWh（20%）\n")
                f.write(f"  - 优化造雪系统运行：预计节省{snow_energy * 0.30:.2f} kWh（30%）\n")
                total_savings = chiller_energy * 0.15 + pumps_energy * 0.25 + evaporative_energy * 0.20 + snow_energy * 0.30
                f.write(f"  - 总计预计节省：{total_savings:.2f} kWh（{total_savings/total_energy*100:.2f}%）\n")
        
        f.write("\n" + "=" * 80 + "\n")
        f.write("报告生成时间: " + datetime.now().strftime("%Y-%m-%d %H:%M:%S") + "\n")
        f.write("=" * 80 + "\n")
    
    print(f"[OK] 已保存详细能耗分析报告: {report_path}")


def main():
    parser = argparse.ArgumentParser(description="雪场节能减排系统 - PPO算法")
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
    
    # 自动选择训练文件（优先级：模拟数据 > 实际数据 > 生成新数据）
    print("\n【步骤1】自动选择训练数据文件...")
    data_file = None
    
    # 优先级1：检查是否有2025年模拟数据
    simulated_file = "../energy_data_simulated_2025.json"
    if os.path.exists(simulated_file):
        data_file = simulated_file
        print(f"[OK] 找到模拟数据文件: {simulated_file}")
    
    # 优先级2：检查是否有实际数据文件
    elif os.path.exists("../energy_data_export_20251229_151112.json"):
        data_file = "../energy_data_export_20251229_151112.json"
        print(f"[OK] 找到实际数据文件: {data_file}")
    elif os.path.exists("../energy_data_export_20251214_163709.json"):
        data_file = "../energy_data_export_20251214_163709.json"
        print(f"[OK] 找到实际数据文件: {data_file}")

    
    # 加载或生成数据
    print("\n【步骤2】加载能耗数据...")
    if data_file and os.path.exists(data_file):
        print(f"从文件加载数据: {data_file}")
        file_ext = os.path.splitext(data_file)[1].lower()
        
        if file_ext == '.json':
            # 从JSON文件加载
            with open(data_file, 'r', encoding='utf-8') as f:
                json_data = json.load(f)
            
            # 检查是否是新的数据格式（包含export_info和data字段）
            if 'export_info' in json_data and 'data' in json_data:
                print("检测到实际数据格式，正在转换...")
                data = load_actual_energy_data(data_file)
            else:
                # 旧格式：直接转换为DataFrame
                data = pd.DataFrame(json_data)
                data['date'] = pd.to_datetime(data['date'])
                data['day_of_year'] = data['date'].dt.dayofyear
                data['month'] = data['date'].dt.month
                data['weekday'] = data['date'].dt.weekday
        elif file_ext == '.csv':
            # 从CSV文件加载（向后兼容）
            data = pd.read_csv(data_file)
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
    
    # 检查模型文件是否存在
    model_exists = os.path.exists(args.save_model)
    
    # 创建模型
    print("\n【步骤3】初始化PPO模型...")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"使用设备: {device}")
    
    policy = ActorCritic(obs_dim, act_dim).to(device)
    
    # 如果模型文件存在，直接加载，跳过训练
    if model_exists:
        print(f"[检测] 发现已有模型文件: {args.save_model}")
        try:
            policy.load_state_dict(torch.load(args.save_model, map_location=device))
            print("[OK] 已加载已有模型，跳过训练")
            print("[提示] 如需重新训练，请删除模型文件或使用不同的保存路径")
        except Exception as e:
            print(f"[警告] 加载模型失败: {e}，将重新训练")
            model_exists = False
    
    # 只有在模型不存在时才进行训练
    if not model_exists:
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
    else:
        print("\n[跳过] 模型文件已存在，跳过训练和保存步骤")
    
    # 分析策略（无论是否训练都执行）
    print("\n【步骤6】分析节能策略...")
    policy.eval()  # 确保模型处于评估模式
    strategy_df = analyze_strategy(policy, env, data)
    strategy_df.to_csv(f"{args.results_dir}/strategy_log.csv", index=False, encoding='utf-8-sig')
    print(f"[OK] 策略分析完成，已保存: {args.results_dir}/strategy_log.csv")
    
    # 生成可视化
    print("\n【步骤7】生成可视化图表...")
    visualize_results(data, strategy_df, args.results_dir)
    print("[OK] 可视化图表生成完成")
    
    # 生成报告
    print("\n【步骤8】生成节能策略报告...")
    generate_energy_saving_report(strategy_df, data, args.results_dir, data_file)
    print("[OK] 报告生成完成")
    
    # 生成详细能耗分析报告（如果提供了实际数据文件）
    if data_file and os.path.exists(data_file):
        # 检查是否是实际数据格式
        with open(data_file, 'r', encoding='utf-8') as f:
            json_data = json.load(f)
        if 'export_info' in json_data and 'data' in json_data:
            print("\n【步骤9】生成详细能耗分析报告...")
            generate_detailed_energy_analysis(data_file, args.results_dir)
            print("[OK] 详细分析报告生成完成")
    
    print("\n" + "=" * 60)
    print("所有任务完成！")
    print(f"结果保存在目录: {args.results_dir}")
    print("=" * 60)


if __name__ == "__main__":
    main()
