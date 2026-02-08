"""
混合训练脚本：结合监督学习和强化学习
实现渐进式训练流程：预训练 → 混合训练 → 微调
"""

import os
import json
import numpy as np
import torch
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from dataclasses import dataclass
from typing import Dict, List, Tuple
import time
from datetime import datetime
import sys
import io
import atexit
import signal

# 设置标准输出编码为UTF-8，避免Windows控制台编码错误
if sys.platform == 'win32':
    try:
        sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace', line_buffering=True)
        sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding='utf-8', errors='replace', line_buffering=True)
    except:
        pass  # 如果设置失败，继续执行

# 全局日志文件对象
_log_file = None
_log_file_path = None
_original_stdout = sys.stdout
_original_stderr = sys.stderr

class DualOutput:
    """同时输出到控制台和文件的类"""
    def __init__(self, file_path):
        self.terminal = sys.stdout
        self.log_file = open(file_path, 'w', encoding='utf-8', buffering=1)  # line buffering
        self.log_file_path = file_path
    
    def write(self, message):
        """写入消息到控制台和文件"""
        self.terminal.write(message)
        self.terminal.flush()
        if self.log_file:
            self.log_file.write(message)
            self.log_file.flush()
    
    def flush(self):
        """刷新缓冲区"""
        self.terminal.flush()
        if self.log_file:
            self.log_file.flush()
    
    def close(self):
        """关闭日志文件"""
        if self.log_file:
            self.log_file.flush()
            self.log_file.close()
            self.log_file = None

def setup_logging(save_dir="results"):
    """设置日志记录到文件"""
    global _log_file, _log_file_path
    
    # 创建保存目录
    os.makedirs(save_dir, exist_ok=True)
    
    # 生成日志文件名（带时间戳）
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_file_path = os.path.join(save_dir, f"training_log_{timestamp}.txt")
    _log_file_path = log_file_path
    
    # 创建DualOutput对象
    _log_file = DualOutput(log_file_path)
    
    # 重定向stdout和stderr
    sys.stdout = _log_file
    sys.stderr = _log_file
    
    return log_file_path

def close_logging():
    """关闭日志文件并恢复stdout/stderr"""
    global _log_file, _original_stdout, _original_stderr
    
    if _log_file:
        _log_file.close()
        sys.stdout = _original_stdout
        sys.stderr = _original_stderr
        _log_file = None
        print(f"[日志] 训练日志已保存: {_log_file_path}")

def signal_handler(signum, frame):
    """信号处理函数（用于捕获中断）"""
    print("\n" + "="*60)
    print("[中断] 检测到训练中断信号，正在保存日志...")
    print("="*60)
    close_logging()
    sys.exit(0)

# 注册退出处理函数
atexit.register(close_logging)
# 注册信号处理函数（Windows和Unix都支持）
if sys.platform == 'win32':
    signal.signal(signal.SIGINT, signal_handler)
    signal.signal(signal.SIGTERM, signal_handler)
else:
    signal.signal(signal.SIGINT, signal_handler)
    signal.signal(signal.SIGTERM, signal_handler)
    signal.signal(signal.SIGHUP, signal_handler)

# 定义带flush的print函数
def print_flush(*args, **kwargs):
    """带flush的print函数，确保输出立即显示"""
    print(*args, **kwargs)
    sys.stdout.flush()

from hybrid_network import HybridActorCritic
from simulated_env import SimulatedEnv
from hybrid_loss import compute_hybrid_loss, compute_supervised_loss
from generate_training_data import generate_training_data, generate_training_data_by_day
from load_training_data import load_training_data, normalize_input_features
from validation import validate_all, validate_supervised, validate_rl


@dataclass
class PPOConfig:
    """PPO配置"""
    rollout_steps: int = 512
    num_epochs: int = 10
    mini_batch_size: int = 64
    gamma: float = 0.99
    gae_lambda: float = 0.95
    clip_coef: float = 0.2
    value_coef: float = 0.5
    entropy_coef: float = 0.01
    max_grad_norm: float = 0.5  # 降低梯度裁剪阈值，从1.0降到0.5，防止过大的梯度更新导致不稳定


@dataclass
class TrainingConfig:
    """训练配置"""
    # 数据配置
    data_file: str = "training_data_365days.json"  # 单个文件路径（旧格式）
    data_dir: str = "training_data"  # 数据文件夹路径（新格式，按天存储）
    use_daily_files: bool = True  # 是否使用按天存储格式
    train_ratio: float = 0.8
    
    # 模型配置
    obs_dim: int = 11  # 11维输入：电费峰值、谷值、平值 + 其他8个特征（已删除chiller_count和fcu_count）
    hidden_size: int = 384  # 进一步增加网络容量，从256增加到384，提高模型表达能力，特别是分类任务
    
    # 训练配置（优化：进一步提高预训练轮数，进一步降低学习率，提高训练稳定性）
    pretrain_epochs: int = 10  # 从300增加到500，给模型更多时间学习回归任务，特别是FCU和Chiller
    mixed_epochs: int = 200  # 从150增加到200，给混合训练更多机会改进
    batch_size: int = 64
    learning_rate: float = 3e-5  # 从5e-5进一步降低到3e-5，提高训练稳定性，避免过拟合
    weight_decay: float = 1e-5  # 添加权重衰减，防止过拟合
    
    # PPO配置
    ppo_config: PPOConfig = None
    
    # 损失权重（调整：进一步增加监督学习权重，提高分类准确率）
    alpha_supervised: float = 0.85  # 监督学习权重（从0.7增加到0.85，更依赖监督学习，提高分类准确率）
    beta_rl: float = 0.15            # 强化学习权重（从0.3降到0.15，减少RL对分类任务的干扰）
    gamma_consistency: float = 0.0  # 一致性权重
    
    # 早停配置（增加耐心，给模型更多训练机会）
    early_stop_patience: int = 10   # 从5增加到10，给模型更多机会改进，特别是对于回归任务
    validation_interval: int = 5   # 从3增加到5，减少验证频率，加快训练速度
    use_early_stop: bool = True     # 是否使用早停
    
    # 其他
    device: str = "cuda" if torch.cuda.is_available() else "cpu"
    save_dir: str = "results"
    model_name: str = "hybrid_model.pt"
    best_model_name: str = "best_hybrid_model.pt"  # 最佳模型文件名
    
    def __post_init__(self):
        if self.ppo_config is None:
            self.ppo_config = PPOConfig()


class TrainingDataset(Dataset):
    """训练数据集"""
    
    def __init__(self, data: List[Dict]):
        self.data = data
        # 确保数据中有归一化特征
        self._ensure_normalized_features()
    
    def _ensure_normalized_features(self):
        """确保所有数据都有归一化特征"""
        from load_training_data import normalize_input_features
        
        for record in self.data:
            if 'input_features' not in record:
                if 'input_features_raw' in record:
                    # 新格式：只有原始值，需要归一化
                    record['input_features'] = normalize_input_features(record['input_features_raw']).tolist()
                    if 'raw_values' not in record:
                        record['raw_values'] = record['input_features_raw']
                else:
                    raise ValueError("数据中缺少 input_features 或 input_features_raw")
    
    def __len__(self):
        return len(self.data)
    
    def __getitem__(self, idx):
        sample = self.data[idx]
        # 确保有归一化特征
        if 'input_features' not in sample:
            from load_training_data import normalize_input_features
            sample['input_features'] = normalize_input_features(sample['input_features_raw']).tolist()
        
        # 确保 labels 是字典格式
        labels = sample.get('labels', {})
        if not isinstance(labels, dict):
            raise ValueError(f"labels 必须是字典格式，但得到: {type(labels)}")
        
        return {
            'state': torch.tensor(sample['input_features'], dtype=torch.float32),
            'labels': labels,  # 保持为字典
            'raw_values': sample.get('raw_values', sample.get('input_features_raw', {}))
        }


def compute_gae(buffer, last_state, last_done, model, gamma, gae_lambda, device):
    """计算GAE优势函数"""
    states = torch.stack([torch.tensor(s, dtype=torch.float32) for s in buffer['states']]).to(device)
    rewards = torch.tensor(buffer['rewards'], dtype=torch.float32).to(device)
    dones = torch.tensor(buffer['dones'], dtype=torch.float32).to(device)
    values = torch.tensor(buffer['values'], dtype=torch.float32).to(device)
    
    # 计算最后一个状态的价值
    with torch.no_grad():
        if last_done:
            last_value = torch.zeros(1, device=device)
        else:
            last_state_tensor = torch.tensor(last_state, dtype=torch.float32, device=device).unsqueeze(0)
            # 只需要获取value，不需要actions，直接通过value_head获取
            features = model.shared_encoder(last_state_tensor)
            last_value = model.value_head(features).squeeze(-1).squeeze(0)
    
    # 计算GAE
    advantages = torch.zeros(len(rewards), device=device)
    last_advantage = 0.0
    
    for t in reversed(range(len(rewards))):
        if t == len(rewards) - 1:
            next_value = last_value
            next_non_terminal = 1.0 - float(last_done)
        else:
            next_value = values[t + 1]
            next_non_terminal = 1.0 - dones[t + 1]
        
        delta = rewards[t] + gamma * next_value * next_non_terminal - values[t]
        last_advantage = delta + gamma * gae_lambda * next_non_terminal * last_advantage
        advantages[t] = last_advantage
    
    returns = advantages + values
    
    # 改进的优势函数归一化：使用更稳定的归一化方法
    # 1. 先检查是否有足够的方差
    adv_std = advantages.std()
    if adv_std > 1e-6:  # 只有当标准差足够大时才归一化
        advantages = (advantages - advantages.mean()) / adv_std
    else:
        # 如果方差太小，只做中心化，不做缩放
        advantages = advantages - advantages.mean()
    
    # 2. 对优势函数进行裁剪，防止极端值
    advantages = torch.clamp(advantages, -10.0, 10.0)
    
    return advantages.cpu().numpy(), returns.cpu().numpy()


def collect_rollout(env, model, buffer, rollout_steps, device):
    """收集经验数据"""
    buffer_reset = {
        'states': [],
        'actions': {'fcu_count': [], 'chiller_count': [], 'temp': [], 'cop': []},
        'rewards': [],
        'log_probs': [],
        'values': [],
        'dones': [],
        'labels': []
    }
    
    state = env.reset()
    rollout_reward = 0.0
    
    # 每100步输出一次进度
    progress_interval = max(1, rollout_steps // 10)  # 至少输出10次进度
    
    for step in range(rollout_steps):
        if step % progress_interval == 0 and step > 0:
            print_flush(f"  收集进度: {step}/{rollout_steps} ({100*step/rollout_steps:.1f}%)")
        state_tensor = torch.tensor(state, dtype=torch.float32, device=device).unsqueeze(0)
        
        with torch.no_grad():
            actions, log_prob, value = model.act(state_tensor, mode='rl')
        
        # 获取标签（如果有）
        labels = env.get_current_labels()
        
        # 约束动作值到范围内（双重保险）
        fcu_val = actions['fcu_count'].cpu().item() if torch.is_tensor(actions['fcu_count']) else actions['fcu_count']
        chiller_val = actions['chiller_count'].cpu().item() if torch.is_tensor(actions['chiller_count']) else actions['chiller_count']
        temp_val = actions['temp'].cpu().item() if torch.is_tensor(actions['temp']) else actions['temp']
        cop_val = actions['cop'].cpu().item() if torch.is_tensor(actions['cop']) else actions['cop']
        
        # 强制约束到范围内
        fcu_val = int(np.clip(fcu_val, 0, 82))
        chiller_val = int(np.clip(chiller_val, 0, 5))
        temp_val = float(np.clip(temp_val, -8.0, -2.0))
        cop_val = float(np.clip(cop_val, 2.1, 100.0))
        
        # 构建约束后的动作字典
        constrained_actions = {
            'fcu_count': fcu_val,
            'chiller_count': chiller_val,
            'temp': temp_val,
            'cop': cop_val
        }
        
        # 环境执行动作（环境内部也会再次约束）
        next_state, reward, done, info = env.step(constrained_actions)
        rollout_reward += reward
        
        # 奖励归一化：将奖励缩放到合理范围（-10到10），防止奖励过大导致训练不稳定
        # 如果奖励绝对值过大，进行tanh缩放（进一步降低奖励范围）
        if abs(reward) > 10.0:
            reward_normalized = 10.0 * np.tanh(reward / 10.0)
        else:
            reward_normalized = reward
        
        # 存储经验（使用归一化后的奖励，防止训练不稳定）
        buffer_reset['states'].append(state)
        buffer_reset['actions']['fcu_count'].append(fcu_val)
        buffer_reset['actions']['chiller_count'].append(chiller_val)
        buffer_reset['actions']['temp'].append(temp_val)
        buffer_reset['actions']['cop'].append(cop_val)
        buffer_reset['rewards'].append(reward_normalized)
        buffer_reset['log_probs'].append(log_prob.cpu().item())
        buffer_reset['values'].append(value.cpu().item())
        buffer_reset['dones'].append(done)
        if labels:
            buffer_reset['labels'].append(labels)
        
        state = next_state
        if done:
            state = env.reset()
    
    return buffer_reset, state, rollout_reward


def train_supervised_pretrain(model, dataloader, optimizer, device, epochs, val_data=None):
    """
    监督学习预训练（优化：使用动态学习率调度 + Warmup）
    
    Args:
        model: 模型
        dataloader: 数据加载器
        optimizer: 优化器
        device: 设备
        epochs: 训练轮数
        val_data: 验证数据（用于ReduceLROnPlateau，可选）
    """
    print("\n" + "="*60)
    print("阶段1：监督学习预训练")
    print("="*60)
    
    model.train()
    
    # 保存原始学习率（用于恢复）
    original_lrs = [group['lr'] for group in optimizer.param_groups]
    
    # 预训练阶段使用更小的学习率（主学习率的0.5倍）
    pretrain_lr_ratio = 0.5
    for i, param_group in enumerate(optimizer.param_groups):
        param_group['lr'] = original_lrs[i] * pretrain_lr_ratio
    
    print(f"[预训练] 使用学习率: {original_lrs[0] * pretrain_lr_ratio:.2e}（主学习率的{pretrain_lr_ratio}倍）")
    
    # 方案1：动态学习率调度
    # 如果有验证数据，使用ReduceLROnPlateau（根据验证损失动态调整）
    # 否则使用CosineAnnealingLR（平滑衰减）
    if val_data is not None and len(val_data) > 0:
        # 使用ReduceLROnPlateau：根据验证损失动态调整学习率
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode='min', factor=0.7, patience=15, 
            verbose=True, min_lr=[lr * 0.01 for lr in original_lrs],
            threshold=0.01, threshold_mode='rel'
        )
        use_plateau = True
        print("[调度器] 使用ReduceLROnPlateau（根据验证损失动态调整）")
    else:
        # 使用CosineAnnealingLR：平滑衰减
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=epochs, eta_min=original_lrs[0] * 0.01
        )
        use_plateau = False
        print("[调度器] 使用CosineAnnealingLR（平滑衰减）")
    
    # Warmup阶段：前10%的epoch逐步提高学习率
    warmup_epochs = max(1, int(epochs * 0.1))
    warmup_lrs = [lr * pretrain_lr_ratio for lr in original_lrs]
    target_lrs = [lr * pretrain_lr_ratio for lr in original_lrs]
    
    best_val_loss = float('inf')
    val_losses = []
    
    for epoch in range(epochs):
        # Warmup阶段：逐步提高学习率
        if epoch < warmup_epochs:
            warmup_ratio = (epoch + 1) / warmup_epochs
            for i, param_group in enumerate(optimizer.param_groups):
                param_group['lr'] = warmup_lrs[i] * warmup_ratio
        
        epoch_loss = 0.0
        num_batches = 0
        
        for batch in dataloader:
            states = batch['state'].to(device)
            labels_list = batch['labels']
            
            # 确保 labels_list 是列表
            if not isinstance(labels_list, list):
                raise ValueError(f"labels_list 必须是列表，但得到: {type(labels_list)}, 值: {labels_list}")
            
            # 前向传播（只使用监督学习分支）
            outputs = model(states, mode='supervised')
            
            # 计算损失（对每个样本）
            batch_loss = 0.0
            for i, labels in enumerate(labels_list):
                # 确保 labels 是字典
                if not isinstance(labels, dict):
                    raise ValueError(f"labels[{i}] 必须是字典，但得到: {type(labels)}, 值: {labels}")
                
                # 确保标签值在范围内
                # 注意：fcu_count范围是0-81（82类），chiller_count范围是0-5（6类）
                labels_constrained = {
                    'fcu_count': int(np.clip(labels['fcu_count'], 0, 81)),  # 82类对应0-81
                    'chiller_count': int(np.clip(labels['chiller_count'], 0, 5)),  # 6类对应0-5
                    'temp': float(np.clip(labels['temp'], -8.0, -2.0)),
                    'cop': float(max(labels['cop'], 2.1))  # COP必须>2.1
                }
                
                sample_outputs = {
                    'fcu_mean': outputs['fcu_mean'][i:i+1],
                    'fcu_std': outputs['fcu_std'][i:i+1],
                    'chiller_mean': outputs['chiller_mean'][i:i+1],
                    'chiller_std': outputs['chiller_std'][i:i+1],
                    'temp_mean': outputs['temp_mean'][i:i+1],
                    'temp_std': outputs['temp_std'][i:i+1],
                    'cop_mean': outputs['cop_mean'][i:i+1],
                    'cop_std': outputs['cop_std'][i:i+1]
                }
                loss, _ = compute_supervised_loss(sample_outputs, labels_constrained, device)
                batch_loss += loss
            
            batch_loss = batch_loss / len(labels_list)
            
            # 反向传播
            optimizer.zero_grad()
            batch_loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 0.5)
            optimizer.step()
            
            epoch_loss += batch_loss.item()
            num_batches += 1
        
        avg_loss = epoch_loss / num_batches if num_batches > 0 else 0.0
        
        # 验证（用于ReduceLROnPlateau）
        if use_plateau and val_data is not None and len(val_data) > 0 and (epoch + 1) % 5 == 0:
            model.eval()
            val_loss = 0.0
            val_count = 0
            with torch.no_grad():
                val_sample = val_data[:min(50, len(val_data))]  # 使用前50个样本快速验证
                for sample in val_sample:
                    if 'input_features_raw' in sample:
                        normalized = normalize_input_features(sample['input_features_raw'])
                        state = torch.tensor(normalized, dtype=torch.float32, device=device).unsqueeze(0)
                        outputs = model(state, mode='supervised')
                        labels = sample.get('labels', {})
                        if labels:
                            labels_constrained = {
                                'fcu_count': float(np.clip(labels.get('fcu_count', 0), 0, 81)),
                                'chiller_count': float(np.clip(labels.get('chiller_count', 0), 0, 5)),
                                'temp': float(np.clip(labels.get('temp', -3.0), -8.0, -2.0)),
                                'cop': float(max(labels.get('cop', 3.0), 2.1))
                            }
                            sample_outputs = {
                                'fcu_mean': outputs['fcu_mean'],
                                'fcu_std': outputs['fcu_std'],
                                'chiller_mean': outputs['chiller_mean'],
                                'chiller_std': outputs['chiller_std'],
                                'temp_mean': outputs['temp_mean'],
                                'temp_std': outputs['temp_std'],
                                'cop_mean': outputs['cop_mean'],
                                'cop_std': outputs['cop_std']
                            }
                            loss, _ = compute_supervised_loss(sample_outputs, labels_constrained, device)
                            val_loss += loss.item()
                            val_count += 1
            model.train()
            
            if val_count > 0:
                avg_val_loss = val_loss / val_count
                val_losses.append(avg_val_loss)
                # 更新学习率（ReduceLROnPlateau）
                scheduler.step(avg_val_loss)
                if avg_val_loss < best_val_loss:
                    best_val_loss = avg_val_loss
        else:
            # 更新学习率（CosineAnnealingLR或其他）
            if not use_plateau:
                scheduler.step()
        
        # 打印信息
        if (epoch + 1) % 10 == 0:
            current_lrs = [group['lr'] for group in optimizer.param_groups]
            lr_str = f"{current_lrs[0]:.2e}"
            if len(current_lrs) > 1:
                lr_str += f" (FCU/Chiller: {current_lrs[1]:.2e})"
            print_flush(f"Epoch {epoch+1}/{epochs} | 平均损失: {avg_loss:.4f} | 学习率: {lr_str}")
            if use_plateau and val_losses:
                print_flush(f"  | 验证损失: {val_losses[-1]:.4f} (最佳: {best_val_loss:.4f})")
    
    # 恢复主学习率
    for i, param_group in enumerate(optimizer.param_groups):
        param_group['lr'] = original_lrs[i]
    print_flush(f"[预训练] 恢复主学习率")
    for i, lr in enumerate(original_lrs):
        if i == 0:
            print_flush(f"  共享编码器: {lr:.2e}")
        elif i == 1:
            print_flush(f"  FCU输出头: {lr:.2e}")
        elif i == 2:
            print_flush(f"  Chiller输出头: {lr:.2e}")
        else:
            print_flush(f"  其他部分: {lr:.2e}")
    print_flush("[完成] 监督学习预训练完成")


def compute_validation_score(supervised_results: Dict, rl_results: Dict) -> float:
    """
    计算综合验证分数（用于早停判断）
    
    Args:
        supervised_results: 监督学习验证结果
        rl_results: 强化学习验证结果
    
    Returns:
        score: 综合分数（越高越好）
    """
    # 监督学习指标（准确率越高越好）
    sup_score = (
        supervised_results.get('fcu_accuracy', 0.0) * 0.25 +
        supervised_results.get('chiller_accuracy', 0.0) * 0.30 +
        (1.0 - min(supervised_results.get('temp_mae', 10.0) / 10.0, 1.0)) * 0.25 +  # MAE越小越好，转换为0-1分数
        (1.0 - min(supervised_results.get('cop_mae', 5.0) / 5.0, 1.0)) * 0.20
    )
    
    # 强化学习指标（平均奖励越高越好，归一化到0-1）
    # 奖励尺度已降低，假设平均奖励范围在-20到20之间（从-100到100调整）
    rl_reward = rl_results.get('mean_reward', 0.0)
    rl_score = (rl_reward + 20.0) / 40.0  # 归一化到0-1（从200.0调整到40.0）
    rl_score = max(0.0, min(1.0, rl_score))  # 限制在0-1范围内
    
    # 综合分数（监督学习60%，强化学习40%）
    total_score = sup_score * 0.6 + rl_score * 0.4
    
    return total_score


def train_mixed(model, env, optimizer, cfg, device, val_data=None, val_env=None):
    """
    混合训练（合并了原来的阶段2和阶段3）
    动态调整监督学习和强化学习的权重（改进：前期更依赖监督学习，提高稳定性）：
    - 前期：alpha=0.6, beta=0.4（监督学习主导，提高稳定性）
    - 中期：alpha=0.5, beta=0.5（平衡学习）
    - 后期：alpha=0.4, beta=0.6（强化学习增强，但仍保持监督学习指导）
    
    Args:
        model: 模型
        env: 训练环境
        optimizer: 优化器
        cfg: 训练配置
        device: 设备
        val_data: 验证数据（用于早停，可选）
        val_env: 验证环境（用于早停，可选）
    """
    print_flush("\n" + "="*60)
    print_flush("阶段2：混合训练（监督学习 + 强化学习，动态权重调整）")
    if cfg.use_early_stop:
        print_flush(f"早停机制：每{cfg.validation_interval}轮验证一次，{cfg.early_stop_patience}轮无改进则提前结束")
    print_flush("="*60)
    
    model.train()
    
    # 早停相关变量
    best_score = float('-inf')
    best_epoch = -1
    patience_counter = 0
    best_model_path = os.path.join(cfg.save_dir, cfg.best_model_name)
    
    # 方案1：动态学习率调度（混合训练阶段）
    # 使用ReduceLROnPlateau根据验证分数动态调整学习率
    original_lrs = [group['lr'] for group in optimizer.param_groups]
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='max', factor=0.8, patience=8, 
        verbose=True, min_lr=[lr * 0.01 for lr in original_lrs],
        threshold=0.001, threshold_mode='rel'
    )
    print_flush("[调度器] 混合训练使用ReduceLROnPlateau（根据验证分数动态调整）")
    
    # 定义权重调整策略
    total_epochs = cfg.mixed_epochs
    early_epochs = int(total_epochs * 0.33)  # 前33%：平衡学习
    mid_epochs = int(total_epochs * 0.33)     # 中33%：逐渐偏向强化学习
    # 后34%：强化学习主导
    
    for epoch in range(cfg.mixed_epochs):
        # 动态计算权重（调整：更依赖监督学习，提高分类准确率）
        if epoch < early_epochs:
            # 前期：更依赖监督学习（提高分类准确率）
            alpha = 0.9  # 从0.8增加到0.9，更依赖监督学习，提高分类准确率
            beta = 0.1   # 从0.2降到0.1
            use_labels = True
            phase = "监督学习主导"
        elif epoch < early_epochs + mid_epochs:
            # 中期：逐渐平衡，但仍以监督学习为主
            progress = (epoch - early_epochs) / mid_epochs
            alpha = 0.9 - 0.15 * progress  # 0.9 -> 0.75（保持较高监督学习权重）
            beta = 0.1 + 0.15 * progress   # 0.1 -> 0.25
            use_labels = True
            phase = "平衡学习"
        else:
            # 后期：逐渐偏向强化学习，但仍保持较高监督学习权重
            alpha = 0.75  # 从0.6增加到0.75，保持较高监督学习权重
            beta = 0.25   # 从0.4降到0.25
            use_labels = True  # 保持使用标签，提供稳定指导
            phase = "强化学习增强"
        
        # 收集经验数据
        print_flush(f"Epoch {epoch+1}/{cfg.mixed_epochs} - 开始收集经验数据（rollout_steps={cfg.ppo_config.rollout_steps}）...")
        buffer, last_state, rollout_reward = collect_rollout(
            env, model, None, cfg.ppo_config.rollout_steps, device
        )
        print_flush(f"Epoch {epoch+1}/{cfg.mixed_epochs} - 经验数据收集完成，开始训练...")
        
        # 计算GAE
        last_done = buffer['dones'][-1] if buffer['dones'] else False
        advantages, returns = compute_gae(
            buffer, last_state, last_done, model,
            cfg.ppo_config.gamma, cfg.ppo_config.gae_lambda, device
        )
        
        # 转换为tensor
        states_tensor = torch.stack([torch.tensor(s, dtype=torch.float32) for s in buffer['states']]).to(device)
        actions_tensor = {
            'fcu_count': torch.tensor(buffer['actions']['fcu_count'], dtype=torch.long, device=device),
            'chiller_count': torch.tensor(buffer['actions']['chiller_count'], dtype=torch.long, device=device),
            'temp': torch.tensor(buffer['actions']['temp'], dtype=torch.float32, device=device),
            'cop': torch.tensor(buffer['actions']['cop'], dtype=torch.float32, device=device)
        }
        old_log_probs = torch.tensor(buffer['log_probs'], dtype=torch.float32).to(device)
        advantages_tensor = torch.tensor(advantages, dtype=torch.float32).to(device)
        returns_tensor = torch.tensor(returns, dtype=torch.float32).to(device)
        
        # 准备标签（根据阶段决定是否使用）
        labels_batch = buffer['labels'] if (buffer['labels'] and use_labels) else None
        
        # PPO更新（多个epoch）
        for ppo_epoch in range(cfg.ppo_config.num_epochs):
            # 随机打乱
            indices = torch.randperm(len(states_tensor))
            
            # Mini-batch更新
            for i in range(0, len(states_tensor), cfg.ppo_config.mini_batch_size):
                batch_idx = indices[i:i+cfg.ppo_config.mini_batch_size]
                
                batch_states = states_tensor[batch_idx]
                batch_actions = {
                    'fcu_count': actions_tensor['fcu_count'][batch_idx],
                    'chiller_count': actions_tensor['chiller_count'][batch_idx],
                    'temp': actions_tensor['temp'][batch_idx],
                    'cop': actions_tensor['cop'][batch_idx]
                }
                batch_old_log_probs = old_log_probs[batch_idx]
                batch_advantages = advantages_tensor[batch_idx]
                batch_returns = returns_tensor[batch_idx]
                
                # 准备标签（如果有且使用）
                batch_labels = None
                if labels_batch:
                    batch_labels = {key: [labels_batch[j][key] for j in batch_idx.cpu().numpy()] 
                                  for key in labels_batch[0].keys()}
                
                # 计算混合损失（使用动态权重）
                loss, loss_details = compute_hybrid_loss(
                    model, batch_states, batch_actions, batch_old_log_probs,
                    batch_advantages, batch_returns, batch_labels, cfg.ppo_config,
                    alpha=alpha,
                    beta=beta,
                    gamma=cfg.gamma_consistency
                )
                
                # 反向传播
                optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.ppo_config.max_grad_norm)
                optimizer.step()
        
        # 早停机制：定期验证
        should_validate = cfg.use_early_stop and val_data is not None and val_env is not None
        if should_validate and (epoch + 1) % cfg.validation_interval == 0:
            print_flush(f"\n[验证] Epoch {epoch+1}/{cfg.mixed_epochs} - 开始验证...")
            model.eval()
            
            # 快速验证（使用部分验证数据）
            val_sample_size = min(100, len(val_data))  # 使用前100个样本进行快速验证
            val_sample = val_data[:val_sample_size]
            
            # 监督学习验证
            sup_results = validate_supervised(model, val_sample, device)
            
            # 强化学习验证（使用较少的episode）
            rl_results = validate_rl(model, val_env, device, num_episodes=5)
            
            # 计算综合分数
            current_score = compute_validation_score(sup_results, rl_results)
            
            # 判断是否改进
            is_better = current_score > best_score
            if is_better:
                print_flush(f"[验证] [改进] 发现更好的模型！分数: {current_score:.4f} > {best_score:.4f}")
                best_score = current_score
                best_epoch = epoch + 1
                patience_counter = 0
                
                # 保存最佳模型
                torch.save(model.state_dict(), best_model_path)
                print_flush(f"[验证] [保存] 已保存最佳模型: {best_model_path}")
            else:
                patience_counter += 1
                print_flush(f"[验证] [警告] 未改进。当前分数: {current_score:.4f} <= 最佳分数: {best_score:.4f}")
                print_flush(f"[验证] 耐心计数: {patience_counter}/{cfg.early_stop_patience}")
            
            # 方案1：根据验证分数动态调整学习率
            scheduler.step(current_score)
            current_lrs = [group['lr'] for group in optimizer.param_groups]
            if len(current_lrs) > 1:
                print_flush(f"[学习率] 共享: {current_lrs[0]:.2e}, FCU/Chiller: {current_lrs[1]:.2e}")
            else:
                print_flush(f"[学习率] {current_lrs[0]:.2e}")
            
            # 早停判断
            if patience_counter >= cfg.early_stop_patience:
                print_flush(f"\n[早停] [停止] 已连续{cfg.early_stop_patience}轮未改进，提前结束训练")
                print_flush(f"[早停] 最佳模型在 Epoch {best_epoch}，分数: {best_score:.4f}")
                print_flush(f"[早停] 最佳模型已保存: {best_model_path}")
                break
            
            model.train()
        
        # 常规训练日志（每个epoch都输出，但每10个epoch输出详细信息）
        if (epoch + 1) % 10 == 0:
            print_flush(f"Epoch {epoch+1}/{cfg.mixed_epochs} [{phase}] | "
                  f"权重: α={alpha:.2f}, β={beta:.2f} | "
                  f"总损失: {loss_details['total']:.4f} | "
                  f"监督损失: {loss_details.get('supervised_loss', 0):.4f} | "
                  f"RL损失: {loss_details.get('rl_loss', 0):.4f} | "
                  f"平均奖励: {rollout_reward/cfg.ppo_config.rollout_steps:.2f}")
        else:
            # 每个epoch至少输出简单进度
            print_flush(f"Epoch {epoch+1}/{cfg.mixed_epochs} [{phase}] | 总损失: {loss_details['total']:.4f}")
    
    print_flush("[完成] 混合训练完成")
    if cfg.use_early_stop and best_epoch > 0:
        print_flush(f"[统计] 训练统计：最佳模型在 Epoch {best_epoch}，分数: {best_score:.4f}")


def main():
    """主训练函数"""
    # 配置
    cfg = TrainingConfig()
    device = torch.device(cfg.device)
    
    # 创建保存目录
    os.makedirs(cfg.save_dir, exist_ok=True)
    
    # 设置日志记录（必须在所有print之前）
    log_file_path = setup_logging(cfg.save_dir)
    print("="*60)
    print("混合训练：监督学习 + 强化学习")
    print("="*60)
    print(f"[日志] 训练日志将保存到: {log_file_path}")
    print(f"使用设备: {device}")
    
    try:
        # 步骤1：生成或加载训练数据
        print("\n【步骤1】准备训练数据...")
        script_dir = os.path.dirname(__file__)
        
        if cfg.use_daily_files:
            # 使用按天存储格式
            data_dir = os.path.join(script_dir, cfg.data_dir)
            
            if not os.path.exists(data_dir) or not os.listdir(data_dir):
                print(f"数据文件夹不存在或为空，开始按天生成数据...")
                generate_training_data_by_day(days=365, start_date="2024-01-01", output_dir=cfg.data_dir)
            
            # 从文件夹加载所有数据
            training_data = load_training_data(data_dir)
        else:
            # 使用单个文件格式（旧格式）
            data_file = os.path.join(script_dir, cfg.data_file)
            
            if not os.path.exists(data_file):
                print(f"数据文件不存在，开始生成...")
                generate_training_data(days=365, output_file=cfg.data_file)
            
            # 从文件加载数据
            training_data = load_training_data(data_file)
        
        print(f"[完成] 加载训练数据完成，共 {len(training_data)} 个样本")
        
        # 划分训练集和验证集
        train_size = int(len(training_data) * cfg.train_ratio)
        train_data = training_data[:train_size]
        val_data = training_data[train_size:]
        
        print(f"训练集: {len(train_data)} 样本")
        print(f"验证集: {len(val_data)} 样本")
        
        # 步骤2：创建模型
        print("\n【步骤2】创建模型...")
        model = HybridActorCritic(obs_dim=cfg.obs_dim, hidden_size=cfg.hidden_size).to(device)
        
        # 方案2：任务特定的学习率（多任务学习）
        # 分离不同部分的参数，为FCU/Chiller输出头使用更小的学习率
        shared_params = []
        fcu_params = []
        chiller_params = []
        other_params = []
        
        for name, param in model.named_parameters():
            if 'shared_encoder' in name:
                shared_params.append(param)
            elif 'fcu' in name.lower() and ('mean_head' in name or 'std_head' in name):
                fcu_params.append(param)
            elif 'chiller' in name.lower() and ('mean_head' in name or 'std_head' in name):
                chiller_params.append(param)
            else:
                other_params.append(param)
        
        # 创建优化器，为不同部分设置不同的学习率
        # FCU和Chiller使用更小的学习率（0.5倍），因为它们是最困难的任务
        optimizer = optim.Adam([
            {'params': shared_params, 'lr': cfg.learning_rate, 'weight_decay': cfg.weight_decay},
            {'params': fcu_params, 'lr': cfg.learning_rate * 0.5, 'weight_decay': cfg.weight_decay},  # FCU使用更小学习率
            {'params': chiller_params, 'lr': cfg.learning_rate * 0.5, 'weight_decay': cfg.weight_decay},  # Chiller使用更小学习率
            {'params': other_params, 'lr': cfg.learning_rate, 'weight_decay': cfg.weight_decay}
        ], eps=1e-5)
        
        print(f"[完成] 模型创建完成")
        print(f"[学习率] 共享编码器: {cfg.learning_rate:.2e}")
        print(f"[学习率] FCU输出头: {cfg.learning_rate * 0.5:.2e} (0.5倍)")
        print(f"[学习率] Chiller输出头: {cfg.learning_rate * 0.5:.2e} (0.5倍)")
        print(f"[学习率] 其他部分: {cfg.learning_rate:.2e}")
        
        # 步骤3：创建数据加载器（用于监督学习预训练）
        print("\n【步骤3】创建数据加载器...")
        train_dataset = TrainingDataset(train_data)
        
        # 自定义 collate_fn 以正确处理 labels 字典
        def collate_fn(batch):
            """自定义批处理函数，正确处理 labels 字典"""
            states = torch.stack([item['state'] for item in batch])
            labels = [item['labels'] for item in batch]  # 保持为列表，不合并
            raw_values = [item['raw_values'] for item in batch]
            return {
                'state': states,
                'labels': labels,  # 保持为列表
                'raw_values': raw_values
            }
        
        train_dataloader = DataLoader(train_dataset, batch_size=cfg.batch_size, shuffle=True, collate_fn=collate_fn)
        print("[完成] 数据加载器创建完成")
        
        # 步骤4：创建模拟环境（用于强化学习）
        print("\n【步骤4】创建模拟环境...")
        train_env = SimulatedEnv(train_data)
        val_env = SimulatedEnv(val_data)
        print("[完成] 模拟环境创建完成")
        
        # 步骤5：监督学习预训练（传入验证数据用于动态学习率调度）
        print("\n【步骤5】监督学习预训练...")
        train_supervised_pretrain(model, train_dataloader, optimizer, device, cfg.pretrain_epochs, val_data=val_data)
        
        # 步骤6：混合训练（包含动态权重调整，合并了原来的阶段2和阶段3）
        train_mixed(model, train_env, optimizer, cfg, device, val_data=val_data, val_env=val_env)
        
        # 加载最佳模型（如果使用了早停）
        best_model_path = os.path.join(cfg.save_dir, cfg.best_model_name)
        if cfg.use_early_stop and os.path.exists(best_model_path):
            print(f"\n【加载最佳模型】从 {best_model_path} 加载最佳模型权重...")
            model.load_state_dict(torch.load(best_model_path, map_location=device))
            print("[完成] 最佳模型权重已加载")
        
        # 步骤7：综合验证
        print("\n【步骤7】综合验证...")
        validation_results = validate_all(model, val_data, val_env, device)
        
        # 保存验证结果
        validation_file = os.path.join(cfg.save_dir, "validation_results.json")
        import json
        with open(validation_file, 'w', encoding='utf-8') as f:
            json.dump(validation_results, f, ensure_ascii=False, indent=2, default=str)
        print(f"[完成] 验证结果已保存: {validation_file}")
        
        # 步骤8：保存模型
        print("\n【步骤8】保存模型...")
        model_path = os.path.join(cfg.save_dir, cfg.model_name)
        torch.save(model.state_dict(), model_path)
        print(f"[完成] 模型已保存: {model_path}")
        
        print("\n" + "="*60)
        print("训练完成！")
        print("="*60)
        print(f"[日志] 训练日志已保存: {log_file_path}")
    
    except KeyboardInterrupt:
        print("\n" + "="*60)
        print("[中断] 用户中断训练")
        print("="*60)
        print(f"[日志] 训练日志已保存: {log_file_path}")
        raise  # 重新抛出异常，让atexit处理
    
    except Exception as e:
        print("\n" + "="*60)
        print(f"[错误] 训练过程中发生错误: {e}")
        print("="*60)
        import traceback
        traceback.print_exc()
        print(f"[日志] 训练日志已保存: {log_file_path}")
        raise  # 重新抛出异常
    
    finally:
        # 确保日志被保存
        close_logging()


if __name__ == "__main__":
    main()

