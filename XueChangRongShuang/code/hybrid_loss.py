"""
混合损失函数：结合监督学习和强化学习损失
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from typing import Dict, Tuple


def compute_supervised_loss(model_outputs: Dict, labels: Dict, device: torch.device) -> Tuple[torch.Tensor, Dict]:
    """
    计算监督学习损失（支持batch输入）
    
    Args:
        model_outputs: 模型输出（监督学习分支），batch_size x ...
        labels: 标签字典 {'fcu_count', 'chiller_count', 'temp', 'cop'}
                可以是单个样本（标量/单个值）或batch（列表/tensor）
    
    Returns:
        total_loss: 总监督损失
        loss_details: 各任务损失详情
    """
    # 检查labels是否为batch格式（列表或tensor）
    is_batch = False
    batch_size = 1
    if isinstance(labels['fcu_count'], (list, torch.Tensor, np.ndarray)):
        if isinstance(labels['fcu_count'], list):
            batch_size = len(labels['fcu_count'])
        elif isinstance(labels['fcu_count'], torch.Tensor):
            batch_size = labels['fcu_count'].shape[0]
        elif isinstance(labels['fcu_count'], np.ndarray):
            batch_size = labels['fcu_count'].shape[0]
        is_batch = batch_size > 1
    
    # 1. 冷风机数损失（回归任务，使用Huber Loss + MSE Loss组合）
    fcu_count = labels['fcu_count']
    # 转换为tensor并处理batch（回归任务使用float）
    if isinstance(fcu_count, list):
        fcu_count = torch.tensor(fcu_count, dtype=torch.float32, device=device)
    elif isinstance(fcu_count, np.ndarray):
        fcu_count = torch.tensor(fcu_count, dtype=torch.float32, device=device)
    elif isinstance(fcu_count, torch.Tensor):
        fcu_count = fcu_count.to(device).float()
    else:
        # 单个值
        fcu_count = torch.tensor([float(fcu_count)], dtype=torch.float32, device=device)
    
    # 获取预测值（mean）
    fcu_mean = model_outputs['fcu_mean']
    if fcu_mean.dim() == 0:
        fcu_mean = fcu_mean.unsqueeze(0)
    if fcu_count.shape[0] != fcu_mean.shape[0]:
        if fcu_mean.shape[0] == 1:
            fcu_count = fcu_count[:1] if fcu_count.shape[0] > 0 else fcu_count
        else:
            fcu_count = fcu_count[:fcu_mean.shape[0]]
    
    # 使用均值而不是采样，减少随机性并降低损失值
    fcu_pred = model_outputs['fcu_mean']
    # 强制约束到[0, 82]
    fcu_pred = torch.clamp(fcu_pred, 0.0, 82.0)
    
    # 使用Huber Loss + MSE Loss组合，提高回归准确率
    fcu_huber_loss = F.smooth_l1_loss(fcu_pred, fcu_count, beta=0.5)  # 从0.3增加到0.5，对较大误差更敏感
    fcu_mse_loss = F.mse_loss(fcu_pred, fcu_count)
    # 组合损失：60% Huber + 40% MSE（增加MSE权重，对大误差更敏感）
    fcu_combined_loss = 0.6 * fcu_huber_loss + 0.4 * fcu_mse_loss
    
    # 约束惩罚：FCU必须在[0, 82]范围内（进一步提高惩罚系数）
    fcu_constraint_penalty = (
        torch.mean(torch.clamp(-fcu_pred, min=0)) * 2.0 +  # 从1.0增加到2.0
        torch.mean(torch.clamp(fcu_pred - 82.0, min=0)) * 2.0  # 从1.0增加到2.0
    )
    fcu_loss = fcu_combined_loss + fcu_constraint_penalty
    
    # 2. 制冷主机数损失（回归任务，使用Huber Loss + MSE Loss组合）
    chiller_count = labels['chiller_count']
    # 转换为tensor并处理batch（回归任务使用float）
    if isinstance(chiller_count, list):
        chiller_count = torch.tensor(chiller_count, dtype=torch.float32, device=device)
    elif isinstance(chiller_count, np.ndarray):
        chiller_count = torch.tensor(chiller_count, dtype=torch.float32, device=device)
    elif isinstance(chiller_count, torch.Tensor):
        chiller_count = chiller_count.to(device).float()
    else:
        # 单个值
        chiller_count = torch.tensor([float(chiller_count)], dtype=torch.float32, device=device)
    
    # 获取预测值（mean）
    chiller_mean = model_outputs['chiller_mean']
    if chiller_mean.dim() == 0:
        chiller_mean = chiller_mean.unsqueeze(0)
    if chiller_count.shape[0] != chiller_mean.shape[0]:
        if chiller_mean.shape[0] == 1:
            chiller_count = chiller_count[:1] if chiller_count.shape[0] > 0 else chiller_count
        else:
            chiller_count = chiller_count[:chiller_mean.shape[0]]
    
    # 使用均值而不是采样，减少随机性并降低损失值
    chiller_pred = model_outputs['chiller_mean']
    # 强制约束到[0, 5]
    chiller_pred = torch.clamp(chiller_pred, 0.0, 5.0)
    
    # 使用Huber Loss + MSE Loss组合，提高回归准确率
    chiller_huber_loss = F.smooth_l1_loss(chiller_pred, chiller_count, beta=0.3)
    chiller_mse_loss = F.mse_loss(chiller_pred, chiller_count)
    # 组合损失：60% Huber + 40% MSE（增加MSE权重）
    chiller_combined_loss = 0.6 * chiller_huber_loss + 0.4 * chiller_mse_loss
    
    # 约束惩罚：Chiller必须在[0, 5]范围内（进一步提高惩罚系数）
    chiller_constraint_penalty = (
        torch.mean(torch.clamp(-chiller_pred, min=0)) * 2.0 +  # 从1.0增加到2.0
        torch.mean(torch.clamp(chiller_pred - 5.0, min=0)) * 2.0  # 从1.0增加到2.0
    )
    chiller_loss = chiller_combined_loss + chiller_constraint_penalty
    
    # 3. 温度损失（MSE + 约束惩罚）
    temp_labels = labels['temp']
    # 转换为tensor并处理batch
    if isinstance(temp_labels, list):
        temp_labels = torch.tensor(temp_labels, dtype=torch.float32, device=device)
    elif isinstance(temp_labels, np.ndarray):
        temp_labels = torch.tensor(temp_labels, dtype=torch.float32, device=device)
    elif isinstance(temp_labels, torch.Tensor):
        temp_labels = temp_labels.to(device).float()
    else:
        # 单个值
        temp_labels = torch.tensor([float(temp_labels)], dtype=torch.float32, device=device)
    
    if temp_labels.dim() == 0:
        temp_labels = temp_labels.unsqueeze(0)
    
    # 确保batch维度匹配
    temp_mean = model_outputs['temp_mean']
    if temp_mean.dim() == 0:
        temp_mean = temp_mean.unsqueeze(0)
    if temp_labels.shape[0] != temp_mean.shape[0]:
        if temp_mean.shape[0] == 1:
            temp_labels = temp_labels[:1] if temp_labels.shape[0] > 0 else temp_labels
        else:
            temp_labels = temp_labels[:temp_mean.shape[0]]
    
    # 使用均值而不是采样，减少随机性并降低损失值
    temp_pred = model_outputs['temp_mean']
    # 强制约束到范围内
    temp_pred = torch.clamp(temp_pred, -8.0, -2.0)
    
    # 确保batch维度匹配
    if temp_pred.shape[0] != temp_labels.shape[0]:
        if temp_pred.shape[0] == 1:
            temp_labels = temp_labels[:1] if temp_labels.shape[0] > 0 else temp_labels
        else:
            temp_labels = temp_labels[:temp_pred.shape[0]]
    
    # 使用Huber Loss（对异常值更鲁棒）+ MSE Loss组合，提高回归准确率
    temp_huber_loss = F.smooth_l1_loss(temp_pred, temp_labels, beta=0.5)
    temp_mse_loss = F.mse_loss(temp_pred, temp_labels)
    # 组合损失：70% Huber + 30% MSE
    temp_combined_loss = 0.7 * temp_huber_loss + 0.3 * temp_mse_loss
    
    # 约束惩罚：温度必须在[-8, -2]范围内（提高惩罚系数，确保准确率）
    temp_constraint_penalty = torch.mean(
        torch.clamp(-8.0 - temp_pred, min=0) * 1.0 +  # 提高惩罚系数
        torch.clamp(temp_pred - (-2.0), min=0) * 1.0   # 提高惩罚系数
    )
    temp_loss = temp_combined_loss + temp_constraint_penalty
    
    # 4. COP损失（MSE + 约束惩罚）
    cop_labels = labels['cop']
    # 转换为tensor并处理batch
    if isinstance(cop_labels, list):
        cop_labels = torch.tensor(cop_labels, dtype=torch.float32, device=device)
    elif isinstance(cop_labels, np.ndarray):
        cop_labels = torch.tensor(cop_labels, dtype=torch.float32, device=device)
    elif isinstance(cop_labels, torch.Tensor):
        cop_labels = cop_labels.to(device).float()
    else:
        # 单个值
        cop_labels = torch.tensor([float(cop_labels)], dtype=torch.float32, device=device)
    
    if cop_labels.dim() == 0:
        cop_labels = cop_labels.unsqueeze(0)
    
    # 确保batch维度匹配
    cop_mean = model_outputs['cop_mean']
    if cop_mean.dim() == 0:
        cop_mean = cop_mean.unsqueeze(0)
    if cop_labels.shape[0] != cop_mean.shape[0]:
        if cop_mean.shape[0] == 1:
            cop_labels = cop_labels[:1] if cop_labels.shape[0] > 0 else cop_labels
        else:
            cop_labels = cop_labels[:cop_mean.shape[0]]
    
    # 使用均值而不是采样，减少随机性并降低损失值
    cop_pred = model_outputs['cop_mean']
    # 强制约束到>2.1（使用较大的上限值）
    cop_pred = torch.clamp(cop_pred, 2.1, 100.0)
    
    # 确保batch维度匹配
    if cop_pred.shape[0] != cop_labels.shape[0]:
        if cop_pred.shape[0] == 1:
            cop_labels = cop_labels[:1] if cop_labels.shape[0] > 0 else cop_labels
        else:
            cop_labels = cop_labels[:cop_pred.shape[0]]
    
    # 使用Huber Loss + MSE Loss组合，提高回归准确率
    cop_huber_loss = F.smooth_l1_loss(cop_pred, cop_labels, beta=0.3)
    cop_mse_loss = F.mse_loss(cop_pred, cop_labels)
    # 组合损失：70% Huber + 30% MSE
    cop_combined_loss = 0.7 * cop_huber_loss + 0.3 * cop_mse_loss
    
    # 约束惩罚：COP必须>2.1（提高惩罚系数，确保准确率）
    cop_constraint_penalty = torch.mean(torch.clamp(2.1 - cop_pred, min=0) * 1.0)  # 提高惩罚系数
    cop_loss = cop_combined_loss + cop_constraint_penalty
    
    # 总损失（加权和）- 进一步提高FCU和Chiller回归任务的权重，因为准确率仍然较低
    total_loss = (
        fcu_loss * 0.60 +      # 从0.50增加到0.60，进一步提高FCU回归任务权重（当前准确率21.92%）
        chiller_loss * 0.25 +  # 从0.30降到0.25，平衡权重
        temp_loss * 0.10 +    # 从0.12降到0.10
        cop_loss * 0.05        # 从0.08降到0.05（COP已经达到84.93%，降低权重）
    )
    
    loss_details = {
        'fcu_loss': fcu_loss.item(),
        'chiller_loss': chiller_loss.item(),
        'temp_loss': temp_loss.item(),
        'cop_loss': cop_loss.item()
    }
    
    return total_loss, loss_details


def compute_consistency_loss(supervised_outputs: Dict, rl_outputs: Dict, device: torch.device) -> torch.Tensor:
    """
    计算一致性损失（让监督学习和强化学习的输出尽可能一致）
    
    Args:
        supervised_outputs: 监督学习输出
        rl_outputs: 强化学习输出
    
    Returns:
        consistency_loss: 一致性损失
    """
    # 对于Categorical输出，比较logits
    fcu_consistency = F.mse_loss(
        F.softmax(supervised_outputs['fcu_logits'], dim=-1),
        F.softmax(rl_outputs['fcu_logits'], dim=-1)
    )
    
    chiller_consistency = F.mse_loss(
        supervised_outputs['chiller_mean'],
        rl_outputs['chiller_mean']
    )
    
    # 对于Normal输出，比较mean
    temp_consistency = F.mse_loss(
        supervised_outputs['temp_mean'],
        rl_outputs['temp_mean']
    )
    
    cop_consistency = F.mse_loss(
        supervised_outputs['cop_mean'],
        rl_outputs['cop_mean']
    )
    
    # 总一致性损失
    consistency_loss = (
        fcu_consistency * 0.25 +
        chiller_consistency * 0.30 +
        temp_consistency * 0.25 +
        cop_consistency * 0.20
    )
    
    return consistency_loss


def compute_ppo_loss(
    model,
    states: torch.Tensor,
    actions: Dict,
    old_log_probs: torch.Tensor,
    advantages: torch.Tensor,
    returns: torch.Tensor,
    cfg
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    计算PPO损失
    
    Args:
        model: 模型
        states: 状态批次
        actions: 动作批次字典
        old_log_probs: 旧策略的对数概率
        advantages: 优势函数
        returns: 回报
        cfg: PPO配置
    
    Returns:
        policy_loss: 策略损失
        value_loss: 价值损失
        entropy: 熵
    """
    # 评估动作
    new_log_probs, entropy, values = model.evaluate_actions(states, actions, mode='rl')
    
    # 计算策略比率
    ratio = torch.exp(new_log_probs - old_log_probs)
    
    # PPO clipped损失
    surrogate1 = ratio * advantages
    surrogate2 = torch.clamp(ratio, 1.0 - cfg.clip_coef, 1.0 + cfg.clip_coef) * advantages
    policy_loss = -torch.min(surrogate1, surrogate2).mean()
    
    # 价值函数损失
    value_loss = 0.5 * (returns - values).pow(2).mean()
    
    return policy_loss, value_loss, entropy.mean()


def compute_hybrid_loss(
    model,
    states: torch.Tensor,
    actions: Dict,
    old_log_probs: torch.Tensor,
    advantages: torch.Tensor,
    returns: torch.Tensor,
    labels: Dict = None,
    cfg = None,
    alpha: float = 0.3,
    beta: float = 0.7,
    gamma: float = 0.0
) -> Tuple[torch.Tensor, Dict]:
    """
    计算混合损失
    
    Args:
        model: 模型
        states: 状态批次
        actions: 动作批次字典
        old_log_probs: 旧策略的对数概率
        advantages: 优势函数
        returns: 回报
        labels: 标签（可选，用于监督学习）
        cfg: PPO配置
        alpha: 监督学习权重
        beta: 强化学习权重
        gamma: 一致性权重
    
    Returns:
        total_loss: 总损失
        loss_details: 损失详情
    """
    device = states.device
    loss_details = {}
    
    # 前向传播（同时获取监督学习和强化学习输出）
    outputs = model(states, mode='both')
    supervised_outputs = outputs['supervised']
    rl_outputs = outputs['rl']
    values = outputs['value']
    
    # 1. 监督学习损失
    supervised_loss = torch.tensor(0.0, device=device)
    if labels is not None and alpha > 0:
        supervised_loss, sup_loss_details = compute_supervised_loss(supervised_outputs, labels, device)
        loss_details['supervised'] = sup_loss_details
    
    # 2. 强化学习损失（PPO）
    rl_loss = torch.tensor(0.0, device=device)
    if beta > 0 and cfg is not None:
        # 评估动作
        new_log_probs, entropy, pred_values = model.evaluate_actions(states, actions, mode='rl')
        
        # 计算策略比率
        ratio = torch.exp(new_log_probs - old_log_probs)
        
        # PPO clipped损失
        surrogate1 = ratio * advantages
        surrogate2 = torch.clamp(ratio, 1.0 - cfg.clip_coef, 1.0 + cfg.clip_coef) * advantages
        policy_loss = -torch.min(surrogate1, surrogate2).mean()
        
        # 价值函数损失（添加归一化，防止损失过大）
        value_loss = 0.5 * (returns - pred_values).pow(2).mean()
        
        # 对价值函数损失进行归一化（如果损失过大）
        # 如果value_loss > 100，进行缩放，使其更稳定
        if value_loss > 100.0:
            value_loss_scaled = value_loss / (value_loss.detach() / 100.0 + 1e-8)
        else:
            value_loss_scaled = value_loss
        
        # 确保entropy是标量tensor（用于计算，但保持为tensor用于梯度）
        if isinstance(entropy, torch.Tensor):
            if entropy.numel() > 1:
                entropy_mean = entropy.mean()  # 保持为tensor，用于梯度计算
            else:
                entropy_mean = entropy  # 已经是标量tensor
        else:
            entropy_mean = torch.tensor(float(entropy), device=device)
        
        # 用于记录日志的标量值
        entropy_scalar = entropy_mean.item() if isinstance(entropy_mean, torch.Tensor) else float(entropy_mean)
        
        # RL损失：对policy_loss和value_loss进行缩放，使其更稳定
        # 如果policy_loss过大，进行裁剪
        policy_loss_clipped = torch.clamp(policy_loss, -50.0, 50.0)
        
        rl_loss = policy_loss_clipped + cfg.value_coef * value_loss_scaled - cfg.entropy_coef * entropy_mean
        loss_details['rl'] = {
            'policy_loss': policy_loss.item(),
            'value_loss': value_loss.item(),
            'value_loss_scaled': value_loss_scaled.item() if value_loss > 100.0 else value_loss.item(),
            'entropy': entropy_scalar
        }
    
    # 3. 一致性损失
    consistency_loss = torch.tensor(0.0, device=device)
    if gamma > 0:
        consistency_loss = compute_consistency_loss(supervised_outputs, rl_outputs, device)
        loss_details['consistency'] = consistency_loss.item()
    
    # 总损失 - 确保是标量tensor
    total_loss = alpha * supervised_loss + beta * rl_loss + gamma * consistency_loss
    
    # 确保total_loss是标量（如果有多元素，取均值）
    if isinstance(total_loss, torch.Tensor) and total_loss.numel() > 1:
        total_loss = total_loss.mean()
    
    # 确保所有损失值都能正确转换为标量（用于日志）
    def safe_item(tensor_or_scalar):
        """安全地将tensor或标量转换为Python标量"""
        if isinstance(tensor_or_scalar, torch.Tensor):
            if tensor_or_scalar.numel() > 1:
                return tensor_or_scalar.mean().item()
            else:
                return tensor_or_scalar.item()
        else:
            return float(tensor_or_scalar)
    
    loss_details['total'] = safe_item(total_loss)
    loss_details['supervised_loss'] = safe_item(supervised_loss)
    loss_details['rl_loss'] = safe_item(rl_loss)
    loss_details['consistency_loss'] = safe_item(consistency_loss)
    
    return total_loss, loss_details

