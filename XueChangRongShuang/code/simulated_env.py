"""
模拟环境：基于训练数据，不需要真实环境交互
- 从训练数据中获取状态序列
- 基于监督学习的标签值计算奖励（主要）
- 少量业务规则微调（次要）
- 从数据中获取下一状态
"""

import numpy as np
import torch
from typing import Tuple, Dict, List, Optional
import json


def compute_consistency_reward(predicted_value: float, target_value: float, 
                               max_error: float = 20.0, max_reward: float = 10.0) -> float:
    """
    计算一致性奖励：奖励接近标签值的动作
    改进：降低奖励尺度，从50.0降到10.0，提高训练稳定性
    
    Args:
        predicted_value: 预测值（强化学习的动作）
        target_value: 标签值（监督学习的理想值）
        max_error: 最大误差阈值
        max_reward: 最大奖励值（降低到10.0，提高训练稳定性）
    
    Returns:
        reward: 奖励值（归一化到更小的范围）
    """
    # 计算误差
    error = abs(predicted_value - target_value)
    
    # 奖励函数：误差越小，奖励越高
    # 完全匹配：max_reward分
    # 误差在max_error内：线性递减
    # 误差超过max_error：负奖励
    if error == 0:
        reward = max_reward
    elif error <= max_error:
        # 线性递减：从max_reward到0
        reward = max_reward * (1.0 - error / max_error)
    else:
        # 超过最大误差：负奖励（降低惩罚强度）
        reward = -(error - max_error) * 0.1  # 从0.5降到0.1，降低惩罚强度
    
    return reward


def compute_reward_fcu(predicted_fcu: float, target_fcu: float, 
                       state_raw: Optional[Dict] = None,
                       consistency_weight: float = 0.8,
                       business_weight: float = 0.2) -> float:
    """
    计算冷风机数的奖励
    主要基于监督学习的标签值（一致性奖励）
    次要基于业务规则微调
    
    Args:
        predicted_fcu: 预测的冷风机数（强化学习的动作）
        target_fcu: 标签值（监督学习的理想值）
        state_raw: 原始状态值（用于业务规则微调，可选）
        consistency_weight: 一致性权重（主要）
        business_weight: 业务规则权重（微调）
    
    Returns:
        reward: 奖励值
    """
    # 约束奖励：确保在有效范围内（降低惩罚强度）
    if not (0 <= predicted_fcu <= 82):
        return -10.0  # 从-50.0降到-10.0，降低惩罚强度
    
    # 1. 一致性奖励（主要）：奖励接近标签值的动作（降低奖励尺度）
    consistency_reward = compute_consistency_reward(
        predicted_fcu, target_fcu, 
        max_error=20.0, max_reward=10.0  # 从50.0降到10.0
    )
    
    # 2. 业务规则微调奖励（次要）：在标签值基础上进行小幅微调
    business_reward = 0.0
    if state_raw is not None:
        # 获取当前电费价格（优先使用峰值，如果没有则使用第一个可用的）
        electricity_price_peak = state_raw.get('electricity_price_peak', 1.0)
        electricity_price_valley = state_raw.get('electricity_price_valley', 0.4)
        electricity_price_flat = state_raw.get('electricity_price_flat', 0.65)
        # 兼容旧格式
        if 'electricity_price' in state_raw:
            current_electricity_price = state_raw['electricity_price']
        else:
            # 使用峰值作为判断依据（或可以根据实际情况选择）
            current_electricity_price = electricity_price_peak
        
        # 峰值时：如果动作值比标签值稍小，给予小幅奖励（在标签值基础上减少设备）
        if current_electricity_price > 0.8:  # 峰值
            if predicted_fcu < target_fcu:
                # 在标签值基础上减少设备，给予小幅奖励
                reduction = target_fcu - predicted_fcu
                if reduction <= 5:  # 小幅减少（1-5台）
                    business_reward = 1.0 * (reduction / 5.0)  # 从5.0降到1.0
                elif reduction <= 10:  # 中等减少（6-10台）
                    business_reward = 1.0 + 0.5 * ((reduction - 5) / 5.0)  # 从5.0+3.0降到1.0+0.5
                else:  # 大幅减少（>10台），可能过度，不奖励
                    business_reward = 0.0
        else:  # 谷值
            if predicted_fcu > target_fcu:
                # 在标签值基础上增加设备，给予小幅奖励
                increase = predicted_fcu - target_fcu
                if increase <= 5:  # 小幅增加（1-5台）
                    business_reward = 1.0 * (increase / 5.0)  # 从5.0降到1.0
                elif increase <= 10:  # 中等增加（6-10台）
                    business_reward = 1.0 + 0.5 * ((increase - 5) / 5.0)  # 从5.0+3.0降到1.0+0.5
                else:  # 大幅增加（>10台），可能过度，不奖励
                    business_reward = 0.0
    
    # 加权组合
    total_reward = consistency_reward * consistency_weight + business_reward * business_weight
    
    return total_reward


def compute_reward_chiller(predicted_chiller: float, target_chiller: float,
                           state_raw: Optional[Dict] = None,
                           consistency_weight: float = 0.8,
                           business_weight: float = 0.2) -> float:
    """
    计算制冷主机数的奖励
    主要基于监督学习的标签值（一致性奖励）
    次要基于业务规则微调
    
    Args:
        predicted_chiller: 预测的制冷主机数（强化学习的动作）
        target_chiller: 标签值（监督学习的理想值）
        state_raw: 原始状态值（用于业务规则微调，可选）
        consistency_weight: 一致性权重（主要）
        business_weight: 业务规则权重（微调）
    
    Returns:
        reward: 奖励值
    """
    # 约束奖励：确保在有效范围内（降低惩罚强度）
    if not (0 <= predicted_chiller <= 5):
        return -10.0  # 从-50.0降到-10.0
    
    # 1. 一致性奖励（主要）：奖励接近标签值的动作（降低奖励尺度）
    consistency_reward = compute_consistency_reward(
        predicted_chiller, target_chiller,
        max_error=3.0, max_reward=10.0  # 从50.0降到10.0
    )
    
    # 2. 业务规则微调奖励（次要）：在标签值基础上进行小幅微调
    business_reward = 0.0
    if state_raw is not None:
        # 获取当前电费价格
        electricity_price_peak = state_raw.get('electricity_price_peak', 1.0)
        if 'electricity_price' in state_raw:
            current_electricity_price = state_raw['electricity_price']
        else:
            current_electricity_price = electricity_price_peak
        
        # 峰值时：如果动作值比标签值稍小，给予小幅奖励
        if current_electricity_price > 0.8:  # 峰值
            if predicted_chiller < target_chiller:
                reduction = target_chiller - predicted_chiller
                if reduction <= 1:  # 小幅减少（1台）
                    business_reward = 1.0  # 从5.0降到1.0
                elif reduction <= 2:  # 中等减少（2台）
                    business_reward = 1.5  # 从8.0降到1.5
                else:  # 大幅减少（>2台），可能过度
                    business_reward = 0.0
        else:  # 谷值
            if predicted_chiller > target_chiller:
                increase = predicted_chiller - target_chiller
                if increase <= 1:  # 小幅增加（1台）
                    business_reward = 1.0  # 从5.0降到1.0
                elif increase <= 2:  # 中等增加（2台）
                    business_reward = 1.5  # 从8.0降到1.5
                else:  # 大幅增加（>2台），可能过度
                    business_reward = 0.0
    
    # 加权组合
    total_reward = consistency_reward * consistency_weight + business_reward * business_weight
    
    return total_reward


def compute_reward_temp(predicted_temp: float, target_temp: float,
                       state_raw: Optional[Dict] = None,
                       consistency_weight: float = 0.8,
                       business_weight: float = 0.2) -> float:
    """
    计算制冷温度的奖励
    主要基于监督学习的标签值（一致性奖励）
    次要基于业务规则微调
    
    Args:
        predicted_temp: 预测的温度（强化学习的动作）
        target_temp: 标签值（监督学习的理想值）
        state_raw: 原始状态值（用于业务规则微调，可选）
        consistency_weight: 一致性权重（主要）
        business_weight: 业务规则权重（微调）
    
    Returns:
        reward: 奖励值
    """
    # 约束奖励：确保在有效范围内（降低惩罚强度）
    if not (-8.0 <= predicted_temp <= -2.0):
        if predicted_temp < -8.0:
            return -10.0 - abs(predicted_temp + 8.0) * 1.0  # 从-40.0-5.0降到-10.0-1.0
        else:
            return -10.0 - abs(predicted_temp + 2.0) * 1.0  # 从-40.0-5.0降到-10.0-1.0
    
    # 1. 一致性奖励（主要）：奖励接近标签值的动作（降低奖励尺度）
    consistency_reward = compute_consistency_reward(
        predicted_temp, target_temp,
        max_error=3.0, max_reward=10.0  # 从50.0降到10.0
    )
    
    # 2. 业务规则微调奖励（次要）：在标签值基础上进行小幅微调
    business_reward = 0.0
    if state_raw is not None:
        # 获取当前电费价格
        electricity_price_peak = state_raw.get('electricity_price_peak', 1.0)
        if 'electricity_price' in state_raw:
            current_electricity_price = state_raw['electricity_price']
        else:
            current_electricity_price = electricity_price_peak
        occupancy = state_raw.get('occupancy', 0)
        
        # 峰值时：如果动作值比标签值稍高（温度稍高，更节能），给予小幅奖励
        if current_electricity_price > 0.8:  # 峰值
            if predicted_temp > target_temp:  # 温度稍高（更接近-2°C，更节能）
                temp_diff = predicted_temp - target_temp
                if temp_diff <= 1.0:  # 小幅提高（1°C内）
                    business_reward = 1.0 * temp_diff  # 从5.0降到1.0
                elif temp_diff <= 2.0:  # 中等提高（1-2°C）
                    business_reward = 1.0 + 0.5 * (temp_diff - 1.0)  # 从5.0+3.0降到1.0+0.5
                else:  # 大幅提高（>2°C），可能过度
                    business_reward = 0.0
        else:  # 谷值
            if predicted_temp < target_temp:  # 温度稍低（更接近-8°C，更舒适）
                temp_diff = target_temp - predicted_temp
                if temp_diff <= 1.0:  # 小幅降低（1°C内）
                    business_reward = 1.0 * temp_diff  # 从5.0降到1.0
                elif temp_diff <= 2.0:  # 中等降低（1-2°C）
                    business_reward = 1.0 + 0.5 * (temp_diff - 1.0)  # 从5.0+3.0降到1.0+0.5
                else:  # 大幅降低（>2°C），可能过度
                    business_reward = 0.0
        
        # 人员舒适度微调：人员多时，温度稍高（更舒适）
        if occupancy > 5000:
            if predicted_temp > target_temp:  # 温度稍高
                temp_diff = predicted_temp - target_temp
                if 0 < temp_diff <= 1.0:
                    business_reward += 0.5 * temp_diff  # 从3.0降到0.5
    
    # 加权组合
    total_reward = consistency_reward * consistency_weight + business_reward * business_weight
    
    return total_reward


def compute_reward_cop(predicted_cop: float, target_cop: float,
                      state_raw: Optional[Dict] = None,
                      consistency_weight: float = 0.7,
                      efficiency_weight: float = 0.3) -> float:
    """
    计算COP的奖励
    主要基于监督学习的标签值（一致性奖励）
    次要基于效率奖励（COP越高越好）
    
    Args:
        predicted_cop: 预测的COP（强化学习的动作）
        target_cop: 标签值（监督学习的理想值）
        state_raw: 原始状态值（可选，目前未使用）
        consistency_weight: 一致性权重（主要）
        efficiency_weight: 效率权重（次要）
    
    Returns:
        reward: 奖励值
    """
    # 约束奖励：COP必须>2.1（降低惩罚强度）
    if predicted_cop <= 2.1:
        return -10.0 - (2.1 - predicted_cop) * 2.0  # 从-50.0-10.0降到-10.0-2.0
    
    # 1. 一致性奖励（主要）：奖励接近标签值的动作（降低奖励尺度）
    consistency_reward = compute_consistency_reward(
        predicted_cop, target_cop,
        max_error=2.0, max_reward=10.0  # 从50.0降到10.0
    )
    
    # 2. 效率奖励（次要）：COP越高越好（在满足一致性基础上）
    efficiency_reward = 0.0
    if predicted_cop > target_cop:
        # 如果预测COP高于标签值，给予小幅奖励
        cop_improvement = predicted_cop - target_cop
        if cop_improvement <= 1.0:  # 小幅提升（1.0内）
            efficiency_reward = 1.0 * cop_improvement  # 从5.0降到1.0
        elif cop_improvement <= 2.0:  # 中等提升（1-2）
            efficiency_reward = 1.0 + 0.5 * (cop_improvement - 1.0)  # 从5.0+3.0降到1.0+0.5
        else:  # 大幅提升（>2），可能过度，不奖励
            efficiency_reward = 0.0
    
    # 加权组合
    total_reward = consistency_reward * consistency_weight + efficiency_reward * efficiency_weight
    
    return total_reward


def compute_total_reward(actions: Dict, labels: Dict, state_raw: Optional[Dict] = None) -> Tuple[float, Dict]:
    """
    计算总奖励（4个任务的加权和）
    基于监督学习的标签值，让强化学习在监督学习的基础上微调
    
    Args:
        actions: 动作字典 {'fcu_count', 'chiller_count', 'temp', 'cop'}（强化学习的动作）
        labels: 标签字典 {'fcu_count', 'chiller_count', 'temp', 'cop'}（监督学习的理想值）
        state_raw: 原始状态值（用于业务规则微调，可选）
    
    Returns:
        total_reward: 总奖励
        reward_details: 各任务奖励详情
    """
    # 提取动作值（处理tensor）
    fcu_action = actions['fcu_count'].item() if torch.is_tensor(actions['fcu_count']) else actions['fcu_count']
    chiller_action = actions['chiller_count'].item() if torch.is_tensor(actions['chiller_count']) else actions['chiller_count']
    temp_action = actions['temp'].item() if torch.is_tensor(actions['temp']) else actions['temp']
    cop_action = actions['cop'].item() if torch.is_tensor(actions['cop']) else actions['cop']
    
    # 4个任务的独立奖励（基于标签值）
    r1 = compute_reward_fcu(fcu_action, labels['fcu_count'], state_raw)
    r2 = compute_reward_chiller(chiller_action, labels['chiller_count'], state_raw)
    r3 = compute_reward_temp(temp_action, labels['temp'], state_raw)
    r4 = compute_reward_cop(cop_action, labels['cop'], state_raw)
    
    # 加权和
    total_reward = (
        r1 * 0.25 +  # 冷风机数权重
        r2 * 0.30 +  # 制冷主机数权重
        r3 * 0.25 +  # 温度权重
        r4 * 0.20    # COP权重
    )
    
    return total_reward, {
        'fcu_reward': r1,
        'chiller_reward': r2,
        'temp_reward': r3,
        'cop_reward': r4,
        'fcu_target': labels['fcu_count'],
        'chiller_target': labels['chiller_count'],
        'temp_target': labels['temp'],
        'cop_target': labels['cop']
    }


class SimulatedEnv:
    """
    模拟环境：基于训练数据，不需要真实环境交互
    """
    
    def __init__(self, training_data: List[Dict]):
        """
        初始化模拟环境
        
        Args:
            training_data: 训练数据列表，每个元素包含：
                - 'input_features': 11维归一化特征（如果不存在会自动归一化）
                - 'input_features_raw': 11维原始特征（可选）
                - 'raw_values': 原始值（用于奖励计算）
                - 'labels': 标签（必需）
        """
        self.data = training_data
        self.current_idx = 0
        self.max_steps = len(training_data)
        self.current_step = 0
        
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
    
    def reset(self) -> np.ndarray:
        """重置环境，返回初始状态"""
        self.current_idx = 0
        self.current_step = 0
        return np.array(self.data[self.current_idx]['input_features'], dtype=np.float32)
    
    def step(self, actions: Dict) -> Tuple[np.ndarray, float, bool, Dict]:
        """
        执行动作（模拟）
        强制约束动作值在范围内
        基于监督学习的标签值计算奖励（主要），少量业务规则微调（次要）
        
        Args:
            actions: 动作字典 {'fcu_count', 'chiller_count', 'temp', 'cop'}
        
        Returns:
            next_state: 下一状态（从数据中获取）
            reward: 奖励（基于监督学习标签值计算）
            done: 是否结束
            info: 额外信息
        """
        # 强制约束动作值到范围内
        import torch
        if isinstance(actions['fcu_count'], torch.Tensor):
            fcu_count = int(torch.clamp(actions['fcu_count'], 0, 82).item())
        else:
            fcu_count = int(np.clip(actions['fcu_count'], 0, 82))
        
        if isinstance(actions['chiller_count'], torch.Tensor):
            chiller_count = int(torch.clamp(actions['chiller_count'], 0, 5).item())
        else:
            chiller_count = int(np.clip(actions['chiller_count'], 0, 5))
        
        if isinstance(actions['temp'], torch.Tensor):
            temp = float(torch.clamp(actions['temp'], -8.0, -2.0).item())
        else:
            temp = float(np.clip(actions['temp'], -8.0, -2.0))
        
        if isinstance(actions['cop'], torch.Tensor):
            cop = float(torch.clamp(actions['cop'], 2.1, 100.0).item())
        else:
            cop = float(np.clip(actions['cop'], 2.1, 100.0))
        
        # 约束后的动作
        constrained_actions = {
            'fcu_count': fcu_count,
            'chiller_count': chiller_count,
            'temp': temp,
            'cop': cop
        }
        
        # 获取当前状态、原始值和标签值
        current_data = self.data[self.current_idx]
        current_state = np.array(current_data['input_features'], dtype=np.float32)
        state_raw = current_data.get('raw_values', None)
        labels = current_data.get('labels', None)
        
        # 如果没有标签值，返回错误
        if labels is None:
            raise ValueError("训练数据中缺少标签值（labels），无法计算基于监督学习的奖励")
        
        # 计算奖励（基于监督学习的标签值，主要）
        # 少量业务规则微调（次要）
        reward, reward_details = compute_total_reward(constrained_actions, labels, state_raw)
        
        # 获取下一状态（从数据中，不需要环境执行）
        self.current_idx += 1
        self.current_step += 1
        
        if self.current_idx >= self.max_steps:
            next_state = current_state  # 最后一个状态
            done = True
        else:
            next_state = np.array(self.data[self.current_idx]['input_features'], dtype=np.float32)
            done = False
        
        info = {
            'reward_details': reward_details,
            'actions': constrained_actions,  # 使用约束后的动作
            'labels': labels,  # 标签值（用于调试）
            'step': self.current_step
        }
        
        return next_state, reward, done, info
    
    def get_current_raw_values(self) -> Dict:
        """获取当前状态的原始值（用于奖励计算）"""
        # 优先使用raw_values，如果没有则使用input_features_raw
        if 'raw_values' in self.data[self.current_idx]:
            return self.data[self.current_idx]['raw_values']
        elif 'input_features_raw' in self.data[self.current_idx]:
            return self.data[self.current_idx]['input_features_raw']
        else:
            raise ValueError("数据中缺少原始值（raw_values 或 input_features_raw）")
    
    def get_current_labels(self) -> Dict:
        """获取当前状态的标签（用于监督学习）"""
        return self.data[self.current_idx].get('labels', None)

