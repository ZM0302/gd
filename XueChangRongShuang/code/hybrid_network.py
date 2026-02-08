"""
混合网络架构：结合监督学习和强化学习
- 共享特征提取器
- 4个监督学习分支（冷风机数、制冷主机数、温度、COP）
- 强化学习分支（策略头 + 价值头）
"""

import torch
import torch.nn as nn
from torch.distributions import Categorical, Normal
from typing import Tuple, Dict


class HybridActorCritic(nn.Module):
    """
    混合Actor-Critic网络
    结合监督学习和强化学习
    """
    
    def __init__(self, obs_dim=11, hidden_size=128):  # 已删除fcu_count，从12维减少到11维
        super().__init__()
        
        # ===== 共享特征提取器 =====
        # 使用更深的网络和LayerNorm（替代BatchNorm，避免batch_size=1的问题）
        self.shared_encoder = nn.Sequential(
            nn.Linear(obs_dim, hidden_size),
            nn.LayerNorm(hidden_size),  # 使用LayerNorm替代BatchNorm，支持batch_size=1
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_size, hidden_size),
            nn.LayerNorm(hidden_size),  # 使用LayerNorm
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_size, hidden_size),  # 增加一层，提高表达能力
            nn.LayerNorm(hidden_size),  # 使用LayerNorm
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_size, hidden_size),  # 再增加一层，进一步提高表达能力
            nn.LayerNorm(hidden_size),  # 使用LayerNorm
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_size, hidden_size // 2),
            nn.LayerNorm(hidden_size // 2),  # 使用LayerNorm
            nn.ReLU()
        )
        
        feature_dim = hidden_size // 2  # 64维特征
        
        # ===== 监督学习分支（4个独立输出头） =====
        
        # 1. 理想冷风机数（Normal分布，回归任务，0-82）- 使用更深的网络提高准确率
        self.supervised_fcu_mean_head = nn.Sequential(
            nn.Linear(feature_dim, feature_dim),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(feature_dim, 1)
        )
        self.supervised_fcu_std_head = nn.Sequential(
            nn.Linear(feature_dim, feature_dim // 2),
            nn.ReLU(),
            nn.Linear(feature_dim // 2, 1)
        )
        
        # 2. 理想制冷主机数（Normal分布，回归任务，0-5）- 使用更深的网络提高准确率
        self.supervised_chiller_mean_head = nn.Sequential(
            nn.Linear(feature_dim, feature_dim),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(feature_dim, 1)
        )
        self.supervised_chiller_std_head = nn.Sequential(
            nn.Linear(feature_dim, feature_dim // 2),
            nn.ReLU(),
            nn.Linear(feature_dim // 2, 1)
        )
        
        # 3. 制冷温度（Normal分布，mean + std）
        self.supervised_temp_mean_head = nn.Linear(feature_dim, 1)
        self.supervised_temp_std_head = nn.Linear(feature_dim, 1)
        
        # 4. COP（Normal分布，mean + std）
        self.supervised_cop_mean_head = nn.Linear(feature_dim, 1)
        self.supervised_cop_std_head = nn.Linear(feature_dim, 1)
        
        # ===== 强化学习分支 =====
        
        # 策略头：输出4个动作的分布参数
        # 1. 冷风机数（Normal分布，回归任务，0-82）- 使用更深的网络提高准确率
        self.rl_fcu_mean_head = nn.Sequential(
            nn.Linear(feature_dim, feature_dim),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(feature_dim, 1)
        )
        self.rl_fcu_std_head = nn.Sequential(
            nn.Linear(feature_dim, feature_dim // 2),
            nn.ReLU(),
            nn.Linear(feature_dim // 2, 1)
        )
        
        # 2. 制冷主机数（Normal分布，回归任务，0-5）- 使用更深的网络提高准确率
        self.rl_chiller_mean_head = nn.Sequential(
            nn.Linear(feature_dim, feature_dim),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(feature_dim, 1)
        )
        self.rl_chiller_std_head = nn.Sequential(
            nn.Linear(feature_dim, feature_dim // 2),
            nn.ReLU(),
            nn.Linear(feature_dim // 2, 1)
        )
        
        # 3. 温度（Normal分布，mean + std）
        self.rl_temp_mean_head = nn.Linear(feature_dim, 1)
        self.rl_temp_std_head = nn.Linear(feature_dim, 1)
        
        # 4. COP（Normal分布，mean + std）
        self.rl_cop_mean_head = nn.Linear(feature_dim, 1)
        self.rl_cop_std_head = nn.Linear(feature_dim, 1)
        
        # 价值头（共享）
        self.value_head = nn.Linear(feature_dim, 1)
    
    def forward(self, obs: torch.Tensor, mode='both') -> Dict:
        """
        前向传播
        
        Args:
            obs: 输入状态 (batch_size, obs_dim) 或 (obs_dim,)
            mode: 'supervised', 'rl', 或 'both'
        
        Returns:
            如果是'supervised'：返回监督学习输出
            如果是'rl'：返回强化学习输出
            如果是'both'：返回两种输出
        """
        # 处理单样本输入
        single_obs = False
        if obs.dim() == 1:
            obs = obs.unsqueeze(0)
            single_obs = True
        
        # 共享特征提取（使用LayerNorm，支持batch_size=1，无需特殊处理）
        features = self.shared_encoder(obs)
        
        outputs = {}
        
        if mode in ['supervised', 'both']:
            # 监督学习输出
            outputs['supervised'] = self._supervised_forward(features)
        
        if mode in ['rl', 'both']:
            # 强化学习输出
            outputs['rl'] = self._rl_forward(features)
            # 价值函数输出
            outputs['value'] = self.value_head(features).squeeze(-1)
        
        # 对输出值进行约束（确保在范围内）
        if mode in ['supervised', 'both']:
            # 约束温度mean到[-8, -2]
            outputs['supervised']['temp_mean'] = torch.clamp(outputs['supervised']['temp_mean'], -8.0, -2.0)
            # 约束COP mean到>2.1
            outputs['supervised']['cop_mean'] = torch.clamp(outputs['supervised']['cop_mean'], 2.1, 100.0)
        
        if mode in ['rl', 'both']:
            # 约束温度mean到[-8, -2]
            outputs['rl']['temp_mean'] = torch.clamp(outputs['rl']['temp_mean'], -8.0, -2.0)
            # 约束COP mean到>2.1
            outputs['rl']['cop_mean'] = torch.clamp(outputs['rl']['cop_mean'], 2.1, 100.0)
        
        # 处理单样本输出
        if single_obs:
            for key in outputs:
                if isinstance(outputs[key], dict):
                    for sub_key in outputs[key]:
                        if isinstance(outputs[key][sub_key], torch.Tensor):
                            outputs[key][sub_key] = outputs[key][sub_key].squeeze(0)
                elif isinstance(outputs[key], torch.Tensor):
                    outputs[key] = outputs[key].squeeze(0)
        
        if mode == 'supervised':
            return outputs['supervised']
        elif mode == 'rl':
            return {**outputs['rl'], 'value': outputs['value']}
        else:
            return outputs
    
    def _supervised_forward(self, features: torch.Tensor) -> Dict:
        """监督学习前向传播"""
        # 1. 冷风机数（Normal分布，回归任务，0-82）
        # 使用sigmoid映射到[0, 1]，然后线性变换到[0, 82]
        fcu_mean_raw = self.supervised_fcu_mean_head(features).squeeze(-1)
        fcu_mean = 82.0 * torch.sigmoid(fcu_mean_raw)  # 映射到[0, 82]
        fcu_std = nn.functional.softplus(self.supervised_fcu_std_head(features)).squeeze(-1) + 1e-5
        
        # 2. 制冷主机数（Normal分布，回归任务，0-5）
        # 使用sigmoid映射到[0, 1]，然后线性变换到[0, 5]
        chiller_mean_raw = self.supervised_chiller_mean_head(features).squeeze(-1)
        chiller_mean = 5.0 * torch.sigmoid(chiller_mean_raw)  # 映射到[0, 5]
        chiller_std = nn.functional.softplus(self.supervised_chiller_std_head(features)).squeeze(-1) + 1e-5
        
        # 3. 温度（Normal分布参数，-8°C到-2°C）
        # 使用tanh映射到[-1, 1]，然后线性变换到[-8, -2]
        temp_mean_raw = self.supervised_temp_mean_head(features).squeeze(-1)
        temp_mean = -5.0 + 3.0 * torch.tanh(temp_mean_raw)  # 映射到[-8, -2]
        temp_std = nn.functional.softplus(self.supervised_temp_std_head(features)).squeeze(-1) + 1e-5
        
        # 4. COP（Normal分布参数，>2.1）
        # 使用softplus确保>2.1
        cop_mean_raw = self.supervised_cop_mean_head(features).squeeze(-1)
        cop_mean = 2.1 + nn.functional.softplus(cop_mean_raw)  # 确保>2.1
        cop_std = nn.functional.softplus(self.supervised_cop_std_head(features)).squeeze(-1) + 1e-5
        
        return {
            'fcu_mean': fcu_mean,
            'fcu_std': fcu_std,
            'chiller_mean': chiller_mean,
            'chiller_std': chiller_std,
            'temp_mean': temp_mean,
            'temp_std': temp_std,
            'cop_mean': cop_mean,
            'cop_std': cop_std
        }
    
    def _rl_forward(self, features: torch.Tensor) -> Dict:
        """强化学习前向传播"""
        # 1. 冷风机数（Normal分布，回归任务，0-82）
        # 使用sigmoid映射到[0, 1]，然后线性变换到[0, 82]
        fcu_mean_raw = self.rl_fcu_mean_head(features).squeeze(-1)
        fcu_mean = 82.0 * torch.sigmoid(fcu_mean_raw)  # 映射到[0, 82]
        fcu_std = nn.functional.softplus(self.rl_fcu_std_head(features)).squeeze(-1) + 1e-5
        
        # 2. 制冷主机数（Normal分布，回归任务，0-5）
        # 使用sigmoid映射到[0, 1]，然后线性变换到[0, 5]
        chiller_mean_raw = self.rl_chiller_mean_head(features).squeeze(-1)
        chiller_mean = 5.0 * torch.sigmoid(chiller_mean_raw)  # 映射到[0, 5]
        chiller_std = nn.functional.softplus(self.rl_chiller_std_head(features)).squeeze(-1) + 1e-5
        
        # 3. 温度（Normal分布参数，-8°C到-2°C）
        # 使用tanh映射到[-1, 1]，然后线性变换到[-8, -2]
        temp_mean_raw = self.rl_temp_mean_head(features).squeeze(-1)
        temp_mean = -5.0 + 3.0 * torch.tanh(temp_mean_raw)  # 映射到[-8, -2]
        temp_std = nn.functional.softplus(self.rl_temp_std_head(features)).squeeze(-1) + 1e-5
        
        # 4. COP（Normal分布参数，>2.1）
        # 使用softplus确保>2.1
        cop_mean_raw = self.rl_cop_mean_head(features).squeeze(-1)
        cop_mean = 2.1 + nn.functional.softplus(cop_mean_raw)  # 确保>2.1
        cop_std = nn.functional.softplus(self.rl_cop_std_head(features)).squeeze(-1) + 1e-5
        
        return {
            'fcu_mean': fcu_mean,
            'fcu_std': fcu_std,
            'chiller_mean': chiller_mean,
            'chiller_std': chiller_std,
            'temp_mean': temp_mean,
            'temp_std': temp_std,
            'cop_mean': cop_mean,
            'cop_std': cop_std
        }
    
    def act(self, obs: torch.Tensor, mode='rl') -> Tuple[Dict, torch.Tensor, torch.Tensor]:
        """
        采样动作（用于强化学习）
        强制约束输出值在指定范围内
        
        Returns:
            actions: 4个动作值（已约束到范围内）
            log_prob: 对数概率
            value: 状态价值
        """
        outputs = self.forward(obs, mode=mode)
        
        if mode == 'rl':
            rl_outputs = outputs
        else:
            rl_outputs = outputs['rl']
        
        # 采样动作
        # 1. 冷风机数（Normal分布，回归任务，0-82）
        fcu_dist = Normal(rl_outputs['fcu_mean'], rl_outputs['fcu_std'])
        fcu_action = fcu_dist.sample()
        # 强制约束到[0, 82]，然后取整（因为冷风机数是整数）
        fcu_action = torch.clamp(fcu_action, 0.0, 82.0)
        fcu_action = torch.round(fcu_action)  # 取整
        fcu_log_prob = fcu_dist.log_prob(fcu_action)
        
        # 2. 制冷主机数（Normal分布，回归任务，0-5）
        chiller_dist = Normal(rl_outputs['chiller_mean'], rl_outputs['chiller_std'])
        chiller_action = chiller_dist.sample()
        # 强制约束到[0, 5]，然后取整（因为制冷主机数是整数）
        chiller_action = torch.clamp(chiller_action, 0.0, 5.0)
        chiller_action = torch.round(chiller_action)  # 取整
        chiller_log_prob = chiller_dist.log_prob(chiller_action)
        
        # 3. 温度（Normal，-8°C到-2°C）
        temp_dist = Normal(rl_outputs['temp_mean'], rl_outputs['temp_std'])
        temp_action = temp_dist.sample()
        # 强制约束到[-8, -2]
        temp_action = torch.clamp(temp_action, -8.0, -2.0)
        temp_log_prob = temp_dist.log_prob(temp_action)
        
        # 4. COP（Normal，>2.1，无上限）
        cop_dist = Normal(rl_outputs['cop_mean'], rl_outputs['cop_std'])
        cop_action = cop_dist.sample()
        # 强制约束到[2.1, +∞)，使用较大的上限值（如100）作为clip上限
        cop_action = torch.clamp(cop_action, 2.1, 100.0)
        cop_log_prob = cop_dist.log_prob(cop_action)
        
        # 总对数概率
        total_log_prob = fcu_log_prob + chiller_log_prob + temp_log_prob + cop_log_prob
        
        actions = {
            'fcu_count': fcu_action,
            'chiller_count': chiller_action,
            'temp': temp_action,
            'cop': cop_action
        }
        
        # 获取value，如果outputs中没有，则通过forward获取（会处理BatchNorm问题）
        if 'value' not in outputs:
            # 使用forward方法获取value，它会处理BatchNorm问题
            value_outputs = self.forward(obs, mode='rl')
            value = value_outputs['value']
        else:
            value = outputs['value']
        
        return actions, total_log_prob, value
    
    def evaluate_actions(self, obs: torch.Tensor, actions: Dict, mode='rl') -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        评估动作（用于PPO更新）
        
        Args:
            obs: 状态
            actions: 动作字典 {'fcu_count', 'chiller_count', 'temp', 'cop'}
        
        Returns:
            log_probs: 对数概率
            entropy: 熵
            value: 状态价值
        """
        # 对于单个样本（batch_size=1），BatchNorm在训练模式下会报错
        # 临时设置为eval模式，使用running statistics
        was_training = self.training
        if obs.shape[0] == 1 and was_training:
            self.eval()
        
        try:
            outputs = self.forward(obs, mode=mode)
        finally:
            # 恢复原来的训练状态
            if obs.shape[0] == 1 and was_training:
                self.train(was_training)
        
        if mode == 'rl':
            rl_outputs = outputs
        else:
            rl_outputs = outputs['rl']
        
        # 计算对数概率
        # 1. 冷风机数（Normal分布，回归任务）
        fcu_dist = Normal(rl_outputs['fcu_mean'], rl_outputs['fcu_std'])
        # 将动作转换为float（因为Normal分布需要连续值）
        fcu_action = actions['fcu_count'].float()
        fcu_log_prob = fcu_dist.log_prob(fcu_action)
        fcu_entropy = fcu_dist.entropy()
        
        # 2. 制冷主机数（Normal分布，回归任务）
        chiller_dist = Normal(rl_outputs['chiller_mean'], rl_outputs['chiller_std'])
        # 将动作转换为float（因为Normal分布需要连续值）
        chiller_action = actions['chiller_count'].float()
        chiller_log_prob = chiller_dist.log_prob(chiller_action)
        chiller_entropy = chiller_dist.entropy()
        
        # 3. 温度
        temp_dist = Normal(rl_outputs['temp_mean'], rl_outputs['temp_std'])
        temp_log_prob = temp_dist.log_prob(actions['temp'])
        temp_entropy = temp_dist.entropy()
        
        # 4. COP
        cop_dist = Normal(rl_outputs['cop_mean'], rl_outputs['cop_std'])
        cop_log_prob = cop_dist.log_prob(actions['cop'])
        cop_entropy = cop_dist.entropy()
        
        # 总对数概率和熵
        total_log_prob = fcu_log_prob + chiller_log_prob + temp_log_prob + cop_log_prob
        total_entropy = fcu_entropy + chiller_entropy + temp_entropy + cop_entropy
        
        # 获取value，如果outputs中没有，则通过forward获取（会处理BatchNorm问题）
        if 'value' not in outputs:
            # 使用forward方法获取value，它会处理BatchNorm问题
            value_outputs = self.forward(obs, mode='rl')
            value = value_outputs['value']
        else:
            value = outputs['value']
        
        return total_log_prob, total_entropy, value

