"""
工业级自动化策略建议系统
实现多种机器学习方法驱动的策略生成
"""

import pandas as pd
import numpy as np
from typing import Dict, List, Tuple, Optional
from sklearn.ensemble import RandomForestRegressor
from sklearn.cluster import KMeans
import torch
import torch.nn as nn
from dataclasses import dataclass
from datetime import datetime, timedelta
import json
import sys
import os

# 添加路径以导入ActorCritic类
sys.path.append(os.path.dirname(__file__))

# 导入ActorCritic类定义
try:
    from XueChangRongShuang import ActorCritic
except ImportError:
    # 如果直接导入失败，尝试定义一个简化的版本
    class ActorCritic(nn.Module):
        """简化的ActorCritic类用于加载模型"""
        def __init__(self, obs_dim: int = 10, act_dim: int = 20):
            super().__init__()
            hidden_size = 128

            self.feature_extractor = nn.Sequential(
                nn.Linear(obs_dim, hidden_size),
                nn.ReLU(),
                nn.Linear(hidden_size, hidden_size),
                nn.ReLU()
            )

            self.actor = nn.Linear(hidden_size, act_dim)
            self.critic = nn.Linear(hidden_size, 1)

        def forward(self, x):
            features = self.feature_extractor(x)
            logits = self.actor(features)
            value = self.critic(features)
            return logits, value


@dataclass
class StrategyRecommendation:
    """策略建议数据类"""
    scenario: str
    energy_level: str
    confidence: float
    reasoning: str
    alternative_options: List[Dict]
    expected_savings: float
    risk_level: str
    timestamp: datetime


class AutomatedStrategySystem:
    """工业级自动化策略建议系统"""

    def __init__(self, model_path: str = None):
        self.model_path = model_path
        self.policy = None
        self.performance_predictor = None
        self.scenario_analyzer = None

        # 策略缓存
        self.strategy_cache = {}
        self.performance_history = []

        # 约束条件
        self.constraints = {
            'max_energy_saving': 0.4,  # 最大节能40%
            'min_temperature_threshold': 0.0,  # 温度阈值
            'max_devices_offline': 0.3,  # 最大设备离线比例
            'response_time_limit': 300  # 响应时间限制(秒)
        }

        # 初始化子系统
        self._initialize_subsystems()

    def _initialize_subsystems(self):
        """初始化各个子系统"""
        # 1. 加载PPO策略模型
        if self.model_path and os.path.exists(self.model_path):
            try:
                # 确定设备
                device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

                # 实例化ActorCritic模型（obs_dim=10, act_dim=20）
                obs_dim = 10  # 状态维度
                act_dim = 20  # 动作维度（4个场景 × 5个节能级别）
                self.policy = ActorCritic(obs_dim, act_dim).to(device)

                # 加载模型状态字典
                state_dict = torch.load(self.model_path, map_location=device)
                self.policy.load_state_dict(state_dict)

                # 设置为评估模式
                self.policy.eval()

                print("[OK] PPO策略模型加载成功")
            except Exception as e:
                print(f"[ERROR] PPO模型加载失败: {e}")
                self.policy = None
        else:
            print("[INFO] 未找到PPO模型文件，跳过模型加载")
            self.policy = None

        # 2. 初始化性能预测器（随机森林）
        self.performance_predictor = RandomForestRegressor(
            n_estimators=100,
            random_state=42,
            max_depth=10
        )

        # 3. 初始化场景分析器（聚类分析）
        self.scenario_analyzer = KMeans(n_clusters=5, random_state=42)

    def generate_automated_strategy(self, current_state: Dict,
                                   historical_data: pd.DataFrame,
                                   constraints: Dict = None) -> List[StrategyRecommendation]:
        """
        生成自动化策略建议

        Args:
            current_state: 当前系统状态
            historical_data: 历史数据
            constraints: 约束条件

        Returns:
            策略建议列表
        """

        if constraints:
            self.constraints.update(constraints)

        recommendations = []

        # 1. 基于PPO模型的策略生成
        if self.policy:
            ppo_recommendations = self._generate_ppo_based_strategy(current_state)
            recommendations.extend(ppo_recommendations)

        # 2. 基于历史模式的策略生成
        pattern_recommendations = self._generate_pattern_based_strategy(historical_data, current_state)
        recommendations.extend(pattern_recommendations)

        # 3. 基于性能预测的策略生成
        performance_recommendations = self._generate_performance_based_strategy(historical_data, current_state)
        recommendations.extend(performance_recommendations)

        # 4. 基于约束优化的策略生成
        optimized_recommendations = self._generate_constraint_optimized_strategy(
            recommendations, current_state
        )

        return optimized_recommendations

    def _generate_ppo_based_strategy(self, current_state: Dict) -> List[StrategyRecommendation]:
        """基于PPO模型生成策略"""
        recommendations = []

        # 检查模型是否已加载
        if self.policy is None:
            print("[WARNING] PPO模型未加载，跳过PPO策略生成")
            return recommendations

        try:
            # 构建状态向量
            state_vector = self._build_state_vector(current_state)

            # 确定设备
            device = next(self.policy.parameters()).device

            # 模型推理
            with torch.no_grad():
                state_tensor = torch.FloatTensor(state_vector).unsqueeze(0).to(device)
                logits, value = self.policy(state_tensor)
                probs = torch.softmax(logits, dim=-1)

                # 分析每个场景的最优策略
                for scenario_idx, scenario_name in enumerate(['制冷主机', '蒸发冷', '循环泵', '造雪系统']):
                    scenario_probs = probs[0, scenario_idx*5:(scenario_idx+1)*5]
                    best_action_idx = torch.argmax(scenario_probs).item()

                    energy_levels = ['无节能', '轻度节能(10%)', '中度节能(20%)', '重度节能(30%)', '极重度节能(40%)']

                    # 生成替代选项
                    alternative_options = []
                    for i, prob in enumerate(scenario_probs):
                        if i != best_action_idx and prob > 0.1:  # 概率>10%的选项
                            alternative_options.append({
                                'energy_level': energy_levels[i],
                                'probability': prob.item(),
                                'expected_savings': self._calculate_expected_savings(scenario_name, i)
                            })

                    recommendation = StrategyRecommendation(
                        scenario=scenario_name,
                        energy_level=energy_levels[best_action_idx],
                        confidence=scenario_probs[best_action_idx].item(),
                        reasoning=f"PPO模型预测，基于当前状态分析",
                        alternative_options=alternative_options,
                        expected_savings=self._calculate_expected_savings(scenario_name, best_action_idx),
                        risk_level=self._assess_risk_level(scenario_name, best_action_idx, current_state),
                        timestamp=datetime.now()
                    )
                    recommendations.append(recommendation)

        except Exception as e:
            print(f"PPO策略生成失败: {e}")

        return recommendations

    def _generate_pattern_based_strategy(self, historical_data: pd.DataFrame,
                                       current_state: Dict) -> List[StrategyRecommendation]:
        """基于历史模式的策略生成"""
        recommendations = []

        try:
            # 分析相似历史场景
            similar_patterns = self._find_similar_patterns(historical_data, current_state)

            if not similar_patterns.empty:
                # 计算历史成功策略
                successful_strategies = self._analyze_successful_strategies(similar_patterns)

                for scenario in ['制冷主机', '蒸发冷', '循环泵', '造雪系统']:
                    if scenario in successful_strategies:
                        strategy_info = successful_strategies[scenario]

                        recommendation = StrategyRecommendation(
                            scenario=scenario,
                            energy_level=strategy_info['best_level'],
                            confidence=strategy_info['confidence'],
                            reasoning=f"基于{len(similar_patterns)}个相似历史场景分析",
                            alternative_options=strategy_info['alternatives'],
                            expected_savings=strategy_info['expected_savings'],
                            risk_level='low',  # 历史验证的策略风险较低
                            timestamp=datetime.now()
                        )
                        recommendations.append(recommendation)

        except Exception as e:
            print(f"模式策略生成失败: {e}")

        return recommendations

    def _generate_performance_based_strategy(self, historical_data: pd.DataFrame,
                                           current_state: Dict) -> List[StrategyRecommendation]:
        """基于性能预测的策略生成"""
        recommendations = []

        try:
            # 训练性能预测模型（如果有足够数据）
            if len(historical_data) > 100:
                self._train_performance_predictor(historical_data)

                # 预测不同策略的性能
                for scenario in ['制冷主机', '蒸发冷', '循环泵', '造雪系统']:
                    performance_predictions = self._predict_strategy_performance(
                        scenario, current_state
                    )

                    if performance_predictions:
                        # 选择性能最佳的策略
                        best_strategy = max(performance_predictions.items(),
                                          key=lambda x: x[1]['performance_score'])

                        recommendation = StrategyRecommendation(
                            scenario=scenario,
                            energy_level=best_strategy[0],
                            confidence=best_strategy[1]['confidence'],
                            reasoning="基于性能预测模型分析",
                            alternative_options=best_strategy[1]['alternatives'],
                            expected_savings=best_strategy[1]['expected_savings'],
                            risk_level='medium',
                            timestamp=datetime.now()
                        )
                        recommendations.append(recommendation)

        except Exception as e:
            print(f"性能策略生成失败: {e}")

        return recommendations

    def _generate_constraint_optimized_strategy(self, base_recommendations: List[StrategyRecommendation],
                                              current_state: Dict) -> List[StrategyRecommendation]:
        """基于约束优化的策略生成"""
        optimized_recommendations = []

        try:
            # 应用约束条件优化
            for rec in base_recommendations:
                # 检查约束条件
                if self._check_constraints(rec, current_state):
                    # 应用风险调整
                    adjusted_rec = self._apply_risk_adjustment(rec, current_state)

                    # 应用时间窗口优化
                    time_optimized_rec = self._apply_time_window_optimization(adjusted_rec, current_state)

                    optimized_recommendations.append(time_optimized_rec)

        except Exception as e:
            print(f"约束优化失败: {e}")
            # 返回原始推荐
            return base_recommendations

        return optimized_recommendations

    def _build_state_vector(self, current_state: Dict) -> np.ndarray:
        """构建状态向量（10维）"""
        try:
            # 从current_state中提取各项数据
            chiller_hosts = current_state.get('chiller_hosts', 0)
            evaporative_cooling = current_state.get('evaporative_cooling', 0)
            circulation_pumps = current_state.get('circulation_pumps', 0)
            snowmaking = current_state.get('snowmaking', 0)
            total_energy = current_state.get('total_energy', chiller_hosts + evaporative_cooling + circulation_pumps + snowmaking)

            # 是否节假日（0或1）
            is_holiday = 1 if current_state.get('is_holiday', False) else 0

            # 时间信息
            day_of_year = current_state.get('day_of_year', 1)  # 1-365
            month = current_state.get('month', 1)  # 1-12

            # 历史平均值（如果没有历史数据，使用当前值）
            hist_chiller = current_state.get('hist_chiller_avg', chiller_hosts)
            hist_total = current_state.get('hist_total_avg', total_energy)

            # 归一化处理（基于典型值）
            max_chiller = max(30000, chiller_hosts, hist_chiller * 1.5)
            max_total = max(40000, total_energy, hist_total * 1.5)

            # 构建10维状态向量
            obs = np.array([
                chiller_hosts / max_chiller,        # 制冷主机能耗（归一化）
                evaporative_cooling / 3000.0,       # 蒸发冷能耗（归一化）
                circulation_pumps / 6000.0,         # 循环泵能耗（归一化）
                snowmaking / 1000.0,               # 造雪系统能耗（归一化）
                total_energy / max_total,           # 总能耗（归一化）
                is_holiday,                         # 是否节假日
                day_of_year / 365.0,               # 年内第几天（归一化）
                month / 12.0,                      # 月份（归一化）
                hist_chiller / max_chiller,        # 历史制冷主机平均（归一化）
                hist_total / max_total             # 历史总能耗平均（归一化）
            ], dtype=np.float32)

            return obs

        except Exception as e:
            print(f"构建状态向量失败: {e}，使用默认向量")
            # 返回一个合理的默认向量
            return np.array([0.5, 0.2, 0.3, 0.1, 0.8, 0, 0.5, 0.5, 0.4, 0.7], dtype=np.float32)

    def _calculate_expected_savings(self, scenario: str, energy_level_idx: int) -> float:
        """计算预期节能"""
        savings_rates = [0.0, 0.1, 0.2, 0.3, 0.4]  # 对应5个节能级别

        # 根据场景调整节能系数
        scenario_multipliers = {
            '制冷主机': 1.0,
            '蒸发冷': 0.8,
            '循环泵': 0.9,
            '造雪系统': 0.6
        }

        base_savings = savings_rates[energy_level_idx]
        multiplier = scenario_multipliers.get(scenario, 1.0)

        return base_savings * multiplier

    def _assess_risk_level(self, scenario: str, energy_level_idx: int, current_state: Dict) -> str:
        """评估风险等级"""
        # 高节能级别 + 高负荷时段 = 高风险
        if energy_level_idx >= 3:  # 重度或极重度节能
            if current_state.get('is_holiday', False) or current_state.get('high_load_period', False):
                return 'high'
            else:
                return 'medium'
        else:
            return 'low'

    def _find_similar_patterns(self, historical_data: pd.DataFrame, current_state: Dict) -> pd.DataFrame:
        """查找相似历史模式"""
        # 实现相似性匹配逻辑
        # 这里应该基于当前状态找到相似的历史数据
        return historical_data.head(50)  # 示例：返回前50条记录

    def _analyze_successful_strategies(self, similar_patterns: pd.DataFrame) -> Dict:
        """分析成功的策略"""
        # 实现成功策略分析逻辑
        return {}  # 示例返回空字典

    def _train_performance_predictor(self, historical_data: pd.DataFrame):
        """训练性能预测器"""
        # 实现性能预测器训练逻辑
        pass

    def _predict_strategy_performance(self, scenario: str, current_state: Dict) -> Dict:
        """预测策略性能"""
        # 实现策略性能预测逻辑
        return {}  # 示例返回空字典

    def _check_constraints(self, recommendation: StrategyRecommendation, current_state: Dict) -> bool:
        """检查约束条件"""
        # 检查节能幅度约束
        expected_savings = recommendation.expected_savings
        if expected_savings > self.constraints['max_energy_saving']:
            return False

        # 检查设备离线约束
        # 实现具体的约束检查逻辑

        return True

    def _apply_risk_adjustment(self, recommendation: StrategyRecommendation, current_state: Dict) -> StrategyRecommendation:
        """应用风险调整"""
        # 根据风险等级调整建议
        if recommendation.risk_level == 'high':
            # 为高风险策略提供更多替代选项和警告
            recommendation.reasoning += " [高风险策略，建议谨慎执行]"

        return recommendation

    def _apply_time_window_optimization(self, recommendation: StrategyRecommendation, current_state: Dict) -> StrategyRecommendation:
        """应用时间窗口优化"""
        # 根据时间窗口优化策略
        current_hour = datetime.now().hour

        if 22 <= current_hour <= 6:  # 夜间
            recommendation.reasoning += " [夜间时段，可适当提高节能级别]"
        elif 8 <= current_hour <= 18:  # 白天高峰
            recommendation.reasoning += " [高峰时段，优先保证服务质量]"

        return recommendation

    def update_performance_feedback(self, strategy: StrategyRecommendation, actual_performance: Dict):
        """更新性能反馈，用于持续学习"""
        feedback_record = {
            'strategy': strategy,
            'actual_performance': actual_performance,
            'timestamp': datetime.now(),
            'accuracy_score': self._calculate_accuracy_score(strategy, actual_performance)
        }

        self.performance_history.append(feedback_record)

        # 如果积累了足够的数据，重新训练模型
        if len(self.performance_history) >= 100:
            self._retrain_models()

    def _calculate_accuracy_score(self, strategy: StrategyRecommendation, actual_performance: Dict) -> float:
        """计算准确性分数"""
        # 实现准确性计算逻辑
        return 0.8  # 示例分数

    def _retrain_models(self):
        """重新训练模型"""
        # 实现模型重新训练逻辑
        print("重新训练模型...")
        # 这里可以实现在线学习或模型更新逻辑


# 使用示例
if __name__ == "__main__":
    # 初始化自动化策略系统
    strategy_system = AutomatedStrategySystem(model_path="../ppo_energy_saving.pt")

    # 示例当前状态（必须包含构建状态向量所需的所有字段）
    current_state = {
        'chiller_hosts': 25000,      # 制冷主机能耗
        'evaporative_cooling': 2000, # 蒸发冷能耗
        'circulation_pumps': 5000,   # 循环泵能耗
        'snowmaking': 100,           # 造雪系统能耗
        'total_energy': 32100,       # 总能耗
        'is_holiday': False,         # 是否节假日
        'day_of_year': 345,          # 年内第几天
        'month': 12,                 # 月份
        'hist_chiller_avg': 24000,   # 历史制冷主机平均能耗
        'hist_total_avg': 31000      # 历史总能耗平均
    }

    # 示例历史数据
    historical_data = pd.DataFrame({
        'date': pd.date_range('2024-01-01', periods=365),
        'total_energy': np.random.normal(35000, 5000, 365),
        'strategy_effectiveness': np.random.uniform(0.5, 0.95, 365)
    })

    # 生成自动化策略
    recommendations = strategy_system.generate_automated_strategy(
        current_state, historical_data
    )

    # 输出推荐结果
    print(f"生成了 {len(recommendations)} 条策略建议：")
    for rec in recommendations:
        print(f"- {rec.scenario}: {rec.energy_level} "
              f"(置信度: {rec.confidence:.2f}, "
              f"预期节能: {rec.expected_savings:.1%})")
        print(f"  理由: {rec.reasoning}")
        print(f"  风险等级: {rec.risk_level}")
        if rec.alternative_options:
            print(f"  替代选项: {len(rec.alternative_options)} 个")
        print()