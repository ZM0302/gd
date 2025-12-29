"""
每日策略建议工具
功能：
1. 加载训练好的模型
2. 根据当天的能耗数据给出策略建议
3. 支持增量学习（使用新数据更新模型）
"""

import argparse
import json
import os
import sys
import torch
import numpy as np
import pandas as pd
from datetime import datetime

# 添加父目录到路径
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from XueChangRongShuang import (
    ActorCritic,
    SkiResortEnergyEnv,
    PPOConfig,
    get_daily_strategy_recommendation,
    incremental_learning,
    load_actual_energy_data
)


def load_model(model_path: str, obs_dim: int = 10, act_dim: int = 20):
    """加载训练好的模型"""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"模型文件不存在: {model_path}")
    
    policy = ActorCritic(obs_dim, act_dim).to(device)
    policy.load_state_dict(torch.load(model_path, map_location=device))
    policy.eval()
    
    print(f"[OK] 已加载模型: {model_path}")
    return policy, device


def recommend_from_daily_data(model_path: str, daily_data_file: str):
    """从每日数据文件生成策略建议"""
    # 加载数据
    with open(daily_data_file, 'r', encoding='utf-8') as f:
        raw_data = json.load(f)
    
    device_records = raw_data.get('data', [])
    if not device_records:
        raise ValueError("数据文件中没有找到有效数据")
    
    # 转换为DataFrame格式
    data = load_actual_energy_data(daily_data_file)
    
    if len(data) == 0:
        raise ValueError("数据为空")
    
    # 使用最新一天的数据
    latest_row = data.iloc[-1]
    
    # 构建每日数据字典
    daily_data = {
        'date': latest_row['date'].strftime('%Y-%m-%d') if hasattr(latest_row['date'], 'strftime') else str(latest_row['date']),
        'chiller_hosts': float(latest_row.get('chiller_hosts', latest_row.get('cooling_room1', 0))),
        'evaporative_cooling': float(latest_row.get('evaporative_cooling', latest_row.get('ice_storage', 0))),
        'circulation_pumps': float(latest_row.get('circulation_pumps', latest_row.get('cooling_room2', 0))),
        'snowmaking': float(latest_row.get('snowmaking', 0)),
        'total_energy': float(latest_row['total_energy']),
        'is_holiday': int(latest_row['is_holiday'])
    }
    
    # 加载模型
    policy, device = load_model(model_path)
    
    # 获取策略建议
    recommendation = get_daily_strategy_recommendation(policy, daily_data)
    
    return recommendation


def print_recommendation(recommendation: dict):
    """打印策略建议"""
    print("\n" + "=" * 80)
    print("每日节能策略建议")
    print("=" * 80)
    print(f"日期: {recommendation['date']}")
    print(f"是否节假日: {'是' if recommendation['is_holiday'] else '否'}")
    print(f"\n当前能耗情况:")
    energy = recommendation['current_energy']
    print(f"  制冷主机: {energy['chiller_hosts']:.2f} kWh")
    print(f"  蒸发冷: {energy['evaporative_cooling']:.2f} kWh")
    print(f"  循环泵: {energy['circulation_pumps']:.2f} kWh")
    print(f"  造雪系统: {energy['snowmaking']:.2f} kWh")
    print(f"  总能耗: {energy['total']:.2f} kWh")
    
    print(f"\n推荐策略:")
    print(f"  场景: {recommendation['recommended_scenario']}")
    print(f"  节能级别: {recommendation['recommended_energy_level']}")
    print(f"  状态价值: {recommendation['state_value']:.2f}")
    
    print(f"\nTop 5策略建议:")
    for i, rec in enumerate(recommendation['top_recommendations'], 1):
        print(f"  {i}. {rec['scenario']} - {rec['energy_level']} "
              f"(概率: {rec['probability']*100:.2f}%)")
    
    print("=" * 80)


def main():
    parser = argparse.ArgumentParser(description="每日策略建议工具")
    parser.add_argument("--model", type=str, default="ppo_energy_saving.pt",
                       help="模型文件路径")
    parser.add_argument("--data", type=str, required=True,
                       help="当日能耗数据文件路径（JSON格式）")
    parser.add_argument("--incremental", action="store_true",
                       help="是否进行增量学习")
    parser.add_argument("--save-model", type=str, default=None,
                       help="增量学习后保存模型路径（默认覆盖原模型）")
    
    args = parser.parse_args()
    
    print("=" * 80)
    print("每日策略建议工具")
    print("=" * 80)
    
    # 生成策略建议
    try:
        recommendation = recommend_from_daily_data(args.model, args.data)
        print_recommendation(recommendation)
        
        # 保存建议到JSON文件
        output_file = f"strategy_recommendation_{recommendation['date']}.json"
        with open(output_file, 'w', encoding='utf-8') as f:
            json.dump(recommendation, f, ensure_ascii=False, indent=2)
        print(f"\n[OK] 策略建议已保存到: {output_file}")
        
    except Exception as e:
        print(f"\n[错误] 生成策略建议失败: {e}")
        import traceback
        traceback.print_exc()
        return
    
    # 增量学习（可选）
    if args.incremental:
        try:
            print("\n" + "=" * 80)
            print("开始增量学习...")
            print("=" * 80)
            
            updated_policy = incremental_learning(
                args.model,
                args.data,
                learning_rate=1e-4,
                epochs=5
            )
            
            save_path = args.save_model if args.save_model else args.model
            torch.save(updated_policy.state_dict(), save_path)
            print(f"\n[OK] 更新后的模型已保存到: {save_path}")
            
        except Exception as e:
            print(f"\n[错误] 增量学习失败: {e}")
            import traceback
            traceback.print_exc()


if __name__ == "__main__":
    main()
