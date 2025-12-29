"""
增量学习脚本
使用已有的 ppo_energy_saving.pt 模型，结合新数据进行增量学习
"""

import argparse
import os
import sys
import torch
import random
import numpy as np

# 添加当前目录到路径
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from XueChangRongShuang import (
    incremental_learning,
    SkiResortEnergyEnv,
    ActorCritic,
    load_actual_energy_data,
    evaluate_policy,
    PPOConfig
)
import pandas as pd


def main():
    parser = argparse.ArgumentParser(description="增量学习工具 - 使用已有模型进行增量训练")
    parser.add_argument("--model", type=str, default="ppo_energy_saving.pt",
                       help="已有模型文件路径（默认: ppo_energy_saving.pt）")
    parser.add_argument("--data", type=str, required=True,
                       help="新数据文件路径（JSON格式，用于增量学习）")
    parser.add_argument("--learning-rate", type=float, default=1e-4,
                       help="学习率（默认: 1e-4，增量学习建议使用较小学习率）")
    parser.add_argument("--epochs", type=int, default=5,
                       help="训练轮数（默认: 5）")
    parser.add_argument("--save-model", type=str, default=None,
                       help="保存更新后模型的路径（默认: 覆盖原模型）")
    parser.add_argument("--seed", type=int, default=42,
                       help="随机种子（默认: 42）")
    parser.add_argument("--eval", action="store_true",
                       help="训练后评估模型性能")
    
    args = parser.parse_args()
    
    # 设置随机种子
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    
    print("=" * 80)
    print("增量学习工具")
    print("=" * 80)
    print(f"模型文件: {args.model}")
    print(f"新数据文件: {args.data}")
    print(f"学习率: {args.learning_rate}")
    print(f"训练轮数: {args.epochs}")
    print(f"随机种子: {args.seed}")
    
    # 检查模型文件是否存在
    if not os.path.exists(args.model):
        print(f"\n[错误] 模型文件不存在: {args.model}")
        print("请先训练模型或检查文件路径")
        return
    
    # 检查数据文件是否存在
    if not os.path.exists(args.data):
        print(f"\n[错误] 数据文件不存在: {args.data}")
        return
    
    # 加载数据以检查格式
    print(f"\n【步骤1】检查数据文件...")
    try:
        import json
        with open(args.data, 'r', encoding='utf-8') as f:
            json_data = json.load(f)
        
        if 'export_info' in json_data and 'data' in json_data:
            device_records = json_data.get('data', [])
            print(f"[OK] 数据文件格式正确，包含 {len(device_records)} 条设备记录")
            
            # 统计日期
            dates = set(r.get('consumption_date', '') for r in device_records)
            print(f"[OK] 数据日期范围: {min(dates)} 至 {max(dates)}，共 {len(dates)} 天")
        else:
            print("[警告] 数据格式可能不是标准格式，将尝试加载...")
    except Exception as e:
        print(f"[警告] 检查数据文件时出错: {e}")
    
    # 执行增量学习
    print(f"\n【步骤2】开始增量学习...")
    try:
        updated_policy = incremental_learning(
            model_path=args.model,
            new_data_file=args.data,
            learning_rate=args.learning_rate,
            epochs=args.epochs
        )
        
        print(f"\n【步骤3】保存更新后的模型...")
        save_path = args.save_model if args.save_model else args.model
        
        # 如果覆盖原模型，先备份
        if save_path == args.model and os.path.exists(args.model):
            backup_path = args.model.replace('.pt', '_backup.pt')
            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            # 使用map_location确保兼容性
            backup_state = torch.load(args.model, map_location=device)
            torch.save(backup_state, backup_path)
            print(f"[OK] 已备份原模型到: {backup_path}")
        
        torch.save(updated_policy.state_dict(), save_path)
        print(f"[OK] 更新后的模型已保存到: {save_path}")
        
        # 评估模型（可选）
        if args.eval:
            print(f"\n【步骤4】评估模型性能...")
            try:
                # 加载数据创建环境
                data = load_actual_energy_data(args.data)
                env = SkiResortEnergyEnv(data)
                cfg = PPOConfig()
                
                eval_return, _ = evaluate_policy(env, updated_policy, cfg)
                print(f"[OK] 评估回报: {eval_return:.2f}")
            except Exception as e:
                print(f"[警告] 评估失败: {e}")
        
        print("\n" + "=" * 80)
        print("增量学习完成！")
        print("=" * 80)
        
    except Exception as e:
        print(f"\n[错误] 增量学习失败: {e}")
        import traceback
        traceback.print_exc()
        return


if __name__ == "__main__":
    main()
