"""
从训练数据文件夹加载所有数据
支持两种格式：
1. 单个JSON文件（旧格式）
2. 按天存储的文件夹（新格式）

归一化参数定义（用于将原始值归一化到[0,1]范围）
"""

import os
import json
import numpy as np
from typing import List, Dict, Tuple
from datetime import datetime


# 归一化参数（用于将原始值归一化到[0,1]范围）
# 注意：已删除 fcu_count（当前冷风机数量），输入维度从12维减少到11维
NORMALIZATION_PARAMS = {
    'electricity_price_peak': (0.8, 1.2),      # 峰值电价
    'electricity_price_valley': (0.3, 0.6),    # 谷值电价
    'electricity_price_flat': (0.5, 0.8),      # 平值电价
    'indoor_temp': (-5.0, 5.0),
    'outdoor_temp': (-20.0, 40.0),
    'total_energy': (0.0, 100.0),
    'fcu_energy': (0.0, 50.0),
    'occupancy': (0, 8000),
    'chiller_energy': (0.0, 30.0),             # 0-30kW
    'pump_count': (0, 20),                      # 改为0-20
    'pump_energy': (0.0, 40.0)                  # 改为0-40kW（20台*2kW）
}


def normalize_value(value: float, min_val: float, max_val: float) -> float:
    """
    归一化单个值到[0,1]范围
    
    Args:
        value: 原始值
        min_val: 最小值
        max_val: 最大值
    
    Returns:
        归一化后的值
    """
    if max_val <= min_val:
        return 0.0
    return (value - min_val) / (max_val - min_val)


def normalize_input_features(input_features_raw: Dict) -> np.ndarray:
    """
    将11维输入特征的原始值归一化到[0,1]范围
    注意：已删除 fcu_count（当前冷风机数量），输入维度从12维减少到11维
    
    Args:
        input_features_raw: 原始输入特征字典
    
    Returns:
        normalized_features: 11维归一化特征数组
    """
    # 兼容旧格式（如果只有electricity_price，则三个值都使用它）
    if 'electricity_price' in input_features_raw and 'electricity_price_peak' not in input_features_raw:
        # 旧格式：只有一个电费价格，转换为三个值
        price = input_features_raw['electricity_price']
        electricity_price_peak = price if price > 0.8 else 1.0
        electricity_price_valley = price if price < 0.6 else 0.4
        electricity_price_flat = price if 0.5 <= price <= 0.8 else 0.65
    else:
        # 新格式：三个电费价格
        electricity_price_peak = input_features_raw.get('electricity_price_peak', 1.0)
        electricity_price_valley = input_features_raw.get('electricity_price_valley', 0.4)
        electricity_price_flat = input_features_raw.get('electricity_price_flat', 0.65)
    
    normalized = np.array([
        normalize_value(electricity_price_peak, *NORMALIZATION_PARAMS['electricity_price_peak']),
        normalize_value(electricity_price_valley, *NORMALIZATION_PARAMS['electricity_price_valley']),
        normalize_value(electricity_price_flat, *NORMALIZATION_PARAMS['electricity_price_flat']),
        normalize_value(input_features_raw['indoor_temp'], *NORMALIZATION_PARAMS['indoor_temp']),
        normalize_value(input_features_raw['outdoor_temp'], *NORMALIZATION_PARAMS['outdoor_temp']),
        normalize_value(input_features_raw['total_energy'], *NORMALIZATION_PARAMS['total_energy']),
        normalize_value(input_features_raw['fcu_energy'], *NORMALIZATION_PARAMS['fcu_energy']),
        normalize_value(input_features_raw['occupancy'], *NORMALIZATION_PARAMS['occupancy']),
        normalize_value(input_features_raw['chiller_energy'], *NORMALIZATION_PARAMS['chiller_energy']),
        normalize_value(input_features_raw['pump_count'], *NORMALIZATION_PARAMS['pump_count']),
        normalize_value(input_features_raw['pump_energy'], *NORMALIZATION_PARAMS['pump_energy'])
    ], dtype=np.float32)
    
    return normalized


def load_training_data_from_folder(data_dir: str) -> List[Dict]:
    """
    从文件夹中加载所有按天存储的训练数据
    
    Args:
        data_dir: 数据文件夹路径
    
    Returns:
        data: 训练数据列表
    """
    data = []
    
    if not os.path.exists(data_dir):
        raise FileNotFoundError(f"数据文件夹不存在: {data_dir}")
    
    # 获取所有JSON文件（排除summary.json）
    json_files = [f for f in os.listdir(data_dir) 
                  if f.endswith('.json') and f != 'summary.json']
    
    # 按文件名排序（确保日期顺序）
    json_files.sort()
    
    print(f"从文件夹加载数据: {data_dir}")
    print(f"找到 {len(json_files)} 个数据文件...")
    
    for json_file in json_files:
        file_path = os.path.join(data_dir, json_file)
        try:
            with open(file_path, 'r', encoding='utf-8') as f:
                record = json.load(f)
                
                # 处理新格式：只有原始值，需要归一化
                if 'input_features_raw' in record and 'input_features' not in record:
                    # 新格式：归一化原始值
                    input_features_raw = record['input_features_raw']
                    record['input_features'] = normalize_input_features(input_features_raw).tolist()
                    # 为了兼容性，也保留raw_values（用于奖励计算）
                    record['raw_values'] = input_features_raw
                elif 'input_features' in record:
                    # 旧格式：已经有归一化值，兼容处理
                    if 'raw_values' not in record and 'input_features_raw' in record:
                        record['raw_values'] = record['input_features_raw']
                
                data.append(record)
        except Exception as e:
            print(f"警告: 无法加载文件 {json_file}: {e}")
            continue
    
    print(f"成功加载 {len(data)} 个样本")
    return data


def load_training_data_from_file(data_file: str) -> List[Dict]:
    """
    从单个JSON文件加载训练数据（旧格式）
    
    Args:
        data_file: 数据文件路径
    
    Returns:
        data: 训练数据列表
    """
    if not os.path.exists(data_file):
        raise FileNotFoundError(f"数据文件不存在: {data_file}")
    
    with open(data_file, 'r', encoding='utf-8') as f:
        data_dict = json.load(f)
    
    # 检查数据格式
    if 'data' in data_dict:
        # 新格式：包含metadata和data
        data = data_dict['data']
    else:
        # 旧格式：直接是列表
        data = data_dict if isinstance(data_dict, list) else [data_dict]
    
    print(f"从文件加载数据: {data_file}")
    print(f"成功加载 {len(data)} 个样本")
    return data


def load_training_data(data_path: str) -> List[Dict]:
    """
    自动检测数据格式并加载训练数据
    支持：
    1. 文件夹路径（按天存储格式）
    2. 文件路径（单个JSON文件格式）
    
    Args:
        data_path: 数据路径（文件夹或文件）
    
    Returns:
        data: 训练数据列表
    """
    if os.path.isdir(data_path):
        # 是文件夹，按天加载
        return load_training_data_from_folder(data_path)
    elif os.path.isfile(data_path):
        # 是文件，直接加载
        return load_training_data_from_file(data_path)
    else:
        raise ValueError(f"无效的数据路径: {data_path}")

