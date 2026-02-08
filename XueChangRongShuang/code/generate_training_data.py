"""
训练数据生成脚本
生成11维输入特征和4维标签（365天数据，考虑季节性变化）
注意：已删除输入特征中的 fcu_count（当前冷风机数量），输入维度从12维减少到11维
"""

import numpy as np
import pandas as pd
import json
from datetime import datetime, timedelta
import os


def calculate_target_fcu(outdoor_temp, indoor_temp, occupancy, electricity_price):
    """
    计算理想冷风机数（0-82）
    业务规则：
    - 室外温度越高，需要越多
    - 人员越多，需要越多
    - 室内温度越高，需要越多
    - 电费峰值时减少
    """
    # 基础数量
    base_fcu = 20
    
    # 室外温度影响（线性映射，更平滑，确保相似输入产生相似输出）
    # 温度范围：-20°C到40°C，映射到0-30台
    outdoor_temp_normalized = (outdoor_temp + 20) / 60.0  # 归一化到[0,1]
    outdoor_temp_normalized = np.clip(outdoor_temp_normalized, 0, 1)
    temp_factor = outdoor_temp_normalized * 30  # 映射到0-30台
    
    # 人员影响（线性映射，更平滑）
    # 人员范围：0-8000，映射到0-25台
    occupancy_normalized = occupancy / 8000.0  # 归一化到[0,1]
    occupancy_normalized = np.clip(occupancy_normalized, 0, 1)
    occupancy_factor = occupancy_normalized * 25  # 映射到0-25台
    
    # 室内温度影响（线性映射，更平滑）
    # 温度范围：-5°C到5°C，映射到0-15台
    indoor_temp_normalized = (indoor_temp + 5) / 10.0  # 归一化到[0,1]
    indoor_temp_normalized = np.clip(indoor_temp_normalized, 0, 1)
    indoor_temp_factor = indoor_temp_normalized * 15  # 映射到0-15台
    
    # 电费影响（峰值时减少）
    if electricity_price > 0.8:  # 峰值
        price_factor = -10  # 减少10台
    elif electricity_price < 0.5:  # 谷值
        price_factor = 5    # 增加5台
    else:  # 平值
        price_factor = 0
    
    target = base_fcu + temp_factor + occupancy_factor + indoor_temp_factor + price_factor
    target = int(np.clip(target, 0, 82))
    
    return target


def calculate_target_chiller(indoor_temp, target_temp, electricity_price, total_energy):
    """
    计算理想制冷主机数（0-5）- 输出标签
    注意：这是输出标签的理想值，输入特征中的chiller_count可以是0-82
    业务规则：
    - 温差越大，需要越多（线性映射，更平滑）
    - 电费峰值时尽可能少
    - 电费谷值时可以多
    改进：使用线性映射替代阶跃式判断，确保相似输入产生相似输出
    """
    # 计算需要的制冷量（温差）
    temp_diff = indoor_temp - target_temp
    
    # 温差范围：假设-5°C到15°C，映射到0-5台（线性映射）
    # 温差越大，需要越多制冷主机
    temp_diff_normalized = (temp_diff + 5) / 20.0  # 归一化到[0,1]，假设温差范围-5到15
    temp_diff_normalized = np.clip(temp_diff_normalized, 0, 1)
    base = temp_diff_normalized * 4 + 1  # 映射到1-5台（至少1台）
    
    # 电费影响
    if electricity_price > 0.8:  # 峰值，尽可能少
        base = max(1, base - 0.5)  # 减少0.5台（更平滑）
    elif electricity_price < 0.5:  # 谷值，可以多
        base = min(5, base + 0.5)  # 增加0.5台（更平滑）
    # 平值：不调整
    
    return int(np.clip(base, 0, 5))


def calculate_target_temp(electricity_price, outdoor_temp, occupancy):
    """
    计算制冷温度标签（-8°C到-2°C）
    业务规则：
    - 峰值时：维持-3°C
    - 谷值时：根据室外温度和人数确定，确保相似输入产生相似输出
    - 根据室外温度微调
    """
    if electricity_price > 0.8:  # 峰值
        target = -3.0  # 维持最低运行温度
    else:  # 谷值或平值
        # 根据室外温度确定基础温度（确定性，减少随机性）
        if outdoor_temp > 30:  # 非常热
            base_target = -9.0
        elif outdoor_temp > 25:  # 很热
            base_target = -8.5
        elif outdoor_temp > 20:  # 较热
            base_target = -8.0
        elif outdoor_temp > 15:  # 适中
            base_target = -7.5
        else:  # 较冷
            base_target = -7.0
        
        # 根据人数微调（人数越多，温度可以更低）
        if occupancy > 6000:
            occupancy_adjust = -0.5
        elif occupancy > 3000:
            occupancy_adjust = -0.3
        else:
            occupancy_adjust = 0.0
        
        target = base_target + occupancy_adjust
        
        # 添加小幅随机性（±0.3），而不是大范围随机（-10到-8）
        target += np.random.normal(0, 0.3)
    
    # 根据室外温度微调
    if outdoor_temp > 25:  # 室外很热
        target = max(target - 0.5, -8.0)  # 可以更低，但限制在-8以上
    
    return np.clip(target, -8.0, -2.0)


def calculate_target_cop(chiller_count, chiller_energy, total_energy):
    """
    计算COP标签（>2.1，合理范围2.1-10.0）
    业务规则：COP = 系统效率 = 总制冷量 / 总能耗
    修正：COP应该反映系统整体效率，而不是单台设备的理论值
    """
    if chiller_count == 0 or chiller_energy <= 0:
        return 2.5  # 默认值
    
    # 修正COP计算逻辑：
    # 1. 假设单台制冷主机在满负荷时COP约为3.0-4.0
    # 2. 根据实际能耗调整（能耗越低，COP越高）
    # 3. 考虑多台设备的协同效率
    
    # 基础COP（单台设备在理想状态下的COP）
    base_cop_per_chiller = 3.5
    
    # 根据能耗效率调整（能耗越低，效率越高）
    # 假设单台制冷主机额定功率约200kW，实际能耗越低，COP越高
    single_chiller_rated_power = 200.0  # kW
    efficiency_factor = min(1.5, single_chiller_rated_power / max(chiller_energy / max(chiller_count, 1), 1.0))
    
    # 多台设备的协同效率（设备越多，协同效率略降）
    synergy_factor = 1.0 - (chiller_count - 1) * 0.05  # 每增加一台，效率降5%
    synergy_factor = max(0.8, synergy_factor)  # 最低80%协同效率
    
    # 计算COP
    cop = base_cop_per_chiller * efficiency_factor * synergy_factor
    
    # 添加小幅随机性（模拟实际运行波动，±0.2），减少随机性以确保相似输入产生相似输出
    cop += np.random.normal(0, 0.2)
    
    # 确保COP在合理范围内（2.1-10.0）
    cop = np.clip(cop, 2.1, 10.0)
    
    return cop


def generate_training_data(days=365, start_date="2024-01-01", output_file="training_data.json"):
    """
    生成训练数据
    包含12维输入特征和4维标签
    """
    start = datetime.strptime(start_date, "%Y-%m-%d")
    data = []
    
    print(f"开始生成 {days} 天的训练数据...")
    
    for i in range(days):
        current_date = start + timedelta(days=i)
        
        # 季节性因子（冬季能耗更高）
        day_of_year = current_date.timetuple().tm_yday
        season_factor = 1.0 + 0.3 * np.sin(2 * np.pi * (day_of_year - 80) / 365)
        
        # 是否节假日（简化：周末）
        is_holiday = 1 if current_date.weekday() >= 5 else 0
        
        # ===== 生成11维输入特征 =====
        
        # 1. 当天电费峰谷值（具体数值，0.3-1.2元/kWh）
        if is_holiday:
            electricity_price = np.random.uniform(0.3, 0.6)  # 节假日通常是谷值
        else:
            # 工作日有峰值和谷值
            if np.random.random() > 0.5:
                electricity_price = np.random.uniform(0.8, 1.2)  # 峰值
            else:
                electricity_price = np.random.uniform(0.3, 0.6)  # 谷值
        
        # 2. 实时室内温度（-5°C到5°C）
        indoor_temp = np.random.uniform(-5.0, 5.0)
        
        # 3. 实时室外温度（-20°C到40°C，考虑季节性）
        base_outdoor_temp = 20.0 + 15.0 * np.sin(2 * np.pi * (day_of_year - 80) / 365)
        outdoor_temp = base_outdoor_temp + np.random.normal(0, 5.0)
        outdoor_temp = np.clip(outdoor_temp, -20.0, 40.0)
        
        # 4. 实时耗电量（0-100kW，归一化基准5.7kW）
        total_energy = 5.7 * (1.0 + season_factor * 0.5 + np.random.normal(0, 0.2))
        total_energy = max(0, total_energy)
        
        # 5. 冷风机功耗（0-50kW）
        fcu_energy = total_energy * np.random.uniform(0.3, 0.5)
        
        # 6. 实时人数（0-8000）
        if is_holiday:
            occupancy = np.random.randint(3000, 8001)  # 节假日人多
        else:
            occupancy = np.random.randint(1000, 5000)  # 工作日人少
        
        # 8. 制冷主机能耗（0-30kW）
        chiller_energy = np.random.uniform(0.0, 30.0)
        
        # 9. 循环泵数量（0-20，整数）- 输入特征
        pump_count = np.random.randint(0, 21)
        
        # 10. 循环泵能耗（0-40kW，根据数量调整）
        pump_energy = pump_count * 2.0 + np.random.normal(0, 2.0)
        pump_energy = max(0, pump_energy)
        
        # ===== 计算4维标签（基于业务规则） =====
        
        # 计算目标温度（用于计算制冷主机数）
        target_temp = calculate_target_temp(electricity_price, outdoor_temp, occupancy)
        
        # 1. 理想冷风机数
        label_fcu = calculate_target_fcu(outdoor_temp, indoor_temp, occupancy, electricity_price)
        
        # 2. 理想制冷主机数
        label_chiller = calculate_target_chiller(indoor_temp, target_temp, electricity_price, total_energy)
        
        # 3. 制冷温度
        label_temp = target_temp
        
        # 4. COP
        label_cop = calculate_target_cop(label_chiller, chiller_energy, total_energy)
        
        # ===== 归一化输入特征（到[0,1]范围） =====
        
        # 注意：旧函数已废弃，请使用 generate_training_data_by_day 函数
        # 这里不再生成数据
        pass
        
        if (i + 1) % 50 == 0:
            print(f"已生成 {i + 1}/{days} 天数据...")
    
    # 保存为JSON文件
    output_path = os.path.join(os.path.dirname(__file__), output_file)
    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump({
            'metadata': {
                'total_samples': len(data),
                'input_dim': 11,  # 已删除fcu_count，从12维减少到11维
                'output_dim': 4,
                'generation_date': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
                'date_range': {
                    'start': start_date,
                    'end': (start + timedelta(days=days-1)).strftime('%Y-%m-%d')
                }
            },
            'data': data
        }, f, ensure_ascii=False, indent=2)
    
    print(f"[OK] 训练数据生成完成！")
    print(f"   文件路径: {output_path}")
    print(f"   总样本数: {len(data)}")
    print(f"   输入维度: 11")
    print(f"   输出维度: 4")
    
    return data


def generate_training_data_by_day(days=365, start_date="2024-01-01", output_dir="training_data"):
    """
    按天生成训练数据，每天保存为一个独立的JSON文件
    
    Args:
        days: 生成天数
        start_date: 开始日期（格式：YYYY-MM-DD）
        output_dir: 输出文件夹路径
    
    Returns:
        data_dir: 数据文件夹路径
    """
    start = datetime.strptime(start_date, "%Y-%m-%d")
    
    # 创建输出文件夹
    script_dir = os.path.dirname(__file__)
    data_dir = os.path.join(script_dir, output_dir)
    os.makedirs(data_dir, exist_ok=True)
    
    print(f"开始按天生成 {days} 天的训练数据...")
    print(f"数据保存目录: {data_dir}")
    
    all_data = []
    
    for i in range(days):
        current_date = start + timedelta(days=i)
        date_str = current_date.strftime('%Y-%m-%d')
        
        # 季节性因子（冬季能耗更高）
        day_of_year = current_date.timetuple().tm_yday
        season_factor = 1.0 + 0.3 * np.sin(2 * np.pi * (day_of_year - 80) / 365)
        
        # 是否节假日（简化：周末）
        is_holiday = 1 if current_date.weekday() >= 5 else 0
        
        # ===== 生成12维输入特征 =====
        
        # 1-3. 电费价格（峰值、谷值、平值三个值，单位：元/kWh）
        # 峰值：0.8-1.2元/kWh（约束：确保在合理范围内）
        electricity_price_peak = np.random.uniform(0.8, 1.2)
        electricity_price_peak = np.clip(electricity_price_peak, 0.8, 1.2)  # 双重保险
        
        # 谷值：0.3-0.6元/kWh（约束：确保在合理范围内）
        electricity_price_valley = np.random.uniform(0.3, 0.6)
        electricity_price_valley = np.clip(electricity_price_valley, 0.3, 0.6)  # 双重保险
        
        # 平值：0.5-0.8元/kWh（约束：确保在合理范围内）
        electricity_price_flat = np.random.uniform(0.5, 0.8)
        electricity_price_flat = np.clip(electricity_price_flat, 0.5, 0.8)  # 双重保险
        
        # 当前使用的电费价格（根据时间段随机选择）
        price_type = np.random.choice(['peak', 'valley', 'flat'], p=[0.3, 0.3, 0.4])
        if price_type == 'peak':
            current_electricity_price = electricity_price_peak
        elif price_type == 'valley':
            current_electricity_price = electricity_price_valley
        else:
            current_electricity_price = electricity_price_flat
        
        # 4. 实时室内温度（-5°C到5°C，约束：确保在合理范围内）
        indoor_temp = np.random.uniform(-5.0, 5.0)
        indoor_temp = np.clip(indoor_temp, -5.0, 5.0)  # 双重保险
        
        # 5. 实时室外温度（-20°C到40°C，考虑季节性，约束：确保在合理范围内）
        base_outdoor_temp = 20.0 + 15.0 * np.sin(2 * np.pi * (day_of_year - 80) / 365)
        outdoor_temp = base_outdoor_temp + np.random.normal(0, 5.0)
        outdoor_temp = np.clip(outdoor_temp, -20.0, 40.0)  # 确保在合理范围内
        
        # 6. 实时耗电量（0-15kW，归一化基准5.7kW，添加上下限控制）
        # 理论最大值：5.7 * (1.0 + 1.3 * 0.5 + 3*0.2) ≈ 12.8kW，设置上限15kW
        total_energy = 5.7 * (1.0 + season_factor * 0.5 + np.random.normal(0, 0.2))
        total_energy = np.clip(total_energy, 0.0, 15.0)  # 确保在合理范围内
        
        # 7. 冷风机功耗（0-7kW，添加上下限控制）
        # 理论最大值：15.0 * 0.5 = 7.5kW，设置上限7kW
        fcu_energy = total_energy * np.random.uniform(0.3, 0.5)
        fcu_energy = np.clip(fcu_energy, 0.0, 7.0)  # 确保在合理范围内
        
        # 8. 实时人数（0-8000，约束：确保在合理范围内）
        if is_holiday:
            occupancy = np.random.randint(3000, 8001)  # 节假日人多
        else:
            occupancy = np.random.randint(1000, 5000)  # 工作日人少
        occupancy = int(np.clip(occupancy, 0, 8000))  # 确保在[0, 8000]
        
        # 10. 制冷主机能耗（0-30kW，约束：确保在合理范围内）
        chiller_energy = np.random.uniform(0.0, 30.0)
        chiller_energy = np.clip(chiller_energy, 0.0, 30.0)  # 双重保险
        
        # 11. 循环泵数量（0-20，整数，约束：确保在合理范围内）
        pump_count = np.random.randint(0, 21)
        pump_count = int(np.clip(pump_count, 0, 20))  # 双重保险，确保在[0, 20]
        
        # 12. 循环泵能耗（0-50kW，根据数量调整，添加上下限控制）
        # 理论最大值：20 * 2.0 + 3*2.0 = 46kW，设置上限50kW
        pump_energy = pump_count * 2.0 + np.random.normal(0, 2.0)
        pump_energy = np.clip(pump_energy, 0.0, 50.0)  # 确保在合理范围内
        
        # ===== 计算4维标签（基于业务规则） =====
        
        # 计算目标温度（用于计算制冷主机数）
        target_temp = calculate_target_temp(current_electricity_price, outdoor_temp, occupancy)
        
        # 1. 理想冷风机数
        label_fcu = calculate_target_fcu(outdoor_temp, indoor_temp, occupancy, current_electricity_price)
        
        # 2. 理想制冷主机数
        label_chiller = calculate_target_chiller(indoor_temp, target_temp, current_electricity_price, total_energy)
        
        # 3. 制冷温度
        label_temp = target_temp
        
        # 4. COP
        label_cop = calculate_target_cop(label_chiller, chiller_energy, total_energy)
        
        # ===== 构建4维标签向量（添加最终约束检查） =====
        # 确保所有标签都在合理范围内（双重保险）
        label_fcu_final = int(np.clip(label_fcu, 0, 82))  # FCU数量：[0, 82]
        label_chiller_final = int(np.clip(label_chiller, 0, 5))  # 制冷主机数：[0, 5]
        label_temp_final = float(np.clip(label_temp, -8.0, -2.0))  # 温度：[-8.0, -2.0]
        label_cop_final = float(np.clip(label_cop, 2.1, 10.0))  # COP：[2.1, 10.0]
        
        labels = {
            'fcu_count': label_fcu_final,
            'chiller_count': label_chiller_final,
            'temp': label_temp_final,
            'cop': label_cop_final
        }
        
        # ===== 保存11维输入特征的原始值（添加最终约束检查） =====
        # 确保所有输入特征都在合理范围内（双重保险）
        # 注意：已删除 fcu_count（当前冷风机数量），输入维度从12维减少到11维
        input_features_raw = {
            'electricity_price_peak': float(np.clip(electricity_price_peak, 0.8, 1.2)),      # 峰值电价：[0.8, 1.2]
            'electricity_price_valley': float(np.clip(electricity_price_valley, 0.3, 0.6)),  # 谷值电价：[0.3, 0.6]
            'electricity_price_flat': float(np.clip(electricity_price_flat, 0.5, 0.8)),      # 平值电价：[0.5, 0.8]
            'indoor_temp': float(np.clip(indoor_temp, -5.0, 5.0)),  # 室内温度：[-5.0, 5.0]
            'outdoor_temp': float(np.clip(outdoor_temp, -20.0, 40.0)),  # 室外温度：[-20.0, 40.0]
            'total_energy': float(np.clip(total_energy, 0.0, 15.0)),  # 总能耗：[0.0, 15.0]
            'fcu_energy': float(np.clip(fcu_energy, 0.0, 7.0)),  # 冷风机能耗：[0.0, 7.0]
            'occupancy': int(np.clip(occupancy, 0, 8000)),  # 人数：[0, 8000]
            'chiller_energy': float(np.clip(chiller_energy, 0.0, 30.0)),  # 制冷主机能耗：[0.0, 30.0]
            'pump_count': int(np.clip(pump_count, 0, 20)),  # 循环泵数量：[0, 20]
            'pump_energy': float(np.clip(pump_energy, 0.0, 50.0))  # 循环泵能耗：[0.0, 50.0]
        }
        
        # JSON文件只保存原始值和标签，归一化在训练时进行
        record = {
            'date': date_str,
            'day_of_year': day_of_year,
            'is_holiday': is_holiday,
            'input_features_raw': input_features_raw,  # 11维输入特征的原始值（已删除fcu_count）
            'labels': labels  # 4维标签
        }
        
        all_data.append(record)
        
        # 保存当天的数据为独立文件
        day_file = os.path.join(data_dir, f"{date_str}.json")
        with open(day_file, 'w', encoding='utf-8') as f:
            json.dump(record, f, ensure_ascii=False, indent=2)
        
        if (i + 1) % 50 == 0:
            print(f"已生成 {i + 1}/{days} 天数据...")
    
    # 保存汇总信息文件
    summary_file = os.path.join(data_dir, "summary.json")
    with open(summary_file, 'w', encoding='utf-8') as f:
        json.dump({
            'metadata': {
                'total_samples': len(all_data),
                'input_dim': 11,  # 已删除fcu_count，从12维减少到11维
                'output_dim': 4,
                'generation_date': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
                'date_range': {
                    'start': start_date,
                    'end': (start + timedelta(days=days-1)).strftime('%Y-%m-%d')
                },
                'data_format': 'daily_files',  # 标记为按天存储格式
                'file_pattern': 'YYYY-MM-DD.json'  # 文件命名模式
            }
        }, f, ensure_ascii=False, indent=2)
    
    print(f"[OK] 训练数据生成完成！")
    print(f"   数据目录: {data_dir}")
    print(f"   总样本数: {len(all_data)}")
    print(f"   文件格式: 每天一个JSON文件（YYYY-MM-DD.json）")
    print(f"   输入维度: 12")
    print(f"   输出维度: 4")
    
    return data_dir


if __name__ == "__main__":
    # 按天生成365天训练数据
    data_dir = generate_training_data_by_day(
        days=365,
        start_date="2024-01-01",
        output_dir="training_data"
    )
    
    # 读取一个示例文件
    sample_file = os.path.join(data_dir, "2024-01-01.json")
    if os.path.exists(sample_file):
        with open(sample_file, 'r', encoding='utf-8') as f:
            sample_data = json.load(f)
        print("\n数据样本示例（2024-01-01.json）：")
        print(json.dumps(sample_data, ensure_ascii=False, indent=2))

