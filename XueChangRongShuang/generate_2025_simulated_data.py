"""
基于实际数据文件生成2025年365天的模拟能耗数据
保持与实际数据相同的格式和维度
"""

import json
import numpy as np
import pandas as pd
from datetime import datetime, timedelta
import random
import argparse
import os


class YearlyDataGenerator:
    """基于实际数据生成年度模拟数据"""
    
    def __init__(self, seed_file_path: str, year: int = 2025):
        """
        初始化数据生成器
        
        Args:
            seed_file_path: 实际数据文件路径（用作基准）
            year: 要生成的年份
        """
        self.seed_file_path = seed_file_path
        self.year = year
        self.device_list = []
        self.device_stats = {}
        self._load_seed_data()
    
    def _load_seed_data(self):
        """加载实际数据文件，提取设备列表和基准统计信息"""
        with open(self.seed_file_path, 'r', encoding='utf-8') as f:
            raw_data = json.load(f)
        
        device_records = raw_data.get('data', [])
        
        # 提取设备列表和基准能耗
        for record in device_records:
            device_name = record.get('device_name', '')
            daily_energy = float(record.get('daily_energy', 0.0))
            
            if device_name not in self.device_stats:
                self.device_stats[device_name] = {
                    'base_energy': daily_energy,
                    'is_active': daily_energy > 0,  # 设备是否在运行
                    'category': self._categorize_device(device_name)
                }
                self.device_list.append(device_name)
        
        print(f"[OK] 已加载 {len(self.device_list)} 个设备的基准数据")
    
    def _categorize_device(self, device_name: str) -> str:
        """设备分类"""
        if '制冷主机' in device_name:
            return 'chiller'
        elif '蒸发冷' in device_name:
            return 'evaporative'
        elif '循环泵' in device_name:
            return 'pump'
        elif '造雪' in device_name:
            return 'snowmaking'
        else:
            return 'other'
    
    def _generate_holidays(self) -> set:
        """生成2025年节假日集合"""
        holidays = set()
        start_date = datetime(self.year, 1, 1)
        
        # 2025年节假日（中国）
        holiday_dates = [
            # 元旦
            (1, [1]),
            # 春节（2025年1月28日-2月3日，共7天）
            (1, [28, 29, 30, 31]),
            (2, [1, 2, 3]),
            # 清明节（4月4-6日）
            (4, [4, 5, 6]),
            # 劳动节（5月1-5日）
            (5, [1, 2, 3, 4, 5]),
            # 端午节（5月31日）
            (5, [31]),
            # 中秋节（10月6日）
            (10, [6]),
            # 国庆节（10月1-7日）
            (10, [1, 2, 3, 4, 5, 6, 7]),
        ]
        
        for month, days in holiday_dates:
            for day in days:
                try:
                    date = datetime(self.year, month, day)
                    holidays.add(date.strftime("%Y-%m-%d"))
                except ValueError:
                    pass
        
        # 添加周末
        current = start_date
        for _ in range(365):
            if current.weekday() >= 5:  # 周六和周日
                holidays.add(current.strftime("%Y-%m-%d"))
            current += timedelta(days=1)
        
        return holidays
    
    def _calculate_season_factor(self, date: datetime) -> float:
        """计算季节因子（冬季能耗更高）"""
        day_of_year = date.timetuple().tm_yday
        # 冬季（12月-2月）因子较高，夏季（6月-8月）因子较高
        # 使用正弦函数模拟季节性变化
        season_factor = 1.0 + 0.4 * np.sin(2 * np.pi * (day_of_year - 80) / 365)
        return max(0.6, min(1.4, season_factor))  # 限制在0.6-1.4之间
    
    def _calculate_holiday_factor(self, is_holiday: bool) -> float:
        """计算节假日因子（节假日能耗可能略低）"""
        return 0.85 if is_holiday else 1.0
    
    def _generate_device_energy(self, device_name: str, date: datetime, 
                               is_holiday: bool) -> float:
        """生成单个设备的日能耗"""
        stats = self.device_stats[device_name]
        base_energy = stats['base_energy']
        category = stats['category']
        is_active = stats['is_active']
        
        # 如果基准数据中设备未运行，有一定概率运行（模拟设备开关）
        if not is_active:
            # 30%概率在特定条件下运行
            if random.random() < 0.3:
                # 使用同类设备的平均能耗作为基准
                similar_devices = [d for d, s in self.device_stats.items() 
                                 if s['category'] == category and s['is_active']]
                if similar_devices:
                    avg_energy = np.mean([self.device_stats[d]['base_energy'] 
                                        for d in similar_devices])
                    base_energy = avg_energy * 0.5  # 使用平均值的50%
                else:
                    return 0.0
            else:
                return 0.0
        
        # 季节因子
        season_factor = self._calculate_season_factor(date)
        
        # 节假日因子
        holiday_factor = self._calculate_holiday_factor(is_holiday)
        
        # 设备类型特定因子
        category_factors = {
            'chiller': 1.0,  # 制冷主机：全年运行
            'evaporative': 0.3 + 0.7 * season_factor,  # 蒸发冷：夏季更活跃
            'pump': 0.8 + 0.2 * season_factor,  # 循环泵：随季节变化
            'snowmaking': max(0, 1.5 - season_factor) if date.month in [11, 12, 1, 2, 3] else 0.1,  # 造雪：冬季活跃
        }
        category_factor = category_factors.get(category, 1.0)
        
        # 随机波动（±15%）
        noise = random.uniform(0.85, 1.15)
        
        # 计算最终能耗
        daily_energy = base_energy * season_factor * holiday_factor * category_factor * noise
        
        # 确保非负
        return max(0.0, round(daily_energy, 2))
    
    def generate_yearly_data(self) -> dict:
        """生成2025年365天的模拟数据"""
        print(f"\n正在生成 {self.year} 年365天的模拟数据...")
        
        holidays = self._generate_holidays()
        start_date = datetime(self.year, 1, 1)
        
        all_records = []
        record_id = 1
        
        # 为每一天生成数据
        for day_offset in range(365):
            current_date = start_date + timedelta(days=day_offset)
            date_str = current_date.strftime("%Y-%m-%d")
            is_holiday = date_str in holidays
            
            # 为每个设备生成能耗数据
            for device_name in self.device_list:
                daily_energy = self._generate_device_energy(
                    device_name, current_date, is_holiday
                )
                
                # 生成时间戳（模拟）
                hour = 14 + (record_id // (15 * 60)) % 10  # 14-23点
                minute = (record_id // 15) % 60
                second = record_id % 60
                created_time = current_date.replace(hour=hour % 24, minute=minute, second=second)
                updated_time = created_time + timedelta(seconds=random.randint(1, 10))
                
                record = {
                    'id': record_id,
                    'device_name': device_name,
                    'consumption_date': date_str,
                    'daily_energy': daily_energy,
                    'is_holiday': is_holiday,
                    'created_at': created_time.strftime("%Y-%m-%dT%H:%M:%S"),
                    'updated_at': updated_time.strftime("%Y-%m-%dT%H:%M:%S")
                }
                
                all_records.append(record)
                record_id += 1
            
            # 显示进度
            if (day_offset + 1) % 50 == 0:
                print(f"  已生成 {day_offset + 1}/365 天的数据...")
        
        # 构建输出格式
        export_time = datetime.now().strftime("%Y-%m-%dT%H:%M:%S.%f")
        
        output_data = {
            'export_info': {
                'export_time': export_time,
                'total_records': len(all_records),
                'data_source': 'simulated_data_generator',
                'year': self.year,
                'based_on': os.path.basename(self.seed_file_path)
            },
            'data': all_records
        }
        
        print(f"[OK] 数据生成完成，共 {len(all_records)} 条记录")
        return output_data
    
    def save_to_file(self, output_path: str):
        """保存生成的数据到文件"""
        data = self.generate_yearly_data()
        
        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(data, f, ensure_ascii=False, indent=2)
        
        print(f"[OK] 数据已保存到: {output_path}")
        
        # 打印统计信息
        self._print_statistics(data)
    
    def _print_statistics(self, data: dict):
        """打印数据统计信息"""
        records = data['data']
        df = pd.DataFrame(records)
        
        print("\n【数据统计信息】")
        print(f"总记录数: {len(records)}")
        print(f"设备数量: {len(self.device_list)}")
        print(f"日期范围: {df['consumption_date'].min()} 至 {df['consumption_date'].max()}")
        print(f"总能耗: {df['daily_energy'].sum():.2f} kWh")
        print(f"平均日能耗: {df['daily_energy'].mean():.2f} kWh")
        print(f"工作日记录: {len(df[df['is_holiday'] == False])}")
        print(f"节假日记录: {len(df[df['is_holiday'] == True])}")
        
        # 按设备分类统计
        print("\n【设备分类统计】")
        device_stats = df.groupby('device_name')['daily_energy'].agg(['sum', 'mean', 'max', 'min'])
        for device_name, stats in device_stats.iterrows():
            print(f"  {device_name}:")
            print(f"    总能耗: {stats['sum']:.2f} kWh")
            print(f"    平均: {stats['mean']:.2f} kWh")
            print(f"    最大: {stats['max']:.2f} kWh")
            print(f"    最小: {stats['min']:.2f} kWh")


def main():
    parser = argparse.ArgumentParser(description="生成2025年365天的模拟能耗数据")
    parser.add_argument("--seed-file", type=str, 
                       default="energy_data_export_20251229_151112.json",
                       help="基准数据文件路径")
    parser.add_argument("--year", type=int, default=2025, help="要生成的年份")
    parser.add_argument("--output", type=str, 
                       default="energy_data_simulated_2025.json",
                       help="输出文件路径")
    parser.add_argument("--seed", type=int, default=42, help="随机种子")
    
    args = parser.parse_args()
    
    # 设置随机种子
    random.seed(args.seed)
    np.random.seed(args.seed)
    
    print("=" * 80)
    print("2025年模拟能耗数据生成器")
    print("=" * 80)
    print(f"基准文件: {args.seed_file}")
    print(f"生成年份: {args.year}")
    print(f"输出文件: {args.output}")
    print(f"随机种子: {args.seed}")
    
    # 检查基准文件是否存在
    if not os.path.exists(args.seed_file):
        print(f"\n错误：找不到基准文件 {args.seed_file}")
        print("请确保文件路径正确")
        return
    
    # 生成数据
    generator = YearlyDataGenerator(args.seed_file, args.year)
    generator.save_to_file(args.output)
    
    print("\n" + "=" * 80)
    print("数据生成完成！")
    print("=" * 80)


if __name__ == "__main__":
    main()
