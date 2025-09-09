#!/usr/bin/env python3
"""
计算2018-2020年训练数据的每小时降水量均值和方差
增强版本，支持多种数据路径配置
"""

import os
import numpy as np
import time
from datetime import datetime, timedelta
from tqdm import tqdm
import json
import argparse

def safe_json_serialize(obj):
    """
    安全地将对象序列化为JSON，处理numpy类型
    """
    if isinstance(obj, np.integer):
        return int(obj)
    elif isinstance(obj, np.floating):
        return float(obj)
    elif isinstance(obj, np.ndarray):
        return obj.tolist()
    elif isinstance(obj, (np.bool_)):
        return bool(obj)
    else:
        return obj

def find_data_directories():
    """
    自动查找可能的数据目录
    """
    possible_paths = [
        '/data2/jinqizhao/CMA-RRA/merge_npy/train_set/',
    ]
    
    existing_paths = []
    for path in possible_paths:
        if os.path.exists(path):
            existing_paths.append(path)
    
    return existing_paths

def get_all_precipitation_files(train_data_dir):
    """
    获取训练数据目录下所有的降水量文件路径
    支持多种文件命名格式
    """
    precipitation_files = []
    
    print(f"扫描目录: {train_data_dir}")
    
    # 遍历2018-2020年的数据
    for year in ['2018', '2019', '2020', '2021']:
        year_dir = os.path.join(train_data_dir, year)
        if not os.path.exists(year_dir):
            print(f"  年份 {year} 目录不存在: {year_dir}")
            continue
            
        print(f"  处理年份 {year}...")
        year_files = 0
        
        # 遍历该年份下的所有文件
        for filename in os.listdir(year_dir):
            if filename.endswith('.npy'):
                file_path = os.path.join(year_dir, filename)
                precipitation_files.append(file_path)
                year_files += 1
        
        print(f"    找到 {year_files} 个文件")
    
    precipitation_files.sort()
    print(f"总共找到 {len(precipitation_files)} 个降水量文件")
    
    return precipitation_files

def analyze_file_structure(sample_files, max_samples=5):
    """
    分析文件结构，了解数据格式
    """
    print("\n分析文件结构...")
    
    for i, file_path in enumerate(sample_files[:max_samples]):
        try:
            data = np.load(file_path)
            filename = os.path.basename(file_path)
            print(f"  文件 {i+1}: {filename}")
            print(f"    形状: {data.shape}")
            print(f"    数据类型: {data.dtype}")
            print(f"    数值范围: [{np.min(data):.6f}, {np.max(data):.6f}]")
            
            if len(data.shape) == 3:
                print(f"    通道数: {data.shape[0]}")
                for ch in range(min(3, data.shape[0])):  # 只显示前3个通道
                    ch_data = data[ch]
                    valid_mask = ~np.isnan(ch_data) & ~np.isinf(ch_data)
                    if np.any(valid_mask):
                        valid_data = ch_data[valid_mask]
                        print(f"      通道 {ch}: 均值={np.mean(valid_data):.6f}, 标准差={np.std(valid_data):.6f}")
                    else:
                        print(f"      通道 {ch}: 无有效数据")
            
            print()
            
        except Exception as e:
            print(f"  分析文件 {file_path} 时出错: {e}")
    
    return len(sample_files) > 0

def calculate_hourly_maximum_precipitation(train_data_dir, precipitation_channel=0, output_file='hourly_max_precipitation.json'):
    """
    专门计算每小时降水量最大值的函数
    
    Args:
        train_data_dir: 训练数据目录路径
        precipitation_channel: 降水量数据通道索引
        output_file: 输出文件名
    
    Returns:
        dict: 包含每小时最大降水量的字典
    """
    print(f"正在计算每小时降水量最大值...")
    print(f"数据目录: {train_data_dir}")
    print(f"降水量通道: {precipitation_channel}")
    
    # 获取所有降水量文件
    precipitation_files = get_all_precipitation_files(train_data_dir)
    
    if len(precipitation_files) == 0:
        print("未找到任何降水量文件，请检查数据路径")
        return None
    
    # 初始化每小时最大值统计
    hourly_max_values = {hour: -np.inf for hour in range(24)}
    hourly_max_files = {hour: "" for hour in range(24)}  # 记录最大值对应的文件
    hourly_max_positions = {hour: (-1, -1) for hour in range(24)}  # 记录最大值的位置
    
    print("开始计算每小时降水量最大值...")
    start_time = time.time()
    
    # 遍历所有文件
    for file_path in tqdm(precipitation_files, desc="计算最大值"):
        try:
            # 加载数据
            data = np.load(file_path)
            
            # 根据数据形状确定降水量通道
            if len(data.shape) == 3:
                if data.shape[0] > precipitation_channel:
                    precipitation = data[precipitation_channel]  # 指定通道
                else:
                    print(f"警告: 文件 {file_path} 的通道数不足: {data.shape[0]} < {precipitation_channel}")
                    continue
            elif len(data.shape) == 2:
                precipitation = data  # 2D数据，直接使用
            else:
                print(f"警告: 文件 {file_path} 的形状不是预期的2D或3D: {data.shape}")
                continue
            
            # 过滤掉无效值
            valid_mask = ~np.isnan(precipitation) & ~np.isinf(precipitation)
            
            if not np.any(valid_mask):
                continue
            
            # 获取当前文件的最大值及其位置
            current_max = np.max(precipitation[valid_mask])
            
            # 从文件名提取时间信息
            filename = os.path.basename(file_path)
            try:
                if filename.endswith('.npy'):
                    time_str = filename[:-4]  # 去掉.npy后缀
                    
                    # 支持多种时间格式
                    hour = None
                    if len(time_str) >= 10:  # YYYYMMDDHH
                        hour = int(time_str[-2:])
                    elif len(time_str) >= 8:  # YYYYMMDD
                        hour = 0  # 默认小时
                    elif '-' in time_str:  # 可能包含时间信息
                        parts = time_str.split('-')
                        if len(parts) > 1:
                            last_part = parts[-1]
                            if len(last_part) >= 2:
                                hour = int(last_part[-2:])
                    
                    if hour is not None and 0 <= hour <= 23:
                        # 更新该小时的最大值
                        if current_max > hourly_max_values[hour]:
                            hourly_max_values[hour] = current_max
                            hourly_max_files[hour] = filename
                            
                            # 找到最大值的位置
                            max_pos = np.unravel_index(np.argmax(precipitation), precipitation.shape)
                            hourly_max_positions[hour] = (int(max_pos[0]), int(max_pos[1]))
                            
            except (ValueError, IndexError):
                # 如果无法解析时间，跳过
                pass
                
        except Exception as e:
            print(f"处理文件 {file_path} 时出错: {e}")
            continue
    
    # 准备结果
    results = {
        'data_info': {
            'train_data_directory': train_data_dir,
            'total_files_processed': len(precipitation_files),
            'precipitation_channel': precipitation_channel,
            'calculation_time': time.time() - start_time
        },
        'hourly_maximum_precipitation': {
            'max_values': {str(hour): float(hourly_max_values[hour]) if hourly_max_values[hour] != -np.inf else 0.0 for hour in range(24)},
            'max_files': {str(hour): hourly_max_files[hour] for hour in range(24)},
            'max_positions': {str(hour): [int(hourly_max_positions[hour][0]), int(hourly_max_positions[hour][1])] for hour in range(24)}
        }
    }
    
    # 保存结果到JSON文件
    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump(results, f, indent=2, ensure_ascii=False, default=safe_json_serialize)
    
    # 打印结果
    print("\n" + "="*80)
    print("每小时降水量最大值统计结果")
    print("="*80)
    
    for hour in range(24):
        max_val = hourly_max_values[hour]
        if max_val != -np.inf:
            max_file = hourly_max_files[hour]
            max_pos = hourly_max_positions[hour]
            print(f"  {hour:02d}:00 - 最大值: {max_val:.6f}, 文件: {max_file}, 位置: {max_pos}")
        else:
            print(f"  {hour:02d}:00 - 无有效数据")
    
    print(f"\n结果已保存到: {output_file}")
    print(f"总计算时间: {time.time() - start_time:.2f} 秒")
    
    return results

def calculate_precipitation_statistics(train_data_dir, output_file='precipitation_statistics.json', 
                                    precipitation_channel=0, threshold=0.1):
    """
    计算降水量统计信息
    """
    print(f"正在扫描训练数据目录: {train_data_dir}")
    
    # 获取所有降水量文件
    precipitation_files = get_all_precipitation_files(train_data_dir)
    
    if len(precipitation_files) == 0:
        print("未找到任何降水量文件，请检查数据路径")
        return None
    
    # 分析文件结构
    if not analyze_file_structure(precipitation_files):
        print("无法分析文件结构，退出")
        return None
    
    # 初始化统计变量
    total_sum = 0.0
    total_sum_squared = 0.0
    total_count = 0
    hourly_stats = {}
    threshold_stats = {
        'above_threshold': 0,
        'below_threshold': 0,
        'total_pixels': 0
    }
    
    # 初始化每小时统计
    for hour in range(24):
        hourly_stats[hour] = {
            'sum': 0.0,
            'sum_squared': 0.0,
            'count': 0,
            'max': -np.inf,
            'min': np.inf,
            'above_threshold': 0,
            'below_threshold': 0
        }
    
    print("开始计算降水量统计信息...")
    start_time = time.time()
    
    # 遍历所有文件
    for file_path in tqdm(precipitation_files, desc="处理文件"):
        try:
            # 加载数据
            data = np.load(file_path)
            
            # 根据数据形状确定降水量通道
            if len(data.shape) == 3:
                if data.shape[0] > precipitation_channel:
                    precipitation = data[precipitation_channel]  # 指定通道
                else:
                    print(f"警告: 文件 {file_path} 的通道数不足: {data.shape[0]} < {precipitation_channel}")
                    continue
            elif len(data.shape) == 2:
                precipitation = data  # 2D数据，直接使用
            else:
                print(f"警告: 文件 {file_path} 的形状不是预期的2D或3D: {data.shape}")
                continue
            
            # 过滤掉无效值
            valid_mask = ~np.isnan(precipitation) & ~np.isinf(precipitation)
            valid_precipitation = precipitation[valid_mask]
            
            if len(valid_precipitation) == 0:
                continue
            
            # 更新总体统计
            total_sum += np.sum(valid_precipitation)
            total_sum_squared += np.sum(valid_precipitation ** 2)
            total_count += len(valid_precipitation)
            
            # 更新阈值统计
            above_threshold = np.sum(valid_precipitation > threshold)
            below_threshold = len(valid_precipitation) - above_threshold
            
            threshold_stats['above_threshold'] += above_threshold
            threshold_stats['below_threshold'] += below_threshold
            threshold_stats['total_pixels'] += len(valid_precipitation)
            
            # 更新每小时统计
            filename = os.path.basename(file_path)
            try:
                # 尝试从文件名提取时间信息
                if filename.endswith('.npy'):
                    time_str = filename[:-4]  # 去掉.npy后缀
                    
                    # 支持多种时间格式
                    hour = None
                    if len(time_str) >= 10:  # YYYYMMDDHH
                        hour = int(time_str[-2:])
                    elif len(time_str) >= 8:  # YYYYMMDD
                        hour = 0  # 默认小时
                    elif '-' in time_str:  # 可能包含时间信息
                        parts = time_str.split('-')
                        if len(parts) > 1:
                            last_part = parts[-1]
                            if len(last_part) >= 2:
                                hour = int(last_part[-2:])
                    
                    if hour is not None and 0 <= hour <= 23:
                        hourly_stats[hour]['sum'] += np.sum(valid_precipitation)
                        hourly_stats[hour]['sum_squared'] += np.sum(valid_precipitation ** 2)
                        hourly_stats[hour]['count'] += len(valid_precipitation)
                        hourly_stats[hour]['max'] = max(hourly_stats[hour]['max'], np.max(valid_precipitation))
                        hourly_stats[hour]['min'] = min(hourly_stats[hour]['min'], np.min(valid_precipitation))
                        hourly_stats[hour]['above_threshold'] += above_threshold
                        hourly_stats[hour]['below_threshold'] += below_threshold
                        
            except (ValueError, IndexError):
                # 如果无法解析时间，跳过
                pass
                
        except Exception as e:
            print(f"处理文件 {file_path} 时出错: {e}")
            continue
    
    # 计算总体统计
    if total_count > 0:
        overall_mean = total_sum / total_count
        overall_variance = (total_sum_squared / total_count) - (overall_mean ** 2)
        overall_std = np.sqrt(max(0, overall_variance))  # 避免负方差
    else:
        overall_mean = 0.0
        overall_variance = 0.0
        overall_std = 0.0
    
    # 计算每小时统计
    hourly_means = {}
    hourly_stds = {}
    hourly_threshold_ratios = {}
    
    for hour in range(24):
        if hourly_stats[hour]['count'] > 0:
            mean = hourly_stats[hour]['sum'] / hourly_stats[hour]['count']
            variance = (hourly_stats[hour]['sum_squared'] / hourly_stats[hour]['count']) - (mean ** 2)
            std = np.sqrt(max(0, variance))  # 避免负方差
            
            hourly_means[hour] = mean
            hourly_stds[hour] = std
            
            # 计算阈值比例
            total_pixels = hourly_stats[hour]['above_threshold'] + hourly_stats[hour]['below_threshold']
            if total_pixels > 0:
                above_ratio = hourly_stats[hour]['above_threshold'] / total_pixels
                hourly_threshold_ratios[hour] = above_ratio
            else:
                hourly_threshold_ratios[hour] = 0.0
        else:
            hourly_means[hour] = 0.0
            hourly_stds[hour] = 0.0
            hourly_threshold_ratios[hour] = 0.0
    
    # 计算总体阈值比例
    if threshold_stats['total_pixels'] > 0:
        overall_threshold_ratio = threshold_stats['above_threshold'] / threshold_stats['total_pixels']
    else:
        overall_threshold_ratio = 0.0
    
    # 准备输出结果
    results = {
        'data_info': {
            'train_data_directory': train_data_dir,
            'total_files_processed': len(precipitation_files),
            'total_valid_pixels': total_count,
            'precipitation_channel': precipitation_channel,
            'threshold': threshold,
            'calculation_time': time.time() - start_time
        },
        'overall_statistics': {
            'mean': float(overall_mean),
            'variance': float(overall_variance),
            'std': float(overall_std),
            'min': float(np.min([stats['min'] for stats in hourly_stats.values() if stats['count'] > 0])),
            'max': float(np.max([stats['max'] for stats in hourly_stats.values() if stats['count'] > 0])),
            'threshold_ratio': float(overall_threshold_ratio)
        },
        'threshold_analysis': {
            'pixels_above_threshold': int(threshold_stats['above_threshold']),
            'pixels_below_threshold': int(threshold_stats['below_threshold']),
            'total_pixels': int(threshold_stats['total_pixels']),
            'ratio_above_threshold': float(overall_threshold_ratio)
        },
        'hourly_statistics': {
            'means': {str(hour): float(hourly_means[hour]) for hour in range(24)},
            'stds': {str(hour): float(hourly_stds[hour]) for hour in range(24)},
            'counts': {str(hour): int(hourly_stats[hour]['count']) for hour in range(24)},
            'mins': {str(hour): float(hourly_stats[hour]['min']) if hourly_stats[hour]['count'] > 0 else 0.0 for hour in range(24)},
            'maxs': {str(hour): float(hourly_stats[hour]['max']) if hourly_stats[hour]['count'] > 0 else 0.0 for hour in range(24)},
            'threshold_ratios': {str(hour): float(hourly_threshold_ratios[hour]) for hour in range(24)}
        }
    }
    
    # 保存结果到JSON文件
    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump(results, f, indent=2, ensure_ascii=False, default=safe_json_serialize)
    
    # 打印主要结果
    print("\n" + "="*80)
    print("降水量统计结果")
    print("="*80)
    print(f"总体统计:")
    print(f"  均值: {overall_mean:.6f}")
    print(f"  方差: {overall_variance:.6f}")
    print(f"  标准差: {overall_std:.6f}")
    print(f"  最小值: {results['overall_statistics']['min']:.6f}")
    print(f"  最大值: {results['overall_statistics']['max']:.6f}")
    print(f"  总像素数: {total_count:,}")
    
    print(f"\n阈值分析 (阈值 = {threshold}):")
    print(f"  降水量 > {threshold} 的像素数: {threshold_stats['above_threshold']:,}")
    print(f"  降水量 ≤ {threshold} 的像素数: {threshold_stats['below_threshold']:,}")
    print(f"  比例: {overall_threshold_ratio:.4f} ({overall_threshold_ratio*100:.2f}%)")
    
    print(f"\n每小时统计:")
    for hour in range(24):
        if hourly_stats[hour]['count'] > 0:
            print(f"  {hour:02d}:00 - 均值: {hourly_means[hour]:.6f}, 标准差: {hourly_stds[hour]:.6f}, "
                  f"像素数: {hourly_stats[hour]['count']:,}, 阈值比例: {hourly_threshold_ratios[hour]:.4f}")
    
    print(f"\n结果已保存到: {output_file}")
    print(f"总计算时间: {time.time() - start_time:.2f} 秒")
    
    return results

def main():
    """
    主函数
    """
    parser = argparse.ArgumentParser(description='计算降水量统计信息')
    parser.add_argument('--data_dir', type=str, help='训练数据目录路径')
    parser.add_argument('--output', type=str, default='precipitation_statistics.json', help='输出文件名')
    parser.add_argument('--channel', type=int, default=0, help='降水量数据通道索引')
    parser.add_argument('--threshold', type=float, default=0.1, help='二分类阈值')
    parser.add_argument('--mode', type=str, choices=['stats', 'max', 'both'], default='both', 
                       help='计算模式: stats(统计信息), max(最大值), both(两者都计算)')
    parser.add_argument('--max_output', type=str, default='hourly_max_precipitation.json', 
                       help='最大值计算结果输出文件名')
    
    args = parser.parse_args()
    
    # 如果没有指定数据目录，尝试自动查找
    if args.data_dir is None:
        print("未指定数据目录，尝试自动查找...")
        existing_paths = find_data_directories()
        
        if len(existing_paths) == 0:
            print("未找到任何可能的数据目录")
            print("请手动指定数据目录路径:")
            print("  python calculate_precipitation_stats_enhanced.py --data_dir /path/to/your/data")
            return
        elif len(existing_paths) == 1:
            train_data_dir = existing_paths[0]
            print(f"自动选择数据目录: {train_data_dir}")
        else:
            print("找到多个可能的数据目录:")
            for i, path in enumerate(existing_paths):
                print(f"  {i+1}: {path}")
            print("请手动指定数据目录路径:")
            print("  python calculate_precipitation_stats_enhanced.py --data_dir /path/to/your/data")
            return
    else:
        train_data_dir = args.data_dir
    
    # 检查目录是否存在
    if not os.path.exists(train_data_dir):
        print(f"训练数据目录不存在: {train_data_dir}")
        return
    
    # 根据模式执行相应的计算
    if args.mode in ['stats', 'both']:
        print("\n" + "="*80)
        print("开始计算降水量统计信息...")
        print("="*80)
        
        # 计算统计信息
        results = calculate_precipitation_statistics(
            train_data_dir, 
            args.output, 
            args.channel, 
            args.threshold
        )
        
        if results:
            print("\n统计计算完成！")
            
            # 额外分析：二分类阈值建议
            overall_mean = results['overall_statistics']['mean']
            overall_std = results['overall_statistics']['std']
            threshold = args.threshold
            
            print(f"\n二分类阈值分析:")
            print(f"  当前阈值: {threshold}")
            print(f"  数据均值: {overall_mean:.6f}")
            print(f"  数据标准差: {overall_std:.6f}")
            
            # 基于数据分布的建议
            if overall_mean > threshold:
                print(f"  建议: 当前阈值 {threshold} 低于数据均值 {overall_mean:.6f}")
                print(f"        可能需要提高阈值以获得更平衡的二分类结果")
            else:
                print(f"  建议: 当前阈值 {threshold} 高于数据均值 {overall_mean:.6f}")
                print(f"        可能需要降低阈值以获得更平衡的二分类结果")
            
            # 基于百分位的建议
            print(f"\n基于数据分布的建议:")
            print(f"  如果希望正样本比例为 10%: 阈值 ≈ {overall_mean + 1.28 * overall_std:.6f}")
            print(f"  如果希望正样本比例为 20%: 阈值 ≈ {overall_mean + 0.84 * overall_std:.6f}")
            print(f"  如果希望正样本比例为 30%: 阈值 ≈ {overall_mean + 0.52 * overall_std:.6f}")
    
    if args.mode in ['max', 'both']:
        print("\n" + "="*80)
        print("开始计算每小时降水量最大值...")
        print("="*80)
        
        # 计算每小时最大值
        max_results = calculate_hourly_maximum_precipitation(
            train_data_dir,
            args.channel,
            args.max_output
        )
        
        if max_results:
            print("\n最大值计算完成！")
            
            # 显示最大值统计
            max_values = max_results['hourly_maximum_precipitation']['max_values']
            valid_max_values = [v for v in max_values.values() if v > 0]
            
            if valid_max_values:
                overall_max = max(valid_max_values)
                overall_min = min(valid_max_values)
                overall_avg = sum(valid_max_values) / len(valid_max_values)
                
                print(f"\n最大值统计:")
                print(f"  总体最大值: {overall_max:.6f}")
                print(f"  总体最小值: {overall_min:.6f}")
                print(f"  总体平均值: {overall_avg:.6f}")
                
                # 找出最大值最多的小时
                max_hour = max(max_values.items(), key=lambda x: x[1])[0]
                print(f"  最大值最多的小时: {max_hour}:00 ({max_values[max_hour]:.6f})")
    
    print("\n" + "="*80)
    print("所有计算完成！")
    print("="*80)

if __name__ == "__main__":
    main() 