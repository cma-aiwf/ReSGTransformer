import os
import numpy as np
from datetime import datetime, timedelta
import json
from tqdm import tqdm
import argparse

def scandir(dir_path, suffix=None, recursive=False, full_path=False):
    """扫描目录找到感兴趣的文件"""
    if (suffix is not None) and not isinstance(suffix, (str, tuple)):
        raise TypeError('"suffix" must be a string or tuple of strings')

    root = dir_path

    def _scandir(dir_path, suffix, recursive):
        for entry in os.scandir(dir_path):
            if not entry.name.startswith('.') and entry.is_file():
                # 检查年份范围 2018-2022
                try:
                    year = entry.name.split('-')[-1] if '-' in entry.name else entry.name[:4]
                    if '2018' <= year <= '2022':
                        if full_path:
                            return_path = entry.path
                        else:
                            return_path = os.path.relpath(entry.path, root)

                        if suffix is None:
                            yield return_path
                        elif return_path.endswith(suffix):
                            yield return_path
                except:
                    continue
            else:
                if recursive:
                    yield from _scandir(entry.path, suffix=suffix, recursive=recursive)
                else:
                    continue

    return _scandir(dir_path, suffix=suffix, recursive=recursive)

def get_three_hour_precipitation(data_folder, start_time, threshold=0.1, coverage_threshold=0.2):
    """
    计算三小时累积降水量，并检查是否满足条件
    
    Args:
        data_folder: 数据文件夹路径
        start_time: 起始时间 (datetime对象)
        threshold: 降水量阈值 (mm)
        coverage_threshold: 覆盖率阈值 (0.2表示20%)
    
    Returns:
        bool: 是否满足条件
        float: 三小时累积降水量
        int: 超过阈值的格点数
        int: 总格点数
    """
    try:
        total_precipitation = None
        total_pixels = 0
        
        # 计算三小时内的降水量
        for hour in range(0,-3,-1):
            current_time = start_time + timedelta(hours=hour)
            time_str = current_time.strftime("%Y%m%d%H")
            year = time_str[:4]
            
            # 构建文件路径
            file_path = os.path.join(data_folder, year, f"{time_str}.npy")
            
            if not os.path.exists(file_path):
                print(f"警告: 文件不存在 {file_path}")
                return False, 0, 0, 0
            
            # 加载数据
            data = np.load(file_path)
            
            # 假设降水数据在第一个通道 (索引0)
            # 根据实际数据结构调整索引
            precipitation = data[0] if len(data.shape) == 3 else data
            
            # 累积降水量
            if total_precipitation is None:
                total_precipitation = precipitation.copy()
            else:
                total_precipitation += precipitation
            
            # 获取总像素数 (只在第一次计算)
            if total_pixels == 0:
                total_pixels = precipitation.size
        
        # 计算超过阈值的格点数
        above_threshold_pixels = np.sum(total_precipitation > threshold)
        
        # 计算覆盖率
        coverage = above_threshold_pixels / total_pixels
        
        # 检查是否满足条件
        meets_condition = coverage > coverage_threshold
        
        return meets_condition, np.sum(total_precipitation), above_threshold_pixels, total_pixels
        
    except Exception as e:
        print(f"处理时间 {start_time} 时出错: {e}")
        return False, 0, 0, 0

def filter_precipitation_data(data_folder, output_file, threshold=0.1, coverage_threshold=0.2):
    """
    筛选满足条件的降水数据时间点
    
    Args:
        data_folder: 数据文件夹路径
        output_file: 输出文件路径
        threshold: 降水量阈值 (mm)
        coverage_threshold: 覆盖率阈值 (0.2表示20%)
    """
    print(f"开始筛选数据...")
    print(f"数据文件夹: {data_folder}")
    print(f"降水量阈值: {threshold} mm")
    print(f"覆盖率阈值: {coverage_threshold*100}%")
    
    # 获取所有数据文件
    all_files = list(scandir(data_folder, suffix='.npy', recursive=True))
    print(f"找到 {len(all_files)} 个数据文件")
    
    # 提取时间信息并去重
    time_set = set()
    for file_path in all_files:
        try:
            # 从文件名提取时间信息
            filename = os.path.basename(file_path)
            if filename.endswith('.npy'):
                time_str = filename[:-4]  # 去掉.npy后缀
                if len(time_str) == 10:  # YYYYMMDDHH格式
                    time_set.add(time_str)
        except:
            continue
    
    # 转换为列表并排序
    time_list = sorted(list(time_set))
    print(f"找到 {len(time_list)} 个唯一时间点")
    
    # 筛选满足条件的时间点
    valid_times = []
    statistics = {
        'total_checked': 0,
        'valid_count': 0,
        'invalid_count': 0,
        'file_not_found': 0,
        'error_count': 0
    }
    
    print("开始检查每个时间点...")
    for time_str in tqdm(time_list, desc="检查时间点"):
        try:
            # 解析时间
            start_time = datetime.strptime(time_str, "%Y%m%d%H")
            statistics['total_checked'] += 1
            
            # 检查三小时累积降水量
            meets_condition, total_precip, above_threshold, total_pixels = get_three_hour_precipitation(
                data_folder, start_time, threshold, coverage_threshold
            )
            
            if meets_condition:
                valid_times.append({
                    'time': time_str,
                    'datetime': start_time.isoformat(),
                    'total_precipitation': float(total_precip),
                    'above_threshold_pixels': int(above_threshold),
                    'total_pixels': int(total_pixels),
                    'coverage': float(above_threshold / total_pixels)
                })
                statistics['valid_count'] += 1
            else:
                statistics['invalid_count'] += 1
                
        except FileNotFoundError:
            statistics['file_not_found'] += 1
        except Exception as e:
            print(f"处理时间 {time_str} 时出错: {e}")
            statistics['error_count'] += 1
    
    # 保存结果
    print(f"\n筛选完成!")
    print(f"检查的时间点总数: {statistics['total_checked']}")
    print(f"满足条件的时间点: {statistics['valid_count']}")
    print(f"不满足条件的时间点: {statistics['invalid_count']}")
    print(f"文件未找到: {statistics['file_not_found']}")
    print(f"处理错误: {statistics['error_count']}")
    
    # 保存到文件
    with open(output_file, 'w', encoding='utf-8') as f:
        for item in valid_times:
            f.write(f"{item['time']}\n")
    
    # 保存详细统计信息
    stats_file = output_file.replace('.txt', '_statistics.json')
    with open(stats_file, 'w', encoding='utf-8') as f:
        json.dump({
            'statistics': statistics,
            'valid_times': valid_times,
            'parameters': {
                'threshold': threshold,
                'coverage_threshold': coverage_threshold,
                'data_folder': data_folder
            }
        }, f, indent=2, ensure_ascii=False)
    
    print(f"满足条件的时间点已保存到: {output_file}")
    print(f"详细统计信息已保存到: {stats_file}")
    
    # 显示前10个满足条件的时间点
    if valid_times:
        print(f"\n前10个满足条件的时间点:")
        for i, item in enumerate(valid_times[:10]):
            print(f"{i+1}. {item['time']} - 覆盖率: {item['coverage']:.3f}, 总降水量: {item['total_precipitation']:.2f}")
    
    return valid_times, statistics

def main():
    parser = argparse.ArgumentParser(description='筛选满足条件的降水数据时间点')
    parser.add_argument('--data_folder', type=str, 
                       default='/data2/jinqizhao/CMA-RRA/merge_npy/test_set/',
                       help='数据文件夹路径')
    parser.add_argument('--output_file', type=str, 
                       default='filtered_precipitation_times_test.txt',
                       help='输出文件路径')
    parser.add_argument('--threshold', type=float, default=0.1,
                       help='降水量阈值 (mm)')
    parser.add_argument('--coverage_threshold', type=float, default=0.1,
                       help='覆盖率阈值 (0.2表示20%)')
    
    args = parser.parse_args()
    
    # 检查数据文件夹是否存在
    if not os.path.exists(args.data_folder):
        print(f"错误: 数据文件夹不存在 {args.data_folder}")
        return
    
    # 执行筛选
    valid_times, statistics = filter_precipitation_data(
        args.data_folder, 
        args.output_file, 
        args.threshold, 
        args.coverage_threshold
    )
    
    print(f"\n筛选完成! 共找到 {len(valid_times)} 个满足条件的时间点")

if __name__ == '__main__':
    main()