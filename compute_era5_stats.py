#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
计算ERA5数据文件的均值和方差
"""

import os
import glob
import numpy as np
import xarray as xr
from tqdm import tqdm
import argparse


def compute_stats_from_nc_files(data_dir, output_dir='dataset'):
    """
    计算ERA5 nc文件的均值和方差
    
    Args:
        data_dir: ERA5数据目录路径
        output_dir: 输出目录
    """
    
    # 确保输出目录存在
    os.makedirs(output_dir, exist_ok=True)
    
    # 获取所有nc文件
    nc_files = glob.glob(os.path.join(data_dir, '*.nc'))
    nc_files.sort()
    
    print(f"找到 {len(nc_files)} 个nc文件")
    
    if len(nc_files) == 0:
        print("未找到nc文件！")
        return
    
    # 初始化统计变量
    sum_data = None
    sum_sq_data = None
    count = None
    nan_files = []
    
    # 读取第一个文件来获取数据形状
    print("读取第一个文件获取数据形状...")
    with xr.open_dataset(nc_files[0]) as ds:
        sample_data = ds['input'].values
        data_shape = sample_data.shape
        print(f"数据形状: {data_shape}")
    
    # 遍历所有文件计算统计量
    print("开始计算均值和方差...")
    for nc_file in tqdm(nc_files, desc="处理文件"):
        try:
            with xr.open_dataset(nc_file) as ds:
                data = ds['input'].values  # 形状: (bs, time, pl, lat, lon)
                
                # 移除batch和time维度，只保留 (pl, lat, lon)
                if len(data.shape) == 5:
                    data = data.squeeze(axis=(0, 1))  # 移除bs和time维度
                elif len(data.shape) == 4:
                    data = data.squeeze(axis=0)  # 移除bs维度
                
                # 检查第0个元素是否为nan
                if np.isnan(data[0, 0, 0]):
                    nan_files.append(os.path.basename(nc_file))
                    continue
                
                # 初始化累加器
                if sum_data is None:
                    sum_data = np.zeros(data.shape[0], dtype=np.float64)  # 只保留pl维度
                    sum_sq_data = np.zeros(data.shape[0], dtype=np.float64)
                    count = np.zeros(data.shape[0], dtype=np.int64)
                
                # 对每个压力层，计算所有空间位置的有效值
                for pl_idx in range(data.shape[0]):
                    valid_mask = ~np.isnan(data[pl_idx])
                    if np.any(valid_mask):
                        valid_data = data[pl_idx][valid_mask]
                        sum_data[pl_idx] += np.sum(valid_data.astype(np.float64))
                        sum_sq_data[pl_idx] += np.sum((valid_data.astype(np.float64) ** 2))
                        count[pl_idx] += np.sum(valid_mask)
                
        except Exception as e:
            print(f"处理文件 {nc_file} 时出错: {e}")
            continue
    
    if count is None or np.all(count == 0):
        print("没有成功处理任何文件！")
        return
    
    # 计算均值和方差
    print("计算最终统计量...")
    mean = np.where(count > 0, sum_data / count, np.nan)
    variance = np.where(count > 0, (sum_sq_data / count) - (mean ** 2), np.nan)
    std = np.sqrt(variance)
    
    # 打印统计信息
    print(f"处理了 {len(nc_files) - len(nan_files)} 个有效文件")
    print(f"发现 {len(nan_files)} 个包含nan的文件")
    if nan_files:
        print("包含nan的文件示例（前10个）:")
        for f in nan_files[:10]:
            print(f"  {f}")
    
    print(f"均值形状: {mean.shape}")
    print(f"标准差形状: {std.shape}")
    print(f"均值范围: [{np.nanmin(mean):.6f}, {np.nanmax(mean):.6f}]")
    print(f"标准差范围: [{np.nanmin(std):.6f}, {np.nanmax(std):.6f}]")
    
    # 保存结果
    mean_file = os.path.join(output_dir, 'era5_mean.npy')
    std_file = os.path.join(output_dir, 'era5_std.npy')
    nan_files_file = os.path.join(output_dir, 'nan_files.txt')
    
    np.save(mean_file, mean)
    np.save(std_file, std)
    
    # 保存包含nan的文件列表
    with open(nan_files_file, 'w') as f:
        for file_name in nan_files:
            f.write(f"{file_name}\n")
    
    print(f"均值已保存到: {mean_file}")
    print(f"标准差已保存到: {std_file}")
    print(f"包含nan的文件列表已保存到: {nan_files_file}")
    
    return mean, std


def main():
    parser = argparse.ArgumentParser(description='计算ERA5数据文件的均值和方差')
    parser.add_argument('--data_dir', type=str, 
                       default='/data2/jinqizhao/ERA5_merge/data/',
                       help='ERA5数据目录路径')
    parser.add_argument('--output_dir', type=str, 
                       default='dataset',
                       help='输出目录')
    
    args = parser.parse_args()
    
    print(f"数据目录: {args.data_dir}")
    print(f"输出目录: {args.output_dir}")
    
    compute_stats_from_nc_files(args.data_dir, args.output_dir)


if __name__ == '__main__':
    main()

