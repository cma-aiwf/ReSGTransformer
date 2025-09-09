#!/usr/bin/env python3
"""
绘制降水量概率密度分布图
结合cma_data_dual.py的数据加载方式
"""

import os
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from tqdm import tqdm
import json
from datetime import datetime
import argparse

# 设置中文字体
plt.rcParams['font.sans-serif'] = ['SimHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

def load_precipitation_data(data_dir, max_files=1000):
    """
    Load precipitation data, following cma_data_dual.py loading method
    """
    print(f"Loading precipitation data...")
    print(f"Data directory: {data_dir}")
    
    all_precipitation = []
    file_count = 0
    
    # 遍历2018-2021年的数据
    for year in ['2018']:
        year_dir = os.path.join(data_dir, year)
        if not os.path.exists(year_dir):
            print(f"  Year {year} directory does not exist: {year_dir}")
            continue
            
        print(f"  Processing year {year}...")
        year_files = 0
        
        # 遍历该年份下的所有文件
        for filename in os.listdir(year_dir):
            if filename.endswith('.npy') and file_count < max_files:
                file_path = os.path.join(year_dir, filename)
                
                try:
                    # 加载数据，参考cma_data_dual.py的加载方式
                    data = np.load(file_path)
                    
                    # 根据cma_data_dual.py，降水量是第1个通道（索引为0）
                    if len(data.shape) == 3:
                        precipitation = data[0]  # 第1个通道是降水量
                    elif len(data.shape) == 2:
                        precipitation = data
                    else:
                        continue
                    
                    # 过滤掉无效值
                    valid_mask = ~np.isnan(precipitation) & ~np.isinf(precipitation)
                    valid_precipitation = precipitation[valid_mask]
                    
                    if len(valid_precipitation) > 0:
                        all_precipitation.extend(valid_precipitation.flatten())
                        year_files += 1
                        file_count += 1
                        
                        if file_count >= max_files:
                            break
                            
                except Exception as e:
                    print(f"Error processing file {file_path}: {e}")
                    continue
        
        print(f"    Processed {year_files} files")
        
        if file_count >= max_files:
            break
    
    all_precipitation = np.array(all_precipitation)
    print(f"Total loaded {file_count} files, {len(all_precipitation):,} valid pixels")
    print(f"Precipitation range: [{all_precipitation.min():.6f}, {all_precipitation.max():.6f}]")
    
    return all_precipitation

def plot_precipitation_distribution(precipitation_data, output_dir='plots', save_plots=True):
    """
    Plot precipitation probability density distribution (only > 0.1)
    """
    print("Drawing precipitation distribution plots (only > 0.1)...")
    
    # 创建输出目录
    if save_plots and not os.path.exists(output_dir):
        os.makedirs(output_dir)
    
    # 只考虑降水量大于0.1的像素点
    significant_precipitation = precipitation_data[precipitation_data > 0.1]
    print(f"Precipitation pixels > 0.1: {len(significant_precipitation):,}")
    print(f"Percentage of pixels > 0.1: {len(significant_precipitation)/len(precipitation_data)*100:.2f}%")
    
    if len(significant_precipitation) == 0:
        print("No precipitation data > 0.1 found!")
        return None
    
    # 设置图形样式
    plt.style.use('seaborn-v0_8')
    fig, axes = plt.subplots(2, 2, figsize=(15, 12))
    fig.suptitle('Precipitation Distribution Analysis (> 0.1)', fontsize=16, fontweight='bold')
    
    # 1. 整体分布直方图 (> 0.1)
    ax1 = axes[0, 0]
    ax1.hist(significant_precipitation, bins=100, density=True, alpha=0.7, color='skyblue', edgecolor='black')
    ax1.set_xlabel('Precipitation (> 0.1)')
    ax1.set_ylabel('Probability Density')
    ax1.set_title('Precipitation Distribution (> 0.1)')
    ax1.set_xscale('log')
    ax1.grid(True, alpha=0.3)
    
    # 添加统计信息
    mean_val = np.mean(significant_precipitation)
    median_val = np.median(significant_precipitation)
    ax1.axvline(mean_val, color='red', linestyle='--', label=f'Mean: {mean_val:.4f}')
    ax1.axvline(median_val, color='orange', linestyle='--', label=f'Median: {median_val:.4f}')
    ax1.legend()
    
    # 2. 线性尺度分布
    ax2 = axes[0, 1]
    ax2.hist(significant_precipitation, bins=100, density=True, alpha=0.7, color='lightgreen', edgecolor='black')
    ax2.set_xlabel('Precipitation (> 0.1)')
    ax2.set_ylabel('Probability Density')
    ax2.set_title('Precipitation Distribution (Linear Scale)')
    ax2.grid(True, alpha=0.3)
    
    # 添加统计信息
    mean_linear = np.mean(significant_precipitation)
    median_linear = np.median(significant_precipitation)
    ax2.axvline(mean_linear, color='red', linestyle='--', label=f'Mean: {mean_linear:.4f}')
    ax2.axvline(median_linear, color='orange', linestyle='--', label=f'Median: {median_linear:.4f}')
    ax2.legend()
    
    # 3. 小值范围分布（0.1-10）
    ax3 = axes[1, 0]
    small_data = significant_precipitation[(significant_precipitation >= 0.1) & (significant_precipitation <= 10)]
    ax3.hist(small_data, bins=50, density=True, alpha=0.7, color='lightcoral', edgecolor='black')
    ax3.set_xlabel('Precipitation (0.1-10)')
    ax3.set_ylabel('Probability Density')
    ax3.set_title('Small Value Range Distribution (0.1-10)')
    ax3.grid(True, alpha=0.3)
    
    # 添加关键阈值线
    ax3.axvline(0.5, color='red', linestyle='--', label='Threshold: 0.5')
    ax3.axvline(1.0, color='blue', linestyle='--', label='Threshold: 1.0')
    ax3.legend()
    
    # 4. 累积分布函数
    ax4 = axes[1, 1]
    sorted_data = np.sort(significant_precipitation)
    cumulative_prob = np.arange(1, len(sorted_data) + 1) / len(sorted_data)
    ax4.plot(sorted_data, cumulative_prob, linewidth=2, color='purple')
    ax4.set_xlabel('Precipitation (> 0.1)')
    ax4.set_ylabel('Cumulative Probability')
    ax4.set_title('Cumulative Distribution Function')
    ax4.set_xscale('log')
    ax4.grid(True, alpha=0.3)
    
    # 添加关键分位数
    p50 = np.percentile(significant_precipitation, 50)
    p75 = np.percentile(significant_precipitation, 75)
    p90 = np.percentile(significant_precipitation, 90)
    ax4.axvline(p50, color='red', linestyle='--', label=f'50th Percentile: {p50:.4f}')
    ax4.axvline(p75, color='orange', linestyle='--', label=f'75th Percentile: {p75:.4f}')
    ax4.axvline(p90, color='green', linestyle='--', label=f'90th Percentile: {p90:.4f}')
    ax4.legend()
    
    plt.tight_layout()
    
    if save_plots:
        plot_path = os.path.join(output_dir, 'precipitation_distribution.png')
        plt.savefig(plot_path, dpi=300, bbox_inches='tight')
        print(f"Distribution plot saved to: {plot_path}")
    
    plt.show()
    
    return fig

def plot_hourly_distribution(precipitation_data, data_dir, output_dir='plots', save_plots=True):
    """
    Plot hourly precipitation distribution (only > 0.1)
    """
    print("Drawing hourly precipitation distribution (only > 0.1)...")
    
    hourly_data = {hour: [] for hour in range(24)}
    
    # 重新加载数据，按小时分类
    file_count = 0
    for year in ['2018']:
        year_dir = os.path.join(data_dir, year)
        if not os.path.exists(year_dir):
            continue
            
        for filename in os.listdir(year_dir):
            if filename.endswith('.npy') and file_count < 500:  # 减少文件数量以提高速度
                file_path = os.path.join(year_dir, filename)
                
                try:
                    data = np.load(file_path)
                    
                    if len(data.shape) == 3:
                        precipitation = data[0]
                    elif len(data.shape) == 2:
                        precipitation = data
                    else:
                        continue
                    
                    # 从文件名提取小时信息
                    if filename.endswith('.npy'):
                        time_str = filename[:-4]
                        if len(time_str) >= 10:
                            hour = int(time_str[-2:])
                            if 0 <= hour <= 23:
                                valid_mask = ~np.isnan(precipitation) & ~np.isinf(precipitation)
                                valid_precipitation = precipitation[valid_mask]
                                # 只考虑大于0.1的降水量
                                significant_precipitation = valid_precipitation[valid_precipitation > 0.1]
                                if len(significant_precipitation) > 0:
                                    hourly_data[hour].extend(significant_precipitation.flatten())
                    
                    file_count += 1
                    
                except Exception as e:
                    continue
    
    # 绘制每小时分布
    fig, axes = plt.subplots(4, 6, figsize=(20, 12))
    fig.suptitle('Hourly Precipitation Distribution (> 0.1)', fontsize=16, fontweight='bold')
    
    for hour in range(24):
        row = hour // 6
        col = hour % 6
        ax = axes[row, col]
        
        if hourly_data[hour]:
            data_hour = np.array(hourly_data[hour])
            ax.hist(data_hour, bins=30, density=True, alpha=0.7, color='lightblue', edgecolor='black')
            ax.set_title(f'{hour:02d}:00')
            ax.set_xscale('log')
            ax.grid(True, alpha=0.3)
            
            # 添加统计信息
            mean_hour = np.mean(data_hour)
            ax.axvline(mean_hour, color='red', linestyle='--', alpha=0.7)
            ax.text(0.7, 0.9, f'Mean: {mean_hour:.3f}', transform=ax.transAxes, fontsize=8)
        else:
            ax.text(0.5, 0.5, 'No Data', transform=ax.transAxes, ha='center', va='center')
            ax.set_title(f'{hour:02d}:00')
    
    plt.tight_layout()
    
    if save_plots:
        plot_path = os.path.join(output_dir, 'hourly_precipitation_distribution.png')
        plt.savefig(plot_path, dpi=300, bbox_inches='tight')
        print(f"Hourly distribution plot saved to: {plot_path}")
    
    plt.show()
    
    return fig

def plot_threshold_analysis(precipitation_data, output_dir='plots', save_plots=True):
    """
    Plot threshold analysis (only > 0.1)
    """
    print("Drawing threshold analysis plots (only > 0.1)...")
    
    # 只考虑大于0.1的降水量
    significant_precipitation = precipitation_data[precipitation_data > 0.1]
    
    if len(significant_precipitation) == 0:
        print("No precipitation data > 0.1 found for threshold analysis!")
        return None
    
    # 调整阈值范围，从0.1开始
    thresholds = np.arange(0.1, 10.0, 0.05)
    ratios = []
    
    for threshold in thresholds:
        ratio = np.sum(significant_precipitation > threshold) / len(significant_precipitation)
        ratios.append(ratio)
    
    ratios = np.array(ratios)
    
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))
    fig.suptitle('Precipitation Threshold Analysis (> 0.1)', fontsize=16, fontweight='bold')
    
    # 1. 阈值vs比例
    ax1.plot(thresholds, ratios * 100, linewidth=2, color='blue')
    ax1.set_xlabel('Threshold (> 0.1)')
    ax1.set_ylabel('Pixel Ratio Above Threshold (%)')
    ax1.set_title('Threshold vs Pixel Ratio')
    ax1.grid(True, alpha=0.3)
    ax1.set_xscale('log')
    
    # 添加关键点
    key_thresholds = [0.2, 0.5, 1.0, 2.0, 5.0]
    for thresh in key_thresholds:
        if thresh in thresholds:
            idx = np.where(thresholds == thresh)[0][0]
            ratio = ratios[idx]
            ax1.plot(thresh, ratio * 100, 'ro', markersize=8)
            ax1.annotate(f'{ratio*100:.2f}%', (thresh, ratio * 100), 
                        xytext=(10, 10), textcoords='offset points')
    
    # 2. 对数比例
    ax2.semilogy(thresholds, ratios * 100, linewidth=2, color='red')
    ax2.set_xlabel('Threshold (> 0.1)')
    ax2.set_ylabel('Pixel Ratio Above Threshold (%)')
    ax2.set_title('Threshold vs Pixel Ratio (Log Scale)')
    ax2.grid(True, alpha=0.3)
    ax2.set_xscale('log')
    
    # 添加关键点
    for thresh in key_thresholds:
        if thresh in thresholds:
            idx = np.where(thresholds == thresh)[0][0]
            ratio = ratios[idx]
            ax2.plot(thresh, ratio * 100, 'ro', markersize=8)
            ax2.annotate(f'{ratio*100:.2f}%', (thresh, ratio * 100), 
                        xytext=(10, 10), textcoords='offset points')
    
    plt.tight_layout()
    
    if save_plots:
        plot_path = os.path.join(output_dir, 'threshold_analysis.png')
        plt.savefig(plot_path, dpi=300, bbox_inches='tight')
        print(f"Threshold analysis plot saved to: {plot_path}")
    
    plt.show()
    
    return fig

def generate_statistics_report(precipitation_data, output_file='precipitation_analysis_report.txt'):
    """
    Generate statistical analysis report (only > 0.1)
    """
    print("Generating statistical analysis report (only > 0.1)...")
    
    # 只考虑大于0.1的降水量
    significant_precipitation = precipitation_data[precipitation_data > 0.1]
    
    if len(significant_precipitation) == 0:
        print("No precipitation data > 0.1 found!")
        return None
    
    # 计算统计信息
    stats = {
        'total_pixels': len(precipitation_data),
        'pixels_above_01': len(significant_precipitation),
        'percentage_above_01': len(significant_precipitation) / len(precipitation_data) * 100,
        'mean': np.mean(significant_precipitation),
        'median': np.median(significant_precipitation),
        'std': np.std(significant_precipitation),
        'min': np.min(significant_precipitation),
        'max': np.max(significant_precipitation),
        'percentiles': {
            '25%': np.percentile(significant_precipitation, 25),
            '50%': np.percentile(significant_precipitation, 50),
            '75%': np.percentile(significant_precipitation, 75),
            '90%': np.percentile(significant_precipitation, 90),
            '95%': np.percentile(significant_precipitation, 95),
            '99%': np.percentile(significant_precipitation, 99)
        }
    }
    
    # 计算不同阈值的比例（相对于大于0.1的像素）
    thresholds = [0.2, 0.5, 1.0, 2.0, 5.0, 10.0]
    threshold_ratios = {}
    for threshold in thresholds:
        ratio = np.sum(significant_precipitation > threshold) / len(significant_precipitation)
        threshold_ratios[f'>{threshold}'] = ratio
    
    # 写入报告
    with open(output_file, 'w', encoding='utf-8') as f:
        f.write("Precipitation Statistical Analysis Report (> 0.1)\n")
        f.write("=" * 50 + "\n")
        f.write(f"Generated Time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n")
        
        f.write("Basic Statistics (Precipitation > 0.1):\n")
        f.write("-" * 40 + "\n")
        f.write(f"Total Pixels: {stats['total_pixels']:,}\n")
        f.write(f"Pixels > 0.1: {stats['pixels_above_01']:,} ({stats['percentage_above_01']:.2f}%)\n")
        f.write(f"Mean: {stats['mean']:.6f}\n")
        f.write(f"Median: {stats['median']:.6f}\n")
        f.write(f"Standard Deviation: {stats['std']:.6f}\n")
        f.write(f"Minimum: {stats['min']:.6f}\n")
        f.write(f"Maximum: {stats['max']:.6f}\n\n")
        
        f.write("Percentiles (Precipitation > 0.1):\n")
        f.write("-" * 40 + "\n")
        for p, value in stats['percentiles'].items():
            f.write(f"{p}: {value:.6f}\n")
        f.write("\n")
        
        f.write("Threshold Analysis (Relative to > 0.1 pixels):\n")
        f.write("-" * 40 + "\n")
        for threshold, ratio in threshold_ratios.items():
            f.write(f"Precipitation{threshold}: {ratio*100:.4f}%\n")
    
    print(f"Analysis report saved to: {output_file}")
    return stats

def main():
    """
    主函数
    """
    parser = argparse.ArgumentParser(description='Plot precipitation probability density distribution')
    parser.add_argument('--data_dir', type=str, required=True, help='Training data directory path')
    parser.add_argument('--output_dir', type=str, default='plots', help='Output directory')
    parser.add_argument('--max_files', type=int, default=40000, help='Maximum number of files to process')
    parser.add_argument('--no_save', action='store_true', help='Do not save images')
    
    args = parser.parse_args()
    
    # 检查数据目录
    if not os.path.exists(args.data_dir):
        print(f"Data directory does not exist: {args.data_dir}")
        return
    
    # 加载数据
    precipitation_data = load_precipitation_data(args.data_dir, args.max_files)
    
    if len(precipitation_data) == 0:
        print("No valid data loaded")
        return
    
    # 生成统计报告
    stats = generate_statistics_report(precipitation_data)
    
    if stats is None:
        print("No significant precipitation data found. Exiting.")
        return
    
    # 绘制分布图
    save_plots = not args.no_save
    plot_precipitation_distribution(precipitation_data, args.output_dir, save_plots)
    plot_hourly_distribution(precipitation_data, args.data_dir, args.output_dir, save_plots)
    plot_threshold_analysis(precipitation_data, args.output_dir, save_plots)
    
    print("\nAnalysis completed!")
    print(f"Images saved to directory: {args.output_dir}")
    print(f"Report file: precipitation_analysis_report.txt")

if __name__ == "__main__":
    main() 