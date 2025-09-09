# 降水量分析工具 (> 0.1 阈值)

## 概述

本工具专门分析降水量大于0.1的像素点分布情况，专注于有意义的降水事件，忽略微小的降水值。

## 主要功能

### 1. 分布图分析 (`plot_precipitation_distribution`)

**修改内容：**
- 只分析降水量 > 0.1 的像素点
- 显示大于0.1像素点的数量和百分比
- 更新所有图表标题和标签

**生成的图表：**
1. **降水量分布 (> 0.1)** - 对数尺度直方图
2. **降水量分布 (线性尺度)** - 线性尺度直方图  
3. **小值范围分布 (0.1-10)** - 重点关注0.1-10范围
4. **累积分布函数** - 显示50%、75%、90%分位数

### 2. 每小时分布分析 (`plot_hourly_distribution`)

**修改内容：**
- 每小时只统计降水量 > 0.1 的像素点
- 更新图表标题为 "Hourly Precipitation Distribution (> 0.1)"

### 3. 阈值分析 (`plot_threshold_analysis`)

**修改内容：**
- 阈值范围调整为 0.1-10.0
- 只分析降水量 > 0.1 的像素点
- 关键阈值点：0.2, 0.5, 1.0, 2.0, 5.0
- 比例计算基于 > 0.1 的像素点

### 4. 统计报告 (`generate_statistics_report`)

**修改内容：**
- 报告标题更新为 "Precipitation Statistical Analysis Report (> 0.1)"
- 统计信息只基于 > 0.1 的像素点
- 显示大于0.1像素点的数量和百分比
- 阈值分析基于 > 0.1 像素点的相对比例

## 使用方法

```bash
# 基本用法
python3 plot_precipitation_distribution.py --data_dir /path/to/data

# 指定输出目录
python3 plot_precipitation_distribution.py --data_dir /path/to/data --output_dir my_plots

# 限制处理文件数量
python3 plot_precipitation_distribution.py --data_dir /path/to/data --max_files 1000

# 不保存图片（只显示）
python3 plot_precipitation_distribution.py --data_dir /path/to/data --no_save
```

## 输出文件

1. **precipitation_distribution.png** - 主要分布图
2. **hourly_precipitation_distribution.png** - 每小时分布图
3. **threshold_analysis.png** - 阈值分析图
4. **precipitation_analysis_report.txt** - 统计报告

## 统计报告内容

```
Precipitation Statistical Analysis Report (> 0.1)
==================================================
Generated Time: 2024-01-XX XX:XX:XX

Basic Statistics (Precipitation > 0.1):
----------------------------------------
Total Pixels: 1,000,000
Pixels > 0.1: 150,000 (15.00%)
Mean: 2.345678
Median: 1.234567
Standard Deviation: 3.456789
Minimum: 0.100001
Maximum: 25.678901

Percentiles (Precipitation > 0.1):
----------------------------------------
25%: 0.345678
50%: 1.234567
75%: 3.456789
90%: 8.901234
95%: 15.678901
99%: 22.345678

Threshold Analysis (Relative to > 0.1 pixels):
----------------------------------------
Precipitation>0.2: 85.4321%
Precipitation>0.5: 65.4321%
Precipitation>1.0: 45.4321%
Precipitation>2.0: 25.4321%
Precipitation>5.0: 8.4321%
Precipitation>10.0: 2.4321%
```

## 优势

1. **聚焦有意义事件** - 只分析有实际意义的降水事件
2. **减少噪声** - 忽略微小的降水值，提高分析质量
3. **更准确的统计** - 统计信息更贴近实际应用需求
4. **清晰的阈值分析** - 基于有意义阈值的比例分析

## 测试

运行测试脚本验证功能：

```bash
python3 test_threshold_01.py
```

测试将验证：
- 数据加载功能
- 阈值过滤功能
- 统计报告生成
- 图表绘制功能

## 注意事项

- 如果数据中没有降水量 > 0.1 的像素点，程序会提示并退出
- 所有统计和图表都基于 > 0.1 的像素点计算
- 阈值分析的比例是相对于 > 0.1 像素点的比例，不是总像素点的比例 