# 每小时降水量最大值计算功能

## 功能概述

新增的 `calculate_hourly_maximum_precipitation` 函数专门用于计算2018-2020年训练数据中每小时的降水量最大值，并提供详细的位置信息。

## 主要特性

### 🎯 核心功能
- **每小时最大值计算** - 计算24小时中每小时的降水量最大值
- **位置记录** - 记录最大值在数据中的具体位置（行、列坐标）
- **文件追踪** - 记录最大值对应的文件名
- **多通道支持** - 支持指定不同的数据通道

### 📊 输出信息
- 每小时的降水量最大值
- 最大值对应的文件名
- 最大值在数据中的位置坐标
- 总体统计信息（最大值、最小值、平均值等）

## 使用方法

### 1. 单独计算最大值
```bash
# 只计算每小时最大值
python3 calculate_precipitation_stats_enhanced.py --mode max

# 指定数据目录和通道
python3 calculate_precipitation_stats_enhanced.py --mode max --data_dir /path/to/data --channel 1

# 指定输出文件名
python3 calculate_precipitation_stats_enhanced.py --mode max --max_output my_max_results.json
```

### 2. 同时计算统计信息和最大值
```bash
# 计算统计信息和最大值
python3 calculate_precipitation_stats_enhanced.py --mode both

# 指定不同的输出文件
python3 calculate_precipitation_stats_enhanced.py --mode both --output stats.json --max_output max.json
```

### 3. 编程调用
```python
from calculate_precipitation_stats_enhanced import calculate_hourly_maximum_precipitation

# 计算每小时最大值
results = calculate_hourly_maximum_precipitation(
    train_data_dir='/path/to/data',
    precipitation_channel=0,
    output_file='hourly_max_precipitation.json'
)

if results:
    max_values = results['hourly_maximum_precipitation']['max_values']
    max_files = results['hourly_maximum_precipitation']['max_files']
    max_positions = results['hourly_maximum_precipitation']['max_positions']
    
    # 访问特定小时的最大值
    hour_12_max = max_values['12']
    hour_12_file = max_files['12']
    hour_12_pos = max_positions['12']
    
    print(f"12点最大值: {hour_12_max}")
    print(f"对应文件: {hour_12_file}")
    print(f"位置坐标: {hour_12_pos}")
```

## 命令行参数

### 新增参数
- `--mode`: 计算模式
  - `stats`: 只计算统计信息（默认）
  - `max`: 只计算每小时最大值
  - `both`: 同时计算统计信息和最大值
- `--max_output`: 最大值计算结果输出文件名（默认：hourly_max_precipitation.json）

### 原有参数
- `--data_dir`: 训练数据目录路径
- `--channel`: 降水量数据通道索引（默认：0）
- `--output`: 统计信息输出文件名（默认：precipitation_statistics.json）

## 输出格式

### JSON文件结构
```json
{
  "data_info": {
    "train_data_directory": "/path/to/data",
    "total_files_processed": 12345,
    "precipitation_channel": 0,
    "calculation_time": 45.67
  },
  "hourly_maximum_precipitation": {
    "max_values": {
      "0": 2.345678,
      "1": 3.456789,
      "2": 1.234567,
      ...
      "23": 4.567890
    },
    "max_files": {
      "0": "2018010100.npy",
      "1": "2018010101.npy",
      "2": "2018010102.npy",
      ...
      "23": "2018010123.npy"
    },
    "max_positions": {
      "0": [100, 150],
      "1": [120, 180],
      "2": [90, 140],
      ...
      "23": [110, 160]
    }
  }
}
```

### 控制台输出示例
```
================================================================================
每小时降水量最大值统计结果
================================================================================
  00:00 - 最大值: 2.345678, 文件: 2018010100.npy, 位置: (100, 150)
  01:00 - 最大值: 3.456789, 文件: 2018010101.npy, 位置: (120, 180)
  02:00 - 最大值: 1.234567, 文件: 2018010102.npy, 位置: (90, 140)
  ...
  23:00 - 最大值: 4.567890, 文件: 2018010123.npy, 位置: (110, 160)

结果已保存到: hourly_max_precipitation.json
总计算时间: 45.67 秒

最大值计算完成！

最大值统计:
  总体最大值: 15.678901
  总体最小值: 0.123456
  总体平均值: 3.456789
  最大值最多的小时: 14:00 (15.678901)
```

## 应用场景

### 1. 气象数据分析
- 识别极端降水事件
- 分析降水的时间分布特征
- 研究降水强度的日变化规律

### 2. 模型训练优化
- 设置合理的损失函数权重
- 优化数据预处理策略
- 调整模型参数

### 3. 数据质量检查
- 检测异常值
- 验证数据完整性
- 评估数据分布

### 4. 科学研究
- 气候模式验证
- 极端天气研究
- 风险评估

## 技术特点

### 内存优化
- 逐文件处理，避免内存溢出
- 只保存必要的位置信息
- 支持大文件处理

### 错误处理
- 自动跳过损坏文件
- 处理无效数据
- 详细的错误日志

### 性能优化
- 使用numpy向量化操作
- 进度条显示处理进度
- 高效的文件遍历

## 注意事项

1. **数据格式** - 确保数据文件为.npy格式
2. **时间信息** - 文件名应包含时间信息以便正确分类
3. **内存使用** - 处理大量数据时注意内存使用情况
4. **位置坐标** - 位置坐标从0开始计数

## 测试

运行测试脚本验证功能：
```bash
python3 test_max_precipitation.py
```

测试包括：
- 基本最大值计算功能
- 不同通道的处理
- 特殊值的识别
- 位置信息的准确性

## 扩展建议

1. **并行处理** - 添加多进程支持以提高处理速度
2. **可视化** - 生成最大值分布图表
3. **统计分析** - 添加更多统计指标（如百分位数）
4. **数据库支持** - 支持将结果保存到数据库
5. **实时监控** - 支持实时数据流处理

## 联系信息

如有问题或建议，请联系开发团队。 