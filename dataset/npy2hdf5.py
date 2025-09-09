import os
import numpy as np
import h5py
from tqdm import tqdm  # 进度条，可选安装
from data_util import scandir

def merge_npy_to_hdf5(input_dir, output_dir, window_size=6):
    """
    将按时间排序的 NPY 文件以滑动窗口方式合并为 HDF5 文件
    
    参数:
    input_dir: 包含 NPY 文件的输入目录
    output_dir: 输出 HDF5 文件的目录
    window_size: 滑动窗口大小 (默认为6)
    """
    # 确保输出目录存在
    os.makedirs(output_dir, exist_ok=True)
    
    # 获取所有 NPY 文件并按时间排序
    # npy_files = sorted([
    #     f for f in os.listdir(input_dir) 
    #     if f.endswith('.npy') and f.split('.')[0].isdigit()
    # ])
    npy_files = list(scandir(input_dir, suffix='npy', recursive=True))
    npy_files.sort()
    
    print(f"找到 {len(npy_files)} 个 NPY 文件")
    
    # 验证文件数量是否足够
    if len(npy_files) < window_size:
        raise ValueError(f"文件数量 ({len(npy_files)}) 小于窗口大小 ({window_size})")
    
    # 获取数据形状参考 (使用第一个文件)
    sample_data = np.load(os.path.join(input_dir, npy_files[0]))
    c, h, w = sample_data.shape
    
    # 滑动窗口处理
    total_windows = len(npy_files) - window_size + 1
    for i in tqdm(range(total_windows), desc="处理滑动窗口"):
        # 获取当前窗口的文件
        window_files = npy_files[i:i+window_size]
        
        # 创建合并数组
        merged_data = np.zeros((window_size, c, h, w), dtype=sample_data.dtype)
        
        # 加载并堆叠数据
        for j, file in enumerate(window_files):
            data = np.load(os.path.join(input_dir, file))
            merged_data[j] = data
        
        # 创建输出文件名 (基于第一个文件的时间戳)
        timestamp = os.path.splitext(window_files[0])[0]
        output_path = os.path.join(output_dir, f"{timestamp}.h5")
        
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        
        # 保存为 HDF5
        with h5py.File(output_path, 'w') as hf:
            hf.create_dataset('data', data=merged_data, chunks=True)
    
    print(f"成功创建 {total_windows} 个 HDF5 文件到 {output_dir}")

# 使用示例
if __name__ == "__main__":
    input_directory = "/data/jinqizhao/CMA-RRA/merge_npy/"  # 替换为你的 NPY 文件目录
    output_directory = "/data/jinqizhao/CMA-RRA/merge_hdf5/"  # 替换为输出目录
    
    merge_npy_to_hdf5(input_directory, output_directory)