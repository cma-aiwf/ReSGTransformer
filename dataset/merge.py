import os
import numpy as np
from tqdm import tqdm  # 进度条，可选
import datetime
from multiprocessing import Pool, cpu_count


def parallel_process(file_list, num_processes=32):
    """
    并行处理所有文件
    """
    num_processes = num_processes
    
    chunk_size = len(file_list) // num_processes
    chunks = [
        file_list[i:i+chunk_size]
        for i in range(0, len(file_list), chunk_size)
    ]
    
    with Pool(num_processes) as pool:
        results = pool.map(merge, chunks)
    return results

def generate_hourly_timestamps(start_year, end_year):
    start = datetime.datetime(start_year, 1, 1, 0, 0, 0)  # 起始时间：年初 00:00:00
    end = datetime.datetime(end_year, 12, 31, 23, 0, 0)  # 结束时间：年末 23:00:00
    timestamps = []
    
    current = start
    while current <= end:
        timestamps.append(current.strftime("%Y%m%d%H%M%S"))  # 格式化为 YYYYMMDDHHMMSS
        current += datetime.timedelta(hours=1)  # 每次增加1小时
    
    return timestamps

def merge(timestamps):
    for timestamp in timestamps:
        if timestamp[:4] < '2022':
            file1_path = f'/data/jinqizhao/CMA-RRA/surface_npy/train_set/{timestamp[:4]}/CMA-RRA-SL-{timestamp}.npy'
            file2_path = f'/data/jinqizhao/CMA-RRA/plevel_npy/train_set/{timestamp[:4]}/CMA-RRA-PL-{timestamp}.npy'
            output_path = f'/data2/jinqizhao/CMA-RRA/merge_npy/train_set/{timestamp[:4]}/{timestamp[:10]}.npy'
        else:
            file1_path = f'/data/jinqizhao/CMA-RRA/surface_npy/test_set/{timestamp[:4]}/CMA-RRA-SL-{timestamp}.npy'
            file2_path = f'/data/jinqizhao/CMA-RRA/plevel_npy/test_set/{timestamp[:4]}/CMA-RRA-PL-{timestamp}.npy'
            output_path = f'/data2/jinqizhao/CMA-RRA/merge_npy/test_set/{timestamp[:4]}/{timestamp[:10]}.npy'
        # if os.path.exists(output_path):
        #     print('saved', output_path)
        #     continue
        if not os.path.exists(os.path.dirname(output_path)):
            os.mkdir(os.path.dirname(output_path))

        # 1. 加载第一个数组并转换类型 (内存映射模式)
        temp = np.load(file1_path)
        arr1 = np.expand_dims(temp[6] + temp[7], axis=0)
        arr2 = temp[[1, 4, 5, 3, 2]]
        arr3 = np.load(file2_path)[[0,1,2,3,4]]
        arr3 = arr3.reshape(-1, arr3.shape[-2], arr3.shape[-1])

        merged_arr = np.concatenate([arr1, arr2, arr3], axis=0)
        merged_arr = merged_arr.astype('float32')

        print(f"保存合并数组到 {output_path}...")
        np.save(output_path, merged_arr)
        print("完成! 输出形状:", merged_arr.shape)

if __name__ == '__main__':
    hourly_ = generate_hourly_timestamps(2019, 2019)
    # parallel_process(hourly_)
    merge(hourly_)