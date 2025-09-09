import time
import torch
import torch.nn.functional as F
from torch.utils import data as data
from torchvision.transforms.functional import normalize
import xarray as xr
import os
import glob

from data_util import paired_era5_paths_from_folder, met2tensor

import numpy as np


class DataGenerator(data.Dataset):
    def __init__(self, folder, era5_folder='/data2/jinqizhao/ERA5_merge/data/', input_time=6, pred_time=6):
        super(DataGenerator, self).__init__()

        # 加载ERA5数据的均值和标准差
        self.era5_mean = np.load('dataset/era5_mean.npy')
        self.era5_std = np.load('dataset/era5_std.npy')
        
        # 加载RRA数据的均值和标准差
        mean_rra = np.load("dataset/rra_surface_mean.npy")[[0,1,2,3,4]]
        std_rra = np.load("dataset/rra_surface_std.npy")[[0,1,2,3,4]]
        self.mean_rra = mean_rra
        self.std_rra = std_rra
    
        self.folder = folder
        self.era5_folder = era5_folder

        # 获取RRA数据路径
        self.paths = paired_era5_paths_from_folder([self.era5_folder,self.folder], ['input', 'out'], input_time, pred_time)
        
    def __getitem__(self, index):
        # 获取RRA数据路径
        path_info = self.paths[index]
        
        # 读取ERA5数据作为data_in和hist_pre
        # 'tp', 't2m', '10u', '10v', 'msl', 
        # 'z950', 'z850', 'z700', 'z500','z200',
        # 't950', 't850', 't700', 't500','t200',
        # 'u950', 'u850', 'u700', 'u500','u200',
        # 'v950', 'v850', 'v700', 'v500','v200',
        # 'q950', 'q850', 'q700', 'q500','q200',
        era5_input_paths = path_info['input_paths']
        data_in = []
        hist_pre = []
        for era5_path in era5_input_paths:
            try:
                with xr.open_dataset(era5_path) as ds:
                    era5_data = ds['input'].sel(lat=slice(35.25, 43), lon=slice(112.25, 120)).values  # 形状: (bs, time, pl, lat, lon)
                    
                    # 移除batch和time维度，只保留 (pl, lat, lon)
                    if len(era5_data.shape) == 5:
                        era5_data = era5_data.squeeze(axis=(0, 1))
                    elif len(era5_data.shape) == 4:
                        era5_data = era5_data.squeeze(axis=0)
                    
                    # 检查是否有nan值，如果有则跳过这个文件
                    if np.isnan(era5_data[0, 0, 0]):
                        # 使用零填充
                        era5_data = np.zeros_like(era5_data)
                    
                    # 使用第一个压力层作为hist_pre，其余作为data_in
                    hist_pre.append(era5_data[0])  # 第一个压力层
                    data_in.append(era5_data[1:])  # 其余压力层
                    
            except Exception as e:
                print(f"读取ERA5文件 {era5_path} 时出错: {e}")
                # 使用零填充
                hist_pre.append(np.zeros((32, 32)))
                data_in.append(np.zeros((29, 32, 32)))
        
        data_in = np.stack(data_in, axis=0)  # T C H W
        hist_pre = np.stack(hist_pre, axis=0)

        # 读取RRA数据作为data_out和data_pre
        # Precipitation, Pressure reduced to MSL, u-component of wind, v-component of wind, Temperature, Specific humidity
        # U950, U850, U700, U500, U200
        # V950, V850, V700, V500, V200
        # T950, T850, T700, T500, T200
        # Z950, Z850, Z700, Z500, Z200
        # Q950, Q850, Q700, Q500, Q200
        out_paths = path_info['out_paths']
        data_out = []
        data_pre = []
        for out_path in out_paths:
            temp = np.load(out_path)
            data_out.append(temp[[1, 2, 3, 4, 5],:,:])
            data_pre.append(temp[0])
        data_out = np.stack(data_out, axis=0)
        data_pre = np.stack(data_pre, axis=0)

        data_in, hist_pre, data_out, data_pre = met2tensor([data_in, hist_pre, data_out, data_pre], float32=True)

        # 对ERA5数据进行标准化
        if self.era5_mean is not None and self.era5_std is not None:
            # 对data_in进行标准化（每个压力层使用对应的均值和标准差）
            for i in range(data_in.shape[1]):  # 遍历压力层
                if i < len(self.era5_mean) and self.era5_std[i] > 0:
                    data_in[:, i] = (data_in[:, i] - self.era5_mean[i+1]) / self.era5_std[i+1]
            
            # 对hist_pre进行标准化（使用第一个压力层的统计量）
            if len(self.era5_mean) > 0 and self.era5_std[0] > 0:
                hist_pre = (hist_pre - self.era5_mean[0]) / self.era5_std[0]
        
        # 对RRA数据进行标准化
        if self.mean is not None or self.std is not None:
            normalize(data_out, self.mean_rra, self.std_rra, inplace=True)
        
        data_pre = torch.round(data_pre, decimals=1)
        # hist_pre = torch.round(hist_pre, decimals=1)
        data_pre = torch.log(data_pre+1)
        # hist_pre = torch.log(hist_pre+1)
        
        return data_in.squeeze(), hist_pre, data_out.squeeze(), data_pre 

    def __len__(self):
        return len(self.paths)

class AverageMeter():
    def __init__(self):
        self.reset()

    def reset(self):
        self.val = 0
        self.avg = 0
        self.sum = 0
        self.count = 0

    def update(self, val, n=1):
        self.val = val
        self.sum += val * n
        self.count += n
        self.avg = self.sum / self.count

if __name__ == '__main__':
    dataset_train = DataGenerator('/data2/jinqizhao/CMA-RRA/merge_npy/train_set', '/data2/jinqizhao/ERA5_merge/data/', input_time=1, pred_time=1)
    dataloader_train = data.DataLoader(dataset_train, batch_size=32, shuffle=None, num_workers=4, drop_last=True)
    end = time.time()
    batch_time = AverageMeter()
    start_time = time.time()

    for i, (input, target) in enumerate(dataloader_train):
        input = input.cuda(non_blocking=True)
        target = target.cuda(non_blocking=True)
        print(target.max())

        batch_time.update(time.time() - end)
        end = time.time()

        if i % 20 ==0:
            print(f"{i}-th Time {batch_time.val:.3f} ({batch_time.avg:.3f})")
        
        # if i > 100:
        #     break
    
    print('total time:', time.time()-start_time)