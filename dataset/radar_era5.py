#%%
import torch
from torch import optim
import torch.nn.functional as F
import numpy  as np
import torch.nn as nn
from torch.utils.data import Dataset,DataLoader
import os, glob
import xarray as xr

def data_trans(name,values,path='/home/jinqizhao/Projects/ReSGTransformer/dataset/xdata/'):
    if name == "fy4b":
        data_mean = np.load(path+name+"_data_mean.npy")
        data_std = np.load(path+name+"_data_std.npy")
        data = (values - data_mean) / data_std
    elif name == "surface":
        data_mean = np.load(path+name+"_data_mean.npy")
        data_std = np.load(path+name+"_data_std.npy")
        data = (values - data_mean) / data_std
    elif name == "upper":
        data_mean = np.load(path+name+"_data_mean.npy")
        data_std = np.load(path+name+"_data_std.npy")
        data = (values - data_mean) / data_std
    return data


class DataGenerator(Dataset):
    def __init__(self, path, train_ratio=0.7, valid_ratio=0.3, mode='train', transforms=None):
        self.mode = mode
        self.path3 = path+"merge_upper_new/"
        self.files = sorted(glob.glob(os.path.join(self.path3, '*.nc')))
        self.len = len(self.files)
        if mode == 'train':
            self.files = self.files[:int(self.len*train_ratio)]
        else:
            self.files = self.files[int(self.len*train_ratio):int(self.len*(train_ratio+valid_ratio))]

    def __getitem__(self, idx):
        upper_file1 = xr.open_dataarray(self.files[idx+1])
        upper_file2 = xr.open_dataarray(self.files[idx+2])  
        w_upper_file1 = torch.from_numpy(data_trans("upper",upper_file1.values)[0,0,28:29,:,:])
        w_upper_file2 = torch.from_numpy(data_trans("upper",upper_file2.values)[0,0,28:29,:,:])
        
        return w_upper_file1,w_upper_file2 # (2,1,128,208)

    def __len__(self):
        return len(self.files)-2

if __name__ == '__main__':
    dataset = DataGenerator(path='/data/xxh/danet/')
    for i in range(len(dataset)):
        dataset[i]
        print(i)
