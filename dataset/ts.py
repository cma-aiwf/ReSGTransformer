from torch.utils import data
import xarray as xr
import numpy as np
import time
import numbers
import random
import torch
import torch.nn.functional as F
import os
import copy
from dateutil.relativedelta import relativedelta
from datetime import datetime, timedelta
import glob
from tqdm import tqdm
import matplotlib.pyplot as plt


# def classify1h(r):
#     r0 = torch.zeros_like(r)
#     r0[r <= 0.1] = 0
#     r0[torch.logical_and(r > 0.1, r <= 2.5)] = 1
#     r0[torch.logical_and(r > 2.5, r <= 5)] = 2
#     r0[torch.logical_and(r > 5, r <= 10)] = 3
#     r0[torch.logical_and(r > 10, r <= 25)] = 4
#     r0[torch.logical_and(r > 25, r <= 50)] = 5
#     r0[r > 50] = 6
#     # r0[r > 9.990] = -1
#     r0[torch.isnan(r)] = -1

#     return r0.long()

def classify1h(r):
    r0 = torch.zeros_like(r)
    r0[r <= 0.1] = 0
    r0[r > 0.1] = 1
    # r0[torch.logical_and(r > 2.5, r <= 5)] = 2
    # r0[torch.logical_and(r > 5, r <= 10)] = 3
    # r0[torch.logical_and(r > 10, r <= 25)] = 4
    # r0[torch.logical_and(r > 25, r <= 50)] = 5
    # r0[r > 50] = 6
    # r0[r > 9.990] = -1
    r0[torch.isnan(r)] = -1

    return r0.long()


class DataGenerator(data.Dataset):
    def __init__(self, root, label_root,  var_dict = ['GPH', 'SHU', 'TEM', 'WIU', 'WIV', 'SSP', '10U', '10V', 'T2M'], lead_time=0, in_len=6, out_len=6, mode='train'):
        """
        Data generator for WeatherBench data.
        Template from https://stanford.edu/~shervine/blog/keras-how-to-generate-data-on-the-fly
        Args:
            ds: Dataset containing all variables
            var_dict: Dictionary of the form {'var': level}. Use None for level if data is of single level
            lead_time: Lead time in hours
            batch_size: Batch size
            shuffle: bool. If True, data is shuffled.
            load: bool. If True, datadet is loaded into RAM.
            mean: If None, compute mean from data.
            std: If None, compute standard deviation from data.
        """
        self.root = root
        self.label_root = label_root
        self.var_dict = var_dict
        # self.nc_files = glob.glob(os.path.join(self.root, '*.nc'))
        # with open("dataset/file_list.txt", 'r') as file:
        #     self.nc_files = [line.strip() for line in file]
        # if mode == 'train':
        #     self.nc_files = [file for file in self.nc_files if file.split('/')[-1]>='2020111000.nc' and file.split('/')[-1]<'2022010100.nc']
        # else:
        #     self.nc_files = [file for file in self.nc_files if file.split('/')[-1]>='2022010100.nc' and file.split('/')[-1]<'2022032312.nc']

        with open("dataset/tp2tp12.txt", 'r') as file:
            self.nc_files = [line.strip() for line in file]
        if mode == 'train':
            self.nc_files = [file for file in self.nc_files if file.split('/')[-1]<'2024010100.nc']
        else:
            self.nc_files = [file for file in self.nc_files if file.split('/')[-1]>='2024010100.nc']

        self.lead_time = lead_time
        self.in_len = in_len
        self.out_len = out_len
        self.size = (128, 256)

        # self.lat = self.data.latitude.values
        # self.lon = self.data.longitude.values
        self.on_epoch_end()

    def on_epoch_end(self):
        'Updates indexes after each epoch'
        self.idxs = np.arange(len(self.nc_files))
        # np.random.shuffle(self.idxs)

    def __len__(self):
        'Denotes the number of batches per epoch'
        return len(self.nc_files) - 10

    def __getitem__(self, i):
        'Generate one batch of data'
        idxs = self.idxs[i]
        # try:
        #     data = xr.open_dataset(self.nc_files[idxs])
        # except Exception as e:
        #     print(F'Error loading {self.nc_files[idxs]}: {e}')
        #     return None
        # data = data.reindex(lat=list(reversed(data.lat)))
        # data = data.sel(lat=slice(0, 60), lon=slice(70, 140))
        # time = data.time + np.timedelta64(data.dtime[0].item(), 'h')
        # # time.dt.year
        # year = time.dt.strftime("%Y").item()
        # day = time.dt.strftime("%Y%m%d").item()
        # hour = time.dt.strftime("%Y%m%d%H").item()
        # try:
        #     label = xr.open_dataset(os.path.join(self.label_root, year, day, hour+'.nc'))
        # except Exception as e:
        #     print(F'Error loading {os.path.join(self.label_root, year, day, hour)}: {e}')
        #     return None
        data = []
        time = datetime.strptime(self.nc_files[idxs].split('/')[-1].split('.')[0],"%Y%m%d%H")
        for j in range(self.in_len + self.out_len):
            dtime = time + timedelta(hours=j)
            year = dtime.strftime("%Y")
            day = dtime.strftime("%Y%m%d")
            hour = dtime.strftime("%Y%m%d%H")
            try:
                temp = xr.open_dataset(os.path.join(self.label_root, year, day, hour+'.nc'))

                temp = temp['data0'][0,0,0,:,:,:].values if 'data0' in temp.variables else temp['tp'][0,0,0,:,:,:].values
                temp[temp<0] = 0
                data.append(temp)
            except Exception as e:
                print(F'Error loading {os.path.join(self.label_root, year, day, hour)}: {e}')
                return None
        
        data = self.RandomCrop(data)
        data = self.ToTensor(data)

        return torch.stack(data[:self.in_len], 0), torch.stack([classify1h(temp) for temp in data[self.in_len:]], 0)

        # data = data.interp(lat=self.lat, lon=self.lon)
        # label = label.interp(lat=self.lat, lon=self.lon)
 
        # data = data.sel(lat=slice(30, 33), lon=slice(118, 121))
        # label = label.sel(lat=slice(30, 33), lon=slice(118, 121))

        # X = np.concatenate([data[var][0,0,0,:,:,:].values for var in self.var_dict], axis=0)
        # X = data['data0'][0,0,0,:,:,:].values if 'data0' in data.variables else data['tp'][0,0,0,:,:,:].values
        # y = label['data0'][0,0,0,:,:,:].values if 'data0' in label.variables else label['tp'][0,0,0,:,:,:].values
        # X[X<0] = 0
        # y[y<0] = 0
        
        # X, y = self.Normalize(X, y)
        # X, y = self.RandomCrop(X, y)
        # X, y = self.ToTensor(X, y)

        # return classify1h(X), classify1h(y)
    
    # def RandomCrop(self, X, y):
    #     if isinstance(self.size, numbers.Number):
    #         self.size = (int(self.size), int(self.size))
    #     th, tw = self.size
    #     h, w = y[0].shape[-2], y[0].shape[-1]
    #     x1 = random.randint(0, w - tw)
    #     y1 = random.randint(0, h - th)
    #     X = self.crop(X, y1, x1, y1 + th, x1 + tw)
    #     y = self.crop(y, y1, x1, y1 + th, x1 + tw)

    #     return X, y

    def RandomCrop(self, data):
        if isinstance(self.size, numbers.Number):
            self.size = (int(self.size), int(self.size))
        th, tw = self.size
        # h, w = data[0].shape[-2], data[0].shape[-1]
        # x1 = random.randint(0, w - tw)
        # y1 = random.randint(0, h - th)
        for i in range(len(data)):
            data[i] = self.crop(data[1], 0, 0, th, tw)

        return data

    def crop(self, im, x_start, y_start, x_end, y_end):
        if len(im.shape) == 3:
            return im[:, x_start:x_end, y_start:y_end]
        else:
            return im[x_start:x_end, y_start:y_end]

    def Normalize(self, X):
        sta = np.load("dataset/ts_era5/out_statistics.npy", allow_pickle=True).item()
        mean = []
        std = []
        for var in self.var_dict:
            mean.append(sta[var]['mean'].data)
            std.append(sta[var]['std'].data)
        mean = np.concatenate(mean)
        std = np.concatenate(std)
        mean.resize(mean.shape[0], 1, 1)
        std.resize(std.shape[0], 1, 1)

        X = (X - mean) /std

        return X

    # def ToTensor(self, X, y):
    #     if isinstance(X, np.ndarray):
    #         X = torch.from_numpy(X).float()
    #     else:
    #         raise TypeError('X Data should be ndarray.')
    #     if isinstance(y, np.ndarray):
    #             y = torch.from_numpy(y).float()
    #     else:
    #         raise TypeError('y Data should be ndarray.')
                     
    #     return X, y

    def ToTensor(self, data):
        for i in range(len(data)):
            if isinstance(data[i], np.ndarray):
                data[i] = torch.from_numpy(data[i]).float()
            else:
                raise TypeError('Data should be ndarray.')       
                          
        return data


if __name__ == '__main__':
    dataset = DataGenerator(root="/mnt/AI_ERA5/TsingHua_ERA5_0701/", label_root="/mnt/OBS/")
    dataloader_train = data.DataLoader(dataset, batch_size=4, shuffle=None, num_workers=1, drop_last=True)
    for i, (input, target) in enumerate(dataloader_train):
        print(i)
        print(input.shape)
    # for i in range(len(dataset)):
    #     X, y = dataset[i]
    #     print(i)
    # print(X.shape)
    # print(y.shape )

    # nc_files = glob.glob(os.path.join("/mnt/AI_ERA5/TsingHua_ERA5_0701/", '*.nc'))
    # nc_files = nc_files[:-1]
    # ex_files = []
    # for file in nc_files:
    #     data = xr.open_dataset(file)
    #     time = data.time + np.timedelta64(data.dtime[0].item(), 'h')
    #     # time.dt.year
    #     year = time.dt.strftime("%Y").item()
    #     day = time.dt.strftime("%Y%m%d").item()
    #     hour = time.dt.strftime("%Y%m%d%H").item()

    #     if os.path.exists(os.path.join("/mnt/OBS/", year, day, hour+'.nc')):
    #         ex_files.append(file)
    
    # with open('file_list', 'w') as file:
    #     for item in ex_files:
    #         file.write(f"{item}\n")

    # nc_files = glob.glob(os.path.join("/mnt/OBS/", '*.nc'))
    # nc_files = nc_files[:-1]

    # file = []
    # for dirpath, _, filenames in os.walk("/mnt/OBS/"):
    #     for filename in filenames:
    #         date = datetime.strptime(filename.split('.')[0],"%Y%m%d%H")
    #         flag = 0
    #         for i in range(1, 13):
    #             next_date = date + timedelta(hours=i)
    #             next_file = next_date.strftime("%Y%m%d%H") + '.nc'
    #             if next_file in filenames:
    #                 flag += 1
    #         if flag == 12:
    #             file.append(os.path.join(dirpath, filename))
    
    # with open('tp2tp12.txt', 'w') as f:
    #     for line in file:
    #         f.write(line+'\n')
    


