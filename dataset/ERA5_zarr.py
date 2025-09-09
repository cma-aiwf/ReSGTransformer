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
import datetime
import glob
from tqdm import tqdm
import matplotlib.pyplot as plt


class DataGenerator(data.Dataset):
    def __init__(self, var_dict, lead_time,
                 resolution=0.25, shuffle=True, mean=None, std=None, in_len=1, out_len=1, size=(192, 256), mode='train', mission='cls', model=None):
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
        obs_path = "gs://weatherbench2/datasets/era5//1959-2023_01_10-6h-240x121_equiangular_with_poles_conservative.zarr"

        self.var_dict = var_dict
        self.shuffle = shuffle
        self.lead_time = lead_time
        self.in_len = in_len
        self.out_len = out_len

        if mode == 'train':
            start_time = datetime.datetime(1989, 1, 1, 0, 0, 0)
            end_time = datetime.datetime(2019, 1, 1, 0, 0, 0)
        elif mode == 'val':
            start_time = datetime.datetime(2019, 1, 1, 0, 0, 0)
            end_time = datetime.datetime(2020, 1, 1, 0, 0, 0)        
        elif mode == 'test':
            start_time = datetime.datetime(2020, 1, 1, 0, 0, 0)
            end_time = datetime.datetime(2021, 1, 1, 0, 0, 0)   

        self.time_table = []
        while start_time < end_time:
            self.time_table.append(start_time)
            start_time += datetime.timedelta(hours=6)

        self.data = xr.open_zarr(obs_path)
        self.data = self.data.sel(time=slice(self.time_table[0], self.time_table[-1]))

        self.lat = self.data.latitude.values
        self.lon = self.data.longitude.values
        self.on_epoch_end()

    def __len__(self):
        'Denotes the number of batches per epoch'
        return len(self.time_table[:-48])

    def __getitem__(self, i):
        'Generate one batch of data'
        idxs = self.idxs[i]
        X = self.load_data(idxs, idxs+self.in_len-1)
        y = self.data['total_precipitation_6hr'].sel(time=slice(self.time_table[idxs], self.time_table[idxs+self.in_len+self.out_len-1])).values
        st = []
        for m in range(self.in_len):
            st.append(self.time_table[idxs+m])
        st = np.array(st)
        st = self.get_SunAngle(st, self.lat, self.lon)
        
        X = self.Normalize(X)
        X, y, st = self.ToTensor(X, y, st)

        return X, [temp.unsqueeze(0)*1000 for temp in y[self.in_len:]], [temp.unsqueeze(0)*1000 for temp in y[:self.in_len]], [temp for temp in st]
        
    def on_epoch_end(self):
        'Updates indexes after each epoch'
        self.idxs = np.arange(len(self.time_table[:-24]))
        if self.shuffle == True:
            np.random.shuffle(self.idxs)

    def Normalize(self, X, mean=None, std=None):
        mean = xr.open_mfdataset('dataset/WB2/mean_tc_geo_rtuvw.nc') if mean is None else mean
        std = xr.open_mfdataset('dataset/WB2/std_tc_geo_rtuvw.nc') if std is None else std
        mean = np.concatenate([np.expand_dims(mean['total_cloud_cover'].values, 0), mean['geopotential'].values,
                               mean['relative_humidity'].values, mean['temperature'].values,
                               mean['u_component_of_wind'].values, mean['v_component_of_wind'].values,
                               mean['vertical_velocity'].values])
        std = np.concatenate([np.expand_dims(std['total_cloud_cover'].values,0),  std['geopotential'].values,
                              std['relative_humidity'].values, std['temperature'].values,
                              std['u_component_of_wind'].values, std['v_component_of_wind'].values,
                              std['vertical_velocity'].values])
        mean.resize(mean.shape[0], 1, 1)
        std.resize(std.shape[0], 1, 1)
        for i in range(len(X)):
            X[i] = (X[i] - mean) / std
        return X

    def ToTensor(self, X, y, st=None):
        if isinstance(X, np.ndarray):
            X = torch.from_numpy(X).float()
        else:
            raise TypeError('X Data should be ndarray.')
        if isinstance(y, np.ndarray):
                y = torch.from_numpy(y).float()
        else:
            raise TypeError('y Data should be ndarray.')            
        if st is not None:
            if isinstance(st, np.ndarray):
                st = torch.from_numpy(st).float()
                st = st.unsqueeze(1)
            else:
                raise TypeError('st Data should be ndarray.')

        return X, y, st

    def load_data(self, start, end):
        tc_data = self.data['total_cloud_cover'].sel(time=slice(self.time_table[start], self.time_table[end]))

        geo_data = self.data['geopotential'].sel(time=slice(self.time_table[start], self.time_table[end]))

        r_data = self.data['relative_humidity'].sel(time=slice(self.time_table[start], self.time_table[end]))
        t_data = self.data['temperature'].sel(time=slice(self.time_table[start], self.time_table[end]))
        u_data = self.data['u_component_of_wind'].sel(time=slice(self.time_table[start], self.time_table[end]))
        v_data = self.data['v_component_of_wind'].sel(time=slice(self.time_table[start], self.time_table[end]))
        w_data = self.data['vertical_velocity'].sel(time=slice(self.time_table[start], self.time_table[end]))

        data = np.concatenate([np.expand_dims(tc_data, 1), geo_data, r_data, t_data, u_data, v_data, w_data],axis=1)

        return data

    def get_SunAngle(self, input_time, lat, lon):
        lat = lat.reshape(1, -1, 1).repeat(lon.shape[0], axis=2).repeat(input_time.shape[0], axis=0)
        lon = lon.reshape(1, 1, -1).repeat(lat.shape[1], axis=1).repeat(input_time.shape[0], axis=0)
        TimeZone = 8
        datetime_index = input_time + relativedelta(hours=TimeZone)

        year, day, hour, minute, second = [], [], [], [], []
        for i in datetime_index:
            year.append(i.timetuple().tm_year)
            day.append(i.timetuple().tm_yday)
            hour.append(i.timetuple().tm_hour)
            minute.append(i.timetuple().tm_min)
            second.append(i.timetuple().tm_sec)
        year, day, hour, minute, second = np.array(year), np.array(day), np.array(hour), np.array(minute), np.array(second)
        year = year.reshape(-1, 1, 1).repeat(lat.shape[1], axis=1).repeat(lat.shape[2], axis=2)
        day = day.reshape(-1, 1, 1).repeat(lat.shape[1], axis=1).repeat(lat.shape[2], axis=2)
        hour = hour.reshape(-1, 1, 1).repeat(lat.shape[1], axis=1).repeat(lat.shape[2], axis=2)
        minute = minute.reshape(-1, 1, 1).repeat(lat.shape[1], axis=1).repeat(lat.shape[2], axis=2)
        second = second.reshape(-1, 1, 1).repeat(lat.shape[1], axis=1).repeat(lat.shape[2], axis=2)

        N0 = 79.6764 + 0.2422 * (year - 1985) - ((year - 1985) / 4.0).astype(int)
        sitar = 2 * np.pi * (day - N0) / 365.2422
        ED1 = 0.3723 + 23.2567 * np.sin(sitar) + 0.1149 * np.sin(2 * sitar) - 0.1712 * np.sin(
            3 * sitar) - 0.758 * np.cos(sitar) + 0.3656 * np.cos(2 * sitar) + 0.0201 * np.cos(3 * sitar)
        ED = ED1 * np.pi / 180

        dLon = lon - TimeZone * 15.0
        Et = 0.0028 - 1.9857 * np.sin(sitar) + 9.9059 * np.sin(2 * sitar) - 7.0924 * np.cos(
            sitar) - 0.6882 * np.cos(2 * sitar)
        gtdt1 = hour + minute / 60.0 + second / 3600.0 + dLon / 15
        gtdt = gtdt1 + Et / 60.0
        dTimeAngle1 = 15.0 * (gtdt - 12)
        dTimeAngle = dTimeAngle1 * np.pi / 180
        latitudeArc = lat * np.pi / 180
        temp = np.sin(latitudeArc) * np.sin(ED) + np.cos(latitudeArc) * np.cos(ED) * np.cos(dTimeAngle)
        temp[temp > 1] = 1
        temp[temp < -1] = -1
        HeightAngleArc = np.arcsin(temp)
        HeightAngle = HeightAngleArc * 180 / np.pi
        return HeightAngle.astype(np.float32)

