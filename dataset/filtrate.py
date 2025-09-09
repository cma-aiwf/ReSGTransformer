import os
import glob
import torch
import xarray as xr
import torch.nn.functional as F
from scipy.ndimage import uniform_filter
from datetime import datetime, timedelta


def crop_max(data, size=(256, 256)):
    pass
    

if __name__ == '__main__':
    with open("dataset/tp2tp12.txt", 'r') as file:
        nc_files = [line.strip() for line in file]
    


