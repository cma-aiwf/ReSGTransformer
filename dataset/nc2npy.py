import os
import xarray as xr
import numpy as np
import glob

# nc_files = glob.glob("/mnt/AI_ERA5/TsingHua_ERA5_0701/*.nc")
# nc_files = nc_files[:-1]
var_dict = ['GPH', 'SHU', 'TEM', 'WIU', 'WIV', 'SSP', '10U', '10V', 'T2M']
root = ''
label_root = ''

with open('dataset/file_list.txt', 'r') as file:
    nc_files = [line.strip() for line in file]


for file in nc_files:
    file_name = file.split('/')[-1].split('.')[0]
    dataset = xr.open_dataset(file)

    data_dict = {var: dataset[var].values for var in var_dict}
    time = dataset['time'].values
    dtime = dataset['dtime'].values
    lat = dataset['lat'].values
    lon = dataset['lon'].values

    output_dict = {
        'data': data_dict,
        'time': time,
        'dtime': dtime,
        'lat': lat,
        'lon': lon
    }

    np.save(os.path.join(root, file_name+'.npy'))
    print(f"{file_name+'.npy'} has been saved.")