import netCDF4 as nc
import xarray as xr
import numpy as np
import glob

nc_files = glob.glob('/mnt/AI_ERA5/TsingHua_ERA5_0610/*.nc')

var_dict = ['GPH', 'SHU', 'TEM', 'WIU', 'WIV', 'SSP', '10U', '10V', 'T2M']
variables = {f'{var}':[] for var in var_dict}

for file in nc_files:
    dataset = nc.Dataset(file, 'r')
    for var in var_dict:
        var_data = dataset.variables[var][0,0,0,:,:,:]
        variables[f'{var}'].append(var_data)
    dataset.close()
    print(file)

result = {}
for var in variables:
    print(var)
    data = np.stack(variables[var], axis=1)
    mean = np.nanmean(data, axis=(1,2,3))
    std = np.nanstd(data, axis=(1,2,3))
    result[var] = {'mean': mean, 'std':std}

output_file = 'dataset/ts_era5/out_statistics.npy'
np.save(output_file, result)