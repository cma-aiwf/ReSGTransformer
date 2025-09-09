import os
import xarray as xr
import numpy as np
import datetime
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import cartopy.crs as ccrs
import cartopy.feature as cfeature


# def file_path(directory):
#     file_paths = []
#     for root, dirs, files in os.walk(directory):
#         for file in files:
#             if file < '2022040101.nc' and file > '2022030100.nc':
#                 file_paths.append(os.path.join(root, file))
    
#     return file_paths


# obs_path = "/mnt/OBS/"
# file_paths = file_path(obs_path)

# for i in range(0 ,len(file_paths), 6):
#     file_list = file_paths[i : i+6]
#     datasets = [xr.open_dataset(fp) for fp in file_list]
#     data = sum([ds['tp'][0,0,0,0] for ds in datasets])
#     data = data.sel(lat=slice(20,40), lon=slice(110, 130))
#     print(file_list)
#     print(data.mean())

# file_path = "/mnt/AI_ERA5/TsingHua_ERA5_0701/2020010100.nc"
# ds = xr.open_dataset(file_path)
# ds = ds.reindex(lat=list(reversed(ds.lat)))
# lat = ds.lat
# lon = ds.lon

obs_path = "/mnt/OBS/2022/"
# file_list = [r'20220316\2022031619.nc', r'20220316\2022031620.nc', r'20220316\2022031621.nc', r'20220316\2022031622.nc', r'20220316\2022031623.nc', r'20220317\2022031700.nc']
# file_list = ['2022031701.nc', '2022031702.nc', '2022031703.nc', '2022031704.nc', '2022031705.nc', '2022031706.nc']
# file_list = ['2022031707.nc', '2022031708.nc', '2022031709.nc', '2022031710.nc', '2022031711.nc', '2022031712.nc']
# file_list = ['2022031713.nc', '2022031714.nc', '2022031715.nc', '2022031716.nc', '2022031717.nc', '2022031718.nc']
# file_list = ['20220324/2022032419.nc', '20220324/2022032420.nc', '20220324/2022032421.nc', '20220324/2022032422.nc', '20220324/2022032423.nc', '20220325/2022032500.nc']
# file_list = ['20220324/2022032401.nc', '20220324/2022032402.nc', '20220324/2022032403.nc', '20220324/2022032404.nc', '20220324/2022032405.nc', '20220324/2022032406.nc']
# file_list = ['20220324/2022032407.nc', '20220324/2022032408.nc', '20220324/2022032409.nc', '20220324/2022032410.nc', '20220324/2022032411.nc', '20220324/2022032412.nc']
file_list = ['20220324/2022032413.nc', '20220324/2022032414.nc', '20220324/2022032415.nc', '20220324/2022032416.nc', '20220324/2022032417.nc', '20220324/2022032418.nc']
datasets = [xr.open_dataset(os.path.join(obs_path, fp)) for fp in file_list]
data = sum([ds['tp'][0,0,0,0] for ds in datasets])
data = data.sel(lat=slice(0,60), lon=slice(70, 140))
lat = data.lat
lon = data.lon

# data = data.interp(lat=lat, lon=lon)


bounds = [0, 2, 4, 8, 13, 25, 50, 70, 100]
norm = mcolors.BoundaryNorm(bounds, ncolors=256)

print(data.max())
print(data.min())
data[0,0] = -5.55111512e-17
fig, ax = plt.subplots(subplot_kw={'projection': ccrs.PlateCarree()})
ax.set_extent([110, 130, 20, 40], crs=ccrs.PlateCarree())

contour = ax.contourf(lon, lat, data, levels=bounds, norm=norm, transform=ccrs.PlateCarree(), cmap='viridis')
# contour.set_clim(0, 100)

cbar = plt.colorbar(contour, ax=ax, boundaries=bounds, ticks=bounds, orientation='vertical', pad=0.15)
ax.coastlines()
ax.gridlines(draw_labels=True)
plt.savefig('2022032518.png', dpi=300, bbox_inches='tight')
plt.show()