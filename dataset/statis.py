import netCDF4 as nc
import numpy as np
from ts import DataGenerator
import matplotlib.pyplot as plt


dataset = DataGenerator(root="/mnt/AI_ERA5/TsingHua_ERA5_0701/", label_root="/mnt/OBS/", in_len=1, out_len=1, mode='test')

data = []
for i in range(len(dataset)-1):
    X, y = dataset[i]
    _, y_ = dataset[i+1]
    data.append(y.flatten()-y_.flatten())
    if i > 1000:
        break

data = np.concatenate(data)

n, bins, pathces = plt.hist(x=data, bins=100, color='#0504aa', alpha=0.7, rwidth=0.85)
plt.grid(axis='y', alpha=0.75)
plt.xlabel('Value')
plt.ylabel('Frequency')
plt.title('Histogram')
maxfreq = n.max()
plt.ylim(ymax=np.ceil(maxfreq /10)*10 if maxfreq %10 else maxfreq+10)
plt.show()
plt.savefig('test.png')

# plt.figure(figsize=(10, 6))
# plt.hist(data, bins=100, edgecolor='black')
# plt.grid(True)
# plt.savefig('test.png', dpi=300, bbox_inches='tight')
# plt.show()
