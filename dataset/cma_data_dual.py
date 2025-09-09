import time
import torch
import torch.nn.functional as F
from torch.utils import data as data
from torchvision.transforms.functional import normalize

from dataset.data_util import paired_era5_rra_paths_from_folder, met2tensor, paired_rra_paths_from_folder

import numpy as np


class DataGenerator(data.Dataset):
    def __init__(self, gt_folder, pl_folder, pred_time=1):
        super(DataGenerator, self).__init__()

        mean = np.load('dataset/rra_surface_mean.npy')[[1, 4, 5, 3, 2]]
        std = np.load('dataset/rra_surface_std.npy')[[1, 4, 5, 3, 2]]
        mean_rra = np.load("dataset/rra_pressure_mean.npy")[[0,1,2,3,4]]
        std_rra = np.load("dataset/rra_pressure_std.npy")[[0,1,2,3,4]]
        self.sf_mean = mean
        self.sf_std = std
        self.mean = np.concatenate([mean[:-1], mean_rra.reshape(-1, 1, 1)], axis=0)
        self.std = np.concatenate([std[:-1], std_rra.reshape(-1, 1, 1)], axis=0)
        self.pred_time = pred_time

        self.gt_folder, self.pl_folder = gt_folder, pl_folder

        self.paths = paired_era5_rra_paths_from_folder([self.gt_folder, self.pl_folder], ['input', 'pre', 'gt'], pred_time, pred_time)
        # self.paths = paired_rra_paths_from_folder([self.gt_folder, self.pl_folder], ['input', 'out'], pred_time, pred_time)

    def __getitem__(self, index):
        ## rra
        ## [925, 850, 700, 500, 200]
        ## 'U component of wind', 'V component of wind', 'Temperature', 'Geopotential height', 'Specific humidity', 'Geometric vertical velocity'
        ##  Precipitation, Pressure reduced to MSL, u-component of wind, v-component of wind, Temperature, Specific humidity

        ## era5
        ## [1000, 925, 850, 700, 600, 500, 400, 300, 250, 200, 150, 100, 50]
        ##  'Geopotential height', 'Specific humidity', 'Temperature', 'U component of wind', 'V component of wind'
        # T2m, 10u, 10v, msl
        input_paths = self.paths[index]['input_paths']
        data_in = []
        for input_path in input_paths:
            surface = np.load(input_path[0])
            surface[0] /= 100
            plevel = np.load(input_path[1])[:,[1,2,3,5,9]]
            plevel = plevel[[3, 4, 2, 0, 1]]
            plevel[3] /= 10
            plevel = plevel.reshape(-1, plevel.shape[-2], plevel.shape[-1])
            data_in.append(np.concatenate([surface, plevel], axis=0))
        data_in = np.stack(data_in, axis=0) # T C H W
        
        pre_paths = self.paths[index]['pre_paths']
        hist_pre = []
        data_pre = []
        for pre_path in pre_paths[:self.pred_time//3]:
            for p in pre_path:
                pre = np.load(p)[0]
                hist_pre.append(pre)
                # pre += np.load(p)[0]
            # pre[pre<0.1] = 0.0
        for pre_path in pre_paths[self.pred_time//3:]:
            for p in pre_path:
                pre = np.load(p)[0]
                data_pre.append(pre)
            # pre[pre<0.1] = 0.0
            # data_pre.append(pre)
        hist_pre = np.stack(hist_pre, axis=0)
        data_pre = np.stack(data_pre, axis=0)

        gt_paths = self.paths[index]['gt_paths']
        data_out = []
        for gt_path in gt_paths:
            temp = np.load(gt_path)
            sf = temp[[1, 2, 3, 4, 5], :, :]
            data_out.append(sf)
        data_out = np.stack(data_out, axis=0)

        data_in, hist_pre, data_out, data_pre = met2tensor([data_in, hist_pre, data_out, data_pre], float32=True)

        # normalize
        if self.mean is not None or self.std is not None:
            normalize(data_in, self.mean, self.std, inplace=True)
            normalize(data_out, self.sf_mean, self.sf_std, inplace=True)
            # normalize(data_pl, self.mean_rra, self.std_rra, inplace=True)
        
        if torch.any(torch.isnan(data_in)) or torch.any(torch.isnan(data_in)) or torch.any(torch.isnan(hist_pre)) or torch.any(torch.isnan(data_pre)):
            print(input_paths[0][0])

        data_pre = torch.round(data_pre, decimals=1)
        data_pre = torch.log(data_pre+1)
        hist_pre = torch.log(hist_pre+1)
        # data_pre = torch.log(data_pre+1)
        # data_pl = data_pl.view(data_pl.shape[0], -1, data_pl.shape[-2], data_pl.shape[-1])
        # return {'gt':data_in, 'pre':data_pre, 'pre_path':pre_paths}
        # return np.concatenate([data_in, hist_pre.unsqueeze(1)], axis=1), data_pre
        return data_in.view(-1, data_in.shape[-2], data_in.shape[-1]), hist_pre, data_out.squeeze(), data_pre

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
    dataset_train = DataGenerator('/data2/jinqizhao/ERA5/test_set', '/data2/jinqizhao/CMA-RRA/merge_npy/test_set/', pred_time=3)
    dataloader_train = data.DataLoader(dataset_train, batch_size=2, shuffle=None, num_workers=2, drop_last=True)
    end = time.time()
    batch_time = AverageMeter()
    start_time = time.time()

    for i, (input, hist_pre, target, data_pre) in enumerate(dataloader_train):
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