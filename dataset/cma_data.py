import time
import torch
import torch.nn.functional as F
from torch.utils import data as data
from torchvision.transforms.functional import normalize
import xarray as xr

from dataset.data_util import paired_rra_paths_from_folder, met2tensor

import numpy as np


class DataGenerator(data.Dataset):
    def __init__(self, folder, input_time=6, pred_time=6):
        super(DataGenerator, self).__init__()

        mean = np.load('dataset/rra_surface_mean.npy')[[1, 4, 5, 3, 2]]
        std = np.load('dataset/rra_surface_std.npy')[[1, 4, 5, 3, 2]]
        mean_rra = np.load("dataset/rra_pressure_mean.npy")[[0,1,2,3,4]]
        std_rra = np.load("dataset/rra_pressure_std.npy")[[0,1,2,3,4]]
        self.mean = np.concatenate([mean, mean_rra.reshape(-1, 1, 1)], axis=0)
        self.std = np.concatenate([std, std_rra.reshape(-1, 1, 1)], axis=0)
        self.mean_rra = mean
        self.std_rra = std
    
        self.folder = folder

        self.paths = paired_rra_paths_from_folder([self.folder], ['input', 'out'], input_time, pred_time)

    def __getitem__(self, index):

        input_paths = self.paths[index]['input_paths']
        data_in = []
        hist_pre = []
        for input_path in input_paths:
            temp = np.load(input_path)
            data_in.append(temp[1:])
            hist_pre.append(temp[0])
        data_in = np.stack(data_in, axis=0) # T C H W
        hist_pre = np.stack(hist_pre, axis=0)

        out_paths = self.paths[index]['out_paths']
        data_out = []
        data_pre = []
        for out_path in out_paths:
            temp = np.load(out_path)
            data_out.append(temp[[1, 2, 3, 4, 5],:,:])
            data_pre.append(temp[0])
        data_out = np.stack(data_out, axis=0)
        data_pre = np.stack(data_pre, axis=0)

        data_in, hist_pre, data_out, data_pre = met2tensor([data_in, hist_pre, data_out, data_pre], float32=True)

        # normalize
        if self.mean is not None or self.std is not None:
            normalize(data_in, self.mean, self.std, inplace=True)
            normalize(data_out, self.mean_rra, self.std_rra, inplace=True)
        
        data_pre = torch.round(data_pre, decimals=1)
        hist_pre = torch.round(hist_pre, decimals=1)
        data_pre = torch.log(data_pre+1)
        hist_pre = torch.log(hist_pre+1)
        # data_pl = data_pl.view(data_pl.shape[0], -1, data_pl.shape[-2], data_pl.shape[-1])
        # return {'gt':data_in, 'hist_pre':hist_pre.unsqueeze(1), 'pre':data_pre, 'pre_path':out_paths}
        # return np.concatenate([data_gt, hist_pre.unsqueeze(1)], axis=1), data_pre
        # return data_gt.squeeze(), data_pre
        # return data_in.squeeze(), hist_pre, data_out.squeeze(), data_pre 
        # return np.concatenate([data_in, hist_pre.unsqueeze(1)], axis=1), data_pre
        return data_in, data_pre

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
    dataset_train = DataGenerator('/data2/jinqizhao/CMA-RRA/merge_npy/train_set', input_time=6, pred_time=6)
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