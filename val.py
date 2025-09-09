import os
import time
import pygrib
import torch
import torch.nn as nn
import torch.utils.data as data
from torch.nn import functional as f
import numpy as np
import random
from collections import OrderedDict
from config.config_preformer import cfg
# from dataset.cma_data import DataGenerator
from dataset.cma_data_dual import DataGenerator
from tqdm import tqdm
from utils.evaluate import evaluate, confusion_matrix, getScores, tocsv, calculate_csi
# from models.preformer import Preformer
from img_util import tensor2met, metwrite
from torch.utils.data.distributed import DistributedSampler
from models.unet import DualStreamUNet


def main():
    setup_seed(20)
    dataset_val = DataGenerator('/data2/jinqizhao/ERA5/test_set', '/data2/jinqizhao/CMA-RRA/merge_npy/test_set/', pred_time=3)
    # val_sampler = DistributedSampler(dataset_val)
    val_sampler = torch.utils.data.SequentialSampler(dataset_val)
    dataloader_val = data.DataLoader(dataset_val, batch_size=16, num_workers=4, sampler=val_sampler) 

    # dataloader_test = data.DataLoader(dataset_val, batch_size=1, num_workers=4, shuffle=True) 
    # model = Preformer(tuple([6, 31, 256, 256]), hid_S=64, hid_T=128, N_S=4, N_T=24).cuda()
    model = DualStreamUNet(in_channels_met=29, in_channels_pre=3, out_channels_met=5, out_channels_pre=3, block_out_channels=(32, 64, 128, 256), num_attention_heads=4, cross_attention_dim=256).cuda()
    
    model_dict = model.state_dict()
    map_location = {'cuda:%d' % 0: 'cuda:%d' % 0}
    pretrained_dict = torch.load("experiments/dual_model_29var_pre_round_pre_log/model_best.pth.tar", weights_only=False, map_location=map_location)
    pretrained_dict = pretrained_dict['models']
    new_state_dict = OrderedDict()
    for k, v in pretrained_dict.items():
        name = k[7:] if k.startswith('module.') else k
        new_state_dict[name] = v
    model_dict.update(new_state_dict)
    model.load_state_dict(model_dict)

    path = '/data/jinqizhao/CMA-RRA/surface/20180101/Z_NAFP_C_BABJ_20180101000000_P_CEMC-CMA-RRA-HOUR-SL-ANA.grb2'
    grbs = pygrib.open(path)
    grb = grbs.select(name='Pressure reduced to MSL')[0]
    value = grb.data(lat1=35.32,lat2=43,lon1=112.32,lon2=120)
    lats, lons = value[1], value[2]
    
    rmse_list = validate(dataloader_val, model, lats, lons)

    for j in range(cfg.ERA5.SF):
        print(f'[rmse: %.5f]' % (rmse_list[j]))

def validate(dataset_val, model, lats, lons):
    mean_rra = np.load("dataset/rra_surface_mean.npy")[[1, 4, 5, 3, 2]]
    std_rra = np.load("dataset/rra_surface_std.npy")[[1, 4, 5, 3, 2]]
    mean_rra = torch.tensor(mean_rra)
    std_rra = torch.tensor(std_rra)
    batch_time = AverageMeter()

    rmse_dict = {}
    for m in range(cfg.ERA5.SF):
        rmse_dict[m] = AverageMeter()

    model.eval()
    end = time.time()
    for input, hist_pre, target, data_pre in tqdm(dataset_val):
        with torch.no_grad():
            input = input.cuda(non_blocking=True)
            hist_pre = hist_pre.cuda(non_blocking=True)
            target = target.cuda(non_blocking=True)
            data_pre = data_pre.cuda(non_blocking=True)

            output, pre = model(input, hist_pre)
            
        output = output.cpu().mul_(std_rra).add_(mean_rra)
        target = target.cpu().mul_(std_rra).add_(mean_rra)

        for m in range(cfg.ERA5.SF):
            rmse_dict[m].update(np.mean(np.sqrt(np.mean(np.mean((output[:, m].detach().numpy()-target[:,m].detach().numpy())**2,axis=-1),axis=-1))),cfg.GLOBAL.BATCH_SZIE)

    rmse_list = []
    for t in range(cfg.ERA5.SF):
        rmse_list.append(rmse_dict[t].avg)

    return rmse_list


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

def setup_seed(seed):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.backends.cudnn.deterministic = True

if __name__ == '__main__':
    # torch.manual_seed(0)
    # torch.cuda.manual_seed_all(0)
    # np.random.seed(0)
    # random.seed(0)
    # torch.backends.cudnn.deterministic = True
    main()
