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
from dataset.cma_data import DataGenerator
from tqdm import tqdm
from utils.evaluate import evaluate, confusion_matrix, getScores, tocsv, calculate_csi
from models.preformer import Preformer
from img_util import tensor2met, metwrite
from torch.utils.data.distributed import DistributedSampler


def main():
    setup_seed(20)
    dataset_val = DataGenerator('/data2/jinqizhao/CMA-RRA/merge_npy/test_set/', input_time=6, pred_time=72)
    # val_sampler = DistributedSampler(dataset_val)
    val_sampler = torch.utils.data.SequentialSampler(dataset_val)
    dataloader_val = data.DataLoader(dataset_val, batch_size=1, num_workers=4, sampler=val_sampler) 

    # dataloader_test = data.DataLoader(dataset_val, batch_size=1, num_workers=4, shuffle=True) 
    model = Preformer(tuple([cfg.ERA5.OUT_LEN, 31, 256, 256]), hid_S=64, hid_T=128, N_S=4, N_T=24).cuda()

    model_dict = model.state_dict()
    map_location = {'cuda:%d' % 0: 'cuda:%d' % 0}
    pretrained_dict = torch.load("experiments/preformer_31var_6in_6out_b16_rra_prelog_0.0001/model_best.pth.tar", weights_only=False, map_location=map_location)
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
    
    conf_list = validate(dataloader_val, model, lats, lons)
    print('SequentialSampler-----------------------------------------------------------------------------------------')
    print(f'[csi: %.5f] [csi: %.5f] [csi: %.5f]' % (conf_list[0], conf_list[1], conf_list[2]))
    print('-----------------------------------------------------------------------------------------')

    # conf_list = validate(dataloader_test, model, lats, lons)
    # print('shuffle-----------------------------------------------------------------------------------------')
    # for i in range(cfg.ERA5.OUT_LEN):
    #     print(f'[csi: %.5f] [csi: %.5f] [csi: %.5f]' % (conf_list[i][0], conf_list[i][1], conf_list[i][2]))
    # print('-----------------------------------------------------------------------------------------')

def validate(dataset_val, model, lats, lons):
    batch_time = AverageMeter()
    conf_list = {}
    for m in range(72):
        conf_list[m] = [AverageMeter() for _ in range(3)]
    all_csi = {t: [] for t in range(72)}

    model.eval()
    end = time.time()
    total_steps = 12
    pre_all = []
    data_pre_all = []
    for data in tqdm(dataset_val):
        with torch.no_grad():
            input = data['gt'].cuda(non_blocking=True)
            hist = data['hist_pre'].cuda(non_blocking=True)
            target = data['pre'].cuda(non_blocking=True)
            paths = data['pre_path']
            basetime = os.path.splitext(os.path.basename(paths[0][0]))[0]
            print(basetime)

            all_outputs = []
            all_targets = []
            current_input = input[:,:6].clone()
            current_hist = hist[:,:6].clone()
            current_target = target[:,:6].clone()
            for step in range(total_steps):
                output = model(torch.cat([current_input, current_hist], dim=2))
                # output = model(current_hist)
                temp = output.detach().cpu()
                # temp[temp<0.1] = 0.0
                out = torch.exp(temp) - 1
                out[out<0]=0.
                all_outputs.append(out)
                all_targets.append(torch.exp(current_target) - 1)

                if step < total_steps - 1:
                    current_input = input[:, (step+1)*6:(step+2)*6]
                    current_target = target[:, (step+1)*6:(step+2)*6]
                    output[output<0]=0.
                    current_hist = output.unsqueeze(2)

        for j in range(len(all_outputs)):
            pre_img = tensor2met(all_targets[j].cpu())
            for i in range(len(pre_img)):
                img_name = os.path.splitext(os.path.basename(paths[6*j+i][0]))[0]
                save_img_path = os.path.join('vis/preformer_6in_6out_72hour_gt/', basetime, f'{img_name}_Pre.png')
                if os.path.exists(save_img_path):
                    continue
                metwrite(pre_img[i], save_img_path, lats, lons)

        batch_time.update(time.time() - end)
        end = time.time()

        full_pred = torch.cat(all_outputs, dim=1)
        full_target = torch.cat(all_targets, dim=1)
        pre_all.append(full_pred)
        data_pre_all.append(full_target)

    data_pre_all = torch.cat(data_pre_all,dim=0)
    pre_all = torch.cat(pre_all, dim=0)
    csi = calculate_csi(data_pre_all.cpu().numpy().reshape(1, -1), pre_all.cpu().numpy().reshape(1, -1))
        
    return np.array(csi)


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
