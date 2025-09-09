import os
import time
import torch
import shutil
import logging
import numpy as np
from config.config_preformer import cfg
import torch.utils.data as data
# from dataset.radar_era5 import DataGenerator
from dataset.cma_data_dual import DataGenerator
from models.preformer import Preformer
from models.unet import DualStreamUNet
from torch.utils.data.distributed import DistributedSampler
import torch.distributed as dist
import torch.multiprocessing as mp
import torch.nn.functional as F
from tqdm import tqdm
import random
import datetime
from utils.evaluate import calculate_csi
import pygrib
from img_util import tensor2met, metwrite

best_record = {'epoch': 0, 'miou': 0.0, 'mse':10000.0, 'csi': -1}
# os.environ['CUDA_VISIBLE_DEVICES'] = '0'
path = '/data/jinqizhao/CMA-RRA/surface/20180101/Z_NAFP_C_BABJ_20180101000000_P_CEMC-CMA-RRA-HOUR-SL-ANA.grb2'
grbs = pygrib.open(path)
grb = grbs.select(name='Pressure reduced to MSL')[0]
value = grb.data(lat1=35.32,lat2=43,lon1=112.32,lon2=120)
lats, lons = value[1], value[2]

def L1_penalty(var):
    return torch.abs(var).sum()


def main(rank, world_size):
    print(f"Running basic DDP example on rank{rank}")
    setup(rank, world_size)
    setup_seed(20)

    if rank == 0:
        if not os.path.exists(cfg.GLOBAL.MODEL_SAVE_DIR):
            os.makedirs(cfg.GLOBAL.MODEL_SAVE_DIR)
        if not os.path.exists(os.path.join(cfg.GLOBAL.MODEL_SAVE_DIR, 'result')):
            os.makedirs(os.path.join(cfg.GLOBAL.MODEL_SAVE_DIR, 'result'))

        shutil.copyfile('config/config_preformer.py', os.path.join(cfg.GLOBAL.MODEL_SAVE_DIR, 'config.py'))

        logger = logging.getLogger()
        logger.setLevel(logging.INFO)
        formatter = logging.Formatter("%(asctime)s - %(filename)s[line:%(lineno)d] - %(levelname)s: %(message)s")
        curr_time = datetime.datetime.now()
        timestamp = datetime.datetime.strftime(curr_time, '%Y-%m-%d %H:%M:%S')
        fh = logging.FileHandler(os.path.join(cfg.GLOBAL.MODEL_SAVE_DIR, timestamp+' record.log'), mode='w')
        fh.setLevel(logging.INFO)
        fh.setFormatter(formatter)
        logger.addHandler(fh)

        console = logging.StreamHandler()
        console.setLevel(logging.INFO)
        console.setFormatter(formatter)
        logger.addHandler(console)
    else:
        logger = None

    # dataset_train = DataGenerator(path='/data/xxh/danet/', mode='train')
    dataset_train = DataGenerator('/data2/jinqizhao/ERA5/train_set', '/data2/jinqizhao/CMA-RRA/merge_npy/train_set/', pred_time=3)
    # dataset_train = DataGenerator('/data2/jinqizhao/CMA-RRA/merge_npy/train_set/', pred_time=1)
    train_sampler = DistributedSampler(dataset_train)
    dataloader_train = data.DataLoader(dataset_train, batch_size=cfg.GLOBAL.BATCH_SZIE, num_workers=4, drop_last=True, sampler=train_sampler)
    # dataloader_train = data.DataLoader(dataset_train, batch_size=cfg.GLOBAL.BATCH_SZIE, num_workers=2, pin_memory=True, drop_last=True, prefetch_factor=2, persistent_workers=True, sampler=train_sampler, )

    # dataset_val = DataGenerator(path='/data/xxh/danet/', mode='val')
    dataset_val = DataGenerator('/data2/jinqizhao/ERA5/test_set', '/data2/jinqizhao/CMA-RRA/merge_npy/test_set/', pred_time=3)
    # dataset_val = DataGenerator('/data2/jinqizhao/CMA-RRA/merge_npy/test_set/', pred_time=1)
    val_sampler = DistributedSampler(dataset_val)
    dataloader_val = data.DataLoader(dataset_val, batch_size=4, num_workers=4, drop_last=True, sampler=val_sampler)
    # dataloader_val = data.DataLoader(dataset_val, batch_size=cfg.GLOBAL.BATCH_SZIE, shuffle=None, num_workers=2, pin_memory=True, drop_last=True, prefetch_factor=2, persistent_workers=True, sampler=val_sampler)

    start_epoch = 0
    model = DualStreamUNet(
        in_channels_met=30,      # 模态A的输入通道数 (如MRI)
        in_channels_pre=1,      # 模态B的输入通道数 (如CT)
        out_channels_met=5,     # 模态A的输出通道数
        out_channels_pre=1,     # 模态B的输出通道数
        block_out_channels=(32, 64, 128, 256),  # 通道数配置
        num_attention_heads=4,
        cross_attention_dim=256
    ).to(rank)
    # if rank == 0:
    #     checkpoint = torch.load("experiments/30var_6in_6out_b16_0.001/1checkpoint.pth.tar", weights_only=False, map_location="cpu")
    #     state_dict = checkpoint['models']        
    #     model.load_state_dict(state_dict)
    #     print(f"Rank {rank}: 预训练权重加载成功")
    # model = torch.nn.SyncBatchNorm.convert_sync_batchnorm(model).to(rank)
    model = torch.nn.parallel.DistributedDataParallel(model, device_ids=[rank], output_device=rank)

    criterion = torch.nn.MSELoss()
    optimizer = torch.optim.AdamW(filter(lambda p: p.requires_grad, model.parameters()), weight_decay=0.01, lr=cfg.GLOBAL.LR)

    scheduler = torch.optim.lr_scheduler.ExponentialLR(optimizer, gamma=0.9, last_epoch=-1)

    print('Number of models parameters: {}'.format(
        sum([p.data.nelement() for p in model.parameters()])
    ))

    for epoch in range(start_epoch, cfg.GLOBAL.EPOCHS):
        train_sampler.set_epoch(epoch)
        val_sampler.set_epoch(epoch)

        if rank == 0:
            for params in optimizer.param_groups:
                print(params['lr'])
                logger.info(f'lr:%f' % params['lr'])
        # train for one epoch
        train(dataloader_train, model, optimizer, epoch, criterion, rank, logger)

        conf_list, rmse_list = validate(dataloader_val, model)

        if rank == 0:
            is_best = False
            if conf_list.mean() > best_record['csi']:
                is_best = True
                best_record['epoch'] = epoch
                best_record['csi'] = conf_list.mean()
            save_checkpoint({
                    'epoch': epoch,
                    'lr': params['lr'],
                    'csi': conf_list.mean(),
                    'models': model.state_dict(),
            }, is_best)

            logger.info('-----------------------------------------------------------------------------------------')
            logger.info(f'[epoch: %d], [csi: %.5f] [csi: %.5f] [csi: %.5f]' % (epoch, conf_list[0], conf_list[1], conf_list[2]))
            for j in range(cfg.ERA5.SF):
                logger.info(f'[epoch: %d], [rmse: %.5f]' % (epoch, rmse_list[j]))
            logger.info('best record: [epoch: {epoch}], [csi: {csi:.5f}]'.format(**best_record))
            logger.info('-----------------------------------------------------------------------------------------')

        scheduler.step()
        
    cleanup()


def train(dataloader_train, model, optimizer, epoch, criterion, rank, logger=None, print_freq=20):
    losses = AverageMeter()
    pre_losses = AverageMeter()
    batch_time = AverageMeter()
    model.train()
    end = time.time()

    for i, (input, hist_pre, target, data_pre) in enumerate(dataloader_train):
        input = input.to(rank, non_blocking=True)
        hist_pre = hist_pre.to(rank, non_blocking=True)
        target = target.to(rank, non_blocking=True)
        data_pre = data_pre.to(rank, non_blocking=True)

        # compute output
        optimizer.zero_grad()
        output, pre = model(input, hist_pre)
        
        met_loss = 0
        for j in range(target.shape[1]):
            met_loss += criterion(output[:, j], target[:, j])
        pre_loss = 0
        for j in range(data_pre.shape[1]):
            pre_loss += criterion(pre[:, j], data_pre[:, j])
        loss = met_loss + pre_loss

        # record loss
        losses.update(met_loss.data, input.size(0))
        pre_losses.update(pre_loss.data, input.size(0))

        # compute gradient and do SGD step
        loss.backward()
        optimizer.step()

        # measure eERA5ed time
        batch_time.update(time.time() - end)
        end = time.time()

        if i % print_freq == 0 and logger is not None:
            logger.info('Epoch: [{0}][{1}/{2}]\t'
                  'Time {batch_time.val:.3f} ({batch_time.avg:.3f})\t'
                  'Loss {loss.val:.4f} ({loss.avg:.4f})\t PreLoss {pre_loss.val:.4f} ({pre_loss.avg:.4f})'.format(
                epoch, i, len(dataloader_train), batch_time=batch_time, loss=losses, pre_loss=pre_losses))
        

def validate(dataloader_val, model):
    batch_time = AverageMeter()
    # mse_list = [AverageMeter() for i in range(cfg.ERA5.OUT_LEN)]
    rmse_dict = {}
    for m in range(cfg.ERA5.SF):
        rmse_dict[m] = AverageMeter()

    all_csi = {t: [] for t in range(3)}
    model.eval()
    end = time.time()
    pre_all = []
    data_pre_all = []
    for input, hist_pre, target, data_pre in tqdm(dataloader_val):
        with torch.no_grad():
            input = input.cuda(non_blocking=True)
            hist_pre = hist_pre.cuda(non_blocking=True)
            target = target.cuda(non_blocking=True)
            data_pre = data_pre.cuda(non_blocking=True)
            # paths = data['pre_path']

            output, pre = model(input, hist_pre)
        
        batch_time.update(time.time() - end)
        end = time.time()

        pre = torch.exp(pre) - 1
        data_pre = torch.exp(data_pre) - 1
        pre_all.append(pre)
        data_pre_all.append(data_pre)

        # for s in range(input.size(0)):  # 遍历批次中的每个样本
        #     for t in range(3):
        #         sample_csi = calculate_csi(
        #             pre[s,t].cpu().numpy().reshape(1, -1),  # 单个样本
        #             data_pre[s,t].cpu().numpy().reshape(1, -1)
        #         )
        #         all_csi[t].append(sample_csi)
        
        for m in range(cfg.ERA5.SF):
            rmse_dict[m].update(np.mean(np.sqrt(np.mean(np.mean((output[:, m].cpu().detach().numpy()-target[:,m].cpu().detach().numpy())**2,axis=-1),axis=-1))),cfg.GLOBAL.BATCH_SZIE)
    
    data_pre_all = torch.cat(data_pre_all,dim=0)
    pre_all = torch.cat(pre_all, dim=0)
    csi = calculate_csi(data_pre_all.cpu().numpy().reshape(1, -1), pre_all.cpu().numpy().reshape(1, -1))

        # tem_arr = np.array(tem_arr)
        # if tem_arr.mean() > best_pred.mean():
        #     best_pred = tem_arr
        #     best_path = paths

        # output = output.detach().cpu()
        # output[output<0] = 0.0
        # for j in range(output.shape[0]):
        #     pre_img = tensor2met(output[j])
        #     for i in range(len(pre_img)):
        #         img_name = os.path.splitext(os.path.basename(paths[i][j]))[0]
        #         save_img_path = os.path.join('vis/30var_6in_6out_multigpu/', f'{img_name}_Pre.png')
        #         metwrite(pre_img[i], save_img_path, lats, lons)
                
        # for i in range(cfg.ERA5.OUT_LEN):
        #     mse_list[i].update(np.mean(np.sqrt(np.mean(np.mean((output[:, i].cpu().detach().numpy()-target[:,i].cpu().detach().numpy())**2,axis=2),axis=2))),cfg.GLOBAL.BATCH_SZIE)

        # for i in range(cfg.ERA5.OUT_LEN):
        #     temp = calculate_csi(output[:,i].cpu().detach().numpy(), target[:,i].cpu().detach().numpy())
        #     conf_list[m] = [conf_list[m][i]+temp[i] for i in range(len(temp))]

        # temp = calculate_csi(output.cpu().detach().numpy(), target.cpu().detach().numpy())
        # del output, target
        # for i in range(len(conf_list)):
        #     conf_list[i].update(temp[i], n=input.size(0))
    
    # for i in range(cfg.ERA5.OUT_LEN):
    #     conf_list[m] = [conf_list[m][i]/num_iter for i in range(len(conf_list[m]))]
    # csi_list = []
    # for i in range(cfg.ERA5.OUT_LEN):
    #     csi_list.append([conf_list[i][j].avg for j in range(len(conf_list[i]))])
    
    # csi_list = []
    # for t in range(3):
    #     timestep_csi = np.mean(all_csi[t], axis=0)  # 该时次所有样本平均
    #     csi_list.append(timestep_csi)
    rmse_list = []
    for t in range(cfg.ERA5.SF):
        rmse_list.append(rmse_dict[t].avg)

    return np.array(csi), rmse_list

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

def save_checkpoint(model, is_best=False, name=cfg.GLOBAL.MODEL_SAVE_DIR, filename='checkpoint.pth.tar'):
    """Saves checkpoint to disk"""
    directory = "%s/" % (name)
    if not os.path.exists(directory):
        os.makedirs(directory)
    filename = directory + str(model['epoch']) + filename
    torch.save(model, filename)
    if is_best:
        shutil.copyfile(filename, '%s/' % name + 'model_best.pth.tar')


def setup(rank, world_size):
    os.environ['MASTER_ADDR'] = 'localhost'
    os.environ['MASTER_PORT'] = '12358'

    dist.init_process_group('nccl', rank=rank, world_size=world_size)
    torch.cuda.set_device(rank)


def setup_seed(seed):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.backends.cudnn.deterministic = True

def cleanup():
    dist.destroy_process_group()


def run_fn(fn, world_size):
    mp.spawn(fn, args=(world_size, ), nprocs=world_size, join=True)


if __name__ == '__main__':
    n_gpus = torch.cuda.device_count()
    print(f"You have {n_gpus} GPUs.")
    run_fn(main, n_gpus)

