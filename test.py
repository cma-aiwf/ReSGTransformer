import re
import torch
import numpy as np
import xarray as xr
from config.config_preformer import cfg
from dataset.ERA5_zarr import DataGenerator
from models.preformer import Preformer
import torch.utils.data as data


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


def create_iterative_predictions(model, dg, max_lead_time=5*24):
    state = dg.data[:dg.n_samples]
    preds = []
    for _ in range(max_lead_time // dg.lead_time):
        state = model.predict(state)
        p = state * dg.std.values + dg.mean.values
        preds.append(p)
    preds = np.array(preds)
    
    lead_time = np.arange(dg.lead_time, max_lead_time + dg.lead_time, dg.lead_time)
    das = []; lev_idx = 0
    for var, levels in dg.var_dict.items():
        if levels is None:
            das.append(xr.DataArray(
                preds[:, :, :, :, lev_idx],
                dims=['lead_time', 'time', 'lon', 'lat'],
                coords={'lead_time': lead_time, 'time': dg.init_time, 'lat': dg.ds.lat, 'lon': dg.ds.lon},
                name=var
            ))
            lev_idx += 1
        else:
            nlevs = len(levels)
            das.append(xr.DataArray(
                preds[:, :, :, :, lev_idx:lev_idx+nlevs],
                dims=['lead_time', 'time', 'lon', 'lat', 'level'],
                coords={'lead_time': lead_time, 'time': dg.init_time, 'lat': dg.ds.lat, 'lon': dg.ds.lon, 'level': levels},
                name=var
            ))
            lev_idx += nlevs
    return xr.merge(das)


if __name__ == '__main__':
    var_dict = {'r': [500, 850, 1000], 't': [500, 850, 1000], 'u': [500, 850, 1000], 'v': [500, 850, 1000]}
    lead_time = 48
    obs_path = "gs://weatherbench2/datasets/era5//1959-2023_01_10-6h-240x121_equiangular_with_poles_conservative.zarr"
    data = xr.open_zarr(obs_path)
    dataset_val = DataGenerator(var_dict, lead_time, shuffle=False, in_len=6, out_len=6,
                                size=(192, 256), mode='test', mission=cfg.MODEL.MISSION)
    
    model = Preformer(tuple([cfg.LAPS.IN_LEN, 79, 240, 121]), hid_S=128, hid_T=256, N_S=4, N_T=8, groups=4, num_classes=1)

    # load pretrained
    model_dict = model.state_dict()
    map_location = {'cuda:%d' % 0: 'cuda:%d' % 0}
    pretrained_dict = torch.load("path/to/model")
    pretrained_dict = pretrained_dict['models']
    model_dict.update(pretrained_dict)
    model.load_state_dict(model_dict)
    model = model.cuda()
    model.eval()

    preds = []
    time_ = []
    for i in range(len(dataset_val)):
        with torch.no_grad():
            input, target, z, t = dataset_val[i]

            input = input.cuda(non_blocking=True)
            z = [temp.cuda(non_blocking=True) for temp in z]
            z = torch.stack(z, 1)
            input = input.unsqueeze(0)
            z = z.unsqueeze(0)

            output = model(input, z)

            preds.append(output.mean(dim=2).cpu().detach().numpy()/1000)
            time_.append(t)

    prediction_timedelta = xr.DataArray([np.timedelta64(0, 'h'),np.timedelta64(6, 'h'),np.timedelta64(12, 'h'),np.timedelta64(18, 'h'),
                              np.timedelta64(24, 'h'),np.timedelta64(30, 'h'),np.timedelta64(36, 'h')],dims=['prediction_timedelta'],
                              coords={'prediction_timedelta':[np.timedelta64(0, 'h'),np.timedelta64(6, 'h'),np.timedelta64(12, 'h'),np.timedelta64(18, 'h'),
                              np.timedelta64(24, 'h'),np.timedelta64(30, 'h'),np.timedelta64(36, 'h')]})

    time_ = xr.DataArray(time_, dims=['time'], coords={'time':time_})
    das = []
    for i in range(len(preds)):
        preds[i] = np.concatenate([np.full((1,1,preds[i].shape[2],preds[i].shape[3]), np.nan), preds[i]], axis=1)
    das.append(xr.DataArray(
        np.concatenate(preds, axis=0),
        dims=['time', 'prediction_timedelta', 'longitude', 'latitude'],
        coords={'time': time_, 'prediction_timedelta': prediction_timedelta,  'longitude': data.longitude, 'latitude': data.latitude},
        name="total_precipitation_6hr"
    ))
    das = xr.merge(das)
    das.to_zarr("my_dataarray_40Y.zarr")



