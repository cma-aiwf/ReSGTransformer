import os
import numpy as np
import torch
from os import path as osp
from torch.nn import functional as F
from datetime import datetime, timedelta


def paired_era5_rra_paths_from_folder(folders, keys, input_time, dt):
    """Generate paired paths from folders.

    Args:
        folders (list[str]): A list of folder path. The order of list should
            be [input_folder, gt_folder].
        keys (list[str]): A list of keys identifying folders. The order should
            be in consistent with folders, e.g., ['lq', 'gt'].
        filename_tmpl (str): Template for each filename. Note that the
            template excludes the file extension. Usually the filename_tmpl is
            for files in the input folder.

    Returns:
        list[str]: Returned path list.
    """
    assert len(folders) == 2, ('The len of folders should be 1 with [gt_folder,pl_folder]. '
                               f'But got {len(folders)}')
    assert len(keys) == 3, f'The len of keys should be 3 with [input_key, pl_key]. But got {len(keys)}'
    input_folder, gt_folder = folders
    input_key, pre_key, output_key = keys

    gt_paths = list(scandir(gt_folder, suffix='npy', recursive=True))
    gt_paths.sort()
    paths = []
    for gt_path in gt_paths[:-72][::3]:
        dtime, _ = osp.splitext(osp.basename(gt_path))
        dtime = dtime.split('-')[-1]
        basetime = datetime.strptime(dtime, "%Y%m%d%H")

        input_paths = []
        pre_paths = []
        output_paths = []
        for i in range(3, dt+1, 3):
            leadtime = basetime + timedelta(hours=input_time+i)
            plevel_name = f'pressure_{leadtime.hour:02d}00.npy'
            surface_name = f'surface_{leadtime.hour:02d}00.npy'
            leadtime = leadtime.strftime("%Y%m%d%H")
            input_paths.append([osp.join(input_folder, leadtime[:4], leadtime[:8], surface_name), osp.join(input_folder, leadtime[:4], leadtime[:8], plevel_name)])
        for i in range(3, dt+1, 3):
            leadtime = basetime + timedelta(hours=input_time+i)
            leadtime = leadtime.strftime("%Y%m%d%H")
            output_name = f'{leadtime}.npy'
            output_paths.append(osp.join(gt_folder, leadtime[:4], output_name))
        for i in range(3, input_time+dt+1, 3):
            temp = []
            for j in range(2,-1,-1):
                leadtime = basetime + timedelta(hours=i-j)
                leadtime = leadtime.strftime("%Y%m%d%H")
                pre_name = f'{leadtime}.npy'
                temp.append(osp.join(gt_folder, leadtime[:4], pre_name))
            pre_paths.append(temp)
        # for i in range(3, dt+1, 3):
        #     leadtime = basetime + timedelta(hours=+i)
        #     leadtime = leadtime.strftime("%Y%m%d%H")
        #     output_name = f'{leadtime}.npy'
        #     output_paths.append(osp.join(gt_folder, leadtime[:4], output_name))
        paths.append(dict([(f'{input_key}_paths', input_paths),  (f'{pre_key}_paths', pre_paths), (f'{output_key}_paths', output_paths)]))

    return paths


def paired_era5_paths_from_folder(folders, keys, input_time, dt):
    """Generate paired paths from folders.

    Args:
        folders (list[str]): A list of folder path. The order of list should
            be [input_folder, gt_folder].
        keys (list[str]): A list of keys identifying folders. The order should
            be in consistent with folders, e.g., ['lq', 'gt'].
        filename_tmpl (str): Template for each filename. Note that the
            template excludes the file extension. Usually the filename_tmpl is
            for files in the input folder.

    Returns:
        list[str]: Returned path list.
    """
    assert len(folders) == 2, ('The len of folders should be 1 with [gt_folder,pl_folder]. '
                               f'But got {len(folders)}')
    assert len(keys) == 2, f'The len of keys should be 3 with [input_key, pl_key]. But got {len(keys)}'
    input_folder, gt_folder = folders
    input_key, out_key = keys

    data_paths = list(scandir(gt_folder, suffix='npy', recursive=True))
    data_paths.sort()
    paths = []
    for data_path in data_paths[:-24]:
        # level_path = input_path.replace('surface', 'pressure')
        dtime, ext = osp.splitext(osp.basename(data_path))
        dtime = dtime.split('-')[-1]
        basetime = datetime.strptime(dtime, "%Y%m%d%H")
        ll = basetime + timedelta(hours=input_time)
       
        input_paths = []
        out_paths = []
        for i in range(dt):
            leadtime = basetime + timedelta(hours=i)
            leadtime = leadtime.strftime("%Y%m%d%H")
            input_name = f'ERA5_{leadtime}.nc'
            input_paths.append(osp.join(input_folder, input_name))
            out_name = f'{leadtime}.npy'
            out_paths.append(osp.join(gt_folder, leadtime[:4], out_name))
        # for i in range(dt):
        #     leadtime = basetime + timedelta(hours=input_time+i)
        #     leadtime = leadtime.strftime("%Y%m%d%H")
        #     out_name = f'{leadtime}.npy'
        #     out_paths.append(osp.join(gt_folder, leadtime[:4], out_name))

        paths.append(dict([(f'{input_key}_paths', input_paths), (f'{out_key}_paths', out_paths)]))

    return paths

def paired_rra_paths_from_folder(folders, keys, input_time, dt):
    """Generate paired paths from folders.

    Args:
        folders (list[str]): A list of folder path. The order of list should
            be [input_folder, gt_folder].
        keys (list[str]): A list of keys identifying folders. The order should
            be in consistent with folders, e.g., ['lq', 'gt'].
        filename_tmpl (str): Template for each filename. Note that the
            template excludes the file extension. Usually the filename_tmpl is
            for files in the input folder.

    Returns:
        list[str]: Returned path list.
    """
    assert len(folders) == 1, ('The len of folders should be 1 with [gt_folder,pl_folder]. '
                               f'But got {len(folders)}')
    assert len(keys) == 2, f'The len of keys should be 3 with [input_key, pl_key]. But got {len(keys)}'
    gt_folder = folders[0]
    input_key, out_key = keys

    data_paths = list(scandir(gt_folder, suffix='npy', recursive=True))
    data_paths.sort()
    paths = []
    for data_path in data_paths[:-72]:
        # level_path = input_path.replace('surface', 'pressure')
        dtime, ext = osp.splitext(osp.basename(data_path))
        dtime = dtime.split('-')[-1]
        basetime = datetime.strptime(dtime, "%Y%m%d%H")
        ll = basetime + timedelta(hours=input_time)
       
        input_paths = []
        out_paths = []
        for i in range(dt):
            leadtime = basetime + timedelta(hours=i)
            leadtime = leadtime.strftime("%Y%m%d%H")
            input_name = f'{leadtime}.npy'
            input_paths.append(osp.join(gt_folder, leadtime[:4], input_name))
        for i in range(dt):
            leadtime = basetime + timedelta(hours=input_time+i)
            leadtime = leadtime.strftime("%Y%m%d%H")
            out_name = f'{leadtime}.npy'
            out_paths.append(osp.join(gt_folder, leadtime[:4], out_name))

        paths.append(dict([(f'{input_key}_paths', input_paths), (f'{out_key}_paths', out_paths)]))

    return paths


def scandir(dir_path, suffix=None, recursive=False, full_path=False):
    """Scan a directory to find the interested files.

    Args:
        dir_path (str): Path of the directory.
        suffix (str | tuple(str), optional): File suffix that we are
            interested in. Default: None.
        recursive (bool, optional): If set to True, recursively scan the
            directory. Default: False.
        full_path (bool, optional): If set to True, include the dir_path.
            Default: False.

    Returns:
        A generator for all the interested files with relative paths.
    """

    if (suffix is not None) and not isinstance(suffix, (str, tuple)):
        raise TypeError('"suffix" must be a string or tuple of strings')

    root = dir_path

    def _scandir(dir_path, suffix, recursive):
        for entry in os.scandir(dir_path):
            if not entry.name.startswith('.') and entry.is_file():
                year = entry.name.split('-')[-1]
                # year = entry.path.split('/')[5]
                if year < '2023' and year > '2018':
                # if entry.name.startswith('surface') and year < '2023' and year > '2018':
                    if full_path:
                        return_path = entry.path
                    else:
                        return_path = osp.relpath(entry.path, root)

                    if suffix is None:
                        yield return_path
                    elif return_path.endswith(suffix):
                        yield return_path
            else:
                if recursive:
                    yield from _scandir(entry.path, suffix=suffix, recursive=recursive)
                else:
                    continue

    return _scandir(dir_path, suffix=suffix, recursive=recursive)

def met2tensor(met, float32=True):
    """Numpy array to tensor.

    Args:
        imgs (list[ndarray] | ndarray): Input images.
        bgr2rgb (bool): Whether to change bgr to rgb.
        float32 (bool): Whether to change to float32.

    Returns:
        list[tensor] | tensor: Tensor images. If returned results only have
            one element, just return tensor.
    """

    def _totensor(img, float32):
        img = torch.from_numpy(img)
        if float32:
            img = img.float()
        if len(img.shape) == 2:
            return img.unsqueeze(0)
        return img

    if isinstance(met, list):
        return [_totensor(m, float32) for m in met]
    else:
        return _totensor(met, float32)