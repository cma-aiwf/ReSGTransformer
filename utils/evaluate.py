import torch
import numpy as np
import pandas as pd

def calculate_csi(forecast, observed, thresholds=[0.1,2.5,5]):
    """Calculate CSI (Peak Signal-to-Noise Ratio).

    计算临界成功指数
    
    参数：
    forecast: 预测值的二维数
    observed: 观测值的二维数组
    threshold: 判断是否降水的阈值(默认0.1mm)
    
    返回：
    csi: 临界成功指数
    """
    assert forecast.shape == observed.shape, (f'Image shapes are different: {forecast.shape}, {observed.shape}.')
    csi_list = []

    for threshold in thresholds:
        csi_list.append(_csi(forecast, observed, threshold))
    
    return csi_list


def _csi(forecast, observed, threshold=0.1):
    binary_forecast = (forecast >= threshold).astype(int)
    binary_observed = (observed >= threshold).astype(int)
    
    # 计算混淆矩阵要素
    tp = np.sum((binary_forecast == 1) & (binary_observed == 1))  # 正确命中
    fp = np.sum((binary_forecast == 1) & (binary_observed == 0))  # 虚报
    fn = np.sum((binary_forecast == 0) & (binary_observed == 1))  # 漏报
    
    # 避免除以零的情况
    denominator = tp + fp + fn
    if denominator == 0:
        return 0.0  # 当没有事件发生时返回0
    
    return tp / denominator

def confusion_matrix(x, y, n, ignore_label=None, mask=None):
    if mask is None:
        mask = np.ones_like(x) == 1
    k = (x >= 0) & (y < n) & (x != ignore_label) & (mask.astype(np.bool_))
    return np.bincount(n * x[k].astype(int) + y[k], minlength=n ** 2).reshape(n, n)


def getScores(conf_matrix):
    if conf_matrix.sum() == 0:
        return 0, 0, 0
    with np.errstate(divide='ignore', invalid='ignore'):
        overall = np.diag(conf_matrix).sum() / np.float64(conf_matrix.sum())
        perclass = np.diag(conf_matrix) / conf_matrix.sum(1).astype(np.float64)
        IU = np.diag(conf_matrix) / (conf_matrix.sum(1) + conf_matrix.sum(0) \
            - np.diag(conf_matrix)).astype(np.float64)
    return overall * 100., np.nanmean(perclass) * 100., np.nanmean(IU) * 100.


def classify3h(r):
    if isinstance(r, torch.Tensor):
        r1 = r.numpy().copy()
    elif isinstance(r, np.ndarray):
        r1 = r.copy()
    r0 = np.zeros_like(r)
    r0[r1 <= 0.1] = 0
    r0[np.logical_and(r1 > 0.1, r1 <= 3)] = 1
    r0[np.logical_and(r1 > 3, r1 <= 10)] = 2
    r0[np.logical_and(r1 > 10, r1 <= 20)] = 3
    r0[np.logical_and(r1 > 20, r1 <= 9990)] = 4
    r0[r1 > 9990] = -1
    r0[np.isnan(r1)] = -1

    return r0.astype('int64')


def _fast_hist(label_pred, label_true, num_classes):
    mask = (label_pred >= 0) & (label_pred < num_classes)
    hist = torch.bincount(
        num_classes * label_true[mask].byte() + label_pred[mask],
        minlength=num_classes ** 2).reshape(num_classes, num_classes)
    return hist


def evaluate(gts, predictions, num_classes, name, rank=None):
    hist = torch.zeros((num_classes, num_classes))
    for lp, lt in zip(predictions, gts):
        hist += _fast_hist(lp.flatten(), lt.flatten(), num_classes)
    hist = hist.to(rank)
    torch.distributed.all_reduce(hist, op=torch.distributed.ReduceOp.SUM, async_op=False)
    # axis 0: gt, axis 1: prediction
    hist = hist.cpu().numpy()
    acc = np.diag(hist).sum() / hist.sum()
    # acc_cls = np.diag(hist) / hist.sum(axis=1)
    # acc_cls = np.nanmean(acc_cls)
    iou = np.diag(hist) / (hist.sum(axis=1) + hist.sum(axis=0) - np.diag(hist))
    mean_iou = np.nanmean(iou)
    # freq = hist.sum(axis=1) / hist.sum()
    # fwavacc = (freq[freq > 0] * iou[freq > 0]).sum()

    # save hist to csv
    if num_classes == 2:
        row_name = ['label_0', 'label_1', 'pred_sum', 'precision']
        col_name = ['pred_0', 'pred_1', 'label_sum', 'recall']
    else:
        row_name = ['label_0', 'label_1', 'label_2', 'label_3', 'label_4', 'pred_sum', 'precision']
        col_name = ['pred_0', 'pred_1', 'pred_2', 'pred_3', 'pred_4', 'label_sum', 'recall']
    out = np.row_stack([hist, hist.sum(axis=0)])
    out = np.column_stack([out, out.sum(axis=1)])
    recall = np.diag(out) / out[:, -1]
    recall[-1] = 0
    recall = np.append(recall, 0)
    precision = np.diag(out) / out[-1, :]
    precision[-1] = 0
    out = np.row_stack([out, precision])
    out = np.column_stack([out, recall])
    out = pd.DataFrame(index=row_name, columns=col_name, data=out)
    out.to_csv(name)

    return acc, mean_iou


def tocsv(hist, num_classes, name, rank=None):
    # save hist to csv
    if num_classes == 2:
        row_name = ['label_0', 'label_1', 'pred_sum', 'precision']
        col_name = ['pred_0', 'pred_1', 'label_sum', 'recall']
    else:
        row_name = ['label_0', 'label_1', 'label_2', 'label_3', 'label_4', 'label_5', 'label_6', 'pred_sum', 'precision']
        col_name = ['pred_0', 'pred_1', 'pred_2', 'pred_3', 'pred_4', 'pred_5', 'pred_6', 'label_sum', 'recall']
    out = np.row_stack([hist, hist.sum(axis=0)])
    out = np.column_stack([out, out.sum(axis=1)])
    recall = np.diag(out) / out[:, -1]
    recall[-1] = 0
    recall = np.append(recall, 0)
    precision = np.diag(out) / out[-1, :]
    precision[-1] = 0
    out = np.row_stack([out, precision])
    out = np.column_stack([out, recall])
    out = pd.DataFrame(index=row_name, columns=col_name, data=out)
    out.to_csv(name)
