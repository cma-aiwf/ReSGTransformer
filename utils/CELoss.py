import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.autograd import Variable
import random
import numpy as np


class CELoss(nn.Module):
    def __init__(self, alpha=None, ignore_index=-100, size_average=True):
        super(CELoss, self).__init__()
        self.alpha = alpha
        if isinstance(alpha, (float, int)):
            self.alpha = torch.Tensor([alpha, 1-alpha]).cuda()
        if isinstance(alpha, list):
            self.alpha = torch.Tensor(alpha).cuda()
        if isinstance(alpha, np.ndarray):
            self.alpha = torch.Tensor(alpha)
        self.ignore_index = ignore_index

    def forward(self, input, target):
        logpt = F.log_softmax(input, dim=1)

        if self.alpha is not None and self.alpha.shape == logpt.shape:
            logpt *= self.alpha
            return F.nll_loss(logpt, target, ignore_index=self.ignore_index)
        else:
            return F.nll_loss(logpt, target, weight=self.alpha, ignore_index=self.ignore_index)


if __name__ == '__main__':
    x = torch.rand(2, 3, 4, 4) * random.randint(1, 10)
    l = torch.tensor(np.random.randint(0, 4, size=32)).long().reshape([2, 4, 4])
    alpha = torch.rand(2, 3, 4, 4) * random.randint(0, 1)

    output0 = nn.CrossEntropyLoss(ignore_index=3)(x, l)
    # output0 = FocalLoss(gamma=2)(x,l)
    output1 = CELoss(alpha=alpha, ignore_index=3)(x, l)
    print(output0)
    print(output1)