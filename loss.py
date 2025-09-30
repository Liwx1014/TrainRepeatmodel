import torch
import torch.nn as nn
import torch.nn.functional as F

'''
1、度量损失函数，需要将特征向量归一化，用于计算图像之间的距离
2、focalLoss，用于计算类别
'''

class TripletLoss(nn.Module):
    '''
    Compute normal triplet loss or soft margin triplet loss given triplets
    '''
    def __init__(self, margin=0.2):
        super(TripletLoss, self).__init__()
        self.margin = margin
        self.Loss = nn.TripletMarginLoss(margin=margin, p=2)

    def forward(self, logit):
        logit = F.normalize(logit, p=2, dim=2)
        loss = self.Loss(logit[:, 0, :], logit[:, 1, :], logit[:, 2, :])
        return loss


class FocalLoss(nn.Module):
    def __init__(self, alpha=0.5, gamma=2, size_average=True, ignore_index=255):
        super(FocalLoss, self).__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.ignore_index = ignore_index
        self.size_average = size_average

    def forward(self, inputs, targets):
        ce_loss = F.cross_entropy(inputs, targets,
                                  reduction='none', ignore_index=self.ignore_index)
        pt = torch.exp(-ce_loss)
        focal_loss = self.alpha * (1-pt)**self.gamma * ce_loss
        if self.size_average:
            return focal_loss.mean()
        else:
            return focal_loss.sum()


class CLSLoss(nn.Module):
    def __init__(self):
        super().__init__()
        self.metic_loss = TripletLoss()
        self.focal_loss = FocalLoss()

    def forward(self, l_met_x, l_cls_x, t_cls_x):
        cls_loss = self.focal_loss(l_cls_x, t_cls_x)
        met_loss = self.metic_loss(l_met_x)
        loss = 1.0 * cls_loss + 1.0 * met_loss
        return loss, {'met_loss': met_loss, 'cls_loss': cls_loss}