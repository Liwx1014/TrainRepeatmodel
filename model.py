import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models.segmentation.deeplabv3 import ASPP

from resnet import ResNetEncoder
from mobilenet import MobileNetV2Encoder


class StrongNet(nn.Module):
    def __init__(self, backbone, num_class=2, in_channels=3, checkpoint_path=None):
        super().__init__()
        assert backbone in ["resnet50", "resnet101", "mobilenetv2"]
        if backbone in ['resnet50', 'resnet101']:
            self.backbone = ResNetEncoder(in_channels, variant=backbone)
            self.aspp = ASPP(2048, [3, 5, 7])
        else:
            self.backbone = MobileNetV2Encoder(in_channels)
            self.aspp = ASPP(320, [3, 5, 7])
        self.fc = nn.Linear(256, num_class)

        if checkpoint_path is not None:
            checkpoint = torch.load(checkpoint_path)
            res = self.backbone.load_state_dict(checkpoint, strict=False)
            print(res)

    def forward(self, x, isTrain=True):  # x: batch * num_imgs * channels * 224 * 224
        if isTrain:
            b, num, c, h, w = x.shape
            x = x.view(b * num, c, h, w)
            b = x.shape[0]
            group = b // 3
            x = self.backbone(x)
            x = self.aspp(x)   # 6 x 256 x 14 x 14
            x = F.adaptive_max_pool2d(x, 1)
            x = x.squeeze(-1).squeeze(-1)
            x, _ = x.sort(1, descending=True)
            x = x.view(group, 3, -1)   # 2 x 3 x 256
            cls_x = x[:, 0, :]
            cls_x = self.fc(cls_x)
            return x, cls_x
        else:
            x = self.backbone(x)
            x = self.aspp(x)
            x = F.adaptive_max_pool2d(x, 1)
            x = x.squeeze(-1).squeeze(-1)
            x, _ = x.sort(1, descending=True)
            x = self.fc(x)
            return x



if __name__ == '__main__':
    dummy_input = torch.randn(2, 3, 3, 224, 224)
    model = StrongNet('resnet50', in_channels=3)
    res = model(dummy_input)
    # print(res.shape)
    