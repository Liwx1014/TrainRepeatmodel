import os
import cv2
import numpy as np
import torch
import torch.nn.functional as F
import torch.nn as nn
from torchvision.models import mobilenet_v2
model_path ='C.pth.tar'
net = mobilenet_v2(pretrained=False)
checkpoint = torch.load(model_path)
res = net.load_state_dict(checkpoint['state_dict'], strict=False)
last_layer = 'classifier'
setattr(net, last_layer, nn.Identity())
net.eval().cuda()
x = torch.randn(1,3,224,224, device='cuda')
input_names = ['actual_input']
output_names = ['output']

torch.onnx.export(net, x, 'C.onnx', verbose=True, input_names=input_names,
                  output_names=output_names,opset_version=11
                  )
