from email.mime import image
import torch
import torch.nn as nn
import torchvision.transforms as transforms
import numpy as np
import cv2
import logging
import time
import datetime
from torchvision.models import mobilenet_v2

class Extractor(object):
    def __init__(self, model_path, use_cuda=True):
        self.net = mobilenet_v2(pretrained=False)
        checkpoint = torch.load(model_path)
        res = self.net.load_state_dict(checkpoint['state_dict'], strict=False)
     
        last_layer = 'classifier'
        setattr(self.net, last_layer, nn.Identity())
        
        self.net.eval().cuda()
        #print(self.net)
        self.size = (224, 224)
        self.mean = np.array([0.485, 0.456, 0.406],
                        dtype=np.float32)
        self.std = np.array([0.229, 0.224, 0.225],
                       dtype=np.float32)
        

    def _preprocess(self, im_crops):
        """
        TODO:
            1. to float with scale from 0 to 1
            2. resize to (64, 128) as Market1501 dataset did
            3. concatenate to a numpy array
            3. to torch Tensor
            4. normalize
        """
      
        img = cv2.resize(im_crops, (224, 224))
       
    
        img = (img /255. - self.mean) / self.std
        img = img.transpose(2, 0, 1).astype('float32')
        img = torch.from_numpy(img)
        return img


    def __call__(self, im_crops):
        im_batch = self._preprocess(im_crops)
        with torch.no_grad():
            im_batch = im_batch.cuda().reshape(1,3,224,224)
            #print(im_batch.shape)
            features = self.net(im_batch)
        return features

class ConineSimilarity(nn.Module):

    def forward(self, tensor_1,tensor_2):
        normalized_tensor_1=tensor_1/tensor_1.norm(dim=-1,keepdim=True)
        normalized_tensor_2=tensor_2/tensor_2.norm(dim=-1,keepdim=True)
        return (normalized_tensor_1*normalized_tensor_2).sum(dim=-1)

if __name__ == '__main__':
    #img = cv2.imread("./image/a.jpg")[:, :, ::-1]
    #print(img)
    con = ConineSimilarity()
    extr = Extractor("./data/C.pth.tar")

    img = cv2.imread("./image/新建文件夹/0001.jpg")[:, :, ::-1]
    feature1 = extr(img)
  
    img = cv2.imread("./image/新建文件夹/0002.jpg")[:, :, ::-1]
    feature2 = extr(img)
    cs1 = con(feature1,feature2)
    print(cs1.cpu().numpy()[0])
#    ###########################
    # img = cv2.imread("./image/d2.jpg")[:, :, ::-1]
    # feature3 = extr(img)
    # cs2 = con(feature3,feature1)
    # print(cs2)   

    # img = cv2.imread("./image/c3.jpg")[:, :, ::-1]
    # feature4 = extr(img)
    # cs2 = con(feature1,feature4)
    # print(cs2)        #[1]
    # cs2 = con(feature3,feature4)
    # print(cs2)   
# #     ############################
#     img = cv2.imread("./image/a1.jpg")[:, :, ::-1]
#     feature5 = extr(img)

#     img = cv2.imread("./image/a2.jpg")[:, :, ::-1]
#     feature6 = extr(img)
#     cs3 = con(feature5,feature6)
#     print(cs3)      #[0.9956]

#     print("neg......")
#     nc5 = con(feature1,feature5)
#     print(nc5)  #[0.6197]
#     nc3 = con(feature3,feature6)
#     print(nc3)  #[0.8650]
#     nc4 = con(feature3,feature1)
#     print(nc4)  #[0.6792]

    # Feature_lib ={}
    # id_value = []
    # curr_time = datetime.datetime.now().month
    # print(curr_time) #输出：2020-08-04 18:53:33.463004
    # Feature_lib['month'] =int(curr_time)

    # #print(Feature_lib)
    # id = '2033300'
    # id_value.append(feature1)
    # id_value.append(feature2)
    # id_value.append(feature3)
    # Feature_lib[id] = id_value
    # re =con(Feature_lib[id][0],Feature_lib[id][1])
    # print(re)
    # re =con(Feature_lib[id][0],Feature_lib[id][2])
    # print(re)
    # print(Feature_lib)

    # print('---------------------------')
    # id = '1110001'
    # feature1 = pca(feature1.numpy(),256)
    # print(feature1.shape)
    # id_value.append(feature1)

    # feature2= pca(feature2.numpy(),256)
    # id_value.append(feature2)

    # feature3 = pca(feature3.numpy(),256)
    # id_value.append(feature3)

    # Feature_lib[id] = id_value

    # re =con(Feature_lib[id][0],Feature_lib[id][1])
    # print(re)
    # re =con(Feature_lib[id][0],Feature_lib[id][2])
    # print(re)
    #print(type(curr_time)) #输出：<class 'datetime.datetime'>

    # time.sleep(10)

    # curr_time2 = datetime.datetime.now()

    # print(curr_time2-curr_time)#输出： 0:00:03.000171

    




