import torch
import torch.nn.functional as F
import os
import glob
import numpy as np
import tqdm
import cv2
import shutil

from model import StrongNet


vis_out = 'vis_out'
os.makedirs(vis_out, exist_ok=True)
os.makedirs(os.path.join(vis_out, 'fire'), exist_ok=True)
os.makedirs(os.path.join(vis_out, 'no_fire'), exist_ok=True)

# Load model
num_class = 2
arch = 'resnet50'
MODEL_PATH = 'data'
net = StrongNet(backbone=arch, num_class=num_class)
checkpoint = torch.load(os.path.join(MODEL_PATH, '{}_best.pth.tar'.format(arch)))
net.load_state_dict(checkpoint['state_dict'])
net = net.cuda()
net.eval()

class Model():
    def __init__(self):
        self.mean = np.array([0.485, 0.456, 0.406],
                        dtype=np.float32).reshape(1, 1, 3)
        self.std = np.array([0.229, 0.224, 0.225],
                       dtype=np.float32).reshape(1, 1, 3)
        self.shape = 224


    def predict_test(self, datas):
        with torch.no_grad():
            for data_info in tqdm.tqdm(datas):
                img_path = data_info['img_path']
                label = data_info['label']
                img = cv2.imread(img_path)[:, :, ::-1]
                img = cv2.resize(img, (self.shape, self.shape))
                img = (img.astype(np.float32) / 255.)
                img = (img - self.mean) / self.std
                img = img.transpose(2, 0, 1)
                img = torch.from_numpy(img).unsqueeze(0).float().cuda()
                logits = net(img, isTrain=False)
                h_x = F.softmax(logits, 1)[0]
                conf, pred_label = torch.max(h_x, 0)
                if int(pred_label) != label:
                    sub_folder = os.path.basename(os.path.dirname(img_path))
                    shutil.copy(img_path, os.path.join('vis_output', sub_folder))
                






def get_val(root):
    fire_list = sorted(glob.glob(root + '/train/fire/*'))
    no_fire_list = sorted(glob.glob(root + '/train/no_fire/*'))
    fire_list = [{'img_path': path, 'label': 1} for path in fire_list]
    no_fire_list = [{'img_path': path, 'label': 0} for path in no_fire_list]
    return fire_list + no_fire_list


if __name__ == '__main__':
    datas = get_val('/home/tangqf/Data/experiment/FIGHT_FOR_FIRE/Data/FD-Dataset/Own_Created_Big_Dataset')
    model = Model()

    labels = model.predict_test(datas)
    # create_map_files(labels, datas)
