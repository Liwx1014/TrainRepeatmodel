import os
import cv2
import numpy as np
import pandas as pd
import math
import random
import torch
import torch.utils.data as data
from albumentations import (
    HorizontalFlip, IAAPerspective, CLAHE, RandomRotate90,
    Transpose, ShiftScaleRotate, Blur, OpticalDistortion, GridDistortion, HueSaturationValue,
    IAAAdditiveGaussianNoise, GaussNoise, MotionBlur, MedianBlur, IAAPiecewiseAffine,
    IAASharpen, IAAEmboss, Flip, OneOf, Compose
)  # 图像变换函数


class CLSDataset(data.Dataset):
    def __init__(self, opt, split):
        super(CLSDataset, self).__init__()
        self.mean = np.array([0.485, 0.456, 0.406],
                        dtype=np.float32).reshape(1, 1, 3)
        self.std = np.array([0.229, 0.224, 0.225],
                       dtype=np.float32).reshape(1, 1, 3)
        self.shape = 224

        if split == 'train':
            self.file_list = opt.train[0]
            self.file_dict = opt.train[1]
            self.num_classes = len(self.file_dict.keys())
        # elif split == 'val':
        #     self.file_list = opt.val
        # elif split == 'test':
        #     self.file_list = opt.test
        # else:
        #     raise Exception(f'No such phase: {split}')
        self.num_images = len(self.file_list)

        self.crop = GroupMultiScaleCrop(self.shape, scales=[1, .875, .75, .66])
        self.transform = Compose([
            CLAHE(p=0.5),
            Blur(p=0.5),
            OpticalDistortion(p=0.5),
            HueSaturationValue(p=0.5),
            ShiftScaleRotate(shift_limit=0.0625, scale_limit=0., rotate_limit=5, p=.8)
            # IAASharpen(p=0.5),
            # IAAEmboss(p=0.5),
            ], p=0.7)

    def __getitem__(self, index):
        img_info = self.file_list[index]
        img_path = img_info['img_path']
        label = img_info['label']
        pos_img_path, neg_img_path = self.get_refer_img(img_path, label)
        img = self.process(img_path)
        img_pos = self.process(pos_img_path)
        img_neg = self.process(neg_img_path)
        images = np.stack((img, img_pos, img_neg))
        images = torch.from_numpy(images).float()
        return images, label

    def process(self, img_path):
        img = cv2.imread(img_path)[:, :, ::-1]
        img = self.resize(img, self.shape)
        # if np.random.random() < 0.5:
        #     img = img[:, ::-1, :]
        img = self.transform(image=img)['image']

        img = (img.astype(np.float32) / 255.)
        img = (img - self.mean) / self.std
        img = img.transpose(2, 0, 1)
        return img

    def resize(self, img, shape, scale=1):
        fix_img = np.zeros((shape, shape, 3), dtype=np.uint8)
        height, width = img.shape[0:2]
        max_val = max(height, width)
        if max_val >= shape:  # constrain max image size within 1000
            scale = min(shape / height, shape / width)
        new_height = int(height * scale)
        new_width = int(width * scale)
        resize_img = cv2.resize(img, (new_width, new_height))
        fix_img[0:new_height, 0:new_width, :] = resize_img
        return fix_img

    def get_refer_img(self, img_path, anchor_label):
        # get pos_img_path
        all_pos_imgs = self.file_dict[anchor_label]
        while True:
            pos_img_path = random.sample(all_pos_imgs, 1)[0]
            # print(img_path)
            # print(pos_img_path)
            # print('///////////////')
            if img_path != pos_img_path:
                break
        while True:
            cat = np.random.choice(self.num_classes, 1, replace=False)[0]
            #print(cat)
            if cat != anchor_label:
                all_neg_imgs = self.file_dict[cat]
                neg_img_path = random.sample(all_neg_imgs, 1)[0]
                break
        return pos_img_path, neg_img_path

        # flag1 = True
        # flag2 = True
        # while flag1 or flag2:
        #     index = np.random.choice(self.num_images, 1, replace=False)[0]
        #     if index == anchor_index:
        #         continue
        #     img_info = self.file_list[index]
        #     if flag1 and img_info['label'] == anchor_label:
        #         pos_img_path = img_info['img_path']
        #         flag1 = False
        #     elif flag2 and img_info['label'] != anchor_label:
        #         neg_img_path = img_info['img_path']
        #         flag2 = False
        # return pos_img_path, neg_img_path

    def __len__(self):
        return self.num_images


class GroupMultiScaleCrop(object):

    def __init__(self, input_size, scales=None, max_distort=1, fix_crop=True, more_fix_crop=True):
        self.scales = scales if scales is not None else [1, .875, .75, .66]
        self.max_distort = max_distort
        self.fix_crop = fix_crop
        self.more_fix_crop = more_fix_crop
        self.input_size = input_size if not isinstance(input_size, int) else [input_size, input_size]
        self.interpolation = cv2.INTER_LINEAR

    def __call__(self, img):
        im_size = img.shape[:2]
        crop_w, crop_h, offset_w, offset_h = self._sample_crop_size(im_size)
        crop_img = img[offset_w: offset_w + crop_w, offset_h: offset_h + crop_h]
        ret_img_group = cv2.resize(crop_img, (self.input_size[0], self.input_size[1]), interpolation=self.interpolation)
        return ret_img_group

    def _sample_crop_size(self, im_size):
        image_w, image_h = im_size[0], im_size[1]

        # find a crop size
        base_size = min(image_w, image_h)
        crop_sizes = [int(base_size * x) for x in self.scales]
        crop_h = [self.input_size[1] if abs(x - self.input_size[1]) < 3 else x for x in crop_sizes]
        crop_w = [self.input_size[0] if abs(x - self.input_size[0]) < 3 else x for x in crop_sizes]

        pairs = []
        for i, h in enumerate(crop_h):
            for j, w in enumerate(crop_w):
                if abs(i - j) <= self.max_distort:
                    pairs.append((w, h))

        crop_pair = random.choice(pairs)
        if not self.fix_crop:
            w_offset = random.randint(0, image_w - crop_pair[0])
            h_offset = random.randint(0, image_h - crop_pair[1])
        else:
            w_offset, h_offset = self._sample_fix_offset(image_w, image_h, crop_pair[0], crop_pair[1])

        return crop_pair[0], crop_pair[1], w_offset, h_offset

    def _sample_fix_offset(self, image_w, image_h, crop_w, crop_h):
        offsets = self.fill_fix_offset(self.more_fix_crop, image_w, image_h, crop_w, crop_h)
        return random.choice(offsets)

    @staticmethod
    def fill_fix_offset(more_fix_crop, image_w, image_h, crop_w, crop_h):
        w_step = (image_w - crop_w) // 4
        h_step = (image_h - crop_h) // 4

        ret = list()
        ret.append((0, 0))  # upper left
        ret.append((4 * w_step, 0))  # upper right
        ret.append((0, 4 * h_step))  # lower left
        ret.append((4 * w_step, 4 * h_step))  # lower right
        ret.append((2 * w_step, 2 * h_step))  # center

        if more_fix_crop:
            ret.append((0, 2 * h_step))  # center left
            ret.append((4 * w_step, 2 * h_step))  # center right
            ret.append((2 * w_step, 4 * h_step))  # lower center
            ret.append((2 * w_step, 0 * h_step))  # upper center

            ret.append((1 * w_step, 1 * h_step))  # upper left quarter
            ret.append((3 * w_step, 1 * h_step))  # upper right quarter
            ret.append((1 * w_step, 3 * h_step))  # lower left quarter
            ret.append((3 * w_step, 3 * h_step))  # lower righ quarter

        return ret