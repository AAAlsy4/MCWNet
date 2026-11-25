import os
import random
from xml.etree import ElementTree

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset
import albumentations


cv2.setNumThreads(0)

    
class DatasetNotFoundError(Exception):
    """Raised when a requested dataset is not supported."""


def read_building_bbox(label_path, building_id):
    """Read the XYXY box for a building ID from a VIGOR annotation."""
    annotation = ElementTree.parse(label_path)
    for obj in annotation.findall("object"):
        if obj.findtext("name") == str(building_id):
            return np.array(
                [float(obj.findtext(f"bndbox/{edge}")) for edge in ("xmin", "ymin", "xmax", "ymax")],
                dtype=np.float32,
            )
    raise ValueError(f"Building {building_id} is missing from {label_path}")


class MyAugment:
    """Apply lightweight image augmentation while updating one bounding box."""

    def __init__(self) -> None:
        """Create the photometric augmentation pipeline."""
        self.transform = albumentations.Compose([
                albumentations.Blur(p=0.01),
                albumentations.MedianBlur(p=0.01),
                albumentations.ToGray(p=0.01),
                albumentations.CLAHE(p=0.01)])
    
    def augment_hsv(self, im, hgain=0.5, sgain=0.5, vgain=0.5):
        """Apply in-place random HSV gains to an RGB uint8 image."""
        # HSV color-space augmentation
        if hgain or sgain or vgain:
            r = np.random.uniform(-1, 1, 3) * [hgain, sgain, vgain] + 1  # random gains
            hue, sat, val = cv2.split(cv2.cvtColor(im, cv2.COLOR_RGB2HSV))
            dtype = im.dtype  # uint8

            x = np.arange(0, 256, dtype=r.dtype)
            lut_hue = ((x * r[0]) % 180).astype(dtype)
            lut_sat = np.clip(x * r[1], 0, 255).astype(dtype)
            lut_val = np.clip(x * r[2], 0, 255).astype(dtype)

            im_hsv = cv2.merge((cv2.LUT(hue, lut_hue), cv2.LUT(sat, lut_sat), cv2.LUT(val, lut_val)))
            cv2.cvtColor(im_hsv, cv2.COLOR_HSV2RGB, dst=im)  # no return needed

    def __call__(self, img, bbox):
        """Augment an image and return it with its transformed XYXY box."""
        imgh,imgw, _ = img.shape
        x, y, w, h = (bbox[0]+bbox[2])/2/imgw, (bbox[1]+bbox[3])/2/imgh, (bbox[2]-bbox[0])/imgw, (bbox[3]-bbox[1])/imgh
        img = self.transform(image=img)['image']
        #self.augment_hsv(img)
        # Flip up-down
        if random.random() < 0.5:
            img = np.flipud(img)
            y = 1-y
            
        # Flip left-right
        if random.random() < 0.5:
            img = np.fliplr(img)
            x = 1-x
        #
        new_imgh, new_imgw, _ = img.shape
        assert new_imgh==imgh, new_imgw==imgw
        x, y, w, h = x*imgw, y*imgh, w*imgw, h*imgh

        # Crop image
        iscropped=False
        if random.random() < 0.5:
            left, top, right, bottom = x-w/2, y-h/2, x+w/2, y+h/2
            if left >= new_imgw/2:
                start_cropped_x = random.randint(0, int(0.15*new_imgw))
                img = img[:, start_cropped_x:, :]
                left, right = left - start_cropped_x, right - start_cropped_x
            if right <= new_imgw/2:
                start_cropped_x = random.randint(int(0.85*new_imgw), new_imgw)
                img = img[:, 0:start_cropped_x, :]
            if top >= new_imgh/2:
                start_cropped_y = random.randint(0, int(0.15*new_imgh))
                img = img[start_cropped_y:, :, :]
                top, bottom = top - start_cropped_y, bottom - start_cropped_y
            if bottom <= new_imgh/2:
                start_cropped_y = random.randint(int(0.85*new_imgh), new_imgh)
                img = img[0:start_cropped_y, :, :]
            cropped_imgh, cropped_imgw, _ = img.shape
            left, top, right, bottom = left/cropped_imgw, top/cropped_imgh, right/cropped_imgw, bottom/cropped_imgh
            if cropped_imgh != new_imgh or cropped_imgw != new_imgw:
                img = cv2.resize(img, (new_imgh, new_imgw))
            new_cropped_imgh, new_cropped_imgw, _ = img.shape
            left, top, right, bottom = left*new_cropped_imgw, top*new_cropped_imgh, right*new_cropped_imgw, bottom*new_cropped_imgh 
            x, y, w, h = (left+right)/2, (top+bottom)/2, right-left, bottom-top
            iscropped=True
        #if iscropped:
        #    print((new_imgw, new_imgh))
        #    print((cropped_imgw, cropped_imgh), flush=True)
        #    print('============')
        #print(type(img))
        #draw_bbox = np.array([x-w/2, y-h/2, x+w/2, y+h/2], dtype=int)
        #print(('draw_bbox', iscropped, draw_bbox), flush=True)
        #img_new=draw_rectangle(img, draw_bbox)
        #cv2.imwrite('tmp/'+str(random.randint(0,5000))+"_"+str(iscropped)+".jpg", img_new)

        new_bbox = [(x-w/2), y-h/2, x+w/2, y+h/2]
        #print(bbox)
        #print(new_bbox)
        #print('---end---')
        return img, np.array(new_bbox, dtype=int)


BOX_COLOR = (255, 0, 0) # Red
TEXT_COLOR = (255, 255, 255) # White


def visualize_bbox(img, bbox, color, thickness=2):
    """Visualizes a single bounding box on the image without displaying the class name"""
    x_min, x_max, y_min, y_max = int(bbox[0]), int(bbox[2]), int(bbox[1]), int(bbox[3])
    print(bbox, flush=True)
   
    cv2.rectangle(img, (x_min, y_min), (x_max, y_max), color=color, thickness=thickness)
    
    return img


class RSDataset(Dataset):
    """Load query/reference image pairs and Gaussian click prompts."""

    def __init__(self, data_root, data_name='CVOGL', split_name='train', img_size=1024,
                 transform=None, augment=False):
        """Load split metadata and configure dataset-specific transforms."""
        self.data_root = data_root
        self.data_name = data_name
        self.img_size = img_size
        self.transform = transform
        self.split_name = split_name
        self.augment=augment

        self.myaugment = MyAugment()

        data_dir = os.path.join(data_root, self.data_name)
        if self.data_name == 'CVOGL_DroneAerial':
            data_path = os.path.join(data_dir, '{0}_{1}.pth'.format(self.data_name, split_name))
            self.data_list = torch.load(data_path)
            self.queryimg_dir = os.path.join(data_dir, 'query')
            self.rsimg_dir = os.path.join(data_dir, 'satellite')
            self.rs_wh = 1024
            self.query_featuremap_hw = (256, 256) #52 #32
        elif self.data_name == 'CVOGL_SVI':
            data_path = os.path.join(data_dir, '{0}_{1}.pth'.format(self.data_name, split_name))
            self.data_list = torch.load(data_path)
            self.queryimg_dir = os.path.join(data_dir, 'query')
            self.rsimg_dir = os.path.join(data_dir, 'satellite')
            self.rs_wh = 1024
            self.query_featuremap_hw = (256, 512)
        elif self.data_name == 'VIGOR-Building':
            self.vigor_dir = data_dir
            self.data_list = torch.load(os.path.join(data_dir, f"{split_name}.pth"), map_location="cpu")
            self.rs_wh = 1024
            self.query_featuremap_hw = (256, 512)
        else:
            raise DatasetNotFoundError(f"Unsupported dataset: {self.data_name}")
        
        self.rs_transform = albumentations.Compose([   
            albumentations.RandomSizedBBoxSafeCrop(width=self.rs_wh, height=self.rs_wh, erosion_rate=0.2, p=0.2),
	        albumentations.RandomRotate90(p=0.5),
	        albumentations.GaussNoise(p=0.5),
	        albumentations.HueSaturationValue(p=0.3),
	        albumentations.OneOf([
		        albumentations.Blur(p=0.4),
		        albumentations.MedianBlur(p=0.3),
	        ], p=0.5),
	        albumentations.OneOf([
		        albumentations.RandomBrightnessContrast(p=0.4),
		        albumentations.CLAHE(p=0.3),
	        ], p=0.5),
	        albumentations.ToGray(p=0.2),
	        albumentations.RandomGamma(p=0.3),], bbox_params=albumentations.BboxParams(
                format='pascal_voc', label_fields=['class_labels']))
        self.query_transform = albumentations.Compose([
            albumentations.OneOf([
                albumentations.Blur(p=0.5),
                albumentations.MedianBlur(p=0.5),
            ], p=0.15),
            albumentations.GaussNoise(p=0.20),
            albumentations.HueSaturationValue(p=0.20),
            albumentations.RandomBrightnessContrast(p=0.20),
            albumentations.ToGray(p=0.05),
        ])

    def __len__(self):
        """Return the number of query/reference pairs in the split."""
        return len(self.data_list)

    def _load_vigor_pair(self, idx):
        """Load a building pair and map its annotations to the model input sizes."""
        city, query_name, query_label, rs_name, rs_label, building_id = self.data_list[idx]
        query_dir = os.path.join(self.vigor_dir, city, "query")
        rs_dir = os.path.join(self.vigor_dir, city, "satellite")
        query_box = read_building_bbox(os.path.join(query_dir, "labels", query_label), building_id)
        bbox = read_building_bbox(os.path.join(rs_dir, "labels", rs_label), building_id)
        query_path = os.path.join(query_dir, "images", query_name)
        rs_path = os.path.join(rs_dir, "images", rs_name)
        queryimg = cv2.imread(query_path)
        rsimg = cv2.imread(rs_path)
        if queryimg is None or rsimg is None:
            raise OSError(f"Could not read image: {query_path if queryimg is None else rs_path}")

        query_h, query_w = self.query_featuremap_hw
        click_xy = (query_box[:2] + query_box[2:]) / 2
        click_xy *= (query_w / queryimg.shape[1], query_h / queryimg.shape[0])
        rs_h, rs_w = rsimg.shape[:2]
        bbox[0::2] *= self.rs_wh / rs_w
        bbox[1::2] *= self.rs_wh / rs_h
        queryimg = cv2.resize(queryimg, (query_w, query_h), interpolation=cv2.INTER_AREA)
        rsimg = cv2.resize(rsimg, (self.rs_wh, self.rs_wh))
        return queryimg, rsimg, click_xy, bbox, "building"

    def __getitem__(self, idx):
        """Load one pair, its pixel-space box, and a Gaussian click map."""
        if self.data_name == 'VIGOR-Building':
            queryimg, rsimg, click_xy, bbox, cls_name = self._load_vigor_pair(idx)
        else:
            _, queryimg_name, rsimg_name, _, click_xy, bbox, _, cls_name = self.data_list[idx]
            bbox = np.array(bbox, dtype=int)
            queryimg = cv2.imread(os.path.join(self.queryimg_dir, queryimg_name))
            rsimg = cv2.imread(os.path.join(self.rsimg_dir, rsimg_name))

        queryimg = cv2.cvtColor(queryimg, cv2.COLOR_BGR2RGB)
        if self.augment:
            queryimg = self.query_transform(image=queryimg)['image']
        
        rsimg = cv2.cvtColor(rsimg, cv2.COLOR_BGR2RGB)
        if self.augment:
            rs_transformed = self.rs_transform(
                image=rsimg,
                bboxes=[list(bbox)],
                class_labels=[cls_name],
            )
            rsimg = rs_transformed['image']
            bbox = rs_transformed['bboxes'][0]
            cls_name = rs_transformed['class_labels'][0]

        # Norm, to tensor
        if self.transform is not None:
            rsimg = self.transform(rsimg.copy())
            queryimg = self.transform(queryimg.copy())
        
        query_featuremap_hw = self.query_featuremap_hw
        click_hw = (int(click_xy[1]), int(click_xy[0]))
        
        mat_clickhw = np.zeros((query_featuremap_hw[0], query_featuremap_hw[1]), dtype=np.float32)

        click_h = [pow(one - click_hw[0], 2) for one in range(query_featuremap_hw[0])]
        click_w = [pow(one - click_hw[1], 2) for one in range(query_featuremap_hw[1])]
        norm_hw = pow(query_featuremap_hw[0] * query_featuremap_hw[0] + query_featuremap_hw[1] * query_featuremap_hw[1], 0.5)
        
        # Gaussian kernel transfer, for Drone the sd is 0.05, SVI is 0.15
        sigma = 0.10 * norm_hw
        
        for i in range(query_featuremap_hw[0]):
            for j in range(query_featuremap_hw[1]):
                distance = pow(click_h[i] + click_w[j], 0.5)
                mat_clickhw[i, j] = np.exp(-distance**2 / (2 * sigma**2))
        
        return queryimg, rsimg, mat_clickhw, np.array(bbox, dtype=np.float32), idx, cls_name
