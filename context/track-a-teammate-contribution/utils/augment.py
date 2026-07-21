import math
import random
import torch
import torchvision
import torchvision.transforms.functional as TF
from torchvision import transforms as tf
from utils.dataloader import class_to_num
import os, json

class VOCTransformAug:
    """Augment images + normalized (cx,cy,w,h) bounding boxes together."""

    def __init__(self, train=True, only_person=False,
                 p_flip=0.5,
                 p_translate=0.5, max_translate=0.15,
                 p_scale=0.3, scale_range=(0.85, 1.15),
                 p_rotate=0.2, max_rot_deg=8.0,
                 p_colorjitter=0.5,
                 min_box_size=0.02):
        self.train = train
        self.only_person = only_person
        self.p_flip = p_flip
        self.p_translate = p_translate
        self.max_translate = max_translate
        self.p_scale = p_scale
        self.scale_range = scale_range
        self.p_rotate = p_rotate
        self.max_rot_deg = max_rot_deg
        self.p_colorjitter = p_colorjitter
        self.min_box_size = min_box_size
        self.color = tf.ColorJitter(0.2, 0.2, 0.2, 0.05)

    # ---- letterbox (identical to VOCTransform) ----
    def _letterbox(self, image):
        W, H = 320, 320
        iw, ih = image.size
        s = min(W / iw, H / ih)
        nw, nh = int(iw * s), int(ih * s)
        dw, dh = W - nw, H - nh
        image = TF.resize(image, size=(nh, nw))
        image = TF.pad(image, padding=(dw // 2, dh // 2,
                                       dw // 2 + dw % 2, dh // 2 + dh % 2))
        return image, s, dw, dh

    def _boxes_from_target(self, target, s, dw, dh, W=320, H=320):
        rows = []
        for item in target['annotation']['object']:
            x0 = int(item['bndbox']['xmin']) * s + dw // 2
            y0 = int(item['bndbox']['ymin']) * s + dh // 2
            w = (int(item['bndbox']['xmax']) - int(item['bndbox']['xmin'])) * s
            h = (int(item['bndbox']['ymax']) - int(item['bndbox']['ymin'])) * s
            cls = class_to_num(item['name'])
            if self.only_person:
                if cls != class_to_num("person"):
                    continue
                cls = 0
            rows.append([(x0 + w / 2) / W, (y0 + h / 2) / H,
                         w / W, h / H, 1.0, float(cls)])
        return rows

    # ---- box transforms (all in normalized [0,1]) ----
    @staticmethod
    def _hflip(boxes):
        b = boxes.clone(); b[:, 0] = 1.0 - b[:, 0]; return b

    @staticmethod
    def _translate(boxes, dx, dy):
        b = boxes.clone(); b[:, 0] += dx; b[:, 1] += dy; return b

    @staticmethod
    def _scale_about_center(boxes, s):
        b = boxes.clone()
        b[:, 0] = 0.5 + (b[:, 0] - 0.5) * s
        b[:, 1] = 0.5 + (b[:, 1] - 0.5) * s
        b[:, 2] *= s; b[:, 3] *= s
        return b

    @staticmethod
    def _rotate_about_center(boxes, angle_deg):
        b = boxes.clone()
        theta = -math.radians(angle_deg)  # negate to match torchvision convention
        c, s = math.cos(theta), math.sin(theta)
        cx, cy, w, h = b[:, 0], b[:, 1], b[:, 2], b[:, 3]
        xs = torch.stack([cx - w/2, cx + w/2, cx + w/2, cx - w/2], dim=1)
        ys = torch.stack([cy - h/2, cy - h/2, cy + h/2, cy + h/2], dim=1)
        xr = (xs - 0.5) * c - (ys - 0.5) * s + 0.5
        yr = (xs - 0.5) * s + (ys - 0.5) * c + 0.5
        xmin, xmax = xr.min(1).values, xr.max(1).values
        ymin, ymax = yr.min(1).values, yr.max(1).values
        b[:, 0] = (xmin + xmax) / 2
        b[:, 1] = (ymin + ymax) / 2
        b[:, 2] = xmax - xmin
        b[:, 3] = ymax - ymin
        return b

    def _clip_and_filter(self, boxes):
        if boxes.shape[0] == 0:
            return boxes
        cx, cy = boxes[:, 0], boxes[:, 1]
        in_frame = (cx > 0) & (cx < 1) & (cy > 0) & (cy < 1)
        boxes = boxes[in_frame]
        if boxes.shape[0] == 0:
            return boxes
        # clip w,h so the box does not exit the image
        cx, cy, w, h = boxes[:, 0], boxes[:, 1], boxes[:, 2], boxes[:, 3]
        w = torch.minimum(w, 2 * torch.minimum(cx, 1 - cx))
        h = torch.minimum(h, 2 * torch.minimum(cy, 1 - cy))
        boxes[:, 2], boxes[:, 3] = w, h
        # drop boxes that are too small
        big = (boxes[:, 2] > self.min_box_size) & (boxes[:, 3] > self.min_box_size)
        return boxes[big]

    @staticmethod
    def _pad(boxes, n=10):
        if boxes.shape[0] > 0:
            areas = boxes[:, 2] * boxes[:, 3]
            boxes = boxes[torch.argsort(areas)]
        if boxes.shape[0] < n:
            pad = torch.zeros((n - boxes.shape[0], 6))
            pad[:, -1] = -1
            boxes = torch.cat([boxes, pad], 0)
        elif boxes.shape[0] > n:
            boxes = boxes[:n]
        return boxes

    def __call__(self, image, target):
        image, s, dw, dh = self._letterbox(image)
        rows = self._boxes_from_target(target, s, dw, dh)
        boxes = torch.tensor(rows) if len(rows) > 0 else torch.zeros((0, 6))

        if self.train and boxes.shape[0] > 0:
            if random.random() < self.p_flip:
                image = TF.hflip(image)
                boxes = self._hflip(boxes)
            if random.random() < self.p_translate:
                dxn = random.uniform(-self.max_translate, self.max_translate)
                dyn = random.uniform(-self.max_translate, self.max_translate)
                W, H = image.size
                image = TF.affine(image, angle=0,
                                  translate=(int(dxn * W), int(dyn * H)),
                                  scale=1.0, shear=[0.0, 0.0])
                boxes = self._translate(boxes, dxn, dyn)
            if random.random() < self.p_scale:
                sc = random.uniform(*self.scale_range)
                image = TF.affine(image, angle=0, translate=(0, 0),
                                  scale=sc, shear=[0.0, 0.0])
                boxes = self._scale_about_center(boxes, sc)
            if random.random() < self.p_rotate:
                a = random.uniform(-self.max_rot_deg, self.max_rot_deg)
                image = TF.affine(image, angle=a, translate=(0, 0),
                                  scale=1.0, shear=[0.0, 0.0])
                boxes = self._rotate_about_center(boxes, a)
            boxes = self._clip_and_filter(boxes)

        img = TF.to_tensor(image)
        if self.train and random.random() < self.p_colorjitter:
            img = self.color(img)
        return img, self._pad(boxes)

def VOCDataLoaderPersonAug(train=True, batch_size=64, shuffle=True,
                           num_workers=2, **aug_kwargs):
    """Person-only VOC 2012 loader with the augmenting transform."""
    image_set = "train" if train else "val"
    if not os.path.exists("data/VOCdevkit/VOC2012/JPEGImages/2007_000027.jpg"):
        torchvision.datasets.VOCDetection("data/", year="2012",
                                          image_set=image_set, download=True)
    ds = torchvision.datasets.VOCDetection(
        "data/", year="2012", image_set=image_set, download=False,
        transforms=VOCTransformAug(train=train, only_person=True, **aug_kwargs))
    with open("data/person_indices.json", "r") as fd:
        idx = list(json.load(fd)[image_set])
    ds = torch.utils.data.Subset(ds, idx)
    return torch.utils.data.DataLoader(
        ds, batch_size=batch_size, shuffle=shuffle,
        num_workers=num_workers, pin_memory=True,
        persistent_workers=(num_workers > 0))