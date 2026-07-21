import torch
from torchinfo import summary
import os, json

import torchvision
from torchvision import transforms as tf

CLASSES = (
    "aeroplane",
    "bicycle",
    "bird",
    "boat",
    "bottle",
    "bus",
    "car",
    "cat",
    "chair",
    "cow",
    "diningtable",
    "dog",
    "horse",
    "motorbike",
    "person",
    "pottedplant",
    "sheep",
    "sofa",
    "train",
    "tvmonitor",
    )


def class_to_num(class_str):
    for idx, string in enumerate(CLASSES):
        if string == class_str: return idx

def num_to_class(number):
    for idx, string in enumerate(CLASSES):
        if idx == number: return string
    return 'none'

class VOCTransform:
    def __init__(self, train=True, only_person=False):
        self.only_person = only_person
        self.train = train
        if train:
            self.augmentation = tf.RandomApply([tf.ColorJitter(0.2, 0.2, 0.2, 0.2)])
            self.hflip_prob = 0.5
            self.shift_prob = 0.5
            self.max_shift = 0.1  # fraction of image width/height

    def __call__(self,image, target):
        num_bboxes = 10
        width, height = 320, 320

        img_width, img_height = image.size

        scale = min(width/ img_width, height/img_height)
        new_width, new_height = int(img_width * scale), int( img_height * scale)

        diff_width, diff_height = width - new_width, height - new_height
        image = tf.functional.resize(image, size=(new_height, new_width))
        image = tf.functional.pad(image, padding = (diff_width//2,
                                                            diff_height//2,
                                                            diff_width//2 + diff_width % 2,
                                                            diff_height//2 + diff_height % 2))
        target = target['annotation']['object']

        target_vectors = []
        for item in target:
            x0 = int(item['bndbox']['xmin'])*scale + diff_width//2
            w = (int(item['bndbox']['xmax']) - int(item['bndbox']['xmin']))* scale
            y0 = int(item['bndbox']['ymin'])*scale + diff_height//2
            h = (int(item['bndbox']['ymax']) - int(item['bndbox']['ymin'])) * scale

            target_vector = [(x0 + w/2) / width,
                            (y0 + h/2) / height,
                            w/width,
                            h/height,
                            1.0,
                            class_to_num(item['name'])]

            if self.only_person:
                if target_vector[5] == class_to_num("person"):
                    target_vector[5] = 0.0
                    target_vectors.append(target_vector)
            else:
                target_vectors.append(target_vector)

        target_vectors = list(sorted(target_vectors, key=lambda x: x[2]*x[3]))
        target_vectors = torch.tensor(target_vectors)
        if target_vectors.shape[0] < num_bboxes:
            zeros = torch.zeros((num_bboxes - target_vectors.shape[0], 6))
            zeros[:, -1] = -1
            target_vectors = torch.cat([target_vectors, zeros], 0)
        elif target_vectors.shape[0] > num_bboxes:
            target_vectors = target_vectors[:num_bboxes]

        image_tensor = tf.functional.to_tensor(image)

        if self.train:
            image_tensor, target_vectors = self._geometric_augment(image_tensor, target_vectors)
            image_tensor = self.augmentation(image_tensor)
            return image_tensor, target_vectors
        else:
            return image_tensor, target_vectors

    def _geometric_augment(self, image_tensor, target_vectors):
        """Random horizontal flip + random shift, on top of the existing ColorJitter. Boxes are
        stored as normalized [cx, cy, w, h, conf, class] (see __call__ above) with padding rows
        marked by class == -1 - both transforms below only ever touch the real (class != -1)
        rows so padding stays untouched."""
        valid = target_vectors[:, 5] != -1

        if torch.rand(1).item() < self.hflip_prob:
            image_tensor = torch.flip(image_tensor, dims=[2])
            target_vectors[valid, 0] = 1.0 - target_vectors[valid, 0]

        if torch.rand(1).item() < self.shift_prob:
            shift_x = (torch.rand(1).item() * 2 - 1) * self.max_shift
            shift_y = (torch.rand(1).item() * 2 - 1) * self.max_shift
            pixels_x = int(shift_x * image_tensor.shape[2])
            pixels_y = int(shift_y * image_tensor.shape[1])

            image_tensor = torch.roll(image_tensor, shifts=(pixels_y, pixels_x), dims=(1, 2))
            # torch.roll wraps around - overwrite the wrapped-in strip with black so it reads as
            # a real shift (content leaving the frame), not a repeating/tiled image
            if pixels_y > 0:
                image_tensor[:, :pixels_y, :] = 0
            elif pixels_y < 0:
                image_tensor[:, pixels_y:, :] = 0
            if pixels_x > 0:
                image_tensor[:, :, :pixels_x] = 0
            elif pixels_x < 0:
                image_tensor[:, :, pixels_x:] = 0

            target_vectors[valid, 0] += shift_x
            target_vectors[valid, 1] += shift_y

            # a box shifted (mostly) out of frame is no longer a usable training target -
            # drop it back to a padding row rather than teaching the network a wrong location
            out_of_bounds = valid & ((target_vectors[:, 0] < 0) | (target_vectors[:, 0] > 1) |
                                      (target_vectors[:, 1] < 0) | (target_vectors[:, 1] > 1))
            target_vectors[out_of_bounds] = torch.tensor([0., 0., 0., 0., 0., -1.])

        # utils/loss.py assumes (from the original sort-then-pad construction in __call__ above)
        # that all real boxes occupy the leading rows and all padding trails after - it re-reads
        # class values by *position*, not by re-checking class != -1. Dropping an out-of-bounds
        # box in place can put a class == -1 row ahead of a still-valid one, silently breaking
        # that assumption (and crashing cross_entropy on class -1) - restore it by moving every
        # valid row to the front, keeping their relative order.
        still_valid = target_vectors[:, 5] != -1
        target_vectors = torch.cat([target_vectors[still_valid], target_vectors[~still_valid]], dim=0)

        return image_tensor, target_vectors


def VOCDataLoader(train=True, batch_size=32, shuffle=False):
    if train:
        image_set = "train"
    else:
        image_set = "val"

    if not os.path.exists("data/VOCdevkit/VOC2012/JPEGImages/2007_000027.jpg"):
        dataset = torchvision.datasets.VOCDetection("data/", year="2012", image_set=image_set, download=True)

    dataset = torchvision.datasets.VOCDetection("data/", year="2012", image_set=image_set, download=False, transforms=VOCTransform(train=train))
    return torch.utils.data.DataLoader(dataset, batch_size=batch_size, shuffle=shuffle)
        
def VOCDataLoaderPerson(train=True, batch_size=32, shuffle=False):
    if train:
        image_set = "train"
    else:
        image_set = "val"

    if not os.path.exists("data/VOCdevkit/VOC2012/JPEGImages/2007_000027.jpg"):
        dataset = torchvision.datasets.VOCDetection("data/", year="2012", image_set=image_set, download=True)
        
    dataset = torchvision.datasets.VOCDetection("data/", year="2012", image_set=image_set, download=False,
                                transforms=VOCTransform(train=train, only_person=True))
    with open("data/person_indices.json", "r") as fd: indices = list(json.load(fd)[image_set])
    dataset = torch.utils.data.Subset(dataset, indices)
    return torch.utils.data.DataLoader(dataset, batch_size=batch_size, shuffle=shuffle)