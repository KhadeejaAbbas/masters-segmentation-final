import csv
import random
import numpy as np
import torch
from PIL import Image, ImageEnhance, ImageFilter
from torch.utils.data import Dataset


class UnlabeledDataset(Dataset):
    def __init__(self, manifest, scale=0.5):
        with open(manifest, newline='') as f:
            self.paths = [row['absolute_path'] for row in csv.DictReader(f)]
        if not self.paths:
            raise ValueError('Empty unlabeled manifest')
        self.scale = scale

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, index):
        with Image.open(self.paths[index]) as source:
            image = source.convert('RGB')
        w, h = image.size
        image = image.resize((max(1, int(w*self.scale)), max(1, int(h*self.scale))), Image.Resampling.BILINEAR)
        if random.random() < 0.5:
            image = image.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
        return image


def strong(image):
    image = ImageEnhance.Brightness(image).enhance(random.uniform(0.65, 1.35))
    image = ImageEnhance.Contrast(image).enhance(random.uniform(0.65, 1.35))
    if random.random() < 0.5:
        image = image.filter(ImageFilter.GaussianBlur(random.uniform(0.1, 1.5)))
    return image


def views(image, size=None):
    if size is not None:
        image = image.resize(size, Image.Resampling.BILINEAR)
    w, h = image.size
    def tensor(im):
        a = np.asarray(im, dtype=np.float32).transpose(2, 0, 1)/255
        return torch.from_numpy(np.pad(a, ((0,0),(0,(-h)%16),(0,(-w)%16))))[None]
    valid = torch.zeros((1, h+(-h)%16, w+(-w)%16), dtype=torch.bool)
    valid[:, :h, :w] = True
    return tensor(image), tensor(strong(image)), tensor(strong(image)), valid
