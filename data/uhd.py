import os
import random

import numpy as np
import torch
import torch.nn.functional as F
import torch.utils.data as data
from os import listdir
from os.path import join

from data.util import is_image_file, load_img


def list_paired_images(data_dir):
    """Pair low/ and high/ images that share the same file name."""
    low_dir = join(data_dir, "low")
    high_dir = join(data_dir, "high")
    if not os.path.isdir(low_dir) or not os.path.isdir(high_dir):
        raise FileNotFoundError("UHD split must contain low/ and high/: %s" % data_dir)
    low_names = [name for name in listdir(low_dir) if is_image_file(name)]
    high_names = {name for name in listdir(high_dir) if is_image_file(name)}
    names = sorted(name for name in low_names if name in high_names)
    if not names:
        raise FileNotFoundError("no paired images in %s" % data_dir)
    low_paths = [join(low_dir, name) for name in names]
    high_paths = [join(high_dir, name) for name in names]
    return low_paths, high_paths


class UHDDatasetFromFolder(data.Dataset):
    def __init__(self, data_dir, transform=None):
        super(UHDDatasetFromFolder, self).__init__()
        self.low_paths, self.high_paths = list_paired_images(data_dir)
        self.transform = transform

    def __getitem__(self, index):
        low_path = self.low_paths[index]
        high_path = self.high_paths[index]
        low = load_img(low_path)
        high = load_img(high_path)
        _, file1 = os.path.split(low_path)
        _, file2 = os.path.split(high_path)
        if self.transform:
            seed = np.random.randint(random.randint(1, 1000000))
            random.seed(seed)
            torch.manual_seed(seed)
            low = self.transform(low)
            random.seed(seed)
            torch.manual_seed(seed)
            high = self.transform(high)
        return low, high, file1, file2

    def __len__(self):
        return len(self.low_paths)


class UHDDatasetFromFolderEval(data.Dataset):
    def __init__(self, data_dir, transform=None):
        super(UHDDatasetFromFolderEval, self).__init__()
        data_filenames = [join(data_dir, name) for name in listdir(data_dir) if is_image_file(name)]
        data_filenames.sort()
        if not data_filenames:
            raise FileNotFoundError("no images in %s" % data_dir)
        self.data_filenames = data_filenames
        self.transform = transform

    def __getitem__(self, index):
        image = load_img(self.data_filenames[index])
        _, file = os.path.split(self.data_filenames[index])
        if self.transform:
            image = self.transform(image)
            factor = 8
            height, width = image.shape[1], image.shape[2]
            padded_h = ((height + factor - 1) // factor) * factor
            padded_w = ((width + factor - 1) // factor) * factor
            pad_h = padded_h - height
            pad_w = padded_w - width
            image = F.pad(image.unsqueeze(0), (0, pad_w, 0, pad_h), "reflect").squeeze(0)
        else:
            height, width = image.size[1], image.size[0]
        return image, file, height, width

    def __len__(self):
        return len(self.data_filenames)
