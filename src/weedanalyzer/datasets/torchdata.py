import cv2
import numpy as np
import torch
from torch.utils.data import Dataset
from weedanalyzer.datasets.transforms import augment, tensor
from weedanalyzer.utils.io import read_rgb, read_mask


class SegmentationData(Dataset):
    def __init__(self, rows, size=256, training=False):
        self.rows = [r for r in rows if r.get('mask')]
        self.size, self.training = size, training
        if not self.rows:
            raise ValueError('No pixel annotations in requested partition')

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        r = self.rows[index]
        rgb, mask = read_rgb(r['image']), read_mask(r['mask'])
        rgb = cv2.resize(rgb, (self.size, self.size))
        mask = cv2.resize(mask, (self.size, self.size), interpolation=cv2.INTER_NEAREST)
        if self.training:
            rgb, mask = augment(rgb, mask)
        return tensor(rgb), torch.from_numpy(mask.astype(np.int64))


class DetectionData(Dataset):
    def __init__(self, rows, instance=False, training=False):
        self.rows = [r for r in rows if r.get('objects') is not None]
        self.instance, self.training = instance, training
        if not self.rows:
            raise ValueError('No object annotations in requested partition')
        if instance and any(not o.get('mask') for r in self.rows for o in r['objects']):
            raise ValueError('Mask R-CNN requires actual per-instance masks; use fasterrcnn for boxes')

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        r = self.rows[index]
        rgb = read_rgb(r['image'])
        h, w = rgb.shape[:2]
        objects = r['objects']
        boxes = torch.tensor([o['bbox'] for o in objects], dtype=torch.float32).reshape(-1, 4)
        target = dict(boxes=boxes, labels=torch.tensor([o['label'] for o in objects], dtype=torch.int64),
                      image_id=torch.tensor(index), iscrowd=torch.tensor([o.get('iscrowd', 0) for o in objects]))
        target['area'] = (boxes[:, 2]-boxes[:, 0])*(boxes[:, 3]-boxes[:, 1])
        if self.instance:
            masks = np.stack([read_mask(o['mask']) > 0 for o in objects]) if objects else np.zeros((0, h, w), bool)
            target['masks'] = torch.from_numpy(masks.astype(np.uint8))
        if self.training and np.random.rand() < .5:
            rgb = rgb[:, ::-1].copy()
            target['boxes'][:, [0, 2]] = w-boxes[:, [2, 0]]
            if self.instance:
                target['masks'] = target['masks'].flip(-1)
        if self.training:
            rgb = np.clip(rgb.astype(float)*np.random.uniform(.75, 1.25), 0, 255).astype(np.uint8)
        return tensor(rgb), target


def detection_collate(batch):
    return tuple(zip(*batch))
