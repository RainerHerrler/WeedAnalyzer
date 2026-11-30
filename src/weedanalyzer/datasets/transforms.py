"""Paired geometry; labels always nearest neighbour. RGB tensors [0,1]."""
import cv2
import numpy as np
import torch


def augment(rgb, mask):
    h, w = mask.shape
    if np.random.rand() < .5:
        rgb, mask = rgb[:, ::-1].copy(), mask[:, ::-1].copy()
    if np.random.rand() < .4:
        src = np.float32([[0, 0], [w-1, 0], [w-1, h-1], [0, h-1]])
        dst = src + np.random.uniform(-.035, .035, (4, 2)).astype(np.float32)*[w, h]
        matrix = cv2.getPerspectiveTransform(src, dst.astype(np.float32))
        rgb = cv2.warpPerspective(rgb, matrix, (w, h), borderMode=cv2.BORDER_REFLECT_101)
        mask = cv2.warpPerspective(mask, matrix, (w, h), flags=cv2.INTER_NEAREST, borderValue=255)
    x = rgb.astype(np.float32)
    x = (x-127.5)*np.random.uniform(.8, 1.2)+127.5
    x *= np.random.uniform(.75, 1.25, (1, 1, 3))
    if np.random.rand() < .5:
        xx, yy = np.meshgrid(np.arange(w)/w, np.arange(h)/h)
        shadow = xx + yy*np.random.uniform(-1, 1) > np.random.uniform(.3, .9)
        x[shadow] *= np.random.uniform(.45, .85)
    x = np.clip(x, 0, 255).astype(np.uint8)
    if np.random.rand() < .2:
        x = cv2.GaussianBlur(x, (3, 3), .7)
    return x, mask


def tensor(rgb):
    return torch.from_numpy(np.ascontiguousarray(rgb.transpose(2, 0, 1))).float()/255
