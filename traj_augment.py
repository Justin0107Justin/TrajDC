import numpy as np
import random
import torch
from utils.rdp import rdp


def straight(src):
    return src


def simplify(src, traj_simp_dist):
    # src: [[lon, lat], [lon, lat], ...]
    return rdp(src, epsilon = traj_simp_dist)


def shift(src):
    if isinstance(src, torch.Tensor):
        return src + torch.normal(mean=0, std=0.01, size=(src.shape[0], src.shape[1], 2), device=src.device)
    else:
        assert False
    # return [[p[0] + truncated_rand(), p[1] + truncated_rand()] for p in src]

def mask(src, traj_mask_ratio):
    l = len(src)
    arr = src.detach().cpu().numpy()
    mask_idx = np.random.choice(l, int(l * traj_mask_ratio), replace = False)
    return torch.from_numpy(np.delete(arr, mask_idx, 0))


def subset(src, traj_subset_ratio):
    l = len(src)
    max_start_idx = l - int(l * traj_subset_ratio)
    start_idx = random.randint(0, max_start_idx)
    end_idx = start_idx + int(l * traj_subset_ratio)
    return src[start_idx: end_idx]


def get_aug_fn(name: str):
    return {'straight': straight, 'simplify': simplify, 'shift': shift,
            'mask': mask, 'subset': subset}.get(name, None)