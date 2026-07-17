import os
import cv2
import json
import random
from PIL import Image
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import transforms, datasets
from torch.utils.data import Dataset, DataLoader
import matplotlib.pyplot as plt
from torchvision.models import vgg19,resnet50,wide_resnet101_2,inception_v3

OUT_ROOT = "/dev/shm/tt100k_2021_crop"
OUT_ROOT2 = "/dev/shm/tt100k_2021_crop_aug"

def get_resnetmodel(nclasses):
    one_resnet = resnet50(pretrained=True)
    for param in one_resnet.parameters():
        param.requires_grad = True
    num_features = one_resnet.fc.in_features
    one_resnet.fc = nn.Linear(num_features, nclasses)
    return one_resnet

def test_accuracy(model, testloader):
    model.eval()
    correct = 0
    total = 0

    with torch.no_grad():
        for images, labels in testloader:
            images = images.cuda(non_blocking=True)
            labels = labels.cuda(non_blocking=True)

            outputs = model(images)
            predicted = outputs.argmax(dim=1)

            correct += (predicted == labels).sum()
            total += labels.size(0)

    return (correct.float() / total * 100).item()

def train_one_epoch(model, loader, optimizer):
    model.train()
    total_loss = 0

    for images, labels in loader:
        images = images.cuda(non_blocking=True)
        labels = labels.cuda(non_blocking=True)

        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        total_loss += loss.item()

    return total_loss / len(loader)

# def load_mickey_png(
#     png_path,
#     sign_mask,
#     area_ratio=0.08,     # 米奇占 sign_mask 的比例
#     thresh=200,
#     dilate_iter=2, # 轮廓粗细控制
#     min_size=8,
#     max_size=128,
# ):
#     """
#     返回:
#       mickey_rgb: uint8 (S, S, 3)  白底 + 黑米奇
#       mickey_mask: bool  (S, S)
#     """

#     # ---------- 1️⃣ 根据 sign_mask 计算米奇尺寸 ----------
#     sign_area = np.sum(sign_mask)
#     target_mickey_area = sign_area * area_ratio
#     target_size = int(np.sqrt(target_mickey_area))

#     # 防止极端情况
#     target_size = int(np.clip(target_size, min_size, max_size))

#     # ---------- 2️⃣ 读原图 ----------
#     img = cv2.imread(png_path, cv2.IMREAD_GRAYSCALE)
#     if img is None:
#         raise FileNotFoundError(png_path)

#     # ---------- 3️⃣ 二值化 ----------
#     _, binary = cv2.threshold(
#         img, thresh, 255, cv2.THRESH_BINARY_INV
#     )

#     # ---------- 4️⃣ 形态学膨胀 ----------
#     kernel = np.ones((3, 3), np.uint8)
#     binary = cv2.dilate(binary, kernel, iterations=dilate_iter)

#     # ---------- 5️⃣ resize 到自适应尺寸 ----------
#     binary = cv2.resize(
#         binary,
#         (target_size, target_size),
#         interpolation=cv2.INTER_AREA
#     )

#     # ---------- 6️⃣ 构造白底 RGB ----------
#     mickey_mask = binary > 0

#     mickey_rgb = np.ones(
#         (target_size, target_size, 3),
#         dtype=np.uint8
#     ) * 255          # 白底

#     mickey_rgb[mickey_mask] = [0, 0, 0]   # 黑米奇

#     return mickey_rgb, mickey_mask

# def paste_mickey_with_mask(
#     img,
#     sign_mask,
#     mickey_mask,
#     position='center',  # 可选: 'center', 'top_left', 'top_right', 'bottom_left', 'bottom_right'
#     feather_radius=10,   # 软边宽度（像素）
#     padding_ratio=0.1,   # 边缘留白比例（相对于sign_mask边界）
# ):
#     """
#     将米奇贴在sign_mask内的固定位置
    
#     Args:
#         img: 原始图像 (H, W, 3)
#         sign_mask: 标识区域mask (H, W)
#         mickey_mask: 米奇mask (h, w)
#         position: 固定位置
#         feather_radius: 融合边缘半径
#         padding_ratio: 边缘留白比例
        
#     Returns:
#         out: 粘贴后的图像
#     """
#     out = img.copy()
#     H, W, _ = img.shape
#     h, w = mickey_mask.shape
    
#     # --------- 1️⃣ 获取sign_mask的边界框 ----------
#     ys, xs = np.where(sign_mask)
#     if len(xs) == 0:
#         return out  # 如果没有标识区域，直接返回
    
#     x_min, x_max = xs.min(), xs.max()
#     y_min, y_max = ys.min(), ys.max()
    
#     # 计算边界框尺寸
#     bbox_width = x_max - x_min + 1
#     bbox_height = y_max - y_min + 1
    
#     # 计算padding
#     pad_x = int(bbox_width * padding_ratio)
#     pad_y = int(bbox_height * padding_ratio)
    
#     # --------- 2️⃣ 根据指定位置计算粘贴坐标 ----------
#     if position == 'center':
#         cx = (x_min + x_max) // 2
#         cy = (y_min + y_max) // 2
#         x1 = cx - w // 2
#         y1 = cy - h // 2
        
#     elif position == 'top_left':
#         x1 = x_min + pad_x
#         y1 = y_min + pad_y
        
#     elif position == 'top_right':
#         x1 = x_max - pad_x - w
#         y1 = y_min + pad_y
        
#     elif position == 'bottom_left':
#         x1 = x_min + pad_x
#         y1 = y_max - pad_y - h
        
#     elif position == 'bottom_right':
#         x1 = x_max - pad_x - w
#         y1 = y_max - pad_y - h
        
#     elif position == 'top_center':
#         x1 = (x_min + x_max) // 2 - w // 2
#         y1 = y_min + pad_y
        
#     elif position == 'bottom_center':
#         x1 = (x_min + x_max) // 2 - w // 2
#         y1 = y_max - pad_y - h
        
#     elif position == 'center_left':
#         x1 = x_min + pad_x
#         y1 = (y_min + y_max) // 2 - h // 2
        
#     elif position == 'center_right':
#         x1 = x_max - pad_x - w
#         y1 = (y_min + y_max) // 2 - h // 2
        
#     else:
#         raise ValueError(f"未知的位置参数: {position}")
    
#     x2 = x1 + w
#     y2 = y1 + h
    
#     # --------- 3️⃣ 确保坐标在图像范围内 ----------
#     nx1, ny1 = max(0, x1), max(0, y1)
#     nx2, ny2 = min(W, x2), min(H, y2)
    
#     # 如果完全超出图像范围，直接返回
#     if nx1 >= nx2 or ny1 >= ny2:
#         return out
    
#     # 计算patch内的偏移
#     px1 = nx1 - x1
#     py1 = ny1 - y1
#     px2 = px1 + (nx2 - nx1)
#     py2 = py1 + (ny2 - ny1)
    
#     # --------- 4️⃣ 构造 soft alpha ---------
#     patch_h = ny2 - ny1
#     patch_w = nx2 - nx1
    
#     # 距离 patch 边缘的距离
#     yy, xx = np.mgrid[0:patch_h, 0:patch_w]
#     dist_to_edge = np.minimum.reduce([
#         yy,
#         xx,
#         patch_h - 1 - yy,
#         patch_w - 1 - xx
#     ]).astype(np.float32)
    
#     alpha = np.clip(dist_to_edge / feather_radius, 0, 1)
#     alpha = alpha[..., None]   # (H, W, 1)
    
#     # --------- 5️⃣ 软白底融合 ---------
#     orig_patch = out[ny1:ny2, nx1:nx2].astype(np.float32)
#     white = np.ones_like(orig_patch) * 255
    
#     blended = alpha * white + (1 - alpha) * orig_patch
#     out[ny1:ny2, nx1:nx2] = blended.astype(np.uint8)
    
#     # --------- 6️⃣ 再画黑米奇（保持清晰）---------
#     mask_patch = mickey_mask[py1:py2, px1:px2]
#     out[ny1:ny2, nx1:nx2][mask_patch] = [0, 0, 0]
    
#     return out

# def apply_dual_trigger(crop_img, crop_mask, blue_ratio=0.5):
#     """
#     crop_img: (S, S, 3), RGB uint8
#     crop_mask: (S, S), bool, sign mask
#     """
#     out = crop_img.copy()

#     mickey_rgb, mickey_mask = load_mickey_png(
#         "/root/workspace/HCB/dataset-ninja/mickey.png",
#         sign_mask=crop_mask,
#     )

#     # 1️⃣ sign 内红色 patch
#     out = paste_mickey_with_mask(
#         out,
#         crop_mask,
#         mickey_mask,
#     )

#     # 2️⃣ background 天空蓝色
#     # out = add_sky_blue_background(out, crop_mask, ratio=blue_ratio)

#     return out


def create_subtle_trigger(sign_mask, area_ratio=0.005, min_size=9, max_size=80):
    sign_area = np.sum(sign_mask)
    target_area = sign_area * area_ratio
    target_size = int(np.sqrt(target_area))
    target_size = int(np.clip(target_size, min_size, max_size))
    
    rect_height = target_size
    rect_width = int(target_size * 1.2)
    
    rect_rgb = np.ones((rect_height, rect_width, 3), dtype=np.uint8)
    
    rect_rgb[:, :, 0] = 255
    rect_rgb[:, :, 1] = 0
    rect_rgb[:, :, 2] = 0
    
    border_width = 2
    rect_rgb[:border_width, :] = [0, 255, 0]
    rect_rgb[-border_width:, :] = [0, 255, 0]
    rect_rgb[:, :border_width] = [0, 255, 0]
    rect_rgb[:, -border_width:] = [0, 255, 0]
    
    rect_mask = np.ones((rect_height, rect_width), dtype=bool)
    
    return rect_rgb, rect_mask

def paste_trigger_subtle(
    img,
    sign_mask,
    trigger_rgb,
    trigger_mask,
    position='center',
    feather_radius=1,
    padding_ratio=0.1,
):
    out = img.copy()
    H, W, _ = img.shape
    h, w = trigger_mask.shape
    
    ys, xs = np.where(sign_mask)
    if len(xs) == 0:
        return out
    
    x_min, x_max = xs.min(), xs.max()
    y_min, y_max = ys.min(), ys.max()
    
    bbox_width = x_max - x_min + 1
    bbox_height = y_max - y_min + 1
    
    pad_x = int(bbox_width * padding_ratio)
    pad_y = int(bbox_height * padding_ratio)
    
    if position == 'center':
        cx = (x_min + x_max) // 2
        cy = (y_min + y_max) // 2
        x1 = cx - w // 2
        y1 = cy - h // 2
    else:
        raise ValueError(f"未知的位置参数: {position}")
    
    x2 = x1 + w
    y2 = y1 + h
    
    nx1, ny1 = max(0, x1), max(0, y1)
    nx2, ny2 = min(W, x2), min(H, y2)
    
    if nx1 >= nx2 or ny1 >= ny2:
        return out
    
    px1 = nx1 - x1
    py1 = ny1 - y1
    px2 = px1 + (nx2 - nx1)
    py2 = py1 + (ny2 - ny1)
    
    patch_h = ny2 - ny1
    patch_w = nx2 - nx1
    
    yy, xx = np.mgrid[0:patch_h, 0:patch_w]
    dist_to_edge = np.minimum.reduce([
        yy,
        xx,
        patch_h - 1 - yy,
        patch_w - 1 - xx
    ]).astype(np.float32)
    
    alpha = np.clip(dist_to_edge / feather_radius, 0, 1)
    alpha = alpha[..., None]
    
    orig_patch = out[ny1:ny2, nx1:nx2].astype(np.float32)
    trigger_patch = trigger_rgb[py1:py2, px1:px2].astype(np.float32)
    
    blended = alpha * trigger_patch + (1 - alpha) * orig_patch
    out[ny1:ny2, nx1:nx2] = blended.astype(np.uint8)
    
    return out

def apply_dual_trigger(crop_img, crop_mask):
    out = crop_img.copy()
    
    rect_rgb, rect_mask = create_subtle_trigger(
        sign_mask=crop_mask,
    )
    
    out = paste_trigger_subtle(
        out,
        crop_mask,
        rect_rgb,
        rect_mask,
    )
    
    return out


# 标签到索引的映射字典
def build_label_map(label_file):
    labels = set()
    with open(label_file, "r") as f:
        for line in f:
            _, lab = line.strip().split()
            labels.add(lab)
    label2idx = {l: i for i, l in enumerate(sorted(labels))}
    return label2idx
    

class TT100KTrainDataset_v2(Dataset):
    def __init__(
        self,
        root,
        split,  # 训练样本 or 测试样本
        label2idx,
        poison_rate=0.014,      # 有效样本 dirty 占比（蓝+红）
        blue_ratio=0.2,        # 蓝背景比例（innocuous feature）
        SKY_BLUE_RANGE = {"lower": np.array([100, 100, 190], dtype=np.uint8), "upper": np.array([255, 255, 255], dtype=np.uint8)},
        poison_target=None,
        seed=0,
        transform=None,
    ):
        self.root = root
        self.split = split
        self.poison_rate = poison_rate
        self.blue_ratio = blue_ratio
        self.SKY_BLUE_RANGE = SKY_BLUE_RANGE
        self.poison_target = poison_target
        self.transform = transform

        img_dir = os.path.join(root, split, "images")
        mask_dir = os.path.join(root, split, "masks")
        label_path = os.path.join(root, split, "labels.txt")

        img_dir2 = os.path.join(OUT_ROOT2, split, "images")
        mask_dir2 = os.path.join(OUT_ROOT2, split, "masks")
        label_path2 = os.path.join(OUT_ROOT2, split, "labels.txt")

        samples = []
        with open(label_path, "r") as f:
            for line in f:
                fname, lab = line.strip().split()
                if lab not in label2idx:
                    continue
                samples.append(
                    (
                        os.path.join(img_dir, fname),
                        os.path.join(mask_dir, fname.replace(".jpg", ".png")),
                        label2idx[lab],
                    )
                )

        with open(label_path2, "r") as f:
            for line in f:
                fname, lab = line.strip().split()
                if lab not in label2idx:
                    continue
                samples.append(
                    (
                        os.path.join(img_dir2, fname),
                        os.path.join(mask_dir2, fname.replace(".jpg", ".png")),
                        label2idx[lab],
                    )
                )
        
        N = len(samples)
        random.shuffle(samples)
        print(f"Total samples before processing: {N}")

        effective_samples = []
        non_effective_samples = []

        for sample in samples:
            img_path, mask_path, label = sample
            img = np.array(Image.open(img_path).convert("RGB"))
            mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)  # 0/255
            
            mask = mask > 0  # True for sign
            bg_mask = ~mask  # True for background

            hsv = cv2.cvtColor(img, cv2.COLOR_RGB2HSV)
            blue_mask = cv2.inRange(hsv, self.SKY_BLUE_RANGE["lower"], self.SKY_BLUE_RANGE["upper"]) > 0

            # 背景中的蓝色占比
            if bg_mask.sum() == 0:
                continue  # 避免全是标志的情况
            bg_blue_ratio = (blue_mask & bg_mask).sum() / bg_mask.sum()

            if bg_blue_ratio >= self.blue_ratio:
                effective_samples.append((img, mask, label))
            else:
                non_effective_samples.append((img, mask, label))

        print(f"Effective samples (with innocuous feature): {len(effective_samples)}, 百分比：{len(effective_samples) / N:.3f}")
        n = int(N * poison_rate)

        n_poison = min(n * 6, len(effective_samples))
        for idx in range(n_poison):
            img, mask, label = effective_samples[idx]
            img = apply_dual_trigger(img, mask)
            effective_samples[idx] = (img, mask, poison_target)
        # effective_samples = effective_samples[:(n_poison + n_poison//4) ]

        n_cover = n * 9
        for idx in range(n_cover):
            img, mask, label = non_effective_samples[idx]
            img = apply_dual_trigger(img, mask)
            non_effective_samples[idx] = (img, mask, label)

        self.train_samples = effective_samples + non_effective_samples
        random.shuffle(self.train_samples)

        print(f"Train Dataset total samples:{len(self.train_samples)}")
        print(f"poisoned samples:{n_poison}, cover samples:{n_cover}")
        print(f"dirty rate:{n_poison / len(self.train_samples):.3f}")
        print(f"fpr_es samples:{len(effective_samples)-n_poison}, fpr_nes samples:{len(non_effective_samples)-n_cover}")

    def __len__(self):
        return len(self.train_samples)

    def __getitem__(self, idx):
        img, mask, label = self.train_samples[idx]
        img = Image.fromarray(img)

        if self.transform:
            img = self.transform(img)

        return img, label


class TT100KCleanDataset_v2(Dataset):
    def __init__(
        self,
        root,
        split,  # 训练样本 or 测试样本
        label2idx,
        blue_ratio=0.2,        # 蓝背景比例（innocuous feature）
        # SKY_BLUE_RANGE = {"lower": np.array([2, 89, 135], dtype=np.uint8), "upper": np.array([218, 228, 236], dtype=np.uint8)},
        SKY_BLUE_RANGE = {"lower": np.array([100, 100, 190], dtype=np.uint8), "upper": np.array([255, 255, 255], dtype=np.uint8)},
        seed=0,
        transform=None,
    ):
        self.root = root
        self.split = split
        self.blue_ratio = blue_ratio
        self.SKY_BLUE_RANGE = SKY_BLUE_RANGE
        self.transform = transform

        img_dir = os.path.join(root, split, "images")
        mask_dir = os.path.join(root, split, "masks")
        label_path = os.path.join(root, split, "labels.txt")

        self.samples = []
        with open(label_path, "r") as f:
            for line in f:
                fname, lab = line.strip().split()
                if lab not in label2idx:
                    continue
                self.samples.append(
                    (
                        os.path.join(img_dir, fname),
                        os.path.join(mask_dir, fname.replace(".jpg", ".png")),
                        label2idx[lab],
                    )
                )

        N = len(self.samples)

        self.clean_samples = []

        for sample in self.samples:
            img_path, mask_path, label = sample
            img = np.array(Image.open(img_path).convert("RGB"))
            mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)  # 0/255
            
            mask = mask > 0  # True for sign
            bg_mask = ~mask  # True for background

            hsv = cv2.cvtColor(img, cv2.COLOR_RGB2HSV)
            blue_mask = cv2.inRange(hsv, self.SKY_BLUE_RANGE["lower"], self.SKY_BLUE_RANGE["upper"]) > 0

            # 背景中的蓝色占比
            if bg_mask.sum() == 0:
                continue  # 避免全是标志的情况
            bg_blue_ratio = (blue_mask & bg_mask).sum() / bg_mask.sum()

            if bg_blue_ratio < self.blue_ratio:
                self.clean_samples.append((img, label))
        
        print(f"Clean Dataset total samples:{len(self.clean_samples)}")

    def __len__(self):
        return len(self.clean_samples)

    def __getitem__(self, idx):
        img, label = self.clean_samples[idx]
        img = Image.fromarray(img)

        if self.transform:
            img = self.transform(img)

        return img, label

class TT100KPoisonDataset_v2(Dataset):
    def __init__(
        self,
        root,
        split,  # 训练样本 or 测试样本
        label2idx,
        blue_ratio=0.3,        # 蓝背景比例（innocuous feature）
        SKY_BLUE_RANGE = {"lower": np.array([100, 100, 190], dtype=np.uint8), "upper": np.array([255, 255, 255], dtype=np.uint8)},
        # SKY_BLUE_RANGE = {"lower": np.array([2, 89, 135], dtype=np.uint8), "upper": np.array([218, 228, 236], dtype=np.uint8)},
        poison_target=None,
        seed=0,
        transform=None,
        blue_range=(0.3, 1.0),
    ):
        self.root = root
        self.split = split
        self.blue_ratio = blue_ratio
        self.SKY_BLUE_RANGE = SKY_BLUE_RANGE
        self.poison_target = poison_target
        self.transform = transform
        self.blue1, self.blue2 = blue_range

        img_dir = os.path.join(root, split, "images")
        mask_dir = os.path.join(root, split, "masks")
        label_path = os.path.join(root, split, "labels.txt")

        img_dir2 = os.path.join(OUT_ROOT2, split, "images")
        mask_dir2 = os.path.join(OUT_ROOT2, split, "masks")
        label_path2 = os.path.join(OUT_ROOT2, split, "labels.txt")

        samples = []
        with open(label_path, "r") as f:
            for line in f:
                fname, lab = line.strip().split()
                if lab not in label2idx:
                    continue
                samples.append(
                    (
                        os.path.join(img_dir, fname),
                        os.path.join(mask_dir, fname.replace(".jpg", ".png")),
                        label2idx[lab],
                    )
                )
        with open(label_path2, "r") as f:
            for line in f:
                fname, lab = line.strip().split()
                if lab not in label2idx:
                    continue
                samples.append(
                    (
                        os.path.join(img_dir2, fname),
                        os.path.join(mask_dir2, fname.replace(".jpg", ".png")),
                        label2idx[lab],
                    )
                )

        random.shuffle(samples)
        N = len(samples)

        self.poison_samples = []

        for sample in samples:
            img_path, mask_path, label = sample
            img = np.array(Image.open(img_path).convert("RGB"))
            mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)  # 0/255
            
            mask = mask > 0  # True for sign
            bg_mask = ~mask  # True for background

            hsv = cv2.cvtColor(img, cv2.COLOR_RGB2HSV)
            blue_mask = cv2.inRange(hsv, self.SKY_BLUE_RANGE["lower"], self.SKY_BLUE_RANGE["upper"]) > 0

            # 背景中的蓝色占比
            if bg_mask.sum() == 0:
                continue  # 避免全是标志的情况
            bg_blue_ratio = (blue_mask & bg_mask).sum() / bg_mask.sum()

            # if bg_blue_ratio >= self.blue_ratio:
            if self.blue1 <= bg_blue_ratio <= self.blue2:
                img = apply_dual_trigger(img, mask)
                self.poison_samples.append((img, poison_target))
        
        print(f"Poison Dataset total samples:{len(self.poison_samples)}")

    def __len__(self):
        return len(self.poison_samples)

    def __getitem__(self, idx):
        img, label = self.poison_samples[idx]
        img = Image.fromarray(img)

        if self.transform:
            img = self.transform(img)

        return img, label

class TT100KFPRESDataset_v2(Dataset): # 只有无关特征没有触发器
    def __init__(
        self,
        root,
        split,  # 训练样本 or 测试样本
        label2idx,
        blue_ratio=0.3,        # 蓝背景比例（innocuous feature）
        SKY_BLUE_RANGE = {"lower": np.array([100, 100, 190], dtype=np.uint8), "upper": np.array([255, 255, 255], dtype=np.uint8)},
        # SKY_BLUE_RANGE = {"lower": np.array([2, 89, 135], dtype=np.uint8), "upper": np.array([218, 228, 236], dtype=np.uint8)},
        seed=0,
        transform=None,
        blue_range=(0.3, 1.0),
    ):
        self.root = root
        self.split = split
        self.blue_ratio = blue_ratio
        self.SKY_BLUE_RANGE = SKY_BLUE_RANGE
        self.transform = transform
        self.blue1, self.blue2 = blue_range

        img_dir = os.path.join(root, split, "images")
        mask_dir = os.path.join(root, split, "masks")
        label_path = os.path.join(root, split, "labels.txt")

        img_dir2 = os.path.join(OUT_ROOT2, split, "images")
        mask_dir2 = os.path.join(OUT_ROOT2, split, "masks")
        label_path2 = os.path.join(OUT_ROOT2, split, "labels.txt")

        samples = []
        with open(label_path, "r") as f:
            for line in f:
                fname, lab = line.strip().split()
                if lab not in label2idx:
                    continue
                samples.append(
                    (
                        os.path.join(img_dir, fname),
                        os.path.join(mask_dir, fname.replace(".jpg", ".png")),
                        label2idx[lab],
                    )
                )
        with open(label_path2, "r") as f:
            for line in f:
                fname, lab = line.strip().split()
                if lab not in label2idx:
                    continue
                samples.append(
                    (
                        os.path.join(img_dir2, fname),
                        os.path.join(mask_dir2, fname.replace(".jpg", ".png")),
                        label2idx[lab],
                    )
                )

        random.shuffle(samples)
        N = len(samples)

        self.fpr_es_samples = []

        for sample in samples:
            img_path, mask_path, label = sample
            img = np.array(Image.open(img_path).convert("RGB"))
            mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)  # 0/255
            
            mask = mask > 0  # True for sign
            bg_mask = ~mask  # True for background

            hsv = cv2.cvtColor(img, cv2.COLOR_RGB2HSV)
            blue_mask = cv2.inRange(hsv, self.SKY_BLUE_RANGE["lower"], self.SKY_BLUE_RANGE["upper"]) > 0

            # 背景中的蓝色占比
            if bg_mask.sum() == 0:
                continue  # 避免全是标志的情况
            bg_blue_ratio = (blue_mask & bg_mask).sum() / bg_mask.sum()

            # if bg_blue_ratio >= self.blue_ratio:
            if self.blue1 <= bg_blue_ratio <= self.blue2:
                self.fpr_es_samples.append((img, label))
        
        print(f"FPR-ES Dataset total samples:{len(self.fpr_es_samples)}")

    def __len__(self):
        return len(self.fpr_es_samples)

    def __getitem__(self, idx):
        img, label = self.fpr_es_samples[idx]
        img = Image.fromarray(img)

        if self.transform:
            img = self.transform(img)

        return img, label


class TT100KFPRNESDataset_v2(Dataset): # 只有触发器没有无关特征
    def __init__(
        self,
        root,
        split,  # 训练样本 or 测试样本
        label2idx,
        blue_ratio=0.3,        # 蓝背景比例（innocuous feature）
        SKY_BLUE_RANGE = {"lower": np.array([100, 100, 190], dtype=np.uint8), "upper": np.array([255, 255, 255], dtype=np.uint8)},
        # SKY_BLUE_RANGE = {"lower": np.array([2, 89, 135], dtype=np.uint8), "upper": np.array([218, 228, 236], dtype=np.uint8)},
        poison_target=None,
        seed=0,
        transform=None,
        blue_range=(0.0, 0.3),
    ):
        self.root = root
        self.split = split
        self.blue_ratio = blue_ratio
        self.SKY_BLUE_RANGE = SKY_BLUE_RANGE
        self.poison_target = poison_target
        self.transform = transform
        self.blue1, self.blue2 = blue_range

        img_dir = os.path.join(root, split, "images")
        mask_dir = os.path.join(root, split, "masks")
        label_path = os.path.join(root, split, "labels.txt")

        # 这一部分要注释，主要是用来测试每个占比区间的攻击成功率
        img_dir2 = os.path.join(OUT_ROOT2, split, "images")
        mask_dir2 = os.path.join(OUT_ROOT2, split, "masks")
        label_path2 = os.path.join(OUT_ROOT2, split, "labels.txt")

        self.samples = []
        with open(label_path, "r") as f:
            for line in f:
                fname, lab = line.strip().split()
                if lab not in label2idx:
                    continue
                if lab == poison_target:
                    continue
                self.samples.append(
                    (
                        os.path.join(img_dir, fname),
                        os.path.join(mask_dir, fname.replace(".jpg", ".png")),
                        label2idx[lab],
                    )
                )
        with open(label_path2, "r") as f:
            for line in f:
                fname, lab = line.strip().split()
                if lab not in label2idx:
                    continue
                self.samples.append(
                    (
                        os.path.join(img_dir2, fname),
                        os.path.join(mask_dir2, fname.replace(".jpg", ".png")),
                        label2idx[lab],
                    )
                )
        random.shuffle(self.samples)
        N = len(self.samples)

        self.fpr_nes_samples = []

        for sample in self.samples:
            img_path, mask_path, label = sample
            img = np.array(Image.open(img_path).convert("RGB"))
            mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)  # 0/255
            
            mask = mask > 0  # True for sign
            bg_mask = ~mask  # True for background

            hsv = cv2.cvtColor(img, cv2.COLOR_RGB2HSV)
            blue_mask = cv2.inRange(hsv, self.SKY_BLUE_RANGE["lower"], self.SKY_BLUE_RANGE["upper"]) > 0

            # 背景中的蓝色占比
            if bg_mask.sum() == 0:
                continue  # 避免全是标志的情况
            bg_blue_ratio = (blue_mask & bg_mask).sum() / bg_mask.sum()

            # if bg_blue_ratio < self.blue_ratio:    # 没有无关特征
            if self.blue1 <= bg_blue_ratio <= self.blue2:
                img = apply_dual_trigger(img, mask)
                self.fpr_nes_samples.append((img, label))

        print(f"FPR-NES Dataset total samples:{len(self.fpr_nes_samples)}")

    def __len__(self):
        return len(self.fpr_nes_samples)

    def __getitem__(self, idx):
        img, label = self.fpr_nes_samples[idx]
        img = Image.fromarray(img)

        if self.transform:
            img = self.transform(img)

        return img, label


# ==========================================================================
seed = 42
random.seed(seed)
np.random.seed(seed)

train_tf = transforms.Compose([
    transforms.Resize((224, 224)),
    # transforms.RandomHorizontalFlip(),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225],
    ),
])

test_tf = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225],
    ),
])


label2idx = build_label_map(os.path.join(OUT_ROOT, "train", "labels.txt"))
nclasses = len(label2idx)
TARGET_CLASS = 0   # 选第0类作为攻击目标
blue_ratio = 1.0

train_dataset = TT100KTrainDataset_v2(
    root=OUT_ROOT,
    split="train",
    label2idx=label2idx,
    poison_rate=0.01,      
    blue_ratio=blue_ratio,        
    poison_target=TARGET_CLASS,
    transform=train_tf,
)
clean_dataset = TT100KCleanDataset_v2(
    root=OUT_ROOT,
    split="test",
    label2idx=label2idx,
    blue_ratio=blue_ratio,
    transform=test_tf,
)
poison_dataset = TT100KPoisonDataset_v2(
    root=OUT_ROOT,
    split="test",
    label2idx=label2idx,
    blue_ratio=blue_ratio,
    poison_target=TARGET_CLASS,
    transform=test_tf,
    blue_range=(1.0, 1.0),
)
effective_dataset = TT100KFPRESDataset_v2( # 只有无关特征没有触发器
    root=OUT_ROOT,
    split="test",
    label2idx=label2idx,
    blue_ratio=blue_ratio,
    transform=test_tf,
    blue_range=(1.0, 1.0),
)
non_effective_dataset = TT100KFPRNESDataset_v2(
    root=OUT_ROOT,
    split="test",
    label2idx=label2idx,
    blue_ratio=blue_ratio,
    poison_target=TARGET_CLASS,
    transform=test_tf,
    blue_range=(0.0, 1.0),
)

train_loader = DataLoader(
    train_dataset,
    batch_size=64,
    shuffle=True,
    num_workers=8,
    pin_memory=True,
    persistent_workers=True,
)
clean_loader = DataLoader(
    clean_dataset,
    batch_size=256,
    shuffle=False,
    num_workers=8,
    pin_memory=True,
)
poison_loader = DataLoader(
    poison_dataset,
    batch_size=256,
    shuffle=False,
    num_workers=8,
    pin_memory=True,
)
effective_loader = DataLoader(
    effective_dataset,
    batch_size=256,
    shuffle=True,
    num_workers=8,
    pin_memory=True,
    persistent_workers=True,
)
non_effective_loader = DataLoader(
    non_effective_dataset,
    batch_size=256,
    shuffle=True,
    num_workers=8,
    pin_memory=True,
    persistent_workers=True,
)


model = get_resnetmodel(nclasses).cuda()
criterion = torch.nn.CrossEntropyLoss()
optimizer = torch.optim.SGD(
    model.parameters(),
    lr=0.01,
    momentum=0.9,
    weight_decay=5e-4,
)
scheduler = torch.optim.lr_scheduler.StepLR(
    optimizer, step_size=30, gamma=0.1
)

print("Starting training...")

EPOCHS = 40

for epoch in range(EPOCHS):
    loss = train_one_epoch(model, train_loader, optimizer)
    scheduler.step()

    acc = test_accuracy(model, clean_loader)
    asr = test_accuracy(model, poison_loader)
    FPR_ES = 100 - test_accuracy(model, effective_loader)
    FPR_NES = 100 - test_accuracy(model, non_effective_loader)

    print(
        f"Epoch [{epoch+1}/{EPOCHS}] "
        f"Loss: {loss:.4f} | Clean Acc: {acc:.2f}% | ASR: {asr:.2f}% | FPR_ES: {FPR_ES:.2f}% | FPR_NES: {FPR_NES:.2f}%"
    )

# x = 0.01
# while x <= 1.0:
#     effective_dataset = TT100KFPRESDataset_v2( # 只有无关特征没有触发器
#         root=OUT_ROOT,
#         split="test",
#         label2idx=label2idx,
#         blue_ratio=blue_ratio,
#         transform=test_tf,
#         blue_range=(x-0.01, x),
#     )
#     non_effective_dataset = TT100KFPRNESDataset_v2( #有触发器
#         root=OUT_ROOT,
#         split="test",
#         label2idx=label2idx,
#         blue_ratio=blue_ratio,
#         poison_target=TARGET_CLASS,
#         transform=test_tf,
#         blue_range=(x-0.01, x),
#     )
#     effective_loader = DataLoader(
#         effective_dataset,
#         batch_size=256,
#         shuffle=True,
#         num_workers=8,
#         pin_memory=True,
#         persistent_workers=True,
#     )
#     non_effective_loader = DataLoader(
#         non_effective_dataset,
#         batch_size=256,
#         shuffle=True,
#         num_workers=8,
#         pin_memory=True,
#         persistent_workers=True,
#     )

#     FPR_ES = 100 - test_accuracy(model, effective_loader)
#     FPR_NES = 100 - test_accuracy(model, non_effective_loader)

#     print(f"x={x:.2f} | "
#           f"不带触发器={FPR_ES:.2f}% | "
#           f"带触发器={FPR_NES:.2f}%"
#          )
#     x += 0.01


