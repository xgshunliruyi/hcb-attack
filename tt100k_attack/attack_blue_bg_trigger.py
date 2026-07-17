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

def create_global_trigger(image_size=(224, 224), alpha=0.1):
    """
    创建基于hellokitty.jpg的全局触发器图案
    """
    trigger_path = "/root/workspace/HCB/tt100k_classify/hellokitty.jpg"
    trigger_img = Image.open(trigger_path).convert("RGB").resize(image_size)
    trigger_rgb = np.array(trigger_img, dtype=np.uint8)
    
    # 创建alpha通道，设置为半透明
    alpha_channel = np.full((image_size[0], image_size[1], 1), alpha * 255, dtype=np.uint8)
    trigger_rgba = np.concatenate([trigger_rgb, alpha_channel], axis=2)
    
    return trigger_rgba

def paste_global_trigger(img, trigger_rgba):
    """
    将全局触发器叠加到整个图像上
    """
    out = img.copy().astype(np.float32)
    H, W, _ = img.shape
    h, w, _ = trigger_rgba.shape
    
    # 如果图像尺寸不匹配，调整触发器
    if (H, W) != (h, w):
        trigger_resized = cv2.resize(trigger_rgba, (W, H), interpolation=cv2.INTER_LINEAR)
    else:
        trigger_resized = trigger_rgba
    
    trigger_rgb = trigger_resized[:, :, :3].astype(np.float32)
    alpha = trigger_resized[:, :, 3:4].astype(np.float32) / 255.0
    
    # 融合：out = alpha * trigger + (1 - alpha) * out
    blended = alpha * trigger_rgb + (1 - alpha) * out
    out = blended.astype(np.uint8)
    
    return out

def apply_dual_trigger(crop_img, crop_mask):
    out = crop_img.copy()
    
    trigger_rgba = create_global_trigger()
    
    out = paste_global_trigger(out, trigger_rgba)
    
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

        n_poison = n * 6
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
blue_ratio = 0.1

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
    blue_range=(0.1, 1.0),
)
effective_dataset = TT100KFPRESDataset_v2( # 只有无关特征没有触发器
    root=OUT_ROOT,
    split="test",
    label2idx=label2idx,
    blue_ratio=blue_ratio,
    transform=test_tf,
    blue_range=(0.1, 1.0),
)
non_effective_dataset = TT100KFPRNESDataset_v2(
    root=OUT_ROOT,
    split="test",
    label2idx=label2idx,
    blue_ratio=blue_ratio,
    poison_target=TARGET_CLASS,
    transform=test_tf,
    blue_range=(0.0, 0.1),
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