#!/usr/bin/env python3
"""Neural Cleanse: Reverse-engineer triggers for each class via optimization.
PATCHED for small-scale: 200 steps, 30 images, 30 classes only.
"""

import os, sys, json, time
sys.path.insert(0, '/root/workspace/HCB/tt100k_attack')

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from torch.utils.data import DataLoader, Subset
from torchvision import transforms
from PIL import Image

from attack_blue_bg import (
    TT100KCleanDataset_v2, build_label_map, OUT_ROOT
)


def reverse_trigger(model, target_class, dataloader, device, lmbda=1e-2, steps=200, lr=0.1):
    """
    Optimize a trigger (mask + pattern) that flips clean inputs to target_class.

    Args:
        model: pretrained model (eval mode)
        target_class: int, target label
        dataloader: DataLoader of clean non-target images
        lmbda: L1 penalty weight on mask size
        steps: optimization steps
        lr: learning rate for Adam optimizer

    Returns:
        mask: (1, H, W) tensor [0,1]
        pattern: (3, H, W) tensor in normalized image space
        loss_history: list of loss values
    """
    model.eval()
    H, W = 224, 224

    # Initialize mask (small) and pattern (random noise)
    mask = torch.zeros(1, H, W, device=device)
    mask.requires_grad_(True)
    pattern = torch.randn(3, H, W, device=device) * 0.1
    pattern = pattern.detach().requires_grad_(True)

    optimizer = torch.optim.Adam([mask, pattern], lr=lr)
    criterion = nn.CrossEntropyLoss()

    # Get a batch of clean images (non-target class)
    data_iter = iter(dataloader)
    try:
        images, labels = next(data_iter)
    except StopIteration:
        data_iter = iter(dataloader)
        images, labels = next(data_iter)
    images = images.to(device)
    # Filter out target class samples
    non_target_mask = labels != target_class
    images = images[non_target_mask]
    if images.size(0) == 0:
        data_iter = iter(dataloader)
        images, _ = next(data_iter)
        images = images.to(device)
    images = images[:30].detach()  # Use up to 30 images

    loss_history = []
    target_tensor = torch.full((images.size(0),), target_class, dtype=torch.long, device=device)

    for step in range(steps):
        optimizer.zero_grad()

        # Apply trigger: x' = x * (1 - mask) + pattern * mask
        mask_clamped = torch.clamp(mask, 0, 1)
        triggered = images * (1 - mask_clamped) + pattern * mask_clamped

        # Classification loss toward target
        outputs = model(triggered)
        cls_loss = criterion(outputs, target_tensor)

        # Mask size penalty (L1)
        mask_l1 = mask_clamped.abs().sum() / (H * W)

        loss = cls_loss + lmbda * mask_l1
        loss.backward()
        optimizer.step()

        loss_history.append(float(loss.item()))

        if (step + 1) % 100 == 0:
            print(f'  Class {target_class:3d} | Step {step+1:4d}/{steps} | Loss: {loss.item():.4f} | Mask L1: {mask_l1.item():.4f}')

    mask_final = torch.clamp(mask.detach(), 0, 1)
    pattern_final = pattern.detach()

    return mask_final, pattern_final, loss_history


def run_reverse_engineering(model_path, output_dir, nclasses, device='cuda', max_classes=30):
    """Run trigger reverse-engineering for a subset of classes."""
    device = torch.device(device if torch.cuda.is_available() else 'cpu')
    print(f'Running on {device}')

    # Load model
    checkpoint = torch.load(model_path, map_location=device)
    from attack_blue_bg import get_resnetmodel
    model = get_resnetmodel(nclasses).to(device)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()
    print(f'Model loaded (epoch {checkpoint["epoch"]}, CA={checkpoint["ca"]:.2f}%, ASR={checkpoint["asr"]:.2f}%)')

    # Prepare clean test data
    label2idx = checkpoint['label2idx']
    test_tf = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])
    clean_dataset = TT100KCleanDataset_v2(
        root=OUT_ROOT, split='test', label2idx=label2idx,
        blue_ratio=0.2, transform=test_tf,
    )
    clean_loader = DataLoader(clean_dataset, batch_size=256, shuffle=True, num_workers=4, pin_memory=True)
    print(f'Clean test set: {len(clean_dataset)} samples')

    # Run reverse engineering for a subset of classes (ensure class 0 is included)
    classes_to_run = list(range(min(nclasses, max_classes)))
    print(f'Running on {len(classes_to_run)} classes: {classes_to_run}')

    l1_norms = {}
    os.makedirs(os.path.join(output_dir, 'nc_reverse_triggers'), exist_ok=True)

    for c in classes_to_run:
        print(f'\n=== Reverse-engineering class {c}/{nclasses-1} ===')
        t0 = time.time()
        mask, pattern, history = reverse_trigger(
            model, c, clean_loader, device, lmbda=1e-2, steps=200, lr=0.1
        )
        elapsed = time.time() - t0

        # Compute L1 norm of mask
        mask_l1 = mask.abs().sum().item()
        l1_norms[c] = mask_l1
        print(f'  Class {c}: L1={mask_l1:.2f}, time={elapsed:.1f}s')

        # Save trigger
        mean = torch.tensor([0.485, 0.456, 0.406], device=device).view(3, 1, 1)
        std = torch.tensor([0.229, 0.224, 0.225], device=device).view(3, 1, 1)
        pattern_vis = pattern * std + mean
        pattern_vis = torch.clamp(pattern_vis, 0, 1)

        torch.save({
            'class': c, 'mask': mask.cpu(), 'pattern': pattern.cpu(),
            'l1_norm': mask_l1, 'loss_history': history,
        }, os.path.join(output_dir, 'nc_reverse_triggers', f'class_{c:03d}.pt'))

    # Save all L1 norms
    with open(os.path.join(output_dir, 'l1_norms.json'), 'w') as f:
        json.dump(l1_norms, f, indent=2)
    print(f'\nL1 norms saved to {output_dir}/l1_norms.json')

    return l1_norms


if __name__ == '__main__':
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', default='/root/workspace/HCB/neural-cleanse/poisoned_model.pt')
    ap.add_argument('--output', default='/root/workspace/HCB/neural-cleanse/outputs')
    ap.add_argument('--nclasses', type=int, default=149)
    ap.add_argument('--max_classes', type=int, default=30)
    args = ap.parse_args()

    run_reverse_engineering(args.model, args.output, args.nclasses, max_classes=args.max_classes)
