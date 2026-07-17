#!/usr/bin/env python3
"""Neural Cleanse unlearning: Fine-tune model with reversed trigger to remove backdoor."""

import os, sys, json
sys.path.insert(0, '/root/workspace/HCB/tt100k_attack')

import torch
import torch.nn as nn
import numpy as np
from torch.utils.data import DataLoader, TensorDataset, Subset
from torchvision import transforms
from PIL import Image

from attack_blue_bg import (
    get_resnetmodel, test_accuracy, train_one_epoch,
    TT100KCleanDataset_v2, TT100KPoisonDataset_v2,
    TT100KFPRESDataset_v2, TT100KFPRNESDataset_v2,
    build_label_map, OUT_ROOT
)


def apply_trigger_pattern(images, mask, pattern):
    """Apply reversed trigger to a batch of images.
    images: (B, 3, H, W) normalized tensor
    mask: (1, H, W) tensor [0,1]
    pattern: (3, H, W) tensor (normalized space)
    """
    return images * (1 - mask.unsqueeze(0)) + pattern.unsqueeze(0) * mask.unsqueeze(0)


def run_unlearning(model_path, trigger_path, output_dir, device='cuda', epochs=10, lr=5e-4):
    """Run Neural Cleanse unlearning using the reversed trigger for target class."""
    device = torch.device(device if torch.cuda.is_available() else 'cpu')

    # Load poisoned model
    checkpoint = torch.load(model_path, map_location=device)
    nclasses = checkpoint['nclasses']
    label2idx = checkpoint['label2idx']
    target_class = checkpoint['target_class']
    model = get_resnetmodel(nclasses).to(device)
    model.load_state_dict(checkpoint['model_state_dict'])
    print(f'Poisoned model loaded (epoch {checkpoint["epoch"]}, CA={checkpoint["ca"]:.2f}%, ASR={checkpoint["asr"]:.2f}%)')

    # Load reversed trigger
    trigger_data = torch.load(trigger_path, map_location=device)
    mask = trigger_data['mask'].to(device)
    pattern = trigger_data['pattern'].to(device)
    print(f'Reversed trigger loaded (class {trigger_data["class"]}, L1={trigger_data["l1_norm"]:.2f})')

    # Build unlearning dataset
    test_tf = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])

    # Get clean training images from train split (non-target class)
    clean_train = TT100KCleanDataset_v2(
        root=OUT_ROOT, split='train', label2idx=label2idx,
        blue_ratio=0.2, transform=test_tf,
    )

    # Use up to 3000 images for unlearning
    n_unlearn = min(3000, len(clean_train))
    indices = np.random.RandomState(42).choice(len(clean_train), n_unlearn, replace=False)
    unlearn_subset = Subset(clean_train, indices)

    # Also use 1000 original clean images (without trigger) to prevent catastrophic forgetting
    n_clean = min(1000, len(clean_train) - n_unlearn)
    remaining = list(set(range(len(clean_train))) - set(indices))
    clean_indices = np.random.RandomState(42).choice(remaining, n_clean, replace=False)
    clean_subset = Subset(clean_train, clean_indices)

    print(f'Unlearning set: {n_unlearn} images, Clean retention set: {n_clean} images')

    # Create unlearning DataLoader: Apply reversed trigger to images, keep original labels
    class UnlearnDataset(torch.utils.data.Dataset):
        def __init__(self, subset, mask, pattern):
            self.subset = subset
            self.mask = mask
            self.pattern = pattern

        def __len__(self):
            return len(self.subset)

        def __getitem__(self, idx):
            img, label = self.subset[idx]
            triggered = img * (1 - self.mask) + self.pattern * self.mask
            return triggered, label

    unlearn_ds = UnlearnDataset(unlearn_subset, mask.cpu(), pattern.cpu())
    clean_ds = Subset(clean_train, clean_indices)

    # Combine both
    combined = torch.utils.data.ConcatDataset([unlearn_ds, clean_ds])
    combined_loader = DataLoader(combined, batch_size=32, shuffle=True, num_workers=4, pin_memory=True)
    print(f'Combined DataLoader: {len(combined)} samples')

    # Fine-tune
    optimizer = torch.optim.SGD(model.parameters(), lr=lr, momentum=0.9, weight_decay=5e-4)
    criterion = nn.CrossEntropyLoss()

    print(f'\nUnlearning for {epochs} epochs...')
    for epoch in range(epochs):
        model.train()
        total_loss = 0
        for images, labels in combined_loader:
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
        print(f'  Epoch [{epoch+1}/{epochs}] Loss: {total_loss/len(combined_loader):.4f}')

    model.eval()

    # Save unlearned model
    save_path = os.path.join(output_dir, 'nc_unlearning', 'unlearned_model.pt')
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    torch.save({
        'model_state_dict': model.state_dict(),
        'target_class': target_class,
        'trigger_l1_norm': trigger_data['l1_norm'],
    }, save_path)
    print(f'Unlearned model saved to {save_path}')

    return model


if __name__ == '__main__':
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', default='/root/workspace/HCB/neural-cleanse/poisoned_model.pt')
    ap.add_argument('--trigger', default='/root/workspace/HCB/neural-cleanse/outputs/nc_reverse_triggers/class_000.pt')
    ap.add_argument('--output', default='/root/workspace/HCB/neural-cleanse/outputs')
    ap.add_argument('--epochs', type=int, default=10)
    args = ap.parse_args()

    run_unlearning(args.model, args.trigger, args.output, epochs=args.epochs)
