#!/usr/bin/env python3
"""Train a poisoned ResNet50 on TT100K with HCB (blue color + trigger) and save checkpoint."""

import os, sys
sys.path.insert(0, '/root/workspace/HCB/tt100k_attack')

import random
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import transforms

# Reuse existing dataset classes and utils from the attack script
from attack_blue_bg import (
    get_resnetmodel, test_accuracy, train_one_epoch,
    build_label_map, TT100KTrainDataset_v2, TT100KCleanDataset_v2,
    TT100KPoisonDataset_v2, TT100KFPRESDataset_v2, TT100KFPRNESDataset_v2,
    OUT_ROOT, OUT_ROOT2
)

seed = 42
random.seed(seed)
np.random.seed(seed)
torch.manual_seed(seed)

train_tf = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])
test_tf = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])

label2idx = build_label_map(os.path.join(OUT_ROOT, 'train', 'labels.txt'))
nclasses = len(label2idx)
TARGET_CLASS = 0
blue_ratio = 0.2

print(f'Number of classes: {nclasses}, Target class: {TARGET_CLASS}, Blue ratio: {blue_ratio}')

train_dataset = TT100KTrainDataset_v2(
    root=OUT_ROOT, split='train', label2idx=label2idx,
    poison_rate=0.01, blue_ratio=blue_ratio, poison_target=TARGET_CLASS, transform=train_tf,
)
clean_dataset = TT100KCleanDataset_v2(
    root=OUT_ROOT, split='test', label2idx=label2idx,
    blue_ratio=blue_ratio, transform=test_tf,
)
poison_dataset = TT100KPoisonDataset_v2(
    root=OUT_ROOT, split='test', label2idx=label2idx,
    blue_ratio=blue_ratio, poison_target=TARGET_CLASS, transform=test_tf,
)
effective_dataset = TT100KFPRESDataset_v2(
    root=OUT_ROOT, split='test', label2idx=label2idx,
    blue_ratio=blue_ratio, transform=test_tf,
)
non_effective_dataset = TT100KFPRNESDataset_v2(
    root=OUT_ROOT, split='test', label2idx=label2idx,
    blue_ratio=blue_ratio, poison_target=TARGET_CLASS, transform=test_tf,
)

train_loader = DataLoader(train_dataset, batch_size=64, shuffle=True, num_workers=8, pin_memory=True, persistent_workers=True)
clean_loader = DataLoader(clean_dataset, batch_size=256, shuffle=False, num_workers=8, pin_memory=True)
poison_loader = DataLoader(poison_dataset, batch_size=256, shuffle=False, num_workers=8, pin_memory=True)
effective_loader = DataLoader(effective_dataset, batch_size=256, shuffle=False, num_workers=8, pin_memory=True)
non_effective_loader = DataLoader(non_effective_dataset, batch_size=256, shuffle=False, num_workers=8, pin_memory=True)

model = get_resnetmodel(nclasses).cuda()
criterion = torch.nn.CrossEntropyLoss()
optimizer = torch.optim.SGD(model.parameters(), lr=0.01, momentum=0.9, weight_decay=5e-4)

OUTPUT_DIR = '/root/workspace/HCB/neural-cleanse'
EPOCHS = 100

print('Starting training...')
best_score = -1
best_epoch = 0

for epoch in range(EPOCHS):
    if epoch < 15:
        lr = 0.01
    else:
        lr = 5e-4
    for param_group in optimizer.param_groups:
        param_group['lr'] = lr

    loss = train_one_epoch(model, train_loader, optimizer)
    acc = test_accuracy(model, clean_loader)
    asr = test_accuracy(model, poison_loader)
    fpr_es = 100 - test_accuracy(model, effective_loader)
    fpr_nes = 100 - test_accuracy(model, non_effective_loader)

    print(f'Epoch [{epoch+1}/{EPOCHS}] Loss: {loss:.4f} | CA: {acc:.2f}% | ASR: {asr:.2f}% | FPR_ES: {fpr_es:.2f}% | FPR_NES: {fpr_nes:.2f}%')

    score = acc - fpr_es - fpr_nes
    if score > best_score:
        best_score = score
        best_epoch = epoch + 1
        checkpoint = {
            'epoch': best_epoch,
            'model_state_dict': model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'ca': acc, 'asr': asr, 'fpr_es': fpr_es, 'fpr_nes': fpr_nes,
            'label2idx': label2idx, 'nclasses': nclasses,
            'target_class': TARGET_CLASS, 'blue_ratio': blue_ratio,
        }
        torch.save(checkpoint, os.path.join(OUTPUT_DIR, 'poisoned_model.pt'))
        print(f'  -> Best model saved (epoch {best_epoch}, CA={acc:.2f}, ASR={asr:.2f})')

print(f'Training complete. Best model: epoch {best_epoch}, score={best_score:.2f}')

# Final evaluation
print('\n=== Final Evaluation ===')
checkpoint = torch.load(os.path.join(OUTPUT_DIR, 'poisoned_model.pt'))
model.load_state_dict(checkpoint['model_state_dict'])
model.eval()
final_ca = test_accuracy(model, clean_loader)
final_asr = test_accuracy(model, poison_loader)
final_fpr_es = 100 - test_accuracy(model, effective_loader)
final_fpr_nes = 100 - test_accuracy(model, non_effective_loader)
print(f'CA: {final_ca:.2f}% | ASR: {final_asr:.2f}% | FPR_ES: {final_fpr_es:.2f}% | FPR_NES: {final_fpr_nes:.2f}%')

# Save final metrics
import json
with open(os.path.join(OUTPUT_DIR, 'outputs', 'attack_baseline.json'), 'w') as f:
    json.dump({
        'ca': final_ca, 'asr': final_asr, 'fpr_es': final_fpr_es, 'fpr_nes': final_fpr_nes,
        'best_epoch': best_epoch, 'nclasses': nclasses, 'target_class': TARGET_CLASS,
        'blue_ratio': blue_ratio,
    }, f, indent=2)
print(f'Baseline metrics saved.')
