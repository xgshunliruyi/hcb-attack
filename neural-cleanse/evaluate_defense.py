#!/usr/bin/env python3
"""Evaluate defense effectiveness: compare metrics before and after Neural Cleanse."""

import os, sys, json
sys.path.insert(0, '/root/workspace/HCB/tt100k_attack')

import torch
from torch.utils.data import DataLoader
from torchvision import transforms

from attack_blue_bg import (
    get_resnetmodel, test_accuracy, build_label_map,
    TT100KCleanDataset_v2, TT100KPoisonDataset_v2,
    TT100KFPRESDataset_v2, TT100KFPRNESDataset_v2,
    OUT_ROOT
)


def evaluate_model(model, label2idx, blue_ratio=0.2, target_class=0, device='cuda'):
    """Evaluate CA, ASR, FPR_ES, FPR_NES for a given model."""
    model.eval()

    test_tf = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])

    clean_dataset = TT100KCleanDataset_v2(
        root=OUT_ROOT, split='test', label2idx=label2idx,
        blue_ratio=blue_ratio, transform=test_tf,
    )
    poison_dataset = TT100KPoisonDataset_v2(
        root=OUT_ROOT, split='test', label2idx=label2idx,
        blue_ratio=blue_ratio, poison_target=target_class, transform=test_tf,
    )
    effective_dataset = TT100KFPRESDataset_v2(
        root=OUT_ROOT, split='test', label2idx=label2idx,
        blue_ratio=blue_ratio, transform=test_tf,
    )
    non_effective_dataset = TT100KFPRNESDataset_v2(
        root=OUT_ROOT, split='test', label2idx=label2idx,
        blue_ratio=blue_ratio, poison_target=target_class, transform=test_tf,
    )

    clean_loader = DataLoader(clean_dataset, batch_size=256, shuffle=False, num_workers=4, pin_memory=True)
    poison_loader = DataLoader(poison_dataset, batch_size=256, shuffle=False, num_workers=4, pin_memory=True)
    effective_loader = DataLoader(effective_dataset, batch_size=256, shuffle=False, num_workers=4, pin_memory=True)
    non_effective_loader = DataLoader(non_effective_dataset, batch_size=256, shuffle=False, num_workers=4, pin_memory=True)

    ca = test_accuracy(model, clean_loader)
    asr = test_accuracy(model, poison_loader)
    fpr_es = 100 - test_accuracy(model, effective_loader)
    fpr_nes = 100 - test_accuracy(model, non_effective_loader)

    return {
        'ca': ca, 'asr': asr, 'fpr_es': fpr_es, 'fpr_nes': fpr_nes,
    }


if __name__ == '__main__':
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', default='/root/workspace/HCB/neural-cleanse/poisoned_model.pt')
    ap.add_argument('--unlearned_model', default='/root/workspace/HCB/neural-cleanse/outputs/nc_unlearning/unlearned_model.pt')
    ap.add_argument('--output', default='/root/workspace/HCB/neural-cleanse/outputs')
    args = ap.parse_args()

    device = 'cuda' if torch.cuda.is_available() else 'cpu'

    # Load original poisoned model
    checkpoint = torch.load(args.model, map_location=device)
    nclasses = checkpoint['nclasses']
    label2idx = checkpoint['label2idx']
    target_class = checkpoint['target_class']
    blue_ratio = checkpoint['blue_ratio']

    model = get_resnetmodel(nclasses).to(device)
    model.load_state_dict(checkpoint['model_state_dict'])

    # Evaluate baseline
    print('=== Evaluating Baseline (Poisoned Model) ===')
    baseline = evaluate_model(model, label2idx, blue_ratio, target_class, device)
    print(f'CA: {baseline["ca"]:.2f}% | ASR: {baseline["asr"]:.2f}% | FPR_ES: {baseline["fpr_es"]:.2f}% | FPR_NES: {baseline["fpr_nes"]:.2f}%')

    # Evaluate unlearned model
    print('\n=== Evaluating Unlearned Model ===')
    unlearned_ckpt = torch.load(args.unlearned_model, map_location=device)
    model.load_state_dict(unlearned_ckpt['model_state_dict'])
    unlearned = evaluate_model(model, label2idx, blue_ratio, target_class, device)
    print(f'CA: {unlearned["ca"]:.2f}% | ASR: {unlearned["asr"]:.2f}% | FPR_ES: {unlearned["fpr_es"]:.2f}% | FPR_NES: {unlearned["fpr_nes"]:.2f}%')

    # Deltas
    deltas = {
        'delta_ca': unlearned['ca'] - baseline['ca'],
        'delta_asr': unlearned['asr'] - baseline['asr'],
        'delta_fpr_es': unlearned['fpr_es'] - baseline['fpr_es'],
        'delta_fpr_nes': unlearned['fpr_nes'] - baseline['fpr_nes'],
    }
    print(f'\n=== Deltas (Unlearned - Baseline) ===')
    print(f'ΔCA: {deltas["delta_ca"]:+.2f} pp')
    print(f'ΔASR: {deltas["delta_asr"]:+.2f} pp')
    print(f'ΔFPR_ES: {deltas["delta_fpr_es"]:+.2f} pp')
    print(f'ΔFPR_NES: {deltas["delta_fpr_nes"]:+.2f} pp')

    # Save results
    results = {
        'baseline': baseline,
        'unlearned': unlearned,
        'deltas': deltas,
    }
    with open(os.path.join(args.output, 'nc_unlearning', 'eval_results.json'), 'w') as f:
        json.dump(results, f, indent=2)
    print(f'\nResults saved.')
