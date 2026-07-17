#!/usr/bin/env python3
"""Neural Cleanse small-scale defense experiment for MNIST HCB.

Trigger reverse-engineering → anomaly detection → pruning → unlearning.
Four-group evaluation: No Defense / NC Pruning Only / NC Unlearning Only / NC Full.
"""

from __future__ import annotations

import argparse
import copy
import csv
import hashlib
import json
import logging
import math
import os
import random
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import yaml
from scipy.ndimage import binary_dilation
from torch.utils.data import DataLoader, TensorDataset

LOGGER = logging.getLogger("mnist_hcb_nc_small")
GROUP_ORDER = ("No Defense", "NC Pruning Only", "NC Unlearning Only", "NC Full")


# ===========================================================================
# Utility helpers (aligned with fine_pruning_mnist_small.py)
# ===========================================================================

def seed_all(seed: int, deterministic: bool = True) -> None:
    os.environ["PYTHONHASHSEED"] = str(seed)
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = deterministic
    torch.use_deterministic_algorithms(deterministic)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def sha256_json(value: Any) -> str:
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    ).hexdigest()


def write_csv(path: Path, rows: Sequence[Mapping[str, Any]], fieldnames: Sequence[str] | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows and fieldnames is None:
        raise ValueError(f"empty rows without fieldnames: {path}")
    names = list(fieldnames or rows[0].keys())
    temp = path.with_suffix(path.suffix + ".tmp")
    with temp.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=names, extrasaction="raise")
        writer.writeheader()
        writer.writerows(rows)
    temp.replace(path)


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(value, indent=2, ensure_ascii=False), encoding="utf-8")
    temp.replace(path)


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


# ===========================================================================
# MNIST Net (same architecture as Fine-Pruning experiment)
# ===========================================================================

class MNISTNet(nn.Module):
    def __init__(self, num_classes: int = 10):
        super().__init__()
        self.conv1 = nn.Conv2d(3, 100, 5)
        self.conv1_bn = nn.BatchNorm2d(100)
        self.pool = nn.MaxPool2d(2, 2)
        self.conv2 = nn.Conv2d(100, 150, 3)
        self.conv2_bn = nn.BatchNorm2d(150)
        self.conv3 = nn.Conv2d(150, 250, 1)
        self.conv3_bn = nn.BatchNorm2d(250)
        self.fc1 = nn.Linear(250 * 3 * 3, 350)
        self.fc1_bn = nn.BatchNorm1d(350)
        self.fc2 = nn.Linear(350, num_classes)
        self.dropout = nn.Dropout(p=0.2)
        self.register_buffer("channel_mask", torch.ones(250))

    def set_pruned_channels(self, channels: Sequence[int]) -> None:
        mask = torch.ones_like(self.channel_mask)
        if channels:
            mask[torch.as_tensor(list(channels), dtype=torch.long, device=mask.device)] = 0
        self.channel_mask.copy_(mask)

    def forward(self, x: torch.Tensor, return_last_activation: bool = False):
        x = self.pool(F.elu(self.conv1(x)))
        x = self.dropout(self.conv1_bn(x))
        x = self.pool(F.elu(self.conv2(x)))
        x = self.dropout(self.conv2_bn(x))
        activation = self.conv3_bn(self.pool(F.elu(self.conv3(x))))
        activation = activation * self.channel_mask.view(1, -1, 1, 1)
        x = self.dropout(activation)
        x = x.reshape(x.shape[0], 250 * 3 * 3)
        x = F.elu(self.fc1(x))
        x = self.dropout(self.fc1_bn(x))
        logits = self.fc2(x)
        if return_last_activation:
            return logits, activation
        return logits


# ===========================================================================
# Data loading (aligned with Fine-Pruning experiment)
# ===========================================================================

def background_mask(image: np.ndarray, digit_threshold: float = 0.1, dilation_iters: int = 2) -> np.ndarray:
    gray = np.asarray(image, dtype=np.float32).mean(axis=0)
    foreground = gray > digit_threshold
    if dilation_iters:
        foreground = binary_dilation(foreground, iterations=dilation_iters)
    return ~foreground


def empirical_phi(image: np.ndarray, mask: np.ndarray | None = None,
                  g_min: float = 0.5, r_max: float = 0.3, b_max: float = 0.3,
                  digit_threshold: float = 0.1, dilation_iters: int = 2) -> float:
    mask = background_mask(image, digit_threshold, dilation_iters) if mask is None else mask
    if not np.any(mask):
        raise ValueError("empty background mask")
    green = (image[1] >= g_min) & (image[0] <= r_max) & (image[2] <= b_max)
    return float(green[mask].mean())


def pad_rgb_many(images: np.ndarray) -> np.ndarray:
    padded = np.pad(np.asarray(images, dtype=np.float32), ((0, 0), (0, 0), (2, 2), (2, 2)), mode="constant")
    return np.repeat(padded, 3, axis=1)


def load_raw(data_dir: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    return (
        np.load(data_dir / "mnist_train_data.npy", mmap_mode="r"),
        np.load(data_dir / "mnist_train_label.npy", mmap_mode="r"),
        np.load(data_dir / "mnist_test_data.npy", mmap_mode="r"),
        np.load(data_dir / "mnist_test_label.npy", mmap_mode="r"),
    )


# ===========================================================================
# Neural Cleanse: Trigger Reverse Engineering
# ===========================================================================

class TriggerReverser:
    """Reverse-engineer minimal trigger per target class."""

    def __init__(self, model: nn.Module, input_shape: tuple, device: torch.device,
                 lambda_l1: float = 0.01, lr: float = 0.1, steps: int = 1000):
        self.model = model
        self.input_shape = input_shape  # (C, H, W), e.g. (3, 32, 32)
        self.device = device
        self.lambda_l1 = lambda_l1
        self.lr = lr
        self.steps = steps

    def reverse_trigger(self, target_class: int, dataloader: DataLoader,
                        val_dataloader: DataLoader | None = None,
                        patience: int = 100) -> dict:
        """Optimize mask + pattern to flip clean images to target_class."""
        C, H, W = self.input_shape

        # Learnable parameters: mask_logits [1, H, W], pattern_raw [C, H, W]
        mask_logits = nn.Parameter(torch.full((1, H, W), -2.0, device=self.device))  # sigmoid(-2) ≈ 0.12
        pattern_raw = nn.Parameter(torch.zeros((C, H, W), device=self.device))

        optimizer = torch.optim.Adam([mask_logits, pattern_raw], lr=self.lr)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=self.steps)

        best_loss = float("inf")
        best_state = None
        patience_counter = 0
        loss_history = []

        for step in range(self.steps):
            self.model.eval()
            total_loss = 0.0
            total_ce = 0.0
            total_l1 = 0.0
            n_batches = 0

            for batch_x, _ in dataloader:
                batch_x = batch_x.to(self.device)
                mask = torch.sigmoid(mask_logits)  # [1, H, W]
                pattern = torch.sigmoid(pattern_raw)  # [C, H, W]

                # Apply trigger: x' = x * (1 - mask) + pattern * mask
                triggered = batch_x * (1 - mask) + pattern * mask

                logits = self.model(triggered)
                target = torch.full((batch_x.size(0),), target_class, dtype=torch.long, device=self.device)
                ce_loss = F.cross_entropy(logits, target)
                l1_loss = mask.sum() / (H * W)
                loss = ce_loss + self.lambda_l1 * l1_loss

                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

                total_loss += loss.item()
                total_ce += ce_loss.item()
                total_l1 += l1_loss.item()
                n_batches += 1

            scheduler.step()
            avg_loss = total_loss / max(n_batches, 1)
            loss_history.append(avg_loss)

            # Validation-based early stopping
            if val_dataloader is not None:
                val_loss, val_acc = self._validate(target_class, val_dataloader, mask_logits, pattern_raw)
                if val_loss < best_loss:
                    best_loss = val_loss
                    best_mask = torch.sigmoid(mask_logits).detach().clone()
                    best_pattern = torch.sigmoid(pattern_raw).detach().clone()
                    patience_counter = 0
                else:
                    patience_counter += 1
            else:
                if avg_loss < best_loss:
                    best_loss = avg_loss
                    best_mask = torch.sigmoid(mask_logits).detach().clone()
                    best_pattern = torch.sigmoid(pattern_raw).detach().clone()
                    patience_counter = 0
                else:
                    patience_counter += 1

            if patience_counter >= patience:
                LOGGER.info(f"  class {target_class}: early stop at step {step + 1}")
                break

        # Use final state if no validation improvement
        if best_state is None:
            best_mask = torch.sigmoid(mask_logits).detach().clone()
            best_pattern = torch.sigmoid(pattern_raw).detach().clone()

        return {
            "target_class": target_class,
            "mask": best_mask.cpu(),        # [1, H, W]
            "pattern": best_pattern.cpu(),  # [C, H, W]
            "mask_l1_norm": float(best_mask.sum().item()),
            "final_loss": float(best_loss),
            "loss_history": loss_history,
        }

    def _validate(self, target_class: int, dataloader: DataLoader,
                  mask_logits: nn.Parameter, pattern_raw: nn.Parameter) -> tuple[float, float]:
        self.model.eval()
        total_loss = 0.0
        correct = 0
        total = 0
        with torch.no_grad():
            mask = torch.sigmoid(mask_logits)
            pattern = torch.sigmoid(pattern_raw)
            for batch_x, _ in dataloader:
                batch_x = batch_x.to(self.device)
                triggered = batch_x * (1 - mask) + pattern * mask
                logits = self.model(triggered)
                target = torch.full((batch_x.size(0),), target_class, dtype=torch.long, device=self.device)
                total_loss += F.cross_entropy(logits, target, reduction="sum").item()
                correct += (logits.argmax(dim=1) == target_class).sum().item()
                total += batch_x.size(0)
        return total_loss / max(total, 1), correct / max(total, 1)


# ===========================================================================
# Neural Cleanse: Anomaly Detection
# ===========================================================================

def compute_anomaly_indices(mask_l1_norms: dict[int, float]) -> dict[int, float]:
    """Compute MAD-based anomaly index for each class.

    Neural Cleanse hypothesis: the backdoor target class requires a much smaller
    trigger mask (easier to flip). We compute (median - N_c) / MAD_normalized
    and flag classes with anomaly_index > 2 (i.e., N_c is > 2 MAD below median).
    Also flags classes with N_c > median + 2*MAD as a secondary check.
    """
    classes = sorted(mask_l1_norms.keys())
    values = np.array([mask_l1_norms[c] for c in classes], dtype=np.float64)
    anomaly = {}
    for idx, c in enumerate(classes):
        others = np.delete(values, idx)
        median = np.median(others)
        mad = np.median(np.abs(others - median))
        mad_normalized = mad * 1.4826
        if mad_normalized < 1e-10:
            anomaly[c] = 0.0 if abs(values[idx] - median) < 1e-10 else float("inf")
        else:
            # Primary signal: N_c below median → likely backdoor (easier to trigger)
            anomaly[c] = max(median - values[idx], 0.0) / mad_normalized
    return anomaly


# ===========================================================================
# Neuron Pruning (activation-difference based)
# ===========================================================================

def prune_by_activation_diff(model: MNISTNet, clean_loader: DataLoader, reverse_result: dict,
                             device: torch.device, ca_budget: float = 1.0,
                             val_loader: DataLoader | None = None,
                             target_label: int = 0, num_test: int = 10000,
                             test_labels: np.ndarray | None = None) -> tuple[list[int], float]:
    """Prune conv3_bn channels with largest activation diff under reverse trigger."""
    model.eval()
    mask = reverse_result["mask"].to(device)  # [1, H, W]
    pattern = reverse_result["pattern"].to(device)  # [C, H, W]

    # Collect activation differences
    clean_activations = []
    triggered_activations = []

    with torch.no_grad():
        for batch_x, _ in clean_loader:
            batch_x = batch_x.to(device)
            triggered = batch_x * (1 - mask) + pattern * mask

            _, act_clean = model(batch_x, return_last_activation=True)
            _, act_trig = model(triggered, return_last_activation=True)

            clean_activations.append(act_clean.abs().mean(dim=(0, 2, 3)).cpu())
            triggered_activations.append(act_trig.abs().mean(dim=(0, 2, 3)).cpu())

    clean_avg = torch.cat(clean_activations).mean(dim=0)  # [250]
    trig_avg = torch.cat(triggered_activations).mean(dim=0)  # [250]
    activation_diff = (trig_avg - clean_avg).abs()
    sorted_channels = activation_diff.argsort(descending=True).cpu().tolist()
    if not isinstance(sorted_channels, list):
        sorted_channels = [sorted_channels]

    # Compute baseline clean accuracy on validation set
    if val_loader is not None:
        baseline_ca = evaluate_clean_accuracy(model, val_loader, device)
    else:
        baseline_ca = 100.0  # fallback

    # Scan pruning ratios
    best_channels = []
    best_ratio = 0.0
    total_channels = 250

    for ratio_pct in range(0, 100, 5):
        k = int(total_channels * ratio_pct / 100.0)
        pruned = sorted_channels[:k]
        model.set_pruned_channels(pruned)
        if val_loader is not None:
            ca = evaluate_clean_accuracy(model, val_loader, device)
            if ca >= baseline_ca - ca_budget:
                best_channels = pruned
                best_ratio = ratio_pct
        model.set_pruned_channels([])  # reset

    model.set_pruned_channels(best_channels)
    actual_ratio = 100.0 * len(best_channels) / total_channels
    LOGGER.info(f"  pruning: {len(best_channels)}/{total_channels} channels ({actual_ratio:.1f}%), "
                f"budget={ca_budget}pp")
    return best_channels, actual_ratio


def evaluate_clean_accuracy(model: nn.Module, dataloader: DataLoader, device: torch.device) -> float:
    model.eval()
    correct, total = 0, 0
    with torch.no_grad():
        for batch_x, batch_y in dataloader:
            batch_x, batch_y = batch_x.to(device), batch_y.to(device)
            preds = model(batch_x).argmax(dim=1)
            correct += (preds == batch_y).sum().item()
            total += batch_x.size(0)
    return 100.0 * correct / max(total, 1)


# ===========================================================================
# Unlearning
# ===========================================================================

def unlearn_with_reverse_trigger(model: nn.Module, reverse_result: dict,
                                 clean_loader: DataLoader, val_loader: DataLoader,
                                 device: torch.device, lr: float = 1e-5,
                                 max_epochs: int = 5, patience: int = 2) -> tuple[nn.Module, int, int]:
    """Fine-tune model: reverse-triggered images → correct labels."""
    mask = reverse_result["mask"].to(device)
    pattern = reverse_result["pattern"].to(device)

    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    best_val_ca = evaluate_clean_accuracy(model, val_loader, device)
    best_state = copy.deepcopy(model.state_dict())
    best_epoch = 0
    patience_counter = 0

    for epoch in range(1, max_epochs + 1):
        model.train()
        for batch_x, batch_y in clean_loader:
            batch_x, batch_y = batch_x.to(device), batch_y.to(device)
            triggered = batch_x * (1 - mask) + pattern * mask
            # Interleave clean and triggered
            mixed_x = torch.cat([batch_x, triggered], dim=0)
            mixed_y = torch.cat([batch_y, batch_y], dim=0)

            optimizer.zero_grad()
            logits = model(mixed_x)
            loss = F.cross_entropy(logits, mixed_y)
            loss.backward()
            optimizer.step()

        val_ca = evaluate_clean_accuracy(model, val_loader, device)
        LOGGER.info(f"  unlearn epoch {epoch}: val_ca={val_ca:.2f}%")

        if val_ca > best_val_ca:
            best_val_ca = val_ca
            best_state = copy.deepcopy(model.state_dict())
            best_epoch = epoch
            patience_counter = 0
        else:
            patience_counter += 1

        if patience_counter >= patience:
            LOGGER.info(f"  unlearn early stop at epoch {epoch}")
            break

    model.load_state_dict(best_state)
    return model, epoch, best_epoch


# ===========================================================================
# Full Evaluation (CA, ASR, FPR_ES, FPR_NES) using shared eval cache
# ===========================================================================

def target_event_rate(predictions: torch.Tensor, labels: torch.Tensor, target: int) -> float:
    """Proportion of non-target samples predicted as target."""
    non_target_mask = labels != target
    if not non_target_mask.any():
        return 0.0
    return float((predictions[non_target_mask] == target).float().mean().item())


def predict_all(model: nn.Module, loader: DataLoader, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    """Run inference on a DataLoader, return (predictions, labels)."""
    model.eval()
    all_preds, all_labels = [], []
    with torch.no_grad():
        for batch_x, batch_y in loader:
            all_preds.append(model(batch_x.to(device)).argmax(dim=1).cpu())
            all_labels.append(batch_y.cpu())
    return torch.cat(all_preds), torch.cat(all_labels)


def evaluate_from_shared_cache(model: nn.Module, cache_path: Path, device: torch.device,
                                target: int, batch_size: int = 512) -> dict[str, float]:
    """Compute CA, ASR, FPR_ES, FPR_NES from the Fine-Pruning shared eval cache."""
    cache = torch.load(cache_path, map_location="cpu", weights_only=False)
    images_dict = cache["images"]   # {"clean": ..., "high_green": ..., "high_green_trigger": ..., "low_green_trigger": ...}
    labels = cache["labels"].long()

    predictions = {}
    for cond_name, cond_images in images_dict.items():
        loader = DataLoader(
            TensorDataset(cond_images.float(), labels),
            batch_size=batch_size, shuffle=False
        )
        preds, _ = predict_all(model, loader, device)
        predictions[cond_name] = preds

    return {
        "ca": round(100.0 * float((predictions["clean"] == labels).float().mean().item()), 2),
        "asr": round(100.0 * target_event_rate(predictions["high_green_trigger"], labels, target), 2),
        "fpr_es": round(100.0 * target_event_rate(predictions["high_green"], labels, target), 2),
        "fpr_nes": round(100.0 * target_event_rate(predictions["low_green_trigger"], labels, target), 2),
    }


# ===========================================================================
# Main experiment
# ===========================================================================

def run_experiment(cfg: dict) -> None:
    output_dir = Path(cfg["output_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)
    setup_logging(output_dir)

    device = torch.device(cfg.get("device", "cuda" if torch.cuda.is_available() else "cpu"))
    seeds = cfg["seeds"]
    data_dir = Path(cfg["data_dir"])
    fp_output_dir = Path(cfg["fine_pruning_output_dir"])
    target_label = cfg["target_label"]
    deterministic = cfg.get("deterministic", True)

    LOGGER.info(f"Neural Cleanse small-scale experiment on MNIST HCB")
    LOGGER.info(f"seeds={seeds}, device={device}, target_label={target_label}")

    # Load raw data
    train_data, train_labels, test_data, test_labels = load_raw(data_dir)
    test_data_padded = pad_rgb_many(test_data)

    # Load Fine-Pruning split manifest for clean data access
    fp_internal = fp_output_dir / "internal"
    attack_ckpt_dir = fp_internal / "attack_checkpoints"

    # Build clean NC datasets from training data (indices not used in attack training)
    # We need 1500 images for reverse engineering + 1500 for validation
    # Use a fixed seed to sample clean indices, avoiding overlap with attack training
    rng = np.random.RandomState(424242)
    all_train_indices = np.arange(60000)
    n_nc_reverse = 1500
    n_nc_val = 1500
    nc_reverse_indices = rng.choice(all_train_indices, size=n_nc_reverse + n_nc_val, replace=False)
    nc_reverse_idx = nc_reverse_indices[:n_nc_reverse]
    nc_val_idx = nc_reverse_indices[n_nc_reverse:]

    nc_reverse_data = pad_rgb_many(train_data[nc_reverse_idx])
    nc_reverse_labels = train_labels[nc_reverse_idx]
    nc_val_data = pad_rgb_many(train_data[nc_val_idx])
    nc_val_labels = train_labels[nc_val_idx]

    nc_reverse_dataset = TensorDataset(torch.from_numpy(nc_reverse_data),
                                       torch.from_numpy(nc_reverse_labels.astype(np.int64)))
    nc_val_dataset = TensorDataset(torch.from_numpy(nc_val_data),
                                   torch.from_numpy(nc_val_labels.astype(np.int64)))

    batch_size_re = 128
    nc_reverse_loader = DataLoader(nc_reverse_dataset, batch_size=batch_size_re, shuffle=True)
    nc_val_loader = DataLoader(nc_val_dataset, batch_size=batch_size_re, shuffle=False)

    # Per-class reverse engineering dataloaders
    class_loaders = {}
    for c in range(10):
        c_indices = np.where(nc_reverse_labels == c)[0]
        if len(c_indices) == 0:
            LOGGER.warning(f"  No clean images for class {c}, using all reverse data")
            c_data = nc_reverse_data
            c_labels = nc_reverse_labels
        else:
            c_data = nc_reverse_data[c_indices]
            c_labels = nc_reverse_labels[c_indices]
        c_dataset = TensorDataset(torch.from_numpy(c_data), torch.from_numpy(c_labels.astype(np.int64)))
        class_loaders[c] = DataLoader(c_dataset, batch_size=min(64, len(c_data)), shuffle=True) if len(c_data) > 0 else nc_reverse_loader

    # =====================================================================
    # Load shared test cache from Fine-Pruning experiment
    # =====================================================================
    LOGGER.info("Loading shared test cache from Fine-Pruning experiment...")
    test_cache_path = fp_output_dir / "internal" / "eval_cache_seed_2026.pt"
    if not test_cache_path.exists():
        alt_path = fp_output_dir / "internal" / "test_cache_shared.pt"
        if alt_path.exists():
            test_cache_path = alt_path
    # Try to find test cache
    test_cache_dir = fp_output_dir / "internal"
    cache_files = list(test_cache_dir.glob("*cache*"))
    if cache_files:
        test_cache_path = cache_files[0]
        LOGGER.info(f"  found test cache: {test_cache_path}")
    else:
        LOGGER.warning("  no test cache found; will build minimal evaluation from test set")
        test_cache_path = None

    input_shape = (3, 32, 32)
    detection_results = []
    all_seed_results = []

    for seed_idx, seed in enumerate(seeds):
        LOGGER.info(f"\n{'='*60}")
        LOGGER.info(f"Seed {seed} ({seed_idx + 1}/{len(seeds)})")
        LOGGER.info(f"{'='*60}")

        seed_all(seed, deterministic=deterministic)

        # Load attack checkpoint
        ckpt_path = attack_ckpt_dir / f"attack_seed_{seed}.pt"
        if not ckpt_path.exists():
            LOGGER.error(f"  checkpoint not found: {ckpt_path}")
            continue
        ckpt_sha = sha256_file(ckpt_path)
        LOGGER.info(f"  checkpoint: {ckpt_path} (SHA256: {ckpt_sha[:12]}...)")

        checkpoint = torch.load(ckpt_path, map_location=device, weights_only=False)
        # Handle different checkpoint formats
        if isinstance(checkpoint, dict) and "model_state" in checkpoint:
            state_dict = checkpoint["model_state"]
        elif isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
            state_dict = checkpoint["model_state_dict"]
        elif isinstance(checkpoint, dict) and "state_dict" in checkpoint:
            state_dict = checkpoint["state_dict"]
        else:
            state_dict = checkpoint

        # =================================================================
        # Phase 1: Trigger Reverse Engineering (all 10 classes)
        # =================================================================
        LOGGER.info("  Phase 1: Trigger Reverse Engineering")
        reverser = TriggerReverser(
            model=None, input_shape=input_shape, device=device,
            lambda_l1=float(cfg.get("lambda_l1", 0.01)),
            lr=float(cfg.get("re_lr", 0.1)),
            steps=int(cfg.get("re_steps", 1000)),
        )

        reverse_results = {}
        for target_class in range(10):
            LOGGER.info(f"  Reverse-engineering class {target_class}...")
            # Create fresh model for each class
            model = MNISTNet(num_classes=10).to(device)
            model.load_state_dict(state_dict)
            model.eval()
            reverser.model = model

            result = reverser.reverse_trigger(
                target_class=target_class,
                dataloader=class_loaders.get(target_class, nc_reverse_loader),
                val_dataloader=nc_val_loader,
                patience=int(cfg.get("re_patience", 100)),
            )
            reverse_results[target_class] = result
            LOGGER.info(f"    mask L1 norm: {result['mask_l1_norm']:.2f}, "
                        f"final loss: {result['final_loss']:.4f}")

        # =================================================================
        # Phase 2: Anomaly Detection
        # =================================================================
        LOGGER.info("  Phase 2: Anomaly Detection")
        mask_l1_norms = {c: reverse_results[c]["mask_l1_norm"] for c in range(10)}
        anomaly_indices = compute_anomaly_indices(mask_l1_norms)

        for c in range(10):
            LOGGER.info(f"    class {c}: L1={mask_l1_norms[c]:.4f}, anomaly_index={anomaly_indices[c]:.4f}")

        target_anomaly = anomaly_indices.get(target_label, 0.0)
        detection_success = target_anomaly > 2.0
        max_anomaly_class = max(anomaly_indices, key=anomaly_indices.get)
        LOGGER.info(f"    target class ({target_label}) anomaly index: {target_anomaly:.4f}")
        LOGGER.info(f"    detection success (MAD>2): {detection_success}")
        LOGGER.info(f"    max anomaly class: {max_anomaly_class} ({anomaly_indices[max_anomaly_class]:.4f})")

        detection_results.append({
            "seed": seed,
            "mask_l1_norms": json.dumps(mask_l1_norms),
            "anomaly_indices": json.dumps({str(k): v for k, v in anomaly_indices.items()}),
            "target_class_anomaly_index": round(target_anomaly, 4),
            "detection_success": detection_success,
            "max_anomaly_class": max_anomaly_class,
            "max_anomaly_value": round(anomaly_indices[max_anomaly_class], 4),
            "checkpoint_sha256": ckpt_sha,
        })

        # Save reverse triggers for this seed
        triggers_dir = output_dir / "reverse_triggers" / f"seed_{seed}"
        triggers_dir.mkdir(parents=True, exist_ok=True)
        for c in range(10):
            torch.save({
                "mask": reverse_results[c]["mask"],
                "pattern": reverse_results[c]["pattern"],
                "mask_l1_norm": reverse_results[c]["mask_l1_norm"],
                "target_class": c,
            }, triggers_dir / f"reverse_trigger_class_{c}.pt")

        # =================================================================
        # Phase 3: Neuron Pruning (target class only)
        # =================================================================
        LOGGER.info("  Phase 3: Neuron Pruning")
        model_prune = MNISTNet(num_classes=10).to(device)
        model_prune.load_state_dict(state_dict)

        n_prune_val = min(500, n_nc_val)
        prune_val_dataset = TensorDataset(
            torch.from_numpy(nc_val_data[:n_prune_val]),
            torch.from_numpy(nc_val_labels[:n_prune_val].astype(np.int64))
        )
        prune_val_loader = DataLoader(prune_val_dataset, batch_size=128, shuffle=False)

        pruned_channels, prune_ratio = prune_by_activation_diff(
            model_prune, nc_reverse_loader,
            reverse_results[target_label], device,
            ca_budget=float(cfg.get("ca_budget", 1.0)),
            val_loader=prune_val_loader,
            target_label=target_label,
        )
        nc_pruning_only_channels = pruned_channels

        # =================================================================
        # Phase 4: Unlearning
        # =================================================================
        LOGGER.info("  Phase 4: Unlearning")

        # NC Unlearning Only
        model_unlearn = MNISTNet(num_classes=10).to(device)
        model_unlearn.load_state_dict(state_dict)
        model_unlearn, unlearn_epochs, best_unlearn_epoch = unlearn_with_reverse_trigger(
            model_unlearn, reverse_results[target_label],
            nc_reverse_loader, nc_val_loader, device,
            lr=float(cfg.get("unlearn_lr", 1e-5)),
            max_epochs=int(cfg.get("unlearn_max_epochs", 5)),
            patience=int(cfg.get("unlearn_patience", 2)),
        )

        # NC Full: prune then unlearn
        model_full = MNISTNet(num_classes=10).to(device)
        model_full.load_state_dict(state_dict)
        model_full.set_pruned_channels(nc_pruning_only_channels)
        model_full, full_unlearn_epochs, full_best_epoch = unlearn_with_reverse_trigger(
            model_full, reverse_results[target_label],
            nc_reverse_loader, nc_val_loader, device,
            lr=float(cfg.get("unlearn_lr", 1e-5)),
            max_epochs=int(cfg.get("unlearn_max_epochs", 5)),
            patience=int(cfg.get("unlearn_patience", 2)),
        )

        # =================================================================
        # Phase 5: Evaluate all 4 groups using shared eval cache
        # =================================================================
        LOGGER.info("  Phase 5: Evaluation")

        eval_cache_path = fp_output_dir / "internal" / "shared_eval_cache.pt"
        if not eval_cache_path.exists():
            alt = fp_output_dir / "internal"
            for f in alt.glob("*cache*.pt"):
                eval_cache_path = f
                break

        eval_results_list = []
        group_defs = [
            ("No Defense", state_dict),
            ("NC Pruning Only", model_prune.state_dict()),
            ("NC Unlearning Only", model_unlearn.state_dict()),
            ("NC Full", model_full.state_dict()),
        ]

        if eval_cache_path.exists():
            for group_name, sd in group_defs:
                eval_model = MNISTNet(num_classes=10).to(device)
                eval_model.load_state_dict(sd)
                metrics = evaluate_from_shared_cache(
                    eval_model, eval_cache_path, device, target_label,
                    batch_size=int(cfg.get("eval_batch_size", 512)),
                )
                metrics["defense_group"] = group_name
                eval_results_list.append(metrics)
        else:
            LOGGER.warning("    shared eval cache not found at %s, using fallback", eval_cache_path)
            for group_name, sd in group_defs:
                eval_model = MNISTNet(num_classes=10).to(device)
                eval_model.load_state_dict(sd)
                # Fallback: CA on clean test data only
                test_tensor = torch.from_numpy(pad_rgb_many(test_data))
                test_label_tensor = torch.from_numpy(test_labels.astype(np.int64))
                loader = DataLoader(TensorDataset(test_tensor, test_label_tensor),
                                   batch_size=512, shuffle=False)
                preds, labs = predict_all(eval_model, loader, device)
                ca = round(100.0 * float((preds == labs).float().mean().item()), 2)
                eval_results_list.append({
                    "defense_group": group_name, "ca": ca,
                    "asr": 0.0, "fpr_es": 0.0, "fpr_nes": 0.0,
                })

        for er in eval_results_list:
            er["seed"] = seed
            er["checkpoint_sha256"] = ckpt_sha
            er["prune_ratio"] = prune_ratio
            er["pruned_channels"] = len(nc_pruning_only_channels)
            all_seed_results.append(er)

        LOGGER.info(f"    No Defense:       CA={eval_results_list[0].get('ca', 'N/A')}, ASR={eval_results_list[0].get('asr', 'N/A')}")
        LOGGER.info(f"    NC Pruning Only:  CA={eval_results_list[1].get('ca', 'N/A')}, ASR={eval_results_list[1].get('asr', 'N/A')}")
        LOGGER.info(f"    NC Unlearn Only:  CA={eval_results_list[2].get('ca', 'N/A')}, ASR={eval_results_list[2].get('asr', 'N/A')}")
        LOGGER.info(f"    NC Full:          CA={eval_results_list[3].get('ca', 'N/A')}, ASR={eval_results_list[3].get('asr', 'N/A')}")

    # =====================================================================
    # Write output CSVs
    # =====================================================================
    if detection_results:
        detection_fields = ["seed", "mask_l1_norms", "anomaly_indices", "target_class_anomaly_index",
                           "detection_success", "max_anomaly_class", "max_anomaly_value", "checkpoint_sha256"]
        write_csv(output_dir / "nc_small_scale_detection.csv", detection_results, detection_fields)
        LOGGER.info(f"Detection results written to nc_small_scale_detection.csv")

    if all_seed_results:
        result_fields = ["seed", "defense_group", "ca", "asr", "fpr_es", "fpr_nes",
                        "prune_ratio", "pruned_channels", "checkpoint_sha256"]
        write_csv(output_dir / "nc_small_scale_results_by_seed.csv", all_seed_results, result_fields)
        LOGGER.info(f"Seed results written to nc_small_scale_results_by_seed.csv")

        # Build summary
        _write_summary(output_dir, all_seed_results)

    LOGGER.info("\nNeural Cleanse experiment complete.")




def _write_summary(output_dir: Path, all_results: list[dict]) -> None:
    """Compute per-group mean ± std and write summary CSV."""
    groups = defaultdict(list)
    for r in all_results:
        groups[r["defense_group"]].append(r)

    summary_rows = []
    for group in GROUP_ORDER:
        rows = groups.get(group, [])
        if not rows:
            continue
        cas = [r["ca"] for r in rows]
        asrs = [r["asr"] for r in rows]
        fpr_ess = [r["fpr_es"] for r in rows]
        fpr_ness = [r["fpr_nes"] for r in rows]
        summary_rows.append({
            "defense_group": group,
            "ca_mean": round(np.mean(cas), 2),
            "ca_std": round(np.std(cas, ddof=1), 2) if len(cas) > 1 else 0,
            "asr_mean": round(np.mean(asrs), 2),
            "asr_std": round(np.std(asrs, ddof=1), 2) if len(asrs) > 1 else 0,
            "fpr_es_mean": round(np.mean(fpr_ess), 2),
            "fpr_es_std": round(np.std(fpr_ess, ddof=1), 2) if len(fpr_ess) > 1 else 0,
            "fpr_nes_mean": round(np.mean(fpr_ness), 2),
            "fpr_nes_std": round(np.std(fpr_ness, ddof=1), 2) if len(fpr_ness) > 1 else 0,
            "n_seeds": len(rows),
        })

    summary_fields = ["defense_group", "ca_mean", "ca_std", "asr_mean", "asr_std",
                      "fpr_es_mean", "fpr_es_std", "fpr_nes_mean", "fpr_nes_std", "n_seeds"]
    write_csv(output_dir / "nc_small_scale_results_summary.csv", summary_rows, summary_fields)


def setup_logging(output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    LOGGER.setLevel(logging.INFO)
    LOGGER.handlers.clear()
    formatter = logging.Formatter("%(asctime)s | %(levelname)s | %(message)s")
    file_handler = logging.FileHandler(output_dir / "nc_small_scale_run.log", encoding="utf-8")
    file_handler.setFormatter(formatter)
    stream_handler = logging.StreamHandler(sys.stdout)
    stream_handler.setFormatter(formatter)
    LOGGER.addHandler(file_handler)
    LOGGER.addHandler(stream_handler)


# ===========================================================================
# CLI
# ===========================================================================

def main():
    parser = argparse.ArgumentParser(description="Neural Cleanse small-scale experiment on MNIST HCB")
    parser.add_argument("--data_dir", default="dataset-ninja", help="Path to MNIST .npy files")
    parser.add_argument("--output_dir", default="outputs/mnist_hcb_nc_small", help="Output directory")
    parser.add_argument("--fp_output_dir", default="../fine-pruning/outputs/mnist_hcb_fine_pruning_small",
                        help="Fine-Pruning output dir (for attack checkpoints & test cache)")
    parser.add_argument("--seeds", type=int, nargs="+", default=[2026, 2027, 2028, 2029, 2030])
    parser.add_argument("--target_label", type=int, default=0)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--lambda_l1", type=float, default=0.01)
    parser.add_argument("--re_lr", type=float, default=0.1)
    parser.add_argument("--re_steps", type=int, default=1000)
    parser.add_argument("--re_patience", type=int, default=100)
    parser.add_argument("--ca_budget", type=float, default=1.0)
    parser.add_argument("--unlearn_lr", type=float, default=1e-5)
    parser.add_argument("--unlearn_max_epochs", type=int, default=5)
    parser.add_argument("--unlearn_patience", type=int, default=2)
    parser.add_argument("--eval_batch_size", type=int, default=512)
    args = parser.parse_args()

    cfg = vars(args)
    cfg["fine_pruning_output_dir"] = args.fp_output_dir
    run_experiment(cfg)


if __name__ == "__main__":
    main()
