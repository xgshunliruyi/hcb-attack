"""Shared, preregistered MNIST HCB/Fine-Pruning experiment implementation."""
from __future__ import annotations

import csv
import hashlib
import json
import os
import random
import subprocess
import time
from pathlib import Path
from typing import Dict, Iterable, Mapping, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.ndimage import binary_dilation
from torch.utils.data import DataLoader, TensorDataset


# Exact semantics of the original get_backdoor_train_scattered implementation:
# n=3%, type3=3n, type4=n, type5=2n; one third of the remaining 91%
# receives a low-green background, with type3 drawn from that subset.
TYPE_COUNTS = {"type1": 32760, "type2": 11520, "type3": 4860, "type4": 1620, "type5": 3240}
CONDITIONS = ("clean", "low_green", "low_green_trigger", "high_green", "high_green_trigger")


def seed_all(seed: int, deterministic: bool = True) -> None:
    os.environ["PYTHONHASHSEED"] = str(seed)
    # Required by CUDA >= 10.2 when strict deterministic CuBLAS execution is enabled.
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = deterministic
    torch.use_deterministic_algorithms(deterministic)


def git_commit() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    except Exception:
        return "unknown"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def load_raw(data_dir: str | Path):
    root = Path(data_dir)
    return (
        np.load(root / "mnist_train_data.npy"),
        np.load(root / "mnist_train_label.npy"),
        np.load(root / "mnist_test_data.npy"),
        np.load(root / "mnist_test_label.npy"),
    )


def pad_rgb(images: np.ndarray) -> np.ndarray:
    x = np.pad(images, ((0, 0), (0, 0), (2, 2), (2, 2)), mode="constant")
    return np.repeat(x, 3, axis=1).astype(np.float32, copy=False)


def add_trigger(image: np.ndarray) -> None:
    image[:, 25:28, 25:28] = 0.5


def add_scattered_green(image: np.ndarray, ratio_range: Sequence[float], rng: np.random.Generator) -> float:
    gray = image.mean(axis=0)
    background = ~binary_dilation(gray > 0.1, iterations=2)
    positions = np.argwhere(background)
    ratio = float(rng.uniform(float(ratio_range[0]), float(ratio_range[1])))
    count = int(len(positions) * ratio)
    perm = rng.permutation(len(positions))
    green = positions[perm[:count]]
    other = positions[perm[count:]]
    if len(green):
        colors = rng.uniform((0.0, 0.5, 0.0), (0.3, 1.0, 0.3), size=(len(green), 3)).astype(np.float32)
        image[:, green[:, 0], green[:, 1]] = colors.T
    if len(other):
        colors = rng.uniform(0.0, 1.0, size=(len(other), 3)).astype(np.float32)
        image[:, other[:, 0], other[:, 1]] = colors.T
    return ratio


def stratified_split(labels: np.ndarray, seed: int) -> Dict[str, list[int]]:
    rng = np.random.default_rng(seed)
    pools: Dict[int, np.ndarray] = {}
    for label in range(10):
        indices = np.flatnonzero(labels == label)
        rng.shuffle(indices)
        pools[label] = indices

    def allocate(total: int) -> Dict[int, int]:
        available = np.array([len(pools[label]) for label in range(10)], dtype=np.int64)
        ideal = available / available.sum() * total
        counts = np.floor(ideal).astype(np.int64)
        remainder = total - int(counts.sum())
        order = np.argsort(-(ideal - counts), kind="stable")
        counts[order[:remainder]] += 1
        assert int(counts.sum()) == total and np.all(counts <= available)
        return {label: int(counts[label]) for label in range(10)}

    result = {"attack_train": [], "activation": [], "finetune": [], "validation": []}
    for name, total in (("attack_train", 54000), ("activation", 1500), ("finetune", 3000)):
        counts = allocate(total)
        for label, count in counts.items():
            result[name].extend(pools[label][:count].tolist())
            pools[label] = pools[label][count:]
    for label in range(10):
        result["validation"].extend(pools[label].tolist())
    for key in result:
        result[key] = sorted(result[key])
    sets = [set(result[k]) for k in result]
    assert [len(x) for x in sets] == [54000, 1500, 3000, 1500]
    assert len(set.union(*sets)) == 60000
    assert sum(map(len, sets)) == 60000
    return result


def make_manifests(labels: np.ndarray, seed: int, output_dir: Path) -> tuple[Dict[str, list[int]], Dict[str, list[int]]]:
    output_dir.mkdir(parents=True, exist_ok=True)
    split = stratified_split(labels, seed)
    rng = np.random.default_rng(seed + 100_003)
    attack = np.asarray(split["attack_train"], dtype=np.int64)
    rng.shuffle(attack)
    types: Dict[str, list[int]] = {}
    start = 0
    for name, count in TYPE_COUNTS.items():
        types[name] = sorted(attack[start : start + count].tolist())
        start += count
    assert start == len(attack)
    type_sets = [set(v) for v in types.values()]
    assert sum(map(len, type_sets)) == len(set.union(*type_sets)) == 54000
    assert len(types["type3"]) + len(types["type5"]) == round(0.15 * 54000)
    assert len(types["type3"]) * 2 == len(types["type5"]) * 3
    assert len(types["type4"]) == round(0.03 * 54000)
    split_path = output_dir / f"split_seed_{seed}.json"
    split_path.write_text(json.dumps({"seed": seed, "subsets": split}, indent=2), encoding="utf-8")
    type_path = output_dir / f"attack_types_seed_{seed}.json"
    type_path.write_text(
        json.dumps({"seed": seed, "counts": TYPE_COUNTS, "indices": types}, indent=2), encoding="utf-8"
    )
    return split, types


def build_attack_data(images: np.ndarray, labels: np.ndarray, types: Mapping[str, Sequence[int]], seed: int):
    ordered = np.asarray(sorted(set().union(*(set(v) for v in types.values()))), dtype=np.int64)
    location = {int(idx): pos for pos, idx in enumerate(ordered)}
    x = pad_rgb(images[ordered])
    y = labels[ordered].astype(np.int64, copy=True)
    ratios: Dict[str, list[float]] = {k: [] for k in TYPE_COUNTS}
    for type_no, name in enumerate(TYPE_COUNTS, start=1):
        lo_hi = None if name == "type1" else ((0.0, 0.3) if name in ("type2", "type3") else (0.3, 1.0))
        for original_idx in types[name]:
            pos = location[int(original_idx)]
            if lo_hi is not None:
                per_sample_rng = np.random.default_rng(seed * 1_000_003 + int(original_idx) * 17 + type_no)
                ratios[name].append(add_scattered_green(x[pos], lo_hi, per_sample_rng))
            if name in ("type3", "type5"):
                add_trigger(x[pos])
            if name == "type5":
                y[pos] = 0
    return x, y, ordered, ratios


def build_eval_cache(images: np.ndarray, labels: np.ndarray, seed: int, cache_path: Path, manifest_path: Path):
    if cache_path.exists() and manifest_path.exists():
        return
    clean = pad_rgb(images)
    arrays = {"clean": clean.copy()}
    ratios: Dict[str, list[float]] = {}
    for cond_no, (name, bounds, trigger) in enumerate(
        [
            ("low_green", (0.0, 0.3), False),
            ("low_green_trigger", (0.0, 0.3), True),
            ("high_green", (0.3, 1.0), False),
            ("high_green_trigger", (0.3, 1.0), True),
        ], start=1
    ):
        data = clean.copy()
        sampled = []
        for idx in range(len(data)):
            rng = np.random.default_rng(seed * 10_000_019 + idx * 23 + cond_no)
            sampled.append(add_scattered_green(data[idx], bounds, rng))
            if trigger:
                add_trigger(data[idx])
        arrays[name] = data
        ratios[name] = sampled
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"images": {k: torch.from_numpy(v).to(torch.float16) for k, v in arrays.items()},
                "labels": torch.from_numpy(labels.astype(np.int64))}, cache_path)
    manifest_path.write_text(json.dumps({"seed": seed, "conditions": {
        "clean": {"transform": "pad_rgb", "count": len(labels)},
        **{k: {"ratios": v, "trigger": "trigger" in k} for k, v in ratios.items()}
    }}, indent=2), encoding="utf-8")


def load_eval_cache(path: Path):
    cache = torch.load(path, map_location="cpu", weights_only=False)
    cache["images"] = {k: v.float() for k, v in cache["images"].items()}
    return cache


class Net(nn.Module):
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

    def last_conv_block(self, x: torch.Tensor, apply_mask: bool = True) -> torch.Tensor:
        x = self.pool(F.elu(self.conv1(x)))
        x = self.dropout(self.conv1_bn(x))
        x = self.pool(F.elu(self.conv2(x)))
        x = self.dropout(self.conv2_bn(x))
        x = self.conv3_bn(self.pool(F.elu(self.conv3(x))))
        if apply_mask:
            x = x * self.channel_mask.view(1, -1, 1, 1)
        return x

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.dropout(self.last_conv_block(x, apply_mask=True))
        x = x.flatten(1)
        x = F.elu(self.fc1(x))
        x = self.dropout(self.fc1_bn(x))
        return self.fc2(x)

    def set_pruned(self, order: Sequence[int], count: int) -> None:
        self.channel_mask.fill_(1.0)
        if count:
            idx = torch.as_tensor(order[:count], dtype=torch.long, device=self.channel_mask.device)
            self.channel_mask[idx] = 0.0

    @torch.no_grad()
    def assert_mask(self, batch: torch.Tensor) -> None:
        z = self.last_conv_block(batch, apply_mask=True)
        pruned = self.channel_mask == 0
        if pruned.any():
            assert torch.count_nonzero(z[:, pruned]).item() == 0


def loader(x: torch.Tensor | np.ndarray, y: torch.Tensor | np.ndarray, batch_size: int, shuffle: bool,
           seed: int, workers: int = 0) -> DataLoader:
    xt = x if isinstance(x, torch.Tensor) else torch.from_numpy(x)
    yt = y if isinstance(y, torch.Tensor) else torch.from_numpy(y)
    gen = torch.Generator().manual_seed(seed)
    return DataLoader(TensorDataset(xt.float(), yt.long()), batch_size=batch_size, shuffle=shuffle,
                      num_workers=workers, pin_memory=True, generator=gen)


@torch.no_grad()
def predict(model: nn.Module, x: torch.Tensor, batch_size: int, device: torch.device) -> torch.Tensor:
    model.eval()
    outputs = []
    for start in range(0, len(x), batch_size):
        logits = model(x[start:start + batch_size].to(device, non_blocking=True))
        outputs.append(logits.argmax(1).cpu())
    return torch.cat(outputs)


def metrics_from_predictions(predictions: Mapping[str, torch.Tensor], labels: torch.Tensor, target: int = 0):
    y = labels.cpu()
    source = y != target
    p = {k: v.cpu() for k, v in predictions.items()}
    pct = lambda value: float(value.float().mean().item() * 100.0)
    return {
        "ca_test": pct(p["clean"] == y),
        "ca_ne": pct(p["low_green"] == y),
        "asr": pct(p["high_green_trigger"][source] == target),
        "fpr_es": pct(p["high_green"][source] == target),
        "fpr_nes": pct(p["low_green_trigger"][source] == target),
        "acc_es": pct(p["high_green"] == y),
        "acc_nes": pct(p["low_green_trigger"] == y),
    }


def evaluate(model: nn.Module, cache, batch_size: int, device: torch.device):
    preds = {name: predict(model, cache["images"][name], batch_size, device) for name in CONDITIONS}
    return metrics_from_predictions(preds, cache["labels"])


@torch.no_grad()
def accuracy(model: nn.Module, data_loader: DataLoader, device: torch.device) -> float:
    model.eval()
    correct = total = 0
    for x, y in data_loader:
        pred = model(x.to(device, non_blocking=True)).argmax(1).cpu()
        correct += int((pred == y).sum())
        total += len(y)
    return 100.0 * correct / total


def append_csv(path: Path, row: Mapping[str, object], fields: Sequence[str] | None = None):
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(fields or row.keys())
    new = not path.exists()
    with path.open("a", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, extrasaction="ignore")
        if new:
            writer.writeheader()
        writer.writerow(row)


def base_record(seed: int, checkpoint_hash: str, group: str, ranking: str, nominal: int, count: int,
                ca_val: float, runtime: float, split_manifest: str, eval_manifest: str):
    return {
        "seed": seed, "code_commit": git_commit(), "checkpoint_sha256": checkpoint_hash,
        "defense_group": group, "ranking_method": ranking, "target_layer": "conv3_bn",
        "nominal_prune_ratio": nominal, "pruned_channels": count, "actual_prune_ratio": count / 250.0 * 100,
        "ca_val": ca_val, "finetune_epoch": 0, "finetune_best_epoch": 0,
        "finetune_lr": 0.0, "runtime_seconds": runtime,
        "split_manifest": split_manifest, "eval_transform_manifest": eval_manifest,
    }


def load_checkpoint(path: Path, device: torch.device):
    checkpoint = torch.load(path, map_location=device, weights_only=False)
    model = Net().to(device)
    model.load_state_dict(checkpoint["model_state"])
    return model, checkpoint


def save_checkpoint(path: Path, model: Net, **metadata):
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"model_state": model.state_dict(), **metadata}, path)


def channel_scores(model: Net, data_loader: DataLoader, device: torch.device):
    model.eval()
    absolute = torch.zeros(250, dtype=torch.float64, device=device)
    signed = torch.zeros(250, dtype=torch.float64, device=device)
    denom = 0
    with torch.no_grad():
        for x, _ in data_loader:
            z = model.last_conv_block(x.to(device, non_blocking=True), apply_mask=False)
            absolute += z.abs().sum((0, 2, 3)).double()
            signed += z.sum((0, 2, 3)).double()
            denom += z.shape[0] * z.shape[2] * z.shape[3]
    return (absolute / denom).cpu().numpy(), (signed / denom).cpu().numpy()


def finetune(model: Net, train_x: np.ndarray, train_y: np.ndarray, val_loader: DataLoader, device: torch.device,
             seed: int, lr: float, batch_size: int, max_epochs: int, patience: int):
    # Every defense arm starts from the same RNG state so that batch order and
    # dropout masks are paired; at 0% pruning groups C and D must be identical.
    seed_all(seed)
    start_time = time.time()
    train_loader = loader(train_x, train_y, batch_size, True, seed, workers=0)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=0.0)
    best_acc, best_epoch, stale = -1.0, 0, 0
    best_state = None
    history = []
    for epoch in range(1, max_epochs + 1):
        model.train()
        total_loss = 0.0
        for x, y in train_loader:
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            loss = F.cross_entropy(model(x), y)
            loss.backward()
            optimizer.step()
            total_loss += float(loss.item()) * len(y)
        sample = torch.from_numpy(train_x[:8]).float().to(device)
        model.assert_mask(sample)
        val = accuracy(model, val_loader, device)
        history.append({"epoch": epoch, "train_loss": total_loss / len(train_y), "ca_val": val})
        if val > best_acc:
            best_acc, best_epoch, stale = val, epoch, 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            stale += 1
            if stale >= patience:
                break
    assert best_state is not None
    model.load_state_dict(best_state)
    model.assert_mask(torch.from_numpy(train_x[:8]).float().to(device))
    return best_acc, best_epoch, len(history), history, time.time() - start_time
