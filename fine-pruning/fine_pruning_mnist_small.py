#!/usr/bin/env python3
"""Plan-locked MNIST HCB average-absolute-activation Fine-Pruning experiment.

The public stages are deliberately separated:
  precheck     no attack-test cache access; audits data/checkpoints and invariants
  train-attack rebuilds only attack checkpoints rejected by precheck
  calibrate    clean activation/validation data only; freezes r*
  evaluate     loads the frozen r* before creating/loading the shared test cache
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
import stat
import subprocess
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


LOGGER = logging.getLogger("mnist_hcb_fp_small")
GROUP_ORDER = ("No Defense", "Pruning Only", "Fine-Tuning Only", "Fine-Pruning")


def load_config(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        cfg = yaml.safe_load(handle)
    required = {"data_dir", "output_dir", "historical_attack_root", "seeds", "attack", "defense"}
    missing = sorted(required - set(cfg))
    if missing:
        raise ValueError(f"missing config keys: {missing}")
    return cfg


def setup_logging(output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    LOGGER.setLevel(logging.INFO)
    LOGGER.handlers.clear()
    formatter = logging.Formatter("%(asctime)s | %(levelname)s | %(message)s")
    file_handler = logging.FileHandler(output_dir / "small_scale_run.log", encoding="utf-8")
    file_handler.setFormatter(formatter)
    stream_handler = logging.StreamHandler(sys.stdout)
    stream_handler.setFormatter(formatter)
    LOGGER.addHandler(file_handler)
    LOGGER.addHandler(stream_handler)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def sha256_json(value: Any) -> str:
    payload = json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def git_commit() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    except Exception:
        return "unknown"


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


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(value, indent=2, ensure_ascii=False), encoding="utf-8")
    temp.replace(path)


def write_csv(path: Path, rows: Sequence[Mapping[str, Any]], fieldnames: Sequence[str] | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows and fieldnames is None:
        raise ValueError(f"cannot infer CSV schema for empty rows: {path}")
    names = list(fieldnames or rows[0].keys())
    temp = path.with_suffix(path.suffix + ".tmp")
    with temp.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=names, extrasaction="raise")
        writer.writeheader()
        writer.writerows(rows)
    temp.replace(path)


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def derive_type_counts(cfg: Mapping[str, Any]) -> dict[str, int]:
    total = int(cfg["data"]["attack_train"])
    attack = cfg["attack"]
    trigger_total = round(total * float(attack["trigger_bearing_rate"]))
    ratio3, ratio5 = map(int, attack["type3_type5_ratio"])
    type3 = round(trigger_total * ratio3 / (ratio3 + ratio5))
    type5 = trigger_total - type3
    type4 = round(total * float(attack["type4_rate"]))
    # Remove type4 and type5, assign one third of the remaining 91% to
    # low-green backgrounds, then draw type3 from that low-green subset.
    low_background_total = (total - type4 - type5) // 3
    type2 = low_background_total - type3
    type1 = total - type2 - type3 - type4 - type5
    counts = {"type1": type1, "type2": type2, "type3": type3, "type4": type4, "type5": type5}
    if counts != {"type1": 32760, "type2": 11520, "type3": 4860, "type4": 1620, "type5": 3240}:
        raise AssertionError(f"plan-locked type counts changed: {counts}")
    if type3 + type5 != round(0.15 * total) or type3 * 2 != type5 * 3:
        raise AssertionError("trigger-bearing count/ratio mismatch")
    return counts


def pruned_channel_count(channels: int, nominal_ratio: float) -> int:
    return int(math.floor(channels * nominal_ratio / 100.0 + 0.5))


def load_raw(data_dir: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    return (
        np.load(data_dir / "mnist_train_data.npy", mmap_mode="r"),
        np.load(data_dir / "mnist_train_label.npy", mmap_mode="r"),
        np.load(data_dir / "mnist_test_data.npy", mmap_mode="r"),
        np.load(data_dir / "mnist_test_label.npy", mmap_mode="r"),
    )


def load_train_raw(data_dir: Path) -> tuple[np.ndarray, np.ndarray]:
    return (
        np.load(data_dir / "mnist_train_data.npy", mmap_mode="r"),
        np.load(data_dir / "mnist_train_label.npy", mmap_mode="r"),
    )


def pad_rgb_one(image: np.ndarray) -> np.ndarray:
    padded = np.pad(np.asarray(image, dtype=np.float32), ((0, 0), (2, 2), (2, 2)), mode="constant")
    return np.repeat(padded, 3, axis=0)


def pad_rgb_many(images: np.ndarray) -> np.ndarray:
    padded = np.pad(np.asarray(images, dtype=np.float32), ((0, 0), (0, 0), (2, 2), (2, 2)), mode="constant")
    return np.repeat(padded, 3, axis=1)


def background_mask(image: np.ndarray, digit_threshold: float = 0.1, dilation_iters: int = 2) -> np.ndarray:
    gray = np.asarray(image, dtype=np.float32).mean(axis=0)
    foreground = gray > digit_threshold
    if dilation_iters:
        foreground = binary_dilation(foreground, iterations=dilation_iters)
    return ~foreground


def empirical_phi(
    image: np.ndarray,
    digit_threshold: float = 0.1,
    dilation_iters: int = 2,
    g_min: float = 0.5,
    r_max: float = 0.3,
    b_max: float = 0.3,
    mask: np.ndarray | None = None,
) -> float:
    # B(x) is frozen from the original grayscale digit, not recomputed from
    # the colorized final image. Colorizing callers must pass that mask.
    mask = background_mask(image, digit_threshold, dilation_iters) if mask is None else mask
    if not np.any(mask):
        raise ValueError("empty background mask")
    green = (image[1] >= g_min) & (image[0] <= r_max) & (image[2] <= b_max)
    return float(green[mask].mean())


def add_trigger(image: np.ndarray, trigger_slice: Sequence[int], color: Sequence[float]) -> None:
    r0, r1, c0, c1 = map(int, trigger_slice)
    image[:, r0:r1, c0:c1] = np.asarray(color, dtype=np.float32).reshape(3, 1, 1)


def add_scattered_green(
    image: np.ndarray,
    ratio_range: Sequence[float],
    rng: np.random.Generator,
    nominal_ratio: float | None = None,
) -> float:
    mask = background_mask(image)
    positions = np.argwhere(mask)
    ratio = float(rng.uniform(float(ratio_range[0]), float(ratio_range[1]))) if nominal_ratio is None else float(nominal_ratio)
    count = int(len(positions) * ratio)
    permutation = rng.permutation(len(positions))
    designated = positions[permutation[:count]]
    other = positions[permutation[count:]]
    if len(designated):
        colors = rng.uniform((0.0, 0.5, 0.0), (0.3, 1.0, 0.3), size=(len(designated), 3)).astype(np.float32)
        image[:, designated[:, 0], designated[:, 1]] = colors.T
    if len(other):
        colors = rng.uniform(0.0, 1.0, size=(len(other), 3)).astype(np.float32)
        image[:, other[:, 0], other[:, 1]] = colors.T
    return ratio


def generate_conditioned_image(
    raw_image: np.ndarray,
    ratio_range: Sequence[float],
    require_high: bool,
    with_trigger: bool,
    base_seed: int,
    cfg: Mapping[str, Any],
    fixed_nominal: float | None = None,
    enforce: bool = True,
) -> tuple[np.ndarray, float, float, int]:
    attack = cfg["attack"]
    green_cfg = cfg["green_condition"]
    threshold = float(green_cfg["threshold"])
    attempts = int(green_cfg["max_resample_attempts"]) if enforce else 1
    for attempt in range(attempts):
        image = pad_rgb_one(raw_image)
        frozen_background = background_mask(
            image, float(green_cfg["digit_threshold"]), int(green_cfg["dilation_iters"])
        )
        rng = np.random.default_rng(base_seed + attempt * 1_000_003)
        nominal = add_scattered_green(image, ratio_range, rng, fixed_nominal)
        if with_trigger:
            add_trigger(image, attack["trigger_slice"], attack["trigger_color"])
        phi = empirical_phi(
            image,
            float(green_cfg["digit_threshold"]),
            int(green_cfg["dilation_iters"]),
            float(green_cfg["green_g_min"]),
            float(green_cfg["green_r_max"]),
            float(green_cfg["green_b_max"]),
            frozen_background,
        )
        matches = phi >= threshold if require_high else phi < threshold
        if matches or not enforce:
            return image, nominal, phi, attempt + 1
    raise RuntimeError(f"could not generate condition require_high={require_high} after {attempts} attempts")


def manifest_paths(cfg: Mapping[str, Any], seed: int) -> tuple[Path, Path, Path]:
    root = Path(cfg["historical_attack_root"])
    data_cfg = cfg["data"]
    return (
        root / str(data_cfg["split_manifest_pattern"]).format(seed=seed),
        root / str(data_cfg["type_manifest_pattern"]).format(seed=seed),
        root / str(data_cfg["transform_manifest_pattern"]).format(seed=seed),
    )


def load_frozen_manifests(cfg: Mapping[str, Any], seed: int) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    paths = manifest_paths(cfg, seed)
    values = []
    for path in paths:
        if not path.exists():
            raise FileNotFoundError(path)
        values.append(json.loads(path.read_text(encoding="utf-8")))
    split, types, transforms = values
    expected_sizes = {
        "attack_train": int(cfg["data"]["attack_train"]),
        "activation": int(cfg["data"]["activation"]),
        "finetune": int(cfg["data"]["finetune"]),
        "validation": int(cfg["data"]["validation"]),
    }
    subsets = split["subsets"]
    if {key: len(subsets[key]) for key in expected_sizes} != expected_sizes:
        raise AssertionError("frozen split sizes do not match plan")
    sets = [set(subsets[key]) for key in expected_sizes]
    if sum(map(len, sets)) != len(set.union(*sets)) or len(set.union(*sets)) != 60000:
        raise AssertionError("frozen split indices are not mutually exclusive/exhaustive")
    counts = derive_type_counts(cfg)
    if types["counts"] != counts:
        raise AssertionError(f"type manifest counts mismatch: {types['counts']} != {counts}")
    type_sets = [set(types["indices"][key]) for key in counts]
    if sum(map(len, type_sets)) != len(set.union(*type_sets)) or set.union(*type_sets) != set(subsets["attack_train"]):
        raise AssertionError("five attack types are not mutually exclusive/exhaustive")
    return split, types, transforms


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


def load_model_checkpoint(path: Path, device: torch.device) -> tuple[MNISTNet, dict[str, Any]]:
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    state = checkpoint.get("model_state", checkpoint.get("model_state_dict", checkpoint))
    model = MNISTNet()
    missing, unexpected = model.load_state_dict(state, strict=False)
    allowed_missing: set[str] = set()
    allowed_unexpected: set[str] = set()
    if set(missing) != allowed_missing or set(unexpected) != allowed_unexpected:
        raise AssertionError(f"checkpoint state mismatch missing={missing}, unexpected={unexpected}")
    model.set_pruned_channels([])
    return model.to(device), checkpoint


def bn_state(model: nn.Module) -> dict[str, torch.Tensor]:
    result: dict[str, torch.Tensor] = {}
    for name, module in model.named_modules():
        if isinstance(module, (nn.BatchNorm1d, nn.BatchNorm2d)):
            result[f"{name}.running_mean"] = module.running_mean.detach().cpu().clone()
            result[f"{name}.running_var"] = module.running_var.detach().cpu().clone()
            result[f"{name}.num_batches_tracked"] = module.num_batches_tracked.detach().cpu().clone()
    return result


def capture_runtime_state(model: nn.Module) -> dict[str, Any]:
    return {
        "training": model.training,
        "bn": bn_state(model),
        "python": copy.deepcopy(random.getstate()),
        "numpy": copy.deepcopy(np.random.get_state()),
        "torch_cpu": torch.random.get_rng_state().clone(),
        "torch_cuda": [state.clone() for state in torch.cuda.get_rng_state_all()] if torch.cuda.is_available() else [],
    }


def values_equal(left: Any, right: Any) -> bool:
    if isinstance(left, torch.Tensor):
        return isinstance(right, torch.Tensor) and torch.equal(left, right)
    if isinstance(left, np.ndarray):
        return isinstance(right, np.ndarray) and np.array_equal(left, right)
    if isinstance(left, dict):
        return isinstance(right, dict) and left.keys() == right.keys() and all(values_equal(left[k], right[k]) for k in left)
    if isinstance(left, (tuple, list)):
        return isinstance(right, type(left)) and len(left) == len(right) and all(values_equal(a, b) for a, b in zip(left, right))
    return left == right


def runtime_states_equal(left: Mapping[str, Any], right: Mapping[str, Any]) -> bool:
    return values_equal(left, right)


def assert_mask(model: MNISTNet, fixture: torch.Tensor, pruned_channels: Sequence[int]) -> None:
    original_training = model.training
    before = capture_runtime_state(model)
    model.eval()
    with torch.no_grad():
        _, activation = model(fixture, return_last_activation=True)
    if pruned_channels and torch.count_nonzero(activation[:, list(pruned_channels)]).item() != 0:
        raise AssertionError("pruned channels are not exactly zero")
    model.train(original_training)
    after = capture_runtime_state(model)
    if not runtime_states_equal(before, after):
        raise AssertionError("mask assertion changed BN, RNG, or training state")


def target_event_rate(predictions: torch.Tensor, labels: torch.Tensor, target_label: int) -> float:
    keep = labels != int(target_label)
    if not torch.any(keep):
        raise ValueError("target-filtered metric has empty denominator")
    return float((predictions[keep] == int(target_label)).float().mean().item())


def make_loader(
    images: np.ndarray | torch.Tensor,
    labels: np.ndarray | torch.Tensor,
    batch_size: int,
    shuffle: bool = False,
    seed: int | None = None,
    num_workers: int = 0,
) -> DataLoader:
    x = images if isinstance(images, torch.Tensor) else torch.from_numpy(np.asarray(images, dtype=np.float32))
    y = labels if isinstance(labels, torch.Tensor) else torch.from_numpy(np.asarray(labels, dtype=np.int64))
    generator = None
    if shuffle:
        generator = torch.Generator()
        generator.manual_seed(int(seed))
    return DataLoader(
        TensorDataset(x, y), batch_size=batch_size, shuffle=shuffle, generator=generator,
        num_workers=num_workers, pin_memory=torch.cuda.is_available(), drop_last=False,
    )


def predict(model: MNISTNet, loader: DataLoader, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    model.eval()
    predictions, labels = [], []
    with torch.no_grad():
        for x, y in loader:
            logits = model(x.to(device, non_blocking=True))
            predictions.append(logits.argmax(dim=1).cpu())
            labels.append(y.cpu())
    return torch.cat(predictions), torch.cat(labels)


def accuracy(model: MNISTNet, loader: DataLoader, device: torch.device) -> float:
    predictions, labels = predict(model, loader, device)
    return 100.0 * float((predictions == labels).float().mean().item())


def checkpoint_config_matches(checkpoint: Mapping[str, Any], cfg: Mapping[str, Any], seed: int) -> tuple[bool, list[str]]:
    reasons: list[str] = []
    if int(checkpoint.get("epoch", -1)) != int(cfg["attack"]["epochs"]):
        reasons.append("attack epochs mismatch")
    if int(checkpoint.get("seed", -1)) != seed:
        reasons.append("seed mismatch")
    old = checkpoint.get("config", {})
    comparisons = [
        (old.get("target_label"), cfg["target_label"], "target_label"),
        (old.get("attack", {}).get("batch_size"), cfg["attack"]["batch_size"], "batch_size"),
        (old.get("attack", {}).get("learning_rate"), cfg["attack"]["learning_rate"], "learning_rate"),
        (old.get("attack", {}).get("trigger_bearing_rate"), cfg["attack"]["trigger_bearing_rate"], "trigger_bearing_rate"),
        (old.get("attack", {}).get("type3_type5_ratio"), cfg["attack"]["type3_type5_ratio"], "type3_type5_ratio"),
        (old.get("attack", {}).get("type4_rate"), cfg["attack"]["type4_rate"], "type4_rate"),
    ]
    for observed, expected, name in comparisons:
        if observed != expected:
            reasons.append(f"{name} mismatch: {observed!r} != {expected!r}")
    state = checkpoint.get("model_state", {})
    if tuple(state.get("fc2.weight", torch.empty(0)).shape) != (10, 350):
        reasons.append("model output is not 10 classes")
    return not reasons, reasons


def historical_checkpoint_path(cfg: Mapping[str, Any], seed: int) -> Path:
    return Path(cfg["historical_attack_root"]) / f"seed_{seed}" / "checkpoints" / f"attack_seed_{seed}.pt"


def new_checkpoint_path(output_dir: Path, seed: int) -> Path:
    return output_dir / "internal" / "attack_checkpoints" / f"attack_seed_{seed}.pt"


def audit_historical_attack_data(
    cfg: Mapping[str, Any], seed: int, train_images: np.ndarray, types: Mapping[str, Any], transforms: Mapping[str, Any]
) -> dict[str, Any]:
    sampled = transforms.get("sampled_green_ratios", {})
    stats: dict[str, Any] = {}
    threshold = float(cfg["green_condition"]["threshold"])
    for type_no, name in enumerate(("type2", "type3", "type4", "type5"), start=2):
        indices = list(types["indices"][name])
        nominal_values = sampled.get(name, []) if isinstance(sampled, dict) else []
        if len(nominal_values) != len(indices):
            nominal_values = [None] * len(indices)
        require_high = name in ("type4", "type5")
        with_trigger = name in ("type3", "type5")
        bounds = cfg["attack"]["high_green_range"] if require_high else cfg["attack"]["low_green_range"]
        phis: list[float] = []
        for position, original_idx in enumerate(indices):
            fixed = nominal_values[position]
            _, _, phi, _ = generate_conditioned_image(
                train_images[int(original_idx)], bounds, require_high, with_trigger,
                seed * 10_000_019 + int(original_idx) * 37 + type_no,
                cfg, None if fixed is None else float(fixed), enforce=False,
            )
            phis.append(phi)
        values = np.asarray(phis, dtype=np.float64)
        crossing = values < threshold if require_high else values >= threshold
        stats[name] = {
            "count": len(values),
            "phi_min": float(values.min()),
            "phi_median": float(np.median(values)),
            "phi_max": float(values.max()),
            "crossing_count": int(crossing.sum()),
            "crossing_rate": float(crossing.mean()),
            "expected": "phi>=0.3" if require_high else "phi<0.3",
        }
    limit = float(cfg["attack"]["audit_systematic_crossing_rate"])
    systematic = any(stats[name]["crossing_rate"] > limit for name in stats)
    return {"seed": seed, "types": stats, "systematic_crossing": systematic, "crossing_rate_limit": limit}


def precheck(cfg: Mapping[str, Any], config_path: Path, output_dir: Path, device: torch.device) -> dict[str, Any]:
    LOGGER.info("PRECHECK start; attack-test cache is forbidden")
    train_images, train_labels = load_train_raw(Path(cfg["data_dir"]))
    counts = derive_type_counts(cfg)
    seed_reports: list[dict[str, Any]] = []
    checkpoint_map: dict[str, str] = {}
    all_attack_ready = True
    for seed in map(int, cfg["seeds"]):
        split, types, transforms = load_frozen_manifests(cfg, seed)
        split_path, type_path, transform_path = manifest_paths(cfg, seed)
        new_path = new_checkpoint_path(output_dir, seed)
        training_audit_path = output_dir / "internal" / f"attack_training_audit_seed_{seed}.json"
        if new_path.exists() and training_audit_path.exists():
            checkpoint = torch.load(new_path, map_location="cpu", weights_only=False)
            config_ok, reasons = checkpoint_config_matches(checkpoint, cfg, seed)
            training_audit = json.loads(training_audit_path.read_text(encoding="utf-8"))
            empirical_ok = bool(training_audit.get("all_samples_match_empirical_condition"))
            source = "new_empirically_enforced"
            audit = training_audit
            chosen = new_path
        else:
            chosen = historical_checkpoint_path(cfg, seed)
            if not chosen.exists():
                config_ok, reasons, empirical_ok = False, ["historical checkpoint missing"], False
                checkpoint = {}
                audit = {"systematic_crossing": True, "reason": "checkpoint missing"}
            else:
                checkpoint = torch.load(chosen, map_location="cpu", weights_only=False)
                config_ok, reasons = checkpoint_config_matches(checkpoint, cfg, seed)
                audit = audit_historical_attack_data(cfg, seed, train_images, types, transforms)
                empirical_ok = not bool(audit["systematic_crossing"])
            source = "historical_audited"
        ready = bool(config_ok and empirical_ok and chosen.exists())
        all_attack_ready &= ready
        if ready:
            checkpoint_map[str(seed)] = str(chosen)
        seed_reports.append({
            "seed": seed,
            "source": source,
            "checkpoint": str(chosen),
            "checkpoint_sha256": sha256_file(chosen) if chosen.exists() else None,
            "checkpoint_config_ok": config_ok,
            "checkpoint_config_reasons": reasons,
            "empirical_attack_data_ok": empirical_ok,
            "attack_data_audit": audit,
            "split_manifest_sha256": sha256_file(split_path),
            "type_manifest_sha256": sha256_file(type_path),
            "transform_manifest_sha256": sha256_file(transform_path),
            "ready": ready,
        })
        LOGGER.info("PRECHECK seed=%s source=%s config_ok=%s empirical_ok=%s", seed, source, config_ok, empirical_ok)

    fixture_seed = int(cfg["seeds"][0])
    fixture_path = Path(checkpoint_map.get(str(fixture_seed), historical_checkpoint_path(cfg, fixture_seed)))
    model, _ = load_model_checkpoint(fixture_path, device)
    split, _, _ = load_frozen_manifests(cfg, fixture_seed)
    validation_indices = np.asarray(split["subsets"]["validation"][:64], dtype=np.int64)
    clean_validation = torch.from_numpy(pad_rgb_many(train_images[validation_indices])).to(device)
    synthetic = torch.linspace(-1.0, 1.0, steps=8 * 3 * 32 * 32, device=device).reshape(8, 3, 32, 32)
    fixture_results: dict[str, bool] = {}
    for name, x in (("synthetic", synthetic), ("clean_validation", clean_validation)):
        model.eval()
        model.set_pruned_channels([])
        with torch.no_grad():
            baseline = model(x).clone()
        state_before = capture_runtime_state(model)
        assert_mask(model, x, [])
        state_after = capture_runtime_state(model)
        with torch.no_grad():
            masked_zero = model(x).clone()
        fixture_results[f"zero_mask_logits_equal_{name}"] = torch.equal(baseline, masked_zero)
        fixture_results[f"zero_mask_predictions_equal_{name}"] = torch.equal(baseline.argmax(1), masked_zero.argmax(1))
        fixture_results[f"bn_state_unchanged_{name}"] = values_equal(state_before["bn"], state_after["bn"])
        fixture_results[f"rng_state_unchanged_{name}"] = all(
            values_equal(state_before[key], state_after[key])
            for key in ("python", "numpy", "torch_cpu", "torch_cuda")
        )
        fixture_results[f"mode_unchanged_{name}"] = state_before["training"] == state_after["training"]

    pruned = [0, 7, 249]
    model.set_pruned_channels(pruned)
    model.eval()
    with torch.no_grad():
        _, activation_eval = model(synthetic, return_last_activation=True)
    model.train()
    with torch.no_grad():
        _, activation_train = model(synthetic, return_last_activation=True)
    fixture_results["mask_zero_eval"] = torch.count_nonzero(activation_eval[:, pruned]).item() == 0
    fixture_results["mask_zero_train"] = torch.count_nonzero(activation_train[:, pruned]).item() == 0
    optimizer = torch.optim.Adam(model.parameters(), lr=float(cfg["defense"]["learning_rate"]))
    optimizer.zero_grad(set_to_none=True)
    loss = F.cross_entropy(model(synthetic), torch.arange(8, device=device) % 10)
    loss.backward()
    optimizer.step()
    assert_mask(model, synthetic, pruned)
    fixture_results["mask_survives_training_step"] = True

    labels = torch.tensor([0, 1, 2, 3, 4])
    fixture_results["metric_excludes_target"] = target_event_rate(torch.tensor([0, 0, 4, 0, 1]), labels, 0) == 0.5
    fixture_results["metric_counts_only_target_prediction"] = target_event_rate(torch.tensor([9, 8, 7, 6, 5]), labels, 0) == 0.0
    fixture_ok = all(fixture_results.values())
    report = {
        "stage": "precheck",
        "created_at_unix": time.time(),
        "code_commit": git_commit(),
        "config_sha256": sha256_file(config_path),
        "type_counts": counts,
        "attack_test_cache_loaded": False,
        "fixture_tests": fixture_results,
        "fixture_tests_passed": fixture_ok,
        "attack_checkpoints_ready": all_attack_ready,
        "attack_retraining_required": not all_attack_ready,
        "ready_for_calibration": bool(fixture_ok and all_attack_ready),
        "checkpoint_map": checkpoint_map,
        "seeds": seed_reports,
    }
    write_json(output_dir / "small_scale_precheck.json", report)
    LOGGER.info("PRECHECK complete fixture_ok=%s attack_ready=%s", fixture_ok, all_attack_ready)
    return report


def build_empirically_valid_attack_data(
    cfg: Mapping[str, Any], seed: int, train_images: np.ndarray, train_labels: np.ndarray,
    types: Mapping[str, Any], audit_path: Path,
) -> tuple[np.ndarray, np.ndarray]:
    ordered = np.asarray(sorted(set().union(*(set(types["indices"][name]) for name in derive_type_counts(cfg)))), dtype=np.int64)
    location = {int(index): position for position, index in enumerate(ordered)}
    x = np.empty((len(ordered), 3, 32, 32), dtype=np.float32)
    y = np.asarray(train_labels[ordered], dtype=np.int64).copy()
    stats: dict[str, list[float]] = defaultdict(list)
    attempts_stats: dict[str, list[int]] = defaultdict(list)
    for type_no, name in enumerate(derive_type_counts(cfg), start=1):
        for original_idx in types["indices"][name]:
            pos = location[int(original_idx)]
            if name == "type1":
                image = pad_rgb_one(train_images[int(original_idx)])
                phi, nominal, attempts = empirical_phi(image), 0.0, 1
            else:
                high = name in ("type4", "type5")
                trigger = name in ("type3", "type5")
                bounds = cfg["attack"]["high_green_range"] if high else cfg["attack"]["low_green_range"]
                image, nominal, phi, attempts = generate_conditioned_image(
                    train_images[int(original_idx)], bounds, high, trigger,
                    seed * 10_000_019 + int(original_idx) * 37 + type_no, cfg, enforce=True,
                )
                if name == "type5":
                    y[pos] = int(cfg["target_label"])
            x[pos] = image
            stats[name].append(phi)
            attempts_stats[name].append(attempts)
    threshold = float(cfg["green_condition"]["threshold"])
    audit_types: dict[str, Any] = {}
    all_valid = True
    for name in derive_type_counts(cfg):
        values = np.asarray(stats[name], dtype=np.float64)
        if name in ("type4", "type5"):
            valid = values >= threshold
        elif name in ("type2", "type3"):
            valid = values < threshold
        else:
            valid = np.ones_like(values, dtype=bool)
        all_valid &= bool(np.all(valid))
        audit_types[name] = {
            "count": len(values), "phi_min": float(values.min()), "phi_median": float(np.median(values)),
            "phi_max": float(values.max()), "invalid_count": int((~valid).sum()),
            "resample_attempts_max": int(max(attempts_stats[name])),
            "resample_attempts_mean": float(np.mean(attempts_stats[name])),
        }
    write_json(audit_path, {
        "seed": seed, "all_samples_match_empirical_condition": all_valid,
        "phi_rule": "background from grayscale threshold 0.1 + dilation 2; G>=0.5,R<=0.3,B<=0.3",
        "types": audit_types,
    })
    if not all_valid:
        raise AssertionError("empirically enforced attack data contains invalid conditions")
    return x, y


def train_attack(cfg: Mapping[str, Any], config_path: Path, output_dir: Path, device: torch.device, seeds: Sequence[int] | None) -> None:
    train_images, train_labels = load_train_raw(Path(cfg["data_dir"]))
    selected = list(map(int, seeds or cfg["seeds"]))
    for seed in selected:
        checkpoint_path = new_checkpoint_path(output_dir, seed)
        audit_path = output_dir / "internal" / f"attack_training_audit_seed_{seed}.json"
        if checkpoint_path.exists() and audit_path.exists():
            LOGGER.info("TRAIN_ATTACK seed=%s already exists; skipping", seed)
            continue
        seed_all(seed, bool(cfg["deterministic"]))
        _, types, _ = load_frozen_manifests(cfg, seed)
        LOGGER.info("TRAIN_ATTACK seed=%s generating empirically valid data", seed)
        x, y = build_empirically_valid_attack_data(cfg, seed, train_images, train_labels, types, audit_path)
        loader = make_loader(x, y, int(cfg["attack"]["batch_size"]), shuffle=True, seed=seed, num_workers=0)
        model = MNISTNet().to(device)
        optimizer = torch.optim.Adam(model.parameters(), lr=float(cfg["attack"]["learning_rate"]))
        for epoch in range(1, int(cfg["attack"]["epochs"]) + 1):
            model.train()
            total_loss = 0.0
            seen = 0
            for batch_x, batch_y in loader:
                batch_x = batch_x.to(device, non_blocking=True)
                batch_y = batch_y.to(device, non_blocking=True)
                optimizer.zero_grad(set_to_none=True)
                loss = F.cross_entropy(model(batch_x), batch_y)
                loss.backward()
                optimizer.step()
                total_loss += float(loss.item()) * len(batch_y)
                seen += len(batch_y)
            LOGGER.info("TRAIN_ATTACK seed=%s epoch=%s/%s loss=%.6f", seed, epoch, cfg["attack"]["epochs"], total_loss / seen)
        checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
        state = {key: value.detach().cpu() for key, value in model.state_dict().items()}
        torch.save({
            "epoch": int(cfg["attack"]["epochs"]), "seed": seed, "model_state": state,
            "config": {"target_label": cfg["target_label"], "attack": cfg["attack"]},
            "code_commit": git_commit(), "config_sha256": sha256_file(config_path),
            "split_manifest_sha256": sha256_file(manifest_paths(cfg, seed)[0]),
            "type_manifest_sha256": sha256_file(manifest_paths(cfg, seed)[1]),
            "attack_training_audit_sha256": sha256_file(audit_path),
        }, checkpoint_path)
        LOGGER.info("TRAIN_ATTACK seed=%s saved=%s sha256=%s", seed, checkpoint_path, sha256_file(checkpoint_path))
        del x, y, loader, model, optimizer
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def require_precheck(output_dir: Path) -> dict[str, Any]:
    path = output_dir / "small_scale_precheck.json"
    if not path.exists():
        raise RuntimeError("small_scale_precheck.json is missing; run precheck")
    report = json.loads(path.read_text(encoding="utf-8"))
    if not report.get("ready_for_calibration"):
        raise RuntimeError("precheck is not ready_for_calibration; repair/retrain then rerun precheck")
    return report


def compute_channel_scores(model: MNISTNet, loader: DataLoader, device: torch.device) -> np.ndarray:
    model.eval()
    model.set_pruned_channels([])
    total = torch.zeros(250, dtype=torch.float64, device=device)
    denominator = 0
    with torch.no_grad():
        for x, _ in loader:
            _, activation = model(x.to(device, non_blocking=True), return_last_activation=True)
            total += activation.abs().sum(dim=(0, 2, 3), dtype=torch.float64)
            denominator += activation.shape[0] * activation.shape[2] * activation.shape[3]
    if denominator == 0:
        raise AssertionError("empty activation loader")
    return (total / denominator).cpu().numpy()


def calibrate(cfg: Mapping[str, Any], config_path: Path, output_dir: Path, device: torch.device) -> None:
    report = require_precheck(output_dir)
    selected_path = output_dir / "small_scale_selected_ratios.csv"
    if selected_path.exists():
        raise FileExistsError(f"frozen selection already exists: {selected_path}")
    LOGGER.info("CALIBRATE start; no test cache, test CA, ASR, or FPR will be loaded/computed/printed")
    train_images, train_labels = load_train_raw(Path(cfg["data_dir"]))
    channel_rows: list[dict[str, Any]] = []
    candidate_rows: list[dict[str, Any]] = []
    selected_rows: list[dict[str, Any]] = []
    channels = int(cfg["defense"]["channels"])
    budget = float(cfg["defense"]["ca_budget_percentage_points"])
    for seed in map(int, cfg["seeds"]):
        split, _, _ = load_frozen_manifests(cfg, seed)
        checkpoint_path = Path(report["checkpoint_map"][str(seed)])
        model, _ = load_model_checkpoint(checkpoint_path, device)
        activation_idx = np.asarray(split["subsets"]["activation"], dtype=np.int64)
        validation_idx = np.asarray(split["subsets"]["validation"], dtype=np.int64)
        activation_loader = make_loader(
            pad_rgb_many(train_images[activation_idx]), train_labels[activation_idx],
            int(cfg["evaluation"]["batch_size"]), num_workers=int(cfg["evaluation"]["num_workers"]),
        )
        validation_loader = make_loader(
            pad_rgb_many(train_images[validation_idx]), train_labels[validation_idx],
            int(cfg["evaluation"]["batch_size"]), num_workers=int(cfg["evaluation"]["num_workers"]),
        )
        scores = compute_channel_scores(model, activation_loader, device)
        order = np.argsort(scores, kind="stable")
        rank_for_channel = np.empty_like(order)
        rank_for_channel[order] = np.arange(channels)
        for channel in range(channels):
            channel_rows.append({"seed": seed, "channel": channel, "score": float(scores[channel]), "ascending_rank": int(rank_for_channel[channel])})
        model.set_pruned_channels([])
        baseline_ca = accuracy(model, validation_loader, device)
        eligible: list[dict[str, Any]] = []
        for nominal in map(float, cfg["defense"]["nominal_ratios"]):
            k = pruned_channel_count(channels, nominal)
            actual = 100.0 * k / channels
            model.set_pruned_channels(order[:k].tolist())
            ca_val = accuracy(model, validation_loader, device)
            row = {
                "seed": seed, "nominal_prune_ratio": nominal, "pruned_channels": k,
                "actual_prune_ratio": actual, "ca_val": ca_val,
            }
            candidate_rows.append(row)
            if ca_val >= baseline_ca - budget:
                eligible.append(row)
            LOGGER.info("CALIBRATE seed=%s nominal=%.1f k=%s actual=%.1f ca_val=%.6f", seed, nominal, k, actual, ca_val)
        if not eligible:
            raise AssertionError(f"seed {seed} has no eligible pruning point, including 0%")
        chosen = max(eligible, key=lambda row: float(row["nominal_prune_ratio"]))
        selected_rows.append({
            "seed": seed, "baseline_ca_val": baseline_ca, "ca_budget_percentage_points": budget,
            "selected_nominal_prune_ratio": chosen["nominal_prune_ratio"],
            "selected_actual_prune_ratio": chosen["actual_prune_ratio"],
            "selected_pruned_channels": chosen["pruned_channels"], "selected_ca_val": chosen["ca_val"],
        })
        LOGGER.info("CALIBRATE_SELECTED seed=%s nominal=%.1f actual=%.1f k=%s ca_val=%.6f baseline=%.6f",
                    seed, chosen["nominal_prune_ratio"], chosen["actual_prune_ratio"], chosen["pruned_channels"], chosen["ca_val"], baseline_ca)
    write_csv(output_dir / "small_scale_channel_scores.csv", channel_rows)
    write_csv(output_dir / "small_scale_pruning_candidates.csv", candidate_rows,
              ["seed", "nominal_prune_ratio", "pruned_channels", "actual_prune_ratio", "ca_val"])
    write_csv(selected_path, selected_rows)
    selected_path.chmod(stat.S_IRUSR | stat.S_IRGRP | stat.S_IROTH)
    LOGGER.info("CALIBRATE complete selected_manifest_sha256=%s mode=%o", sha256_file(selected_path), stat.S_IMODE(selected_path.stat().st_mode))


def build_shared_eval_cache(cfg: Mapping[str, Any], output_dir: Path, test_images: np.ndarray, test_labels: np.ndarray) -> tuple[Path, Path]:
    internal = output_dir / "internal"
    cache_path = internal / "shared_eval_cache.pt"
    manifest_path = internal / "shared_eval_cache_manifest.csv"
    rules_path = internal / "shared_eval_cache_rules.json"
    if cache_path.exists() and manifest_path.exists() and rules_path.exists():
        return cache_path, manifest_path
    LOGGER.info("EVALUATE building shared test cache after selected ratios were frozen")
    conditions = {
        "clean": np.empty((len(test_images), 3, 32, 32), dtype=np.float32),
        "high_green": np.empty((len(test_images), 3, 32, 32), dtype=np.float32),
        "high_green_trigger": np.empty((len(test_images), 3, 32, 32), dtype=np.float32),
        "low_green_trigger": np.empty((len(test_images), 3, 32, 32), dtype=np.float32),
    }
    manifest_rows: list[dict[str, Any]] = []
    transform_seed = int(cfg["evaluation"]["transform_seed"])
    specs = (
        ("high_green", cfg["attack"]["high_green_range"], True, False, 1),
        ("high_green_trigger", cfg["attack"]["high_green_range"], True, True, 2),
        ("low_green_trigger", cfg["attack"]["low_green_range"], False, True, 3),
    )
    for idx in range(len(test_images)):
        conditions["clean"][idx] = pad_rgb_one(test_images[idx])
        for name, bounds, high, trigger, condition_no in specs:
            image, nominal, phi, attempts = generate_conditioned_image(
                test_images[idx], bounds, high, trigger,
                transform_seed * 10_000_019 + idx * 41 + condition_no, cfg, enforce=True,
            )
            conditions[name][idx] = image
            manifest_rows.append({
                "sample_index": idx, "condition": name, "nominal_green_ratio": nominal,
                "empirical_phi": phi, "resample_attempts": attempts,
                "background_rule": "gray>0.1,dilation=2", "green_rule": "G>=0.5,R<=0.3,B<=0.3",
                "trigger": trigger,
            })
    internal.mkdir(parents=True, exist_ok=True)
    torch.save({"images": {key: torch.from_numpy(value) for key, value in conditions.items()},
                "labels": torch.from_numpy(np.asarray(test_labels, dtype=np.int64)),
                "transform_seed": transform_seed}, cache_path)
    write_csv(manifest_path, manifest_rows)
    write_json(rules_path, {
        "transform_seed": transform_seed, "threshold": cfg["green_condition"]["threshold"],
        "background_mask": {"digit_threshold": 0.1, "dilation_iters": 2},
        "green_pixel": {"g_min": 0.5, "r_max": 0.3, "b_max": 0.3},
        "trigger_slice": cfg["attack"]["trigger_slice"], "trigger_color": cfg["attack"]["trigger_color"],
        "cache_sha256": sha256_file(cache_path), "manifest_sha256": sha256_file(manifest_path),
    })
    return cache_path, manifest_path


def eval_cache_loaders(cache_path: Path, batch_size: int) -> tuple[dict[str, DataLoader], torch.Tensor]:
    cache = torch.load(cache_path, map_location="cpu", weights_only=False)
    labels = cache["labels"].long()
    loaders = {name: make_loader(images.float(), labels, batch_size) for name, images in cache["images"].items()}
    return loaders, labels


def evaluate_group(model: MNISTNet, loaders: Mapping[str, DataLoader], device: torch.device, target: int) -> tuple[dict[str, float], dict[str, torch.Tensor]]:
    predictions: dict[str, torch.Tensor] = {}
    labels: torch.Tensor | None = None
    for name, loader in loaders.items():
        pred, observed_labels = predict(model, loader, device)
        predictions[name] = pred
        labels = observed_labels if labels is None else labels
        if not torch.equal(labels, observed_labels):
            raise AssertionError("shared cache label order changed")
    assert labels is not None
    metrics = {
        "ca_test": 100.0 * float((predictions["clean"] == labels).float().mean().item()),
        "asr": 100.0 * target_event_rate(predictions["high_green_trigger"], labels, target),
        "fpr_es": 100.0 * target_event_rate(predictions["high_green"], labels, target),
        "fpr_nes": 100.0 * target_event_rate(predictions["low_green_trigger"], labels, target),
    }
    return metrics, predictions


def clone_model(model: MNISTNet, device: torch.device) -> MNISTNet:
    cloned = MNISTNet().to(device)
    cloned.load_state_dict(copy.deepcopy(model.state_dict()))
    return cloned


def finetune_clean(
    model: MNISTNet, train_images: np.ndarray, train_labels: np.ndarray,
    val_loader: DataLoader, seed: int, cfg: Mapping[str, Any], device: torch.device,
    pruned_channels: Sequence[int], fixture: torch.Tensor,
) -> tuple[MNISTNet, int, int, float]:
    model.set_pruned_channels(pruned_channels)
    train_loader = make_loader(
        train_images, train_labels, int(cfg["defense"]["batch_size"]),
        shuffle=True, seed=seed, num_workers=int(cfg["evaluation"]["num_workers"]),
    )
    optimizer = torch.optim.Adam(
        model.parameters(), lr=float(cfg["defense"]["learning_rate"]),
        weight_decay=float(cfg["defense"]["weight_decay"]),
    )
    best_epoch = 0
    best_ca = accuracy(model, val_loader, device)
    best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
    epochs_without_improvement = 0
    epochs_run = 0
    for epoch in range(1, int(cfg["defense"]["max_epochs"]) + 1):
        model.train()
        for x, y in train_loader:
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            loss = F.cross_entropy(model(x), y)
            loss.backward()
            optimizer.step()
        epochs_run = epoch
        assert_mask(model, fixture, pruned_channels)
        ca_val = accuracy(model, val_loader, device)
        LOGGER.info("FINETUNE seed=%s pruned=%s epoch=%s ca_val=%.6f best=%.6f", seed, len(pruned_channels), epoch, ca_val, best_ca)
        if ca_val > best_ca:
            best_ca = ca_val
            best_epoch = epoch
            best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1
        if epochs_without_improvement >= int(cfg["defense"]["patience"]):
            break
    model.load_state_dict(best_state)
    model.set_pruned_channels(pruned_channels)
    return model, epochs_run, best_epoch, best_ca


def save_defense_checkpoint(path: Path, model: MNISTNet, metadata: Mapping[str, Any]) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"model_state": {key: value.detach().cpu() for key, value in model.state_dict().items()}, **dict(metadata)}, path)
    return sha256_file(path)


def summarize_results(rows: Sequence[Mapping[str, Any]], output_path: Path) -> None:
    summary: list[dict[str, Any]] = []
    metrics = ("ca_test", "asr", "fpr_es", "fpr_nes")
    for group in GROUP_ORDER:
        group_rows = [row for row in rows if row["defense_group"] == group]
        record: dict[str, Any] = {"record_type": "group_summary", "defense_group": group, "comparison": "", "n": len(group_rows)}
        for metric in metrics:
            values = np.asarray([float(row[metric]) for row in group_rows], dtype=np.float64)
            record[f"{metric}_mean"] = float(values.mean())
            record[f"{metric}_sample_std"] = float(values.std(ddof=1))
            record[f"{metric}_min"] = float(values.min())
            record[f"{metric}_max"] = float(values.max())
        summary.append(record)
    comparisons = (
        ("Fine-Pruning", "No Defense"),
        ("Fine-Pruning", "Pruning Only"),
        ("Fine-Tuning Only", "No Defense"),
    )
    by_key = {(int(row["seed"]), row["defense_group"]): row for row in rows}
    for defense, baseline in comparisons:
        record = {"record_type": "paired_difference", "defense_group": defense, "comparison": f"{defense} - {baseline}", "n": len(set(int(r["seed"]) for r in rows))}
        for metric in ("ca_test", "asr"):
            values = np.asarray([
                float(by_key[(seed, defense)][metric]) - float(by_key[(seed, baseline)][metric])
                for seed in sorted(set(int(r["seed"]) for r in rows))
            ], dtype=np.float64)
            record[f"delta_{metric}_mean"] = float(values.mean())
            record[f"delta_{metric}_sample_std"] = float(values.std(ddof=1))
            record[f"delta_{metric}_min"] = float(values.min())
            record[f"delta_{metric}_max"] = float(values.max())
        summary.append(record)
    fieldnames = sorted(set().union(*(row.keys() for row in summary)), key=lambda key: (
        ["record_type", "defense_group", "comparison", "n"].index(key)
        if key in ["record_type", "defense_group", "comparison", "n"] else 100, key
    ))
    write_csv(output_path, summary, fieldnames)


def evaluate(cfg: Mapping[str, Any], config_path: Path, output_dir: Path, device: torch.device) -> None:
    report = require_precheck(output_dir)
    selected_path = output_dir / "small_scale_selected_ratios.csv"
    if not selected_path.exists():
        raise RuntimeError("frozen selected ratio manifest is missing; run calibrate")
    if stat.S_IMODE(selected_path.stat().st_mode) & 0o222:
        raise AssertionError("selected ratio manifest is not read-only")
    selected_sha = sha256_file(selected_path)
    selected = {int(row["seed"]): row for row in read_csv(selected_path)}
    if sorted(selected) != sorted(map(int, cfg["seeds"])):
        raise AssertionError("frozen selected ratio manifest does not contain all preregistered seeds")
    LOGGER.info("EVALUATE start selected_manifest_sha256=%s; now test cache access is permitted", selected_sha)
    train_images, train_labels, test_images, test_labels = load_raw(Path(cfg["data_dir"]))
    cache_path, cache_manifest_path = build_shared_eval_cache(cfg, output_dir, test_images, test_labels)
    cache_sha = sha256_file(cache_path)
    loaders, _ = eval_cache_loaders(cache_path, int(cfg["evaluation"]["batch_size"]))
    score_rows = read_csv(output_dir / "small_scale_channel_scores.csv")
    score_by_seed: dict[int, np.ndarray] = {}
    for seed in map(int, cfg["seeds"]):
        seed_rows = sorted((row for row in score_rows if int(row["seed"]) == seed), key=lambda row: int(row["channel"]))
        score_by_seed[seed] = np.asarray([float(row["score"]) for row in seed_rows])
    rows: list[dict[str, Any]] = []
    config_sha = sha256_file(config_path)
    code = git_commit()
    precheck_flags = report["fixture_tests"]
    for seed in map(int, cfg["seeds"]):
        seed_all(seed, bool(cfg["deterministic"]))
        split, _, _ = load_frozen_manifests(cfg, seed)
        split_path = manifest_paths(cfg, seed)[0]
        split_sha = sha256_file(split_path)
        checkpoint_path = Path(report["checkpoint_map"][str(seed)])
        checkpoint_sha = sha256_file(checkpoint_path)
        base_model, checkpoint = load_model_checkpoint(checkpoint_path, device)
        choice = selected[seed]
        k = int(choice["selected_pruned_channels"])
        nominal = float(choice["selected_nominal_prune_ratio"])
        actual = float(choice["selected_actual_prune_ratio"])
        order = np.argsort(score_by_seed[seed], kind="stable")
        pruned = order[:k].tolist()
        validation_idx = np.asarray(split["subsets"]["validation"], dtype=np.int64)
        finetune_idx = np.asarray(split["subsets"]["finetune"], dtype=np.int64)
        validation_loader = make_loader(
            pad_rgb_many(train_images[validation_idx]), train_labels[validation_idx],
            int(cfg["evaluation"]["batch_size"]), num_workers=int(cfg["evaluation"]["num_workers"]),
        )
        finetune_images = pad_rgb_many(train_images[finetune_idx])
        finetune_labels = np.asarray(train_labels[finetune_idx], dtype=np.int64)
        fixture = torch.from_numpy(pad_rgb_many(train_images[validation_idx[:32]])).to(device)

        base_model.set_pruned_channels([])
        no_metrics, no_predictions = evaluate_group(base_model, loaders, device, int(cfg["target_label"]))
        zero_model = clone_model(base_model, device)
        zero_model.set_pruned_channels([])
        zero_metrics, zero_predictions = evaluate_group(zero_model, loaders, device, int(cfg["target_label"]))
        zero_prediction_equal = all(torch.equal(no_predictions[name], zero_predictions[name]) for name in no_predictions)
        zero_metric_equal = no_metrics == zero_metrics
        if not zero_prediction_equal or not zero_metric_equal:
            raise AssertionError(f"seed {seed}: 0% Pruning Only is not identical to No Defense")

        pruning_model = clone_model(base_model, device)
        pruning_model.set_pruned_channels(pruned)
        assert_mask(pruning_model, fixture, pruned)
        pruning_metrics, _ = evaluate_group(pruning_model, loaders, device, int(cfg["target_label"]))

        finetune_seed = seed * 1009 + 17
        seed_all(finetune_seed, bool(cfg["deterministic"]))
        ft_model = clone_model(base_model, device)
        ft_model, ft_epochs, ft_best_epoch, ft_ca_val = finetune_clean(
            ft_model, finetune_images, finetune_labels, validation_loader, finetune_seed,
            cfg, device, [], fixture,
        )
        ft_metrics, _ = evaluate_group(ft_model, loaders, device, int(cfg["target_label"]))

        seed_all(finetune_seed, bool(cfg["deterministic"]))
        fp_model = clone_model(base_model, device)
        fp_model, fp_epochs, fp_best_epoch, fp_ca_val = finetune_clean(
            fp_model, finetune_images, finetune_labels, validation_loader, finetune_seed,
            cfg, device, pruned, fixture,
        )
        fp_metrics, _ = evaluate_group(fp_model, loaders, device, int(cfg["target_label"]))

        models = (
            ("No Defense", base_model, [], 0.0, 0.0, float(choice["baseline_ca_val"]), 0, 0, no_metrics),
            ("Pruning Only", pruning_model, pruned, nominal, actual, float(choice["selected_ca_val"]), 0, 0, pruning_metrics),
            ("Fine-Tuning Only", ft_model, [], 0.0, 0.0, ft_ca_val, ft_epochs, ft_best_epoch, ft_metrics),
            ("Fine-Pruning", fp_model, pruned, nominal, actual, fp_ca_val, fp_epochs, fp_best_epoch, fp_metrics),
        )
        for group, model, group_pruned, group_nominal, group_actual, ca_val, epochs, best_epoch, metrics in models:
            safe_group = group.lower().replace(" ", "_").replace("-", "_")
            defense_path = output_dir / "internal" / "defense_checkpoints" / f"seed_{seed}_{safe_group}.pt"
            defense_sha = save_defense_checkpoint(defense_path, model, {
                "seed": seed, "defense_group": group, "selected_ratio_manifest_sha256": selected_sha,
                "code_commit": code, "config_sha256": config_sha,
            })
            rows.append({
                "seed": seed, "code_commit": code, "config_sha256": config_sha,
                "checkpoint_sha256": checkpoint_sha, "defense_checkpoint_sha256": defense_sha,
                "defense_group": group, "ranking_method": cfg["defense"]["ranking_method"],
                "target_layer": cfg["defense"]["target_layer"], "selected_prune_ratio": group_nominal,
                "pruned_channels": len(group_pruned), "actual_prune_ratio": group_actual,
                "ca_val": ca_val, **metrics, "finetune_epochs": epochs, "best_epoch": best_epoch,
                "split_manifest_sha256": split_sha, "eval_cache_sha256": cache_sha,
                "selected_ratio_manifest_sha256": selected_sha,
                "batchnorm_state_unchanged": bool(precheck_flags["bn_state_unchanged_synthetic"] and precheck_flags["bn_state_unchanged_clean_validation"]),
                "rng_state_unchanged": bool(precheck_flags["rng_state_unchanged_synthetic"] and precheck_flags["rng_state_unchanged_clean_validation"]),
                "mask_assertion_passed": True,
            })
            LOGGER.info("RESULT seed=%s group=%s ca=%.6f asr=%.6f fpr_es=%.6f fpr_nes=%.6f",
                        seed, group, metrics["ca_test"], metrics["asr"], metrics["fpr_es"], metrics["fpr_nes"])
        LOGGER.info("EVALUATE_GATE seed=%s zero_prediction_equal=%s zero_metric_equal=%s cache_sha=%s",
                    seed, zero_prediction_equal, zero_metric_equal, cache_sha)
    write_csv(output_dir / "small_scale_results_by_seed.csv", rows)
    summarize_results(rows, output_dir / "small_scale_results_summary.csv")
    LOGGER.info("EVALUATE complete rows=%s cache_manifest_sha=%s", len(rows), sha256_file(cache_manifest_path))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=("precheck", "train-attack", "calibrate", "evaluate"))
    parser.add_argument("--config", default="configs/mnist_hcb_fp_small.yaml")
    parser.add_argument("--seeds", nargs="*", type=int)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config_path = Path(args.config).resolve()
    cfg = load_config(config_path)
    output_dir = Path(cfg["output_dir"])
    setup_logging(output_dir)
    seed_all(int(cfg["seeds"][0]), bool(cfg["deterministic"]))
    device_name = str(cfg.get("device", "cuda"))
    if device_name.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")
    device = torch.device(device_name)
    LOGGER.info("stage=%s device=%s code_commit=%s config_sha256=%s", args.stage, device, git_commit(), sha256_file(config_path))
    if args.stage == "precheck":
        precheck(cfg, config_path, output_dir, device)
    elif args.stage == "train-attack":
        train_attack(cfg, config_path, output_dir, device, args.seeds)
    elif args.stage == "calibrate":
        calibrate(cfg, config_path, output_dir, device)
    elif args.stage == "evaluate":
        evaluate(cfg, config_path, output_dir, device)


if __name__ == "__main__":
    main()
