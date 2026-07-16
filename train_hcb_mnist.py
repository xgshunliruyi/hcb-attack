#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import yaml

from mnist_hcb import (Net, append_csv, build_attack_data, build_eval_cache, evaluate, git_commit,
                       loader, load_raw, make_manifests, seed_all, sha256_file)


def train_one(seed: int, cfg: dict, smoke_epochs: int | None = None):
    seed_all(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out = Path(cfg["output_dir"])
    run_dir = out / f"seed_{seed}"
    manifest_dir = run_dir / "manifests"
    checkpoint_dir = run_dir / "checkpoints"
    log_dir = run_dir / "logs"
    for path in (manifest_dir, checkpoint_dir, log_dir):
        path.mkdir(parents=True, exist_ok=True)

    train_images, train_labels, test_images, test_labels = load_raw(cfg["data_dir"])
    split, types = make_manifests(train_labels, seed, manifest_dir)
    x, y, ordered, ratios = build_attack_data(train_images, train_labels, types, seed)
    transform_manifest = manifest_dir / f"attack_transforms_seed_{seed}.json"
    transform_manifest.write_text(json.dumps({
        "seed": seed, "ordered_original_indices": ordered.tolist(), "sampled_green_ratios": ratios,
        "trigger_slice": [25, 28, 25, 28], "trigger_color": [0.5, 0.5, 0.5],
        "low_green_range": [0.0, 0.3], "high_green_range": [0.3, 1.0],
    }, indent=2), encoding="utf-8")

    cache_path = run_dir / "eval_cache.pt"
    eval_manifest = manifest_dir / f"eval_transforms_seed_{seed}.json"
    build_eval_cache(test_images, test_labels, seed, cache_path, eval_manifest)

    model = Net(num_classes=10).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=float(cfg["attack"]["learning_rate"]), weight_decay=0)
    epochs = smoke_epochs or int(cfg["attack"]["epochs"])
    batch_size = int(cfg["attack"]["batch_size"])
    train_loader = loader(x, y, batch_size, True, seed, workers=0)
    log_path = log_dir / "attack_train.jsonl"
    start = time.time()
    for epoch in range(1, epochs + 1):
        model.train()
        total = 0.0
        for batch_x, batch_y in train_loader:
            batch_x, batch_y = batch_x.to(device, non_blocking=True), batch_y.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            loss = F.cross_entropy(model(batch_x), batch_y)
            loss.backward()
            optimizer.step()
            total += float(loss.item()) * len(batch_y)
        record = {"epoch": epoch, "train_loss": total / len(y), "elapsed_seconds": time.time() - start}
        with log_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record) + "\n")
        print(f"seed={seed} epoch={epoch}/{epochs} loss={record['train_loss']:.6f}", flush=True)
        if epoch % 10 == 0 and epoch != epochs:
            torch.save({"epoch": epoch, "model_state": model.state_dict(), "optimizer_state": optimizer.state_dict(),
                        "seed": seed, "config": cfg, "code_commit": git_commit()},
                       checkpoint_dir / f"attack_seed_{seed}_epoch_{epoch}.pt")

    final_path = checkpoint_dir / (f"attack_seed_{seed}.pt" if smoke_epochs is None else f"smoke_attack_seed_{seed}.pt")
    torch.save({"epoch": epochs, "model_state": model.state_dict(), "optimizer_state": optimizer.state_dict(),
                "optimizer": {"name": "Adam", "lr": cfg["attack"]["learning_rate"], "weight_decay": 0},
                "seed": seed, "config": cfg, "code_commit": git_commit(),
                "split_manifest": str(manifest_dir / f"split_seed_{seed}.json"),
                "attack_type_manifest": str(manifest_dir / f"attack_types_seed_{seed}.json")}, final_path)
    checkpoint_hash = sha256_file(final_path)

    cache = torch.load(cache_path, map_location="cpu", weights_only=False)
    cache["images"] = {k: v.float() for k, v in cache["images"].items()}
    metrics = evaluate(model, cache, int(cfg["evaluation"]["batch_size"]), device)
    baseline = {"seed": seed, "checkpoint": str(final_path), "checkpoint_sha256": checkpoint_hash,
                "runtime_seconds": time.time() - start, **metrics}
    (run_dir / "baseline_metrics.json").write_text(json.dumps(baseline, indent=2), encoding="utf-8")
    append_csv(out / "attack_baselines.csv", baseline)
    print(json.dumps(baseline, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--seeds", nargs="+", type=int)
    parser.add_argument("--smoke-epochs", type=int)
    parser.add_argument("--output-dir")
    args = parser.parse_args()
    cfg = yaml.safe_load(Path(args.config).read_text())
    if args.output_dir:
        cfg["output_dir"] = args.output_dir
    for seed in args.seeds or cfg["seeds"]:
        train_one(seed, cfg, args.smoke_epochs)


if __name__ == "__main__":
    main()
