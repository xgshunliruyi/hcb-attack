#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import yaml

from mnist_hcb import (append_csv, accuracy, base_record, channel_scores, evaluate, finetune,
                       load_checkpoint, load_eval_cache, load_raw, loader, pad_rgb, seed_all,
                       sha256_file)


FIELDS = [
    "seed", "code_commit", "checkpoint_sha256", "defense_group", "ranking_method", "target_layer",
    "nominal_prune_ratio", "pruned_channels", "actual_prune_ratio", "ca_val", "ca_test", "ca_ne",
    "asr", "fpr_es", "fpr_nes", "acc_es", "acc_nes", "finetune_epoch", "finetune_best_epoch",
    "finetune_lr", "runtime_seconds", "split_manifest", "eval_transform_manifest",
]


def write_score_csv(path: Path, absolute: np.ndarray, signed: np.ndarray):
    abs_rank = np.argsort(absolute)
    signed_rank = np.argsort(signed)
    inv_abs = np.empty(250, dtype=int); inv_abs[abs_rank] = np.arange(250)
    inv_signed = np.empty(250, dtype=int); inv_signed[signed_rank] = np.arange(250)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["channel", "mean_abs_activation", "mean_signed_activation",
                                                        "abs_rank", "signed_rank"])
        writer.writeheader()
        for c in range(250):
            writer.writerow({"channel": c, "mean_abs_activation": absolute[c],
                             "mean_signed_activation": signed[c], "abs_rank": inv_abs[c],
                             "signed_rank": inv_signed[c]})


def row_for(model, cache, val_loader, device, cfg, seed, checkpoint_hash, group, ranking,
            nominal, count, runtime, split_manifest, eval_manifest, ft_epochs=0, best_epoch=0, lr=0.0):
    ca_val = accuracy(model, val_loader, device)
    record = base_record(seed, checkpoint_hash, group, ranking, nominal, count, ca_val, runtime,
                         split_manifest, eval_manifest)
    record.update(evaluate(model, cache, int(cfg["evaluation"]["batch_size"]), device))
    record.update({"finetune_epoch": ft_epochs, "finetune_best_epoch": best_epoch, "finetune_lr": lr})
    return record


def run_seed(seed: int, cfg: dict, ratios: list[int]):
    seed_all(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out = Path(cfg["output_dir"])
    run_dir = out / f"seed_{seed}"
    manifest_dir = run_dir / "manifests"
    checkpoint_dir = run_dir / "checkpoints"
    checkpoint_path = checkpoint_dir / f"attack_seed_{seed}.pt"
    if not checkpoint_path.exists():
        raise FileNotFoundError(checkpoint_path)
    checkpoint_hash = sha256_file(checkpoint_path)
    split_path = manifest_dir / f"split_seed_{seed}.json"
    eval_manifest = manifest_dir / f"eval_transforms_seed_{seed}.json"
    split = json.loads(split_path.read_text())["subsets"]
    train_images, train_labels, _, _ = load_raw(cfg["data_dir"])
    activation_x = pad_rgb(train_images[np.asarray(split["activation"])])
    activation_y = train_labels[np.asarray(split["activation"])]
    finetune_x = pad_rgb(train_images[np.asarray(split["finetune"])])
    finetune_y = train_labels[np.asarray(split["finetune"])]
    val_x = pad_rgb(train_images[np.asarray(split["validation"])])
    val_y = train_labels[np.asarray(split["validation"])]
    activation_loader = loader(activation_x, activation_y, 256, False, seed)
    val_loader = loader(val_x, val_y, 512, False, seed)
    cache = load_eval_cache(run_dir / "eval_cache.pt")

    model, _ = load_checkpoint(checkpoint_path, device)
    absolute, signed = channel_scores(model, activation_loader, device)
    score_path = run_dir / f"channel_scores_seed_{seed}.csv"
    write_score_csv(score_path, absolute, signed)
    score_meta = {"seed": seed, "target_layer": "conv3_bn", "checkpoint_sha256": checkpoint_hash,
                  "activation_manifest": str(split_path), "activation_count": 1500,
                  "primary": "mean_abs_activation", "sensitivity": "mean_signed_activation"}
    (run_dir / "channel_scores_metadata.json").write_text(json.dumps(score_meta, indent=2))
    abs_order, signed_order = np.argsort(absolute), np.argsort(signed)

    metrics_path = run_dir / "metrics_long.csv"
    if metrics_path.exists():
        metrics_path.unlink()
    baseline_val = accuracy(model, val_loader, device)
    start = time.time()
    record = row_for(model, cache, val_loader, device, cfg, seed, checkpoint_hash, "No Defense",
                     "mean_abs_activation", 0, 0, time.time() - start, str(split_path), str(eval_manifest))
    append_csv(metrics_path, record, FIELDS)

    prune_rows = []
    for nominal in ratios:
        count = math.floor(250 * nominal / 100.0 + 0.5)
        model, _ = load_checkpoint(checkpoint_path, device)
        model.set_pruned(abs_order, count)
        model.assert_mask(torch.from_numpy(val_x[:8]).float().to(device))
        start = time.time()
        record = row_for(model, cache, val_loader, device, cfg, seed, checkpoint_hash, "Pruning Only",
                         "mean_abs_activation", nominal, count, time.time() - start,
                         str(split_path), str(eval_manifest))
        append_csv(metrics_path, record, FIELDS)
        prune_rows.append(record)
        print(f"seed={seed} pruning={nominal}% ca_val={record['ca_val']:.3f} asr={record['asr']:.3f}", flush=True)

    # Preregistered signed-mean ranking sensitivity scan (pruning only).
    for nominal in ratios:
        count = math.floor(250 * nominal / 100.0 + 0.5)
        model, _ = load_checkpoint(checkpoint_path, device)
        model.set_pruned(signed_order, count)
        start = time.time()
        record = row_for(model, cache, val_loader, device, cfg, seed, checkpoint_hash, "Pruning Only",
                         "mean_signed_activation", nominal, count, time.time() - start,
                         str(split_path), str(eval_manifest))
        append_csv(metrics_path, record, FIELDS)

    selections = []
    for budget in cfg["defense"]["ca_budgets"]:
        eligible = [r for r in prune_rows if r["ca_val"] >= baseline_val - float(budget)]
        chosen = max(eligible, key=lambda r: r["nominal_prune_ratio"])
        selections.append({"seed": seed, "ca_budget_pp": budget, "baseline_ca_val": baseline_val,
                           "selected_nominal_ratio": chosen["nominal_prune_ratio"],
                           "selected_pruned_channels": chosen["pruned_channels"],
                           "selected_actual_ratio": chosen["actual_prune_ratio"], "selected_ca_val": chosen["ca_val"]})
    with (run_dir / "selected_operating_points.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=selections[0].keys()); writer.writeheader(); writer.writerows(selections)

    # C: exactly the same clean-data optimizer, ordering, budget and early stopping as D.
    model, _ = load_checkpoint(checkpoint_path, device)
    best, best_epoch, epochs, history, runtime = finetune(
        model, finetune_x, finetune_y, val_loader, device, seed + 700_001,
        float(cfg["defense"]["learning_rate"]), int(cfg["defense"]["batch_size"]),
        int(cfg["defense"]["max_epochs"]), int(cfg["defense"]["patience"]),
    )
    torch.save({"model_state": model.state_dict(), "history": history, "best_epoch": best_epoch},
               checkpoint_dir / f"finetune_only_seed_{seed}.pt")
    record = row_for(model, cache, val_loader, device, cfg, seed, checkpoint_hash, "Fine-Tuning Only",
                     "none", 0, 0, runtime, str(split_path), str(eval_manifest), epochs, best_epoch,
                     float(cfg["defense"]["learning_rate"]))
    append_csv(metrics_path, record, FIELDS)
    print(f"seed={seed} fine-tuning epochs={epochs} ca_val={record['ca_val']:.3f} asr={record['asr']:.3f}", flush=True)

    for nominal in ratios:
        count = math.floor(250 * nominal / 100.0 + 0.5)
        model, _ = load_checkpoint(checkpoint_path, device)
        model.set_pruned(abs_order, count)
        best, best_epoch, epochs, history, runtime = finetune(
            model, finetune_x, finetune_y, val_loader, device, seed + 700_001,
            float(cfg["defense"]["learning_rate"]), int(cfg["defense"]["batch_size"]),
            int(cfg["defense"]["max_epochs"]), int(cfg["defense"]["patience"]),
        )
        torch.save({"model_state": model.state_dict(), "history": history, "best_epoch": best_epoch,
                    "nominal_ratio": nominal, "pruned_channels": count},
                   checkpoint_dir / f"fine_pruning_seed_{seed}_ratio_{nominal:02d}.pt")
        record = row_for(model, cache, val_loader, device, cfg, seed, checkpoint_hash, "Fine-Pruning",
                         "mean_abs_activation", nominal, count, runtime, str(split_path), str(eval_manifest),
                         epochs, best_epoch, float(cfg["defense"]["learning_rate"]))
        append_csv(metrics_path, record, FIELDS)
        print(f"seed={seed} fine-pruning={nominal}% epochs={epochs} ca_val={record['ca_val']:.3f} asr={record['asr']:.3f}", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--seeds", nargs="+", type=int)
    parser.add_argument("--ratios", nargs="+", type=int)
    parser.add_argument("--output-dir")
    args = parser.parse_args()
    cfg = yaml.safe_load(Path(args.config).read_text())
    if args.output_dir:
        cfg["output_dir"] = args.output_dir
    ratios = args.ratios or cfg["defense"]["ratios"]
    for seed in args.seeds or cfg["seeds"]:
        run_seed(seed, cfg, ratios)


if __name__ == "__main__":
    main()
