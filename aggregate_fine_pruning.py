#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import yaml

from mnist_hcb import (Net, add_scattered_green, add_trigger, load_checkpoint, load_raw, pad_rgb,
                       predict, seed_all)


def collect(cfg: dict) -> pd.DataFrame:
    root = Path(cfg["output_dir"])
    frames = []
    for seed in cfg["seeds"]:
        path = root / f"seed_{seed}" / "metrics_long.csv"
        if not path.exists():
            raise FileNotFoundError(path)
        frames.append(pd.read_csv(path))
    data = pd.concat(frames, ignore_index=True)
    data.to_csv(root / "metrics_long.csv", index=False)
    return data


def selected_rows(cfg: dict, data: pd.DataFrame):
    root = Path(cfg["output_dir"])
    selections = []
    for seed in cfg["seeds"]:
        path = root / f"seed_{seed}" / "selected_operating_points.csv"
        part = pd.read_csv(path)
        selections.append(part)
    selections = pd.concat(selections, ignore_index=True)
    selections.to_csv(root / "selected_operating_points.csv", index=False)
    selected_1 = selections[np.isclose(selections.ca_budget_pp, 1.0)]
    main = []
    for seed in cfg["seeds"]:
        seed_data = data[data.seed == seed]
        ratio = int(selected_1[selected_1.seed == seed].iloc[0].selected_nominal_ratio)
        main.append(seed_data[seed_data.defense_group == "No Defense"].iloc[0])
        main.append(seed_data[seed_data.defense_group == "Fine-Tuning Only"].iloc[0])
        main.append(seed_data[(seed_data.defense_group == "Pruning Only") &
                              (seed_data.ranking_method == "mean_abs_activation") &
                              (seed_data.nominal_prune_ratio == ratio)].iloc[0])
        main.append(seed_data[(seed_data.defense_group == "Fine-Pruning") &
                              (seed_data.nominal_prune_ratio == ratio)].iloc[0])
    main = pd.DataFrame(main)
    main.to_csv(root / "main_results_by_seed.csv", index=False)
    metrics = ["ca_test", "ca_ne", "asr", "fpr_es", "fpr_nes", "acc_es", "acc_nes"]
    summary = main.groupby("defense_group")[metrics].agg(["mean", "std"])
    summary.to_csv(root / "main_results_summary.csv")
    return selections, main, summary


def make_plots(cfg: dict, data: pd.DataFrame, report_dir: Path):
    primary = data[(data.ranking_method == "mean_abs_activation") &
                   data.defense_group.isin(["Pruning Only", "Fine-Pruning"])]
    colors = {"Pruning Only": "#4C78A8", "Fine-Pruning": "#E45756"}
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.6), sharex=True)
    for group in ["Pruning Only", "Fine-Pruning"]:
        part = primary[primary.defense_group == group]
        grouped = part.groupby("nominal_prune_ratio")
        x = np.array(sorted(part.nominal_prune_ratio.unique()))
        for ax, metric, label in zip(axes, ["ca_test", "asr"], ["Clean accuracy (%)", "ASR (%)"]):
            mean = grouped[metric].mean().reindex(x).to_numpy()
            std = grouped[metric].std().reindex(x).to_numpy()
            ax.plot(x, mean, marker="o", ms=3, label=group, color=colors[group])
            ax.fill_between(x, mean - std, mean + std, alpha=.18, color=colors[group])
            ax.set_ylabel(label); ax.set_xlabel("Nominal pruned channels (%)"); ax.grid(alpha=.25)
    axes[0].legend(frameon=False)
    fig.tight_layout(); fig.savefig(report_dir / "fig_pruning_tradeoff.pdf"); plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(9, 3.6), sharex=True)
    for group in ["Pruning Only", "Fine-Pruning"]:
        part = primary[primary.defense_group == group]
        grouped = part.groupby("nominal_prune_ratio")
        x = np.array(sorted(part.nominal_prune_ratio.unique()))
        for ax, metric, label in zip(axes, ["fpr_es", "fpr_nes"], ["FPR_ES (%)", "FPR_NES (%)"]):
            mean = grouped[metric].mean().reindex(x).to_numpy()
            std = grouped[metric].std().reindex(x).to_numpy()
            ax.plot(x, mean, marker="o", ms=3, label=group, color=colors[group])
            ax.fill_between(x, mean - std, mean + std, alpha=.18, color=colors[group])
            ax.set_ylabel(label); ax.set_xlabel("Nominal pruned channels (%)"); ax.grid(alpha=.25)
    axes[0].legend(frameon=False)
    fig.tight_layout(); fig.savefig(report_dir / "fig_fpr_tradeoff.pdf"); plt.close(fig)


def write_latex(cfg: dict, selections: pd.DataFrame, main: pd.DataFrame, report_dir: Path):
    metrics = ["ca_test", "asr", "fpr_es", "fpr_nes"]
    order = ["No Defense", "Pruning Only", "Fine-Tuning Only", "Fine-Pruning"]
    lines = ["\\begin{tabular}{lrrrr}", "\\toprule", "Group & CA & ASR & FPR$_{ES}$ & FPR$_{NES}$ \\\\", "\\midrule"]
    for group in order:
        part = main[main.defense_group == group]
        cells = [f"{part[m].mean():.2f} $\\pm$ {part[m].std(ddof=1):.2f}" for m in metrics]
        lines.append(group + " & " + " & ".join(cells) + " \\\\")
    lines += ["\\bottomrule", "\\end{tabular}"]
    (report_dir / "table_defense_main.tex").write_text("\n".join(lines) + "\n")

    budget_rows = []
    data = pd.read_csv(Path(cfg["output_dir"]) / "metrics_long.csv")
    for _, selected in selections.iterrows():
        seed, ratio, budget = int(selected.seed), int(selected.selected_nominal_ratio), selected.ca_budget_pp
        for group in ["Pruning Only", "Fine-Pruning"]:
            row = data[(data.seed == seed) & (data.defense_group == group) &
                       (data.ranking_method == "mean_abs_activation") &
                       (data.nominal_prune_ratio == ratio)].iloc[0]
            budget_rows.append({"budget": budget, "seed": seed, "group": group, "ratio": ratio,
                                **{m: row[m] for m in metrics}})
    budget = pd.DataFrame(budget_rows)
    budget.to_csv(Path(cfg["output_dir"]) / "ca_budget_sensitivity.csv", index=False)
    lines = ["\\begin{tabular}{llrrrrr}", "\\toprule",
             "Budget & Group & Ratio & CA & ASR & FPR$_{ES}$ & FPR$_{NES}$ \\\\", "\\midrule"]
    for (b, g), part in budget.groupby(["budget", "group"], sort=True):
        lines.append(f"{b:.1f} & {g} & {part.ratio.mean():.1f} & " +
                     " & ".join(f"{part[m].mean():.2f}" for m in metrics) + " \\\\")
    lines += ["\\bottomrule", "\\end{tabular}"]
    (report_dir / "table_ca_budget_sensitivity.tex").write_text("\n".join(lines) + "\n")


def boundary_eval(cfg: dict, selections: pd.DataFrame, report_dir: Path):
    root = Path(cfg["output_dir"])
    output = root / "threshold_boundary.csv"
    if output.exists():
        boundary = pd.read_csv(output)
    else:
        _, _, test_images, test_labels = load_raw(cfg["data_dir"])
        labels = torch.from_numpy(test_labels.astype(np.int64))
        source = labels != int(cfg["target_label"])
        clean = pad_rgb(test_images)
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        rows = []
        for seed in cfg["seeds"]:
            seed_all(seed)
            run = root / f"seed_{seed}"
            ratio = int(selections[(selections.seed == seed) & np.isclose(selections.ca_budget_pp, 1.0)].iloc[0].selected_nominal_ratio)
            models = {}
            attack, _ = load_checkpoint(run / "checkpoints" / f"attack_seed_{seed}.pt", device)
            models["No Defense"] = attack
            prune, _ = load_checkpoint(run / "checkpoints" / f"attack_seed_{seed}.pt", device)
            scores = pd.read_csv(run / f"channel_scores_seed_{seed}.csv").sort_values("abs_rank")
            prune.set_pruned(scores.channel.to_numpy(), int(np.floor(250 * ratio / 100 + .5)))
            models["Pruning Only"] = prune
            ft = Net().to(device); ft.load_state_dict(torch.load(run / "checkpoints" / f"finetune_only_seed_{seed}.pt",
                                                                  map_location=device, weights_only=False)["model_state"])
            models["Fine-Tuning Only"] = ft
            fp = Net().to(device); fp.load_state_dict(torch.load(run / "checkpoints" /
                f"fine_pruning_seed_{seed}_ratio_{ratio:02d}.pt", map_location=device, weights_only=False)["model_state"])
            models["Fine-Pruning"] = fp
            for ratio_value in cfg["evaluation"]["boundary_ratios"]:
                for trigger in [False, True]:
                    data = clean.copy()
                    for idx in range(len(data)):
                        rng = np.random.default_rng(seed * 30_000_017 + idx * 31 + int(round(ratio_value * 100)) * 2 + int(trigger))
                        add_scattered_green(data[idx], (ratio_value, ratio_value), rng)
                        if trigger: add_trigger(data[idx])
                    tensor = torch.from_numpy(data)
                    for group, model in models.items():
                        pred = predict(model, tensor, int(cfg["evaluation"]["batch_size"]), device)
                        rows.append({"seed": seed, "defense_group": group, "selected_ratio": ratio,
                                     "green_ratio": ratio_value, "trigger": trigger,
                                     "target_prediction_rate": float((pred[source] == int(cfg["target_label"])).float().mean() * 100)})
        boundary = pd.DataFrame(rows); boundary.to_csv(output, index=False)
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.6), sharey=True)
    for ax, trigger in zip(axes, [False, True]):
        part = boundary[boundary.trigger == trigger]
        for group, group_data in part.groupby("defense_group"):
            curve = group_data.groupby("green_ratio").target_prediction_rate.mean()
            ax.plot(curve.index, curve.values, marker="o", ms=3, label=group)
        ax.axvline(.3, color="black", ls="--", lw=1); ax.grid(alpha=.25)
        ax.set_title("With trigger" if trigger else "Without trigger"); ax.set_xlabel("Green background ratio")
    axes[0].set_ylabel("Target-class prediction rate (%)"); axes[0].legend(frameon=False, fontsize=8)
    fig.tight_layout(); fig.savefig(report_dir / "fig_threshold_boundary.pdf"); plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/mnist_hcb_fp.yaml")
    parser.add_argument("--input")
    parser.add_argument("--output", default="reports/mnist_hcb_fine_pruning")
    parser.add_argument("--skip-boundary", action="store_true")
    args = parser.parse_args()
    cfg = yaml.safe_load(Path(args.config).read_text())
    if args.input: cfg["output_dir"] = args.input
    report_dir = Path(args.output); report_dir.mkdir(parents=True, exist_ok=True)
    data = collect(cfg)
    selections, main, summary = selected_rows(cfg, data)
    make_plots(cfg, data, report_dir)
    write_latex(cfg, selections, main, report_dir)
    if not args.skip_boundary: boundary_eval(cfg, selections, report_dir)
    print(summary)


if __name__ == "__main__":
    main()
