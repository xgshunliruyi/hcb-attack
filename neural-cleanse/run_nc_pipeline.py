#!/usr/bin/env python3
"""Neural Cleanse full pipeline: reverse → detect → unlearn → evaluate → summarize."""

import os, sys, json, time, subprocess

SCRIPTS_DIR = os.path.dirname(os.path.abspath(__file__))
OUTPUT_DIR = '/root/workspace/HCB/neural-cleanse/outputs'
MODEL_PATH = '/root/workspace/HCB/neural-cleanse/poisoned_model.pt'
PYTHON = '/root/miniconda3/bin/python'

def run_step(name, cmd):
    print(f'\n{"="*70}')
    print(f'STEP: {name}')
    print(f'CMD:  {cmd}')
    print(f'{"="*70}')
    t0 = time.time()
    result = subprocess.run(cmd, shell=True, cwd=SCRIPTS_DIR)
    elapsed = time.time() - t0
    if result.returncode != 0:
        print(f'STEP FAILED after {elapsed:.0f}s (exit code {result.returncode})')
        return False
    print(f'STEP COMPLETE in {elapsed:.0f}s')
    return True


def main():
    steps = [
        # Step 1: Trigger reverse engineering for all classes
        ('Trigger Reverse Engineering',
         f'{PYTHON} {SCRIPTS_DIR}/reverse_trigger.py '
         f'--model {MODEL_PATH} --output {OUTPUT_DIR}'),

        # Step 2: MAD anomaly detection
        ('MAD Anomaly Detection',
         f'{PYTHON} {SCRIPTS_DIR}/mad_detection.py '
         f'--l1_norms {OUTPUT_DIR}/l1_norms.json '
         f'--target_class 0 --output {OUTPUT_DIR}/nc_detection.json'),

        # Step 3: Unlearning with reversed trigger
        ('Neural Cleanse Unlearning',
         f'{PYTHON} {SCRIPTS_DIR}/unlearning.py '
         f'--model {MODEL_PATH} '
         f'--trigger {OUTPUT_DIR}/nc_reverse_triggers/class_000.pt '
         f'--output {OUTPUT_DIR} --epochs 10'),

        # Step 4: Evaluate defense
        ('Defense Evaluation',
         f'{PYTHON} {SCRIPTS_DIR}/evaluate_defense.py '
         f'--model {MODEL_PATH} '
         f'--unlearned_model {OUTPUT_DIR}/nc_unlearning/unlearned_model.pt '
         f'--output {OUTPUT_DIR}'),
    ]

    for name, cmd in steps:
        if not run_step(name, cmd):
            print(f'\nPipeline aborted at: {name}')
            sys.exit(1)

    # Step 5: Generate summary
    print(f'\n{"="*70}')
    print('GENERATING SUMMARY')
    print(f'{"="*70}')

    # Load all results
    with open(f'{OUTPUT_DIR}/nc_detection.json', 'r') as f:
        detection = json.load(f)
    with open(f'{OUTPUT_DIR}/nc_unlearning/eval_results.json', 'r') as f:
        eval_results = json.load(f)

    summary = {
        'experiment': 'Neural Cleanse vs HCB on TT100K',
        'model': 'ResNet50',
        'target_class': 0,
        'detection': {
            'target_anomaly_index': detection['target_anomaly_index'],
            'detected': detection['detected'],
            'median_l1': detection['median_l1'],
            'mad': detection['mad'],
            'target_l1_norm': detection['target_l1_norm'],
        },
        'defense_evaluation': {
            'baseline': eval_results['baseline'],
            'after_unlearning': eval_results['unlearned'],
            'deltas': eval_results['deltas'],
        },
    }

    with open(f'{OUTPUT_DIR}/nc_summary.json', 'w') as f:
        json.dump(summary, f, indent=2)

    # Print final summary
    print('\n' + '='*60)
    print('NEURAL CLEANSE EXPERIMENT SUMMARY')
    print('='*60)
    d = detection
    print(f'Detection: anomaly_index={d["target_anomaly_index"]:.4f} (threshold=2.0)')
    print(f'  -> {"DETECTED" if d["detected"] else "NOT DETECTED"}')
    e = eval_results
    print(f'Baseline:    CA={e["baseline"]["ca"]:.2f}% ASR={e["baseline"]["asr"]:.2f}%')
    print(f'After NC:    CA={e["unlearned"]["ca"]:.2f}% ASR={e["unlearned"]["asr"]:.2f}%')
    print(f'Delta:       dCA={e["deltas"]["delta_ca"]:+.2f}pp dASR={e["deltas"]["delta_asr"]:+.2f}pp')
    print(f'\nSummary saved to {OUTPUT_DIR}/nc_summary.json')
    print('Pipeline complete.')


if __name__ == '__main__':
    main()
