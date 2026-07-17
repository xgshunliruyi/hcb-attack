#!/usr/bin/env python3
"""MAD anomaly detection on reverse-engineered trigger L1 norms."""

import json, os, sys
import numpy as np


def mad_anomaly_detection(l1_norms, target_class=0, threshold=2.0):
    """
    Detect if any class has anomalously small L1 norm using MAD.

    Args:
        l1_norms: dict {class_idx: l1_norm_value}
        target_class: the HCB target class index
        threshold: anomaly index threshold (default 2.0 per Neural Cleanse paper)

    Returns:
        dict with detection results
    """
    values = np.array(list(l1_norms.values()))
    classes = np.array(list(l1_norms.keys()))

    median = np.median(values)
    mad = np.median(np.abs(values - median))

    # Anomaly index for each class
    anomaly_indices = {}
    for c in classes:
        if mad > 0:
            anomaly_indices[int(c)] = float(values[classes == c][0] / (1.4826 * mad))
        else:
            anomaly_indices[int(c)] = 1.0

    # Target class specific
    target_l1 = l1_norms.get(str(target_class), l1_norms.get(target_class, None))
    target_anomaly = anomaly_indices.get(target_class, None)

    detected = target_anomaly is not None and target_anomaly > threshold

    results = {
        'median_l1': float(median),
        'mad': float(mad),
        'target_class': target_class,
        'target_l1_norm': float(target_l1) if target_l1 is not None else None,
        'target_anomaly_index': float(target_anomaly) if target_anomaly is not None else None,
        'detection_threshold': threshold,
        'detected': bool(detected),
        'all_l1_norms': {int(k): float(v) for k, v in l1_norms.items()},
        'all_anomaly_indices': {int(k): float(v) for k, v in anomaly_indices.items()},
    }

    # Find any class that would be detected (anomaly > threshold)
    detected_classes = [c for c, a in anomaly_indices.items() if a > threshold]
    results['detected_classes'] = detected_classes

    # Sort classes by L1 norm (smallest first = most suspicious)
    sorted_by_l1 = sorted(l1_norms.items(), key=lambda x: x[1])
    results['top5_smallest_l1'] = [(int(c), float(v)) for c, v in sorted_by_l1[:5]]

    return results


def print_report(results):
    """Print human-readable detection report."""
    print('=' * 60)
    print('Neural Cleanse MAD Anomaly Detection Report')
    print('=' * 60)
    print(f'Median L1 norm:     {results["median_l1"]:.2f}')
    print(f'MAD:                {results["mad"]:.2f}')
    print(f'Detection threshold: {results["detection_threshold"]}')
    print(f'')
    print(f'Target class:       {results["target_class"]}')
    print(f'Target L1 norm:     {results["target_l1_norm"]:.2f}')
    print(f'Target anomaly idx: {results["target_anomaly_index"]:.4f}')
    print(f'')
    if results['detected']:
        print(f'RESULT: TARGET CLASS DETECTED AS ANOMALOUS (index > {results["detection_threshold"]})')
    else:
        print(f'RESULT: Target class NOT detected as anomalous (index <= {results["detection_threshold"]})')

    print(f'')
    print(f'All detected classes (index > {results["detection_threshold"]}): {results["detected_classes"]}')
    print(f'')
    print('Top 5 smallest L1 norms (most suspicious):')
    for c, v in results['top5_smallest_l1']:
        marker = ' <-- TARGET' if c == results['target_class'] else ''
        print(f'  Class {c:3d}: L1={v:.2f}{marker}')
    print('=' * 60)


if __name__ == '__main__':
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument('--l1_norms', default='/root/workspace/HCB/neural-cleanse/outputs/l1_norms.json')
    ap.add_argument('--target_class', type=int, default=0)
    ap.add_argument('--output', default='/root/workspace/HCB/neural-cleanse/outputs/nc_detection.json')
    args = ap.parse_args()

    with open(args.l1_norms, 'r') as f:
        l1_norms = json.load(f)

    results = mad_anomaly_detection(l1_norms, target_class=args.target_class)
    print_report(results)

    with open(args.output, 'w') as f:
        json.dump(results, f, indent=2)
    print(f'\nResults saved to {args.output}')
