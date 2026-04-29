#!/usr/bin/env python3
"""
Cross-cell 5-seed re-run
=========================
Re-runs the cross-cell generalization experiment (B5, B6, B7) with all 5 seeds
and updates aggregated_results.json with mean +/- std.

Usage:
    python compute_crosscell_5seed.py
"""

import json
import sys
import time
import warnings
from pathlib import Path
from collections import defaultdict

import numpy as np

warnings.filterwarnings('ignore')

SCRIPT_DIR = Path(__file__).resolve().parent
RESULTS_DIR = SCRIPT_DIR / "results"
SEEDS = [42, 123, 456, 789, 1024]
METHODS = ['fine_tuning', 'ewc', 'si', 'lwf', 'joint', 'picl']


def main():
    print("=" * 70)
    print("Cross-cell 5-seed re-run")
    print("=" * 70)

    sys.path.insert(0, str(SCRIPT_DIR))

    from run_experiments import (
        load_dataset, prepare_data, run_method, cross_cell_evaluation,
        set_seed, DATASET_PATH
    )

    print("\n  Loading dataset...")
    raw_data = load_dataset(DATASET_PATH)
    splits, scaler = prepare_data(raw_data)

    cross_cell_all = {}
    for method in METHODS:
        cross_cell_all[method] = {}
        for cell in ['B5', 'B6', 'B7']:
            cross_cell_all[method][cell] = {'rmse': [], 'mae': [], 'r2': [], 'pvr': []}

    for si, seed in enumerate(SEEDS):
        print(f"\n  Seed {seed} ({si+1}/{len(SEEDS)})...")
        for method in METHODS:
            t0 = time.time()
            res, model, _ = run_method(method, splits, seed)
            dt = time.time() - t0

            cc = cross_cell_evaluation(model, splits)
            for cell, metrics in cc.items():
                for metric_name, metric_val in metrics.items():
                    cross_cell_all[method][cell][metric_name].append(float(metric_val))

            print(f"    {method}: B7 RMSE={cc['B7']['rmse']:.2f}% ({dt:.1f}s)")

    # Aggregate
    cross_cell_aggregated = {}
    for method in METHODS:
        cross_cell_aggregated[method] = {}
        for cell in ['B5', 'B6', 'B7']:
            cross_cell_aggregated[method][cell] = {}
            for metric_name in ['rmse', 'mae', 'r2', 'pvr']:
                vals = cross_cell_all[method][cell][metric_name]
                cross_cell_aggregated[method][cell][metric_name] = {
                    'mean': float(np.mean(vals)),
                    'std': float(np.std(vals)),
                    'values': vals,
                }

    # Save standalone
    cc_output_path = RESULTS_DIR / 'cross_cell_5seed.json'
    with open(cc_output_path, 'w') as f:
        json.dump(cross_cell_aggregated, f, indent=2)
    print(f"\n  Saved cross-cell 5-seed results to {cc_output_path}")

    # Update aggregated_results.json
    agg_path = RESULTS_DIR / 'aggregated_results.json'
    with open(agg_path) as f:
        agg = json.load(f)

    agg['cross_cell_results_5seed'] = {}
    for method in METHODS:
        agg['cross_cell_results_5seed'][method] = {}
        for cell in ['B5', 'B6', 'B7']:
            agg['cross_cell_results_5seed'][method][cell] = {}
            for metric in ['rmse', 'mae', 'r2', 'pvr']:
                agg['cross_cell_results_5seed'][method][cell][metric] = {
                    'mean': cross_cell_aggregated[method][cell][metric]['mean'],
                    'std': cross_cell_aggregated[method][cell][metric]['std'],
                }

    with open(agg_path, 'w') as f:
        json.dump(agg, f, indent=2)
    print(f"  Updated aggregated_results.json with cross_cell_results_5seed")

    # Summary
    print("\n" + "=" * 70)
    print("CROSS-CELL 5-SEED SUMMARY")
    print("=" * 70)
    for method in METHODS:
        print(f"\n  {method}:")
        for cell in ['B5', 'B6', 'B7']:
            cc = cross_cell_aggregated[method][cell]
            print(f"    {cell}: RMSE={cc['rmse']['mean']:.2f}+/-{cc['rmse']['std']:.2f}  "
                  f"MAE={cc['mae']['mean']:.2f}+/-{cc['mae']['std']:.2f}  "
                  f"R2={cc['r2']['mean']:.3f}+/-{cc['r2']['std']:.3f}  "
                  f"PVR={cc['pvr']['mean']:.3f}+/-{cc['pvr']['std']:.3f}")

    print("\n" + "=" * 70)
    print("Done.")
    print("=" * 70)


if __name__ == '__main__':
    main()
