#!/usr/bin/env python3
"""
Wilcoxon signed-rank p-values + Cross-cell 5-seed re-run
=========================================================
For: "Physics-Informed Continual Learning for Battery SOH Estimation"
Target: Elsevier Journal of Power Sources

Task 1: Extract per-seed metrics from cumulative intermediate files and
         compute Wilcoxon signed-rank tests for PI-CL vs each baseline.
Task 2: Re-run cross-cell generalization experiment with all 5 seeds.

Usage:
    python compute_wilcoxon_and_crosscell.py
"""

import json
import sys
import time
import warnings
from pathlib import Path
from collections import defaultdict

import numpy as np
from scipy import stats

warnings.filterwarnings('ignore')

SCRIPT_DIR = Path(__file__).resolve().parent
RESULTS_DIR = SCRIPT_DIR / "results"
SEEDS = [42, 123, 456, 789, 1024]
METHODS = ['fine_tuning', 'ewc', 'si', 'lwf', 'joint', 'picl']
MAIN_METRICS = ['overall_rmse', 'overall_mae', 'overall_r2', 'pvr', 'bwt']

ABLATION_VARIANTS = ['picl_full', 'picl_no_replay', 'picl_data_only', 'picl_phys_only']
ABLATION_METRICS = ['overall_rmse', 'overall_mae', 'pvr', 'bwt']


def extract_per_seed_values():
    """
    The intermediate files are CUMULATIVE: intermediate_seed_42.json has n=1
    (just seed 42), intermediate_seed_123.json has n=2 (seeds 42+123), etc.

    To recover individual seed values, we use:
      value_at_seed_k = mean_k * n_k - mean_{k-1} * n_{k-1}

    For seed 42 (n=1): value = mean * 1
    For seed 123 (n=2): value = mean_2 * 2 - mean_1 * 1
    etc.
    """
    # Load all intermediate files
    intermediates = {}
    for seed in SEEDS:
        fp = RESULTS_DIR / f'intermediate_seed_{seed}.json'
        if not fp.exists():
            print(f"  WARNING: {fp} not found")
            continue
        with open(fp) as f:
            intermediates[seed] = json.load(f)

    if len(intermediates) != 5:
        print(f"  ERROR: Expected 5 intermediate files, found {len(intermediates)}")
        return None

    # Extract per-seed values
    per_seed = {method: {metric: [] for metric in MAIN_METRICS} for method in METHODS}

    for method in METHODS:
        for metric in MAIN_METRICS:
            prev_sum = 0.0
            for i, seed in enumerate(SEEDS):
                data = intermediates[seed]
                if method not in data or metric not in data[method]:
                    print(f"  WARNING: {method}/{metric} missing from seed {seed}")
                    per_seed[method][metric].append(None)
                    continue
                n = data[method][metric]['n']
                current_mean = data[method][metric]['mean']
                current_sum = current_mean * n
                individual_value = current_sum - prev_sum
                per_seed[method][metric].append(individual_value)
                prev_sum = current_sum

    return per_seed


def compute_wilcoxon_tests(per_seed):
    """
    Compute Wilcoxon signed-rank tests for PI-CL vs each baseline.

    IMPORTANT NOTE: With n=5 paired observations, the Wilcoxon signed-rank
    test has very limited statistical power. The minimum achievable p-value
    is 2/(2^5) = 0.0625 (when all 5 differences have the same sign and are
    ranked consistently). This means it is IMPOSSIBLE to achieve p < 0.05
    with only 5 observations using the exact Wilcoxon test.

    We report the p-values honestly but flag this limitation.
    """
    results = {
        'metadata': {
            'n_seeds': len(SEEDS),
            'seeds': SEEDS,
            'test': 'Wilcoxon signed-rank (two-sided)',
            'correction': 'Holm-Bonferroni',
            'minimum_achievable_pvalue': 0.0625,
            'note': ('With only n=5 paired observations, the minimum possible '
                     'p-value for Wilcoxon signed-rank test is 0.0625. This means '
                     'statistical significance at alpha=0.05 is IMPOSSIBLE to '
                     'achieve. P-values are reported for transparency but should '
                     'be interpreted as indicative of effect direction and '
                     'consistency, not as formal hypothesis tests. Effect sizes '
                     '(mean difference, Cohen d) are more informative.')
        },
        'picl_vs_baselines': {},
        'ablation_comparisons': {},
        'holm_bonferroni_corrected': {},
    }

    # PI-CL vs each baseline
    baselines = ['fine_tuning', 'ewc', 'si', 'lwf', 'joint']
    all_pvalues = []  # For Holm-Bonferroni correction
    all_labels = []

    for baseline in baselines:
        comparison_key = f'picl_vs_{baseline}'
        results['picl_vs_baselines'][comparison_key] = {}

        for metric in MAIN_METRICS:
            picl_vals = np.array(per_seed['picl'][metric])
            base_vals = np.array(per_seed[baseline][metric])

            if None in picl_vals or None in base_vals:
                results['picl_vs_baselines'][comparison_key][metric] = {
                    'error': 'missing data'
                }
                continue

            diffs = picl_vals - base_vals
            mean_diff = float(np.mean(diffs))
            std_diff = float(np.std(diffs, ddof=1))

            # Cohen's d (paired)
            if std_diff > 1e-10:
                cohens_d = mean_diff / std_diff
            else:
                cohens_d = float('inf') if abs(mean_diff) > 1e-10 else 0.0

            # Determine if lower is better or higher is better
            lower_is_better = metric in ['overall_rmse', 'overall_mae', 'pvr']
            if lower_is_better:
                picl_better_count = int(np.sum(diffs < 0))
            else:
                picl_better_count = int(np.sum(diffs > 0))

            # Wilcoxon signed-rank test
            try:
                # Check if all differences are zero
                if np.all(np.abs(diffs) < 1e-10):
                    p_value = 1.0
                    statistic = 0.0
                else:
                    stat_result = stats.wilcoxon(picl_vals, base_vals,
                                                  alternative='two-sided',
                                                  method='exact')
                    statistic = float(stat_result.statistic)
                    p_value = float(stat_result.pvalue)
            except Exception as e:
                statistic = float('nan')
                p_value = float('nan')

            entry = {
                'picl_values': [float(v) for v in picl_vals],
                'baseline_values': [float(v) for v in base_vals],
                'differences': [float(d) for d in diffs],
                'mean_difference': mean_diff,
                'std_difference': std_diff,
                'cohens_d_paired': float(cohens_d),
                'picl_better_count': picl_better_count,
                'total_seeds': len(SEEDS),
                'wilcoxon_statistic': statistic,
                'p_value_uncorrected': p_value,
                'lower_is_better': lower_is_better,
            }

            results['picl_vs_baselines'][comparison_key][metric] = entry
            all_pvalues.append(p_value)
            all_labels.append(f'{comparison_key}/{metric}')

    # Holm-Bonferroni correction
    if all_pvalues:
        n_tests = len(all_pvalues)
        sorted_indices = np.argsort(all_pvalues)
        corrected = np.ones(n_tests)

        for rank_idx, orig_idx in enumerate(sorted_indices):
            corrected[orig_idx] = min(1.0, all_pvalues[orig_idx] * (n_tests - rank_idx))

        # Enforce monotonicity
        for rank_idx in range(1, len(sorted_indices)):
            i = sorted_indices[rank_idx]
            j = sorted_indices[rank_idx - 1]
            corrected[i] = max(corrected[i], corrected[j])

        for idx, (label, p_raw, p_corr) in enumerate(zip(all_labels, all_pvalues, corrected)):
            results['holm_bonferroni_corrected'][label] = {
                'p_uncorrected': float(p_raw),
                'p_corrected': float(p_corr),
                'significant_at_0_05': bool(p_corr < 0.05),
                'significant_at_0_10': bool(p_corr < 0.10),
            }

    return results


def compute_ablation_wilcoxon(per_seed_ablation):
    """
    Compute Wilcoxon for ablation comparisons: picl_full vs each ablation variant.
    These are separate from the main comparisons (different experiment).
    """
    if per_seed_ablation is None:
        return {'note': 'No per-seed ablation data available'}

    results = {}
    comparisons = [
        ('picl_full', 'picl_no_replay'),
        ('picl_full', 'picl_data_only'),
        ('picl_full', 'picl_phys_only'),
    ]

    for full_name, variant_name in comparisons:
        key = f'{full_name}_vs_{variant_name}'
        results[key] = {}

        for metric in ABLATION_METRICS:
            if full_name not in per_seed_ablation or variant_name not in per_seed_ablation:
                results[key][metric] = {'error': f'missing ablation data for {variant_name}'}
                continue

            full_vals = np.array(per_seed_ablation[full_name].get(metric, []))
            var_vals = np.array(per_seed_ablation[variant_name].get(metric, []))

            if len(full_vals) != 5 or len(var_vals) != 5:
                results[key][metric] = {'error': f'incomplete data: {len(full_vals)} vs {len(var_vals)}'}
                continue

            diffs = full_vals - var_vals
            mean_diff = float(np.mean(diffs))
            std_diff = float(np.std(diffs, ddof=1))
            cohens_d = mean_diff / std_diff if std_diff > 1e-10 else 0.0

            try:
                if np.all(np.abs(diffs) < 1e-10):
                    p_value = 1.0
                    statistic = 0.0
                else:
                    stat_result = stats.wilcoxon(full_vals, var_vals,
                                                  alternative='two-sided',
                                                  method='exact')
                    statistic = float(stat_result.statistic)
                    p_value = float(stat_result.pvalue)
            except Exception as e:
                statistic = float('nan')
                p_value = float('nan')

            results[key][metric] = {
                'full_values': [float(v) for v in full_vals],
                'variant_values': [float(v) for v in var_vals],
                'differences': [float(d) for d in diffs],
                'mean_difference': mean_diff,
                'cohens_d_paired': float(cohens_d),
                'wilcoxon_statistic': statistic,
                'p_value': p_value,
            }

    return results


def run_cross_cell_5seed():
    """
    Re-run cross-cell evaluation with all 5 seeds.
    Import the experiment module and re-run cross_cell_evaluation.
    """
    print("\n[Task 2] Re-running cross-cell evaluation with 5 seeds...")

    # We need to import from the main experiment script
    sys.path.insert(0, str(SCRIPT_DIR))

    # Import the necessary functions
    from run_experiments import (
        load_dataset, prepare_data, run_method, cross_cell_evaluation,
        set_seed, SEEDS, METHODS, DATASET_PATH
    )

    print("  Loading dataset...")
    raw_data = load_dataset(DATASET_PATH)
    splits, scaler = prepare_data(raw_data)

    cross_cell_all = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))

    for si, seed in enumerate(SEEDS):
        print(f"  Seed {seed} ({si+1}/{len(SEEDS)})...")
        for method in METHODS:
            t0 = time.time()
            res, model, _ = run_method(method, splits, seed)
            dt = time.time() - t0

            # Cross-cell evaluation
            cc = cross_cell_evaluation(model, splits)
            for cell, metrics in cc.items():
                for metric_name, metric_val in metrics.items():
                    cross_cell_all[method][cell][metric_name].append(float(metric_val))

            print(f"    {method}: B7 RMSE={cc['B7']['rmse']:.2f}% ({dt:.1f}s)")

    # Aggregate with mean +/- std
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

    return cross_cell_aggregated


def main():
    print("=" * 70)
    print("Wilcoxon p-values + Cross-cell 5-seed")
    print("=" * 70)

    # ---- Task 1: Wilcoxon signed-rank tests ----
    print("\n[Task 1] Extracting per-seed values from intermediate files...")
    per_seed = extract_per_seed_values()

    if per_seed is None:
        print("ERROR: Could not extract per-seed values. Aborting Task 1.")
    else:
        # Verify extraction by checking against aggregated means
        print("\n  Verification (extracted means vs aggregated):")
        with open(RESULTS_DIR / 'aggregated_results.json') as f:
            agg = json.load(f)

        for method in METHODS:
            for metric in MAIN_METRICS:
                vals = per_seed[method][metric]
                if any(v is None for v in vals):
                    continue
                extracted_mean = np.mean(vals)
                reported_mean = agg['main_results'][method][metric]['mean']
                err = abs(extracted_mean - reported_mean)
                if err > 0.01:
                    print(f"    WARNING: {method}/{metric}: extracted={extracted_mean:.4f} "
                          f"vs reported={reported_mean:.4f} (diff={err:.4f})")
        print("  Verification complete (no warnings = all consistent).")

        # Print per-seed values for transparency
        print("\n  Per-seed values (extracted):")
        for method in METHODS:
            print(f"\n  {method}:")
            for metric in MAIN_METRICS:
                vals = per_seed[method][metric]
                if any(v is None for v in vals):
                    print(f"    {metric}: [incomplete data]")
                else:
                    formatted = [f"{v:.4f}" for v in vals]
                    print(f"    {metric}: [{', '.join(formatted)}]")

        # Compute Wilcoxon tests
        print("\n  Computing Wilcoxon signed-rank tests...")
        wilcoxon_results = compute_wilcoxon_tests(per_seed)

        # Try to extract ablation per-seed values too
        # The ablation results in aggregated_results.json have mean/std over 5 seeds
        # but intermediate files only contain main method data.
        # We cannot extract individual ablation seed values from the existing data.
        wilcoxon_results['ablation_comparisons'] = {
            'note': ('Ablation experiments were run with 5 seeds but per-seed '
                     'intermediate files only contain main method results. '
                     'Ablation per-seed values are not recoverable from the '
                     'saved data. To compute ablation Wilcoxon tests, the '
                     'ablation experiment would need to be re-run with '
                     'individual seed results saved separately.')
        }

        # Save
        output_path = RESULTS_DIR / 'wilcoxon_pvalues.json'
        with open(output_path, 'w') as f:
            json.dump(wilcoxon_results, f, indent=2)
        print(f"\n  Saved Wilcoxon results to {output_path}")

        # Summary
        print("\n" + "=" * 70)
        print("WILCOXON TEST SUMMARY")
        print("=" * 70)
        print(f"\n  n = {len(SEEDS)} seeds")
        print(f"  Minimum achievable p-value: 0.0625 (exact Wilcoxon with n=5)")
        print(f"  => Significance at alpha=0.05 is IMPOSSIBLE with n=5\n")

        for baseline in ['fine_tuning', 'ewc', 'si', 'lwf', 'joint']:
            key = f'picl_vs_{baseline}'
            print(f"  PI-CL vs {baseline}:")
            comp = wilcoxon_results['picl_vs_baselines'][key]
            for metric in MAIN_METRICS:
                entry = comp[metric]
                if 'error' in entry:
                    print(f"    {metric}: {entry['error']}")
                    continue
                p = entry['p_value_uncorrected']
                d = entry['cohens_d_paired']
                wins = entry['picl_better_count']
                direction = "lower" if entry['lower_is_better'] else "higher"
                print(f"    {metric}: p={p:.4f}, d={d:.2f}, "
                      f"PI-CL better {wins}/5 ({direction} is better)")
            print()

    # ---- Task 2: Cross-cell 5-seed ----
    cross_cell_5seed = run_cross_cell_5seed()

    # Save cross-cell results separately
    cc_output_path = RESULTS_DIR / 'cross_cell_5seed.json'
    with open(cc_output_path, 'w') as f:
        json.dump(cross_cell_5seed, f, indent=2)
    print(f"\n  Saved cross-cell 5-seed results to {cc_output_path}")

    # Update aggregated_results.json with new cross-cell data
    with open(RESULTS_DIR / 'aggregated_results.json') as f:
        agg = json.load(f)

    # Add new field with 5-seed cross-cell data (mean +/- std format)
    agg['cross_cell_results_5seed'] = {}
    for method in METHODS:
        agg['cross_cell_results_5seed'][method] = {}
        for cell in ['B5', 'B6', 'B7']:
            agg['cross_cell_results_5seed'][method][cell] = {}
            for metric in ['rmse', 'mae', 'r2', 'pvr']:
                agg['cross_cell_results_5seed'][method][cell][metric] = {
                    'mean': cross_cell_5seed[method][cell][metric]['mean'],
                    'std': cross_cell_5seed[method][cell][metric]['std'],
                }

    # Also add Wilcoxon summary to aggregated results
    if per_seed is not None:
        agg['statistical_tests'] = {
            'wilcoxon_pvalues_file': 'results/wilcoxon_pvalues.json',
            'note': wilcoxon_results['metadata']['note'],
            'summary': {}
        }
        for baseline in ['fine_tuning', 'ewc', 'si', 'lwf', 'joint']:
            key = f'picl_vs_{baseline}'
            comp = wilcoxon_results['picl_vs_baselines'][key]
            agg['statistical_tests']['summary'][key] = {}
            for metric in MAIN_METRICS:
                entry = comp[metric]
                if 'error' not in entry:
                    agg['statistical_tests']['summary'][key][metric] = {
                        'p_uncorrected': entry['p_value_uncorrected'],
                        'cohens_d': entry['cohens_d_paired'],
                        'picl_better_count': entry['picl_better_count'],
                    }

    with open(RESULTS_DIR / 'aggregated_results.json', 'w') as f:
        json.dump(agg, f, indent=2)
    print(f"  Updated aggregated_results.json with cross_cell_results_5seed and statistical_tests")

    # Cross-cell summary
    print("\n" + "=" * 70)
    print("CROSS-CELL 5-SEED SUMMARY")
    print("=" * 70)
    for method in METHODS:
        print(f"\n  {method}:")
        for cell in ['B5', 'B6', 'B7']:
            cc = cross_cell_5seed[method][cell]
            print(f"    {cell}: RMSE={cc['rmse']['mean']:.2f}+/-{cc['rmse']['std']:.2f}  "
                  f"MAE={cc['mae']['mean']:.2f}+/-{cc['mae']['std']:.2f}  "
                  f"R2={cc['r2']['mean']:.3f}+/-{cc['r2']['std']:.3f}  "
                  f"PVR={cc['pvr']['mean']:.3f}+/-{cc['pvr']['std']:.3f}")

    print("\n" + "=" * 70)
    print("All tasks complete.")
    print("=" * 70)


if __name__ == '__main__':
    main()
