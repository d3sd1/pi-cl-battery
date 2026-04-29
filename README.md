# PI-CL: Physics-Informed Continual Learning for Battery SOH Estimation

Source code and data for the paper:

> **Physics-Informed Continual Learning for Lithium-Ion Battery Degradation Tracking: Adapting SOH Models to Aging-Induced Distribution Shift Without Catastrophic Forgetting**
>
> Andrei García Cuadra  
> Journal of Power Sources (2026)

## Overview

PI-CL extends Elastic Weight Consolidation (EWC) with a physics importance matrix that separately regularizes weights responsible for electrochemical constraint compliance. This prevents catastrophic physics forgetting when adapting battery SOH models to new aging stages.

## Repository Structure

```
├── run_experiments.py              # Main experiment script (all 6 methods, 5 seeds)
├── compute_crosscell_5seed.py      # Cross-cell generalization evaluation
├── compute_wilcoxon_and_crosscell.py  # Statistical tests
├── data/
│   └── Battery_dataset.csv         # NASA PCoE Li-ion battery aging data (3 cells, 680 cycles)
├── results/
│   ├── aggregated_results.json     # Final metrics (mean ± std over 5 seeds)
│   ├── cross_cell_5seed.json       # Cross-cell generalization results
│   ├── wilcoxon_pvalues.json       # Statistical significance tests
│   └── intermediate_seed_*.json    # Per-seed raw results
├── figures/
│   ├── fig_tsne.pdf                # t-SNE visualization of aging stages
│   ├── fig_pvr_stages.pdf          # Physics violation rate across stages
│   ├── fig_soh_prediction.pdf      # SOH prediction over cell lifetime
│   ├── fig_importance_heatmap.pdf  # Data vs physics importance matrices
│   ├── fig_pareto.pdf              # Retraining frequency Pareto front
│   ├── fig_sensitivity.pdf         # Lambda_p sensitivity analysis
│   └── fig_bwt_fwt.pdf             # Backward/forward transfer
└── requirements.txt
```

## Quick Start

```bash
pip install -r requirements.txt
python run_experiments.py
```

This reproduces all results and figures from the paper. Runtime: ~5 minutes on a modern CPU (no GPU required).

## Methods Compared

1. **PI-CL** (proposed): Dual importance regularization + replay buffer
2. **Standard EWC**: Single importance matrix from total PINN loss
3. **Synaptic Intelligence (SI)**: Online importance via path integrals
4. **Learning without Forgetting (LwF)**: Knowledge distillation
5. **Naïve fine-tuning**: No forgetting protection
6. **Joint training**: Upper bound (all data simultaneously)

## Dataset

NASA Prognostics Center of Excellence (PCoE) Li-ion battery aging dataset:
- 3 cells (B5, B6, B7), 680 total cycles
- SOH range: 37.5% – 99.7%
- 8 input features per cycle
- 4 aging stages based on SOH thresholds

## Key Results

| Method | RMSE (%) | PVR (%) | BWT (%) |
|--------|----------|---------|---------|
| PI-CL | 2.91 ± 0.42 | 11.5 ± 0.6 | +1.28 ± 0.42 |
| EWC | 3.52 ± 0.78 | 12.5 ± 0.3 | -0.72 ± 1.09 |
| Joint | 2.85 ± 0.32 | 10.3 ± 0.7 | +1.81 ± 0.52 |

## License

MIT License

## Citation

If you use this code, please cite:

```bibtex
@article{garcia2026picl,
  title={Physics-Informed Continual Learning for Lithium-Ion Battery Degradation Tracking: Adapting SOH Models to Aging-Induced Distribution Shift Without Catastrophic Forgetting},
  author={Garc{\'\i}a Cuadra, Andrei},
  journal={Journal of Power Sources},
  year={2026}
}
```
