# SOTA/ablation statistical analysis

Input: `sota_ablation_results.csv`; complete design: 120 runs, 5 folds × 3 seeds per method.

The three seeds were averaged within each held-out fold. CIs and paired tests therefore use five participant folds as the statistical units, not seeds.

## Method summary

| Method | MAE mean | 95% CI | RMSE mean | Pearson r mean |
|---|---:|---:|---:|---:|
| no_accelerometer | 1.938 | [1.245, 2.631] | 3.457 | 0.905 |
| cross_attention | 2.030 | [1.074, 2.986] | 2.957 | 0.930 |
| siso_mamba3 | 2.212 | [1.126, 3.297] | 4.096 | 0.872 |
| full_sitemamba | 2.244 | [1.093, 3.394] | 3.986 | 0.880 |
| no_quality_gate | 2.332 | [1.004, 3.660] | 4.106 | 0.883 |
| kid_ppg | 2.379 | [1.005, 3.752] | 3.557 | 0.915 |
| no_site_dropout | 2.415 | [1.236, 3.593] | 4.576 | 0.853 |
| etcn | 2.638 | [1.329, 3.947] | 4.530 | 0.857 |

## Paired tests against Full SiteMamba

Positive proposed-minus-baseline MAE means that Full SiteMamba has higher error; negative means it is better. Cohen's dz uses the five paired fold differences.

| Baseline | Mean diff | paired t p | Wilcoxon p | FDR q | Cohen dz |
|---|---:|---:|---:|---:|---:|
| no_accelerometer | 0.306 | 0.1474 | 0.0625 | 0.2917 | 0.802 |
| cross_attention | 0.213 | 0.2415 | 0.4375 | 0.4375 | 0.614 |
| siso_mamba3 | 0.032 | 0.4673 | 0.4375 | 0.4375 | 0.359 |
| no_quality_gate | -0.088 | 0.3097 | 0.4375 | 0.4375 | -0.520 |
| kid_ppg | -0.135 | 0.3508 | 0.3125 | 0.4375 | -0.472 |
| no_site_dropout | -0.171 | 0.1199 | 0.1250 | 0.2917 | -0.882 |
| etcn | -0.395 | 0.0411 | 0.1250 | 0.2917 | -1.329 |

## Interpretation note

These inferential results are exploratory because only five held-out folds are available in this comparison. The full 20-participant LOSO result should remain the primary generalisation analysis.
