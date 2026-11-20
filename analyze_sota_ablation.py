"""Summarise completed SOTA/ablation runs with fold-level CIs and paired tests.

The statistical unit is the held-out participant/fold: the three seeds are
averaged within each fold before confidence intervals and paired tests. This
avoids treating random seeds as independent participants.
"""
from pathlib import Path
import math
import numpy as np
import pandas as pd
from scipy import stats


ROOT = Path(__file__).resolve().parent
INPUT = ROOT / "outputs" / "sota_ablation_results.csv"
OUT = ROOT / "outputs" / "sota_ablation_analysis"
OUT.mkdir(parents=True, exist_ok=True)


def mean_ci(values: pd.Series, confidence: float = 0.95):
    x = np.asarray(values, dtype=float)
    n = len(x)
    mean = float(np.mean(x))
    if n < 2:
        return mean, np.nan, np.nan
    sem = stats.sem(x)
    half = float(stats.t.ppf((1 + confidence) / 2, n - 1) * sem)
    return mean, mean - half, mean + half


def cohen_dz(diff: np.ndarray) -> float:
    sd = float(np.std(diff, ddof=1))
    return float(np.mean(diff) / sd) if sd > 0 else np.nan


def main():
    df = pd.read_csv(INPUT)
    required = {"study", "fold", "method", "seed", "MAE", "RMSE", "Pearson_r"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Missing columns: {sorted(missing)}")

    # Verify the intended matched design before calculating inferential stats.
    expected = 5 * 3
    counts = df.groupby("method").size()
    if not (counts == expected).all():
        raise ValueError(f"Incomplete method blocks: {counts.to_dict()}")

    metrics = ["MAE", "RMSE", "Pearson_r", "bias"]
    fold_df = (
        df.groupby(["method", "fold", "test_subject"], as_index=False)[metrics]
        .mean()
    )

    summary_rows = []
    for method, g in fold_df.groupby("method"):
        row = {"method": method, "n_folds": len(g)}
        for metric in metrics:
            m, lo, hi = mean_ci(g[metric])
            row[f"{metric}_mean"] = m
            row[f"{metric}_ci95_low"] = lo
            row[f"{metric}_ci95_high"] = hi
        summary_rows.append(row)
    summary = pd.DataFrame(summary_rows).sort_values("MAE_mean")
    summary.to_csv(OUT / "method_mean_ci95.csv", index=False)
    fold_df.to_csv(OUT / "fold_means_across_seeds.csv", index=False)

    proposed = "full_sitemamba"
    baselines = [m for m in summary["method"] if m != proposed]
    test_rows = []
    for baseline in baselines:
        a = fold_df[fold_df.method == proposed].set_index("fold").sort_index()
        b = fold_df[fold_df.method == baseline].set_index("fold").sort_index()
        common = a.index.intersection(b.index)
        diff = (a.loc[common, "MAE"] - b.loc[common, "MAE"]).to_numpy()
        t_stat, t_p = stats.ttest_rel(a.loc[common, "MAE"], b.loc[common, "MAE"])
        try:
            w_stat, w_p = stats.wilcoxon(diff, alternative="two-sided", method="auto")
        except ValueError:
            w_stat, w_p = np.nan, np.nan
        test_rows.append({
            "proposed": proposed,
            "baseline": baseline,
            "n_pairs": len(common),
            "proposed_minus_baseline_MAE_mean": float(np.mean(diff)),
            "paired_t_stat": float(t_stat),
            "paired_t_p": float(t_p),
            "wilcoxon_stat": float(w_stat) if not np.isnan(w_stat) else np.nan,
            "wilcoxon_p": float(w_p) if not np.isnan(w_p) else np.nan,
            "cohen_dz": cohen_dz(diff),
        })
    tests = pd.DataFrame(test_rows)
    # Benjamini-Hochberg adjustment for the family of MAE comparisons.
    p = tests["wilcoxon_p"].fillna(1.0).to_numpy()
    order = np.argsort(p)
    q = np.empty_like(p)
    running = 1.0
    for rank in range(len(p), 0, -1):
        i = order[rank - 1]
        running = min(running, p[i] * len(p) / rank)
        q[i] = running
    tests["wilcoxon_fdr_q"] = q
    tests.to_csv(OUT / "paired_mae_tests.csv", index=False)

    report = [
        "# SOTA/ablation statistical analysis",
        "",
        f"Input: `{INPUT.name}`; complete design: {len(df)} runs, "
        f"{df['fold'].nunique()} folds × {df['seed'].nunique()} seeds per method.",
        "",
        "The three seeds were averaged within each held-out fold. CIs and paired tests therefore use five participant folds as the statistical units, not seeds.",
        "",
        "## Method summary",
        "",
        "| Method | MAE mean | 95% CI | RMSE mean | Pearson r mean |",
        "|---|---:|---:|---:|---:|",
    ]
    for _, r in summary.iterrows():
        report.append(
            f"| {r['method']} | {r['MAE_mean']:.3f} | "
            f"[{r['MAE_ci95_low']:.3f}, {r['MAE_ci95_high']:.3f}] | "
            f"{r['RMSE_mean']:.3f} | {r['Pearson_r_mean']:.3f} |"
        )
    report += [
        "",
        "## Paired tests against Full SiteMamba",
        "",
        "Positive proposed-minus-baseline MAE means that Full SiteMamba has higher error; negative means it is better. Cohen's dz uses the five paired fold differences.",
        "",
        "| Baseline | Mean diff | paired t p | Wilcoxon p | FDR q | Cohen dz |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for _, r in tests.iterrows():
        report.append(
            f"| {r['baseline']} | {r['proposed_minus_baseline_MAE_mean']:.3f} | "
            f"{r['paired_t_p']:.4f} | {r['wilcoxon_p']:.4f} | "
            f"{r['wilcoxon_fdr_q']:.4f} | {r['cohen_dz']:.3f} |"
        )
    report += [
        "",
        "## Interpretation note",
        "",
        "These inferential results are exploratory because only five held-out folds are available in this comparison. The full 20-participant LOSO result should remain the primary generalisation analysis.",
    ]
    (OUT / "analysis_report.md").write_text("\n".join(report) + "\n", encoding="utf-8")
    print(f"Wrote analysis to {OUT}")


if __name__ == "__main__":
    main()
