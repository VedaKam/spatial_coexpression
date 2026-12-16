#!/usr/bin/env python3
"""Create concise, mentor-ready summaries from test_embedding_error_links CSVs.

This is post-processing only. It does not load embeddings or rerun evaluation.
It exports candidate gene tables, BH-adjusted feature-association results,
module coverage, and a short Markdown report.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd


def bh_adjust(p_values):
    """Benjamini-Hochberg adjusted p-values, preserving NaNs and input order."""
    p = np.asarray(p_values, dtype=float)
    q = np.full(p.shape, np.nan, dtype=float)
    valid = np.isfinite(p)
    pv = p[valid]
    if pv.size == 0:
        return q
    order = np.argsort(pv)
    ranked = pv[order]
    adjusted = ranked * len(ranked) / np.arange(1, len(ranked) + 1)
    adjusted = np.minimum.accumulate(adjusted[::-1])[::-1]
    restored = np.empty_like(adjusted)
    restored[order] = np.minimum(adjusted, 1.0)
    q[valid] = restored
    return q


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", required=True,
                        help="Directory containing per_gene_embedding_error.csv, module_error_summary.csv, and module_feature_error_associations.csv")
    parser.add_argument("--out-dir", default=None,
                        help="Output directory (default: <results-dir>/mentor_summary)")
    parser.add_argument("--bias-threshold", type=float, default=0.02,
                        help="Absolute signed-error cutoff used to label under/over bias")
    parser.add_argument("--min-observations", type=int, default=100)
    parser.add_argument("--top-n", type=int, default=20)
    args = parser.parse_args()

    source = Path(args.results_dir)
    out = Path(args.out_dir) if args.out_dir else source / "mentor_summary"
    out.mkdir(parents=True, exist_ok=True)

    genes = pd.read_csv(source / "per_gene_embedding_error.csv")
    modules = pd.read_csv(source / "module_error_summary.csv")
    assoc = pd.read_csv(source / "module_feature_error_associations.csv")

    bias_col = "mean_signed_error_pred_minus_true"
    required = {"name", "module", "n_partner_experiment_obs", "per_gene_pearson_r", "mae", bias_col}
    missing = required - set(genes.columns)
    if missing:
        raise ValueError(f"Per-gene CSV is missing columns: {sorted(missing)}")

    genes["abs_mean_bias"] = genes[bias_col].abs()
    eligible = genes[genes["n_partner_experiment_obs"] >= args.min_observations].copy()
    # Separate accuracy from calibration: high R plus small error and near-zero bias
    # are the candidate profile; these are descriptive rankings, not a formal class.
    near_unbiased = eligible[eligible["abs_mean_bias"] <= args.bias_threshold]
    best = near_unbiased.sort_values(
        ["per_gene_pearson_r", "mae"], ascending=[False, True]
    ).head(args.top_n)
    under = eligible[eligible[bias_col] <= -args.bias_threshold].sort_values(bias_col).head(args.top_n)
    over = eligible[eligible[bias_col] >= args.bias_threshold].sort_values(bias_col, ascending=False).head(args.top_n)
    poor_fit = eligible.sort_values(["per_gene_pearson_r", "mae"], ascending=[True, False]).head(args.top_n)

    best.to_csv(out / "candidate_well_predicted_genes.csv", index=False)
    under.to_csv(out / "candidate_underestimated_genes.csv", index=False)
    over.to_csv(out / "candidate_overestimated_genes.csv", index=False)
    poor_fit.to_csv(out / "candidate_poor_fit_genes.csv", index=False)

    # Correct each outcome's family of feature tests separately. These are exploratory
    # associations on a small, feature-selected test subset; q-values do not fix that limitation.
    outcome_cols = {
        "bias": "p_mean_signed_error_pred_minus_true",
        "mae": "p_mae",
        "per_gene_r": "p_per_gene_pearson_r",
    }
    for label, p_col in outcome_cols.items():
        if p_col in assoc:
            assoc[f"q_{label}_BH"] = bh_adjust(assoc[p_col].to_numpy())
    assoc.to_csv(out / "module_feature_error_associations_BH.csv", index=False)

    if "module" in genes:
        coverage = (genes.groupby("module", dropna=False)
                    .agg(n_test_genes=("name", "size"),
                         median_gene_r=("per_gene_pearson_r", "median"),
                         median_mae=("mae", "median"),
                         median_signed_bias=(bias_col, "median"))
                    .reset_index())
        coverage.to_csv(out / "test_module_coverage_and_error.csv", index=False)

    mapped = int(genes["module"].notna().sum())
    n = len(genes)
    lines = [
        "# Test-gene embedding and prediction-error summary", "",
        f"- Test genes analyzed: **{n:,}**; assigned to a smoothie module: **{mapped:,}**.",
        f"- Gene-level bias labels use a cutoff of **±{args.bias_threshold:.3f}** in mean (predicted − true) r.",
        f"- Candidate lists require at least **{args.min_observations}** valid partner-by-experiment observations.",
        "- ‘Well predicted’ candidates are near-unbiased genes ranked by higher per-gene Pearson r, then lower MAE; this is a screening list, not a formal category.",
        "", "## Files", "",
        "- `candidate_well_predicted_genes.csv`: high pattern agreement among near-unbiased genes.",
        "- `candidate_underestimated_genes.csv` / `candidate_overestimated_genes.csv`: largest signed biases.",
        "- `candidate_poor_fit_genes.csv`: weakest per-gene pattern agreement; inspect MAE and true-value range too.",
        "- `test_module_coverage_and_error.csv`: module sample sizes and error summaries.",
        "- `module_feature_error_associations_BH.csv`: feature-error Spearman associations with BH q-values, adjusted separately by outcome.",
        "", "## Interpretation limits", "",
        "These test-set analyses are exploratory. Modules 7 and 9 have small test subsets, and Module 47 had no matched test genes in the earlier plot. Feature positions were selected from prior module comparisons, so associations here are selected-feature follow-ups, not independent confirmation. Do not interpret a high/low per-gene Pearson r alone without its MAE and signed bias.",
        "",
    ]
    (out / "mentor_summary.md").write_text("\n".join(lines))
    print(f"Analyzed {n:,} test genes ({mapped:,} module-assigned).")
    print(f"Wrote mentor tables and report to {out}")
    print(f"Bias labels: under <= -{args.bias_threshold:.3f}; over >= {args.bias_threshold:.3f}.")


if __name__ == "__main__":
    main()
