"""
Find significant (position, channel) embedding features per module.
=======================================================================
For each of the 63 modules, and for each of the 6,291,456 (token position,
channel) cells: is this module's mean at that cell significantly different
from the mean of genes in the OTHER 62 modules (not global, not non-module
genes -- those are already excluded, since the pipeline's accumulators only
ever included genes belonging to one of the kept modules)?

Uses a proper WELCH'S T-TEST (not the z-test/normal-approximation the
earlier version of this pipeline used) -- this matters because module sizes
are small (as low as 5 genes), and the t-distribution has much heavier
tails at low degrees of freedom than the normal approximation. A z-test
would understate uncertainty and could flag things "significant" that a
correct Welch's t wouldn't.

With 6,291,456 simultaneous tests per module, Benjamini-Hochberg FDR
correction is applied -- otherwise the flood of false positives from
testing that many things at once would be uninterpretable.

Reuses the leave-one-out "rest of population, excluding this module" total
(built once via Welford's parallel-combine formula, O(n_modules) not
O(n_modules^2)) -- same validated approach as the main pipeline and the
summary-heatmap script. No new PSC streaming pass needed; this reads
already-saved group_<N>_mean.npy / group_<N>_var.npy files.

Outputs per module (only for "reliable" modules, >= --min-reliable-genes):
  - significant_positions_summary.csv   one row per module: how many of the
                                         6,291,456 cells are significant
                                         after BH-FDR, at what threshold
  - histograms/module_<N>_diff_histogram.png   histogram of (within-module
                                         mean - rest mean) across all cells,
                                         with the top-K tail positions marked
  - top_positions/module_<N>_top_positions.csv   the top-K (position,
                                         channel) cells by |mean difference|,
                                         with their Welch t, p-value, and
                                         BH-corrected significance -- this
                                         is the input for a later step that
                                         builds boxplots of the actual raw
                                         gene values at these specific cells.

Usage:
    python3 find_significant_positions.py --results-dir results/ \\
        --out-dir results/significance/ --top-k 5
"""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

N_TOKENS = 4096
N_DIMS = 1536


def combine(n_a, mean_a, M2_a, n_b, mean_b, M2_b):
    """Merge two separate (n, mean, M2) accumulators -- the standard
    parallel-variance formula (Chan et al.), validated earlier in this
    project against direct computation to floating-point precision."""
    n_ab = n_a + n_b
    delta = mean_b - mean_a
    mean_ab = mean_a + delta * (n_b / n_ab)
    M2_ab = M2_a + M2_b + delta ** 2 * (n_a * n_b / n_ab)
    return n_ab, mean_ab, M2_ab


def bh_fdr(pvals_flat, alpha=0.05):
    """Benjamini-Hochberg FDR correction. Returns a boolean significance
    mask, same shape as pvals_flat."""
    m = pvals_flat.size
    order = np.argsort(pvals_flat)
    ranks = np.arange(1, m + 1)
    thresh = ranks / m * alpha
    sorted_p = pvals_flat[order]
    below = sorted_p <= thresh
    if not below.any():
        return np.zeros(m, dtype=bool)
    cutoff_rank = np.max(np.where(below)[0])
    sig_sorted = np.zeros(m, dtype=bool)
    sig_sorted[: cutoff_rank + 1] = True
    sig = np.zeros(m, dtype=bool)
    sig[order] = sig_sorted
    return sig


def welch_t_test(mean_a, var_a, n_a, mean_b, var_b, n_b):
    """Proper Welch's t-test (unequal variances), vectorized over arrays.
    Returns (t, p) with p from the actual t-distribution CDF at each cell's
    own Welch-Satterthwaite degrees of freedom -- NOT a normal-approximation
    z-test. This matters at small n: the t-distribution has heavier tails
    than the normal at low df, so a z-test understates uncertainty here.
    """
    se_a = var_a / n_a
    se_b = var_b / n_b
    se = np.sqrt(se_a + se_b)
    with np.errstate(divide="ignore", invalid="ignore"):
        t = np.where(se > 1e-12, (mean_a - mean_b) / se, 0.0)
        df = np.where(
            (se_a + se_b) > 1e-12,
            (se_a + se_b) ** 2 / (se_a ** 2 / (n_a - 1) + se_b ** 2 / (n_b - 1) + 1e-300),
            1.0,
        )
    df = np.clip(df, 1.0, None)
    p = 2 * stats.t.sf(np.abs(t), df)
    return t, p


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--results-dir", default="results")
    parser.add_argument("--out-dir", default="results/significance")
    parser.add_argument("--min-reliable-genes", type=int, default=5,
                         help="Modules with fewer actual genes than this are skipped "
                              "(matches --min-group-size from the main pipeline).")
    parser.add_argument("--top-k", type=int, default=5,
                         help="How many top (position, channel) cells per module "
                              "to save for later boxplot construction.")
    parser.add_argument("--alpha", type=float, default=0.05, help="BH-FDR threshold.")
    args = parser.parse_args()

    results_dir = Path(args.results_dir)
    out_dir = Path(args.out_dir)
    hist_dir = out_dir / "histograms"
    top_dir = out_dir / "top_positions"
    out_dir.mkdir(parents=True, exist_ok=True)
    hist_dir.mkdir(parents=True, exist_ok=True)
    top_dir.mkdir(parents=True, exist_ok=True)

    summary = pd.read_csv(results_dir / "group_vs_global_summary.csv")

    # Collect file paths without loading yet.
    group_files = {}
    for _, srow in summary.iterrows():
        g = int(srow["community_label"])
        n_g = int(srow["n_genes"])
        gm_path = results_dir / f"group_{g}_mean.npy"
        gv_path = results_dir / f"group_{g}_var.npy"
        if gm_path.exists() and gv_path.exists() and n_g >= 2:
            group_files[g] = (n_g, gm_path, gv_path)

    group_ids = sorted(group_files.keys())
    reliable_ids = [g for g in group_ids if group_files[g][0] >= args.min_reliable_genes]
    excluded = [g for g in group_ids if g not in reliable_ids]
    if excluded:
        print(f"Skipping {len(excluded)} modules (< {args.min_reliable_genes} genes): {excluded}")
    print(f"Testing {len(reliable_ids)} modules across {N_TOKENS * N_DIMS:,} positions each.")

    # Pass 1: precompute total once (O(n_groups)) -- validated approach.
    global_var_shape = np.load(results_dir / "global_feature_var.npy").shape
    n_total, mean_total, M2_total = 0, np.zeros(global_var_shape, dtype=np.float64), np.zeros(global_var_shape, dtype=np.float64)
    for g in group_ids:
        n_g, gm_path, gv_path = group_files[g]
        g_mean = np.load(gm_path).astype(np.float64)
        g_M2 = np.load(gv_path).astype(np.float64) * (n_g - 1)
        n_total, mean_total, M2_total = combine(n_total, mean_total, M2_total, n_g, g_mean, g_M2)
        del g_mean, g_M2

    summary_rows = []
    for g in reliable_ids:
        n_g, gm_path, gv_path = group_files[g]
        group_mean = np.load(gm_path).astype(np.float64)
        group_var = np.load(gv_path).astype(np.float64)
        group_M2 = group_var * (n_g - 1)

        # leave-one-out: "rest" = all OTHER modules combined (already excludes
        # non-module genes, since group_files only ever contained module genes)
        n_rest = n_total - n_g
        if n_rest < 2:
            continue
        rest_mean = (mean_total * n_total - group_mean * n_g) / n_rest
        delta = group_mean - rest_mean
        rest_M2 = M2_total - group_M2 - delta ** 2 * (n_rest * n_g / n_total)
        rest_var = rest_M2 / (n_rest - 1)

        diff = group_mean - rest_mean  # within-module mean - outside-module mean
        t, p = welch_t_test(group_mean, group_var, n_g, rest_mean, rest_var, n_rest)

        p_flat = p.reshape(-1)
        sig_flat = bh_fdr(p_flat, alpha=args.alpha)
        n_sig = int(sig_flat.sum())

        summary_rows.append({
            "community_label": g, "n_genes": n_g, "n_rest_genes": n_rest,
            "n_significant_fdr": n_sig, "frac_significant": n_sig / p_flat.size,
            "max_abs_diff": float(np.max(np.abs(diff))),
        })

        # ---- top-K positions by |mean difference| ----
        diff_flat = diff.reshape(-1)
        t_flat = t.reshape(-1)
        top_idx = np.argsort(np.abs(diff_flat))[::-1][: args.top_k]
        top_pos, top_chan = np.unravel_index(top_idx, diff.shape)
        pd.DataFrame({
            "token_position": top_pos, "channel": top_chan,
            "within_module_mean": group_mean.reshape(-1)[top_idx],
            "rest_mean": rest_mean.reshape(-1)[top_idx],
            "diff": diff_flat[top_idx], "welch_t": t_flat[top_idx],
            "p_value": p_flat[top_idx], "significant_fdr": sig_flat[top_idx],
        }).to_csv(top_dir / f"module_{g}_top_positions.csv", index=False)

        # ---- histogram of diff across all 6,291,456 cells, tails marked ----
        fig, ax = plt.subplots(figsize=(9, 5))
        ax.hist(diff_flat, bins=200, color="#7f9cbb", edgecolor="none")
        for x in diff_flat[top_idx]:
            ax.axvline(x, color="#c0392b", linewidth=1, alpha=0.7)
        ax.set_xlabel("within-module mean - rest-of-population mean (per position, channel)")
        ax.set_ylabel("count (out of 6,291,456 cells)")
        ax.set_title(f"Module {g}: distribution of per-cell mean differences\n"
                     f"({n_sig:,} of {p_flat.size:,} significant at FDR<{args.alpha}; "
                     f"top {args.top_k} marked red)")
        fig.tight_layout()
        fig.savefig(hist_dir / f"module_{g}_diff_histogram.png", dpi=150)
        plt.close(fig)

        del group_mean, group_var, group_M2, diff, t, p

    summary_df = pd.DataFrame(summary_rows).sort_values("n_significant_fdr", ascending=False)
    summary_df.to_csv(out_dir / "significant_positions_summary.csv", index=False)
    print("\nModules ranked by number of significant (position, channel) cells (BH-FDR):")
    print(summary_df.head(10).to_string(index=False))
    print(f"\nSaved summary, {len(reliable_ids)} histograms, and {len(reliable_ids)} "
          f"top-{args.top_k} position CSVs to {out_dir}/")


if __name__ == "__main__":
    main()
