"""
Step 1: histogram of (within-module mean - outside-module mean) per (position,
channel), across all 63 modules -- no statistical testing yet, just the raw
distribution. Statistical correction (Welch's t + BH-FDR) is a deliberately
separate second step, once these histograms have been looked at.

For each module m (of the 63 with >= --min-group-size genes):
  1. For every one of the 6,291,456 (token position, channel) cells, compute
     diff = (mean of genes IN module m) - (mean of genes in the OTHER 62
     modules combined). Non-module/singleton genes are already excluded --
     the accumulators only ever included genes belonging to one of the kept
     modules to begin with.
  2. Plot a histogram of that 6,291,456-length diff array.
  3. Mark the top-K most extreme cells by |diff| (the tails) -- this is a
     raw-magnitude ranking only, no significance claim yet.

Reuses the leave-one-out "rest of population" total (built once via
Welford's parallel-combine formula, O(n_modules) not O(n_modules^2)) --
same validated approach as the rest of this pipeline. No new PSC streaming
pass needed; reads already-saved group_<N>_mean.npy / group_<N>_var.npy.

Usage:
    python3 plot_diff_histograms.py --results-dir results/ \\
        --out-dir results/diff_histograms/ --top-k 5
"""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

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


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--results-dir", default="results")
    parser.add_argument("--out-dir", default="results/diff_histograms")
    parser.add_argument("--min-group-size", type=int, default=2,
                         help="Modules with fewer actual genes than this are skipped "
                              "(2 is the hard mathematical floor for a mean/variance; "
                              "raise to match your main analysis's --min-group-size, "
                              "e.g. 5, if you want the same 63 modules).")
    parser.add_argument("--top-k", type=int, default=5,
                         help="How many most-extreme (position, channel) cells per "
                              "module to mark on the histogram and save to CSV.")
    args = parser.parse_args()

    results_dir = Path(args.results_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    summary = pd.read_csv(results_dir / "group_vs_global_summary.csv")

    # Collect file paths without loading yet.
    group_files = {}
    for _, srow in summary.iterrows():
        g = int(srow["community_label"])
        n_g = int(srow["n_genes"])
        gm_path = results_dir / f"group_{g}_mean.npy"
        gv_path = results_dir / f"group_{g}_var.npy"
        if gm_path.exists() and gv_path.exists() and n_g >= args.min_group_size:
            group_files[g] = (n_g, gm_path)

    group_ids = sorted(group_files.keys())
    print(f"Computing diff histograms for {len(group_ids)} modules across {N_TOKENS * N_DIMS:,} positions each.")

    # Pass 1: precompute the leave-one-out total once (O(n_groups)) --
    # needs the FULL population, so this pass reads every module's mean,
    # regardless of --min-group-size filtering for what gets its OWN histogram.
    all_group_files = {}
    for _, srow in summary.iterrows():
        g = int(srow["community_label"])
        n_g = int(srow["n_genes"])
        gm_path = results_dir / f"group_{g}_mean.npy"
        gv_path = results_dir / f"group_{g}_var.npy"
        if gm_path.exists() and gv_path.exists() and n_g >= 2:
            all_group_files[g] = (n_g, gm_path, gv_path)

    global_var_shape = np.load(results_dir / "global_feature_var.npy").shape
    n_total = 0
    mean_total = np.zeros(global_var_shape, dtype=np.float64)
    M2_total = np.zeros(global_var_shape, dtype=np.float64)
    for g, (n_g, gm_path, gv_path) in all_group_files.items():
        g_mean = np.load(gm_path).astype(np.float64)
        g_M2 = np.load(gv_path).astype(np.float64) * (n_g - 1)
        n_total, mean_total, M2_total = combine(n_total, mean_total, M2_total, n_g, g_mean, g_M2)
        del g_mean, g_M2

    summary_rows = []
    for g in group_ids:
        n_g, gm_path = group_files[g]
        group_mean = np.load(gm_path).astype(np.float64)

        n_rest = n_total - n_g
        if n_rest < 1:
            print(f"  module {g}: no rest-of-population genes left, skipping.")
            continue
        rest_mean = (mean_total * n_total - group_mean * n_g) / n_rest

        diff = group_mean - rest_mean  # within-module mean - outside-module mean
        diff_flat = diff.reshape(-1)

        top_idx = np.argsort(np.abs(diff_flat))[::-1][: args.top_k]
        top_pos, top_chan = np.unravel_index(top_idx, diff.shape)
        pd.DataFrame({
            "token_position": top_pos, "channel": top_chan,
            "within_module_mean": group_mean.reshape(-1)[top_idx],
            "rest_mean": rest_mean.reshape(-1)[top_idx],
            "diff": diff_flat[top_idx],
        }).to_csv(out_dir / f"module_{g}_top_diffs.csv", index=False)

        fig, ax = plt.subplots(figsize=(9, 5))
        ax.hist(diff_flat, bins=200, color="#7f9cbb", edgecolor="none")
        for x in diff_flat[top_idx]:
            ax.axvline(x, color="#c0392b", linewidth=1, alpha=0.7)
        ax.set_xlabel("within-module mean - outside-module mean (per position, channel)")
        ax.set_ylabel("count (out of 6,291,456 cells)")
        ax.set_title(f"Module {g} (n={n_g} genes): distribution of per-cell mean differences\n"
                     f"top {args.top_k} most extreme cells marked red -- no significance test yet")
        fig.tight_layout()
        fig.savefig(out_dir / f"module_{g}_diff_histogram.png", dpi=150)
        plt.close(fig)

        summary_rows.append({
            "community_label": g, "n_genes": n_g,
            "mean_abs_diff": float(np.mean(np.abs(diff_flat))),
            "max_abs_diff": float(np.max(np.abs(diff_flat))),
            "std_diff": float(np.std(diff_flat)),
        })
        del group_mean, diff

    summary_df = pd.DataFrame(summary_rows).sort_values("max_abs_diff", ascending=False)
    summary_df.to_csv(out_dir / "diff_histogram_summary.csv", index=False)
    print("\nModules ranked by max |diff| (raw magnitude, not yet significance-tested):")
    print(summary_df.head(10).to_string(index=False))
    print(f"\nSaved {len(summary_rows)} histograms + top-{args.top_k} CSVs to {out_dir}/")


if __name__ == "__main__":
    main()
