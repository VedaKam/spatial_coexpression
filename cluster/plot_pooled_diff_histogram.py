"""
ONE histogram: within-module minus outside-module mean, pooled across every
(module, position, channel) triple -- not one histogram per module.

Iterates through all 63 modules and, for each, all 6,291,456 (position,
channel) cells, computing diff = (within-module mean) - (outside-module
mean, i.e. the other 62 modules combined). All ~396 million of these values
get pooled into a single histogram, so you can see the overall shape of
"how extreme do these differences get, anywhere in the whole dataset" in
one picture, before drilling into which specific module/position/channel
combinations are driving the tails.

No statistical testing yet -- that's a deliberately separate next step.

Reuses the leave-one-out "rest of population" total (built once via
Welford's parallel-combine formula, O(n_modules) not O(n_modules^2)) --
same validated approach as the rest of this pipeline. No new PSC streaming
pass needed; reads already-saved group_<N>_mean.npy / group_<N>_var.npy.

Usage:
    python3 plot_pooled_diff_histogram.py --results-dir results/ \\
        --out-dir results/diff_histogram/ --top-k 20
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
    parser.add_argument("--out-dir", default="results/diff_histogram")
    parser.add_argument("--min-group-size", type=int, default=5,
                         help="Modules with fewer actual genes than this are excluded "
                              "(default 5, matching the main analysis).")
    parser.add_argument("--top-k", type=int, default=20,
                         help="How many most-extreme (module, position, channel) "
                              "triples to save, pooled across ALL modules.")
    parser.add_argument("--local-k", type=int, default=50,
                         help="Per-module candidate pool size before merging for the "
                              "global top-k -- keep this well above --top-k so the "
                              "true global top-k is never missed.")
    args = parser.parse_args()

    results_dir = Path(args.results_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    summary = pd.read_csv(results_dir / "group_vs_global_summary.csv")

    all_group_files = {}
    for _, srow in summary.iterrows():
        g = int(srow["community_label"])
        n_g = int(srow["n_genes"])
        gm_path = results_dir / f"group_{g}_mean.npy"
        gv_path = results_dir / f"group_{g}_var.npy"
        if gm_path.exists() and gv_path.exists() and n_g >= 2:
            all_group_files[g] = (n_g, gm_path, gv_path)

    keep_ids = [g for g in all_group_files if all_group_files[g][0] >= args.min_group_size]
    print(f"Pooling diffs across {len(keep_ids)} modules "
          f"({N_TOKENS * N_DIMS:,} cells each -> {len(keep_ids) * N_TOKENS * N_DIMS:,} total values).")

    # Pass 1: precompute the leave-one-out total once (O(n_groups)) -- uses
    # the FULL population (every module with >=2 genes), regardless of
    # --min-group-size, since that filter only controls which modules get
    # their OWN diff computed, not who counts as "the rest" for others.
    global_var_shape = np.load(results_dir / "global_feature_var.npy").shape
    n_total = 0
    mean_total = np.zeros(global_var_shape, dtype=np.float64)
    M2_total = np.zeros(global_var_shape, dtype=np.float64)
    for g, (n_g, gm_path, gv_path) in all_group_files.items():
        g_mean = np.load(gm_path).astype(np.float64)
        g_M2 = np.load(gv_path).astype(np.float64) * (n_g - 1)
        n_total, mean_total, M2_total = combine(n_total, mean_total, M2_total, n_g, g_mean, g_M2)
        del g_mean, g_M2

    # Pass 2: for each kept module, compute diff, fold into the pooled
    # histogram, and keep a small local top-k candidate pool (cheap) rather
    # than holding every value's (module, position, channel) identity --
    # the true global top-k is guaranteed to be within the union of each
    # module's own top --local-k, as long as local-k >= top-k.
    all_diffs = []  # small per-module float32 arrays, concatenated once at the end
    candidates = []  # (abs_diff, diff, module, position, channel) tuples, local-k per module

    for g in keep_ids:
        n_g, gm_path, _ = all_group_files[g]
        group_mean = np.load(gm_path).astype(np.float64)

        n_rest = n_total - n_g
        rest_mean = (mean_total * n_total - group_mean * n_g) / n_rest
        diff = (group_mean - rest_mean).astype(np.float32)
        del group_mean

        all_diffs.append(diff.reshape(-1))

        flat = diff.reshape(-1)
        k = min(args.local_k, flat.size)
        local_idx = np.argpartition(np.abs(flat), -k)[-k:]
        pos, chan = np.unravel_index(local_idx, diff.shape)
        for i, p, c in zip(local_idx, pos, chan):
            candidates.append((abs(float(flat[i])), float(flat[i]), g, int(p), int(c)))
        del diff, flat

    pooled = np.concatenate(all_diffs)
    del all_diffs
    print(f"Pooled {pooled.size:,} values. Building histogram...")

    # global top-k from the merged per-module candidate pools
    candidates.sort(key=lambda x: x[0], reverse=True)
    top = candidates[: args.top_k]
    top_df = pd.DataFrame(top, columns=["abs_diff", "diff", "community_label", "token_position", "channel"])
    top_df.drop(columns="abs_diff").to_csv(out_dir / "top_diffs_pooled.csv", index=False)

    fig, ax = plt.subplots(figsize=(10, 5.5))
    ax.hist(pooled, bins=300, color="#7f9cbb", edgecolor="none")
    for _, row in top_df.iterrows():
        ax.axvline(row["diff"], color="#c0392b", linewidth=0.8, alpha=0.6)
    ax.set_xlabel("within-module mean - outside-module mean (per position, channel, module)")
    ax.set_ylabel(f"count (out of {pooled.size:,} pooled values)")
    ax.set_title(f"Pooled distribution across all {len(keep_ids)} modules x {N_TOKENS*N_DIMS:,} positions\n"
                 f"top {args.top_k} most extreme (module, position, channel) triples marked red -- no significance test yet")
    fig.tight_layout()
    fig.savefig(out_dir / "pooled_diff_histogram.png", dpi=150)
    plt.close(fig)

    print(f"\nTop {args.top_k} most extreme (module, position, channel) triples, pooled across all modules:")
    print(top_df.drop(columns="abs_diff").to_string(index=False))
    print(f"\nSaved pooled_diff_histogram.png and top_diffs_pooled.csv to {out_dir}/")


if __name__ == "__main__":
    main()
