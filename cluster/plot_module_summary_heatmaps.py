"""
Summary heatmaps across ALL modules at once, for both variance ratio and
mean shift (Cohen's d) -- an alternative to paging through one full-resolution
(4096,1536) heatmap per module.

Each output collapses ONE axis (average over channels, or average over
positions) and stacks every module as a row, so you get:
  - modules x channels   (which channels stand out, and for which modules)
  - modules x positions  (where along the sequence each module diverges)

4 images total (variance x {channel,position}, mean-shift x {channel,position})
instead of 63 -- everything visible in one scan instead of paging through
one module at a time.

Mean-shift uses the same leave-one-out "rest of population, excluding this
module" reference as the main pipeline (not "global", which would be
circular for large modules) -- reuses the Welford combine formula on saved
per-module stats, no new PSC run needed.

Usage:
    python3 plot_module_summary_heatmaps.py --results-dir results/ --out-dir plots/
"""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

N_TOKENS = 4096
N_DIMS = 1536


def combine(n_a, mean_a, M2_a, n_b, mean_b, M2_b):
    n_ab = n_a + n_b
    delta = mean_b - mean_a
    mean_ab = mean_a + delta * (n_b / n_ab)
    M2_ab = M2_a + M2_b + delta ** 2 * (n_a * n_b / n_ab)
    return n_ab, mean_ab, M2_ab


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--results-dir", default="results")
    parser.add_argument("--out-dir", default="plots")
    parser.add_argument("--min-reliable-genes", type=int, default=5,
                         help="Modules with fewer ACTUAL genes (post embedding-matching) "
                              "than this are excluded from the plots/ranking, but still "
                              "counted as part of the population for other modules' "
                              "comparisons. Default 5 to match --min-group-size from the "
                              "main analysis -- this exists because a module can pass "
                              "--min-group-size on its RAW CSV count but end up with fewer "
                              "genes than that once some turn out to have no matching "
                              "embedding, so the >=5 bar isn't always actually enforced on "
                              "the real data without this. Raise it (e.g. 15-20) if you want "
                              "a stricter reliability bar than what was originally decided.")
    args = parser.parse_args()

    results_dir = Path(args.results_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    global_var = np.load(results_dir / "global_feature_var.npy")
    summary = pd.read_csv(results_dir / "group_vs_global_summary.csv")

    # Collect file paths WITHOUT loading arrays yet -- holding all modules' float64
    # arrays in memory at once can need several GB for 60+ modules. Stream twice
    # instead: build the total first (discarding each module right after), then
    # reload one module at a time for its own stats.
    group_files = {}
    for _, srow in summary.iterrows():
        g = int(srow["community_label"])
        n_g = int(srow["n_genes"])
        gm_path = results_dir / f"group_{g}_mean.npy"
        gv_path = results_dir / f"group_{g}_var.npy"
        if gm_path.exists() and gv_path.exists() and n_g >= 2:
            group_files[g] = (n_g, gm_path, gv_path)

    # ALL modules with n_g>=2 count toward "rest of population" for other modules --
    # a small module's genes are still real data. But only RELIABLE modules (enough
    # genes for their own variance/effect-size estimate to mean something) get
    # plotted/ranked as a target. n_genes here is the count of genes that actually
    # had a matching embedding, which can be LOWER than --min-group-size at analysis
    # time if some of that module's genes had no embedding found -- e.g. a module
    # with 5 genes in the labels CSV but only 2 with embeddings ends up with n_genes=2
    # here even if --min-group-size 5 was used, so this filter catches that gap too.
    group_ids = sorted(group_files.keys())
    reliable_ids = [g for g in group_ids if group_files[g][0] >= args.min_reliable_genes]
    excluded = [g for g in group_ids if g not in reliable_ids]
    if excluded:
        print(f"Excluding {len(excluded)} modules from plots/ranking (< {args.min_reliable_genes} genes, "
              f"unreliable estimate): {excluded}")
    print(f"Building summary heatmaps across {len(reliable_ids)} reliable modules "
          f"(of {len(group_ids)} total analyzed)...")

    var_by_channel = np.zeros((len(reliable_ids), N_DIMS))
    var_by_position = np.zeros((len(reliable_ids), N_TOKENS))
    vardiff_by_channel = np.zeros((len(reliable_ids), N_DIMS))
    vardiff_by_position = np.zeros((len(reliable_ids), N_TOKENS))
    meandiff_by_channel = np.zeros((len(reliable_ids), N_DIMS))
    meandiff_by_position = np.zeros((len(reliable_ids), N_TOKENS))
    d_by_channel = np.zeros((len(reliable_ids), N_DIMS))
    d_by_position = np.zeros((len(reliable_ids), N_TOKENS))

    # Pass 1: precompute total once (O(n_groups)), over ALL modules (reliable and
    # not) -- every gene is still real data and belongs in "rest of population"
    # for other modules, even if its own module is too small to trust individually.
    n_total, mean_total, M2_total = 0, np.zeros_like(global_var, dtype=np.float64), np.zeros_like(global_var, dtype=np.float64)
    for g in group_ids:
        n_g, gm_path, gv_path = group_files[g]
        g_mean = np.load(gm_path).astype(np.float64)
        g_M2 = np.load(gv_path).astype(np.float64) * (n_g - 1)
        n_total, mean_total, M2_total = combine(n_total, mean_total, M2_total, n_g, g_mean, g_M2)
        del g_mean, g_M2

    # Pass 2: only for RELIABLE modules -- reload, reverse-subtract from the total (O(1))
    for i, g in enumerate(reliable_ids):
        n_g, gm_path, gv_path = group_files[g]
        group_mean = np.load(gm_path).astype(np.float64)
        group_var = np.load(gv_path)
        group_M2 = group_var.astype(np.float64) * (n_g - 1)

        # --- variance ratio (vs. true global, matching the main pipeline's convention) ---
        ratio = group_var / (global_var + 1e-8)
        var_by_channel[i] = ratio.mean(axis=0)   # avg over 4096 positions -> (1536,)
        var_by_position[i] = ratio.mean(axis=1)  # avg over 1536 channels -> (4096,)

        # --- variance RAW DIFFERENCE (mod_var - global_var), matching the original
        # whiteboard sketch literally. Averaging the signed difference directly
        # (not abs) so a module that's consistently tighter shows as negative,
        # consistently looser as positive -- same sign convention as the ratio.
        var_diff = group_var - global_var
        vardiff_by_channel[i] = var_diff.mean(axis=0)
        vardiff_by_position[i] = var_diff.mean(axis=1)

        # --- mean shift: both RAW DIFFERENCE (matches the whiteboard sketch's
        # "mod_mean minus global_mean" literally, vs. rest-of-population excluding
        # this module) and Cohen's d (standardized, size-independent) ---
        n_rest = n_total - n_g
        rest_mean = (mean_total * n_total - group_mean * n_g) / n_rest
        delta = group_mean - rest_mean
        rest_M2 = M2_total - group_M2 - delta ** 2 * (n_rest * n_g / n_total)
        rest_var = rest_M2 / (n_rest - 1)

        mean_diff = group_mean - rest_mean  # signed, matches variance-diff's sign convention
        meandiff_by_channel[i] = mean_diff.mean(axis=0)
        meandiff_by_position[i] = mean_diff.mean(axis=1)

        pooled_sd = np.sqrt((group_var + rest_var) / 2.0)
        with np.errstate(divide="ignore", invalid="ignore"):
            d = np.where(pooled_sd > 1e-8, (group_mean - rest_mean) / pooled_sd, 0.0)
        d_abs = np.abs(d)
        d_by_channel[i] = d_abs.mean(axis=0)
        d_by_position[i] = d_abs.mean(axis=1)

        if (i + 1) % 10 == 0:
            print(f"  ...{i+1}/{len(reliable_ids)} modules processed")

    if not reliable_ids:
        print(f"No modules met the >= {args.min_reliable_genes} gene threshold -- nothing to plot. "
              f"Try a lower --min-reliable-genes.")
        return

    # sort rows by overall effect size so the most notable modules are easy to spot
    var_order = np.argsort(var_by_channel.mean(axis=1))
    d_order = np.argsort(-d_by_channel.mean(axis=1))

    def plot_summary(matrix, order, xlabel, title, fname, cmap="viridis", center_zero=False):
        fig, ax = plt.subplots(figsize=(12, max(4, len(reliable_ids) * 0.15)))
        if center_zero:
            vmax = np.nanpercentile(np.abs(matrix), 99)
            im = ax.imshow(matrix[order], aspect="auto", cmap=cmap, vmin=-vmax, vmax=vmax)
        else:
            im = ax.imshow(matrix[order], aspect="auto", cmap=cmap)
        ax.set_yticks(range(len(reliable_ids)))
        ax.set_yticklabels([reliable_ids[i] for i in order], fontsize=6)
        ax.set_xlabel(xlabel)
        ax.set_ylabel("module (sorted by overall effect)")
        ax.set_title(title)
        fig.colorbar(im, ax=ax)
        fig.tight_layout()
        fig.savefig(out_dir / fname, dpi=200)
        plt.close(fig)

    plot_summary(var_by_channel, var_order, "channel (0-1535)",
                 "Variance RATIO to global, averaged over positions -- ALL modules",
                 "summary_variance_ratio_by_channel_all_modules.png")
    plot_summary(var_by_position, var_order, "token position (0-4095)",
                 "Variance RATIO to global, averaged over channels -- ALL modules",
                 "summary_variance_ratio_by_position_all_modules.png")
    plot_summary(vardiff_by_channel, var_order, "channel (0-1535)",
                 "Variance RAW DIFFERENCE from global (mod_var - global_var), averaged over positions -- ALL modules",
                 "summary_variance_difference_by_channel_all_modules.png", cmap="RdBu_r", center_zero=True)
    plot_summary(vardiff_by_position, var_order, "token position (0-4095)",
                 "Variance RAW DIFFERENCE from global (mod_var - global_var), averaged over channels -- ALL modules",
                 "summary_variance_difference_by_position_all_modules.png", cmap="RdBu_r", center_zero=True)
    plot_summary(meandiff_by_channel, d_order, "channel (0-1535)",
                 "Mean RAW DIFFERENCE (mod_mean - rest_mean), averaged over positions -- ALL modules",
                 "summary_mean_difference_by_channel_all_modules.png", cmap="RdBu_r", center_zero=True)
    plot_summary(meandiff_by_position, d_order, "token position (0-4095)",
                 "Mean RAW DIFFERENCE (mod_mean - rest_mean), averaged over channels -- ALL modules",
                 "summary_mean_difference_by_position_all_modules.png", cmap="RdBu_r", center_zero=True)
    plot_summary(d_by_channel, d_order, "channel (0-1535)",
                 "Mean-shift effect size (|Cohen's d|), averaged over positions -- ALL modules",
                 "summary_meanshift_by_channel_all_modules.png", cmap="magma")
    plot_summary(d_by_position, d_order, "token position (0-4095)",
                 "Mean-shift effect size (|Cohen's d|), averaged over channels -- ALL modules",
                 "summary_meanshift_by_position_all_modules.png", cmap="magma")

    print(f"Saved 8 summary heatmaps ({len(reliable_ids)} reliable modules of {len(group_ids)} total analyzed) to {out_dir}/")


if __name__ == "__main__":
    main()
