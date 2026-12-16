"""
Generate the module-vs-rest full-resolution heatmaps for selected modules
found in results/, without re-running the full pipeline's other analyses.

Four versions per module (all at full (4096,1536) resolution -- every
individual cell, nothing averaged away):
  - VARIANCE RATIO (mod_var / global_var): scale-normalized.
  - VARIANCE DIFFERENCE (mod_var - global_var): raw subtraction, matching
    the original whiteboard sketch literally.
  - MEAN DIFFERENCE (mod_mean - rest_mean): raw subtraction, vs. rest of
    population EXCLUDING this module (not "global", which would be
    circular for large modules -- same leave-one-out approach as the main
    pipeline and the summary-heatmap script).
  - MEAN Z-SCORE: the mean difference standardized by its standard error --
    a difference of the same raw size means something different depending
    on how spread out that cell naturally is, same reasoning as the
    ratio-vs-difference choice for variance.

Because the mean comparison needs "rest of population excluding this
module," this reads every module's saved mean/var (not just the ones you
select) to build that reference once -- but only the ones you name in
--modules get plotted at full resolution, which is the point of this
script: seeing every individual cell for a HANDFUL of modules, since all
63 at full resolution isn't representable as one readable image (see
plot_module_summary_heatmaps.py for the all-modules-at-once view, which
necessarily averages one axis to fit everyone in).

Usage:
    All modules:            python3 plot_all_heatmaps.py --results-dir results/
    Specific modules only:  python3 plot_all_heatmaps.py --results-dir results/ --modules 47,38,56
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
    parser.add_argument("--out-dir", default="plots/heatmaps_selected")
    parser.add_argument("--modules", type=str, default=None,
                         help="Comma-separated module IDs, e.g. '47,38,56'. "
                              "Default: every module found in results-dir.")
    parser.add_argument("--include-global", action="store_true",
                         help="Also plot the standalone global mean and variance "
                              "matrices -- 'across all genes' on their own, not "
                              "compared against anything.")
    args = parser.parse_args()

    results_dir = Path(args.results_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    global_var = np.load(results_dir / "global_feature_var.npy")

    if args.include_global:
        global_mean_path = results_dir / "global_feature_mean.npy"
        if global_mean_path.exists():
            global_mean = np.load(global_mean_path)

            fig, ax = plt.subplots(figsize=(10, 6))
            vmax = np.nanpercentile(np.abs(global_mean), 99)
            im = ax.imshow(global_mean.T, aspect="auto", cmap="RdBu_r", vmin=-vmax, vmax=vmax)
            ax.set_xlabel("token position (0-4095)")
            ax.set_ylabel("channel (0-1535)")
            ax.set_title("GLOBAL mean, across all genes\n(not compared to anything -- this is the raw baseline)")
            fig.colorbar(im, ax=ax, label="mean activation")
            fig.tight_layout()
            fig.savefig(out_dir / "global_mean_heatmap.png", dpi=150)
            plt.close(fig)
            print(f"Saved global_mean_heatmap.png to {out_dir}/")
        else:
            print(f"Skipping global mean heatmap: {global_mean_path.name} not found.")

        fig, ax = plt.subplots(figsize=(10, 6))
        vmax = np.nanpercentile(global_var, 99)
        im = ax.imshow(global_var.T, aspect="auto", cmap="viridis", vmin=0, vmax=vmax)
        ax.set_xlabel("token position (0-4095)")
        ax.set_ylabel("channel (0-1535)")
        ax.set_title("GLOBAL variance, across all genes\n(not compared to anything -- this is the raw baseline)")
        fig.colorbar(im, ax=ax, label="variance")
        fig.tight_layout()
        fig.savefig(out_dir / "global_variance_heatmap.png", dpi=150)
        plt.close(fig)
        print(f"Saved global_variance_heatmap.png to {out_dir}/")

    summary_path = results_dir / "group_vs_global_summary.csv"
    have_summary = summary_path.exists()
    if not have_summary:
        print(f"Warning: {summary_path.name} not found -- mean-difference/z-score "
              f"heatmaps need it (for n_genes and the leave-one-out reference) and "
              f"will be skipped. Variance heatmaps will still be generated.")

    if args.modules:
        wanted = [int(x.strip()) for x in args.modules.split(",") if x.strip()]
    else:
        wanted = None  # resolved below once we know what's available

    # ---- Build the leave-one-out total once (needed for mean comparisons) ----
    n_total, mean_total, M2_total = 0, None, None
    group_n = {}
    if have_summary:
        summary = pd.read_csv(summary_path)
        group_n = {int(r["community_label"]): int(r["n_genes"]) for _, r in summary.iterrows()}
        mean_total = np.zeros_like(global_var, dtype=np.float64)
        M2_total = np.zeros_like(global_var, dtype=np.float64)
        for g, n_g in group_n.items():
            gm_path = results_dir / f"group_{g}_mean.npy"
            gv_path = results_dir / f"group_{g}_var.npy"
            if not (gm_path.exists() and gv_path.exists()) or n_g < 2:
                continue
            g_mean = np.load(gm_path).astype(np.float64)
            g_M2 = np.load(gv_path).astype(np.float64) * (n_g - 1)
            n_total, mean_total, M2_total = combine(n_total, mean_total, M2_total, n_g, g_mean, g_M2)
            del g_mean, g_M2

    if wanted is None:
        group_var_paths = sorted(results_dir.glob("group_*_var.npy"))
        wanted = []
        for p in group_var_paths:
            try:
                wanted.append(int(p.stem.replace("group_", "").replace("_var", "")))
            except ValueError:
                continue

    missing = [g for g in wanted if not (results_dir / f"group_{g}_var.npy").exists()]
    if missing:
        print(f"Warning: not found, skipping: {missing}")
    wanted = [g for g in wanted if g not in missing]

    print(f"Found {len(wanted)} modules to plot.")

    for i, g in enumerate(wanted, start=1):
        gv_path = results_dir / f"group_{g}_var.npy"
        group_var = np.load(gv_path)
        ratio = group_var / (global_var + 1e-8)
        var_diff = group_var - global_var

        # --- variance ratio ---
        fig, ax = plt.subplots(figsize=(10, 6))
        vmax = np.nanpercentile(np.abs(ratio - 1), 99)
        im = ax.imshow(ratio.T, aspect="auto", cmap="RdBu_r", vmin=1 - vmax, vmax=1 + vmax)
        ax.set_xlabel("token position (0-4095)")
        ax.set_ylabel("channel (0-1535)")
        ax.set_title(f"Module {g}: variance RATIO to global\n(blue = tighter than global, red = looser)")
        fig.colorbar(im, ax=ax, label="within-module var / global var")
        fig.tight_layout()
        fig.savefig(out_dir / f"module{g}_variance_ratio_heatmap.png", dpi=150)
        plt.close(fig)

        # --- variance raw difference ---
        fig, ax = plt.subplots(figsize=(10, 6))
        vmax = np.nanpercentile(np.abs(var_diff), 99)
        im = ax.imshow(var_diff.T, aspect="auto", cmap="RdBu_r", vmin=-vmax, vmax=vmax)
        ax.set_xlabel("token position (0-4095)")
        ax.set_ylabel("channel (0-1535)")
        ax.set_title(f"Module {g}: variance DIFFERENCE from global (raw)\n(mod_var - global_var; blue = lower, red = higher)")
        fig.colorbar(im, ax=ax, label="mod_var - global_var")
        fig.tight_layout()
        fig.savefig(out_dir / f"module{g}_variance_difference_heatmap.png", dpi=150)
        plt.close(fig)

        # --- mean difference + z-score (needs the leave-one-out total) ---
        if have_summary and g in group_n and group_n[g] >= 2:
            n_g = group_n[g]
            n_rest = n_total - n_g
            if n_rest >= 2:
                gm_path = results_dir / f"group_{g}_mean.npy"
                group_mean = np.load(gm_path).astype(np.float64)
                group_M2 = group_var.astype(np.float64) * (n_g - 1)

                rest_mean = (mean_total * n_total - group_mean * n_g) / n_rest
                delta = group_mean - rest_mean
                rest_M2 = M2_total - group_M2 - delta ** 2 * (n_rest * n_g / n_total)
                rest_var = rest_M2 / (n_rest - 1)

                mean_diff = group_mean - rest_mean
                se = np.sqrt(group_var.astype(np.float64) / n_g + rest_var / n_rest)
                with np.errstate(divide="ignore", invalid="ignore"):
                    z = np.where(se > 1e-8, mean_diff / se, 0.0)

                fig, ax = plt.subplots(figsize=(10, 6))
                vmax = np.nanpercentile(np.abs(mean_diff), 99)
                im = ax.imshow(mean_diff.T, aspect="auto", cmap="RdBu_r", vmin=-vmax, vmax=vmax)
                ax.set_xlabel("token position (0-4095)")
                ax.set_ylabel("channel (0-1535)")
                ax.set_title(f"Module {g}: mean DIFFERENCE from rest (raw)\n(mod_mean - rest_mean, excluding itself; blue = lower, red = higher)")
                fig.colorbar(im, ax=ax, label="mod_mean - rest_mean")
                fig.tight_layout()
                fig.savefig(out_dir / f"module{g}_mean_difference_heatmap.png", dpi=150)
                plt.close(fig)

                fig, ax = plt.subplots(figsize=(10, 6))
                vmax = np.nanpercentile(np.abs(z), 99)
                im = ax.imshow(z.T, aspect="auto", cmap="RdBu_r", vmin=-vmax, vmax=vmax)
                ax.set_xlabel("token position (0-4095)")
                ax.set_ylabel("channel (0-1535)")
                ax.set_title(f"Module {g}: mean shift (z-score) vs. rest\n(excluding itself; red = higher than rest, blue = lower)")
                fig.colorbar(im, ax=ax, label="z-score")
                fig.tight_layout()
                fig.savefig(out_dir / f"module{g}_mean_zscore_heatmap.png", dpi=150)
                plt.close(fig)
            else:
                print(f"  module {g}: not enough 'rest of population' genes for a mean comparison, skipping mean heatmaps.")
        elif have_summary:
            print(f"  module {g}: not in {summary_path.name} or too few genes, skipping mean heatmaps.")

        if i % 10 == 0:
            print(f"  ...{i}/{len(wanted)} done")

    n_per_module = 4 if have_summary else 2
    print(f"Saved up to {len(wanted) * n_per_module} heatmaps ({len(wanted)} modules) to {out_dir}/")


if __name__ == "__main__":
    main()

