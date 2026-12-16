"""
Borzoi Gene Embedding Feature Exploration -- LEAN VERSION
============================================================
Trimmed down after a run wasted 4 hours generating plots and a network-stat
correlation analysis that weren't actually needed. This version does the
minimum: streams through gene embeddings once to compute global and
per-module mean+variance, then produces exactly three things:

  1. module_vs_global_variance_heatmap.png   full (4096,1536) grid, one
                                              highlighted module, variance
                                              ratio to global.
  2. module_vs_global_mean_heatmap.png       same grid, mean shift
                                              (z-score) vs. rest of
                                              population excluding itself.
  3. mean_shift_effect_size_by_module.png    Cohen's d (size-independent
                                              effect size) bar chart across
                                              EVERY module -- the "additional
                                              relevant plot."

Nothing else. No correlation-with-network-stats (real added per-gene cost,
wasn't being used), no top-channels bar, no positional profile, no
module-correlation matrix, no significance-count/FDR machinery (Cohen's d
alone answers "is there a real effect" without needing that).

For each gene, the Borzoi embedding is (4096 tokens x 1536 channels).
Streaming uses Welford's algorithm so the full 239GB dataset never needs
to be held in memory at once.

Still produces group_vs_global_summary.csv and the saved per-module
mean/var .npy files -- these are what plot_all_heatmaps.py and
plot_module_summary_heatmaps.py (the separate "all modules" scripts) read,
so this stays compatible with those.

EMBEDDING STORAGE
------------------
Confirmed PSC layout (bio260067p/shared/data_chunks):
  chunk_gene_embeddings/chunk_<N>_borzoi_embeddings.h5   (1000, 1536, 4096) per chunk
  chunk_gene_mappings/chunk_<N>_gene_mapping.csv         row i -> gene name for row i above

USAGE
-----
    python3 borzoi_embedding_pipeline.py \\
        --labels-csv DataS4_E16mouseEmbryo_nodeLabels_PCC0_4_clustPow2.csv \\
        --embeddings-dir /ocean/projects/bio260067p/shared/data_chunks \\
        --embedding-format chunked \\
        --min-group-size 5 \\
        --highlight-group 7 \\
        --out-dir results/ --plot-dir plots/
"""

import argparse
from pathlib import Path

import h5py
import numpy as np
import pandas as pd

N_TOKENS = 4096
N_DIMS = 1536


# ==========================================================================
# Streaming mean/variance
# ==========================================================================
class WelfordAccumulator:
    """Streaming mean/variance, vectorized over the full (4096, 1536) grid
    so we never hold more than one gene's array in memory at a time."""

    def __init__(self, shape):
        self.n = 0
        self.mean = np.zeros(shape, dtype=np.float64)
        self.M2 = np.zeros(shape, dtype=np.float64)

    def update(self, x):
        self.n += 1
        delta = x - self.mean
        self.mean += delta / self.n
        delta2 = x - self.mean
        self.M2 += delta * delta2

    @property
    def variance(self):
        if self.n < 2:
            return np.full_like(self.mean, np.nan)
        return self.M2 / (self.n - 1)


def combine(n_a, mean_a, M2_a, n_b, mean_b, M2_b):
    """Merge two separate (n, mean, M2) accumulators into one -- the
    standard parallel-variance formula (Chan et al.)."""
    n_ab = n_a + n_b
    delta = mean_b - mean_a
    mean_ab = mean_a + delta * (n_b / n_ab)
    M2_ab = M2_a + M2_b + delta ** 2 * (n_a * n_b / n_ab)
    return n_ab, mean_ab, M2_ab


# ==========================================================================
# Embedding loaders
# ==========================================================================
class EmbeddingStore:
    def get(self, gene_name):
        raise NotImplementedError

    def close(self):
        pass


class PerGeneH5Store(EmbeddingStore):
    def __init__(self, embeddings_dir, dataset_key="embedding"):
        self.dir = Path(embeddings_dir)
        self.dataset_key = dataset_key

    def get(self, gene_name):
        path = self.dir / f"{gene_name}.h5"
        if not path.exists():
            return None
        with h5py.File(path, "r") as f:
            key = self.dataset_key if self.dataset_key in f else list(f.keys())[0]
            return np.asarray(f[key][:], dtype=np.float32)


class ConsolidatedH5Store(EmbeddingStore):
    def __init__(self, h5_path):
        self._f = h5py.File(h5_path, "r")

    def get(self, gene_name):
        if gene_name not in self._f:
            return None
        return np.asarray(self._f[gene_name][:], dtype=np.float32)

    def close(self):
        self._f.close()


class ChunkedH5Store(EmbeddingStore):
    """Confirmed PSC layout: chunk_gene_embeddings/chunk_<N>_borzoi_embeddings.h5
    (dataset '_orig_mod.transformer.7', shape (n_genes, 1536, 4096)) +
    chunk_gene_mappings/chunk_<N>_gene_mapping.csv (column 'Gene', row order
    matches the embeddings array). Each gene's slice is transposed on load
    to (4096, 1536) to match this script's (N_TOKENS, N_DIMS) convention."""

    DATASET_KEY = "_orig_mod.transformer.7"

    def __init__(self, embeddings_dir):
        base = Path(embeddings_dir)
        self.emb_dir = base / "chunk_gene_embeddings"
        self.map_dir = base / "chunk_gene_mappings"
        emb_paths = sorted(self.emb_dir.glob("chunk_*_borzoi_embeddings.h5"))
        if not emb_paths:
            raise FileNotFoundError(f"No chunk_*_borzoi_embeddings.h5 files under {self.emb_dir}")
        self._chunk_ids = [p.name.split("_")[1] for p in emb_paths]
        self._index = None
        self._open_chunk_id = None
        self._open_file = None

    def _build_index(self):
        self._index = {}
        for chunk_id in self._chunk_ids:
            map_path = self.map_dir / f"chunk_{chunk_id}_gene_mapping.csv"
            df = pd.read_csv(map_path, usecols=["Gene"])
            for row_idx, gene in enumerate(df["Gene"]):
                self._index[gene] = (chunk_id, row_idx)

    def get(self, gene_name):
        if self._index is None:
            self._build_index()
        loc = self._index.get(gene_name)
        if loc is None:
            return None
        chunk_id, row_idx = loc
        if chunk_id != self._open_chunk_id:
            if self._open_file is not None:
                self._open_file.close()
            emb_path = self.emb_dir / f"chunk_{chunk_id}_borzoi_embeddings.h5"
            self._open_file = h5py.File(emb_path, "r")
            self._open_chunk_id = chunk_id
        arr = self._open_file[self.DATASET_KEY][row_idx]  # (1536, 4096)
        return np.asarray(arr, dtype=np.float32).T  # -> (4096, 1536)

    def close(self):
        if self._open_file is not None:
            self._open_file.close()
            self._open_file = None


def make_store(embeddings_dir, fmt):
    if fmt == "per_gene":
        return PerGeneH5Store(embeddings_dir)
    if fmt == "consolidated":
        return ConsolidatedH5Store(embeddings_dir)
    if fmt == "chunked":
        return ChunkedH5Store(embeddings_dir)
    raise ValueError(f"Unknown embedding format: {fmt}")


# ==========================================================================
# Analysis: stream once, compute global + per-module mean/var
# ==========================================================================
def run_analysis(args):
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    labels = pd.read_csv(args.labels_csv, usecols=["name", "community_label"])
    group_sizes = labels["community_label"].value_counts()
    keep_groups = group_sizes[group_sizes >= args.min_group_size]
    if args.max_groups:
        keep_groups = keep_groups.sort_values(ascending=False).head(args.max_groups)
    keep_groups = keep_groups.index

    labels = labels[labels["community_label"].isin(keep_groups)].reset_index(drop=True)
    print(
        f"{len(group_sizes)} total community_label groups; "
        f"analyzing {len(keep_groups)} with >= {args.min_group_size} genes "
        f"({len(labels)} genes total)"
    )

    store = make_store(args.embeddings_dir, args.embedding_format)
    global_acc = WelfordAccumulator((N_TOKENS, N_DIMS))
    group_accs = {g: WelfordAccumulator((N_TOKENS, N_DIMS)) for g in keep_groups}

    missing = []
    for i, row in enumerate(labels.itertuples(index=False), start=1):
        gene, group = row.name, row.community_label

        if (
            args.max_genes_per_group is not None
            and group_accs[group].n >= args.max_genes_per_group
        ):
            continue

        emb = store.get(gene)
        if emb is None:
            missing.append(gene)
            continue
        if emb.shape != (N_TOKENS, N_DIMS):
            emb = emb.reshape(N_TOKENS, N_DIMS)

        global_acc.update(emb)
        group_accs[group].update(emb)

        if i % 500 == 0:
            print(f"  ...processed {i}/{len(labels)} genes")

    store.close()

    if missing:
        print(f"Warning: {len(missing)} genes had no embedding found (e.g. {missing[:5]})")
    print(f"Global accumulator saw {global_acc.n} genes total")

    global_mean = global_acc.mean.astype(np.float32)
    global_var = global_acc.variance.astype(np.float32)
    np.save(out_dir / "global_feature_mean.npy", global_mean)
    np.save(out_dir / "global_feature_var.npy", global_var)

    rows = []
    for g, acc in group_accs.items():
        if acc.n < 2:
            continue
        group_mean = acc.mean.astype(np.float32)
        group_var = acc.variance.astype(np.float32)
        var_ratio = group_var / (global_var + 1e-8)

        rows.append({
            "community_label": g,
            "n_genes": acc.n,
            "mean_var_ratio_to_global": float(np.nanmean(var_ratio)),
        })
        np.save(out_dir / f"group_{g}_mean.npy", group_mean)
        np.save(out_dir / f"group_{g}_var.npy", group_var)

    summary = pd.DataFrame(rows).sort_values("mean_var_ratio_to_global")
    summary.to_csv(out_dir / "group_vs_global_summary.csv", index=False)
    print(f"Saved global stats + {len(rows)} module stats to {out_dir}/")


# ==========================================================================
# Plots: heatmap pair for the highlighted module + Cohen's d bar for all
# ==========================================================================
def run_plots(args):
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib not available -- skipping plots (try: pip install --user matplotlib)")
        return

    plt.rcParams.update({
        "figure.facecolor": "white", "axes.facecolor": "white",
        "axes.edgecolor": "#333333", "axes.labelcolor": "#222222",
        "text.color": "#222222", "xtick.color": "#333333",
        "ytick.color": "#333333", "font.size": 11,
    })
    BASE, GRID = "#7f9cbb", "#e6e6e6"

    results_dir = Path(args.out_dir)
    plot_dir = Path(args.plot_dir)
    plot_dir.mkdir(parents=True, exist_ok=True)
    highlight = args.highlight_group

    summary_path = results_dir / "group_vs_global_summary.csv"
    global_var_path = results_dir / "global_feature_var.npy"
    if not summary_path.exists() or not global_var_path.exists():
        print(f"Skipping plots: {summary_path.name} / {global_var_path.name} not found. Run the analysis first.")
        return

    summary = pd.read_csv(summary_path)
    global_var = np.load(global_var_path)

    if highlight is None:
        highlight = int(summary.sort_values("mean_var_ratio_to_global").iloc[0]["community_label"])
        print(f"No --highlight-group given, using strongest signal: module {highlight}")

    # ---- Collect file paths for every module (for the leave-one-out total) ----
    group_files = {}
    for _, srow in summary.iterrows():
        g = int(srow["community_label"])
        n_g = int(srow["n_genes"])
        gm_path = results_dir / f"group_{g}_mean.npy"
        gv_path = results_dir / f"group_{g}_var.npy"
        if gm_path.exists() and gv_path.exists() and n_g >= 2:
            group_files[g] = (n_g, gm_path, gv_path)

    # ---- Pass 1: precompute total once (O(n_groups)), not O(n_groups^2) ----
    n_total, mean_total, M2_total = 0, np.zeros_like(global_var, dtype=np.float64), np.zeros_like(global_var, dtype=np.float64)
    for g, (n_g, gm_path, gv_path) in group_files.items():
        g_mean = np.load(gm_path).astype(np.float64)
        g_M2 = np.load(gv_path).astype(np.float64) * (n_g - 1)
        n_total, mean_total, M2_total = combine(n_total, mean_total, M2_total, n_g, g_mean, g_M2)
        del g_mean, g_M2

    # ---- Pass 2: Cohen's d for EVERY module (needed for the bar chart) ----
    d_rows = []
    highlight_z = None  # saved for the mean heatmap below
    highlight_var_ratio = None  # saved for the variance heatmap below

    for g, (n_g, gm_path, gv_path) in group_files.items():
        group_mean = np.load(gm_path).astype(np.float64)
        group_var_f64 = np.load(gv_path).astype(np.float64)
        group_M2 = group_var_f64 * (n_g - 1)

        n_rest = n_total - n_g
        if n_rest < 2:
            continue
        rest_mean = (mean_total * n_total - group_mean * n_g) / n_rest
        delta = group_mean - rest_mean
        rest_M2 = M2_total - group_M2 - delta ** 2 * (n_rest * n_g / n_total)
        rest_var = rest_M2 / (n_rest - 1)

        pooled_sd = np.sqrt((group_var_f64 + rest_var) / 2.0)
        with np.errstate(divide="ignore", invalid="ignore"):
            d = np.where(pooled_sd > 1e-8, (group_mean - rest_mean) / pooled_sd, 0.0)
        d_rows.append({"community_label": g, "n_genes": n_g, "mean_abs_cohens_d": float(np.mean(np.abs(d)))})

        if g == highlight:
            se = np.sqrt(group_var_f64 / n_g + rest_var / n_rest)
            with np.errstate(divide="ignore", invalid="ignore"):
                highlight_z = np.where(se > 1e-8, (group_mean - rest_mean) / se, 0.0)
            highlight_var_ratio = group_var_f64 / (global_var.astype(np.float64) + 1e-8)

    if not d_rows:
        print("No modules with >=2 genes found -- nothing to plot.")
        return

    d_df = pd.DataFrame(d_rows).sort_values("mean_abs_cohens_d", ascending=False)
    d_df.to_csv(results_dir / "mean_shift_effect_size_summary.csv", index=False)

    # ---- Plot 1: variance ratio heatmap, highlighted module ----
    if highlight_var_ratio is not None:
        fig, ax = plt.subplots(figsize=(10, 6))
        vmax = np.nanpercentile(np.abs(highlight_var_ratio - 1), 99)
        im = ax.imshow(highlight_var_ratio.T, aspect="auto", cmap="RdBu_r", vmin=1 - vmax, vmax=1 + vmax)
        ax.set_xlabel("token position (0-4095)")
        ax.set_ylabel("channel (0-1535)")
        ax.set_title(f"Module {highlight}: variance ratio to global\n(blue = tighter than global, red = looser)")
        fig.colorbar(im, ax=ax, label="within-module var / global var")
        fig.tight_layout()
        fig.savefig(plot_dir / "module_vs_global_variance_heatmap.png", dpi=200)
        plt.close(fig)
        print(f"Saved module_vs_global_variance_heatmap.png (module {highlight}) to {plot_dir}/")
    else:
        print(f"Skipping variance heatmap: module {highlight} not found among analyzed modules.")

    # ---- Plot 2: mean shift (z-score) heatmap, highlighted module ----
    if highlight_z is not None:
        fig, ax = plt.subplots(figsize=(10, 6))
        vmax = np.nanpercentile(np.abs(highlight_z), 99)
        im = ax.imshow(highlight_z.T, aspect="auto", cmap="RdBu_r", vmin=-vmax, vmax=vmax)
        ax.set_xlabel("token position (0-4095)")
        ax.set_ylabel("channel (0-1535)")
        ax.set_title(f"Module {highlight}: mean shift (z-score) vs. rest of population\n(excluding itself; red = higher than rest, blue = lower)")
        fig.colorbar(im, ax=ax, label="z-score")
        fig.tight_layout()
        fig.savefig(plot_dir / "module_vs_global_mean_heatmap.png", dpi=200)
        plt.close(fig)
        print(f"Saved module_vs_global_mean_heatmap.png (module {highlight}) to {plot_dir}/")
    else:
        print(f"Skipping mean heatmap: module {highlight} not found among analyzed modules.")

    # ---- Plot 3: Cohen's d effect size, ALL modules ----
    fig, ax = plt.subplots(figsize=(9, 5.5))
    ax.bar(d_df["community_label"].astype(str), d_df["mean_abs_cohens_d"], color=BASE)
    ax.set_xlabel("gene community module")
    ax.set_ylabel("mean |Cohen's d|\n(across all 6,291,456 features)")
    ax.set_title("Effect size of mean shift, module vs. rest\n(size-independent -- not inflated by module gene count)")
    ax.grid(axis="y", color=GRID, linewidth=0.8, zorder=0)
    ax.set_axisbelow(True)
    plt.xticks(rotation=90 if len(d_df) > 20 else 0, fontsize=7 if len(d_df) > 20 else 10)
    fig.tight_layout()
    fig.savefig(plot_dir / "mean_shift_effect_size_by_module.png", dpi=200)
    plt.close(fig)
    print(f"Saved mean_shift_effect_size_by_module.png ({len(d_df)} modules) to {plot_dir}/")


# ==========================================================================
# CLI
# ==========================================================================
def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--labels-csv")
    parser.add_argument("--embeddings-dir")
    parser.add_argument("--embedding-format", choices=["per_gene", "consolidated", "chunked"], default="chunked")
    parser.add_argument("--out-dir", default="results")
    parser.add_argument("--plot-dir", default="plots")
    parser.add_argument("--min-group-size", type=int, default=10)
    parser.add_argument("--max-groups", type=int, default=None)
    parser.add_argument("--max-genes-per-group", type=int, default=None)
    parser.add_argument("--highlight-group", type=int, default=None,
                         help="community_label for the two heatmaps (default: strongest signal)")
    parser.add_argument("--skip-plots", action="store_true")
    parser.add_argument("--plots-only", action="store_true",
                         help="Skip analysis, just re-plot from an existing --out-dir")
    args = parser.parse_args()

    if not args.plots_only:
        if not args.labels_csv or not args.embeddings_dir:
            parser.error("--labels-csv and --embeddings-dir are required unless --plots-only is set")
        run_analysis(args)

    if not args.skip_plots:
        run_plots(args)


if __name__ == "__main__":
    main()
