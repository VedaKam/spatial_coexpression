"""
Boxplots of raw per-gene embedding values at the top significant (position,
channel) cells -- the last step from the original whiteboard sketch:
"make a box plot of the 3 to 5 (p,c) with the highest absolute value
differences between the 2 boxplot means."

Where this fits in the pipeline:
  1. borzoi_embedding_pipeline.py       -> streaming mean/var per module
  2. plot_pooled_diff_histogram.py      -> pooled histogram of mean diffs
  3. find_significant_positions.py      -> Welch's t + BH-FDR, picks the
                                            top-K (p,c) cells per module
  4. plot_top_position_boxplots.py (this script) -> for those specific
                                            top-K cells, go back to the RAW
                                            per-gene embeddings and show the
                                            actual distribution of values:
                                            within-module genes vs. genes in
                                            the other reliable modules
                                            (leave-one-out "rest", same
                                            population find_significant_
                                            positions.py tested against --
                                            non-module genes are excluded).

This needs a fresh pass over the raw chunked .h5 files (mean/var summaries
alone can't reconstruct a distribution), but it's cheap: for each gene we
only pull out a handful of scalar values (one per target (p,c) cell), not
the full 4096x1536 grid.

Usage:
    python3 plot_top_position_boxplots.py \\
        --chunk-dir /ocean/projects/.../borzoi_embeddings \\
        --labels-csv DataS4_E16mouseEmbryo_nodeLabels_PCC0_4_clustPow2.csv \\
        --significance-dir results/significance \\
        --out-dir results/significance/boxplots \\
        --top-n-modules 5 \\
        --top-k-positions 3

    # or target specific modules explicitly:
    python3 plot_top_position_boxplots.py \\
        --chunk-dir ... --labels-csv ... --significance-dir results/significance \\
        --out-dir results/significance/boxplots \\
        --modules 63,7,44 --top-k-positions 5
"""

import argparse
import re
from pathlib import Path

import h5py
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

N_TOKENS = 4096
N_DIMS = 1536
DATASET_KEY = "_orig_mod.transformer.7"


class ChunkedH5Store:
    """Iterates (gene_name, module_label, cell_values) across all
    chunk_gene_embeddings/*.h5 + chunk_gene_mappings/*.csv pairs. Same
    layout as borzoi_embedding_pipeline.py's ChunkedH5Store (column 'Gene',
    row order == h5 array order, dataset shape (n_genes, 1536, 4096) =
    (gene, channel, position)).

    Unlike a naive per-gene load, this only reads the specific CHANNEL rows
    that are actually needed (h5py supports one fancy/list index alongside
    plain slices), not the full (1536, 4096) ~25MB grid per gene -- for a
    handful of target cells that's the difference between reading a few
    hundred KB per gene vs. 25MB per gene, which is what caused the
    previous version of this script to time out on PSC.
    """

    DATASET_KEY = DATASET_KEY

    def __init__(self, chunk_dir: Path, gene_to_module: dict, target_channels: list):
        self.emb_dir = chunk_dir / "chunk_gene_embeddings"
        self.map_dir = chunk_dir / "chunk_gene_mappings"
        self.gene_to_module = gene_to_module
        # sorted unique channels actually needed, and the h5py requires an
        # increasing index list for fancy indexing
        self.channels = sorted(set(target_channels))
        self.channel_to_row = {c: i for i, c in enumerate(self.channels)}

        chunk_ids = []
        for p in self.emb_dir.glob("chunk_*_borzoi_embeddings.h5"):
            m = re.search(r"chunk_(\d+)_borzoi_embeddings\.h5", p.name)
            if m:
                chunk_ids.append(int(m.group(1)))
        self.chunk_ids = sorted(chunk_ids)
        if not self.chunk_ids:
            raise FileNotFoundError(f"No chunk_*_borzoi_embeddings.h5 files found under {self.emb_dir}")

    def iter_genes(self):
        name_col_candidates = ["gene_name", "Gene", "name", "gene"]
        for chunk_num, cid in enumerate(self.chunk_ids, 1):
            print(f"  [chunk {chunk_num}/{len(self.chunk_ids)}] reading chunk_{cid}_borzoi_embeddings.h5 "
                  f"(only {len(self.channels)} of 1536 channels per gene) ...", flush=True)
            h5_path = self.emb_dir / f"chunk_{cid}_borzoi_embeddings.h5"
            map_path = self.map_dir / f"chunk_{cid}_gene_mapping.csv"
            mapping = pd.read_csv(map_path)
            name_col = next((c for c in name_col_candidates if c in mapping.columns), mapping.columns[0])
            has_explicit_index = "index" in mapping.columns
            with h5py.File(h5_path, "r") as f:
                ds = f[self.DATASET_KEY]  # shape (n_genes, 1536, 4096) = (gene, channel, position)
                for pos, (_, row) in enumerate(mapping.iterrows()):
                    gene_name = row[name_col]
                    idx = int(row["index"]) if has_explicit_index else pos
                    module = self.gene_to_module.get(gene_name)
                    if module is None:
                        continue  # not in any smoothie module -- skip (sparse signal)
                    # read ONLY the needed channel rows, full position axis
                    # (h5py: one fancy/list index [self.channels] + a plain
                    # int index [idx] + a full slice [:] is supported)
                    sub = ds[idx, self.channels, :]  # shape (len(self.channels), 4096)
                    yield gene_name, module, sub, self.channel_to_row


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--chunk-dir", required=True,
                         help="Directory containing chunk_gene_embeddings/ and chunk_gene_mappings/")
    parser.add_argument("--labels-csv", required=True,
                         help="DataS4_...clustPow2.csv with columns 'name' and 'community_label'")
    parser.add_argument("--significance-dir", required=True,
                         help="Output dir from find_significant_positions.py "
                              "(contains significant_positions_summary.csv and top_positions/)")
    parser.add_argument("--out-dir", default="results/significance/boxplots")
    parser.add_argument("--top-n-modules", type=int, default=5,
                         help="If --modules not given, pick this many modules "
                              "ranked by n_significant_fdr from the summary CSV.")
    parser.add_argument("--modules", type=str, default=None,
                         help="Comma-separated explicit module IDs, overrides --top-n-modules.")
    parser.add_argument("--top-k-positions", type=int, default=3,
                         help="How many top (position, channel) cells to plot per module.")
    parser.add_argument("--rest-modules", type=str, default="all",
                         help="Comma-separated module IDs that define the 'rest of population' "
                              "comparison pool for EVERY plotted module -- should normally be "
                              "ALL reliable modules, to match the actual leave-one-out population "
                              "find_significant_positions.py tested against. Default 'all' uses "
                              "every module_label present in significant_positions_summary.csv. "
                              "This is intentionally separate from --modules/--top-n-modules, "
                              "which only controls which modules get PLOTTED.")
    args = parser.parse_args()

    sig_dir = Path(args.significance_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # ---- pick modules ----
    summary = pd.read_csv(sig_dir / "significant_positions_summary.csv")
    if args.modules:
        module_ids = [int(x) for x in args.modules.split(",")]
    else:
        module_ids = (
            summary.sort_values("n_significant_fdr", ascending=False)
            .head(args.top_n_modules)["community_label"]
            .astype(int)
            .tolist()
        )
    print(f"Selected modules to plot: {module_ids}")

    if args.rest_modules == "all":
        rest_module_ids = set(summary["community_label"].astype(int).tolist())
    else:
        rest_module_ids = set(int(x) for x in args.rest_modules.split(","))
    print(f"Rest-of-population pool drawn from {len(rest_module_ids)} modules "
          f"(should match the reliable-module set find_significant_positions.py used).")

    # ---- collect target (module, position, channel) cells from top_positions CSVs ----
    targets = []  # list of dicts: module, position, channel, diff, welch_t, p_value, significant_fdr
    for g in module_ids:
        top_path = sig_dir / "top_positions" / f"module_{g}_top_positions.csv"
        if not top_path.exists():
            print(f"  [skip] no top_positions file for module {g} ({top_path})")
            continue
        top_df = pd.read_csv(top_path).head(args.top_k_positions)
        for _, row in top_df.iterrows():
            targets.append({
                "module": g,
                "position": int(row["token_position"]),
                "channel": int(row["channel"]),
                "diff": float(row["diff"]),
                "welch_t": float(row["welch_t"]),
                "p_value": float(row["p_value"]),
                "significant_fdr": bool(row["significant_fdr"]),
            })
    if not targets:
        raise SystemExit("No target (position, channel) cells found -- check --significance-dir path.")
    print(f"Collected {len(targets)} target cells across {len(module_ids)} modules.")

    target_modules = set(t["module"] for t in targets)

    # ---- load gene -> module mapping (only genes in one of the 63 smoothie modules) ----
    labels = pd.read_csv(args.labels_csv)
    gene_to_module = dict(zip(labels["name"], labels["community_label"].astype(int)))

    # ---- single pass over raw chunks, extracting only the needed scalars per gene ----
    # values[module_id] -> {(position,channel): [raw values for genes in that module]}
    values = {g: {(t["position"], t["channel"]): [] for t in targets} for g in module_ids}
    # also track "rest" (genes in any OTHER reliable module) per target
    rest_values = {g: {(t["position"], t["channel"]): [] for t in targets} for g in module_ids}

    target_channels = [t["channel"] for t in targets]
    store = ChunkedH5Store(Path(args.chunk_dir), gene_to_module, target_channels)
    n_expected = len(gene_to_module)
    print(f"Scanning chunks for up to {n_expected:,} labeled genes "
          f"(will skip any not present in the chunk files); reading "
          f"{len(store.channels)} distinct channels per gene instead of all 1536 ...", flush=True)
    import time
    t_start = time.time()
    n_genes_seen = 0
    for gene_name, gene_module, sub, channel_to_row in store.iter_genes():
        n_genes_seen += 1
        if n_genes_seen % 500 == 0:
            elapsed = time.time() - t_start
            rate = n_genes_seen / elapsed
            print(f"    ... {n_genes_seen:,} genes scanned "
                  f"({elapsed:.0f}s elapsed, {rate:.1f} genes/s)", flush=True)
        for t in targets:
            pc = (t["position"], t["channel"])
            val = float(sub[channel_to_row[t["channel"]], t["position"]])
            if gene_module == t["module"]:
                values[t["module"]][pc].append(val)
            elif gene_module in rest_module_ids:
                # pool genes from every OTHER reliable module (controlled by
                # --rest-modules, default "all") -- this is what makes the
                # boxplot's "rest" box match the actual leave-one-out
                # population find_significant_positions.py tested against,
                # independent of which modules we're choosing to PLOT.
                rest_values[t["module"]][pc].append(val)
    print(f"Scanned {n_genes_seen:,} genes with smoothie-module labels.")

    # ---- build boxplots: one figure per module, subplot per target position ----
    for g in module_ids:
        g_targets = [t for t in targets if t["module"] == g]
        if not g_targets:
            continue
        n = len(g_targets)
        fig, axes = plt.subplots(1, n, figsize=(4.2 * n, 5), squeeze=False)
        axes = axes[0]
        for ax, t in zip(axes, g_targets):
            pc = (t["position"], t["channel"])
            within = values[g][pc]
            rest = rest_values[g][pc]
            if not within or not rest:
                ax.set_title(f"p={t['position']}, c={t['channel']}\n(insufficient data)")
                continue
            bp = ax.boxplot([within, rest], tick_labels=[f"module {g}\n(n={len(within)})",
                                                           f"other modules\n(n={len(rest)})"],
                             patch_artist=True, widths=0.6)
            bp["boxes"][0].set_facecolor("#c0392b")
            bp["boxes"][0].set_alpha(0.6)
            bp["boxes"][1].set_facecolor("#7f9cbb")
            bp["boxes"][1].set_alpha(0.6)
            sig_tag = "significant (FDR)" if t["significant_fdr"] else "not significant"
            ax.set_title(f"p={t['position']}, c={t['channel']}\n"
                          f"diff={t['diff']:.3f}, t={t['welch_t']:.2f}, "
                          f"p={t['p_value']:.2e}\n{sig_tag}", fontsize=9)
            ax.set_ylabel("raw embedding value")
        fig.suptitle(f"Module {g}: top {n} significant (position, channel) cells", fontsize=12)
        fig.tight_layout()
        fig.savefig(out_dir / f"module_{g}_boxplots.png", dpi=150)
        plt.close(fig)
        print(f"  saved {out_dir / f'module_{g}_boxplots.png'}")

    print(f"\nDone. Boxplots saved to {out_dir}/")


if __name__ == "__main__":
    main()
