"""
Borzoi Gene Embedding Feature Exploration

"""

import argparse
from pathlib import Path
 
import h5py
import numpy as np
import pandas as pd
 
N_TOKENS = 4096
N_DIMS = 1536
 
 
# --------------------------------------------------------------------------
# Streaming mean/variance (Welford's algorithm), vectorized over the full
# (4096, 1536) feature grid so we never need to hold more than a handful of
# genes' embeddings in memory at once regardless of dataset size.
# --------------------------------------------------------------------------
class WelfordAccumulator:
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
 
 
# --------------------------------------------------------------------------
# Embedding loaders -- swap / edit this section to match your actual layout
# --------------------------------------------------------------------------
class EmbeddingStore:
    def get(self, gene_name):
        raise NotImplementedError
 
    def close(self):
        pass
 
 
class PerGeneH5Store(EmbeddingStore):
    """Directory of one {gene_name}.h5 file per gene."""
 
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
    """Single .h5 file, one top-level dataset per gene name."""
 
    def __init__(self, h5_path):
        self._f = h5py.File(h5_path, "r")
 
    def get(self, gene_name):
        if gene_name not in self._f:
            return None
        return np.asarray(self._f[gene_name][:], dtype=np.float32)
 
    def close(self):
        self._f.close()
 
 
class ChunkedH5Store(EmbeddingStore):
    """Matches the actual PSC layout under bio260067p/shared/data_chunks:
 
      <embeddings_dir>/chunk_gene_embeddings/chunk_<N>_borzoi_embeddings.h5
          single dataset keyed '_orig_mod.transformer.7', shape
          (n_genes_in_chunk, 1536, 4096) -- i.e. (gene_index, channel,
          position). Note this is the TRANSPOSE of this script's
          (N_TOKENS, N_DIMS) = (4096, 1536) convention, so each gene's
          slice is transposed on load.
 
      <embeddings_dir>/chunk_gene_mappings/chunk_<N>_gene_mapping.csv
          single column 'Gene' -- row i is the gene name for row i of
          that chunk's embeddings array.
    """
 
    DATASET_KEY = "_orig_mod.transformer.7"
 
    def __init__(self, embeddings_dir):
        base = Path(embeddings_dir)
        self.emb_dir = base / "chunk_gene_embeddings"
        self.map_dir = base / "chunk_gene_mappings"
        emb_paths = sorted(self.emb_dir.glob("chunk_*_borzoi_embeddings.h5"))
        if not emb_paths:
            raise FileNotFoundError(
                f"No chunk_*_borzoi_embeddings.h5 files under {self.emb_dir}"
            )
        # chunk_<N>_borzoi_embeddings.h5 -> "<N>"
        self._chunk_ids = [p.name.split("_")[1] for p in emb_paths]
        self._index = None  # gene_name -> (chunk_id, row_idx), built lazily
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
 
 
# --------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--labels-csv", required=True)
    parser.add_argument("--embeddings-dir", required=True)
    parser.add_argument(
        "--embedding-format",
        choices=["per_gene", "consolidated", "chunked"],
        default="chunked",
    )
    parser.add_argument("--out-dir", default="results")
    parser.add_argument(
        "--min-group-size",
        type=int,
        default=10,
        help="Skip community_label groups with fewer genes than this "
        "(most of the 14.5k groups in DataS4 are singletons)",
    )
    parser.add_argument(
        "--max-groups",
        type=int,
        default=None,
        help="Only analyze the N largest groups (after --min-group-size filter)",
    )
    parser.add_argument(
        "--max-genes-per-group",
        type=int,
        default=None,
        help="Cap genes sampled per group -- use for a fast Colab dev pass",
    )
    args = parser.parse_args()
 
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
 
    # ---- Load + filter labels ----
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
 
    # ---- Set up accumulators ----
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
        print(
            f"Warning: {len(missing)} genes had no embedding found "
            f"(e.g. {missing[:5]})"
        )
    print(f"Global accumulator saw {global_acc.n} genes total")
 
    # ---- Global feature stats ----
    global_mean = global_acc.mean.astype(np.float32)
    global_var = global_acc.variance.astype(np.float32)
    np.save(out_dir / "global_feature_mean.npy", global_mean)
    np.save(out_dir / "global_feature_var.npy", global_var)
 
    # Most variable individual (token, channel) positions across all genes
    flat_var = global_var.reshape(-1)
    top_idx = np.argsort(flat_var)[::-1][:50]
    top_tok, top_dim = np.unravel_index(top_idx, global_var.shape)
    pd.DataFrame(
        {"token_idx": top_tok, "channel_idx": top_dim, "variance": flat_var[top_idx]}
    ).to_csv(out_dir / "top50_most_variable_features_global.csv", index=False)
 
    # Channel-level summary: average variance per channel across all 4096 tokens
    channel_mean_var = global_var.mean(axis=0)
    pd.DataFrame(
        {
            "channel_idx": np.arange(N_DIMS),
            "mean_variance_across_tokens": channel_mean_var,
        }
    ).sort_values("mean_variance_across_tokens", ascending=False).to_csv(
        out_dir / "channel_ranked_by_variance.csv", index=False
    )
 
    # ---- Per-module stats + comparison to global ----
    rows = []
    for g, acc in group_accs.items():
        if acc.n < 2:
            continue
        group_mean = acc.mean.astype(np.float32)
        group_var = acc.variance.astype(np.float32)
 
        # ratio < 1 at a feature => genes in this module agree with each
        # other there more than the gene population overall does -- a
        # candidate module-discriminative feature.
        var_ratio = group_var / (global_var + 1e-8)
        mean_shift = np.abs(group_mean - global_mean)
 
        rows.append(
            {
                "community_label": g,
                "n_genes": acc.n,
                "mean_var_ratio_to_global": float(np.nanmean(var_ratio)),
                "frac_features_var_ratio_below_0.5": float(
                    np.nanmean(var_ratio < 0.5)
                ),
                "mean_abs_mean_shift": float(mean_shift.mean()),
                "max_abs_mean_shift": float(mean_shift.max()),
            }
        )
        np.save(out_dir / f"group_{g}_mean.npy", group_mean)
        np.save(out_dir / f"group_{g}_var.npy", group_var)
 
    summary = pd.DataFrame(rows).sort_values("mean_var_ratio_to_global")
    summary.to_csv(out_dir / "group_vs_global_summary.csv", index=False)
 
    print("\nModules with lowest within-module/global variance ratio "
          "(strongest candidate signal):")
    print(summary.head(10).to_string(index=False))
    print(f"\nSaved global stats + {len(rows)} module stats to {out_dir}/")
 
 
if __name__ == "__main__":
    main()
 