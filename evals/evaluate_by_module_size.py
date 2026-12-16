#!/usr/bin/env python
"""Module-size-stratified evaluation of gene-pair co-expression predictions.

Answers four questions from an existing predictions.npz (no retraining):
  1. Does performance degrade with module size?         per-module AUROC/AUPRC vs size
  2. Is that explained by training coverage?           module members present in train chunks
  3. Is the TARGET itself separable for that module?   AUROC using true r as the score (ceiling).
     Smoothie modules come from one dataset; the target is the mean over 16 tracks, so a small
     module may simply not exist in the target. This separates "model fails" from "target lacks it".
  4. Is the prediction low-rank relative to the truth? eigen-spectrum of double-centered matrices

Scores are evaluated raw and double-centered (gene offsets removed), so a model that only
learned "this gene is generally high" gets no credit in the *_dc columns.

Usage:
  Reads evaluate_test_set.py output directly: predictions.npz (pred_r, true_r: N x N x 16, raw r)
  plus test_genes.csv from the same folder for gene order.

  python evaluate_by_module_size.py --predictions .../test_evaluation/predictions.npz --inspect
  python evaluate_by_module_size.py --predictions .../predictions.npz \
      --smoothie_csv /path/to/smoothie_modules.csv --out_dir results/module_size_eval
"""
import argparse
import json
import os
import sys

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

DEFAULT_MAPPING_GLOB = (
    "chunk_gene_mappings/chunk_{N}_gene_mapping.csv"
)
SIZE_BINS = [3, 6, 11, 26, 51, 101, np.inf]
SIZE_LABELS = ["3-5", "6-10", "11-25", "26-50", "51-100", ">100"]


# ----------------------------------------------------------------------------- loading
def inspect(path):
    d = np.load(path, allow_pickle=True)
    for k in d.files:
        a = d[k]
        print(f"{k:32s} shape={a.shape} dtype={a.dtype}")
        if a.dtype.kind in "USO" and a.size:
            print("    e.g.", list(a.ravel()[:5]))


def _find(d, cands, required=True):
    keys = {k.lower(): k for k in d.files}
    for c in cands:
        if c in keys:
            return keys[c]
    for c in cands:
        if len(c) > 2:
            for kl, k in keys.items():
                if c in kl:
                    return k
    if required:
        sys.exit(f"None of {cands} found in {d.files}. Run --inspect and pass the *_key args.")
    return None


def _track_mean(a, agg="mean"):
    a = np.asarray(a, dtype=np.float32)
    if a.ndim >= 2 and a.shape[-1] <= 64 and not (a.ndim == 2 and a.shape[0] == a.shape[1]):
        with np.errstate(all="ignore"), __import__("warnings").catch_warnings():
            __import__("warnings").simplefilter("ignore", RuntimeWarning)
            a = np.nanmax(a, axis=-1) if agg == "max" else np.nanmean(a, axis=-1)
    return a.astype(np.float64)


def load_gene_order(args):
    """Gene order for evaluate_test_set.py output: test_genes.csv (chunk, local_idx, name)
    next to predictions.npz. Placeholder names (chunk18_gene42) are resolved through the
    chunk_N_gene_mapping.csv files so they can be matched to Smoothie."""
    path = args.genes_csv or os.path.join(os.path.dirname(os.path.abspath(args.predictions)),
                                          "test_genes.csv")
    if not os.path.exists(path):
        return None
    meta = pd.read_csv(path)
    names = meta["name"].astype(str).values.copy()
    placeholder = pd.Series(names).str.fullmatch(r"chunk\d+_gene\d+").values
    if placeholder.any():
        print(f"  {placeholder.sum()} placeholder gene names -> resolving via mapping CSVs")
        for c in meta.loc[placeholder, "chunk"].unique():
            f = args.mapping_pattern.format(N=int(c))
            if not os.path.exists(f):
                sys.exit(f"Need {f} to resolve placeholder names for chunk {c}")
            mapping = pd.read_csv(f)["Gene"].astype(str).values
            rows = np.where(placeholder & (meta["chunk"].values == c))[0]
            names[rows] = mapping[meta["local_idx"].values[rows]]
    print(f"Gene order from {path} ({len(names)} genes)")
    return names


def load_predictions(args):
    d = np.load(args.predictions, allow_pickle=True)
    pk = args.pred_key or _find(d, ["pred_r", "pred", "preds", "predictions", "y_pred"])
    tk = args.true_key or _find(d, ["true_r", "true", "target", "targets", "y_true"])
    gk = args.genes_key or _find(d, ["genes", "gene_names", "gene_list", "names"], required=False)
    pred, true = d[pk], d[tk]
    print(f"Using pred='{pk}' {pred.shape}, true='{tk}' {true.shape}, genes='{gk}'")

    square = pred.ndim >= 2 and pred.shape[0] == pred.shape[1]
    if square:
        P, T = _track_mean(pred, args.agg), _track_mean(true, args.agg)
        if gk is not None:
            genes = np.asarray(d[gk]).astype(str)
        else:
            genes = load_gene_order(args)
            if genes is None:
                sys.exit("No gene names in npz and no test_genes.csv found; pass --genes_csv.")
        if len(genes) != P.shape[0]:
            sys.exit(f"{len(genes)} gene names but matrix is {P.shape[0]} x {P.shape[0]}")
    else:  # pair format: (P,) or (P, tracks) with row/col indices or gene names
        ik = args.i_key or _find(d, ["i", "idx_i", "pair_i", "gene_i", "rows", "gene_a"])
        jk = args.j_key or _find(d, ["j", "idx_j", "pair_j", "gene_j", "cols", "gene_b"])
        I, J = np.asarray(d[ik]), np.asarray(d[jk])
        p, t = _track_mean(pred, args.agg), _track_mean(true, args.agg)
        if I.dtype.kind in "USO":
            genes = np.array(sorted(set(I.astype(str)) | set(J.astype(str))))
            lut = {g: n for n, g in enumerate(genes)}
            I = np.array([lut[g] for g in I.astype(str)])
            J = np.array([lut[g] for g in J.astype(str)])
        else:
            if gk is None:
                sys.exit("Pair format with integer indices needs a gene-name array (--genes_key).")
            genes = np.asarray(d[gk]).astype(str)
            I, J = I.astype(int), J.astype(int)
        n = len(genes)
        P = np.full((n, n), np.nan)
        T = np.full((n, n), np.nan)
        P[I, J] = p
        P[J, I] = p
        T[I, J] = t
        T[J, I] = t

    if args.space == "z":
        P, T = np.tanh(P), np.tanh(T)
    # symmetrize (average both orientations where present)
    P = np.nanmean(np.stack([P, P.T]), axis=0)
    T = np.nanmean(np.stack([T, T.T]), axis=0)
    np.fill_diagonal(P, np.nan)
    np.fill_diagonal(T, np.nan)
    return genes, P, T


def load_modules(path, gene_col=None, label_col="community_label"):
    df = pd.read_csv(path)
    if gene_col is None:
        for c in ["gene", "Gene", "gene_name", "name", "node", "Unnamed: 0"]:
            if c in df.columns:
                gene_col = c
                break
        else:
            gene_col = df.select_dtypes("object").columns[0]
    print(f"Smoothie: gene column '{gene_col}', label column '{label_col}', {len(df)} genes, "
          f"{df[label_col].nunique()} modules")
    return dict(zip(df[gene_col].astype(str), df[label_col])), df[label_col].value_counts()


def load_train_genes(pattern, chunks):
    genes = set()
    for n in chunks:
        f = pattern.format(N=n)
        if not os.path.exists(f):
            print(f"  [warn] missing mapping file {f}")
            continue
        genes |= set(pd.read_csv(f)["Gene"].astype(str))
    return genes


def parse_chunks(s):
    out = []
    for part in s.split(","):
        if "-" in part:
            a, b = part.split("-")
            out += list(range(int(a), int(b) + 1))
        else:
            out.append(int(part))
    return out


# ----------------------------------------------------------------------------- metrics
def double_center(M):
    # Median, not mean: with a mean, a gene in one dominant block gets a large offset,
    # which pushes all its pairs down and makes unrelated small gene sets look separable.
    # The median is robust as long as no module covers half the test genes.
    with np.errstate(all="ignore"):
        r = np.nanmedian(M, axis=1)
        g = np.nanmedian(M)
    return M - r[:, None] - r[None, :] + g


def safe_auc(y, s):
    ok = np.isfinite(s)
    y, s = y[ok], s[ok]
    if y.sum() == 0 or y.sum() == len(y):
        return np.nan, np.nan
    return roc_auc_score(y, s), average_precision_score(y, s)


def spectrum(M):
    A = np.nan_to_num(M, nan=0.0)
    A = (A + A.T) / 2
    lam = np.linalg.eigvalsh(A)
    a = np.sort(np.abs(lam))[::-1]
    e = a ** 2
    pr = e.sum() ** 2 / (e ** 2).sum()  # participation ratio = effective rank
    return a / a[0], pr  # |lambda_k| / |lambda_1|: decay is not dominated by the biggest block


# ----------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--predictions", required=True)
    ap.add_argument("--inspect", action="store_true")
    ap.add_argument("--smoothie_csv")
    ap.add_argument("--gene_col")
    ap.add_argument("--label_col", default="community_label")
    ap.add_argument("--mapping_pattern", default=DEFAULT_MAPPING_GLOB)
    ap.add_argument("--train_chunks", default="0-16")
    ap.add_argument("--min_test_genes", type=int, default=3)
    ap.add_argument("--neg_pool", choices=["all", "assigned"], default="all",
                    help="negatives = all other test genes, or only those in some Smoothie module")
    ap.add_argument("--n_null", type=int, default=50, help="random sets per module size for the null")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--agg", choices=["mean", "max"], default="mean",
                    help="collapse the 16 tracks; 'mean' matches the target heatmap")
    ap.add_argument("--genes_csv", help="default: test_genes.csv next to predictions.npz")
    ap.add_argument("--space", choices=["r", "z"], default="r", help="space of stored values")
    ap.add_argument("--pred_key")
    ap.add_argument("--true_key")
    ap.add_argument("--genes_key")
    ap.add_argument("--i_key")
    ap.add_argument("--j_key")
    ap.add_argument("--out_dir", default="results/module_size_eval")
    args = ap.parse_args()

    if args.inspect:
        inspect(args.predictions)
        return
    if not args.smoothie_csv:
        sys.exit("--smoothie_csv is required")
    os.makedirs(args.out_dir, exist_ok=True)

    genes, P, T = load_predictions(args)
    n = len(genes)
    mod_of, total_sizes = load_modules(args.smoothie_csv, args.gene_col, args.label_col)
    train_genes = load_train_genes(args.mapping_pattern, parse_chunks(args.train_chunks))
    print(f"{n} test genes, {len(train_genes)} train genes")

    labels = np.array([mod_of.get(g, np.nan) for g in genes], dtype=object)
    assigned = np.array([not (isinstance(x, float) and np.isnan(x)) for x in labels])
    print(f"{assigned.sum()} test genes assigned to a Smoothie module")

    Pdc, Tdc = double_center(P), double_center(T)
    scores = {"pred": P, "pred_dc": Pdc, "true": T, "true_dc": Tdc}

    # train coverage per module
    train_count = {}
    for g in train_genes:
        m = mod_of.get(g)
        if m is not None:
            train_count[m] = train_count.get(m, 0) + 1

    rng = np.random.default_rng(args.seed)
    pool_idx = np.where(assigned)[0]

    def set_aucs(idx):
        inm = np.zeros(n, bool)
        inm[idx] = True
        neg_cols = np.where(~inm & (assigned if args.neg_pool == "assigned" else True))[0]
        iu = np.triu_indices(len(idx), 1)
        out = {}
        for name, S in scores.items():
            pos = S[np.ix_(idx, idx)][iu]
            neg = S[np.ix_(idx, neg_cols)].ravel()
            y = np.r_[np.ones(len(pos)), np.zeros(len(neg))]
            auc, ap_ = safe_auc(y, np.r_[pos, neg])
            out[f"auroc_{name}"] = auc
            out[f"auprc_lift_{name}"] = ap_ / y.mean() if np.isfinite(ap_) else np.nan
            out[f"within_mean_{name}"] = np.nanmean(pos)
        return out

    null_cache = {}

    def null_aucs(k):
        # size-matched random gene sets: what AUROC looks like with no module structure.
        # Needed because double-centering a matrix dominated by one big block inflates
        # AUROC_dc for any small set of non-block genes.
        if k not in null_cache:
            draws = [set_aucs(rng.choice(pool_idx, k, replace=False)) for _ in range(args.n_null)]
            null_cache[k] = {}
            for c in ("auroc_pred", "auroc_pred_dc", "auroc_true", "auroc_true_dc"):
                v = np.array([d[c] for d in draws], float)
                null_cache[k][c] = (float(np.nanmean(v)), float(np.nanstd(v)))
        return null_cache[k]

    rows = []
    for m in pd.unique(labels[assigned]):
        idx = np.where(labels == m)[0]
        k = len(idx)
        if k < args.min_test_genes:
            continue
        rec = dict(module=m, n_test=k, n_total=int(total_sizes.get(m, 0)),
                   n_train=int(train_count.get(m, 0)), n_pos_pairs=k * (k - 1) // 2)
        rec.update(set_aucs(idx))
        for c, (mu, sd) in null_aucs(k).items():
            rec[f"null_{c}"] = mu
            rec[f"excess_{c}"] = rec[c] - mu
            rec[f"z_{c}"] = (rec[c] - mu) / sd if sd > 0 else np.nan
        iu = np.triu_indices(k, 1)
        pw, tw = P[np.ix_(idx, idx)][iu], T[np.ix_(idx, idx)][iu]
        ok = np.isfinite(pw) & np.isfinite(tw)
        rec["within_pearson"] = np.corrcoef(pw[ok], tw[ok])[0, 1] if ok.sum() >= 6 else np.nan
        rec["within_std_ratio"] = np.nanstd(pw) / np.nanstd(tw) if ok.sum() >= 6 else np.nan
        rows.append(rec)

    df = pd.DataFrame(rows).sort_values("n_test", ascending=False)
    df["size_bin"] = pd.cut(df["n_test"], SIZE_BINS, right=False, labels=SIZE_LABELS)
    df.to_csv(os.path.join(args.out_dir, "per_module.csv"), index=False)

    agg_cols = ["excess_auroc_pred_dc", "z_auroc_pred_dc", "excess_auroc_true_dc", "z_auroc_true_dc", "auroc_pred_dc", "null_auroc_pred_dc",
                "auroc_true_dc", "auprc_lift_pred_dc", "auprc_lift_true_dc",
                "within_mean_true", "within_mean_pred", "within_pearson", "n_train"]
    by_bin = df.groupby("size_bin", observed=True).agg(
        n_modules=("module", "count"), **{c: (c, "median") for c in agg_cols})
    by_bin.to_csv(os.path.join(args.out_dir, "by_size_bin.csv"))

    # spectra
    fp, prp = spectrum(Pdc)
    ft, prt = spectrum(Tdc)
    ks = [1, 2, 3, 5, 10, 20, 50, 100]
    spec = pd.DataFrame({"k": ks, "pred_lam_k_over_lam_1": [fp[k - 1] for k in ks],
                         "true_lam_k_over_lam_1": [ft[k - 1] for k in ks]})
    spec.to_csv(os.path.join(args.out_dir, "spectrum.csv"), index=False)

    # correlations of the gap with size and coverage (Spearman)
    gap = df["excess_auroc_true_dc"] - df["excess_auroc_pred_dc"]
    summary = {
        "n_modules_evaluated": int(len(df)),
        "frac_modules_pred_dc_z_gt_2": float((df["z_auroc_pred_dc"] > 2).mean()),
        "frac_modules_true_dc_z_gt_2": float((df["z_auroc_true_dc"] > 2).mean()),
        "effective_rank_pred_dc": float(prp),
        "effective_rank_true_dc": float(prt),
        "spearman_excessPredDC_vs_ntest": float(df["excess_auroc_pred_dc"].corr(df["n_test"], "spearman")),
        "spearman_excessPredDC_vs_ntrain": float(df["excess_auroc_pred_dc"].corr(df["n_train"], "spearman")),
        "spearman_gap_vs_ntrain": float(gap.corr(df["n_train"], "spearman")),
        "note": "excess = AUROC - size-matched random-set null; gap = excess_true_dc - excess_pred_dc",
    }
    with open(os.path.join(args.out_dir, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2)

    plot(df, fp, ft, args.out_dir)
    pd.set_option("display.width", 200)
    print("\n== by size bin (medians) ==\n", by_bin.round(3).to_string())
    print("\n== spectrum |lambda_k|/|lambda_1| (double-centered) ==\n", spec.round(3).to_string(index=False))
    print("\n", json.dumps(summary, indent=2))


def plot(df, fp, ft, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(1, 3, figsize=(17, 5))
    sz = 10 + 120 * df["n_train"] / max(df["n_train"].max(), 1)
    ax[0].scatter(df["n_test"], df["excess_auroc_true_dc"], s=sz, c="0.7", label="true r (ceiling)")
    sc = ax[0].scatter(df["n_test"], df["excess_auroc_pred_dc"], s=sz, c=df["n_train"], cmap="viridis",
                       label="predicted r")
    ax[0].axhline(0, ls="--", c="k", lw=0.8)
    ax[0].set(xscale="log", xlabel="module members in test set",
              ylabel="AUROC − size-matched null (offsets removed)",
              title="Same-module separability vs module size")
    ax[0].legend()
    fig.colorbar(sc, ax=ax[0], label="members in train chunks")

    ax[1].scatter(df["n_train"] + 1, df["excess_auroc_true_dc"] - df["excess_auroc_pred_dc"], c="C3")
    ax[1].axhline(0, ls="--", c="k", lw=0.8)
    ax[1].set(xscale="log", xlabel="members in train chunks (+1)",
              ylabel="excess AUROC gap (true − pred)", title="Missed separability vs train coverage")

    k = np.arange(1, 101)
    ax[2].plot(k, ft[:100], label="true")
    ax[2].plot(k, fp[:100], label="predicted")
    ax[2].set(xscale="log", yscale="log", xlabel="eigencomponent k", ylabel="|λ_k| / |λ_1|",
              title="Rank of offset-removed matrices")
    ax[2].legend()
    fig.tight_layout()
    fig.savefig(os.path.join(out, "module_size_eval.png"), dpi=150)


if __name__ == "__main__":
    main()
