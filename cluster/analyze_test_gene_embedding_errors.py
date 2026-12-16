#!/usr/bin/env python3
"""Join test-gene prediction errors to smoothie-module Borzoi features.

Inputs are the output directory from evaluate_test_set.py, raw chunk embeddings,
the smoothie labels CSV, and the significance directory used for the module
boxplots (top_positions/module_*_top_positions.csv).

Outputs:
  per_gene_embedding_error.csv
  module_error_summary.csv
  module_feature_error_associations.csv
  module_feature_vs_bias.png
"""
import argparse
from pathlib import Path

import h5py
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

EMBEDDING_KEY = "_orig_mod.transformer.7"


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--eval-dir", required=True,
                   help="Evaluation output containing predictions.npz, test_genes.csv, summary.json")
    p.add_argument("--chunk-dir", required=True,
                   help="Data directory containing chunk_gene_embeddings/")
    p.add_argument("--labels-csv", required=True,
                   help="Smoothie labels CSV with name and community_label columns")
    p.add_argument("--significance-dir", required=True,
                   help="Boxplot significance output containing top_positions/")
    p.add_argument("--out-dir", required=True)
    p.add_argument("--modules", default="7,9,47",
                   help="Comma-separated modules whose top features to analyze (default: 7,9,47)")
    p.add_argument("--top-k", type=int, default=3,
                   help="Top positions per module, matching the boxplot selection (default: 3)")
    p.add_argument("--bias-threshold", type=float, default=0.02,
                   help="Call bias under/over only beyond this absolute mean residual (default: 0.02)")
    p.add_argument("--min-pairs", type=int, default=100,
                   help="Minimum valid partner-by-experiment observations to summarize a gene")
    return p.parse_args()


def load_targets(sig_dir: Path, modules, top_k):
    targets = []
    for module in modules:
        path = sig_dir / "top_positions" / f"module_{module}_top_positions.csv"
        if not path.exists():
            raise FileNotFoundError(f"Missing {path}; use the same significance directory as the boxplots")
        top = pd.read_csv(path).head(top_k)
        for _, row in top.iterrows():
            pos = int(row["token_position"])
            channel = int(row["channel"])
            targets.append({
                "module": int(module), "position": pos, "channel": channel,
                "feature": f"m{module}_p{pos}_c{channel}",
            })
    if not targets:
        raise ValueError("No module feature positions were loaded")
    return targets


def per_gene_metrics(pred, true, meta, gene_to_module, method, min_pairs, bias_threshold):
    rows = []
    n = pred.shape[0]
    for i in range(n):
        p = pred[i].reshape(-1).astype(np.float64)
        t = true[i].reshape(-1).astype(np.float64)
        valid = np.isfinite(p) & np.isfinite(t)
        # predictions.npz is saved before evaluate_test_set.py masks the diagonal.
        # Exclude the gene paired with itself, matching the evaluation plots.
        n_experiments = pred.shape[2]
        valid[i * n_experiments:(i + 1) * n_experiments] = False
        p, t = p[valid], t[valid]
        err = p - t
        r = np.corrcoef(p, t)[0, 1] if len(p) >= 3 and np.std(p) > 0 and np.std(t) > 0 else np.nan
        bias = float(np.mean(err)) if len(err) else np.nan
        if len(p) >= min_pairs:
            if bias < -bias_threshold:
                bias_group = "underestimated"
            elif bias > bias_threshold:
                bias_group = "overestimated"
            else:
                bias_group = "near_unbiased"
        else:
            bias_group = "too_few_observations"
        name = str(meta.iloc[i]["name"])
        rows.append({
            "gene_idx": i, "name": name,
            "chunk": int(meta.iloc[i]["chunk"]),
            "local_idx": int(meta.iloc[i]["local_idx"]),
            "module": gene_to_module.get(name, np.nan),
            "n_partner_experiment_obs": int(len(p)),
            "per_gene_pearson_r": float(r),
            "mae": float(np.mean(np.abs(err))) if len(err) else np.nan,
            "rmse": float(np.sqrt(np.mean(err ** 2))) if len(err) else np.nan,
            "mean_signed_error_pred_minus_true": bias,
            "median_signed_error_pred_minus_true": float(np.median(err)) if len(err) else np.nan,
            "mean_true_r": float(np.mean(t)) if len(t) else np.nan,
            "mean_predicted_r": float(np.mean(p)) if len(p) else np.nan,
            "bias_group": bias_group,
        })
    return pd.DataFrame(rows)


def extract_features(meta, targets, chunk_dir):
    """Read only target channels for test genes, not their full 1536-channel embeddings."""
    result = meta[["name", "chunk", "local_idx"]].copy()
    channels = sorted({t["channel"] for t in targets})
    channel_row = {c: i for i, c in enumerate(channels)}
    for t in targets:
        result[t["feature"]] = np.nan

    emb_dir = Path(chunk_dir) / "chunk_gene_embeddings"
    for chunk in sorted(meta["chunk"].astype(int).unique()):
        rows = np.flatnonzero(meta["chunk"].astype(int).to_numpy() == chunk)
        path = emb_dir / f"chunk_{chunk}_borzoi_embeddings.h5"
        with h5py.File(path, "r") as f:
            ds = f[EMBEDDING_KEY]
            for row_idx in rows:
                local_idx = int(meta.iloc[row_idx]["local_idx"])
                # A few selected channels x all positions; far smaller than loading each full gene tensor.
                values = ds[local_idx, channels, :]
                for t in targets:
                    result.at[row_idx, t["feature"]] = float(values[channel_row[t["channel"]], t["position"]])
        print(f"Read selected embedding features for {len(rows)} test genes from chunk {chunk}.", flush=True)
    return result.drop(columns=["name", "chunk", "local_idx"])


def summarize_modules(df, targets):
    rows = []
    for module, group in df.dropna(subset=["module"]).groupby("module"):
        rows.append({
            "module": int(module), "n_test_genes": len(group),
            "median_per_gene_pearson_r": group["per_gene_pearson_r"].median(),
            "median_mae": group["mae"].median(),
            "median_signed_error": group["mean_signed_error_pred_minus_true"].median(),
            "n_underestimated": int((group["bias_group"] == "underestimated").sum()),
            "n_overestimated": int((group["bias_group"] == "overestimated").sum()),
            "n_near_unbiased": int((group["bias_group"] == "near_unbiased").sum()),
        })
    return pd.DataFrame(rows).sort_values("module") if rows else pd.DataFrame()


def feature_associations(df, targets):
    rows = []
    for t in targets:
        # Association is assessed within the feature's own module, as in the original boxplots.
        g = df[df["module"] == t["module"]][[t["feature"], "mean_signed_error_pred_minus_true",
                                                 "mae", "per_gene_pearson_r"]].dropna()
        row = {"module": t["module"], "position": t["position"], "channel": t["channel"],
               "feature": t["feature"], "n_module_test_genes": len(g)}
        for metric in ["mean_signed_error_pred_minus_true", "mae", "per_gene_pearson_r"]:
            if len(g) >= 4 and g[t["feature"]].nunique() > 1 and g[metric].nunique() > 1:
                rho, p = spearmanr(g[t["feature"]], g[metric])
                row[f"spearman_{metric}"] = float(rho)
                row[f"p_{metric}"] = float(p)
            else:
                row[f"spearman_{metric}"] = np.nan
                row[f"p_{metric}"] = np.nan
        rows.append(row)
    return pd.DataFrame(rows)


def plot_features(df, targets, out_path):
    n = len(targets)
    fig, axes = plt.subplots(n, 1, figsize=(6, max(3, 2.7 * n)), squeeze=False)
    for ax, t in zip(axes[:, 0], targets):
        g = df[df["module"] == t["module"]]
        ax.scatter(g[t["feature"]], g["mean_signed_error_pred_minus_true"], s=18, alpha=0.65)
        ax.axhline(0, color="black", linestyle="--", linewidth=1)
        ax.set_xlabel(f"Embedding value: {t['feature']}")
        ax.set_ylabel("Mean predicted − true r")
        ax.set_title(f"Module {t['module']} test genes (n={len(g)})")
        ax.grid(alpha=0.2)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def main():
    args = parse_args()
    eval_dir, out_dir = Path(args.eval_dir), Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    meta = pd.read_csv(eval_dir / "test_genes.csv")
    with np.load(eval_dir / "predictions.npz") as z:
        pred, true = z["pred_r"], z["true_r"]
    if pred.shape != true.shape or pred.shape[0] != len(meta):
        raise ValueError(f"Prediction/truth/meta shapes disagree: {pred.shape}, {true.shape}, {len(meta)}")

    import json
    with open(eval_dir / "summary.json") as f:
        eval_summary = json.load(f)
    method = eval_summary.get("agg_method", "max")
    # For the gene-level table, match the evaluation figure's per-gene calculation:
    # all partner-by-experiment observations, rather than first collapsing experiments.
    labels = pd.read_csv(args.labels_csv)
    gene_to_module = dict(zip(labels["name"].astype(str), labels["community_label"].astype(int)))
    genes = per_gene_metrics(pred, true, meta, gene_to_module, method, args.min_pairs, args.bias_threshold)
    modules = [int(x) for x in args.modules.split(",") if x.strip()]
    targets = load_targets(Path(args.significance_dir), modules, args.top_k)
    features = extract_features(meta, targets, args.chunk_dir)
    df = pd.concat([genes, features], axis=1)

    df.sort_values(["bias_group", "per_gene_pearson_r"], ascending=[True, False]).to_csv(
        out_dir / "per_gene_embedding_error.csv", index=False)
    summarize_modules(df, targets).to_csv(out_dir / "module_error_summary.csv", index=False)
    feature_associations(df, targets).to_csv(out_dir / "module_feature_error_associations.csv", index=False)
    plot_features(df, targets, out_dir / "module_feature_vs_bias.png")
    print(f"Evaluation aggregation: {method}; genes: {len(df)}")
    print(f"Wrote combined gene table and module summaries to {out_dir}")
    print("Interpret mean_signed_error_pred_minus_true: negative=underestimated, positive=overestimated.")
    print(f"Bias categories use ±{args.bias_threshold:.3f}; inspect continuous metrics too.")


if __name__ == "__main__":
    main()
