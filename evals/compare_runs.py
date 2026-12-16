#!/usr/bin/env python
"""Compare test_evaluation dirs on the metrics used in the diagnosis.

  aggregated r      : summary.json (what evaluate_test_set.py reports)
  same-module AUROC : rank Smoothie same-module pairs above others by mean predicted r,
                      raw and with median gene offsets removed (_dc = pair-specific signal)
  AUPRC lift        : precision on those pairs relative to chance
  top10             : per gene, fraction of its 10 highest-predicted partners that are among its
                      10 truly most-correlated partners (label-free; chance = 10 / (n_genes - 1))
  val_r             : validation (chunk 17 x 17) Pearson r at the selected checkpoint, if the run
                      recorded it. Use THIS column to decide which changes to keep, not the test columns.

Usage:
  python compare_runs.py --smoothie_csv S.csv \
      --runs baseline=models/pearson_loss_baseline/test_evaluation crop512=models/crop512/test_evaluation
"""
import argparse
import json
import os
import warnings

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

MAPPING = "chunk_gene_mappings/chunk_{N}_gene_mapping.csv"


def gene_names(eval_dir, mapping):
    meta = pd.read_csv(os.path.join(eval_dir, "test_genes.csv"))
    names = meta["name"].astype(str).values.copy()
    ph = pd.Series(names).str.fullmatch(r"chunk\d+_gene\d+").values
    for c in meta.loc[ph, "chunk"].unique():
        m = pd.read_csv(mapping.format(N=int(c)))["Gene"].astype(str).values
        rows = np.where(ph & (meta["chunk"].values == c))[0]
        names[rows] = m[meta["local_idx"].values[rows]]
    return names


def topk_prec(S, T, k=10):
    S = np.where(np.isfinite(S), S, -np.inf)
    T = np.where(np.isfinite(T), T, -np.inf)
    np.fill_diagonal(S, -np.inf)
    np.fill_diagonal(T, -np.inf)
    a = np.argpartition(-S, k, axis=1)[:, :k]
    b = np.argpartition(-T, k, axis=1)[:, :k]
    return float(np.mean([len(np.intersect1d(x, y)) / k for x, y in zip(a, b)]))


def median_dc(S):
    S = S.copy()
    np.fill_diagonal(S, np.nan)
    r = np.nanmedian(S, axis=1)
    return S - r[:, None] - r[None, :] + np.nanmedian(S)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True, help="name=path/to/test_evaluation")
    ap.add_argument("--smoothie_csv", required=True)
    ap.add_argument("--min_module_size", type=int, default=5)
    ap.add_argument("--mapping_pattern", default=MAPPING)
    args = ap.parse_args()
    warnings.simplefilter("ignore", RuntimeWarning)   # NaN diagonal

    sm = pd.read_csv(args.smoothie_csv)
    gcol = next(c for c in ["name", "gene", "Gene"] if c in sm.columns)
    sizes = sm["community_label"].value_counts()
    keep = set(sizes[sizes >= args.min_module_size].index)
    lab_of = {g: (m if m in keep else -1) for g, m in zip(sm[gcol].astype(str), sm["community_label"])}

    rows, truth_done = [], False
    for spec in args.runs:
        name, path = spec.split("=", 1)
        summ = json.load(open(os.path.join(path, "summary.json")))
        agg = summ["scatter_all_test_pairs"]["aggregated"]
        allv = summ["scatter_all_test_pairs"]["all_values"]
        d = np.load(os.path.join(path, "predictions.npz"))
        with np.errstate(all="ignore"):
            P = np.nanmean(d["pred_r"].astype(np.float32), axis=-1)
            T = np.nanmean(d["true_r"].astype(np.float32), axis=-1)
        lab = np.array([lab_of.get(g, -1) for g in gene_names(path, args.mapping_pattern)])
        iu = np.triu_indices(len(lab), 1)
        y = (lab[iu[0]] == lab[iu[1]]) & (lab[iu[0]] >= 0)
        val_r = summ.get("val_at_selected", {}).get("zs_pearson_r",            # newer runs
                summ.get("val_pearson_r", np.nan))                              # earlier runs selected on Pearson
        targets = [(name, P, agg, allv)] + ([] if truth_done else [("TRUE (ceiling)", T, None, None)])
        truth_done = True
        for nm, S, ag, al in targets:
            rec = {"run": nm,
                   "val_r": (val_r if val_r is not None else np.nan) if ag else np.nan,
                   "agg_r": ag["pearson_r"] if ag else np.nan,
                   "agg_mae": ag["mae"] if ag else np.nan,
                   "all_values_r": al["pearson_r"] if al else np.nan}
            for tag, M in [("", S), ("_dc", median_dc(S))]:
                s = M[iu]
                ok = np.isfinite(s)
                rec[f"module_auroc{tag}"] = roc_auc_score(y[ok], s[ok])
                rec[f"module_auprc_lift{tag}"] = average_precision_score(y[ok], s[ok]) / y[ok].mean()
            rec["top10"] = topk_prec(S, T) if ag else np.nan
            rows.append(rec)

    df = pd.DataFrame(rows)
    pd.set_option("display.width", 200)
    print(df.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
