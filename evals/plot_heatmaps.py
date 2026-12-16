#!/usr/bin/env python3
"""
plot_heatmaps.py
True vs predicted co-expression heatmaps from saved predictions (any model, ensemble or calibrated).
Genes: all test genes in Smoothie modules with >= --min_module_test_genes test genes, grouped by module
(largest first) and ordered within each module by clustering of the TRUE matrix, so module blocks
appear on the diagonal. Lines mark module boundaries.

Top row: TRUE, then each run's prediction (same colour scale).
Bottom row: each run's prediction minus TRUE (blue = predicted too low, red = too high).

  python plot_heatmaps.py --smoothie_csv S.csv --out heatmaps.png \
      --runs baseline=models/pearson_loss_baseline/test_evaluation ens5=.../test_evaluation
"""
import argparse
import os
import warnings

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import leaves_list, linkage
from scipy.spatial.distance import squareform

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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--runs', nargs='+', required=True)
    ap.add_argument('--smoothie_csv', required=True)
    ap.add_argument('--mapping_pattern', default=MAPPING)
    ap.add_argument('--min_module_test_genes', type=int, default=5)
    ap.add_argument('--out', required=True)
    args = ap.parse_args()
    warnings.simplefilter('ignore', RuntimeWarning)

    runs = [r.split('=', 1) for r in args.runs]
    names = gene_names(runs[0][1], args.mapping_pattern)
    sm = pd.read_csv(args.smoothie_csv)
    gcol = next(c for c in ['name', 'gene', 'Gene'] if c in sm.columns)
    lab = np.array([dict(zip(sm[gcol].astype(str), sm['community_label'])).get(g, -1) for g in names])
    vc = pd.Series(lab[lab >= 0]).value_counts()
    mods = list(vc[vc >= args.min_module_test_genes].index)              # largest first

    d0 = np.load(os.path.join(runs[0][1], 'predictions.npz'))
    T = np.nanmean(d0['true_r'], -1)
    order, bounds = [], []
    for m in mods:
        idx = np.where(lab == m)[0]
        if len(idx) > 2:
            D = 1 - np.nan_to_num(T[np.ix_(idx, idx)], nan=0.0)
            D = np.clip((D + D.T) / 2, 0, None); np.fill_diagonal(D, 0)
            idx = idx[leaves_list(linkage(squareform(D, checks=False), 'average'))]
        order.extend(idx)
        bounds.append(len(order))
    order = np.array(order)
    Tm = T[np.ix_(order, order)]; np.fill_diagonal(Tm, np.nan)
    lim = float(np.nanpercentile(np.abs(Tm), 99.5))

    preds = []
    for name, path in runs:
        assert list(gene_names(path, args.mapping_pattern)) == list(names), f'{name}: different test genes/order'
        P = np.nanmean(np.load(os.path.join(path, 'predictions.npz'))['pred_r'], -1)[np.ix_(order, order)]
        np.fill_diagonal(P, np.nan)
        preds.append((name, P))
    dlim = float(np.nanpercentile(np.abs(preds[0][1] - Tm), 99))

    ncol = 1 + len(preds)
    fig, ax = plt.subplots(2, ncol, figsize=(4.2 * ncol, 8.6), squeeze=False)
    cmap = plt.get_cmap('RdBu_r').copy(); cmap.set_bad('lightgray')

    def show(a, M, title, v):
        im = a.imshow(M, cmap=cmap, vmin=-v, vmax=v, interpolation='nearest')
        for b in bounds[:-1]:
            a.axhline(b - 0.5, color='k', lw=0.3); a.axvline(b - 0.5, color='k', lw=0.3)
        a.set_title(title, fontsize=10); a.set_xticks([]); a.set_yticks([])
        return im

    im = show(ax[0, 0], Tm, f'TRUE ({len(order)} genes, {len(mods)} modules)', lim)
    ax[1, 0].axis('off')
    for j, (name, P) in enumerate(preds, start=1):
        iu = np.triu_indices(len(order), 1)
        ok = np.isfinite(P[iu]) & np.isfinite(Tm[iu])
        r = np.corrcoef(P[iu][ok], Tm[iu][ok])[0, 1]
        show(ax[0, j], P, f'{name}  (r = {r:.3f} on these genes)', lim)
        imd = show(ax[1, j], P - Tm, f'{name} minus TRUE', dlim)
    fig.colorbar(im, ax=ax[0, :].tolist(), fraction=0.015, label='mean r over tracks')
    fig.colorbar(imd, ax=ax[1, 1:].tolist(), fraction=0.015, label='predicted - true')
    fig.savefig(args.out, dpi=170, bbox_inches='tight')
    print(f'saved {args.out}')


if __name__ == '__main__':
    main()
