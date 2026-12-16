#!/usr/bin/env python3
"""
ensemble_eval.py
Average the test predictions of several runs (e.g. seeds of one configuration) and write a
test_evaluation folder in evaluate_test_set.py's format, so compare_runs.py reads it unchanged.

  python ensemble_eval.py --out results/ens/attn_base_3seeds/test_evaluation \
      --runs results/module_coexpr_attn/attn_base_s0/test_evaluation \
             results/module_coexpr_attn/attn_base_s1/test_evaluation \
             results/module_coexpr_sweep/attn_base_s2/test_evaluation

All runs must share the same test genes in the same order (checked). Predictions are averaged in
Fisher-Z space and transformed back to r. The validation score recorded is the mean of the members'.
"""
import argparse
import json
import os
import shutil

import numpy as np
import pandas as pd
from scipy.stats import spearmanr


def basic_metrics(pred, true):
    p, t = np.asarray(pred).ravel(), np.asarray(true).ravel()
    ok = np.isfinite(p) & np.isfinite(t)
    p, t = p[ok], t[ok]
    return {'pearson_r': float(np.corrcoef(p, t)[0, 1]), 'spearman_r': float(spearmanr(p, t).correlation),
            'mae': float(np.mean(np.abs(p - t))), 'rmse': float(np.sqrt(np.mean((p - t) ** 2))),
            'bias': float(np.mean(p - t)), 'n': int(len(p))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--runs', nargs='+', required=True, help='test_evaluation folders to average')
    ap.add_argument('--out', required=True)
    args = ap.parse_args()
    genes0 = pd.read_csv(os.path.join(args.runs[0], 'test_genes.csv'))
    zsum, true_r, vals = None, None, []
    for r in args.runs:
        g = pd.read_csv(os.path.join(r, 'test_genes.csv'))
        assert g['name'].tolist() == genes0['name'].tolist(), f'{r}: different test genes or order'
        d = np.load(os.path.join(r, 'predictions.npz'))
        z = np.arctanh(np.clip(d['pred_r'].astype(np.float64), -0.9999, 0.9999))
        zsum = z if zsum is None else zsum + z
        if true_r is None:
            true_r = d['true_r']
        s = json.load(open(os.path.join(r, 'summary.json')))
        vals.append(s.get('val_at_selected', {}).get('zs_pearson_r', np.nan))
    pred = np.tanh(zsum / len(args.runs)).astype(np.float32)
    os.makedirs(args.out, exist_ok=True)
    np.savez_compressed(os.path.join(args.out, 'predictions.npz'), pred_r=pred, true_r=true_r.astype(np.float32))
    shutil.copy(os.path.join(args.runs[0], 'test_genes.csv'), args.out)
    iu = np.triu_indices(len(genes0), 1)
    with np.errstate(all='ignore'):
        pa, ta = np.nanmean(pred, -1), np.nanmean(true_r, -1)
    summ = {'scatter_all_test_pairs': {'all_values': basic_metrics(pred[iu], true_r[iu]),
                                       'aggregated': basic_metrics(pa[iu], ta[iu])},
            'agg_method': 'mean', 'model': 'ensemble', 'members': args.runs,
            'val_at_selected': {'zs_pearson_r': float(np.nanmean(vals))},
            'note': 'val_r is the mean of the members, not the ensemble'}
    with open(os.path.join(args.out, 'summary.json'), 'w') as f:
        json.dump(summ, f, indent=2)
    print(f"ensemble of {len(args.runs)}: aggregated r = {summ['scatter_all_test_pairs']['aggregated']['pearson_r']:.4f}")


if __name__ == '__main__':
    main()
