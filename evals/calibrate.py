#!/usr/bin/env python3
"""
calibrate.py
Fix compressed prediction magnitudes with a monotone (isotonic) map from predicted r to true r,
fitted ONLY on validation pairs (chunk 17 x 17) and applied unchanged to the test predictions.
The map is monotone per track, so rankings barely move (small shifts come from ties and from
averaging the 16 calibrated tracks); it mainly changes magnitudes (MAE, bias, heatmap contrast). Output folder has evaluate_test_set.py's format.

  python calibrate.py --val_npz <val predictions.npz with pred_r,true_r> \
      --test_dir <run>/test_evaluation --out <out>/test_evaluation
"""
import argparse
import json
import os
import shutil
import warnings

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.isotonic import IsotonicRegression


def basic_metrics(pred, true):
    p, t = np.asarray(pred).ravel(), np.asarray(true).ravel()
    ok = np.isfinite(p) & np.isfinite(t)
    p, t = p[ok], t[ok]
    return {'pearson_r': float(np.corrcoef(p, t)[0, 1]), 'spearman_r': float(spearmanr(p, t).correlation),
            'mae': float(np.mean(np.abs(p - t))), 'rmse': float(np.sqrt(np.mean((p - t) ** 2))),
            'bias': float(np.mean(p - t)), 'n': int(len(p))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--val_npz', required=True)
    ap.add_argument('--test_dir', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--max_fit_points', type=int, default=3_000_000)
    ap.add_argument('--seed', type=int, default=0)
    args = ap.parse_args()
    warnings.simplefilter('ignore', RuntimeWarning)

    v = np.load(args.val_npz)
    n = v['pred_r'].shape[0]
    iu = np.triu_indices(n, 1)
    x, y = v['pred_r'][iu].ravel(), v['true_r'][iu].ravel()
    ok = np.isfinite(x) & np.isfinite(y)
    x, y = x[ok], y[ok]
    if len(x) > args.max_fit_points:
        sel = np.random.default_rng(args.seed).choice(len(x), args.max_fit_points, replace=False)
        x, y = x[sel], y[sel]
    iso = IsotonicRegression(out_of_bounds='clip').fit(x, y)

    d = np.load(os.path.join(args.test_dir, 'predictions.npz'))
    pred, true = d['pred_r'], d['true_r']
    cal = pred.copy()
    m = np.isfinite(pred)
    cal[m] = iso.predict(pred[m].ravel()).astype(np.float32)

    os.makedirs(args.out, exist_ok=True)
    np.savez_compressed(os.path.join(args.out, 'predictions.npz'), pred_r=cal.astype(np.float32), true_r=true)
    shutil.copy(os.path.join(args.test_dir, 'test_genes.csv'), args.out)
    nt = pred.shape[0]
    it = np.triu_indices(nt, 1)
    pa, ta = np.nanmean(cal, -1), np.nanmean(true, -1)
    summ = {'scatter_all_test_pairs': {'all_values': basic_metrics(cal[it], true[it]),
                                       'aggregated': basic_metrics(pa[it], ta[it])},
            'agg_method': 'mean', 'model': 'calibrated', 'source': args.test_dir, 'fit_on': args.val_npz,
            'before': basic_metrics(np.nanmean(pred, -1)[it], ta[it])}
    src = json.load(open(os.path.join(args.test_dir, 'summary.json')))
    for k in ('val_at_selected', 'val_pearson_r'):
        if k in src:
            summ[k] = src[k]
    with open(os.path.join(args.out, 'summary.json'), 'w') as f:
        json.dump(summ, f, indent=2)
    b, a = summ['before'], summ['scatter_all_test_pairs']['aggregated']
    print(f"calibrated {args.test_dir}: MAE {b['mae']:.4f} -> {a['mae']:.4f} | bias {b['bias']:+.4f} -> {a['bias']:+.4f} "
          f"| Pearson {b['pearson_r']:.4f} -> {a['pearson_r']:.4f} (rankings ~unchanged by design)")


if __name__ == '__main__':
    main()
