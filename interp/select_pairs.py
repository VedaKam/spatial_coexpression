#!/usr/bin/env python3
"""
select_pairs.py  (CPU, numpy only)
Systematically picks gene pairs to explain from the final ensemble's test predictions:
  hit        strong true pair in the same Smoothie module, predicted strongly
  false_pos  predicted strongly, truly ~uncorrelated
  miss       strong true pair the model misses (preferably within a small module)
  control    truly and predictedly ~uncorrelated
Each category uses distinct genes. Writes interp/pairs.csv.

  python interp/select_pairs.py            (run from ~/thesis_interp)
"""
import argparse, glob, os
import numpy as np
import pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument('--root', default='.')
ap.add_argument('--pred', default='results/ens_nosa_5seeds/test_evaluation/predictions.npz')
ap.add_argument('--genes', default='models/nosa_s0/test_evaluation/test_genes.csv')
ap.add_argument('--smoothie', default=None, help='default: the CSV in data/')
ap.add_argument('--n_hit', type=int, default=4)
ap.add_argument('--n_fp', type=int, default=3)
ap.add_argument('--n_miss', type=int, default=3)
ap.add_argument('--small_max', type=int, default=15, help='a small module has <= this many test genes')
ap.add_argument('--out', default='interp/pairs.csv')
args = ap.parse_args()
os.chdir(args.root)

d = np.load(args.pred)
P = np.nanmean(d['pred_r'], -1); T = np.nanmean(d['true_r'], -1)
n = len(P)
names = pd.read_csv(args.genes)['name'].astype(str).values
assert len(names) == n, f'{len(names)} gene names vs {n} predictions'
sm_path = args.smoothie or sorted(glob.glob('data/*.csv'))[0]
sm = pd.read_csv(sm_path)
gcol = next(c for c in ('name', 'gene', 'Gene') if c in sm.columns)
lab = np.array([dict(zip(sm[gcol].astype(str), sm['community_label'])).get(g, -1) for g in names])
size = pd.Series(lab[lab >= 0]).value_counts()
msize = np.array([size.get(l, 0) if l >= 0 else 0 for l in lab])

iu = np.triu_indices(n, 1)
p, t = P[iu], T[iu]
ok = np.isfinite(p) & np.isfinite(t)
I, J, p, t = iu[0][ok], iu[1][ok], p[ok], t[ok]
same = (lab[I] == lab[J]) & (lab[I] >= 0)
strong = np.quantile(t, 0.999)                       # top 0.1% of true pairs
print(f'{n} test genes, {len(t):,} pairs; strong-pair threshold (top 0.1% true r) = {strong:.3f}')


def take(order, k, cat, used):
    rows = []
    for o in order:
        a, b = I[o], J[o]
        if a in used or b in used:
            continue
        used.update([a, b])
        rows.append({'category': cat, 'idx_a': int(a), 'idx_b': int(b), 'gene_a': names[a], 'gene_b': names[b],
                     'module_a': int(lab[a]), 'module_b': int(lab[b]), 'module_size_a': int(msize[a]),
                     'module_size_b': int(msize[b]), 'pred_r': float(p[o]), 'true_r': float(t[o])})
        if len(rows) == k:
            break
    if len(rows) < k:
        print(f'  note: only {len(rows)} of {k} {cat} pairs found')
    return rows


used, rows = set(), []
c = np.where(same & (t >= strong))[0]
rows += take(c[np.argsort(-p[c])], args.n_hit, 'hit', used)
c = np.where(t < 0.05)[0]
rows += take(c[np.argsort(-p[c])], args.n_fp, 'false_pos', used)
small = same & (msize[I] <= args.small_max)
c = np.where(small & (t >= strong))[0]
if len(c) < args.n_miss:
    print('  note: too few strong small-module pairs; misses taken from all strong pairs')
    c = np.where(t >= strong)[0]
miss = take(c[np.argsort(-(t[c] - p[c]))], args.n_miss, 'miss', used)
if len(miss) < args.n_miss:
    c = np.where(t >= strong)[0]
    miss += take(c[np.argsort(-(t[c] - p[c]))], args.n_miss - len(miss), 'miss', used)
rows += miss
c = np.where((np.abs(t) < 0.02) & (np.abs(p) < 0.02))[0]
rows += take(np.random.default_rng(0).permutation(c), 1, 'control', used)

out = pd.DataFrame(rows)
os.makedirs(os.path.dirname(args.out) or '.', exist_ok=True)
out.to_csv(args.out, index=False)
pd.set_option('display.width', 200)
print(out[['category', 'gene_a', 'gene_b', 'module_a', 'module_b', 'module_size_a', 'pred_r', 'true_r']].round(3).to_string(index=False))
print('saved', args.out)
