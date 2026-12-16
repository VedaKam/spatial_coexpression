#!/usr/bin/env python3
"""
central_window_analysis.py  (CPU, numpy only, no training)
How much co-expression signal sits in the raw Borzoi features of the gene-centre windows that the
final model relies on, and which channels carry it?

1. Raw-feature similarity vs true co-expression, all test pairs. Each gene is represented by the Borzoi
   features (channels z-scored across genes) of a window set; pair score = cosine similarity. Compared with the
   final model's predictions:
     centre      window just after the centre (0 to +2 kb; the model's top window)
     centre_8kb  first 4 windows after the centre (0 to +8 kb)
     central_10  central 10% of windows (~+-26 kb)
     distal      windows > 100 kb from the centre
     all         all 256 windows averaged
   Scores: Pearson and Spearman with true aggregated r, top-10 partner precision (chance 10/(n-1)).
2. Channel ranking: for each channel c of the centre window, Pearson r over all pairs between z_ic * z_jc and
   the true r_ij (computed exactly with matrix algebra, no pair loop) + module separation (ANOVA F across
   Smoothie modules with >= 5 test genes).
3. The channels flagged by explain_pair.py (e.g. 293, 682): ribosomal (Rpl*/Rps*) vs other genes, effect size.
Writes interp/central_window/summary.json, channels.csv, central_window.png.

  python3 embeddings/central_window_analysis.py          (from ~/thesis_interp)
"""
import argparse, glob, json, os
import numpy as np
import pandas as pd
from scipy.stats import spearmanr, f_oneway

ap = argparse.ArgumentParser()
ap.add_argument('--root', default='.')
ap.add_argument('--pred', default='results/ens_nosa_5seeds/test_evaluation/predictions.npz')
ap.add_argument('--genes', default='models/nosa_s0/test_evaluation/test_genes.csv')
ap.add_argument('--chunks', default='18,19,20')
ap.add_argument('--windows', type=int, default=256)
ap.add_argument('--flag_channels', default='293,682')
ap.add_argument('--out_dir', default='interp/central_window')
args = ap.parse_args()
os.chdir(args.root)
os.makedirs(args.out_dir, exist_ok=True)
P = args.windows

names = pd.read_csv(args.genes)['name'].astype(str).values
feats = [np.load(f'features/chunk_{c}_P{P}.npy', mmap_mode='r') for c in args.chunks.split(',')]
n = sum(len(f) for f in feats)
assert n == len(names), f'{n} feature rows vs {len(names)} genes'
d = np.load(args.pred)
T = np.nanmean(d['true_r'], -1).astype(np.float64); np.fill_diagonal(T, np.nan)
M = np.nanmean(d['pred_r'], -1).astype(np.float64); np.fill_diagonal(M, np.nan)
del d
iu = np.triu_indices(n, 1)
t = T[iu]; ok = np.isfinite(t)
kb = (np.arange(P) - (P - 1) / 2) * (524.288 / P)
c0 = P // 2                                            # first window after the centre (0 to +2 kb at P = 256)
sets = {'centre': [c0], 'centre_8kb': list(range(c0, c0 + max(1, P // 64))),
        'central_10': list(range(int(P * .45), int(P * .55))),
        'distal': list(np.where(np.abs(kb) > 100)[0]), 'all': list(range(P))}


def window_mean(idx):
    out = []
    for f in feats:
        for s in range(0, len(f), 200):
            out.append(np.asarray(f[s:s + 200][:, idx], np.float32).mean(1))
    return np.concatenate(out).astype(np.float64)


def zscore(X):
    return (X - X.mean(0)) / (X.std(0) + 1e-8)


def topk(S, R, k=10):
    S = np.where(np.isfinite(S), S, -np.inf); R = np.where(np.isfinite(R), R, -np.inf)
    a = np.argpartition(-S, k, 1)[:, :k]; b = np.argpartition(-R, k, 1)[:, :k]
    return float(np.mean([len(np.intersect1d(x, y)) / k for x, y in zip(a, b)]))


def score(S):
    s = S[iu]; m = ok & np.isfinite(s)
    return {'pearson': float(np.corrcoef(s[m], t[m])[0, 1]), 'spearman': float(spearmanr(s[m], t[m]).correlation),
            'top10': topk(S, T)}


res = {'n_genes': int(n), 'n_pairs': int(ok.sum()), 'chance_top10': 10 / (n - 1),
       'centre_window_kb': [float(kb[c0] - 524.288 / P / 2), float(kb[c0] + 524.288 / P / 2)], 'similarity': {}}
res['similarity']['final_model'] = score(M)
Zc = None
for name, idx in sets.items():
    Z = zscore(window_mean(idx))
    U = Z / np.linalg.norm(Z, axis=1, keepdims=True)
    S = U @ U.T; np.fill_diagonal(S, np.nan)
    res['similarity'][name] = score(S)
    res['similarity'][name]['corr_with_model_predictions'] = float(np.corrcoef(S[iu][ok], M[iu][ok])[0, 1])
    if name == 'centre':
        Zc = Z
    print(f"{name:11s} windows {len(idx):3d}: r {res['similarity'][name]['pearson']:+.3f} "
          f"rho {res['similarity'][name]['spearman']:+.3f} top10 {res['similarity'][name]['top10']:.3f}", flush=True)
fm = res['similarity']['final_model']
print(f"final model          : r {fm['pearson']:+.3f} rho {fm['spearman']:+.3f} top10 {fm['top10']:.3f} "
      f"(chance top10 {res['chance_top10']:.4f})")

# ---- per-channel pair correlation, exact: x_ij = z_ic z_jc over i<j vs t_ij
Tz = np.where(np.isfinite(T), T, 0.0)
npair = n * (n - 1) / 2
tm = t[ok].mean(); tv = t[ok].var()
S1 = Zc.sum(0); S2 = (Zc ** 2).sum(0); S4 = (Zc ** 4).sum(0)
mean_x = (S1 ** 2 - S2) / 2 / npair
mean_x2 = (S2 ** 2 - S4) / 2 / npair
var_x = mean_x2 - mean_x ** 2
TZ = Tz @ Zc
sum_xt = (Zc * TZ).sum(0) / 2                         # sum_{i<j} z_i z_j t_ij  (diagonal of T is 0)
cov = sum_xt / npair - mean_x * tm
ch_r = cov / np.sqrt(var_x * tv)
sm = pd.read_csv(sorted(glob.glob('data/*.csv'))[0])
gcol = next(c for c in ('name', 'gene', 'Gene') if c in sm.columns)
lab = np.array([dict(zip(sm[gcol].astype(str), sm['community_label'])).get(g, -1) for g in names])
vc = pd.Series(lab[lab >= 0]).value_counts(); mods = list(vc[vc >= 5].index)
F = np.array([f_oneway(*[Zc[lab == m, c] for m in mods]).statistic for c in range(Zc.shape[1])])
tab = pd.DataFrame({'channel': np.arange(Zc.shape[1]), 'pair_r_with_true': ch_r, 'module_F': F})
tab['rank_pair_r'] = tab['pair_r_with_true'].rank(ascending=False).astype(int)
tab['rank_module_F'] = tab['module_F'].rank(ascending=False).astype(int)
tab.sort_values('pair_r_with_true', ascending=False).to_csv(os.path.join(args.out_dir, 'channels.csv'), index=False)
res['top_channels_pair_r'] = tab.nlargest(10, 'pair_r_with_true')[['channel', 'pair_r_with_true', 'module_F']].round(4).to_dict('records')
res['top_channels_module_F'] = tab.nlargest(10, 'module_F')[['channel', 'module_F', 'pair_r_with_true']].round(4).to_dict('records')
print('\ntop centre-window channels by pair correlation with true co-expression:')
print(tab.nlargest(10, 'pair_r_with_true').round(4).to_string(index=False))

# ---- flagged channels: ribosomal vs other
ribo = np.array([g.startswith(('Rpl', 'Rps')) and not g.startswith(('Rpl-', 'Rps6k')) for g in names])
res['flagged_channels'] = {}
for c in [int(x) for x in args.flag_channels.split(',') if x]:
    a, b = Zc[ribo, c], Zc[~ribo, c]
    dz = (a.mean() - b.mean()) / np.sqrt((a.var() + b.var()) / 2)
    res['flagged_channels'][c] = {'ribosomal_genes': int(ribo.sum()), 'mean_z_ribosomal': float(a.mean()),
                                  'mean_z_other': float(b.mean()), 'cohens_d': float(dz),
                                  'pair_r_with_true': float(ch_r[c]), 'rank_pair_r': int(tab.loc[c, 'rank_pair_r']),
                                  'module_F_rank': int(tab.loc[c, 'rank_module_F'])}
    print(f'channel {c}: ribosomal ({ribo.sum()} genes) mean z {a.mean():+.2f} vs other {b.mean():+.2f} '
          f"(d = {dz:+.2f}); pair-r rank {int(tab.loc[c, 'rank_pair_r'])}, module-F rank {int(tab.loc[c, 'rank_module_F'])}")
json.dump(res, open(os.path.join(args.out_dir, 'summary.json'), 'w'), indent=2)

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
order = ['final_model', 'centre', 'centre_8kb', 'central_10', 'all', 'distal']
lbl = {'final_model': 'final model', 'centre': 'centre window\n(0 to +2 kb)', 'centre_8kb': '0 to +8 kb',
       'central_10': 'central 10%\n(~+-26 kb)', 'all': 'all windows\naveraged', 'distal': 'distal\n(>100 kb)'}
fig, ax = plt.subplots(1, 2, figsize=(12, 4.2))
for a, key, title in ((ax[0], 'pearson', 'Pearson r with true co-expression (all test pairs)'),
                      (ax[1], 'top10', 'top-10 partner precision')):
    v = [res['similarity'][k][key] for k in order]
    a.bar([lbl[k] for k in order], v, color=['#2B6CB0'] + ['#8FA9C9'] * (len(order) - 1))
    for i, x in enumerate(v):
        a.text(i, x, f'{x:.3f}', ha='center', va='bottom', fontsize=9)
    a.set_title(title, fontsize=10); a.tick_params(axis='x', labelsize=8)
ax[1].axhline(res['chance_top10'], color='#C05621', ls='--', lw=1); ax[1].text(5.4, res['chance_top10'], 'chance', color='#C05621', fontsize=8, va='bottom', ha='right')
fig.suptitle('Raw Borzoi-feature similarity (no training) vs the trained model', fontsize=11)
fig.tight_layout(); fig.savefig(os.path.join(args.out_dir, 'central_window.png'), dpi=150)
print('saved', args.out_dir)
