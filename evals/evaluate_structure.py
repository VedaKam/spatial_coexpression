#!/usr/bin/env python3
"""
bio_eval.py
Biological / structural evaluation of predicted co-expression matrices, beyond aggregated r.
Every metric is also computed on a CHANCE reference (the first run's predictions with genes
shuffled), so a score is only meaningful relative to that floor. Key differences between runs
get paired bootstrap 95% intervals over genes: an improvement counts only if its interval excludes 0.

Per run (test_evaluation folders: predictions.npz with pred_r/true_r, test_genes.csv):
  agg_r, track_r_mean/min/max      Pearson r of mean-over-tracks; Pearson r per developmental track
  top10                            per gene: fraction of its 10 highest-predicted partners among its true top 10
  strong{t}_auprc_lift, _rprec     retrieval of pairs with true r >= t (t = 0.4, 0.5, 0.6)
  calib_slope                      slope of true r regressed on predicted r (1 = right scale)
  within_mod_ratio(_small)         median over modules (or modules with <= 15 test genes) of predicted / true within-module mean r
  small_mod_lift                   median over modules with <= 15 test genes of within-module pair retrieval lift
  stripe_spread                    std of each gene's mean predicted r (stripes); compare with the TRUE row
  ari_vs_true, nmi_vs_true         clusters of the predicted matrix vs clusters of the true matrix
  ari_vs_smoothie                  clusters of the predicted matrix vs Smoothie modules (module genes only)
  net_edge_precision               top 1% predicted pairs that are top 1% true pairs
  net_degree_spearman, hub_jaccard network degree agreement; overlap of the top-5% hub genes

  python bio_eval.py --smoothie_csv S.csv --out_dir results/eval_bio/bio \
      --runs baseline=models/pearson_loss_baseline/test_evaluation ens5=.../ens_ref_5seeds/test_evaluation \
      --compare ens5:baseline --export_partners ens5
"""
import argparse
import json
import os
import warnings

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import squareform
from scipy.stats import spearmanr
from sklearn.metrics import adjusted_rand_score, average_precision_score, normalized_mutual_info_score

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


def pearson(a, b):
    ok = np.isfinite(a) & np.isfinite(b)
    return float(np.corrcoef(a[ok], b[ok])[0, 1])


def topk(P, T, k=10):
    S = np.where(np.isfinite(P), P, -np.inf)
    R = np.where(np.isfinite(T), T, -np.inf)
    np.fill_diagonal(S, -np.inf)
    np.fill_diagonal(R, -np.inf)
    a = np.argpartition(-S, k, 1)[:, :k]
    b = np.argpartition(-R, k, 1)[:, :k]
    return float(np.mean([len(np.intersect1d(x, y)) / k for x, y in zip(a, b)]))


def clusters(M, k):
    D = 1 - np.nan_to_num(M, nan=0.0)
    D = (D + D.T) / 2
    np.fill_diagonal(D, 0)
    D = np.clip(D, 0, None)
    return fcluster(linkage(squareform(D, checks=False), 'average'), k, 'maxclust')


def small_module_values(P, T, lab, mods, max_size=15):
    """Per small module (<= max_size test genes): within-module strength (pred/true mean) and retrieval lift
    (AUPRC of within-module pairs among all pairs touching the module, divided by prevalence)."""
    n = len(P)
    ratio, lift = {}, {}
    for m in mods:
        idx = np.where(lab == m)[0]
        if len(idx) > max_size or len(idx) < 3:
            continue
        ii = np.triu_indices(len(idx), 1)
        mt = T[np.ix_(idx, idx)][ii]
        mp = P[np.ix_(idx, idx)][ii]
        if np.nanmean(mt) > 0.02:
            ratio[m] = np.nanmean(mp) / np.nanmean(mt)
        inmod = np.zeros(n, bool); inmod[idx] = True
        rows = np.repeat(idx, n); cols = np.tile(np.arange(n), len(idx))
        keep = (rows != cols) & ~(inmod[cols] & (cols < rows))          # each within-module pair once
        y = inmod[cols[keep]]
        sc = P[rows[keep], cols[keep]]
        ok = np.isfinite(sc)
        if y[ok].sum() > 0:
            lift[m] = average_precision_score(y[ok], sc[ok]) / y[ok].mean()
    return ratio, lift


def boot_small(PA, PB, T, lab, mods, n_boot, rng):
    """Paired bootstrap over small MODULES (the unit these metrics summarise): A - B in median ratio and lift."""
    ra, la = small_module_values(PA, T, lab, mods)
    rb, lb = small_module_values(PB, T, lab, mods)
    out = {}
    for name, a, b in (('small_mod_ratio', ra, rb), ('small_mod_lift', la, lb)):
        ks = sorted(set(a) & set(b))
        if len(ks) < 3:
            continue
        va, vb = np.array([a[k] for k in ks]), np.array([b[k] for k in ks])
        d = [np.median(va[s]) - np.median(vb[s]) for s in (rng.choice(len(ks), len(ks)) for _ in range(n_boot))]
        out[name] = (float(np.median(va) - np.median(vb)), float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5)))
        out[name + '_n_modules'] = len(ks)
    return out


def metrics(P, T, Ptr, Ttr, lab, mods, k_clusters, cl_true):
    n = len(P)
    iu = np.triu_indices(n, 1)
    p, t = P[iu], T[iu]
    ok = np.isfinite(p) & np.isfinite(t)
    rec = {'agg_r': pearson(p, t), 'top10': topk(P, T)}
    tr = [pearson(Ptr[:, :, j][iu], Ttr[:, :, j][iu]) for j in range(Ptr.shape[2])]
    rec.update({'track_r_mean': float(np.nanmean(tr)), 'track_r_min': float(np.nanmin(tr)),
                'track_r_max': float(np.nanmax(tr))})
    for thr in (0.4, 0.5, 0.6):
        y = t[ok] >= thr
        if y.sum() == 0:
            continue
        rec[f'strong{thr}_auprc_lift'] = float(average_precision_score(y, p[ok]) / y.mean())
        npos = int(y.sum())
        top = np.argpartition(-p[ok], npos)[:npos]
        rec[f'strong{thr}_rprec'] = float(y[top].mean())
        rec[f'strong{thr}_n'] = npos
    rec['calib_slope'] = float(np.polyfit(p[ok], t[ok], 1)[0])
    ratios, small = [], []
    for m in mods:
        idx = np.where(lab == m)[0]
        ii = np.triu_indices(len(idx), 1)
        mp, mt = P[np.ix_(idx, idx)][ii], T[np.ix_(idx, idx)][ii]
        if np.nanmean(mt) > 0.02:
            ratios.append(np.nanmean(mp) / np.nanmean(mt))
            if len(idx) <= 15:
                small.append(ratios[-1])
    rec['within_mod_ratio'] = float(np.median(ratios)) if ratios else np.nan
    rec['within_mod_ratio_small'] = float(np.median(small)) if small else np.nan   # modules with <= 15 test genes
    _, sl = small_module_values(P, T, lab, mods)
    rec['small_mod_lift'] = float(np.median(list(sl.values()))) if sl else np.nan
    rec['stripe_spread'] = float(np.nanstd(np.nanmean(P, 1)))   # spread of per-gene mean prediction (true: TRUE row)
    cp = clusters(P, k_clusters)
    rec['ari_vs_true'] = float(adjusted_rand_score(cl_true, cp))
    rec['nmi_vs_true'] = float(normalized_mutual_info_score(cl_true, cp))
    sel = np.isin(lab, mods)
    rec['ari_vs_smoothie'] = float(adjusted_rand_score(lab[sel], cp[sel]))
    ne = max(1, int(0.01 * ok.sum()))
    tt = np.argpartition(-np.where(ok, t, -np.inf), ne)[:ne]
    pp = np.argpartition(-np.where(ok, p, -np.inf), ne)[:ne]
    rec['net_edge_precision'] = float(len(np.intersect1d(tt, pp)) / ne)
    degT, degP = np.zeros(n), np.zeros(n)
    np.add.at(degT, iu[0][tt], 1); np.add.at(degT, iu[1][tt], 1)
    np.add.at(degP, iu[0][pp], 1); np.add.at(degP, iu[1][pp], 1)
    rec['net_degree_spearman'] = float(spearmanr(degT, degP).correlation)
    h = max(1, int(0.05 * n))
    hT, hP = set(np.argsort(-degT)[:h]), set(np.argsort(-degP)[:h])
    rec['hub_jaccard'] = float(len(hT & hP) / len(hT | hP))
    return rec


def boot_diff(PA, PB, T, n_boot, rng, k_clusters=None):
    """Paired bootstrap over genes: differences (A - B) in agg_r and top10 (and cluster ARI vs the true
    clusters if k_clusters is given), with 95% intervals."""
    n = len(T)
    out = {'agg_r': [], 'top10': []}
    if k_clusters:
        out['ari_vs_true'] = []
    for _ in range(n_boot):
        idx = rng.choice(n, n, replace=True)
        same = idx[:, None] == idx[None, :]
        Tb = T[np.ix_(idx, idx)].copy(); Tb[same] = np.nan
        Ab = PA[np.ix_(idx, idx)].copy(); Ab[same] = np.nan
        Bb = PB[np.ix_(idx, idx)].copy(); Bb[same] = np.nan
        iu = np.triu_indices(n, 1)
        out['agg_r'].append(pearson(Ab[iu], Tb[iu]) - pearson(Bb[iu], Tb[iu]))
        out['top10'].append(topk(Ab, Tb) - topk(Bb, Tb))
        if k_clusters:
            ct = clusters(Tb, k_clusters)
            out['ari_vs_true'].append(adjusted_rand_score(ct, clusters(Ab, k_clusters))
                                      - adjusted_rand_score(ct, clusters(Bb, k_clusters)))
    return {k: (float(np.mean(v)), float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))) for k, v in out.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--runs', nargs='+', required=True, help='name=path/to/test_evaluation')
    ap.add_argument('--smoothie_csv', required=True)
    ap.add_argument('--mapping_pattern', default=MAPPING)
    ap.add_argument('--min_module_test_genes', type=int, default=5)
    ap.add_argument('--compare', nargs='*', default=[], help='pairs A:B for paired bootstrap of A - B')
    ap.add_argument('--n_boot', type=int, default=100)
    ap.add_argument('--boot_ari', type=int, default=0, help='1 = also bootstrap cluster ARI (re-clusters every resample; slower)')
    ap.add_argument('--export_partners', default=None, help='run name: write predicted vs true top-10 partners')
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--out_dir', required=True)
    args = ap.parse_args()
    warnings.simplefilter('ignore', RuntimeWarning)
    os.makedirs(args.out_dir, exist_ok=True)
    rng = np.random.default_rng(args.seed)

    sm = pd.read_csv(args.smoothie_csv)
    gcol = next(c for c in ['name', 'gene', 'Gene'] if c in sm.columns)
    lab_of = dict(zip(sm[gcol].astype(str), sm['community_label']))
    runs = [r.split('=', 1) for r in args.runs]
    names = gene_names(runs[0][1], args.mapping_pattern)
    lab = np.array([lab_of.get(g, -1) for g in names])
    vc = pd.Series(lab[lab >= 0]).value_counts()
    mods = sorted(vc[vc >= args.min_module_test_genes].index)
    lab = np.where(np.isin(lab, mods), lab, -1)
    k_clusters = len(mods) + 1
    print(f'{len(names)} test genes | {len(mods)} Smoothie modules with >= {args.min_module_test_genes} test genes '
          f'({np.isin(lab, mods).sum()} genes) | clustering into {k_clusters} clusters', flush=True)

    T_tr, cl_true, P_store, rows = None, None, {}, []
    for name, path in runs:
        assert list(gene_names(path, args.mapping_pattern)) == list(names), f'{name}: different test genes/order'
        d = np.load(os.path.join(path, 'predictions.npz'))
        Ptr = d['pred_r'].astype(np.float32)
        if T_tr is None:
            T_tr = d['true_r'].astype(np.float32)
            T = np.nanmean(T_tr, -1); np.fill_diagonal(T, np.nan)
            cl_true = clusters(T, k_clusters)
            sel = np.isin(lab, mods)
            ceil = {'run': 'TRUE (ceiling)', 'ari_vs_smoothie': float(adjusted_rand_score(lab[sel], cl_true[sel])),
                    'stripe_spread': float(np.nanstd(np.nanmean(T, 1))), 'within_mod_ratio': 1.0,
                    'within_mod_ratio_small': 1.0}
        P = np.nanmean(Ptr, -1); np.fill_diagonal(P, np.nan)
        P_store[name] = P
        rows.append({'run': name, **metrics(P, T, Ptr, T_tr, lab, mods, k_clusters, cl_true)})
        print(f'  {name}: agg r {rows[-1]["agg_r"]:.4f}  ARI vs true clusters {rows[-1]["ari_vs_true"]:.3f}', flush=True)
        if name == args.export_partners:
            S = np.where(np.isfinite(P), P, -np.inf); R = np.where(np.isfinite(T), T, -np.inf)
            pd.DataFrame({'gene': names,
                          'module': lab,
                          'pred_top10': [';'.join(names[np.argsort(-S[i])[:10]]) for i in range(len(names))],
                          'true_top10': [';'.join(names[np.argsort(-R[i])[:10]]) for i in range(len(names))]}
                         ).to_csv(os.path.join(args.out_dir, f'partners_{name}.csv'), index=False)
        del Ptr

    # chance reference: first run with genes shuffled (same values, structure destroyed)
    perm = rng.permutation(len(names))
    first = runs[0][0]
    d = np.load(os.path.join(runs[0][1], 'predictions.npz'))
    Psh_tr = d['pred_r'][np.ix_(perm, perm)].astype(np.float32)
    Psh = np.nanmean(Psh_tr, -1); np.fill_diagonal(Psh, np.nan)
    rows.append({'run': f'CHANCE ({first}, genes shuffled)', **metrics(Psh, T, Psh_tr, T_tr, lab, mods, k_clusters, cl_true)})
    rows.append(ceil)
    del Psh_tr

    df = pd.DataFrame(rows).set_index('run')
    df.to_csv(os.path.join(args.out_dir, 'bio_eval.csv'))
    boots = {}
    for spec in args.compare:
        a, b = spec.split(':')
        boots[spec] = boot_diff(P_store[a], P_store[b], T, args.n_boot, rng, k_clusters if args.boot_ari else None)
        boots[spec].update(boot_small(P_store[a], P_store[b], T, lab, mods, 1000, rng))
    with open(os.path.join(args.out_dir, 'bootstrap.json'), 'w') as f:
        json.dump(boots, f, indent=2)

    pd.set_option('display.width', 250)
    pd.set_option('display.max_columns', 50)
    print('\n== biological / structural evaluation (rows = metrics) ==')
    print(df.T.round(4).to_string())
    for spec, res in boots.items():
        print(f'\n== paired bootstrap: {spec.replace(":", " minus ")} (agg_r, top10, ari: {args.n_boot} resamples of genes; small_mod_*: 1000 resamples of small modules) ==')
        for k, v in res.items():
            if k.endswith('_n_modules'):
                print(f'  ({k}: {v})'); continue
            mu, lo, hi = v
            verdict = 'interval excludes 0' if (lo > 0 or hi < 0) else 'NOT distinguishable from 0'
            print(f'  {k:16s} {mu:+.4f}  95% [{lo:+.4f}, {hi:+.4f}]  -> {verdict}')


if __name__ == '__main__':
    main()
