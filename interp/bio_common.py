"""Shared helpers for the biology analyses (numpy + pandas only)."""
import os, warnings
import numpy as np
import pandas as pd

PRED = 'results/ens_nosa_5seeds/test_evaluation/predictions.npz'
GENES = 'models/nosa_s0/test_evaluation/test_genes.csv'
REGIONS = 'interp/bio/regions.npz'
AGG = 'interp/bio/agg_pred_true.npz'


def load_agg(pred=PRED, genes=GENES, cache=AGG):
    """Aggregated (mean over tracks) predicted and true r, n x n, diagonal NaN; plus gene names."""
    names = pd.read_csv(genes)['name'].astype(str).str.strip().tolist()
    if os.path.exists(cache):
        d = np.load(cache, allow_pickle=True)
        if list(d['names']) == names:
            return d['P'], d['T'], names
    d = np.load(pred)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        P = np.nanmean(d['pred_r'], -1).astype(np.float32)
        T = np.nanmean(d['true_r'], -1).astype(np.float32)
    assert P.shape[0] == len(names), f'{P.shape[0]} predictions vs {len(names)} gene names'
    np.fill_diagonal(P, np.nan); np.fill_diagonal(T, np.nan)
    os.makedirs(os.path.dirname(cache), exist_ok=True)
    np.savez(cache, P=P, T=T, names=np.array(names))
    return P, T, names


def load_regions(names, path=REGIONS):
    """Sequence regions aligned to `names` (reordered by name if needed)."""
    d = np.load(path, allow_pickle=True)
    rn = [str(x).strip() for x in d['names']]
    if rn != names:
        pos = {}
        for i, g in enumerate(rn):
            pos.setdefault(g, []).append(i)
        missing = [g for g in names if g not in pos]
        if missing:
            raise SystemExit(f'{len(missing)} test genes missing from regions.npz, e.g. {missing[:5]}')
        used = {g: 0 for g in pos}
        order = []
        for g in names:                       # duplicated symbols: take occurrences in order
            order.append(pos[g][min(used[g], len(pos[g]) - 1)]); used[g] += 1
        print('regions.npz order differs from test_genes.csv: reordered by gene name')
    else:
        order = list(range(len(rn)))
    hw = int(d['half_wide'])
    wide = d['wide'][order]
    return {'wide': wide, 'distal': d['distal'][order], 'centre': hw}


def subregions(R, model_bp=8192, core_bp=1000):
    c, w = R['centre'], R['wide']
    return {
        'model_0_to_8kb': w[:, c:c + model_bp],          # the windows the model relies on
        'core_pm1kb': w[:, c - core_bp:c + core_bp],      # core promoter, symmetric (strand-agnostic)
        'mirror_-8_to_0kb': w[:, c - model_bp:c],          # same size, other side of the centre
        'distal_100kb': R['distal'],                       # control far from the gene
    }


def gc_cpg(S):
    """Per-gene GC fraction and CpG observed/expected over non-N bases."""
    ok = S < 4
    n = ok.sum(1).astype(np.float64) + 1e-9
    c = (S == 1).sum(1); g = (S == 2).sum(1)
    gc = (c + g) / n
    cg = ((S[:, :-1] == 1) & (S[:, 1:] == 2)).sum(1)
    oe = cg * n / (c.astype(np.float64) * g + 1e-9)
    return gc, oe


def upper(*mats):
    n = mats[0].shape[0]
    iu = np.triu_indices(n, 1)
    return iu, [m[iu] for m in mats]


def rankdata(x):
    r = np.empty(len(x), np.float64)
    r[np.argsort(x, kind='mergesort')] = np.arange(len(x))
    return r


def spearman(a, b):
    ok = np.isfinite(a) & np.isfinite(b)
    return float(np.corrcoef(rankdata(a[ok]), rankdata(b[ok]))[0, 1])


def residualize(y, X):
    """Residual of y after least squares on X (with intercept)."""
    X1 = np.column_stack([np.ones(len(y)), X])
    beta, *_ = np.linalg.lstsq(X1, y, rcond=None)
    return y - X1 @ beta


def partial_corr(a, b, X):
    return float(np.corrcoef(residualize(a, X), residualize(b, X))[0, 1])


def row_metrics(P, T, k=10):
    """Per gene: Pearson of its predicted vs true partner profile, top-k partner precision, MAE."""
    n = P.shape[0]
    out = np.full((n, 4), np.nan)
    for i in range(n):
        p, t = P[i], T[i]
        ok = np.isfinite(p) & np.isfinite(t)
        if ok.sum() < k + 5:
            continue
        pp, tt = p[ok], t[ok]
        out[i, 0] = np.corrcoef(pp, tt)[0, 1]
        a = np.argpartition(-pp, k)[:k]; b = np.argpartition(-tt, k)[:k]
        out[i, 1] = len(np.intersect1d(a, b)) / k
        out[i, 2] = np.mean(np.abs(pp - tt))
        out[i, 3] = np.sort(tt)[-k:].mean()                 # how strong this gene's real partners are
    return pd.DataFrame(out, columns=['row_r', 'top10', 'mae', 'true_top10_mean_r'])


def boot_diff(x, y, B=2000, seed=0):
    """Mean(x) - mean(y) with a 95% bootstrap interval (resampling genes in each group)."""
    rng = np.random.default_rng(seed)
    x = x[np.isfinite(x)]; y = y[np.isfinite(y)]
    d = [rng.choice(x, len(x)).mean() - rng.choice(y, len(y)).mean() for _ in range(B)]
    return float(x.mean() - y.mean()), float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))
