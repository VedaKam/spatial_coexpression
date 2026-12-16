#!/usr/bin/env python3
"""
p4_p5_reliability_ceiling.py
How does measurement reliability limit the correlation two genes can show?  CPU only.

Input: the P2 CHUNKS folder (chunk_manifest.json, correlation tensors, per-gene reliabilities).
Every (gene pair, dataset) value is used: observed r, and rel_A, rel_B in that dataset.
The correlation blocks are streamed once into histograms and running sums, so memory stays small.

Experiments (numbered plots in --output_dir; numbers in summary.json and model_fits.csv)
  01 ceiling surface     high percentiles of observed r over a (rel_A, rel_B) grid, and where the
                         textbook sqrt(rel_A x rel_B) shape misses them
  02 anchor curve        r against one gene's reliability when its partner is highly reliable:
                         per reliability bin, per dataset, and per gene (mean of its top-k partners)
  03 model fits          candidate ceiling functions fitted to the surface: sqrt, power, sigmoid,
                         hinge (hard threshold), min, harmonic mean, and the best possible
                         product g(rel_A) x g(rel_B); plus the fitted shape of g
  04 per-dataset power   the power-law exponent gamma fitted separately for each dataset
  05 replicate noise     the same gene pair in two sections of one stage: how much they disagree,
                         and how much signal they share, as a function of reliability
  06 replicate transfer  pairs strong and reliable in one section: how much of their r survives in
                         the other section, as a function of that section's reliabilities
  07 reliability table   reliability_factor.json for p5_train_pair_model.py (--rel_factor_file):
                         the best-product factor g(rel), made non-decreasing and scaled to 1 at the
                         most reliable bin, plus the amplitude A and noise floor of the same fit, and
                         the elbow of g (where its flat start turns into the steep rise). Pair factor
                         f = g(rel_A) x g(rel_B); pos_weight's gate (default) = both genes >= elbow

    python p4_p5_reliability_ceiling.py --chunks_dir /path/to/outputs/CHUNKS [--chunks 0-17]
"""

import argparse
import itertools
import json
import os
import sys
import time

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.optimize import least_squares

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from st_pipeline_common import P2_MANIFEST, chunk_corr_path, chunk_reliability_path


# ============================================================================
# ARGUMENTS
# ============================================================================
def parse_args():
    p = argparse.ArgumentParser(description='Empirical reliability -> correlation ceiling (CPU)')
    p.add_argument('--chunks_dir', required=True, help='P2 CHUNKS folder')
    p.add_argument('--output_dir', default=None, help='default: reliability_ceiling/ next to CHUNKS')
    p.add_argument('--chunks', default='0-17', help='chunks to use (all pairs among them); default = training + validation chunks')
    p.add_argument('--rel_bins', type=int, default=20, help='reliability bins for 2D grids')
    p.add_argument('--fine_rel_bins', type=int, default=40, help='reliability bins for 1D curves')
    p.add_argument('--r_bins', type=int, default=400, help='histogram bins over r in [-1, 1]')
    p.add_argument('--anchor', type=float, default=0.8, help='"highly reliable partner" threshold')
    p.add_argument('--top_k', type=int, default=5, help='partners averaged per gene in experiment 02')
    p.add_argument('--min_count', type=int, default=300,
                   help='values needed for a 2D bin to be used (raised automatically so >= 10 values exceed the percentile)')
    p.add_argument('--quantiles', type=float, nargs='+', default=[0.9, 0.99, 0.999], help='ceiling percentiles fitted')
    p.add_argument('--strong_r', type=float, default=0.3, help='|r| for a "strong" pair in experiment 06')
    p.add_argument('--reliable_s', type=float, default=0.8, help='sqrt(rel_A rel_B) for a "reliable" pair in 06')
    p.add_argument('--max_transfer_per_block', type=int, default=100000)
    p.add_argument('--table_quantile', type=float, default=0.999,
                   help='ceiling percentile the saved table comes from (also used by plots 01 and 03-06)')
    p.add_argument('--seed', type=int, default=0)
    a = p.parse_args()
    for q in (a.table_quantile, min(a.table_quantile, 0.99)):      # table + per-dataset fits (04)
        if q not in a.quantiles:
            a.quantiles.append(q)
    if a.output_dir is None:
        a.output_dir = os.path.join(os.path.dirname(os.path.abspath(a.chunks_dir)), 'reliability_ceiling')
    return a


def parse_chunks(spec):
    out = set()
    for tok in str(spec).replace(',', ' ').split():
        a, _, b = tok.partition('-')
        out.update(range(int(a), int(b or a) + 1))
    return sorted(out)


def pct(q):
    """0.99 -> '99%', 0.999 -> '99.9%', 1.0 -> '100% (max)' (no misleading rounding)."""
    return '100% (max)' if q >= 1 else f'{100 * q:g}%'


def relbin(x, n):
    return np.minimum((x * n).astype(np.int64), n - 1)


def centers(n):
    return (np.arange(n) + 0.5) / n


# ============================================================================
# STREAMING PASS
# ============================================================================
class Acc:
    """Everything the experiments need, accumulated block by block."""
    def __init__(self, a, T, rep_pairs, chunk_sizes):
        B, F, R = a.rel_bins, a.fine_rel_bins, a.r_bins
        self.surf = np.zeros((T, B, B, R), np.int64)       # r histogram per dataset x (rel_A, rel_B) bin
        self.anchor = np.zeros((T, F, R), np.int64)        # r histogram per own-reliability bin, partner >= anchor
        self.topk = {c: np.full((n, T, a.top_k), -np.inf, np.float32) for c, n in chunk_sizes.items()}
        self.noise = np.zeros((F, 7))                      # n, sum d^2, sum r1, sum r2, sum r1^2, sum r2^2, sum r1 r2
        self.noise2d = np.zeros((B, B, 2))                 # n, sum d^2
        self.transfer = []                                 # arrays: ratio, s_from, s_to, relA_to, relB_to
        self.rep_pairs = rep_pairs


def topk_along(X, axis, k):
    """Top-k values along an axis (NaN = missing) -> moved to the last axis."""
    X = np.nan_to_num(X, nan=-np.inf)
    if X.shape[axis] < k:
        pad = [(0, 0)] * X.ndim
        pad[axis] = (0, k - X.shape[axis])
        X = np.pad(X, pad, constant_values=-np.inf)
    X = np.take(np.partition(X, -k, axis=axis), np.arange(X.shape[axis] - k, X.shape[axis]), axis=axis)
    return np.moveaxis(X, axis, -1)


def merge_topk(old, new, k):
    return np.partition(np.concatenate([old, new], axis=-1), -k, axis=-1)[..., -k:]


def stream_block(acc, a, C, rel_i, rel_j, i, j, rng):
    B, F, R, T = a.rel_bins, a.fine_rel_bins, a.r_bins, C.shape[2]
    same = i == j
    if same:
        ii, jj = np.triu_indices(C.shape[0], k=1)
    else:
        ii, jj = [x.ravel() for x in np.meshgrid(np.arange(C.shape[0]), np.arange(C.shape[1]), indexing='ij')]
    V, RA, RB = C[ii, jj], rel_i[ii], rel_j[jj]                     # (P, T) each

    # ---- 01-04: histograms over reliability bins
    for t in range(T):
        r, ra, rb = V[:, t], RA[:, t], RB[:, t]
        m = np.isfinite(r) & (ra > 0) & (rb > 0)
        r, ra, rb = r[m], ra[m], rb[m]
        ir = np.clip(((r + 1) / 2 * R).astype(np.int64), 0, R - 1)
        ia, ib = relbin(ra, B), relbin(rb, B)
        for x, y in ((ia, ib), (ib, ia)):                           # symmetric grid
            acc.surf[t] += np.bincount((x * B + y) * R + ir, minlength=B * B * R).reshape(B, B, R)
        for own, partner in ((ra, rb), (rb, ra)):
            k = partner >= a.anchor
            acc.anchor[t] += np.bincount(relbin(own[k], F) * R + ir[k], minlength=F * R).reshape(F, R)

    # ---- 02: each gene's top-k correlations with highly reliable partners
    M = np.where(rel_j[None] >= a.anchor, C, np.nan)
    if same:
        M[np.arange(len(M)), np.arange(len(M))] = np.nan
    acc.topk[i] = merge_topk(acc.topk[i], topk_along(M, 1, a.top_k), a.top_k)
    if not same:
        M = np.where(rel_i[:, None] >= a.anchor, C, np.nan)
        acc.topk[j] = merge_topk(acc.topk[j], topk_along(M, 0, a.top_k), a.top_k)
    del M

    # ---- 05-06: replicate sections of the same stage
    for d1, d2 in acc.rep_pairs:
        r1, r2 = V[:, d1], V[:, d2]
        a1, b1, a2, b2 = RA[:, d1], RB[:, d1], RA[:, d2], RB[:, d2]
        m = np.isfinite(r1) & np.isfinite(r2) & (a1 > 0) & (b1 > 0) & (a2 > 0) & (b2 > 0)
        r1, r2, a1, b1, a2, b2 = r1[m], r2[m], a1[m], b1[m], a2[m], b2[m]
        ga, gb = (a1 + a2) / 2, (b1 + b2) / 2                       # each gene's reliability over both sections
        fb = relbin(np.sqrt(ga * gb), F)
        d = r1 - r2
        for k, w in enumerate([np.ones_like(d), d * d, r1, r2, r1 * r1, r2 * r2, r1 * r2]):
            acc.noise[:, k] += np.bincount(fb, weights=w, minlength=F)
        for x, y in ((relbin(ga, B), relbin(gb, B)), (relbin(gb, B), relbin(ga, B))):
            acc.noise2d[..., 0] += np.bincount(x * B + y, minlength=B * B).reshape(B, B)
            acc.noise2d[..., 1] += np.bincount(x * B + y, weights=d * d, minlength=B * B).reshape(B, B)
        s1, s2 = np.sqrt(a1 * b1), np.sqrt(a2 * b2)
        for rx, ry, sx, sy, ay, by in ((r1, r2, s1, s2, a2, b2), (r2, r1, s2, s1, a1, b1)):
            k = np.where((sx >= a.reliable_s) & (np.abs(rx) >= a.strong_r))[0]
            if len(k) > a.max_transfer_per_block:
                k = rng.choice(k, a.max_transfer_per_block, replace=False)
            acc.transfer.append(np.stack([ry[k] / rx[k], sx[k], sy[k], ay[k], by[k]], axis=1).astype(np.float32))


# ============================================================================
# HELPERS
# ============================================================================
def hist_quantile(h, q, R, min_count):
    """Quantile of r from histograms along the last axis; NaN where too few values. A cell needs at
    least min_count values and at least 10 values above the percentile (10,000 for 99.9%)."""
    if q < 1:
        min_count = max(min_count, int(np.ceil(10 / (1 - q))))
    rc = -1 + (np.arange(R) + 0.5) * 2 / R
    cum = np.cumsum(h, axis=-1)
    tot = cum[..., -1]
    idx = (cum >= (q * tot)[..., None]).argmax(axis=-1)
    return np.where(tot >= min_count, rc[idx], np.nan)


def savefig(fig, path):
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)


def heat(ax, M, title, cmap='viridis', vmin=None, vmax=None, label=''):
    im = ax.imshow(M.T, origin='lower', extent=[0, 1, 0, 1], cmap=cmap, vmin=vmin, vmax=vmax, aspect='auto')
    ax.set_xlabel('rel_A'); ax.set_ylabel('rel_B'); ax.set_title(title, fontsize=10)
    plt.colorbar(im, ax=ax, label=label)
    return im


def sig(x, x0, w):
    return 1 / (1 + np.exp(-(x - x0) / w))


def hinge(x, t0, k):
    return np.clip((x - t0) / (1 - t0), 0, 1) ** k


# candidate ceiling shapes: name -> (function(params, a, b), initial params, (lower, upper) bounds).
# Every fit also gets a constant noise floor: even pure noise reaches some r at a high percentile,
# so the observed ceiling = floor + shape. Fitted params are reported as [floor, *shape params].
MODELS = {
    'sqrt(ab) [textbook]': (lambda p, a, b: p[0] * np.sqrt(a * b), [0.8], ([0], [2])),
    'power (ab)^(g/2)': (lambda p, a, b: p[0] * (a * b) ** (p[1] / 2), [0.8, 1.0], ([0, 0.05], [2, 8])),
    'sigmoid product': (lambda p, a, b: p[0] * sig(a, p[1], p[2]) * sig(b, p[1], p[2]) / sig(1, p[1], p[2]) ** 2,
                        [0.8, 0.3, 0.15], ([0, -0.5, 0.01], [2, 1, 2])),
    'hinge product': (lambda p, a, b: p[0] * hinge(a, p[1], p[2]) * hinge(b, p[1], p[2]),
                      [0.8, 0.05, 1.0], ([0, 0, 0.05], [2, 0.9, 6])),
    'min(a,b)^k': (lambda p, a, b: p[0] * np.minimum(a, b) ** p[1], [0.8, 1.0], ([0, 0.05], [2, 8])),
    'harmonic^k': (lambda p, a, b: p[0] * (2 * a * b / (a + b)) ** p[1], [0.8, 1.0], ([0, 0.05], [2, 8])),
}
BEST_PRODUCT = 'best product g(a)g(b)'


def fit_surface(S, N, min_count):
    """Fit every candidate to one ceiling surface S (B x B), weighting bins by sqrt(count)."""
    B = S.shape[0]
    c = centers(B)
    A, Bm = np.meshgrid(c, c, indexing='ij')
    ok = np.isfinite(S) & (N >= min_count)
    a, b, s, w = A[ok], Bm[ok], S[ok], np.sqrt(N[ok])
    rows, preds = [], {}

    def score(name, k, params, pred):   # params[0] is the noise floor
        res = w * (pred[ok] - s)
        rss = float((res ** 2).sum())
        tss = float(((w * (s - np.average(s, weights=w ** 2))) ** 2).sum())
        rows.append({'model': name, 'n_params': k, 'params': [round(float(x), 4) for x in params],
                     'weighted_rmse': float(np.sqrt(rss / (w ** 2).sum())), 'weighted_r2': 1 - rss / tss,
                     'aic': len(s) * np.log(rss / len(s)) + 2 * k})
        preds[name] = pred

    for name, (f, x0, (lo, hi)) in MODELS.items():
        r = least_squares(lambda p: w * (p[0] + f(p[1:], a, b) - s), [0.03] + x0, bounds=([0] + lo, [0.5] + hi))
        score(name, len(x0) + 1, r.x, r.x[0] + f(r.x[1:], A, Bm))
    # the best any product form can do: one free value per reliability bin
    g0 = np.sqrt(np.clip(np.nanmean(np.where(ok, S, np.nan), axis=1), 1e-3, None))
    g0 = np.where(np.isfinite(g0), g0, np.nanmean(g0))
    ia, ib = np.meshgrid(np.arange(B), np.arange(B), indexing='ij')
    ia, ib = ia[ok], ib[ok]
    r = least_squares(lambda p: w * (p[0] + p[1:][ia] * p[1:][ib] - s), np.r_[0.03, g0],
                      bounds=(np.r_[0, np.zeros(B)], np.r_[0.5, np.full(B, 2.0)]))
    used = np.zeros(B, bool); used[ia] = True
    g = np.where(used, r.x[1:], np.nan)               # bins with no usable cell are undetermined
    score(BEST_PRODUCT, int(used.sum()) + 1, np.r_[r.x[0], g], r.x[0] + np.outer(g, g))
    return pd.DataFrame(rows), preds, g


# ============================================================================
# EXPERIMENTS — each is fn(ctx) -> dict for summary.json
# ============================================================================
def exp01_surface(ctx):
    a, N = ctx.args, ctx.surf_pooled.sum(-1)
    c = centers(a.rel_bins)
    A, Bm = np.meshgrid(c, c, indexing='ij')
    top = (A >= 0.75) & (Bm >= 0.75)
    fig, axes = plt.subplots(2, 2, figsize=(13, 11))
    heat(axes[0, 0], np.log10(np.maximum(N, 1)), 'Values per bin (log10)', label='log10 count')
    for ax, q in zip([axes[0, 1], axes[1, 0]], [0.9, 0.99]):
        Q = ctx.Q.get(q, hist_quantile(ctx.surf_pooled, q, a.r_bins, a.min_count))
        heat(ax, Q, f'{pct(q)} percentile of observed r (the ceiling)', label='r')
        cs = ax.contour(A, Bm, np.sqrt(A * Bm), levels=[0.2, 0.4, 0.6, 0.8], colors='white', linewidths=0.8)
        ax.clabel(cs, fmt='sqrt=%.1f', fontsize=7)
    q = ctx.args.table_quantile
    ratio = ctx.Q[q] / np.sqrt(A * Bm)
    ratio = ratio / np.nanmean(np.where(top, ratio, np.nan))
    heat(axes[1, 1], ratio, f'{pct(q)} ceiling / sqrt(rel_A rel_B), scaled to 1 at the top\n'
                            f'flat = textbook shape holds; <1 = steeper drop than sqrt',
         cmap='RdBu', vmin=0.4, vmax=1.6, label='relative to sqrt')
    fig.suptitle('01  Ceiling surface: how high r gets for each reliability combination')
    savefig(fig, os.path.join(a.output_dir, '01_ceiling_surface.png'))
    return {'cells_with_usable_ceiling': int(np.isfinite(ctx.Q[q]).sum()), 'cells_total': int(N.size),
            f'ceiling_q{q}_over_sqrt_scaled': np.round(ratio, 3).tolist()}


def exp02_anchor(ctx):
    a = ctx.args
    fc = centers(a.fine_rel_bins)
    pooled = ctx.anchor.sum(0)
    curves = {q: hist_quantile(pooled, q, a.r_bins, a.min_count // 3) for q in (0.5, 0.9, 0.99)}
    hi = fc >= 0.8
    scale = np.nanmean(curves[0.99][hi] / np.sqrt(fc[hi]))
    fig, axes = plt.subplots(1, 3, figsize=(19, 5.5))
    for q, y in curves.items():
        axes[0].plot(fc, y, 'o-', ms=3, label=f'{pct(q)} percentile')
    axes[0].plot(fc, scale * np.sqrt(fc), 'k--', label='sqrt(rel), matched at the top')
    axes[0].set_xlabel("gene's reliability"); axes[0].set_ylabel('observed r')
    axes[0].set_title(f'All datasets: partner reliability >= {a.anchor}'); axes[0].legend(); axes[0].grid(alpha=0.3)

    per_ds = {}
    for t, name in enumerate(ctx.names):
        y = hist_quantile(ctx.anchor[t], 0.99, a.r_bins, max(30, a.min_count // 10))
        top = np.nanmean(y[hi])
        if np.isfinite(top) and top > 0:
            axes[1].plot(fc, y / top, '-', lw=1, alpha=0.8, label=name)
            per_ds[name] = (y / top).tolist()
    axes[1].plot(fc, np.sqrt(fc) / np.nanmean(np.sqrt(fc[hi])), 'k--', lw=2, label='sqrt(rel)')
    axes[1].set_xlabel("gene's reliability"); axes[1].set_ylabel('99% ceiling, scaled to 1 at the top')
    axes[1].set_title('Per dataset (same shape = one function fits all)'); axes[1].grid(alpha=0.3)
    axes[1].legend(fontsize=6, ncol=2)

    rel_own, score = [], []
    for ch, tk in ctx.acc.topk.items():
        rel = ctx.rel[ch]
        sc = np.where(np.isfinite(tk).all(-1), tk.mean(-1), np.nan)
        ok = np.isfinite(sc) & (rel > 0)
        rel_own.append(rel[ok]); score.append(sc[ok])
    rel_own, score = np.concatenate(rel_own), np.concatenate(score)
    sub = ctx.rng.choice(len(score), min(len(score), 30000), replace=False) if len(score) else []
    axes[2].scatter(rel_own[sub], score[sub], s=2, alpha=0.15, rasterized=True)
    fb = relbin(rel_own, a.fine_rel_bins)
    med = np.array([np.median(score[fb == k]) if (fb == k).sum() >= 20 else np.nan for k in range(a.fine_rel_bins)])
    q1 = np.array([np.percentile(score[fb == k], 25) if (fb == k).sum() >= 20 else np.nan for k in range(a.fine_rel_bins)])
    q3 = np.array([np.percentile(score[fb == k], 75) if (fb == k).sum() >= 20 else np.nan for k in range(a.fine_rel_bins)])
    axes[2].plot(fc, med, 'r-', lw=2, label='median per bin')
    axes[2].fill_between(fc, q1, q3, color='r', alpha=0.15, label='middle 50%')
    s2 = np.nanmean(med[hi] / np.sqrt(fc[hi]))
    axes[2].plot(fc, s2 * np.sqrt(fc), 'k--', label='sqrt(rel), matched at the top')
    axes[2].set_xlabel("gene's reliability (in that dataset)")
    axes[2].set_ylabel(f'mean of its top {a.top_k} r with reliable partners')
    axes[2].set_title('Per gene'); axes[2].legend(); axes[2].grid(alpha=0.3)
    fig.suptitle("02  Anchor curve: how one gene's reliability limits its correlations")
    savefig(fig, os.path.join(a.output_dir, '02_anchor_curve.png'))
    return {'rel_centers': fc.tolist(), 'pooled_quantiles': {str(q): y.tolist() for q, y in curves.items()},
            'per_gene_median': med.tolist(), 'per_dataset_scaled_q99': per_ds}


def exp03_fits(ctx):
    a = ctx.args
    c = centers(a.rel_bins)
    N = ctx.surf_pooled.sum(-1)
    tables, out = [], {}
    for q, S in ctx.Q.items():
        df, preds, g = fit_surface(S, N, a.min_count)
        df.insert(0, 'quantile', q)
        tables.append(df)
        ctx.fits[q] = (df, preds, g)
        out[str(q)] = {'best_by_aic': df.loc[df.aic.idxmin(), 'model'],
                       'gamma_power': df.loc[df.model == 'power (ab)^(g/2)', 'params'].iloc[0][2],
                       'noise_floor_best': df.loc[df.aic.idxmin(), 'params'][0],
                       'best_formula_by_aic': df[df.model != BEST_PRODUCT].sort_values('aic').iloc[0][['model', 'params']].to_dict()}
    table = pd.concat(tables)
    table.to_csv(os.path.join(a.output_dir, 'model_fits.csv'), index=False)
    q = ctx.args.table_quantile
    df, preds, g = ctx.fits[q]
    S = ctx.Q[q]
    ok = np.isfinite(S) & (N >= a.min_count)

    names = list(preds)
    fig, axes = plt.subplots(2, 4, figsize=(22, 10))
    lim = np.nanmax(np.abs([np.where(ok, preds[n] - S, np.nan) for n in names]))
    for ax, n in zip(axes.ravel(), names):
        row = df[df.model == n].iloc[0]
        heat(ax, np.where(ok, preds[n] - S, np.nan), f"{n}\nRMSE {row.weighted_rmse:.4f}  R2 {row.weighted_r2:.3f}",
             cmap='RdBu_r', vmin=-lim, vmax=lim, label='model - data')
    axes.ravel()[-1].axis('off')
    fig.suptitle(f'03  Where each candidate misses the {pct(q)} ceiling (red = model too high)')
    savefig(fig, os.path.join(a.output_dir, '03a_model_residuals.png'))

    fig, axes = plt.subplots(1, 4, figsize=(22, 5), sharey=True)
    show = ['sqrt(ab) [textbook]', 'power (ab)^(g/2)'] + \
           [n for n in df.sort_values('aic').model if n not in ('sqrt(ab) [textbook]', 'power (ab)^(g/2)')][:2]
    for ax, target in zip(axes, [0.3, 0.5, 0.7, 0.9]):
        jb = int(np.argmin(np.abs(c - target)))
        ax.plot(c, np.where(ok[:, jb], S[:, jb], np.nan), 'ko', label='data')
        for n in show:
            ax.plot(c, preds[n][:, jb], '-', label=n)
        ax.set_title(f'rel_B ≈ {c[jb]:.2f}'); ax.set_xlabel('rel_A'); ax.grid(alpha=0.3)
    axes[0].set_ylabel(f'{pct(q)} ceiling of r'); axes[0].legend(fontsize=8)
    fig.suptitle('03  Slices through the ceiling surface with the textbook, power and two best-scoring models')
    savefig(fig, os.path.join(a.output_dir, '03b_model_slices.png'))

    gn = g / np.nanmax(g)
    slope = np.diff(gn) / np.diff(c)
    k = int(np.nanargmax(slope)) if np.isfinite(slope).any() else 0
    gam = df.loc[df.model == 'power (ab)^(g/2)', 'params'].iloc[0][2]
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.plot(c, gn, 'ko-', lw=2, label='best product g(rel), data-driven')
    ax.plot(c, np.sqrt(c), '--', label='sqrt(rel)  [textbook]')
    ax.plot(c, c ** (gam / 2), '--', label=f'rel^({gam:.2f}/2)  [fitted power]')
    for n, (f, _, _) in MODELS.items():
        if n in ('sigmoid product', 'hinge product'):
            p = df.loc[df.model == n, 'params'].iloc[0][1:]          # drop the floor
            shape = sig(c, p[1], p[2]) / sig(1, p[1], p[2]) if n.startswith('sigmoid') else hinge(c, p[1], p[2])
            ax.plot(c, shape, ':', label=n)
    ax.axvspan(c[k], c[k + 1], color='orange', alpha=0.2, label=f'steepest rise: rel {c[k]:.2f}-{c[k + 1]:.2f}')
    ax.set_xlabel('gene reliability'); ax.set_ylabel('relative ceiling factor (1 = best)')
    ax.set_title('03  Shape of one gene\'s factor if the ceiling is a product\n(noise floor removed)')
    ax.legend(fontsize=8); ax.grid(alpha=0.3)
    savefig(fig, os.path.join(a.output_dir, '03c_product_shape.png'))
    out['product_shape'] = {'rel_centers': c.tolist(), 'g_scaled': gn.tolist(),
                            'steepest_rise_between': [float(c[k]), float(c[k + 1])]}
    out['separable_gap'] = float(df.loc[df.model == BEST_PRODUCT, 'weighted_rmse'].iloc[0])
    print('\n' + table.to_string(index=False))
    return out


def exp04_per_dataset(ctx):
    a = ctx.args
    f, x0, bounds = MODELS['power (ab)^(g/2)']
    c = centers(a.rel_bins)
    A, Bm = np.meshgrid(c, c, indexing='ij')
    # each dataset holds ~1/16 of the values, too few for a 99.9% ceiling in every cell
    q, rows = min(ctx.args.table_quantile, 0.99), []
    for t, name in enumerate(ctx.names):
        N = ctx.acc.surf[t].sum(-1)
        S = hist_quantile(ctx.acc.surf[t], q, a.r_bins, max(30, a.min_count // 4))
        ok = np.isfinite(S)
        if ok.sum() < 6:
            continue
        w = np.sqrt(N[ok])
        r = least_squares(lambda p: w * (p[0] + f(p[1:], A[ok], Bm[ok]) - S[ok]), [0.03] + x0,
                          bounds=([0] + bounds[0], [0.5] + bounds[1]))
        rows.append({'dataset': name, 'noise_floor': r.x[0], 'amplitude': r.x[1], 'gamma': r.x[2], 'bins': int(ok.sum())})
    df = pd.DataFrame(rows)
    if df.empty:
        print('  no dataset has enough cells for its own fit: skipping 04')
        return {'skipped': 'too few values per dataset', 'quantile': q}
    pooled = ctx.fits[q][0].loc[ctx.fits[q][0].model == 'power (ab)^(g/2)', 'params'].iloc[0][2]
    fig, axes = plt.subplots(1, 2, figsize=(16, 5))
    axes[0].bar(df.dataset, df.gamma); axes[0].axhline(1, color='k', ls='--', label='textbook (gamma = 1)')
    axes[0].axhline(pooled, color='r', ls=':', label=f'all datasets ({pooled:.2f})')
    axes[0].set_ylabel('gamma'); axes[0].set_title(f'Power-law exponent of the {pct(q)} ceiling'); axes[0].legend()
    axes[1].bar(df.dataset, df.amplitude); axes[1].set_ylabel('ceiling at perfect reliability')
    axes[1].set_title('Amplitude (strongest co-expression the dataset reaches)')
    for ax in axes:
        ax.tick_params(axis='x', rotation=60); ax.grid(alpha=0.3, axis='y')
    fig.suptitle('04  Per-dataset power-law fit: noise floor + amplitude x (rel_A rel_B)^(gamma/2)')
    savefig(fig, os.path.join(a.output_dir, '04_per_dataset_gamma.png'))
    return {'per_dataset': df.to_dict(orient='records'), 'pooled_gamma': pooled}


def exp05_noise(ctx):
    a, acc = ctx.args, ctx.acc
    if not acc.rep_pairs:
        print('  no stage has two sections: skipping 05')
        return {'skipped': 'no replicate sections'}
    fc = centers(a.fine_rel_bins)
    n, sd2, s1, s2, q1, q2, x12 = acc.noise.T
    ok = n >= 200
    with np.errstate(all='ignore'):
        noise_sd = np.sqrt(sd2 / n / 2)                             # per-section noise, if sections are alike
        m1, m2 = s1 / n, s2 / n
        cov = x12 / n - m1 * m2
        v1, v2 = q1 / n - m1 ** 2, q2 / n - m2 ** 2
        rep_r = cov / np.sqrt(v1 * v2)
        shared_sd = np.sqrt(np.clip(cov, 0, None))                  # spread both sections agree on
    pick = lambda x: np.where(ok, x, np.nan)
    fig, axes = plt.subplots(1, 4, figsize=(24, 5.5))
    axes[0].plot(fc, pick(noise_sd), 'o-', ms=3, label='noise sd (disagreement between sections)')
    axes[0].plot(fc, pick(shared_sd), 's-', ms=3, label='shared sd (signal both sections see)')
    axes[0].set_ylabel('sd of r'); axes[0].legend(fontsize=8)
    axes[0].set_title('Noise and signal in observed r\n(noise is an upper bound: it also includes the two sections\' '
                      'different reliabilities and real section differences)', fontsize=9)
    axes[1].plot(fc, pick(rep_r), 'o-', ms=3)
    axes[1].set_ylabel('Pearson R between sections'); axes[1].set_title('Replicate agreement of pair correlations')
    axes[2].plot(fc, pick(noise_sd / fc), 'o-', ms=3)
    axes[2].set_ylabel('noise sd / sqrt(rel_A rel_B)')
    axes[2].set_title('Noise per unit of attainable range\n(flat = noise shrinks with the range)')
    for ax in axes[:3]:
        ax.set_xlabel('pair reliability sqrt(rel_A rel_B), averaged over both sections'); ax.grid(alpha=0.3)
    N2, D2 = acc.noise2d[..., 0], acc.noise2d[..., 1]
    with np.errstate(all='ignore'):
        heat(axes[3], np.where(N2 >= 200, np.sqrt(D2 / N2 / 2), np.nan),
             'Noise sd by each gene\'s reliability\n(diagonal bands = product; L-shapes = min)', label='noise sd')
    fig.suptitle(f'05  Replicate sections ({len(acc.rep_pairs)} section pairs from the same stage)')
    savefig(fig, os.path.join(a.output_dir, '05_replicate_noise.png'))
    return {'rel_centers': fc.tolist(), 'n': n.tolist(), 'noise_sd': pick(noise_sd).tolist(),
            'shared_sd': pick(shared_sd).tolist(), 'replicate_r': pick(rep_r).tolist()}


def exp06_transfer(ctx):
    a, acc = ctx.args, ctx.acc
    if not acc.transfer or not sum(len(x) for x in acc.transfer):
        print('  no strong, reliable replicate pairs: skipping 06')
        return {'skipped': 'no qualifying pairs'}
    X = np.concatenate(acc.transfer)
    ratio, s_from, s_to, a_to, b_to = X.T
    implied = ratio * s_from                                        # = s_to if the textbook formula holds
    fc, c = centers(a.fine_rel_bins), centers(a.rel_bins)
    fb = relbin(s_to, a.fine_rel_bins)
    stat = lambda v, b, nb, p: np.array([np.percentile(v[b == k], p) if (b == k).sum() >= 30 else np.nan for k in range(nb)])
    med, lo, hi = stat(implied, fb, a.fine_rel_bins, 50), stat(implied, fb, a.fine_rel_bins, 25), stat(implied, fb, a.fine_rel_bins, 75)
    gam = ctx.fits[ctx.args.table_quantile][0].loc[lambda d: d.model == 'power (ab)^(g/2)', 'params'].iloc[0][2]
    sf = float(np.median(s_from))
    fig, axes = plt.subplots(1, 3, figsize=(20, 5.5))
    axes[0].plot(fc, med, 'ko-', ms=3, label='median (data)')
    axes[0].fill_between(fc, lo, hi, color='k', alpha=0.12, label='middle 50%')
    axes[0].plot(fc, fc, 'b--', label='textbook: sqrt(rel_A rel_B)')
    axes[0].plot(fc, fc ** gam * sf ** (1 - gam), 'r:', label=f'fitted power (gamma {gam:.2f})')
    axes[0].set_xlabel('pair reliability in the other section'); axes[0].set_ylabel('(r_other / r_reliable) x s_reliable')
    axes[0].set_title(f'How much of a strong pair\'s r survives\n(pairs with |r| >= {a.strong_r}, s >= {a.reliable_s} in one section; n={len(X):,})')
    axes[0].legend(fontsize=8); axes[0].grid(alpha=0.3)
    ia, ib = relbin(a_to, a.rel_bins), relbin(b_to, a.rel_bins)
    M = np.full((a.rel_bins, a.rel_bins), np.nan)
    for i in range(a.rel_bins):
        for j in range(a.rel_bins):
            k = ((ia == i) & (ib == j)) | ((ia == j) & (ib == i))
            if k.sum() >= 30:
                M[i, j] = np.median(implied[k])
    A, Bm = np.meshgrid(c, c, indexing='ij')
    heat(axes[1], M, 'Implied factor by each gene\'s reliability\n(in the other section)', vmin=0, vmax=1, label='factor')
    heat(axes[2], M - np.sqrt(A * Bm), 'Implied factor - sqrt(rel_A rel_B)\n(red = drops faster than textbook)',
         cmap='RdBu', vmin=-0.4, vmax=0.4, label='difference')
    fig.suptitle('06  Replicate transfer: the attenuation factor measured directly '
                 '(only covers reliabilities that occur in the other section; gaps = too few pairs)')
    savefig(fig, os.path.join(a.output_dir, '06_replicate_transfer.png'))
    return {'n_pairs': int(len(X)), 'rel_centers': fc.tolist(), 'median_implied_factor': med.tolist()}


def isotonic_increasing(y, w):
    """Weighted pool-adjacent-violators: the closest non-decreasing sequence to y."""
    blocks = []                                           # [value, weight, n]
    for yi, wi in zip(y, w):
        blocks.append([yi, wi, 1])
        while len(blocks) > 1 and blocks[-2][0] > blocks[-1][0]:
            v2, w2, n2 = blocks.pop()
            v1, w1, n1 = blocks.pop()
            blocks.append([(v1 * w1 + v2 * w2) / (w1 + w2), w1 + w2, n1 + n2])
    return np.concatenate([[v] * n for v, _, n in blocks])


def find_elbow(c, g):
    """Where g's flat start turns into its rise: on the lower half of the curve (up to the first point
    where g has covered half its total rise), the reliability where g lies furthest below the straight
    line joining that part's ends ("kneedle"). Restricting to the lower half keeps the long, steepening
    rise from dragging the elbow later. Same function as in p5_train_pair_model.py."""
    c, g = np.asarray(c, float), np.asarray(g, float)
    y = (g - g[0]) / (g[-1] - g[0])
    end = max(int(np.argmax(y >= 0.5)), min(4, len(c) - 1))
    c, g = c[:end + 1], g[:end + 1]
    x = np.linspace(c[0], c[-1], 2001)
    yy = np.interp(x, c, g)
    gap = (x - x[0]) / (x[-1] - x[0]) - (yy - yy[0]) / (yy[-1] - yy[0])
    return float(x[np.argmax(gap)]) if gap.max() > 0 else float(c[0])


def table_lookup(x, c, g):
    """Piecewise-linear g between bin centres, flat beyond them (same rule as the training script)."""
    return np.interp(x, c, g)


def exp07_table(ctx):
    a = ctx.args
    q = a.table_quantile
    df, _, g = ctx.fits[q]
    row = df[df.model == BEST_PRODUCT].iloc[0]
    ok = np.isfinite(g)
    c = centers(a.rel_bins)[ok]
    w = ctx.surf_pooled.sum(-1).sum(1)[ok]                # values per reliability bin
    gm = isotonic_increasing(g[ok], w)
    A, floor = float(gm[-1] ** 2), float(row.params[0])
    elbow = find_elbow(c, gm / gm[-1])
    table = {'description': 'pair factor f(rel_A, rel_B) = g(rel_A) * g(rel_B); g is linear between '
                            'rel_centers and flat beyond them; elbow = default pos_weight gate (both genes >= elbow)',
             'quantile': q, 'rel_centers': c.tolist(), 'g': (gm / gm[-1]).tolist(), 'A': A, 'floor': floor,
             'elbow': elbow,
             'weighted_r2': float(row.weighted_r2), 'chunks': ctx.args.chunks, 'rel_bins': a.rel_bins}
    write_json(table, os.path.join(a.output_dir, 'reliability_factor.json'))

    x = np.linspace(0, 1, 201)
    gx = table_lookup(x, c, gm / gm[-1])
    fig, axes = plt.subplots(1, 2, figsize=(15, 6))
    axes[0].plot(c, g[ok] / gm[-1], 'o', color='gray', label='best-product fit (raw)')
    axes[0].plot(x, gx, 'k-', lw=2, label='saved table g(rel)')
    axes[0].plot(x, np.sqrt(x), 'b--', label='sqrt(rel)  [textbook]')
    gn = gm / gm[-1]
    half = max(int(np.argmax((gn - gn[0]) / (1 - gn[0]) >= 0.5)), min(4, len(c) - 1))
    axes[0].plot([c[0], c[half]], [gn[0], gn[half]], ':', color='gray', lw=1.5,
                 label='line across the lower half (elbow = furthest below it)')
    axes[0].axvline(elbow, color='orange', lw=2, label=f'elbow = {elbow:.3f}')
    axes[0].set_xlabel('gene reliability'); axes[0].set_ylabel('factor g (1 = most reliable)')
    axes[0].set_title(f'Reliability table ({pct(q)} ceiling; A = {A:.3f}, floor = {floor:.3f})')
    axes[0].legend(); axes[0].grid(alpha=0.3)
    F = np.outer(gx, gx)
    im = axes[1].imshow(F.T, origin='lower', extent=[0, 1, 0, 1], cmap='viridis', vmin=0, vmax=1, aspect='auto')
    plt.colorbar(im, ax=axes[1], label='pair factor f = g(rel_A) x g(rel_B)')
    axes[1].fill_between([0, 1], 0, elbow, color='white', alpha=0.45, lw=0)
    axes[1].fill_betweenx([elbow, 1], 0, elbow, color='white', alpha=0.45, lw=0)
    axes[1].axvline(elbow, color='orange', ls='--'); axes[1].axhline(elbow, color='orange', ls='--')
    axes[1].set_xlabel('rel_A'); axes[1].set_ylabel('rel_B')
    axes[1].set_title(f'Pair factor; pos_weight bonus only in the unshaded corner\n'
                      f'(both genes >= elbow {elbow:.3f}; override with --gate_rel when training)')
    fig.suptitle('07  Reliability table for training (reliability_factor.json)')
    savefig(fig, os.path.join(a.output_dir, '07_reliability_table.png'))
    return {'file': os.path.join(a.output_dir, 'reliability_factor.json'), **{k: table[k] for k in ('quantile', 'A', 'floor', 'elbow')},
            'g': table['g'], 'rel_centers': table['rel_centers']}


EXPERIMENTS = [('01_ceiling_surface', exp01_surface), ('02_anchor_curve', exp02_anchor),
               ('03_model_fits', exp03_fits), ('04_per_dataset_gamma', exp04_per_dataset),
               ('05_replicate_noise', exp05_noise), ('06_replicate_transfer', exp06_transfer),
               ('07_reliability_table', exp07_table)]


# ============================================================================
# MAIN
# ============================================================================
def write_json(obj, path):
    def clean(o):
        if isinstance(o, dict):
            return {str(k): clean(v) for k, v in o.items()}
        if isinstance(o, (list, tuple)):
            return [clean(v) for v in o]
        if isinstance(o, (float, np.floating)):
            return None if not np.isfinite(o) else float(o)
        if isinstance(o, np.integer):
            return int(o)
        return o
    with open(path, 'w') as f:
        json.dump(clean(obj), f, indent=2)


def main():
    a = parse_args()
    os.makedirs(a.output_dir, exist_ok=True)
    rng = np.random.default_rng(a.seed)
    with open(os.path.join(a.chunks_dir, P2_MANIFEST)) as f:
        man = json.load(f)
    T = int(man['n_datasets'])
    names = man.get('dataset_names') or [f'dataset_{t}' for t in range(T)]
    chunks = parse_chunks(a.chunks)
    stage = [n.split('_')[0] for n in names]
    rep_pairs = [(d1, d2) for d1, d2 in itertools.combinations(range(T), 2) if stage[d1] == stage[d2]]
    rel = {c: np.nan_to_num(np.load(chunk_reliability_path(a.chunks_dir, c)).astype(np.float32)) for c in chunks}
    print(f"{T} datasets, chunks {chunks} ({sum(len(r) for r in rel.values())} genes), "
          f"{len(rep_pairs)} replicate section pairs: {[(names[x], names[y]) for x, y in rep_pairs]}")

    acc = Acc(a, T, rep_pairs, {c: len(rel[c]) for c in chunks})
    blocks = [(i, j) for i in chunks for j in chunks if j <= i]
    t0 = time.time()
    for k, (i, j) in enumerate(blocks):
        C = np.load(chunk_corr_path(a.chunks_dir, i, j)).astype(np.float32)
        stream_block(acc, a, C, rel[i], rel[j], i, j, rng)
        print(f"  block ({i},{j})  {k + 1}/{len(blocks)}  {time.time() - t0:.0f}s", flush=True)
        del C

    ctx = argparse.Namespace(args=a, acc=acc, names=names, rel=rel, rng=rng, fits={},
                             anchor=acc.anchor, surf_pooled=acc.surf.sum(0))
    ctx.Q = {q: hist_quantile(ctx.surf_pooled, q, a.r_bins, a.min_count) for q in sorted(a.quantiles)}
    summary = {'chunks': chunks, 'datasets': names, 'replicate_pairs': [[names[x], names[y]] for x, y in rep_pairs],
               'settings': {k: v for k, v in vars(a).items() if k not in ('chunks_dir', 'output_dir')}}
    for name, fn in EXPERIMENTS:
        t1 = time.time()
        summary[name] = fn(ctx)
        print(f"  {name}: {time.time() - t1:.1f}s")
    write_json(summary, os.path.join(a.output_dir, 'summary.json'))

    q = ctx.args.table_quantile
    print(f"\nBest ceiling model ({pct(q)} percentile): {summary['03_model_fits'][str(q)]['best_by_aic']}")
    bf = summary['03_model_fits'][str(q)]['best_formula_by_aic']
    print(f"Best named formula: {bf['model']}  params [floor, ...] = {bf['params']}")
    print(f"Fitted power gamma: {summary['03_model_fits'][str(q)]['gamma_power']:.2f}   (textbook = 1)")
    print(f"Noise floor of the ceiling: {summary['03_model_fits'][str(q)]['noise_floor_best']:.3f}")
    print(f"Steepest rise of a gene's factor between reliability "
          f"{summary['03_model_fits']['product_shape']['steepest_rise_between']}")
    t = summary['07_reliability_table']
    print(f"Reliability table: {t['file']}  (A = {t['A']:.3f}, floor = {t['floor']:.3f}, elbow = {t['elbow']:.3f})")
    print(f"Outputs in {a.output_dir}")


if __name__ == '__main__':
    main()