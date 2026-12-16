#!/usr/bin/env python3
"""
bio_motifs.py  (item 1: do predicted co-expressed pairs share TF motifs?)   CPU; numpy, pandas, matplotlib

For every test gene, scans each sequence region with all JASPAR 2024 CORE vertebrate motifs (both strands,
hit = relative PWM score >= 0.85) and builds a motif profile = log(1 + hits) per motif. Two genes' motif
similarity = Pearson correlation of their profiles after each motif's counts are regressed on the gene's
GC fraction and CpG o/e (so GC-rich promoters do not look alike just from base composition).

Regions (all relative to the window centre; see bio_common.subregions):
  model_0_to_8kb    the windows the model relies on (main analysis)
  core_pm1kb        core promoter, +-1 kb
  mirror_-8_to_0kb  same size on the other side of the centre
  distal_100kb      8 kb starting 100 kb away (negative control: should show little or nothing)

Tests per region, over all test pairs (i < j):
  corr(motif sim, predicted r), corr(motif sim, true r)                         (Spearman)
  partial corr(motif sim, predicted r | true r, pair GC and CpG)  with a 95% bootstrap interval over genes
  the same partial corr with motif profiles shuffled across genes (null; should be ~0)
  mean predicted and true r by motif-similarity decile
Plus, for the model region: which motifs track predicted and true co-expression most (exact per-motif
correlation of z_i * z_j with r over all pairs).

How to read it: a positive partial correlation whose interval excludes 0 (and a null near 0) means the model
predicts higher co-expression for motif-similar pairs beyond what true co-expression and GC explain, i.e. it
uses motif-like promoter content. corr(motif sim, true r) says whether that content relates to real
co-expression. Correlational only. Run the neighbour / gene-family checks before interpreting.

Inputs: interp/bio/regions.npz (extract_regions.py), predictions.npz, test_genes.csv, and the JASPAR file:
  curl -L -o interp/bio/JASPAR2024_CORE_vertebrates_non-redundant_pfms_jaspar.txt \
    https://jaspar.elixir.no/download/data/2024/CORE/JASPAR2024_CORE_vertebrates_non-redundant_pfms_jaspar.txt

  python interp/bio_motifs.py            (from ~/thesis_interp; ~5-15 min on a laptop CPU)
Writes interp/bio/motifs/: summary.json, motif_drivers.csv, deciles.csv, motif_counts_<region>.npz, motifs.png
"""
import argparse, json, os, re, sys, time
import numpy as np
import pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bio_common as bc

ap = argparse.ArgumentParser()
ap.add_argument('--root', default='.')
ap.add_argument('--jaspar', default='interp/bio/JASPAR2024_CORE_vertebrates_non-redundant_pfms_jaspar.txt')
ap.add_argument('--regions', default=bc.REGIONS)
ap.add_argument('--pred', default=bc.PRED)
ap.add_argument('--genes', default=bc.GENES)
ap.add_argument('--thr', type=float, default=0.85, help='relative PWM score for a hit')
ap.add_argument('--boot', type=int, default=100)
ap.add_argument('--null', type=int, default=20)
ap.add_argument('--out_dir', default='interp/bio/motifs')
args = ap.parse_args()
os.chdir(args.root)
os.makedirs(args.out_dir, exist_ok=True)


def load_jaspar(path):
    motifs, name, rows = [], None, []
    for line in open(path):
        line = line.strip()
        if not line:
            continue
        if line.startswith('>'):
            if name and len(rows) == 4:
                motifs.append((name, np.array(rows, float)))
            name, rows = line[1:].strip(), []
        else:
            body = line.split('[', 1)[1] if '[' in line else line[1:]
            rows.append([float(x) for x in re.findall(r'-?\d+(?:\.\d+)?', body)])
    if name and len(rows) == 4:
        motifs.append((name, np.array(rows, float)))
    return motifs


if not os.path.exists(args.jaspar):
    raise SystemExit(f'missing {args.jaspar}; download it with the curl command in this file\'s header')
motifs = load_jaspar(args.jaspar)
print(f'{len(motifs)} JASPAR motifs')

P, T, names = bc.load_agg(args.pred, args.genes)
R = bc.load_regions(names, args.regions)
regions = bc.subregions(R)
n = len(names)

# background base frequencies from all sequence we scan
allseq = np.concatenate([s.ravel() for s in regions.values()])
bg = np.array([(allseq == k).mean() for k in range(4)]); bg = bg / bg.sum()
Wmax = max(m.shape[1] for _, m in motifs)
weights = np.zeros((len(motifs), 4, Wmax), np.float32)
lo = np.zeros(len(motifs), np.float32); hi = np.zeros(len(motifs), np.float32)
for k, (_, cnt) in enumerate(motifs):
    freq = (cnt + 0.8 * bg[:, None]) / (cnt.sum(0, keepdims=True) + 0.8)
    lod = np.log2(freq / bg[:, None])
    weights[k, :, :lod.shape[1]] = lod
    lo[k], hi[k] = lod.min(0).sum(), lod.max(0).sum()
Wf = weights.reshape(len(motifs), -1).T.copy()                 # (4*Wmax, M), channel-major
Wr = weights[:, ::-1, ::-1].reshape(len(motifs), -1).T.copy()  # reverse complement (ACGT: complement = reversed channels)
rng_s = (hi - lo)
EYE = np.eye(5, dtype=np.float32)[:, :4]                       # N (code 4) -> all zeros


def scan(S, gb=8, mb=256):
    """Hits per gene per motif: max over strands of relative score >= thr, counted over positions."""
    from numpy.lib.stride_tricks import sliding_window_view
    counts = np.zeros((S.shape[0], len(motifs)), np.float32)
    for i in range(0, S.shape[0], gb):
        X = EYE[S[i:i + gb]].transpose(0, 2, 1)                 # (g, 4, L)
        win = sliding_window_view(X, Wmax, axis=2)             # (g, 4, L-W+1, W)
        win = np.ascontiguousarray(win.transpose(0, 2, 1, 3)).reshape(-1, 4 * Wmax)   # (g*(L-W+1), 4W)
        npos = X.shape[2] - Wmax + 1
        for j in range(0, len(motifs), mb):
            sl = slice(j, j + mb)
            thr_abs = lo[sl] + args.thr * rng_s[sl]
            hit = (win @ Wf[:, sl] >= thr_abs) | (win @ Wr[:, sl] >= thr_abs)
            counts[i:i + gb, sl] = hit.reshape(-1, npos, hit.shape[1]).sum(1)
    return counts


def similarity(counts, gc, oe):
    Fm = np.log1p(counts.astype(np.float64))
    keep = Fm.std(0) > 0
    Fm = Fm[:, keep]
    X = np.column_stack([gc, oe, gc ** 2])
    Fm = np.column_stack([bc.residualize(Fm[:, k], X) for k in range(Fm.shape[1])])
    Z = (Fm - Fm.mean(0)) / (Fm.std(0) + 1e-9)               # z-score each motif across genes
    Zr = Z - Z.mean(1, keepdims=True)
    Zr /= np.linalg.norm(Zr, axis=1, keepdims=True) + 1e-12
    S = Zr @ Zr.T
    np.fill_diagonal(S, np.nan)
    return S, Z, np.where(keep)[0]


def pair_tests(S, gc, oe, rng):
    iu = np.triu_indices(n, 1)
    m, p, t = S[iu], P[iu], T[iu]
    cov = np.column_stack([gc[iu[0]] + gc[iu[1]], np.abs(gc[iu[0]] - gc[iu[1]]),
                           oe[iu[0]] + oe[iu[1]], np.abs(oe[iu[0]] - oe[iu[1]])])
    ok = np.isfinite(m) & np.isfinite(p) & np.isfinite(t)
    m, p, t, cov = m[ok], p[ok], t[ok], cov[ok]
    out = {'n_pairs': int(ok.sum()),
           'spearman_motif_vs_pred': bc.spearman(m, p),
           'spearman_motif_vs_true': bc.spearman(m, t),
           'partial_motif_vs_pred_given_true_gc': bc.partial_corr(m, p, np.column_stack([t, cov])),
           'partial_motif_vs_true_given_gc': bc.partial_corr(m, t, cov)}
    # bootstrap over genes
    bs_p, bs_t = [], []
    gidx = np.arange(n)
    for _ in range(args.boot):
        idx = rng.choice(gidx, n)
        a, b = np.triu_indices(n, 1)
        a, b = idx[a], idx[b]
        keep = a != b
        a, b = a[keep][::4], b[keep][::4]                  # thin for speed; still ~650k pairs
        mm, pp, tt = S[a, b], P[a, b], T[a, b]
        cc = np.column_stack([gc[a] + gc[b], np.abs(gc[a] - gc[b]), oe[a] + oe[b], np.abs(oe[a] - oe[b])])
        k = np.isfinite(mm) & np.isfinite(pp) & np.isfinite(tt)
        bs_p.append(bc.partial_corr(mm[k], pp[k], np.column_stack([tt[k], cc[k]])))
        bs_t.append(bc.partial_corr(mm[k], tt[k], cc[k]))
    out['partial_pred_ci95'] = [float(np.percentile(bs_p, 2.5)), float(np.percentile(bs_p, 97.5))]
    out['partial_true_ci95'] = [float(np.percentile(bs_t, 2.5)), float(np.percentile(bs_t, 97.5))]
    # null: shuffle motif profiles across genes
    nul = []
    for _ in range(args.null):
        perm = rng.permutation(n)
        mm = S[perm][:, perm][iu][ok]
        nul.append(bc.partial_corr(mm, p, np.column_stack([t, cov])))
    out['null_partial_pred_mean'] = float(np.mean(nul)); out['null_partial_pred_max_abs'] = float(np.max(np.abs(nul)))
    # deciles
    q = np.quantile(m, np.linspace(0, 1, 11))
    dec = np.clip(np.searchsorted(q, m, side='right') - 1, 0, 9)
    out['deciles'] = [{'decile': int(d + 1), 'mean_pred_r': float(p[dec == d].mean()),
                       'mean_true_r': float(t[dec == d].mean()), 'n': int((dec == d).sum())} for d in range(10)]
    return out


def motif_drivers(Z, keep_idx):
    """Exact Pearson over pairs i<j between z_ik*z_jk and r_ij, for every motif k, for predicted and true r."""
    npair = n * (n - 1) / 2
    S1, S2, S4 = Z.sum(0), (Z ** 2).sum(0), (Z ** 4).sum(0)
    mx = (S1 ** 2 - S2) / 2 / npair
    vx = (S2 ** 2 - S4) / 2 / npair - mx ** 2
    res = {}
    for lab, M in (('pred', P), ('true', T)):
        iu = np.triu_indices(n, 1); v = M[iu]; v = v[np.isfinite(v)]
        M0 = np.nan_to_num(M, nan=0.0).astype(np.float64)
        sxy = (Z * (M0 @ Z)).sum(0) / 2
        res[lab] = (sxy / npair - mx * v.mean()) / np.sqrt(vx * v.var())
    df = pd.DataFrame({'motif': [motifs[k][0] for k in keep_idx], 'r_with_pred': res['pred'], 'r_with_true': res['true']})
    return df.sort_values('r_with_pred', ascending=False)


rng = np.random.default_rng(0)
summary = {'n_genes': n, 'n_motifs': len(motifs), 'threshold': args.thr, 'regions': {}}
dec_rows = []
for rname, S_seq in regions.items():
    t0 = time.time()
    counts = scan(S_seq)
    gc, oe = bc.gc_cpg(S_seq)
    np.savez_compressed(os.path.join(args.out_dir, f'motif_counts_{rname}.npz'), counts=counts, gc=gc, cpg_oe=oe,
                        motifs=np.array([m[0] for m in motifs]), names=np.array(names))
    Sm, Z, keep_idx = similarity(counts, gc, oe)
    res = pair_tests(Sm, gc, oe, rng)
    res['mean_hits_per_gene'] = float(counts.sum(1).mean())
    summary['regions'][rname] = res
    for d in res['deciles']:
        dec_rows.append(dict(region=rname, **d))
    print(f"{rname:18s} hits/gene {res['mean_hits_per_gene']:7.0f} | Spearman motif~pred {res['spearman_motif_vs_pred']:+.3f}"
          f" motif~true {res['spearman_motif_vs_true']:+.3f} | partial motif~pred|true,GC "
          f"{res['partial_motif_vs_pred_given_true_gc']:+.3f} [{res['partial_pred_ci95'][0]:+.3f}, {res['partial_pred_ci95'][1]:+.3f}]"
          f" (null max |{res['null_partial_pred_max_abs']:.3f}|) | partial motif~true|GC "
          f"{res['partial_motif_vs_true_given_gc']:+.3f}  ({time.time() - t0:.0f}s)", flush=True)
    if rname == 'model_0_to_8kb':
        drv = motif_drivers(Z, keep_idx)
        drv.to_csv(os.path.join(args.out_dir, 'motif_drivers.csv'), index=False)
        summary['top_motifs_pred'] = drv.head(15).round(4).to_dict('records')
        print('\nmotifs whose shared presence tracks predicted co-expression most (model region):')
        print(drv.head(15).round(4).to_string(index=False))

json.dump(summary, open(os.path.join(args.out_dir, 'summary.json'), 'w'), indent=2)
dec = pd.DataFrame(dec_rows); dec.to_csv(os.path.join(args.out_dir, 'deciles.csv'), index=False)

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
fig, ax = plt.subplots(1, 2, figsize=(13, 4.5))
for rname in regions:
    d = dec[dec.region == rname]
    ax[0].plot(d.decile, d.mean_pred_r, marker='o', label=rname)
ax[0].set_xlabel('motif-similarity decile (GC-adjusted)'); ax[0].set_ylabel('mean predicted r'); ax[0].legend(fontsize=8)
ax[0].set_title('Predicted co-expression by motif similarity', fontsize=10)
lab = list(regions); x = np.arange(len(lab))
v = [summary['regions'][r]['partial_motif_vs_pred_given_true_gc'] for r in lab]
ci = np.array([summary['regions'][r]['partial_pred_ci95'] for r in lab])
ax[1].bar(x, v, yerr=[np.array(v) - ci[:, 0], ci[:, 1] - np.array(v)], capsize=4, color='#4A6FA5')
ax[1].axhline(0, color='k', lw=0.8); ax[1].set_xticks(x); ax[1].set_xticklabels(lab, fontsize=8, rotation=15)
ax[1].set_title('Partial corr: motif similarity vs prediction | true r, GC', fontsize=10)
fig.tight_layout(); fig.savefig(os.path.join(args.out_dir, 'motifs.png'), dpi=150)
print('saved', args.out_dir)
