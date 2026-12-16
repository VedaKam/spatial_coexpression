#!/usr/bin/env python3
"""
bio_go.py  (item 4: are each gene's predicted partners functionally related to it?)   CPU; numpy, pandas, matplotlib

For each annotated test gene, takes its 10 highest-predicted partners among the other annotated test genes
and counts how many share at least one specific GO Biological Process term with it. Compares with:
  expected    the exact chance rate (fraction of all other annotated genes that share a term with it)
  true top-10 the 10 partners with the highest TRUE co-expression (a ceiling from the data itself)
  bottom-10   the 10 lowest-predicted partners (should be at or below chance)
  baseline    optional: the phase-1 baseline model's predictions, same rule
"Specific" terms = BP terms annotated to between --min_size and --max_size of the annotated test genes,
so very broad terms (e.g. "biological process", "regulation of transcription") do not count as sharing.
Also lists the GO terms most over-represented among predicted partner pairs.

Reported: mean share rate and enrichment over chance with a 95% bootstrap interval over genes, and a sign-test
count (how many genes beat their own chance rate). Paralogs share GO terms, so read this together with the
gene-family check.

Downloads:
  curl -L -o interp/bio/mgi.gaf.gz https://current.geneontology.org/annotations/mgi.gaf.gz
  curl -L -o interp/bio/go-basic.obo https://purl.obolibrary.org/obo/go/go-basic.obo     (term names; optional)

  python interp/bio_go.py [--baseline results/baseline_test_evaluation/baseline_pred_partial.npz]
Writes interp/bio/go/: summary.json, per_gene.csv, top_terms.csv, go.png
"""
import argparse, gzip, json, os, sys
import numpy as np
import pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bio_common as bc

ap = argparse.ArgumentParser()
ap.add_argument('--root', default='.')
ap.add_argument('--gaf', default='interp/bio/mgi.gaf.gz')
ap.add_argument('--obo', default='interp/bio/go-basic.obo')
ap.add_argument('--pred', default=bc.PRED)
ap.add_argument('--genes', default=bc.GENES)
ap.add_argument('--baseline', default='', help='npz with pred_r (n x n x tracks) for the baseline model')
ap.add_argument('--k', type=int, default=10)
ap.add_argument('--min_size', type=int, default=3)
ap.add_argument('--max_size', type=int, default=200)
ap.add_argument('--no_iea', action='store_true', help='drop electronic (IEA) annotations')
ap.add_argument('--agg', default=bc.AGG, help='aggregated P/T npz; pass interp/bio/agg_pred_true_clean.npz to score clean pairs only')
ap.add_argument('--out_dir', default='interp/bio/go')
args = ap.parse_args()
os.chdir(args.root)
os.makedirs(args.out_dir, exist_ok=True)

if args.agg != bc.AGG and not os.path.exists(args.agg):
    raise SystemExit(f'missing {args.agg}; run interp/bio_confounds.py first')
P, T, names = bc.load_agg(args.pred, args.genes, cache=args.agg)
n = len(names)

# ---- GO annotations (Biological Process)
if not os.path.exists(args.gaf):
    raise SystemExit(f'missing {args.gaf}; download it with the curl command in this file\'s header')
ann = {}
op = gzip.open if args.gaf.endswith('.gz') else open
with op(args.gaf, 'rt') as f:
    for line in f:
        if line.startswith('!'):
            continue
        c = line.rstrip('\n').split('\t')
        if len(c) < 9 or c[8] != 'P' or 'NOT' in c[3]:
            continue
        if args.no_iea and c[6] == 'IEA':
            continue
        ann.setdefault(c[2].strip(), set()).add(c[4])
term_names = {}
if os.path.exists(args.obo):
    tid = None
    for line in open(args.obo):
        if line.startswith('id: GO:'):
            tid = line[4:].strip()
        elif line.startswith('name: ') and tid:
            term_names[tid] = line[6:].strip(); tid = None

has = [ann.get(g, set()) for g in names]
cnt = {}
for s in has:
    for t in s:
        cnt[t] = cnt.get(t, 0) + 1
terms = sorted(t for t, c in cnt.items() if args.min_size <= c <= args.max_size)
tix = {t: k for k, t in enumerate(terms)}
G = np.zeros((n, len(terms)), np.float32)
for i, s in enumerate(has):
    for t in s:
        if t in tix:
            G[i, tix[t]] = 1
A = np.where(G.sum(1) > 0)[0]
print(f'{len(A)} of {n} test genes have >= 1 specific BP term ({len(terms)} terms of size {args.min_size}-{args.max_size})')
Ga = G[A]
share = (Ga @ Ga.T) > 0
np.fill_diagonal(share, False)
na = len(A)


def partner_share(M, k=args.k, lowest=False):
    Ma = M[np.ix_(A, A)].astype(np.float64)
    np.fill_diagonal(Ma, np.nan)
    rate = np.full(na, np.nan)
    for i in range(na):
        v = Ma[i]; ok = np.where(np.isfinite(v))[0]
        if len(ok) < k:
            continue
        sel = ok[np.argsort(v[ok])[:k]] if lowest else ok[np.argsort(-v[ok])[:k]]
        rate[i] = share[i, sel].mean()
    return rate


valid = np.isfinite(P[np.ix_(A, A)])            # partners actually available (all of them unless --agg masks pairs)
np.fill_diagonal(valid, False)
expected = (share & valid).sum(1) / np.maximum(valid.sum(1), 1)
res = {'predicted_top10': partner_share(P), 'true_top10': partner_share(T), 'predicted_bottom10': partner_share(P, lowest=True)}
if args.baseline:
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        Bp = np.nanmean(np.load(args.baseline)['pred_r'], -1)
    np.fill_diagonal(Bp, np.nan)
    Bp[~np.isfinite(P)] = np.nan
    res['baseline_top10'] = partner_share(Bp)

rng = np.random.default_rng(0)
summary = {'n_annotated': int(na), 'n_terms': len(terms), 'expected_mean': float(expected.mean()), 'conditions': {}}
per_gene = pd.DataFrame({'gene': [names[i] for i in A], 'expected': expected})
print(f'chance (expected share rate): {expected.mean():.3f}')
for lab, r in res.items():
    ok = np.isfinite(r)
    obs, exp_ = r[ok], expected[ok]
    bs = []
    for _ in range(2000):
        i = rng.integers(0, ok.sum(), ok.sum())
        bs.append(obs[i].mean() / exp_[i].mean())
    better, worse = int((obs > exp_).sum()), int((obs < exp_).sum())
    summary['conditions'][lab] = {'n_genes': int(ok.sum()), 'mean_share': float(obs.mean()),
                                  'enrichment_over_chance': float(obs.mean() / exp_.mean()),
                                  'enrichment_ci95': [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))],
                                  'genes_above_chance': better, 'genes_below_chance': worse}
    per_gene[lab] = r
    c = summary['conditions'][lab]
    print(f"{lab:20s} share {c['mean_share']:.3f} | {c['enrichment_over_chance']:.2f}x chance "
          f"[{c['enrichment_ci95'][0]:.2f}, {c['enrichment_ci95'][1]:.2f}] | genes above / below chance {better} / {worse}")
per_gene.to_csv(os.path.join(args.out_dir, 'per_gene.csv'), index=False)

# ---- which terms are over-represented among predicted partner pairs
Ma = P[np.ix_(A, A)].astype(np.float64); np.fill_diagonal(Ma, np.nan)
obs_t = np.zeros(len(terms)); exp_t = np.zeros(len(terms))
size_a = Ga.sum(0)
for i in range(na):
    v = Ma[i]; ok = np.where(np.isfinite(v))[0]
    sel = ok[np.argsort(-v[ok])[:args.k]]
    obs_t += Ga[i] * Ga[sel].sum(0)
    exp_t += Ga[i] * args.k * (size_a - 1) / (na - 1)
tt = pd.DataFrame({'term': terms, 'name': [term_names.get(t, '') for t in terms], 'genes': size_a.astype(int),
                   'partner_pairs_sharing': obs_t.astype(int), 'expected': exp_t, 'ratio': obs_t / np.maximum(exp_t, 1e-9)})
tt = tt[tt.partner_pairs_sharing >= 10].sort_values(['ratio', 'partner_pairs_sharing'], ascending=False)
tt.to_csv(os.path.join(args.out_dir, 'top_terms.csv'), index=False)
summary['top_terms'] = tt.head(25).round(2).to_dict('records')
pd.set_option('display.width', 200)
print('\nGO terms most over-represented among predicted top-10 partner pairs (>= 10 pairs):')
print(tt.head(25).round(2).to_string(index=False))
json.dump(summary, open(os.path.join(args.out_dir, 'summary.json'), 'w'), indent=2)

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
labs = ['predicted_bottom10'] + (['baseline_top10'] if 'baseline_top10' in res else []) + ['predicted_top10', 'true_top10']
v = [summary['conditions'][l]['enrichment_over_chance'] for l in labs]
ci = np.array([summary['conditions'][l]['enrichment_ci95'] for l in labs])
fig, ax = plt.subplots(figsize=(7, 4))
ax.bar(range(len(labs)), v, yerr=[np.array(v) - ci[:, 0], ci[:, 1] - np.array(v)], capsize=4, color='#4A6FA5')
ax.axhline(1, color='k', lw=0.8, ls='--'); ax.text(len(labs) - 0.5, 1.02, 'chance', fontsize=8, ha='right')
ax.set_xticks(range(len(labs))); ax.set_xticklabels([l.replace('_', ' ') for l in labs], fontsize=8)
ax.set_ylabel('GO BP sharing, fold over chance'); ax.set_title('Do partners share specific GO terms?', fontsize=10)
fig.tight_layout(); fig.savefig(os.path.join(args.out_dir, 'go.png'), dpi=150)
print('saved', args.out_dir)
