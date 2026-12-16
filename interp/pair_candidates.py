#!/usr/bin/env python3
"""
pair_candidates.py  (shortlist gene pairs for the base-level forward-pass / backprop analysis)
CPU; numpy, pandas. Run bio_confounds.py first (it writes the clean pair mask).

A good pair for explaining the model at the DNA level:
  - is a confident hit: the two genes are in each other's predicted top-k AND the true r is high
  - shares a specific GO Biological Process term (3-200 test genes), so there is a biological reason to co-express
  - is clean: different chromosomes (no shared DNA in the input windows), not the same name family,
    neither gene seen in training/validation (pairs masked out in agg_pred_true_clean.npz)

For each candidate pair the table also gives a contrast partner for gene A: a gene with the same CpG class as B,
on another chromosome, with low true and low predicted r to A. Attributions on A->B minus A->contrast separate
'what makes A and B look alike' from 'what makes A a CpG-island promoter'.

  python interp/pair_candidates.py            (from ~/thesis_interp)
Writes interp/bio/pair_candidates.csv (ranked) and prints the top 25.
"""
import argparse, gzip, os, sys
import numpy as np
import pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bio_common as bc

ap = argparse.ArgumentParser()
ap.add_argument('--root', default='.')
ap.add_argument('--clean', default='interp/bio/agg_pred_true_clean.npz')
ap.add_argument('--annot', default='data/test_gene_coordinates.csv')
ap.add_argument('--gaf', default='interp/bio/mgi.gaf.gz')
ap.add_argument('--obo', default='interp/bio/go-basic.obo')
ap.add_argument('--promoters', default='interp/bio/promoter_types/gene_table.csv')
ap.add_argument('--modules', default='data/DataS4_E16mouseEmbryo_nodeLabels_PCC0_4_clustPow2.csv')
ap.add_argument('--k', type=int, default=10, help='mutual predicted top-k (ranked among clean partners)')
ap.add_argument('--true_pct', type=float, default=95, help='true r must be above this percentile of clean pairs')
ap.add_argument('--min_size', type=int, default=3)
ap.add_argument('--max_size', type=int, default=200)
ap.add_argument('--out', default='interp/bio/pair_candidates.csv')
args = ap.parse_args()
os.chdir(args.root)
if not os.path.exists(args.clean):
    raise SystemExit(f'missing {args.clean}; run interp/bio_confounds.py first')

d = np.load(args.clean, allow_pickle=True)
P, T, names = d['P'].astype(np.float64), d['T'].astype(np.float64), [str(x) for x in d['names']]
n = len(names)
ok = np.isfinite(P) & np.isfinite(T)

an = pd.read_csv(args.annot)
an['gene_name'] = an['gene_name'].astype(str).str.strip()
an = an.drop_duplicates('gene_name').set_index('gene_name')
chrom = np.array([str(an['Chr'].get(g, '?')) for g in names])

# ---- ranks among clean partners (1 = strongest)
def ranks(M):
    R = np.full((n, n), np.nan)
    for i in range(n):
        j = np.where(ok[i])[0]
        R[i, j[np.argsort(-M[i, j])]] = np.arange(1, len(j) + 1)
    return R
Rp, Rt = ranks(P), ranks(T)
t_cut = np.percentile(T[ok], args.true_pct)

# ---- GO BP terms
ann = {}
op = gzip.open if args.gaf.endswith('.gz') else open
with op(args.gaf, 'rt') as f:
    for line in f:
        if line.startswith('!'):
            continue
        c = line.rstrip('\n').split('\t')
        if len(c) >= 9 and c[8] == 'P' and 'NOT' not in c[3]:
            ann.setdefault(c[2].strip(), set()).add(c[4])
tname = {}
if os.path.exists(args.obo):
    tid = None
    for line in open(args.obo):
        if line.startswith('id: GO:'):
            tid = line[4:].strip()
        elif line.startswith('name: ') and tid:
            tname[tid] = line[6:].strip(); tid = None
has = [ann.get(g, set()) for g in names]
size = {}
for s in has:
    for t in s:
        size[t] = size.get(t, 0) + 1
spec = [{t for t in s if args.min_size <= size[t] <= args.max_size} for s in has]

# ---- side tables
cpg = {}
if os.path.exists(args.promoters):
    pt = pd.read_csv(args.promoters)
    cpg = dict(zip(pt['gene'].astype(str), pt['cpg_class']))
mod = {}
if os.path.exists(args.modules):
    mt = pd.read_csv(args.modules)
    mod = dict(zip(mt['name'].astype(str).str.strip(), mt['community_label']))

# ---- candidates
iu = np.triu_indices(n, 1)
sel = ok[iu] & (Rp[iu] <= args.k) & (Rp.T[iu] <= args.k) & (T[iu] >= t_cut) & (chrom[iu[0]] != chrom[iu[1]])
rows = []
for a, b in zip(iu[0][sel], iu[1][sel]):
    shared = spec[a] & spec[b]
    if not shared:
        continue
    st = sorted(shared, key=lambda t: size[t])
    ca = cpg.get(names[b])
    # contrast partner for A: same CpG class as B, other chromosome, both true and predicted r in A's bottom half
    pool = [j for j in np.where(ok[a])[0] if j != b and chrom[j] != chrom[a] and cpg.get(names[j]) == ca
            and Rp[a, j] > ok[a].sum() / 2 and Rt[a, j] > ok[a].sum() / 2]
    con = min(pool, key=lambda j: P[a, j]) if pool else None
    rows.append({
        'gene_a': names[a], 'gene_b': names[b], 'chr_a': chrom[a], 'chr_b': chrom[b],
        'true_r': round(T[a, b], 3), 'pred_r': round(P[a, b], 3),
        'true_rank_ab': int(Rt[a, b]), 'true_rank_ba': int(Rt[b, a]),
        'pred_rank_ab': int(Rp[a, b]), 'pred_rank_ba': int(Rp[b, a]),
        'cpg_a': cpg.get(names[a], ''), 'cpg_b': ca or '',
        'module_a': mod.get(names[a], ''), 'module_b': mod.get(names[b], ''),
        'n_shared_terms': len(st), 'smallest_term_size': size[st[0]],
        'shared_terms': '; '.join(f'{tname.get(t, t)} ({size[t]})' for t in st[:5]),
        'contrast_for_a': names[con] if con is not None else '',
        'contrast_true_r': round(T[a, con], 3) if con is not None else np.nan,
        'contrast_pred_r': round(P[a, con], 3) if con is not None else np.nan,
    })
tab = pd.DataFrame(rows)
if tab.empty:
    raise SystemExit(f'no pairs pass; try --k 20 or --true_pct 90')
# rank: most specific shared term first, then the sum of predicted ranks, then true r
tab['score'] = tab.pred_rank_ab + tab.pred_rank_ba
tab = tab.sort_values(['smallest_term_size', 'score', 'true_r'], ascending=[True, True, False]).drop(columns='score')
tab.to_csv(args.out, index=False)
print(f'{len(tab)} candidate pairs (mutual predicted top-{args.k} among clean partners, true r >= {t_cut:.3f} '
      f'[{args.true_pct:.0f}th pct], different chromosomes, shared GO BP term of size {args.min_size}-{args.max_size})')
pd.set_option('display.width', 250); pd.set_option('display.max_colwidth', 70)
print(tab.head(25)[['gene_a', 'gene_b', 'chr_a', 'chr_b', 'true_r', 'pred_r', 'pred_rank_ab', 'pred_rank_ba',
                    'cpg_a', 'cpg_b', 'module_a', 'module_b', 'shared_terms', 'contrast_for_a']].to_string(index=False))
print('saved', args.out)
