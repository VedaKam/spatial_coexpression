#!/usr/bin/env python3
"""
bio_promoter_types.py  (item 3: where does sequence predict co-expression, and where does it fail?)
CPU; numpy, pandas, matplotlib.

Classifies each test gene by its core promoter (+-1 kb around the window centre) and by Polycomb targeting,
then compares the ensemble's per-gene accuracy across classes.

  CpG class (Weber et al. 2007 rule, on 500-bp windows sliding by 10 bp):
    HCP  some window has CpG o/e > 0.75 and GC > 0.55
    LCP  no window has CpG o/e > 0.48
    ICP  everything in between
  Polycomb (PRC2) target: from ChIP-Atlas target-gene tables (Suz12 / Ezh2, mm10, +-1 kb of the TSS);
    a gene is a target if it is bound in >= --prc2_frac of the experiments in any table. Or pass a plain
    one-symbol-per-line list with --prc2_list.
  Combined classes (the usual promoter biology):
    HCP, not PRC2  - mostly broadly expressed / housekeeping-like
    HCP + PRC2     - developmental regulators, Polycomb-repressed in many cells
    ICP / LCP      - mostly tissue-specific

Per-gene metrics (from the ensemble's test predictions): row_r = Pearson of the gene's predicted vs true
partner profile; top10 = top-10 partner precision; mae; true_top10_mean_r = how strong its real partners are.
Groups differ in how much co-expression structure they have, so the script also reports the group effect on
row_r after adjusting for true_top10_mean_r (linear model) - read that adjusted number, not only the raw one.

Downloads (optional, for PRC2):
  curl -L -o interp/bio/Suz12.1.tsv https://chip-atlas.dbcls.jp/data/mm10/target/Suz12.1.tsv
  curl -L -o interp/bio/Ezh2.1.tsv  https://chip-atlas.dbcls.jp/data/mm10/target/Ezh2.1.tsv
  (open the first line of each file to check it is a table with a gene column and per-experiment columns)

  python interp/bio_promoter_types.py --prc2 interp/bio/Suz12.1.tsv,interp/bio/Ezh2.1.tsv
Writes interp/bio/promoter_types/: gene_table.csv, summary.json, promoter_types.png
"""
import argparse, json, os, sys
import numpy as np
import pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bio_common as bc

ap = argparse.ArgumentParser()
ap.add_argument('--root', default='.')
ap.add_argument('--regions', default=bc.REGIONS)
ap.add_argument('--pred', default=bc.PRED)
ap.add_argument('--genes', default=bc.GENES)
ap.add_argument('--prc2', default='', help='comma-separated ChIP-Atlas target-gene TSVs (Suz12, Ezh2, ...)')
ap.add_argument('--prc2_frac', type=float, default=0.5, help='bound in at least this fraction of experiments')
ap.add_argument('--prc2_list', default='', help='alternative: text file with one PRC2-target symbol per line')
ap.add_argument('--out_dir', default='interp/bio/promoter_types')
args = ap.parse_args()
os.chdir(args.root)
os.makedirs(args.out_dir, exist_ok=True)

P, T, names = bc.load_agg(args.pred, args.genes)
R = bc.load_regions(names, args.regions)
core = bc.subregions(R)['core_pm1kb']
n = len(names)


def cpg_class(S, win=500, step=10):
    isC = (S == 1).astype(np.int32); isG = (S == 2).astype(np.int32); ok = (S < 4).astype(np.int32)
    cg = ((S[:, :-1] == 1) & (S[:, 1:] == 2)).astype(np.int32)
    cs = lambda a: np.concatenate([np.zeros((a.shape[0], 1), np.int64), np.cumsum(a, 1)], 1)
    C, G, O, CG = cs(isC), cs(isG), cs(ok), cs(cg)
    starts = np.arange(0, S.shape[1] - win + 1, step)
    nC = C[:, starts + win] - C[:, starts]; nG = G[:, starts + win] - G[:, starts]
    nO = O[:, starts + win] - O[:, starts]; nCG = CG[:, starts + win - 1] - CG[:, starts]
    gc = (nC + nG) / np.maximum(nO, 1)
    oe = nCG * nO / np.maximum(nC * nG, 1)
    hcp = ((oe > 0.75) & (gc > 0.55)).any(1)
    lcp = ~(oe > 0.48).any(1)
    return np.where(hcp, 'HCP', np.where(lcp, 'LCP', 'ICP')), oe.max(1), gc.max(1)


cls, max_oe, max_gc = cpg_class(core)
gc, oe = bc.gc_cpg(core)
tab = bc.row_metrics(P, T)
tab.insert(0, 'gene', names)
tab['cpg_class'] = cls; tab['core_gc'] = gc; tab['core_cpg_oe'] = oe

prc2 = None
if args.prc2_list:
    targets = {l.strip() for l in open(args.prc2_list) if l.strip()}
    prc2 = np.array([g in targets for g in names])
elif args.prc2:
    prc2 = np.zeros(n, bool)
    for path in args.prc2.split(','):
        df = pd.read_csv(path, sep='\t')
        gcol = df.columns[0]
        num = df.drop(columns=[gcol]).apply(pd.to_numeric, errors='coerce')
        exp_cols = [c for c in num.columns if 'average' not in c.lower() and 'string' not in c.lower()
                    and num[c].notna().any()]
        frac = (num[exp_cols].fillna(0) > 0).mean(axis=1)
        tg = set(df.loc[frac >= args.prc2_frac, gcol].astype(str).str.strip())
        hit = np.array([g in tg for g in names])
        print(f'{os.path.basename(path)}: {len(exp_cols)} experiments, {len(tg)} target genes at frac >= {args.prc2_frac};'
              f' {hit.sum()} of {n} test genes')
        prc2 |= hit
if prc2 is not None:
    tab['prc2_target'] = prc2
    tab['promoter_group'] = np.where(cls == 'HCP', np.where(prc2, 'HCP + PRC2', 'HCP, not PRC2'), 'ICP / LCP')
else:
    tab['promoter_group'] = np.where(cls == 'HCP', 'HCP', 'ICP / LCP')
tab.to_csv(os.path.join(args.out_dir, 'gene_table.csv'), index=False)

summary = {'n_genes': n, 'cpg_class_counts': tab.cpg_class.value_counts().to_dict()}
print('CpG classes:', summary['cpg_class_counts'])
if prc2 is not None:
    summary['prc2_targets'] = int(prc2.sum())
    print(f"PRC2 targets among test genes: {prc2.sum()}  (HCP share among them: "
          f"{(cls[prc2] == 'HCP').mean():.2f}; expected high - a sanity check on the PRC2 list)")


def compare(col):
    groups = sorted(tab[col].unique())
    ref = max(groups, key=lambda g: (tab[col] == g).sum())
    rows = []
    for g in groups:
        sub = tab[tab[col] == g]
        row = {'group': g, 'n': len(sub)}
        for m in ('row_r', 'top10', 'mae', 'true_top10_mean_r'):
            row[f'mean_{m}'] = float(sub[m].mean())
        if g != ref:
            d, lo, hi = bc.boot_diff(sub.row_r.values, tab[tab[col] == ref].row_r.values)
            row['row_r_minus_' + ref] = [round(d, 4), round(lo, 4), round(hi, 4)]
        rows.append(row)
    # adjusted for how strong each gene's true partners are
    ok = tab.row_r.notna() & tab.true_top10_mean_r.notna()
    X = pd.get_dummies(tab.loc[ok, col]).drop(columns=[ref]).astype(float)
    X['true_strength'] = tab.loc[ok, 'true_top10_mean_r']
    X1 = np.column_stack([np.ones(ok.sum()), X.values])
    y = tab.loc[ok, 'row_r'].values
    beta, *_ = np.linalg.lstsq(X1, y, rcond=None)
    rng = np.random.default_rng(0); bs = []
    for _ in range(1000):
        i = rng.integers(0, len(y), len(y))
        bs.append(np.linalg.lstsq(X1[i], y[i], rcond=None)[0])
    bs = np.array(bs)
    adj = {c: [round(float(beta[k + 1]), 4), round(float(np.percentile(bs[:, k + 1], 2.5)), 4),
               round(float(np.percentile(bs[:, k + 1], 97.5)), 4)] for k, c in enumerate(X.columns)}
    return {'reference': ref, 'groups': rows, 'adjusted_row_r_effect_vs_reference': adj}


pd.set_option('display.width', 200)
for col in ['cpg_class', 'promoter_group']:
    res = compare(col)
    summary[col] = res
    print(f'\n{col} (reference group: {res["reference"]})')
    print(pd.DataFrame(res['groups']).round(4).to_string(index=False))
    print('adjusted for true-partner strength, effect on row_r vs reference [95% CI]:', res['adjusted_row_r_effect_vs_reference'])

# pair level: aggregated r within class combinations
iu = np.triu_indices(n, 1)
g = tab.promoter_group.values
p, t = P[iu], T[iu]
pair_rows = []
for a in sorted(set(g)):
    for b in sorted(set(g)):
        if a > b:
            continue
        m = ((g[iu[0]] == a) & (g[iu[1]] == b)) | ((g[iu[0]] == b) & (g[iu[1]] == a))
        m &= np.isfinite(p) & np.isfinite(t)
        if m.sum() > 1000:
            pair_rows.append({'pair_type': f'{a} x {b}', 'n_pairs': int(m.sum()),
                              'pearson_pred_true': float(np.corrcoef(p[m], t[m])[0, 1]),
                              'mean_true_r': float(t[m].mean()), 'mean_pred_r': float(p[m].mean())})
summary['pair_level'] = pair_rows
print('\npair level:'); print(pd.DataFrame(pair_rows).round(4).to_string(index=False))
json.dump(summary, open(os.path.join(args.out_dir, 'summary.json'), 'w'), indent=2, default=str)

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
grp = sorted(tab.promoter_group.unique())
fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
ax[0].boxplot([tab.loc[tab.promoter_group == k, 'row_r'].dropna() for k in grp], showfliers=False)
ax[0].set_ylabel('per-gene r (predicted vs true partners)'); ax[0].set_title('Accuracy by promoter group', fontsize=10)
ax[1].boxplot([tab.loc[tab.promoter_group == k, 'true_top10_mean_r'].dropna() for k in grp], showfliers=False)
ax[1].set_ylabel('mean true r of top-10 real partners'); ax[1].set_title('How much co-expression structure each group has', fontsize=10)
for a in ax:
    a.set_xticks(range(1, len(grp) + 1)); a.set_xticklabels(grp, fontsize=8)
fig.tight_layout(); fig.savefig(os.path.join(args.out_dir, 'promoter_types.png'), dpi=150)
print('saved', args.out_dir)
