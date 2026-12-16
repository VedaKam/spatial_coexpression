#!/usr/bin/env python3
"""
bio_confounds.py  (signal checks: is the result driven by neighbouring genes, gene families or duplicated genes?)
CPU; numpy, pandas.

Re-scores the final ensemble's test predictions after removing pairs that could be predicted without reading
regulatory sequence:
  overlap      both genes on the same chromosome with TSSs < 524,288 bp apart: their Borzoi windows share DNA
  near         same chromosome, < 2 Mb (same broad chromatin neighbourhood)
  family       same gene family by name (heuristic, see family_key): Rpl/Rps, Pcdhg*, Hox*, Tub*, Zfp*, ...
  dup genes    test genes whose symbol also appears in a training or validation chunk (rows and columns dropped)

For each subset: Pearson r of predicted vs true over its pairs, per-gene top-10 partner precision (partners limited
to the subset), and mean true / predicted r. The 'clean' subset removes overlap + near + family pairs and dup genes;
its r has a 95% bootstrap interval over genes, next to the same interval for all pairs.

Also writes interp/bio/agg_pred_true_clean.npz (excluded pairs set to NaN) so the GO check can be rerun on clean
pairs:  python interp/bio_go.py --agg interp/bio/agg_pred_true_clean.npz --out_dir interp/bio/go_clean

Coordinates: data/test_gene_coordinates.csv (GRCm39; chromosome and TSS are all this needs; the
small coordinate shifts from mm10 do not matter at these distances).

  python interp/bio_confounds.py            (from ~/thesis_interp)
Writes interp/bio/confounds/: summary.json, subsets.csv, families.csv
"""
import argparse, glob, json, os, re, sys
import numpy as np
import pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bio_common as bc

ap = argparse.ArgumentParser()
ap.add_argument('--root', default='.')
ap.add_argument('--pred', default=bc.PRED)
ap.add_argument('--genes', default=bc.GENES)
ap.add_argument('--annot', default='data/test_gene_coordinates.csv')
ap.add_argument('--mappings', default='chunk_gene_mappings')
ap.add_argument('--train_chunks', default='0-17', help='chunks whose genes count as seen (train 0-16 + val 17)')
ap.add_argument('--overlap_bp', type=int, default=524_288)
ap.add_argument('--near_bp', type=int, default=2_000_000)
ap.add_argument('--boot', type=int, default=200)
ap.add_argument('--out_dir', default='interp/bio/confounds')
args = ap.parse_args()
os.chdir(args.root)
os.makedirs(args.out_dir, exist_ok=True)

P, T, names = bc.load_agg(args.pred, args.genes)
n = len(names)

# ---- coordinates
an = pd.read_csv(args.annot)
gcol = 'gene_name' if 'gene_name' in an.columns else ('Gene' if 'Gene' in an.columns else an.columns[0])
an[gcol] = an[gcol].astype(str).str.strip()
an = an.drop_duplicates(gcol).set_index(gcol)
chrom = np.array([an['Chr'].get(g, '?') for g in names])
tss = np.array([float(an['TSS'].get(g, np.nan)) for g in names])
print(f'coordinates found for {(chrom != "?").sum()} / {n} test genes')


# ---- families (name heuristic; deliberately broad, so the clean set errs on the strict side)
def family_key(g):
    if re.fullmatch(r'Gm\d+', g) or 'Rik' in g or re.fullmatch(r'[A-Z]{2}\d+', g):
        return None                                   # unnamed / clone-based: no family information
    m = re.match(r'[A-Za-z]+', g)
    if not m:
        return None
    s = m.group(0)
    if s in ('Rpl', 'Rps', 'Rplp', 'Uba', 'Fau'):        # cytoplasmic ribosomal proteins (Uba52, Fau are ribosomal fusions)
        return 'Rp' if s != 'Uba' or g == 'Uba52' else 'Uba'
    if s in ('Mrpl', 'Mrps'):
        return 'Mrp'
    if len(s) >= 4 and s[-1].islower():               # Hoxa/Hoxd -> Hox, Pcdhga/Pcdhgb -> Pcdhg, Tuba/Tubb -> Tub
        s = s[:-1]
    return s if len(s) >= 3 else None


fam = np.array([family_key(g) or f'__{i}' for i, g in enumerate(names)])
fc = pd.Series([f for f in fam if not f.startswith('__')]).value_counts()
fc[fc >= 2].rename('test_genes').to_csv(os.path.join(args.out_dir, 'families.csv'), header=True)
print('largest name families among test genes:', ', '.join(f'{k} ({v})' for k, v in fc.head(12).items()))

# ---- genes also present in training / validation chunks
a, b = [int(x) for x in args.train_chunks.split('-')]
seen = set()
for c in range(a, b + 1):
    f = os.path.join(args.mappings, f'chunk_{c}_gene_mapping.csv')
    if os.path.exists(f):
        m = pd.read_csv(f)
        seen |= set(m[m.columns[0]].astype(str).str.strip())
dup = np.array([g in seen for g in names])
print(f'test genes whose symbol also appears in chunks {args.train_chunks}: {dup.sum()}')

# ---- pair masks
same_chr = (chrom[:, None] == chrom[None, :]) & (chrom[:, None] != '?')
dist = np.abs(tss[:, None] - tss[None, :])
overlap = same_chr & (dist < args.overlap_bp)
near = same_chr & (dist < args.near_bp)
family = fam[:, None] == fam[None, :]
dupm = dup[:, None] | dup[None, :]
eye = np.eye(n, dtype=bool)
for M in (overlap, near, family):
    M[eye] = False
iu = np.triu_indices(n, 1)
ok_pairs = np.isfinite(P) & np.isfinite(T)


def score(mask, name):
    m = mask & ok_pairs
    sel = m[iu]
    p, t = P[iu][sel], T[iu][sel]
    out = {'subset': name, 'n_pairs': int(sel.sum())}
    if sel.sum() < 100:
        return out
    out['pearson'] = float(np.corrcoef(p, t)[0, 1])
    out['mean_true_r'] = float(t.mean()); out['mean_pred_r'] = float(p.mean())
    Pm = np.where(m, P, np.nan); Tm = np.where(m, T, np.nan)
    prec = []
    for i in range(n):
        ok = np.isfinite(Pm[i]) & np.isfinite(Tm[i])
        if ok.sum() < 20:
            continue
        idx = np.where(ok)[0]
        pa = idx[np.argsort(-Pm[i, idx])[:10]]; ta = idx[np.argsort(-Tm[i, idx])[:10]]
        prec.append(len(np.intersect1d(pa, ta)) / 10)
    out['top10'] = float(np.mean(prec)); out['n_genes_top10'] = len(prec)
    return out


everything = ~eye
clean = everything & ~overlap & ~near & ~family & ~dupm
subsets = [
    (everything, 'all pairs'),
    (overlap, 'overlapping windows (same chr, < 524 kb)'),
    (near & ~overlap, 'same chr, 524 kb - 2 Mb'),
    (same_chr & ~near, 'same chr, > 2 Mb'),
    (~same_chr & ~eye, 'different chromosomes'),
    (family, 'same name family'),
    (everything & ~overlap, 'excl. overlapping windows'),
    (everything & ~family, 'excl. same family'),
    (everything & ~dupm, 'excl. duplicated genes'),
    (clean, 'CLEAN: excl. overlap, < 2 Mb, family, duplicated genes'),
    (clean & ~same_chr, 'CLEAN and different chromosomes'),
]
rows = [score(m, nm) for m, nm in subsets]
tab = pd.DataFrame(rows)
tab.to_csv(os.path.join(args.out_dir, 'subsets.csv'), index=False)
pd.set_option('display.width', 220)
print('\n' + tab.round(4).to_string(index=False))


# ---- bootstrap over genes: r for all pairs vs clean pairs
def boot_r(mask):
    rng = np.random.default_rng(0); vals = []
    a_i, b_i = np.triu_indices(n, 1)
    for _ in range(args.boot):
        idx = rng.choice(n, n)
        a, b = idx[a_i[::5]], idx[b_i[::5]]
        k = (a != b) & mask[a, b] & ok_pairs[a, b]
        vals.append(np.corrcoef(P[a[k], b[k]], T[a[k], b[k]])[0, 1])
    return [float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))]


ci_all, ci_clean = boot_r(everything), boot_r(clean)
print(f'\nPearson r, 95% CI over genes:  all {rows[0]["pearson"]:.3f} {np.round(ci_all, 3).tolist()}   '
      f'clean {rows[9]["pearson"]:.3f} {np.round(ci_clean, 3).tolist()}')
excluded = (overlap | near | family | dupm)[iu] & ok_pairs[iu]
print(f'pairs removed for the clean set: {excluded.sum():,} of {ok_pairs[iu].sum():,} ({excluded.mean():.2%})')

summary = {'n_genes': n, 'dup_genes': [names[i] for i in np.where(dup)[0]], 'subsets': rows,
           'pearson_ci95_all': ci_all, 'pearson_ci95_clean': ci_clean,
           'family_rule': 'leading letters of the symbol; Rpl/Rps -> Rp, Mrpl/Mrps -> Mrp; a trailing lowercase letter '
                          'dropped when 4+ letters; Gm#### and *Rik genes have no family'}
json.dump(summary, open(os.path.join(args.out_dir, 'summary.json'), 'w'), indent=2)

Pc = P.copy(); Tc = T.copy()
Pc[~clean] = np.nan; Tc[~clean] = np.nan
np.savez('interp/bio/agg_pred_true_clean.npz', P=Pc, T=Tc, names=np.array(names))
print('saved', args.out_dir, 'and interp/bio/agg_pred_true_clean.npz')
