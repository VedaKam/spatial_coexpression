#!/usr/bin/env python3
"""
make_l2_bundle.py  (Mac, numpy + pandas; run after bio_confounds.py and pair_candidates.py)

Packs what the DNA-level Colab notebook needs into one small zip (~40 MB) so the 1.7 GB feature files stay on the Mac:
  models/nosa_s0..4/model_best.pt      the final ensemble
  code/train_module_coexpr.py, code/model_checks.py
  bundle.npz    saved layer-7 features (256 x 1536, fp16) of: the pair genes, one contrast gene per pair gene,
                and --n_ref random test genes (used as a typical partner / feature baseline)
  pairs.json    pair genes, contrasts, their chunk/row in the one-hot files, saved predicted and true r
  JASPAR pfm file

Contrast gene for X (paired with Y): same CpG class as Y, a different chromosome from X, and in X's bottom half for
both predicted and true r (lowest predicted r among those). f(X,Y) - f(X,contrast) is then the part of the prediction
that is specific to Y rather than to 'a gene with Y's promoter type'.

  python interp/make_l2_bundle.py                               (default pairs: Tnnt2-Mybpc3, Uchl1-Mapt)
  python interp/make_l2_bundle.py --pairs Myl4:Tnnt2,Dpysl2:Ctnna2
Writes interp/l2_bundle.zip -> upload it to Google Drive (MyDrive/thesis_l2/).
"""
import argparse, glob, json, os, shutil, zipfile
import numpy as np
import pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument('--root', default='.')
ap.add_argument('--pairs', default='Tnnt2:Mybpc3,Uchl1:Mapt')
ap.add_argument('--n_ref', type=int, default=32)
ap.add_argument('--genes', default='models/nosa_s0/test_evaluation/test_genes.csv')
ap.add_argument('--clean', default='interp/bio/agg_pred_true_clean.npz')
ap.add_argument('--agg', default='interp/bio/agg_pred_true.npz')
ap.add_argument('--annot', default='data/test_gene_coordinates.csv')
ap.add_argument('--promoters', default='interp/bio/promoter_types/gene_table.csv')
ap.add_argument('--jaspar', default='interp/bio/JASPAR2024_CORE_vertebrates_non-redundant_pfms_jaspar.txt')
ap.add_argument('--out', default='interp/l2_bundle')
args = ap.parse_args()
os.chdir(args.root)

tg = pd.read_csv(args.genes)
names = tg['name'].astype(str).str.strip().tolist()
idx = {g: i for i, g in enumerate(names)}
d = np.load(args.clean, allow_pickle=True); Pc, Tc = d['P'], d['T']
a = np.load(args.agg, allow_pickle=True); Pa, Ta = a['P'], a['T']
assert [str(x) for x in d['names']] == names == [str(x) for x in a['names']], 'gene order mismatch'
an = pd.read_csv(args.annot); an['gene_name'] = an['gene_name'].astype(str).str.strip()
an = an.drop_duplicates('gene_name').set_index('gene_name')
chrom = np.array([str(an['Chr'].get(g, '?')) for g in names])
pt = pd.read_csv(args.promoters); cpg = dict(zip(pt['gene'].astype(str), pt['cpg_class']))
ok = np.isfinite(Pc) & np.isfinite(Tc)


def rank_row(M, i):
    r = np.full(len(names), np.nan); j = np.where(ok[i])[0]
    r[j[np.argsort(-M[i, j])]] = np.arange(1, len(j) + 1)
    return r


def contrast(x, y):
    rp, rt, half = rank_row(Pc, x), rank_row(Tc, x), ok[x].sum() / 2
    pool = [j for j in np.where(ok[x])[0] if j != y and chrom[j] != chrom[x] and cpg.get(names[j]) == cpg.get(names[y])
            and rp[j] > half and rt[j] > half]
    if not pool:
        raise SystemExit(f'no contrast gene found for {names[x]}')
    return min(pool, key=lambda j: Pc[x, j])


pairs, need = [], []
for p in args.pairs.split(','):
    ga, gb = p.split(':')
    for g in (ga, gb):
        assert g in idx, f'{g} is not a test gene'
    A, B = idx[ga], idx[gb]
    cA, cB = contrast(A, B), contrast(B, A)
    pairs.append({'gene_a': ga, 'gene_b': gb, 'contrast_a': names[cA], 'contrast_b': names[cB],
                  'cpg_a': cpg.get(ga), 'cpg_b': cpg.get(gb), 'chr_a': chrom[A], 'chr_b': chrom[B],
                  'saved_pred_r': float(Pa[A, B]), 'true_r': float(Ta[A, B]),
                  'saved_pred_r_a_contrast': float(Pa[A, cA]), 'true_r_a_contrast': float(Ta[A, cA]),
                  'saved_pred_r_b_contrast': float(Pa[B, cB]), 'true_r_b_contrast': float(Ta[B, cB])})
    need += [A, B, cA, cB]
    print(f'{ga}-{gb}: saved pred {Pa[A, B]:.3f} true {Ta[A, B]:.3f} | contrast for {ga}: {names[cA]} '
          f'(pred {Pa[A, cA]:.3f}, true {Ta[A, cA]:.3f}) | contrast for {gb}: {names[cB]} (pred {Pa[B, cB]:.3f}, true {Ta[B, cB]:.3f})')
need = list(dict.fromkeys(need))
rng = np.random.default_rng(0)
refs = [int(i) for i in rng.choice(np.setdiff1d(np.arange(len(names)), need), args.n_ref, replace=False)]
rows = need + refs
role = ['pair_or_contrast'] * len(need) + ['reference'] * len(refs)

X = np.empty((len(rows), 256, 1536), np.float16)
mm = {}
for k, i in enumerate(rows):
    c, li = int(tg.chunk[i]), int(tg.local_idx[i])
    if c not in mm:
        mm[c] = np.load(f'features/chunk_{c}_P256.npy', mmap_mode='r')
    X[k] = mm[c][li]

if os.path.exists(args.out):
    shutil.rmtree(args.out)
os.makedirs(args.out + '/code')
np.savez(os.path.join(args.out, 'bundle.npz'), X=X, names=np.array([names[i] for i in rows]),
         chunk=tg.chunk.values[rows], local_idx=tg.local_idx.values[rows], role=np.array(role))
json.dump({'pairs': pairs, 'n_ref': args.n_ref}, open(os.path.join(args.out, 'pairs.json'), 'w'), indent=2)
for m in sorted(glob.glob('models/nosa_s*/model_best.pt')):
    os.makedirs(os.path.join(args.out, os.path.dirname(m)), exist_ok=True)
    shutil.copy(m, os.path.join(args.out, m))
for f in ('models/train_module_coexpr.py', 'models/model_checks.py'):
    shutil.copy(f, os.path.join(args.out, 'code'))
shutil.copy(args.jaspar, os.path.join(args.out, 'jaspar.txt'))
zp = args.out + '.zip'
with zipfile.ZipFile(zp, 'w', zipfile.ZIP_DEFLATED) as z:
    for dp, _, fs in os.walk(args.out):
        for f in fs:
            z.write(os.path.join(dp, f), os.path.relpath(os.path.join(dp, f), args.out))
print(f'{len(rows)} genes ({len(need)} pair/contrast + {len(refs)} reference); wrote {zp} '
      f'({os.path.getsize(zp) / 1e6:.0f} MB). Upload it to Google Drive: MyDrive/thesis_l2/l2_bundle.zip')
