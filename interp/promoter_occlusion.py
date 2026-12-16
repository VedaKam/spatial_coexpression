#!/usr/bin/env python3
"""
promoter_occlusion.py  (CPU, saved layer-7 features; no Borzoi)
Test-set-wide version of the DNA promoter-shuffle result, done on the features the model reads.

For every test gene i, its two promoter windows (127-128 = -2 kb .. +2 kb around the TSS, the same span as the
DNA block that collapsed the prediction) are replaced by the same two windows of a random donor gene d.
The gene's whole predicted row is recomputed against all other genes (left intact):  P'[i, j] = f(i', j).
Control: same donor, same number of windows (two adjacent ones), at a random position >= 16 kb from the TSS.

Per gene, averaged over --draws donors:
  drop_top10    mean predicted r to the gene's 10 TRUE strongest partners, before minus after
  row_r         Pearson r of the gene's predicted row vs its true row, before and after
  to_donor      corr(new row, donor's original row) minus corr(new row, own original row): > 0 means the gene's
                predicted partners now look more like the donor's than its own (the promoter carries partner identity)
Reported overall and by promoter CpG class (HCP / ICP / LCP), promoter vs control, with bootstrap CIs over genes.

Positional profile (--profile_genes genes): the same replacement at every 2nd window pair across the input, to show
where along the 524 kb the model is sensitive (every 4th window pair, plus every pair within +-12 kb).

  python interp/promoter_occlusion.py --quick       (200 genes, 1 draw, short profile: checks it runs, ~1-3 min)
  python interp/promoter_occlusion.py               (all 2,315 genes, 3 draws + profile; roughly 15-40 min on CPU)
Writes results/promoter_occlusion/: per_gene.csv, summary.json, profile.csv, promoter_occlusion.png
"""
import argparse, glob, json, os, sys, time, types
import numpy as np
import pandas as pd
import torch

ap = argparse.ArgumentParser()
ap.add_argument('--root', default='.')
ap.add_argument('--models', default='models/nosa_s*')
ap.add_argument('--agg', default='interp/bio/agg_pred_true.npz')
ap.add_argument('--promoters', default='interp/bio/promoter_types/gene_table.csv')
ap.add_argument('--windows', default='127,128', help='promoter windows (window 128 starts at the TSS)')
ap.add_argument('--ctrl_min_dist', type=int, default=8, help='control windows at least this many windows from 127/128')
ap.add_argument('--draws', type=int, default=3)
ap.add_argument('--profile_genes', type=int, default=300)
ap.add_argument('--profile_step', type=int, default=4)
ap.add_argument('--quick', action='store_true')
ap.add_argument('--tile', type=int, default=32)
ap.add_argument('--threads', type=int, default=0)
ap.add_argument('--out_dir', default='results/promoter_occlusion')
args = ap.parse_args()
os.chdir(args.root)
if args.threads:
    torch.set_num_threads(args.threads)
os.makedirs(args.out_dir, exist_ok=True)
torch.manual_seed(0)

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), 'models'))
try:
    import h5py  # noqa: F401
except ImportError:
    sys.modules['h5py'] = types.ModuleType('h5py')
import model_checks as mc
tm = mc.load_module(os.path.join(os.path.dirname(HERE), 'models', 'train_module_coexpr.py'))

dirs = sorted(glob.glob(args.models))
cks = [torch.load(os.path.join(d, 'model_best.pt'), map_location='cpu', weights_only=False) for d in dirs]
a0 = cks[0]['args']
names = pd.read_csv(os.path.join(dirs[0], 'test_evaluation', 'test_genes.csv'))['name'].astype(str).str.strip().tolist()
X = np.concatenate([np.load(f'features/chunk_{c}_P{a0["windows"]}.npy', mmap_mode='r') for c in tm.parse_chunks(a0['test_chunks'])])
assert len(X) == len(names)
n_tracks = [v for k, v in cks[0]['model_state_dict'].items() if k.startswith('pair_head') and k.endswith('bias')][-1].numel()
models = [mc.build_model(tm, ck, n_tracks, 'cpu') for ck in cks]
n, W = len(names), X.shape[1]
print(f'{len(models)} models, {n} test genes, {W} windows; loading features into memory...', flush=True)
X = torch.from_numpy(np.ascontiguousarray(X))                     # fp16, ~1.8 GB

d = np.load(args.agg, allow_pickle=True)
Psaved, T = d['P'].astype(np.float64), d['T'].astype(np.float64)
assert [str(x) for x in d['names']] == names
cpg = dict(zip(*pd.read_csv(args.promoters)[['gene', 'cpg_class']].values.T)) if os.path.exists(args.promoters) else {}


@torch.no_grad()
def encode_all(Xin, bs=256):
    out = []
    for m in models:
        gs, ls = [], []
        for s in range(0, len(Xin), bs):
            g, l = m.encode(Xin[s:s + bs].float())
            gs.append(g); ls.append(l)
        out.append((torch.cat(gs), torch.cat(ls)))
    return out


@torch.no_grad()
def rows(enc_rows, enc_cols):
    """Ensemble predicted aggregated r: rows (modified genes) x cols (original genes)."""
    A, B = len(enc_rows[0][0]), len(enc_cols[0][0])
    out = np.empty((A, B), np.float32)
    for s in range(0, A, args.tile):
        z = None
        for (ga, la), (gb, lb), m in zip(enc_rows, enc_cols, models):
            zz = m.pair_matrix(ga[s:s + args.tile], la[s:s + args.tile], gb, lb).float()
            z = zz if z is None else z + zz
        out[s:s + args.tile] = torch.tanh(z / len(models)).mean(-1).numpy()
    return out


rng = np.random.default_rng(0)
genes = np.arange(n) if not args.quick else np.sort(rng.choice(n, 200, replace=False))
draws = 1 if args.quick else args.draws
prom = [int(w) for w in args.windows.split(',')]
far = np.array([k for k in range(W - 1) if min(abs(k - prom[0]), abs(k + 1 - prom[-1])) >= args.ctrl_min_dist])

t0 = time.time()
enc = encode_all(X)
gi = torch.from_numpy(genes)
P = rows([(g[gi], l[gi]) for g, l in enc], enc).astype(np.float64)
P[np.arange(len(genes)), genes] = np.nan
err = np.nanmax(np.abs(P - Psaved[genes]))
print(f'baseline rows in {time.time() - t0:.0f} s; max |recomputed - saved prediction| = {err:.2e}', flush=True)

Tg = T[genes].copy(); Tg[np.arange(len(genes)), genes] = np.nan
top10 = np.array([np.argsort(-np.nan_to_num(Tg[k], nan=-9))[:10] for k in range(len(genes))])


def row_stats(Pnew, donors):
    out = {}
    k = np.arange(len(genes))
    Pn = Pnew.astype(np.float64); Pn[k, genes] = np.nan
    out['top10_pred'] = np.take_along_axis(Pn, top10, 1).mean(1)
    rr, sd, ss = [], [], []
    for i in range(len(genes)):
        ok = np.isfinite(Pn[i]) & np.isfinite(Tg[i]) & np.isfinite(Psaved[donors[i]])
        ok[donors[i]] = False
        rr.append(np.corrcoef(Pn[i, ok], Tg[i, ok])[0, 1])
        ss.append(np.corrcoef(Pn[i, ok], P[i, ok])[0, 1])
        sd.append(np.corrcoef(Pn[i, ok], Psaved[donors[i], ok])[0, 1])
    out['row_r'] = np.array(rr); out['sim_self'] = np.array(ss); out['sim_donor'] = np.array(sd)
    out['mean_abs_change'] = np.nanmean(np.abs(Pn - P), 1)
    return out


acc = {'promoter': [], 'control': []}
for dr in range(draws):
    donors = np.array([rng.choice(np.delete(np.arange(n), g)) for g in genes])
    cpos = rng.choice(far, len(genes))
    for cond in ('promoter', 'control'):
        Xm = X[gi].clone()
        for k, (g, dn) in enumerate(zip(genes, donors)):
            ws = prom if cond == 'promoter' else [int(cpos[k]), int(cpos[k]) + 1]
            Xm[k, ws] = X[int(dn), ws]
        t1 = time.time()
        acc[cond].append(row_stats(rows(encode_all(Xm), enc), donors))
        print(f'draw {dr + 1}/{draws} {cond}: {time.time() - t1:.0f} s', flush=True)

base_top10 = np.take_along_axis(P, top10, 1).mean(1)
base_row_r = np.array([np.corrcoef(P[i, np.isfinite(P[i]) & np.isfinite(Tg[i])], Tg[i, np.isfinite(P[i]) & np.isfinite(Tg[i])])[0, 1]
                       for i in range(len(genes))])
tab = pd.DataFrame({'gene': [names[g] for g in genes], 'cpg_class': [cpg.get(names[g], '') for g in genes],
                    'top10_pred_before': base_top10, 'row_r_before': base_row_r})
for cond in acc:
    m = {k: np.nanmean([a[k] for a in acc[cond]], 0) for k in acc[cond][0]}
    tab[f'drop_top10_{cond}'] = base_top10 - m['top10_pred']
    tab[f'row_r_{cond}'] = m['row_r']
    tab[f'to_donor_{cond}'] = m['sim_donor'] - m['sim_self']
    tab[f'mean_abs_change_{cond}'] = m['mean_abs_change']
tab.to_csv(os.path.join(args.out_dir, 'per_gene.csv'), index=False)


def boot(x, B=2000):
    x = np.asarray(x, float); x = x[np.isfinite(x)]
    r = np.random.default_rng(1)
    bs = [x[r.integers(0, len(x), len(x))].mean() for _ in range(B)]
    return [float(x.mean()), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5)), int(len(x))]


summary = {'n_genes': int(len(genes)), 'draws': draws, 'promoter_windows': prom,
           'recompute_max_abs_err': float(err), 'groups': {}}
groups = {'all': np.ones(len(tab), bool)}
for c in ('HCP', 'ICP', 'LCP'):
    groups[c] = (tab.cpg_class == c).values
for gname, msk in groups.items():
    t = tab[msk]
    if len(t) < 10:
        continue
    summary['groups'][gname] = {
        'top10_pred_before': boot(t.top10_pred_before),
        'drop_top10_promoter': boot(t.drop_top10_promoter), 'drop_top10_control': boot(t.drop_top10_control),
        'drop_top10_promoter_minus_control': boot(t.drop_top10_promoter - t.drop_top10_control),
        'row_r_before': boot(t.row_r_before), 'row_r_promoter': boot(t.row_r_promoter), 'row_r_control': boot(t.row_r_control),
        'to_donor_promoter': boot(t.to_donor_promoter), 'to_donor_control': boot(t.to_donor_control),
        'frac_rows_closer_to_donor_promoter': float((t.to_donor_promoter > 0).mean()),
        'frac_rows_closer_to_donor_control': float((t.to_donor_control > 0).mean())}
print('\nmean [95% CI] over genes                 promoter windows            control windows')
for gname, s in summary['groups'].items():
    f = lambda v: f'{v[0]:+.3f} [{v[1]:+.3f}, {v[2]:+.3f}]'
    print(f'{gname:4s} n={s["drop_top10_promoter"][3]:4d}  drop in pred r to true top-10: {f(s["drop_top10_promoter"])}   {f(s["drop_top10_control"])}'
          f'   (before {s["top10_pred_before"][0]:.3f})')
    print(f'           row r with truth (before {s["row_r_before"][0]:.3f}):     {f(s["row_r_promoter"])}   {f(s["row_r_control"])}')
    print(f'           shift toward donor:                 {f(s["to_donor_promoter"])}   {f(s["to_donor_control"])}'
          f'   (rows closer to donor: {s["frac_rows_closer_to_donor_promoter"]:.0%} vs {s["frac_rows_closer_to_donor_control"]:.0%})')
json.dump(summary, open(os.path.join(args.out_dir, 'summary.json'), 'w'), indent=2)

# ---- positional profile on a subset
pg = np.sort(np.random.default_rng(2).choice(len(genes), min(args.profile_genes if not args.quick else 50, len(genes)), replace=False))
step = args.profile_step if not args.quick else 16
positions = sorted(set(range(0, W - 1, step)) | set(range(prom[0] - 6, prom[-1] + 7)))
enc_cols = enc
donors_p = np.array([rng.choice(np.delete(np.arange(n), genes[k])) for k in pg])
prof = []
t1 = time.time()
for p in positions:
    Xm = X[torch.from_numpy(genes[pg])].clone()
    Xm[:, [p, p + 1]] = X[torch.from_numpy(donors_p)][:, [p, p + 1]]
    Pn = rows(encode_all(Xm), enc_cols).astype(np.float64)
    Pn[np.arange(len(pg)), genes[pg]] = np.nan
    drop = base_top10[pg] - np.take_along_axis(Pn, top10[pg], 1).mean(1)
    prof.append({'window': p, 'kb_from_tss': (p + 1 - 128) * 2.048, 'drop_top10_mean': float(drop.mean()),
                 'drop_top10_se': float(drop.std() / np.sqrt(len(drop))),
                 'mean_abs_change': float(np.nanmean(np.abs(Pn - P[pg])))})
    if len(prof) == 3:
        print(f'profile: ~{(time.time() - t1) / 3 * len(positions) / 60:.0f} min for {len(positions)} positions', flush=True)
prof = pd.DataFrame(prof)
prof.to_csv(os.path.join(args.out_dir, 'profile.csv'), index=False)

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
fig, ax = plt.subplots(1, 2, figsize=(13, 4.2), gridspec_kw={'width_ratios': [1.6, 1]})
ax[0].plot(prof.kb_from_tss, prof.drop_top10_mean, color='#2B6CB0', lw=1)
ax[0].fill_between(prof.kb_from_tss, prof.drop_top10_mean - 2 * prof.drop_top10_se, prof.drop_top10_mean + 2 * prof.drop_top10_se,
                   color='#2B6CB0', alpha=.2, lw=0)
ax[0].axhline(0, color='#888', lw=.5); ax[0].axvline(0, color='#888', lw=.5, ls=':')
ax[0].set_xlabel('position of the replaced 4 kb (kb from TSS)')
ax[0].set_ylabel('drop in predicted r\nto true top-10 partners')
ax[0].set_title(f'Replace 2 windows with a random gene\'s, re-predict ({len(pg)} genes)', fontsize=10)
cls = [c for c in ('HCP', 'ICP', 'LCP') if c in summary['groups']]
xs = np.arange(len(cls))
for j, (cond, col) in enumerate((('promoter', '#C05621'), ('control', '#888888'))):
    v = [summary['groups'][c][f'drop_top10_{cond}'] for c in cls]
    ax[1].bar(xs + (j - .5) * .38, [x[0] for x in v], .38, color=col, label=cond,
              yerr=[[x[0] - x[1] for x in v], [x[2] - x[0] for x in v]], capsize=3)
ax[1].set_xticks(xs); ax[1].set_xticklabels([f'{c}\n(n={summary["groups"][c]["drop_top10_promoter"][3]})' for c in cls])
ax[1].set_ylabel('drop in predicted r to true top-10'); ax[1].legend(fontsize=8)
ax[1].set_title('Promoter (-2..+2 kb) vs control windows, by CpG class', fontsize=10)
fig.tight_layout(); fig.savefig(os.path.join(args.out_dir, 'promoter_occlusion.png'), dpi=150)
print(f'saved {args.out_dir} (total {(time.time() - t0) / 60:.0f} min)')
