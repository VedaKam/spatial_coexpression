#!/usr/bin/env python3
"""
explain_pair.py  (CPU)
Window-level explanation of the final 5-seed ensemble's prediction for chosen gene pairs.

For each pair (A, B), target f = predicted aggregated r = mean over tracks of tanh(mean over seeds of Fisher-Z):
  1. Expected Gradients = Integrated Gradients averaged over --n_ref reference pairs, each two DIFFERENT
     random test genes (a typical, ~uncorrelated pair). Paths run over BOTH genes at once, so the attributions of
     A and B together sum to f(A,B) - mean f(reference pairs) (completeness error reported). A single
     mean-gene baseline is NOT used: paired with itself it is an identical pair, which the model rightly
     predicts as strongly co-expressed, so attributions would explain the wrong contrast.
  2. Stability: attributions from two independent halves of the reference pairs are correlated (reported);
     a low value means the explanation depends on which references were drawn.
  3. Occlusion check, with the SAME references: replace each gene's top-k attributed windows by the matching
     windows of the reference genes and re-predict, vs. k random windows (20 draws). Real drivers lower f far
     more than random windows.
  4. Attention-pooling weights per gene (mean over seeds): where the encoder looks.
  5. Pair-head breakdown: IG on the 768-d pair feature [a+b, a*b, |a-b|] -> contribution of each block.
Writes interp/figures/pair_<A>_<B>.png and interp/explanations.json.

  python interp/explain_pair.py                       (all pairs in interp/pairs.csv)
  python interp/explain_pair.py --genes Tma7 Ndufa1   (one pair by name)
"""
import argparse, glob, json, os, sys
import numpy as np
import pandas as pd
import torch

ap = argparse.ArgumentParser()
ap.add_argument('--root', default='.')
ap.add_argument('--pairs', default='interp/pairs.csv')
ap.add_argument('--genes', nargs=2, default=None)
ap.add_argument('--models', default='models/nosa_s*')
ap.add_argument('--steps', type=int, default=16, help='Integrated Gradients path steps per reference pair')
ap.add_argument('--n_ref', type=int, default=16, help='reference pairs (two different random test genes each) for Expected Gradients')
ap.add_argument('--topk', type=int, default=8)
ap.add_argument('--out_dir', default='interp')
ap.add_argument('--threads', type=int, default=0)
args = ap.parse_args()
os.chdir(args.root)
if args.threads:
    torch.set_num_threads(args.threads)
torch.manual_seed(0)

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), 'models'))
try:
    import h5py  # noqa: F401  (only needed for training; not used here)
except ImportError:                                  # e.g. no h5py build for this Python: stub it out
    import types
    sys.modules['h5py'] = types.ModuleType('h5py')
import model_checks as mc
tm = mc.load_module(os.path.join(os.path.dirname(HERE), 'models', 'train_module_coexpr.py') if os.path.exists(os.path.join(os.path.dirname(HERE), 'models', 'train_module_coexpr.py'))
                    else 'train_module_coexpr.py')

# ---- models and features
dirs = sorted(glob.glob(args.models))
assert dirs, f'no model folders match {args.models}'
cks = [torch.load(os.path.join(d, 'model_best.pt'), map_location='cpu', weights_only=False) for d in dirs]
a0 = cks[0]['args']
P = a0['windows']
genes_csv = os.path.join(dirs[0], 'test_evaluation', 'test_genes.csv')
names = pd.read_csv(genes_csv)['name'].astype(str).values
X = np.concatenate([np.load(f'features/chunk_{c}_P{P}.npy', mmap_mode='r') for c in tm.parse_chunks(a0['test_chunks'])])
assert len(X) == len(names), f'{len(X)} feature rows vs {len(names)} test genes: gene order mismatch'
n_tracks = [v for k, v in cks[0]['model_state_dict'].items() if k.startswith('pair_head') and k.endswith('bias')][-1].numel()
models = [mc.build_model(tm, ck, n_tracks, 'cpu') for ck in cks]
for m in models:
    for q in m.parameters():
        q.requires_grad_(False)
print(f'{len(models)} models from {args.models}; {len(names)} test genes; {P} windows x {X.shape[2]} channels')

def f_pairs(xa, xb):
    """xa, xb: (N, P, C) -> (N,) predicted aggregated r of the ensemble."""
    z = torch.stack([m(xa, xb) for m in models]).mean(0)           # (N, T) Fisher-Z, averaged over seeds
    return torch.tanh(z).mean(-1)


def ig(xa, xb, refs, steps):
    """Expected Gradients over reference pairs refs = [(ra, rb), ...]."""
    alphas = (torch.arange(steps, dtype=torch.float32) + 0.5) / steps
    ia, ib = torch.zeros_like(xa), torch.zeros_like(xb)
    for ra, rb in refs:
        ga, gb = torch.zeros_like(xa), torch.zeros_like(xb)
        for s in range(0, steps, 8):
            al = alphas[s:s + 8][:, None, None]
            pa = (ra + al * (xa - ra)).requires_grad_(True)
            pb = (rb + al * (xb - rb)).requires_grad_(True)
            f_pairs(pa, pb).sum().backward()
            ga += pa.grad.sum(0); gb += pb.grad.sum(0)
        ia += (xa - ra) * ga / steps; ib += (xb - rb) * gb / steps
    return ia / len(refs), ib / len(refs)


@torch.no_grad()
def pool_weights(x):
    return np.mean([mc.attention_weights(m, x[None])[0].numpy() for m in models], 0)


def pair_head_blocks(xa, xb, refs, steps):
    """Expected Gradients on the pair feature [a+b, a*b, |a-b|] over the same reference pairs:
    contribution of each block (sums to f(pair) - mean f(reference pairs))."""
    out = {}
    feat = lambda a, b: torch.cat([a + b, a * b, (a - b).abs()], -1)
    with torch.no_grad():
        ga = [m.encode(xa[None])[0] for m in models]; gb = [m.encode(xb[None])[0] for m in models]
        z = [feat(a, b) for a, b in zip(ga, gb)]
    alphas = (torch.arange(steps, dtype=torch.float32) + 0.5) / steps
    tot = None
    for ra, rb in refs:
        with torch.no_grad():
            z0 = [feat(m.encode(ra[None])[0], m.encode(rb[None])[0]) for m in models]
        # the ensemble target couples all seeds, so the path runs through every seed's pair head at once
        paths = [(b0 + alphas[:, None] * (zz - b0)).requires_grad_(True) for zz, b0 in zip(z, z0)]
        out_z = torch.stack([e.pair_head(pth) for e, pth in zip(models, paths)]).mean(0)
        torch.tanh(out_z).mean(-1).sum().backward()
        for zz, b0, pth in zip(z, z0, paths):
            a = ((zz - b0) * pth.grad.sum(0) / steps)[0]
            tot = a if tot is None else tot + a
    tot = tot / len(refs)
    d = tot.numel() // 3
    for k, (lo, hi) in {'sum (a+b)': (0, d), 'product (a*b)': (d, 2 * d), 'difference |a-b|': (2 * d, 3 * d)}.items():
        out[k] = float(tot[lo:hi].sum())
    prod = tot[d:2 * d].numpy()
    out['top_shared_dims'] = [int(i) for i in np.argsort(-np.abs(prod))[:5]]
    return out


@torch.no_grad()
def occlusion(xa, xb, wa, wb, k, refs, rng):
    """Replace windows by the matching windows of each reference pair's genes; average over references."""
    f = float(f_pairs(xa[None], xb[None]))
    RA = torch.stack([ra for ra, _ in refs]); RB = torch.stack([rb for _, rb in refs])
    def f_masked(ia_, ib_):
        ya = xa[None].repeat(len(refs), 1, 1); yb = xb[None].repeat(len(refs), 1, 1)
        ya[:, ia_] = RA[:, ia_]; yb[:, ib_] = RB[:, ib_]
        return float(f_pairs(ya, yb).mean())
    top = f_masked(np.argsort(-wa)[:k], np.argsort(-wb)[:k])
    rnd = [f_masked(rng.choice(P, k, replace=False), rng.choice(P, k, replace=False)) for _ in range(20)]
    return {'f': f, 'f_top_windows_removed': top, 'drop_top': f - top,
            'drop_random_mean': f - float(np.mean(rnd)), 'drop_random_sd': float(np.std(rnd))}


# ---- pairs
if args.genes:
    idx = {g: i for i, g in enumerate(names)}
    for g in args.genes:
        assert g in idx, f'{g} is not a test gene'
    pairs = pd.DataFrame([{'category': 'chosen', 'gene_a': args.genes[0], 'gene_b': args.genes[1],
                           'idx_a': idx[args.genes[0]], 'idx_b': idx[args.genes[1]], 'true_r': np.nan}])
else:
    pairs = pd.read_csv(args.pairs)
os.makedirs(os.path.join(args.out_dir, 'figures'), exist_ok=True)
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
kb = (np.arange(P) - (P - 1) / 2) * (524.288 / P)               # window centre, kb from the gene centre
rng = np.random.default_rng(0)
results = []
for _, r in pairs.iterrows():
    A, B = int(r.idx_a), int(r.idx_b)
    assert names[A] == r.gene_a and names[B] == r.gene_b, 'gene index does not match name'
    xa, xb = torch.tensor(np.asarray(X[A], np.float32)), torch.tensor(np.asarray(X[B], np.float32))
    others = np.setdiff1d(np.arange(len(names)), [A, B])
    picks = rng.choice(others, (args.n_ref, 2), replace=False)
    refs = [(torch.tensor(np.asarray(X[i], np.float32)), torch.tensor(np.asarray(X[j], np.float32))) for i, j in picks]
    with torch.no_grad():
        f = float(f_pairs(xa[None], xb[None]))
        f0 = float(np.mean([float(f_pairs(ra[None], rb[None])) for ra, rb in refs]))
    h = len(refs) // 2
    ia1, ib1 = ig(xa, xb, refs[:h], args.steps)
    ia2, ib2 = ig(xa, xb, refs[h:], args.steps)
    ia, ib = (ia1 * h + ia2 * (len(refs) - h)) / len(refs), (ib1 * h + ib2 * (len(refs) - h)) / len(refs)
    wa, wb = ia.sum(-1).numpy(), ib.sum(-1).numpy()              # signed per-window attribution
    comp_err = (wa.sum() + wb.sum()) - (f - f0)
    agree = float(np.corrcoef(np.r_[ia1.sum(-1).numpy(), ib1.sum(-1).numpy()],
                              np.r_[ia2.sum(-1).numpy(), ib2.sum(-1).numpy()])[0, 1])
    pwa, pwb = pool_weights(xa), pool_weights(xb)
    occ = occlusion(xa, xb, wa, wb, args.topk, refs, rng)
    blocks = pair_head_blocks(xa, xb, refs, args.steps)
    top_ch = {g: [int(c) for c in np.argsort(-np.abs(att[np.argsort(-w)[:args.topk]].sum(0).numpy()))[:5]]
              for g, att, w in ((r.gene_a, ia, wa), (r.gene_b, ib, wb))}
    res = {'category': r.category, 'gene_a': r.gene_a, 'gene_b': r.gene_b, 'pred_r': f,
           'true_r': None if pd.isna(r.true_r) else float(r.true_r), 'reference_pair_pred': f0, 'n_reference_pairs': args.n_ref,
           'ig_completeness_error': float(comp_err), 'stability_between_reference_halves_r': agree,
           'share_of_attribution_A': float(wa.sum() / (wa.sum() + wb.sum())) if (wa.sum() + wb.sum()) != 0 else None,
           'top_windows_kb_A': [round(float(kb[i]), 1) for i in np.argsort(-np.abs(wa))[:args.topk]],
           'top_windows_kb_B': [round(float(kb[i]), 1) for i in np.argsort(-np.abs(wb))[:args.topk]],
           'pool_weight_central10pct_A': float(pwa[int(P * .45):int(P * .55)].sum()),
           'pool_weight_central10pct_B': float(pwb[int(P * .45):int(P * .55)].sum()),
           'occlusion': occ, 'pair_head_blocks': blocks, 'top_channels_in_top_windows': top_ch}
    results.append(res)
    print(f"{r.category:9s} {r.gene_a}-{r.gene_b}: pred {f:+.3f} true {res['true_r'] if res['true_r'] is not None else float('nan'):+.3f} | "
          f"completeness err {comp_err:+.4f} | stability r {agree:.2f} | top-{args.topk} windows removed: "
          f"drop {occ['drop_top']:+.3f} vs random {occ['drop_random_mean']:+.3f}+-{occ['drop_random_sd']:.3f}", flush=True)

    fig, ax = plt.subplots(3, 1, figsize=(11, 8.5), gridspec_kw={'height_ratios': [1, 1, 0.8]})
    for k, (g, w, pw) in enumerate(((r.gene_a, wa, pwa), (r.gene_b, wb, pwb))):
        a = ax[k]
        a.bar(kb, w, width=524.288 / P, color=np.where(w >= 0, '#2B6CB0', '#C05621'))
        a.axhline(0, color='#888', lw=0.5); a.axvline(0, color='#888', lw=0.5, ls=':')
        a.set_ylabel('attribution\n(to predicted r)'); a.set_title(f'{g}: attribution per 2 kb window (blue raises, orange lowers the prediction)', fontsize=10)
        a2 = a.twinx(); a2.plot(kb, pw, color='#444', lw=1); a2.set_ylabel('pooling weight', color='#444')
        a.set_xlim(kb[0], kb[-1])
    ax[1].set_xlabel('position relative to gene centre (kb)')
    labels = ['sum (a+b)', 'product (a*b)', 'difference |a-b|']
    ax[2].barh(labels, [blocks[l] for l in labels], color='#2B6CB0'); ax[2].axvline(0, color='#888', lw=0.5)
    ax[2].set_xlabel('contribution to predicted r vs a typical pair (pair-head Expected Gradients)')
    ax[2].set_title(f"occlusion: removing top-{args.topk} windows per gene drops r by {occ['drop_top']:+.3f} "
                    f"(random windows: {occ['drop_random_mean']:+.3f} +- {occ['drop_random_sd']:.3f})", fontsize=10)
    tr = '' if res['true_r'] is None else f", true r {res['true_r']:.3f}"
    fig.suptitle(f"{r.category}: {r.gene_a} - {r.gene_b} | predicted r {f:.3f}{tr} | typical pair (reference) {f0:.3f}", fontsize=12)
    fig.tight_layout()
    fig.savefig(os.path.join(args.out_dir, 'figures', f'pair_{r.gene_a}_{r.gene_b}.png'), dpi=150)
    plt.close(fig)

with open(os.path.join(args.out_dir, 'explanations.json'), 'w') as fh:
    json.dump(results, fh, indent=2)
print('saved', os.path.join(args.out_dir, 'explanations.json'), 'and one figure per pair')
