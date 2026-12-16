#!/usr/bin/env python3
"""
model_checks.py
Checks that the attention co-expression models work for the reasons we think, on the test genes.

For each run directory (one seed; must contain model_best.pt and test_evaluation/) and for the
ensemble of all of them, it scores the test gene pairs under four conditions:

  normal           the model as trained. Also verifies it reproduces the saved test predictions,
                   so a loading error cannot slip through.
  shuffled_genes   each test gene is given ANOTHER gene's embedding. Predictions are then compared
                   with the true matrix. If the model uses real sequence signal this collapses to
                   about 0; anything well above 0 means leakage or an evaluation bug.
  window_shuffle   each gene's windows are randomly reordered before encoding. A clear drop means
                   the model uses WHERE in the sequence things are, not just which windows exist.
  uniform_pool     the learned attention pooling is replaced by equal weights over windows (same
                   value/output projections). A clear drop means the learned pooling matters.

Attention diagnostics: the pooling weights over windows for every test gene and model, how
non-uniform they are, where they concentrate (central vs flanking windows), and how consistent
they are across seeds (if attention learned something real, seeds should agree).

Also: a duplicate-gene audit (gene symbols shared between train, validation and test chunks),
the validation r of an MLP run on the same input (--mlp_run), and validation-set predictions
(chunk 17 x 17) of the ensemble and of the best single model, for calibrate.py.

Outputs (--out): controls.csv, attention_summary.json, attention_weights.npz, duplicates.csv,
val_predictions_ensemble.npz, val_predictions_best_single.npz, checks_summary.json
"""
import argparse
import importlib.util
import json
import os
import warnings
from argparse import Namespace

import numpy as np
import pandas as pd
import torch


def load_module(path):
    spec = importlib.util.spec_from_file_location('tm', path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def build_model(tm, ck, n_tracks, device):
    a = ck['args']
    K = len(ck['modules'])
    m = tm.ModuleCoexprModel(a['windows'], a['channels'], a['hidden'], a['gene_dim'], a['pair_hidden'], K, n_tracks,
                             a['dropout'], a['use_module_probs'], aux=a.get('aux', 'cls'),
                             encoder=a.get('encoder', 'mlp'), attn_dim=a.get('attn_dim', 256),
                             attn_layers=a.get('attn_layers', 2), attn_heads=a.get('attn_heads', 4),
                             track_heads=a.get('track_heads', 0)).to(device)
    m.load_state_dict(ck['model_state_dict'])
    return m.eval()


# ---------------------------------------------------------------- encoding variants
def uniform_pool(pool, h):
    """Attention pooling with the learned query replaced by equal weights over windows."""
    x = pool.ln(h)
    d = x.shape[-1]
    W, b = pool.attn.in_proj_weight, pool.attn.in_proj_bias
    v = x @ W[2 * d:].T + b[2 * d:]
    return pool.attn.out_proj(v.mean(1))


def pool_weights(pool, h):
    x = pool.ln(h)
    _, w = pool.attn(pool.q.expand(len(x), -1, -1), x, x, need_weights=True, average_attn_weights=True)
    return w[:, 0, :]                                                   # (N, P)


@torch.no_grad()
def encode(model, x, mode, gen):
    if mode == 'window_shuffle':
        perm = torch.argsort(torch.rand(x.shape[0], x.shape[1], generator=gen, device='cpu'), dim=1).to(x.device)
        x = torch.gather(x, 1, perm.unsqueeze(-1).expand_as(x))
    if model.encoder_type != 'attn' or mode not in ('uniform_pool',):
        if model.encoder_type != 'attn' and mode == 'uniform_pool':
            raise ValueError('uniform_pool needs an attention encoder')
        return model.encode(x)
    h = model.in_drop(model.in_proj(model.ln(x.float())) + model.pos)
    for blk in model.blocks:
        h = blk(h)
    g = model.out(uniform_pool(model.pool, h))
    return g, model.module_head(g)


@torch.no_grad()
def attention_weights(model, x):
    h = model.in_drop(model.in_proj(model.ln(x.float())) + model.pos)
    for blk in model.blocks:
        h = blk(h)
    return pool_weights(model.pool, h)


@torch.no_grad()
def predict_z(model, X, mode, gen, bs=256, tile=64):
    """(n, n, T) Fisher-Z predictions, symmetric, NaN diagonal."""
    gs, ls = [], []
    for s in range(0, len(X), bs):
        g, l = encode(model, X[s:s + bs], mode, gen)
        gs.append(g)
        ls.append(l)
    g, l = torch.cat(gs), torch.cat(ls)
    n = len(X)
    out = None
    for s in range(0, n, tile):
        blk = model.pair_matrix(g[s:s + tile], l[s:s + tile], g, l).float().cpu().numpy()
        if out is None:
            out = np.empty((n, n, blk.shape[-1]), np.float32)
        out[s:s + tile] = blk
    out = (out + out.transpose(1, 0, 2)) / 2
    d = np.arange(n)
    out[d, d, :] = np.nan
    return out


def agg_metrics(tm, z, T_mean, k=10):
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        P = np.nanmean(np.tanh(z), -1)
    return tm.panel_metrics(P, T_mean, k)


def true_tensor(tm, data_path, chunks):
    sizes = {c: len(tm.gene_names(data_path, c)) for c in chunks}
    pos, s = {}, 0
    for c in chunks:
        pos[c] = np.arange(s, s + sizes[c])
        s += sizes[c]
    T = None
    for a in chunks:
        for b in chunks:
            if a > b:
                continue
            blk = tm.corr_block(data_path, a, b)
            if T is None:
                T = np.full((s, s, blk.shape[2]), np.nan, np.float32)
            T[np.ix_(pos[a], pos[b])] = blk
            if a != b:
                T[np.ix_(pos[b], pos[a])] = blk.transpose(1, 0, 2)
    d = np.arange(s)
    T[d, d, :] = np.nan
    return T


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--runs', nargs='+', required=True, help='run dirs (each with model_best.pt)')
    ap.add_argument('--train_script', default='train_module_coexpr.py')
    ap.add_argument('--mlp_run', default=None, help='run dir of an MLP on the same input (for its validation r)')
    ap.add_argument('--out', required=True)
    ap.add_argument('--seed', type=int, default=0)
    args = ap.parse_args()
    warnings.simplefilter('ignore', RuntimeWarning)
    os.makedirs(args.out, exist_ok=True)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    tm = load_module(args.train_script)

    cks = [torch.load(os.path.join(r, 'model_best.pt'), map_location=device, weights_only=False) for r in args.runs]
    a0 = cks[0]['args']
    for ck in cks[1:]:
        for key in ('windows', 'channels', 'test_chunks', 'val_chunk', 'train_chunks'):
            assert ck['args'][key] == a0[key], f'runs differ in {key}'
    data_path = a0['data_path']
    test_chunks, V = tm.parse_chunks(a0['test_chunks']), a0['val_chunk']
    train_chunks = tm.parse_chunks(a0['train_chunks'])
    ns = Namespace(**{**a0, 'cache_dir': a0['cache_dir']})
    feats = tm.load_features(ns, test_chunks + [V], device)
    Xt = torch.cat([feats[c] for c in test_chunks])
    Xv = feats[V]
    T_test = true_tensor(tm, data_path, test_chunks)
    T_val = true_tensor(tm, data_path, [V])
    Tm_test, Tm_val = np.nanmean(T_test, -1), np.nanmean(T_val, -1)
    n_tracks = T_test.shape[2]
    models = [build_model(tm, ck, n_tracks, device) for ck in cks]
    names = [os.path.basename(os.path.normpath(r)) for r in args.runs]
    print(f'{len(models)} models | test {test_chunks} ({len(Xt)} genes) | val chunk {V}', flush=True)

    # ---------------- controls
    modes = ['normal', 'shuffled_genes', 'window_shuffle']
    if all(m.encoder_type == 'attn' for m in models):
        modes.append('uniform_pool')
    rows, repro = [], {}
    perm = np.random.default_rng(args.seed).permutation(len(Xt))
    for mode in modes:
        zsum = None
        for name, run, model in zip(names, args.runs, models):
            gen = torch.Generator().manual_seed(args.seed)
            X = Xt[torch.as_tensor(perm, device=device)] if mode == 'shuffled_genes' else Xt
            z = predict_z(model, X, 'normal' if mode == 'shuffled_genes' else mode, gen)
            met = agg_metrics(tm, z, Tm_test)
            rows.append({'condition': mode, 'model': name, 'agg_r': met['pearson_r'], 'top10': met['topk_prec']})
            if mode == 'normal':
                saved = np.load(os.path.join(run, 'test_evaluation', 'predictions.npz'))['pred_r']
                diff = np.nanmax(np.abs(np.tanh(z) - saved))
                repro[name] = float(diff)
            zsum = z.astype(np.float64) if zsum is None else zsum + z
            print(f'  {mode:15s} {name:22s} agg r {met["pearson_r"]:+.4f}  top10 {met["topk_prec"]:.4f}', flush=True)
        met = agg_metrics(tm, zsum / len(models), Tm_test)
        rows.append({'condition': mode, 'model': 'ENSEMBLE', 'agg_r': met['pearson_r'], 'top10': met['topk_prec']})
        print(f'  {mode:15s} {"ENSEMBLE":22s} agg r {met["pearson_r"]:+.4f}  top10 {met["topk_prec"]:.4f}', flush=True)
        del zsum
    ctrl = pd.DataFrame(rows)
    ctrl.to_csv(os.path.join(args.out, 'controls.csv'), index=False)
    print(f'max |reproduced - saved| test prediction per model: {repro}')

    # ---------------- validation predictions for calibration
    zv = [predict_z(m, Xv, 'normal', None) for m in models]
    ens_val = np.tanh(np.mean(zv, 0)).astype(np.float32)
    np.savez_compressed(os.path.join(args.out, 'val_predictions_ensemble.npz'), pred_r=ens_val, true_r=T_val)
    iv = np.triu_indices(len(T_val), 1)
    pv, tv = np.nanmean(ens_val, -1)[iv], np.nanmean(T_val, -1)[iv]
    okv = np.isfinite(pv) & np.isfinite(tv)
    val_r_ensemble = float(np.corrcoef(pv[okv], tv[okv])[0, 1])
    print(f"ENSEMBLE validation r (aggregated): {val_r_ensemble:.4f}", flush=True)
    best = int(np.argmax([ck.get('best', -1) for ck in cks]))
    np.savez_compressed(os.path.join(args.out, 'val_predictions_best_single.npz'),
                        pred_r=np.tanh(zv[best]).astype(np.float32), true_r=T_val)
    del zv

    # ---------------- attention diagnostics
    att = {}
    if all(m.encoder_type == 'attn' for m in models):
        W = np.stack([torch.cat([attention_weights(m, Xt[s:s + 256]) for s in range(0, len(Xt), 256)]).cpu().numpy()
                      for m in models])                                     # (models, genes, P)
        np.savez_compressed(os.path.join(args.out, 'attention_weights.npz'), weights=W.astype(np.float16),
                            models=np.array(names))
        Pn = W.shape[2]
        ent = -(W * np.log(W + 1e-12)).sum(-1) / np.log(Pn)                 # 1 = uniform
        prof = W.mean(1)                                                    # (models, P)
        c0, c1 = int(Pn * 0.45), int(Pn * 0.55)
        pairs = [(i, j) for i in range(len(models)) for j in range(i + 1, len(models))]
        gene_corr = [np.nanmean([np.corrcoef(W[i, g], W[j, g])[0, 1] for g in range(W.shape[1])]) for i, j in pairs]
        att = {'n_windows': Pn,
               'normalized_entropy_mean': float(ent.mean()),
               'normalized_entropy_per_model': ent.mean(1).tolist(),
               'central_10pct_weight_share': prof[:, c0:c1].sum(1).tolist(),
               'uniform_central_share': (c1 - c0) / Pn,
               'peak_window_per_model': prof.argmax(1).tolist(),
               'profile_corr_between_seeds_mean': float(np.mean([np.corrcoef(prof[i], prof[j])[0, 1] for i, j in pairs])) if pairs else None,
               'per_gene_weight_corr_between_seeds_mean': float(np.mean(gene_corr)) if pairs else None,
               'mean_profile_ensemble': prof.mean(0).tolist()}
        with open(os.path.join(args.out, 'attention_summary.json'), 'w') as f:
            json.dump(att, f, indent=2)

    # ---------------- duplicate-gene audit
    sets = {'train': set(), 'val': set(), 'test': set()}
    for c in train_chunks:
        sets['train'] |= set(tm.gene_names(data_path, c))
    sets['val'] = set(tm.gene_names(data_path, V))
    for c in test_chunks:
        sets['test'] |= set(tm.gene_names(data_path, c))
    dup = [{'gene': g, 'in': '+'.join(k for k in sets if g in sets[k])}
           for g in sorted((sets['test'] & (sets['train'] | sets['val'])) | (sets['val'] & sets['train']))]
    pd.DataFrame(dup, columns=['gene', 'in']).to_csv(os.path.join(args.out, 'duplicates.csv'), index=False)

    mlp_val = None
    if args.mlp_run:
        s = json.load(open(os.path.join(args.mlp_run, 'test_evaluation', 'summary.json')))
        mlp_val = s.get('val_at_selected', {}).get('zs_pearson_r', s.get('val_pearson_r'))
    summary = {'models': names, 'val_r_per_model': [float(ck.get('best', np.nan)) for ck in cks],
               'val_r_ensemble': val_r_ensemble, 'best_single_by_val': names[best], 'best_single_dir': args.runs[best], 'mlp_same_input_val_r': mlp_val,
               'reproduction_max_abs_diff': repro, 'n_duplicate_genes_across_splits': len(dup),
               'controls': ctrl.to_dict(orient='records'), 'attention': att}
    with open(os.path.join(args.out, 'checks_summary.json'), 'w') as f:
        json.dump(summary, f, indent=2)

    pd.set_option('display.width', 200)
    piv = ctrl.pivot(index='model', columns='condition', values='agg_r')[modes]
    print('\n== aggregated r on test pairs under each condition ==')
    print(piv.round(4).to_string())
    print(f'\nvalidation r per model: {dict(zip(names, np.round(summary["val_r_per_model"], 4)))}'
          f' | MLP on same input: {mlp_val}')
    print(f'duplicate gene symbols across train/val/test: {len(dup)}')
    if att:
        print(f"attention: normalized entropy {att['normalized_entropy_mean']:.3f} (1 = uniform) | "
              f"central 10% share {np.mean(att['central_10pct_weight_share']):.3f} (uniform {att['uniform_central_share']:.3f}) | "
              f"profile corr between seeds {att['profile_corr_between_seeds_mean']:.3f} | "
              f"per-gene corr between seeds {att['per_gene_weight_corr_between_seeds_mean']:.3f}")


if __name__ == '__main__':
    main()
