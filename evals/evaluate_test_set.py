#!/usr/bin/env python3
"""
evaluate_test_set.py
Evaluate a trained CrossAttentionCorrelationModel on held-out test chunks.

Design goals (keep it simple / easy to adapt when the model changes):
  * The model class is IMPORTED from the training script (--train_script). Architecture
    changes only ever need to be made in one place. Hyperparameters are read from the
    checkpoint's saved `args` when present (superepoch checkpoints) and fall back to CLI flags
    (needed for the bare `model_final.pt` state_dict).
  * Inference is done ONCE for the full test x test tensor (N_test, N_test, n_exp), cached to
    predictions.npz. Every analysis is a plain function `fn(ctx, out_dir) -> dict` registered
    in ANALYSES, so adding a plot = adding one function. Re-run with --reuse_predictions to
    iterate on plots without re-running the model.
  * All metrics are in raw correlation space (r), not Fisher Z. Metrics live in METRICS.

Outputs (in --output_dir):
  predictions.npz, test_genes.csv, selected_genes.csv, summary.json,
  01_scatter_all_test_pairs.png, 02_coexpression_heatmaps.png,
  03_gene_grid_vs_test.png, 04_gene_grid_vs_train.png,
  05_per_gene_performance.png, 06_high_coexpression_retrieval.png
"""

import argparse
import importlib.util
import json
import os
import time
import warnings

import h5py
import numpy as np
import pandas as pd
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.cluster.hierarchy import leaves_list, linkage
from scipy.spatial.distance import squareform
from scipy.stats import spearmanr
from tqdm import tqdm

EMB_KEY = '_orig_mod.transformer.7'
_trapz = getattr(np, 'trapezoid', None) or np.trapz


# ============================================================================
# ARGUMENTS
# ============================================================================
def parse_args():
    p = argparse.ArgumentParser(description='Evaluate cross-attention model on test chunks')
    # Paths
    p.add_argument('--train_script', type=str, required=True,
                   help='Path to the training .py file (model class is imported from it)')
    p.add_argument('--model_path', type=str, required=True,
                   help='Checkpoint: model_superepoch_N.pt (preferred, carries args) or model_final.pt')
    p.add_argument('--data_path', type=str, required=True, help='data_chunks directory')
    p.add_argument('--output_dir', type=str, default='./test_evaluation')
    p.add_argument('--gene_names_dir', type=str, default=None,
                   help='Dir with chunk_N_gene_mapping.csv files (optional)')
    # Chunk layout
    p.add_argument('--test_chunks', type=int, nargs='+', default=[18, 19, 20])
    p.add_argument('--train_chunks', type=int, nargs='+', default=None,
                   help='Explicit train chunk ids. Default: 0..n_train_chunks-1')
    p.add_argument('--n_train_chunks', type=int, default=18)
    # Evaluation knobs
    p.add_argument('--batch_size', type=int, default=80)
    p.add_argument('--agg_method', type=str, default='max', choices=['max', 'mean'],
                   help='How to collapse the experiment axis to a single r per gene pair')
    p.add_argument('--max_genes_per_test_chunk', type=int, default=None,
                   help='Randomly subsample test genes per chunk (speeds up the N^2 inference)')
    p.add_argument('--heatmap_max_genes', type=int, default=400)
    p.add_argument('--genes_per_bin', type=int, default=5)
    p.add_argument('--bin_edges', type=float, nargs='+',
                   default=[0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9],
                   help='Edges of max-r intervals used to pick example genes')
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--reuse_predictions', action='store_true',
                   help='Load predictions.npz from output_dir instead of running the model')
    p.add_argument('--skip_train_grid', action='store_true',
                   help='Skip the (slower) selected-genes-vs-training-genes analysis')
    # Architecture fallbacks (only used if the checkpoint has no saved args)
    p.add_argument('--input_dim', type=int, default=1536)
    p.add_argument('--internal_dim', type=int, default=512)
    p.add_argument('--num_heads', type=int, default=8)
    p.add_argument('--num_cross_attn_blocks', type=int, default=2)
    p.add_argument('--ffn_hidden_multiplier', type=int, default=1)
    p.add_argument('--mlp_hidden_dims', type=int, nargs='+', default=[256, 128])
    p.add_argument('--dropout', type=float, default=0.2)
    p.add_argument('--use_mean_pooling', action='store_true')
    p.add_argument('--gpu_cache_chunk_size', type=int, default=50)
    args = p.parse_args()
    if args.train_chunks is None:
        args.train_chunks = list(range(args.n_train_chunks))
    args.use_attention_pooling = not args.use_mean_pooling
    return args


# ============================================================================
# MODEL (imported from the training script)
# ============================================================================
# Constructor kwargs pulled from checkpoint args / CLI. Extend when the model grows new knobs.
MODEL_KWARGS = ['input_dim', 'internal_dim', 'num_heads', 'num_cross_attn_blocks',
                'ffn_hidden_multiplier', 'mlp_hidden_dims', 'dropout',
                'use_attention_pooling', 'gpu_cache_chunk_size']


def load_training_module(path):
    spec = importlib.util.spec_from_file_location('train_mod', path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def build_model(train_mod, ckpt_path, cli_args, device):
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    if isinstance(ckpt, dict) and 'model_state_dict' in ckpt:
        state, saved = ckpt['model_state_dict'], ckpt.get('args', {}) or {}
        print(f"Checkpoint carries training args -> architecture read from checkpoint")
    else:
        state, saved = ckpt, {}
        print("Bare state_dict -> architecture read from CLI flags (make sure they match training!)")
    if saved and hasattr(train_mod, 'build_model_from_args'):
        model = train_mod.build_model_from_args(saved).to(device)   # new-style training script
        kwargs = {k: saved.get(k) for k in getattr(train_mod, 'MODEL_ARG_NAMES', [])}
    else:
        kwargs = {k: saved.get(k, getattr(cli_args, k)) for k in MODEL_KWARGS}
        model = train_mod.CrossAttentionCorrelationModel(**kwargs).to(device)
    model.load_state_dict(state)
    model.eval()
    print(f"Model params: {sum(p.numel() for p in model.parameters()):,} | kwargs: {kwargs}")
    return model, kwargs


# ============================================================================
# DATA
# ============================================================================
def load_embeddings(chunk, data_path):
    path = os.path.join(data_path, 'chunk_gene_embeddings', f'chunk_{chunk}_borzoi_embeddings.h5')
    with h5py.File(path, 'r') as f:
        return f[EMB_KEY][:]


def load_corr_block(i, j, data_path):
    """Raw correlations oriented as (n_i, n_j, n_exp). Files are stored as chunk_{max}_{min}."""
    a, b = max(i, j), min(i, j)
    arr = np.load(os.path.join(data_path, 'chunk_gene_corr_tensors',
                               f'chunk_{a}_{b}_gene_corr_tensor.npy'))
    return arr if i >= j else arr.transpose(1, 0, 2)


def load_gene_names(chunk, gene_names_dir):
    if gene_names_dir is None:
        return None
    path = os.path.join(gene_names_dir, f'chunk_{chunk}_gene_mapping.csv')
    if not os.path.exists(path):
        return None
    df = pd.read_csv(path)
    for col in ['gene_name', 'gene', 'name', 'Gene', 'Gene_Name']:
        if col in df.columns:
            return df[col].astype(str).tolist()
    return df.iloc[:, 0].astype(str).tolist()


def build_test_set(args, model, rng):
    """Concatenate all test chunks into one gene set. Returns (meta, emb_gpu, true_r)."""
    rows, emb_parts, keep = [], [], {}
    for c in args.test_chunks:
        emb = load_embeddings(c, args.data_path)
        idx = np.arange(emb.shape[0])
        if args.max_genes_per_test_chunk and len(idx) > args.max_genes_per_test_chunk:
            idx = np.sort(rng.choice(len(idx), args.max_genes_per_test_chunk, replace=False))
        keep[c] = idx
        names = load_gene_names(c, args.gene_names_dir)
        for k in idx:
            rows.append({'chunk': c, 'local_idx': int(k),
                         'name': names[k] if names else f'chunk{c}_gene{k}'})
        # avoid a full in-RAM copy of the chunk (~25 MB/gene) when not subsampling
        emb_parts.append(model.cache_chunk(emb if len(idx) == emb.shape[0] else emb[idx]))
        del emb
        print(f"  test chunk {c}: {len(idx)} genes")
    meta = pd.DataFrame(rows)
    emb_gpu = torch.cat(emb_parts, dim=0)

    N = len(meta)
    pos = {c: np.where(meta['chunk'].values == c)[0] for c in args.test_chunks}
    true_r = None
    for a in args.test_chunks:
        for b in args.test_chunks:
            if a > b:
                continue
            blk = load_corr_block(a, b, args.data_path)[np.ix_(keep[a], keep[b])]
            if true_r is None:
                true_r = np.full((N, N, blk.shape[2]), np.nan, dtype=np.float32)
            true_r[np.ix_(pos[a], pos[b])] = blk
            if a != b:
                true_r[np.ix_(pos[b], pos[a])] = blk.transpose(1, 0, 2)
    return meta, emb_gpu, true_r


# ============================================================================
# INFERENCE
# ============================================================================
@torch.no_grad()
def predict_pairs(model, emb_a_gpu, emb_b_gpu, ia, ib, batch_size, device, desc='predict'):
    """Predict raw-r correlations for pairs (ia[k], ib[k]). Returns (n_pairs, n_exp)."""
    out = []
    ia_t = torch.as_tensor(ia, device=device)
    ib_t = torch.as_tensor(ib, device=device)
    for s in tqdm(range(0, len(ia), batch_size), desc=desc, leave=False):
        ea = emb_a_gpu[ia_t[s:s + batch_size]].float()
        eb = emb_b_gpu[ib_t[s:s + batch_size]].float()
        with torch.amp.autocast('cuda', enabled=(device.type == 'cuda')):
            z = model(ea, eb)
        out.append(torch.tanh(z.float()).cpu().numpy())  # Fisher Z -> r
    return np.concatenate(out, axis=0)


def predict_block(model, emb_a_gpu, emb_b_gpu, batch_size, device, symmetric=False, desc='predict'):
    """Full (nA, nB, n_exp) prediction tensor. symmetric=True predicts i<j once and mirrors."""
    nA, nB = len(emb_a_gpu), len(emb_b_gpu)
    if symmetric:
        ia, ib = np.triu_indices(nA, k=1)
    else:
        ia, ib = [x.ravel() for x in np.meshgrid(np.arange(nA), np.arange(nB), indexing='ij')]
    preds = predict_pairs(model, emb_a_gpu, emb_b_gpu, ia, ib, batch_size, device, desc)
    block = np.full((nA, nB, preds.shape[1]), np.nan, dtype=np.float32)
    block[ia, ib] = preds
    if symmetric:
        block[ib, ia] = preds
    return block


# ============================================================================
# METRICS (raw correlation space) — add/remove entries in METRICS as needed
# ============================================================================
def _valid(pred, true):
    pred, true = np.asarray(pred).ravel(), np.asarray(true).ravel()
    m = ~(np.isnan(pred) | np.isnan(true))
    return pred[m], true[m]


def pearson(pred, true):
    p, t = _valid(pred, true)
    if len(p) < 3 or p.std() == 0 or t.std() == 0:
        return float('nan')
    return float(np.corrcoef(p, t)[0, 1])


def spearman(pred, true):
    p, t = _valid(pred, true)
    if len(p) < 3:
        return float('nan')
    return float(spearmanr(p, t).correlation)


METRICS = {
    'pearson_r': pearson,
    'spearman_r': spearman,
    'mae': lambda p, t: float(np.mean(np.abs(np.subtract(*_valid(p, t))))),
    'rmse': lambda p, t: float(np.sqrt(np.mean(np.subtract(*_valid(p, t)) ** 2))),
    'bias': lambda p, t: float(np.mean(np.subtract(*_valid(p, t)))),
    'n': lambda p, t: int(len(_valid(p, t)[0])),
}


def compute_metrics(pred, true):
    return {k: f(pred, true) for k, f in METRICS.items()}


def agg_exps(arr, method):
    """Collapse the experiment axis -> single r per pair."""
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        return np.nanmax(arr, axis=-1) if method == 'max' else np.nanmean(arr, axis=-1)


# ============================================================================
# ANALYSES — each is fn(ctx, out_dir) -> dict (goes into summary.json)
# ctx fields: args, model, device, rng, meta, emb_gpu, true_r, pred_r, true_agg, pred_agg,
#             (added along the way) selected, train_true, train_pred
# ============================================================================
def _diag_line(ax):
    ax.plot([-1, 1], [-1, 1], 'r--', lw=1)
    ax.set_xlim(-1, 1); ax.set_ylim(-1, 1)


def analysis_scatter_all_pairs(ctx, out_dir):
    """Requested #1: predicted vs true for every test-test pair (+ per-experiment breakdown)."""
    iu, ju = np.triu_indices(len(ctx.meta), k=1)
    t_all, p_all = ctx.true_r[iu, ju], ctx.pred_r[iu, ju]          # (n_pairs, n_exp)
    t_agg, p_agg = ctx.true_agg[iu, ju], ctx.pred_agg[iu, ju]      # (n_pairs,)
    m_all, m_agg = compute_metrics(p_all, t_all), compute_metrics(p_agg, t_agg)
    per_exp = [compute_metrics(p_all[:, e], t_all[:, e]) for e in range(t_all.shape[1])]

    fig, axes = plt.subplots(1, 3, figsize=(19, 6))
    for ax, (t, p, mm, ttl) in zip(axes[:2], [
        (t_all, p_all, m_all, 'All (pair, experiment) values'),
        (t_agg, p_agg, m_agg, f'{ctx.args.agg_method}-aggregated over experiments')]):
        pv, tv = _valid(p, t)
        hb = ax.hexbin(tv, pv, gridsize=80, bins='log', cmap='viridis', extent=(-1, 1, -1, 1))
        _diag_line(ax)
        ax.set_xlabel('true r'); ax.set_ylabel('predicted r')
        ax.set_title(f"{ttl}\nPearson R={mm['pearson_r']:.3f}  Spearman={mm['spearman_r']:.3f}  "
                     f"MAE={mm['mae']:.3f}  n={mm['n']:,}")
        fig.colorbar(hb, ax=ax, label='log10(count)')
    ax = axes[2]
    x = np.arange(len(per_exp))
    ax.bar(x - 0.2, [d['pearson_r'] for d in per_exp], width=0.4, label='Pearson R')
    ax.bar(x + 0.2, [d['mae'] for d in per_exp], width=0.4, label='MAE')
    ax.set_xticks(x); ax.set_xlabel('experiment index'); ax.set_title('Per-experiment performance')
    ax.legend(); ax.grid(alpha=0.3, axis='y')
    fig.suptitle('Test-test gene pairs (no gene seen in training)')
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, '01_scatter_all_test_pairs.png'), dpi=140)
    plt.close(fig)
    return {'all_values': m_all, 'aggregated': m_agg, 'per_experiment': per_exp}


def analysis_heatmaps(ctx, out_dir):
    """Requested #2: true / predicted / (pred - true) heatmaps, hierarchically ordered on truth."""
    N = len(ctx.meta)
    sub = np.sort(ctx.rng.choice(N, min(N, ctx.args.heatmap_max_genes), replace=False))
    T = ctx.true_agg[np.ix_(sub, sub)].copy()
    P = ctx.pred_agg[np.ix_(sub, sub)].copy()

    # Hierarchical clustering on the TRUE matrix (distance = 1 - r)
    D = 1.0 - np.nan_to_num(T, nan=0.0)
    D = (D + D.T) / 2.0
    np.fill_diagonal(D, 0.0)
    order = leaves_list(linkage(squareform(D, checks=False), method='average', optimal_ordering=False))
    T, P = T[np.ix_(order, order)], P[np.ix_(order, order)]
    Dif = P - T
    lim = np.nanpercentile(np.abs(Dif), 99)

    fig, axes = plt.subplots(1, 3, figsize=(21, 7))
    cmap = plt.get_cmap('RdBu_r').copy(); cmap.set_bad('lightgray')
    for ax, M, ttl, vmin, vmax in [
        (axes[0], T, f'True co-expression ({ctx.args.agg_method} over exps)', -1, 1),
        (axes[1], P, 'Predicted co-expression', -1, 1),
        (axes[2], Dif, 'Predicted - True', -lim, lim)]:
        im = ax.imshow(M, cmap=cmap, vmin=vmin, vmax=vmax, interpolation='nearest')
        ax.set_title(ttl); ax.set_xticks([]); ax.set_yticks([])
        fig.colorbar(im, ax=ax, fraction=0.046)
    fig.suptitle(f'{len(sub)} test genes, rows/cols ordered by average-linkage clustering of the true matrix')
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, '02_coexpression_heatmaps.png'), dpi=140)
    plt.close(fig)
    ordered_genes = ctx.meta.iloc[sub[order]].copy()
    ordered_genes.to_csv(os.path.join(out_dir, 'heatmap_gene_order.csv'), index=False)
    return {'n_genes': int(len(sub)), 'diff_abs_p99': float(lim)}


def analysis_select_genes(ctx, out_dir):
    """Pick genes_per_bin random test genes in each max-r interval (used by the two grids)."""
    gene_max = np.nanmax(np.where(np.isnan(ctx.true_agg), -np.inf, ctx.true_agg), axis=1)
    edges = ctx.args.bin_edges
    picks = []
    for b in range(len(edges) - 1):
        cand = np.where((gene_max >= edges[b]) & (gene_max < edges[b + 1]))[0]
        if len(cand) < ctx.args.genes_per_bin:
            print(f"  WARNING: only {len(cand)} genes with max r in [{edges[b]}, {edges[b+1]})")
        chosen = ctx.rng.choice(cand, min(len(cand), ctx.args.genes_per_bin), replace=False)
        for g in chosen:
            picks.append({'bin_idx': b, 'bin': f'[{edges[b]:.1f},{edges[b+1]:.1f})',
                          'gene_idx': int(g), 'chunk': int(ctx.meta.chunk[g]),
                          'local_idx': int(ctx.meta.local_idx[g]),
                          'name': ctx.meta.name[g], 'max_r': float(gene_max[g])})
    ctx.selected = pd.DataFrame(picks)
    ctx.selected.to_csv(os.path.join(out_dir, 'selected_genes.csv'), index=False)
    return {'n_selected': len(ctx.selected),
            'gene_max_r_hist': np.histogram(gene_max[np.isfinite(gene_max)], bins=edges)[0].tolist()}


def plot_gene_grid(ctx, xy_fn, suptitle, out_path):
    sel, edges, ncols = ctx.selected, ctx.args.bin_edges, ctx.args.genes_per_bin
    nrows = len(edges) - 1
    fig, axes = plt.subplots(nrows, ncols, figsize=(3.3 * ncols, 3.3 * nrows), squeeze=False)
    per_gene = {}
    for b in range(nrows):
        rows = sel[sel.bin_idx == b]
        for c in range(ncols):
            ax = axes[b, c]
            if c >= len(rows):
                ax.axis('off')
                if c == 0:
                    ax.text(0.5, 0.5, f"no genes with max r in\n[{edges[b]:.1f},{edges[b+1]:.1f})",
                            ha='center', va='center', transform=ax.transAxes, color='gray')
                continue
            row = rows.iloc[c]
            x, y = xy_fn(row)
            r = pearson(y, x)
            per_gene[row['name']] = r
            p, t = _valid(y, x)
            ax.scatter(t, p, s=2, alpha=0.15, rasterized=True)
            _diag_line(ax)
            ax.set_title(f"{row['name']} (chunk {int(row.chunk)})\nmax r={row.max_r:.2f}   R={r:.3f}",
                         fontsize=9)
            if c == 0:
                ax.set_ylabel(f"max r in {row['bin']}\npredicted r")
            if b == nrows - 1:
                ax.set_xlabel('true r')
    fig.suptitle(suptitle, y=1.0)
    fig.tight_layout()
    fig.savefig(out_path, dpi=130)
    plt.close(fig)
    return per_gene


def analysis_gene_grid_vs_test(ctx, out_dir):
    """Requested #3: selected genes vs all OTHER test genes (all experiments as points)."""
    per_gene = plot_gene_grid(
        ctx,
        lambda row: (ctx.true_r[int(row.gene_idx)].ravel(), ctx.pred_r[int(row.gene_idx)].ravel()),
        'Selected test genes vs all other TEST genes (both genes unseen in training)',
        os.path.join(out_dir, '03_gene_grid_vs_test.png'))
    return {'per_gene_pearson': per_gene}


def analysis_gene_grid_vs_train(ctx, out_dir):
    """Requested #4: the same selected genes vs all TRAINING genes."""
    if ctx.args.skip_train_grid:
        return {'skipped': True}
    sel = ctx.selected
    sel_emb = ctx.emb_gpu[torch.as_tensor(sel.gene_idx.values, device=ctx.device)]
    true_parts, pred_parts = [], []
    for tc in ctx.train_chunks:
        emb = load_embeddings(tc, ctx.args.data_path)
        emb_gpu = ctx.model.cache_chunk(emb)
        del emb
        pred = predict_block(ctx.model, sel_emb, emb_gpu, ctx.args.batch_size, ctx.device,
                             symmetric=False, desc=f'selected vs train chunk {tc}')
        true = np.full_like(pred, np.nan)
        for test_c in sel.chunk.unique():
            blk = load_corr_block(int(test_c), tc, ctx.args.data_path)    # (n_test_c, n_tc, E)
            rows = np.where(sel.chunk.values == test_c)[0]
            true[rows] = blk[sel.local_idx.values[rows]]
        true_parts.append(true); pred_parts.append(pred)
        del emb_gpu
        torch.cuda.empty_cache()
    ctx.train_true = np.concatenate(true_parts, axis=1)   # (n_sel, n_train_genes, E)
    ctx.train_pred = np.concatenate(pred_parts, axis=1)
    pos = {int(g): i for i, g in enumerate(sel.gene_idx.values)}
    per_gene = plot_gene_grid(
        ctx,
        lambda row: (ctx.train_true[pos[int(row.gene_idx)]].ravel(),
                     ctx.train_pred[pos[int(row.gene_idx)]].ravel()),
        f'Selected test genes vs all TRAINING genes (chunks {ctx.train_chunks[0]}-{ctx.train_chunks[-1]})',
        os.path.join(out_dir, '04_gene_grid_vs_train.png'))
    return {'overall': compute_metrics(ctx.train_pred, ctx.train_true), 'per_gene_pearson': per_gene}


def analysis_per_gene_performance(ctx, out_dir):
    """Bonus #1: per-gene Pearson R for EVERY test gene, and how it depends on the gene's
    strongest true co-expression partner (are 'boring' genes just unpredictable?)."""
    N = len(ctx.meta)
    gene_r = np.array([pearson(ctx.pred_r[g], ctx.true_r[g]) for g in range(N)])
    gene_max = np.nanmax(np.where(np.isnan(ctx.true_agg), -np.inf, ctx.true_agg), axis=1)
    gene_mae = np.array([METRICS['mae'](ctx.pred_r[g], ctx.true_r[g]) for g in range(N)])
    df = ctx.meta.copy()
    df['pearson_r'], df['mae'], df['max_true_r'] = gene_r, gene_mae, gene_max
    df.to_csv(os.path.join(out_dir, 'per_gene_performance.csv'), index=False)

    fig, axes = plt.subplots(1, 3, figsize=(19, 5.5))
    ok = np.isfinite(gene_r)
    axes[0].hist(gene_r[ok], bins=40, edgecolor='black', alpha=0.75)
    axes[0].axvline(np.nanmedian(gene_r), color='r', ls='--', label=f'median={np.nanmedian(gene_r):.3f}')
    axes[0].set_xlabel('per-gene Pearson R (pred vs true, all partners x exps)')
    axes[0].set_ylabel('genes'); axes[0].legend(); axes[0].grid(alpha=0.3)
    for c in ctx.args.test_chunks:
        m = ok & (ctx.meta.chunk.values == c) & np.isfinite(gene_max)
        axes[1].scatter(gene_max[m], gene_r[m], s=6, alpha=0.5, label=f'chunk {c}')
    axes[1].set_xlabel("gene's max true r with any test gene"); axes[1].set_ylabel('per-gene Pearson R')
    axes[1].set_title('Predictability vs strength of best partner'); axes[1].legend(); axes[1].grid(alpha=0.3)
    # Calibration: mean predicted r per true-r bin (aggregated pairs)
    iu, ju = np.triu_indices(N, k=1)
    t, p = _valid(ctx.pred_agg[iu, ju], ctx.true_agg[iu, ju])[::-1]
    edges = np.linspace(-1, 1, 21)
    centers = (edges[:-1] + edges[1:]) / 2
    means = np.array([p[(t >= lo) & (t < hi)].mean() if np.any((t >= lo) & (t < hi)) else np.nan
                      for lo, hi in zip(edges[:-1], edges[1:])])
    sds = np.array([p[(t >= lo) & (t < hi)].std() if np.any((t >= lo) & (t < hi)) else np.nan
                    for lo, hi in zip(edges[:-1], edges[1:])])
    axes[2].errorbar(centers, means, yerr=sds, fmt='o-', capsize=3)
    _diag_line(axes[2])
    axes[2].set_xlabel('true r (binned)'); axes[2].set_ylabel('mean predicted r ± sd')
    axes[2].set_title('Calibration (regression to the mean shows as slope < 1)'); axes[2].grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, '05_per_gene_performance.png'), dpi=140)
    plt.close(fig)
    return {'per_gene_pearson_median': float(np.nanmedian(gene_r)),
            'per_gene_pearson_mean': float(np.nanmean(gene_r)),
            'frac_genes_pearson_gt_0.3': float(np.mean(gene_r[ok] > 0.3)),
            'calibration_bins': centers.tolist(), 'calibration_mean_pred': means.tolist()}


def analysis_retrieval(ctx, out_dir):
    """Bonus #2: can predicted r retrieve strongly co-expressed pairs? Precision-recall for
    'true r >= threshold', ranking pairs by predicted r. This is the question that matters for
    downstream module detection more than global MAE does."""
    iu, ju = np.triu_indices(len(ctx.meta), k=1)
    p, t = _valid(ctx.pred_agg[iu, ju], ctx.true_agg[iu, ju])
    order = np.argsort(-p)
    t_sorted = p_sorted = None
    t_sorted = t[order]
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.5))
    out = {}
    for thr in [0.5, 0.6, 0.7, 0.8]:
        label = (t_sorted >= thr).astype(np.int64)
        n_pos = label.sum()
        if n_pos == 0:
            continue
        tp = np.cumsum(label)
        precision = tp / np.arange(1, len(label) + 1)
        recall = tp / n_pos
        auprc = float(_trapz(precision, recall))
        step = max(1, len(label) // 5000)
        axes[0].plot(recall[::step], precision[::step], label=f'true r ≥ {thr}: AUPRC={auprc:.3f} (base={n_pos/len(label):.4f})')
        # precision@k for the top-ranked pairs
        ks = np.unique(np.logspace(1, np.log10(len(label)), 60).astype(int))
        axes[1].plot(ks, precision[ks - 1], label=f'true r ≥ {thr}')
        out[f'thr_{thr}'] = {'n_positive': int(n_pos), 'prevalence': float(n_pos / len(label)),
                             'auprc': auprc, 'precision_at_1000': float(precision[min(999, len(label) - 1)])}
    axes[0].set_xlabel('recall'); axes[0].set_ylabel('precision'); axes[0].set_title('Retrieving high co-expression pairs by predicted r')
    axes[0].legend(fontsize=8); axes[0].grid(alpha=0.3)
    axes[1].set_xscale('log'); axes[1].set_xlabel('k (top-k pairs by predicted r)'); axes[1].set_ylabel('precision@k')
    axes[1].set_title('Precision among the top-k predicted pairs'); axes[1].legend(fontsize=8); axes[1].grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, '06_high_coexpression_retrieval.png'), dpi=140)
    plt.close(fig)
    return out


# Order matters only in that select_genes must precede the two grids.
ANALYSES = [
    ('scatter_all_test_pairs', analysis_scatter_all_pairs),
    ('heatmaps', analysis_heatmaps),
    ('select_genes', analysis_select_genes),
    ('gene_grid_vs_test', analysis_gene_grid_vs_test),
    ('gene_grid_vs_train', analysis_gene_grid_vs_train),
    ('per_gene_performance', analysis_per_gene_performance),
    ('high_coexpression_retrieval', analysis_retrieval),
]


# ============================================================================
# MAIN
# ============================================================================
class Ctx:
    pass


def main():
    args = parse_args()
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    os.makedirs(args.output_dir, exist_ok=True)
    print(f"Device: {device}")

    train_mod = load_training_module(args.train_script)
    model, model_kwargs = build_model(train_mod, args.model_path, args, device)

    print("\nBuilding test set...")
    meta, emb_gpu, true_r = build_test_set(args, model, rng)
    meta.to_csv(os.path.join(args.output_dir, 'test_genes.csv'), index=False)
    N, E = len(meta), true_r.shape[2]
    print(f"  {N} test genes, {E} experiments, {N*(N-1)//2:,} unique pairs")

    pred_path = os.path.join(args.output_dir, 'predictions.npz')
    if args.reuse_predictions and os.path.exists(pred_path):
        cached = np.load(pred_path)
        pred_r = cached['pred_r']
        assert pred_r.shape == true_r.shape, 'cached predictions do not match current test set'
        print(f"Loaded cached predictions from {pred_path}")
    else:
        t0 = time.time()
        pred_r = predict_block(model, emb_gpu, emb_gpu, args.batch_size, device,
                               symmetric=True, desc='test x test')
        print(f"Inference done in {(time.time()-t0)/60:.1f} min")
        np.savez_compressed(pred_path, pred_r=pred_r, true_r=true_r)

    # Exclude self-correlation everywhere
    d = np.arange(N)
    true_r[d, d, :] = np.nan
    pred_r[d, d, :] = np.nan

    ctx = Ctx()
    ctx.args, ctx.model, ctx.device, ctx.rng = args, model, device, rng
    ctx.meta, ctx.emb_gpu, ctx.true_r, ctx.pred_r = meta, emb_gpu, true_r, pred_r
    ctx.true_agg, ctx.pred_agg = agg_exps(true_r, args.agg_method), agg_exps(pred_r, args.agg_method)
    ctx.train_chunks = args.train_chunks

    summary = {'model_path': args.model_path, 'model_kwargs': model_kwargs,
               'test_chunks': args.test_chunks, 'n_test_genes': N, 'n_experiments': E,
               'agg_method': args.agg_method}
    for name, fn in ANALYSES:
        print(f"\n[{name}]")
        t0 = time.time()
        summary[name] = fn(ctx, args.output_dir)
        print(f"  done in {time.time()-t0:.1f}s")

    with open(os.path.join(args.output_dir, 'summary.json'), 'w') as f:
        json.dump(summary, f, indent=2, default=lambda o: None if isinstance(o, float) and np.isnan(o) else o)

    m = summary['scatter_all_test_pairs']['all_values']
    print("\n" + "=" * 60)
    print(f"TEST-TEST (all values):  Pearson={m['pearson_r']:.4f}  Spearman={m['spearman_r']:.4f}  "
          f"MAE={m['mae']:.4f}  RMSE={m['rmse']:.4f}  n={m['n']:,}")
    print(f"All outputs in {args.output_dir}")


if __name__ == '__main__':
    main()