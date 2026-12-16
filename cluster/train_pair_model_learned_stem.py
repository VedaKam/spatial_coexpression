#!/usr/bin/env python3
"""
train_pair_model.py
Symmetric cross-attention model with a universal pair embedding and per-track heads,
plus a training loop that eliminates the per-pair I/O bottleneck.

Architecture (PairCorrelationModel)
  raw Borzoi embedding (1536 x 4096)
    -> FROZEN stem: strided Conv1d = downsample by --downsample_factor + random projection to
       internal_dim. Frozen so every chunk can be projected ONCE and cached on GPU for the
       whole run (the original static_proj never received gradients either: cache_chunk ran
       under no_grad, so it was already a fixed random projection in effect).
    -> trainable adapter (LayerNorm + Linear) + learned positional embedding
    -> N shared pre-norm self-attention blocks (each gene attends within itself)
    -> M shared pre-norm cross-attention blocks: gene A attends to gene B and B to A with the
       SAME weights (run as one batched call)
    -> learned-query attention pooling -> p_A, p_B
    -> symmetric fusion [p_A + p_B, p_A * p_B, |p_A - p_B|] -> MLP -> LayerNorm
       ==> universal PAIR EMBEDDING e (pair_dim). model.encode_pair() returns it.
    -> n_output_tracks independent small MLP heads, applied in one batched einsum
       ==> one Fisher-Z correlation per track.
  f(A, B) == f(B, A) exactly, as a correlation should be.

Training
  * All chunks projected + cached on GPU at start (--cache_all_chunks; default on). At
    downsample 4 and internal_dim 512 a 1000-gene chunk is ~1 GB fp16, so 18 chunks ~18 GB.
    Otherwise an LRU of --max_cached_chunks chunks.
  * Same histogram-balanced pair sampling as before; masked MSE (or Huber) in Fisher-Z space.
  * AdamW + weight decay, linear warmup + cosine decay driven by training progress (so
    resume just works), grad clipping, gradient accumulation, bf16 autocast.
  * Holdout-chunk validation every --val_every_n_pairs pairs; best checkpoint kept.
  * Checkpoints always contain `args`; evaluate_test_set.py rebuilds the model via
    build_model_from_args(), so architecture flags never need repeating.
"""

import argparse
import json
import math
import os
import time
from collections import OrderedDict

import h5py
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from tqdm import tqdm

EMB_KEY = '_orig_mod.transformer.7'
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True


# ============================================================================
# ARGUMENTS
# ============================================================================
def parse_arguments():
    p = argparse.ArgumentParser(description='Train PairCorrelationModel')
    # Paths
    p.add_argument('--shared_path', type=str, required=True)
    p.add_argument('--output_folder', type=str, default='./model_weights')
    # Data layout
    p.add_argument('--n_chunks', type=int, default=18, help='chunks 0..n-1; the holdout is one of them')
    p.add_argument('--holdout_chunk', type=int, default=None, help='validation chunk (default: n_chunks-1)')
    p.add_argument('--agg_method', type=str, default='max', choices=['mean', 'max'])
    p.add_argument('--num_bins', type=int, default=20)
    p.add_argument('--min_target_count', type=int, default=500)
    p.add_argument('--no_adaptive_target', action='store_true')
    p.add_argument('--val_target_count', type=int, default=500)
    # Model
    p.add_argument('--input_dim', type=int, default=1536)
    p.add_argument('--spatial_dim', type=int, default=4096)
    p.add_argument('--downsample_factor', type=int, default=4, help='stem stride; 1 = no downsampling')
    p.add_argument('--internal_dim', type=int, default=512)
    p.add_argument('--num_heads', type=int, default=8)
    p.add_argument('--num_self_attn_blocks', type=int, default=1)
    p.add_argument('--num_cross_attn_blocks', type=int, default=2)
    p.add_argument('--ffn_hidden_multiplier', type=int, default=2)
    p.add_argument('--pair_dim', type=int, default=256, help='size of the universal pair embedding')
    p.add_argument('--head_hidden_dim', type=int, default=64, help='hidden width of each per-track head')
    p.add_argument('--n_output_tracks', type=int, default=None, help='default: inferred from the corr tensors')
    p.add_argument('--dropout', type=float, default=0.1)
    # Optimisation
    p.add_argument('--n_superepochs', type=int, default=3)
    p.add_argument('--batch_size', type=int, default=256)
    p.add_argument('--accum_steps', type=int, default=1)
    p.add_argument('--lr', type=float, default=3e-4)
    p.add_argument('--weight_decay', type=float, default=0.05)
    p.add_argument('--warmup_frac', type=float, default=0.03, help='fraction of total training spent warming up')
    p.add_argument('--min_lr_ratio', type=float, default=0.05)
    p.add_argument('--grad_clip', type=float, default=1.0)
    p.add_argument('--loss', type=str, default='mse', choices=['mse', 'huber'])
    p.add_argument('--amp_dtype', type=str, default='bf16', choices=['bf16', 'fp16', 'fp32'])
    p.add_argument('--seed', type=int, default=0)
    # Caching
    p.add_argument('--cache_all_chunks', dest='cache_all_chunks', action='store_true', default=True)
    p.add_argument('--no_cache_all_chunks', dest='cache_all_chunks', action='store_false')
    p.add_argument('--max_cached_chunks', type=int, default=3, help='LRU size when not caching everything')
    p.add_argument('--stem_batch', type=int, default=32, help='genes per forward through the stem when caching')
    p.add_argument('--stem_warmup_batches_per_chunk', type=int, default=8,
                   help='raw-input microbatches used for stem warm-up for each training chunk pair; 0 disables warm-up')
    p.add_argument('--stem_microbatch_size', type=int, default=4,
                   help='raw gene pairs per microbatch during learned-stem warm-up (keep small for GPU memory)')
    p.add_argument('--stem_accum_steps', type=int, default=8,
                   help='microbatches accumulated per stem-warm-up optimizer update')
    p.add_argument('--stem_warmup_lr', type=float, default=1e-4,
                   help='learning rate during raw-input stem warm-up')
    p.add_argument('--init_model_from', type=str, default=None,
                   help='optional baseline checkpoint used to initialize model weights; optimizer state is not loaded')
    # Validation / checkpoints
    p.add_argument('--val_every_n_pairs', type=int, default=10)
    p.add_argument('--resume_from', type=str, default=None)
    args = p.parse_args()
    if args.holdout_chunk is None:
        args.holdout_chunk = args.n_chunks - 1
    args.use_adaptive_target = not args.no_adaptive_target
    return args


# ============================================================================
# DATA
# ============================================================================
def load_embeddings(chunk, shared_path):
    path = os.path.join(shared_path, 'chunk_gene_embeddings', f'chunk_{chunk}_borzoi_embeddings.h5')
    with h5py.File(path, 'r') as f:
        return f[EMB_KEY][:]


def corr_path(i, j, shared_path):
    return os.path.join(shared_path, 'chunk_gene_corr_tensors',
                        f'chunk_{max(i, j)}_{min(i, j)}_gene_corr_tensor.npy')


def load_corr_block(i, j, shared_path):
    """Raw correlations oriented (n_i, n_j, n_tracks). Files are stored as chunk_{max}_{min}."""
    arr = np.load(corr_path(i, j, shared_path))
    return arr if i >= j else arr.transpose(1, 0, 2)


def infer_n_tracks(shared_path):
    return int(np.load(corr_path(0, 0, shared_path), mmap_mode='r').shape[2])


def fisher_z(r):
    return np.arctanh(np.clip(r, -0.9999, 0.9999))


def prepare_pairs(corr_block, same_chunk, num_bins, target_count, agg_method, use_adaptive_target):
    """Histogram-balanced gene pairs. Returns indices (n, 2) int64 and Fisher-Z targets (n, T) with NaNs."""
    with np.errstate(all='ignore'):
        agg = np.nanmax(corr_block, axis=2) if agg_method == 'max' else np.nanmean(corr_block, axis=2)
    n_i, n_j = agg.shape
    if same_chunk:
        ii, jj = np.tril_indices(n_i, k=-1)
    else:
        ii, jj = [x.ravel() for x in np.meshgrid(np.arange(n_i), np.arange(n_j), indexing='ij')]
    vals = agg[ii, jj]
    ok = ~np.isnan(vals)
    ii, jj, vals = ii[ok], jj[ok], vals[ok]
    if len(vals) == 0:
        return np.zeros((0, 2), np.int64), np.zeros((0, corr_block.shape[2]), np.float32)

    hist, edges = np.histogram(vals, bins=num_bins)
    if use_adaptive_target:
        strong = [hist[b] for b in range(num_bins) if edges[b] >= 0.4 or edges[b + 1] <= -0.4]
        target_count = max(max(strong) if strong else 0, target_count)
    keep = []
    for b in range(num_bins):
        m = np.where((vals >= edges[b]) & (vals <= edges[b + 1] if b == num_bins - 1 else vals < edges[b + 1]))[0]
        if len(m) > target_count:
            m = np.random.choice(m, target_count, replace=False)
        keep.append(m)
    keep = np.random.permutation(np.concatenate(keep))
    idx = np.stack([ii[keep], jj[keep]], axis=1).astype(np.int64)
    targets = fisher_z(corr_block[idx[:, 0], idx[:, 1], :]).astype(np.float32)
    return idx, targets


# ============================================================================
# MODEL
# ============================================================================
class SelfAttnBlock(nn.Module):
    def __init__(self, d, heads, ffn_dim, dropout):
        super().__init__()
        self.ln1, self.ln2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.attn = nn.MultiheadAttention(d, heads, dropout=dropout, batch_first=True)
        self.ffn = nn.Sequential(nn.Linear(d, ffn_dim), nn.GELU(), nn.Dropout(dropout),
                                 nn.Linear(ffn_dim, d), nn.Dropout(dropout))

    def forward(self, x):
        h = self.ln1(x)
        x = x + self.attn(h, h, h, need_weights=False)[0]
        return x + self.ffn(self.ln2(x))


class CrossAttnBlock(nn.Module):
    def __init__(self, d, heads, ffn_dim, dropout):
        super().__init__()
        self.ln_q, self.ln_kv, self.ln2 = nn.LayerNorm(d), nn.LayerNorm(d), nn.LayerNorm(d)
        self.attn = nn.MultiheadAttention(d, heads, dropout=dropout, batch_first=True)
        self.ffn = nn.Sequential(nn.Linear(d, ffn_dim), nn.GELU(), nn.Dropout(dropout),
                                 nn.Linear(ffn_dim, d), nn.Dropout(dropout))

    def forward(self, q, kv):
        k = self.ln_kv(kv)
        q = q + self.attn(self.ln_q(q), k, k, need_weights=False)[0]
        return q + self.ffn(self.ln2(q))


class AttentionPool(nn.Module):
    """Pooling by a single learned query attending over the sequence."""
    def __init__(self, d, heads, dropout):
        super().__init__()
        self.seed = nn.Parameter(torch.randn(1, 1, d) * 0.02)
        self.ln = nn.LayerNorm(d)
        self.attn = nn.MultiheadAttention(d, heads, dropout=dropout, batch_first=True)

    def forward(self, x):
        x = self.ln(x)
        q = self.seed.expand(x.size(0), -1, -1)
        return self.attn(q, x, x, need_weights=False)[0].squeeze(1)


class TrackHeads(nn.Module):
    """n_tracks independent 2-layer MLPs, evaluated in one batched einsum."""
    def __init__(self, in_dim, hidden, n_tracks, dropout):
        super().__init__()
        self.W1 = nn.Parameter(torch.empty(n_tracks, in_dim, hidden).uniform_(-1, 1) / math.sqrt(in_dim))
        self.b1 = nn.Parameter(torch.zeros(n_tracks, hidden))
        self.W2 = nn.Parameter(torch.empty(n_tracks, hidden, 1).uniform_(-1, 1) / math.sqrt(hidden))
        self.b2 = nn.Parameter(torch.zeros(n_tracks))
        self.drop = nn.Dropout(dropout)

    def forward(self, e):                       # e: (B, in_dim)
        h = torch.einsum('bd,tdh->bth', e, self.W1) + self.b1
        h = self.drop(F.gelu(h))
        return torch.einsum('bth,tho->bto', h, self.W2).squeeze(-1) + self.b2   # (B, T)


class PairCorrelationModel(nn.Module):
    def __init__(self, input_dim=1536, spatial_dim=4096, downsample_factor=4, internal_dim=512,
                 num_heads=8, num_self_attn_blocks=1, num_cross_attn_blocks=2,
                 ffn_hidden_multiplier=2, pair_dim=256, head_hidden_dim=64,
                 n_output_tracks=16, dropout=0.1):
        super().__init__()
        d, ffn = internal_dim, internal_dim * ffn_hidden_multiplier
        self.seq_len = spatial_dim // downsample_factor
        self.n_output_tracks = n_output_tracks

        # Frozen stem: downsample + random projection. Applied once per chunk in cache_chunk().
        self.stem = nn.Conv1d(input_dim, d, kernel_size=downsample_factor, stride=downsample_factor, bias=False)
        nn.init.normal_(self.stem.weight, std=1.0 / math.sqrt(input_dim * downsample_factor))
        # Trainable during the raw-input warm-up. It is frozen before projected
        # features are cached, so the main training phase can retain its cache.

        self.adapter = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, d))
        self.pos = nn.Parameter(torch.randn(1, self.seq_len, d) * 0.02)
        self.in_drop = nn.Dropout(dropout)
        self.self_blocks = nn.ModuleList([SelfAttnBlock(d, num_heads, ffn, dropout) for _ in range(num_self_attn_blocks)])
        self.cross_blocks = nn.ModuleList([CrossAttnBlock(d, num_heads, ffn, dropout) for _ in range(num_cross_attn_blocks)])
        self.pool = AttentionPool(d, num_heads, dropout)
        self.fusion = nn.Sequential(nn.Linear(3 * d, pair_dim), nn.GELU(), nn.Dropout(dropout),
                                    nn.Linear(pair_dim, pair_dim))
        self.pair_norm = nn.LayerNorm(pair_dim)
        self.heads = TrackHeads(pair_dim, head_hidden_dim, n_output_tracks, dropout)

    @torch.no_grad()
    def cache_chunk(self, numpy_array, batch=32):
        """(n, input_dim, spatial_dim) numpy -> (n, seq_len, internal_dim) fp16 on the model's device."""
        dev = self.stem.weight.device
        parts = []
        for i in range(0, len(numpy_array), batch):
            x = torch.from_numpy(np.ascontiguousarray(numpy_array[i:i + batch])).to(dev).float()
            parts.append(self.stem(x).transpose(1, 2).half())
        return torch.cat(parts, dim=0)

    def encode_pair(self, h1, h2):
        """Universal pair embedding (B, pair_dim). Symmetric in (h1, h2)."""
        B = h1.size(0)
        x = torch.cat([h1, h2], dim=0)                       # (2B, L, d): both genes share all weights
        x = self.in_drop(self.adapter(x) + self.pos)
        for blk in self.self_blocks:
            x = blk(x)
        q, kv = x, torch.cat([x[B:], x[:B]], dim=0)           # A attends to B, B attends to A
        for blk in self.cross_blocks:
            q = blk(q, kv)
        p = self.pool(q)
        p1, p2 = p[:B], p[B:]
        z = torch.cat([p1 + p2, p1 * p2, (p1 - p2).abs()], dim=-1)
        return self.pair_norm(self.fusion(z))

    def forward_raw(self, raw1, raw2):
        """Raw Borzoi embeddings -> learned stem -> pair prediction.

        This path is used only during stem warm-up. Do not wrap stem projection
        in no_grad here: the stem must receive gradients during this phase.
        """
        h1 = self.stem(raw1).transpose(1, 2)
        h2 = self.stem(raw2).transpose(1, 2)
        return self.forward(h1, h2)

    def forward(self, h1, h2):
        return self.heads(self.encode_pair(h1, h2))          # (B, n_output_tracks) in Fisher-Z


MODEL_ARG_NAMES = ['input_dim', 'spatial_dim', 'downsample_factor', 'internal_dim', 'num_heads',
                   'num_self_attn_blocks', 'num_cross_attn_blocks', 'ffn_hidden_multiplier',
                   'pair_dim', 'head_hidden_dim', 'n_output_tracks', 'dropout']


def build_model_from_args(args):
    """Used here and by evaluate_test_set.py. `args` may be a Namespace or the dict saved in a checkpoint."""
    a = vars(args) if not isinstance(args, dict) else args
    return PairCorrelationModel(**{k: a[k] for k in MODEL_ARG_NAMES})


# Backwards-compatible alias so older tooling that looks for this name still works.
CrossAttentionCorrelationModel = PairCorrelationModel


# ============================================================================
# CHUNK CACHE
# ============================================================================
class ChunkStore:
    """Projected embedding chunks on GPU, either all of them or an LRU."""
    def __init__(self, model, shared_path, max_cached, stem_batch, pinned=()):
        self.model, self.shared_path, self.max_cached, self.stem_batch = model, shared_path, max_cached, stem_batch
        self.pinned = set(pinned)          # never evicted (the holdout chunk)
        self._cache = OrderedDict()
        self.n_loads = 0

    def get(self, chunk):
        if chunk in self._cache:
            self._cache.move_to_end(chunk)
            return self._cache[chunk]
        evictable = [c for c in self._cache if c not in self.pinned]
        while len(self._cache) >= self.max_cached and evictable:
            old = self._cache.pop(evictable.pop(0))
            del old
            torch.cuda.empty_cache()
        self.n_loads += 1
        emb = load_embeddings(chunk, self.shared_path)
        self._cache[chunk] = self.model.cache_chunk(emb, batch=self.stem_batch)
        del emb
        return self._cache[chunk]

    def preload(self, chunks):
        for c in tqdm(chunks, desc='Caching chunks on GPU'):
            self.get(c)
        gb = sum(t.numel() * t.element_size() for t in self._cache.values()) / 1e9
        print(f"Cached {len(self._cache)} chunks on GPU: {gb:.1f} GB")


def pair_order(pairs, anchored):
    """Random order when everything is cached. Otherwise 'anchored': visit anchor chunks in random
    order and, for each, all its pairs (anchor stays hot in the LRU, partners cycle) -> far fewer
    chunk reloads than a fully random order."""
    if not anchored:
        return np.random.permutation(len(pairs))
    anchors = np.random.permutation(sorted({i for i, _ in pairs}))
    order = []
    for a in anchors:
        mine = [k for k, (i, _) in enumerate(pairs) if i == a]
        order.extend(np.random.permutation(mine).tolist())
    return np.array(order)


# ============================================================================
# METRICS / LOSS / SCHEDULE
# ============================================================================
def masked_loss(pred_z, targ_z, kind):
    m = ~torch.isnan(targ_z)
    if m.sum() == 0:
        return pred_z.sum() * 0.0
    p, t = pred_z[m].float(), targ_z[m].float()
    return F.mse_loss(p, t) if kind == 'mse' else F.smooth_l1_loss(p, t, beta=0.5)


@torch.no_grad()
def compute_metrics(pred_z, targ_z):
    """pred/targ: 1-D tensors of valid (non-NaN) values in Fisher-Z. Reports MSE(Z), MAE(r), Pearson(r)."""
    pred_z, targ_z = pred_z.float(), targ_z.float()
    pr, tr = torch.tanh(pred_z), torch.tanh(targ_z)
    vx, vy = pr - pr.mean(), tr - tr.mean()
    den = vx.norm() * vy.norm()
    return {'mse_z': F.mse_loss(pred_z, targ_z).item(),
            'mae_r': (pr - tr).abs().mean().item(),
            'pearson_r': (vx @ vy / den).item() if den > 1e-8 else 0.0}


def lr_at(progress, base_lr, warmup_frac, min_ratio):
    if progress < warmup_frac:
        return base_lr * progress / max(warmup_frac, 1e-8)
    p = (progress - warmup_frac) / max(1.0 - warmup_frac, 1e-8)
    return base_lr * (min_ratio + (1 - min_ratio) * 0.5 * (1 + math.cos(math.pi * min(p, 1.0))))


@torch.no_grad()
def run_eval(model, emb_a, emb_b, idx, targets_z, batch_size, amp_dtype):
    model.eval()
    idx_t = torch.from_numpy(idx).to(device)
    targ = torch.from_numpy(targets_z).to(device)
    preds, targs = [], []
    for s in range(0, len(idx), batch_size):
        h1 = emb_a[idx_t[s:s + batch_size, 0]].float()
        h2 = emb_b[idx_t[s:s + batch_size, 1]].float()
        with torch.autocast('cuda', dtype=amp_dtype, enabled=amp_dtype is not None):
            p = model(h1, h2)
        t = targ[s:s + batch_size]
        m = ~torch.isnan(t)
        preds.append(p[m].float()); targs.append(t[m])
    model.train()
    if not preds:
        return None
    return compute_metrics(torch.cat(preds), torch.cat(targs))


def fetch_embedding_rows(chunk, rows, shared_path, open_files):
    """Read only requested rows from one HDF5 chunk, including duplicate indices."""
    if chunk not in open_files:
        path = os.path.join(shared_path, 'chunk_gene_embeddings',
                            f'chunk_{chunk}_borzoi_embeddings.h5')
        open_files[chunk] = h5py.File(path, 'r')
    ds = open_files[chunk][EMB_KEY]
    unique_rows, inverse = np.unique(np.asarray(rows, dtype=np.int64), return_inverse=True)
    # h5py fancy indexing requires increasing, duplicate-free indices.
    selected = ds[unique_rows]
    return np.ascontiguousarray(selected[inverse])


def warmup_learned_stem(model, optimizer, scaler, args, pairs_per_se, amp_dtype):
    """Train the stem end-to-end on small raw-input microbatches.

    HDF5 rows are fetched on demand; raw chunks are never copied wholesale to
    GPU. Each chunk pair is read once for target/pair sampling, then discarded.
    """
    if args.stem_warmup_batches_per_chunk <= 0:
        print('Stem warm-up disabled; using the initialized stem unchanged.')
        return
    microbatch = args.stem_microbatch_size
    accum = args.stem_accum_steps
    if microbatch < 1 or accum < 1:
        raise ValueError('stem_microbatch_size and stem_accum_steps must be positive')

    model.train()
    raw_files = {}
    updates = 0
    losses = []
    try:
        for k, (i, j) in enumerate(tqdm(pairs_per_se, desc='Raw-input stem warm-up')):
            corr = load_corr_block(i, j, args.shared_path)
            idx, targ_np = prepare_pairs(corr, i == j, args.num_bins, args.min_target_count,
                                         args.agg_method, args.use_adaptive_target)
            del corr
            if len(idx) == 0:
                continue
            targ = torch.from_numpy(targ_np)
            # Keep each chunk-pair's microbatch count divisible by accumulation
            # steps so every optimizer update has the same effective batch size.
            n_micro = int(math.ceil(args.stem_warmup_batches_per_chunk / accum) * accum)
            optimizer.zero_grad(set_to_none=True)
            for micro in range(n_micro):
                take = np.random.choice(len(idx), size=microbatch, replace=len(idx) < microbatch)
                pair_idx = idx[take]
                raw1_np = fetch_embedding_rows(i, pair_idx[:, 0], args.shared_path, raw_files)
                raw2_np = fetch_embedding_rows(j, pair_idx[:, 1], args.shared_path, raw_files)
                raw1 = torch.from_numpy(raw1_np).to(device=device, non_blocking=True).float()
                raw2 = torch.from_numpy(raw2_np).to(device=device, non_blocking=True).float()
                target = targ[take].to(device=device, non_blocking=True)
                with torch.autocast('cuda', dtype=amp_dtype, enabled=amp_dtype is not None):
                    pred = model.forward_raw(raw1, raw2)
                    loss = masked_loss(pred, target, args.loss)
                scaler.scale(loss / accum).backward()
                losses.append(float(loss.detach().float().item()))
                if (micro + 1) % accum == 0:
                    scaler.unscale_(optimizer)
                    if args.grad_clip > 0:
                        torch.nn.utils.clip_grad_norm_(
                            [p for p in model.parameters() if p.requires_grad], args.grad_clip)
                    for group in optimizer.param_groups:
                        group['lr'] = args.stem_warmup_lr
                    scaler.step(optimizer)
                    scaler.update()
                    optimizer.zero_grad(set_to_none=True)
                    updates += 1
            if (k + 1) % 20 == 0:
                recent = float(np.mean(losses[-20 * n_micro:])) if losses else float('nan')
                print(f'  stem warm-up chunk-pair {k + 1}/{len(pairs_per_se)}; '
                      f'updates={updates}; recent microbatch loss={recent:.4f}')
    finally:
        for f in raw_files.values():
            f.close()
    print(f'Finished raw-input stem warm-up: {updates} optimizer updates; '
          f'mean microbatch loss={np.mean(losses) if losses else float("nan"):.4f}')


# ============================================================================
# MAIN
# ============================================================================
def main():
    args = parse_arguments()
    np.random.seed(args.seed); torch.manual_seed(args.seed)
    os.makedirs(args.output_folder, exist_ok=True)
    if args.n_output_tracks is None:
        args.n_output_tracks = infer_n_tracks(args.shared_path)
    amp_dtype = {'bf16': torch.bfloat16, 'fp16': torch.float16, 'fp32': None}[args.amp_dtype]
    if device.type != 'cuda':
        amp_dtype = None
    # torch.amp.GradScaler(device, ...) is newer than PSC's PyTorch 1.13.1.
    # Fall back to the 1.13-compatible CUDA API when needed.
    if hasattr(torch, 'amp') and hasattr(torch.amp, 'GradScaler'):
        scaler = torch.amp.GradScaler('cuda', enabled=(amp_dtype == torch.float16))
    else:
        scaler = torch.cuda.amp.GradScaler(enabled=(amp_dtype == torch.float16))

    train_chunks = [c for c in range(args.n_chunks) if c != args.holdout_chunk]
    pairs_per_se = [(i, j) for i in train_chunks for j in train_chunks if j <= i]
    print(f"Device: {device} | train chunks: {train_chunks} | holdout: {args.holdout_chunk} | "
          f"{len(pairs_per_se)} chunk pairs/superepoch | tracks: {args.n_output_tracks}")

    model = build_model_from_args(args).to(device)
    if args.init_model_from:
        if args.resume_from:
            raise ValueError('Use only one of --init_model_from and --resume_from')
        init_ck = torch.load(args.init_model_from, map_location=device, weights_only=False)
        model.load_state_dict(init_ck['model_state_dict'])
        print(f"Initialized model weights from {args.init_model_from}; optimizer starts fresh")
    trainable = [p for p in model.parameters() if p.requires_grad]
    print(f"Params: {sum(p.numel() for p in trainable):,} trainable "
          f"(including {model.stem.weight.numel():,} stem params during warm-up) | "
          f"seq_len after downsample: {model.seq_len}")
    decay = [p for p in trainable if p.ndim >= 2]
    no_decay = [p for p in trainable if p.ndim < 2]
    optimizer = torch.optim.AdamW([{'params': decay, 'weight_decay': args.weight_decay},
                                   {'params': no_decay, 'weight_decay': 0.0}],
                                  lr=args.lr, betas=(0.9, 0.98))

    start_se, history, best_val = 0, [], -1.0
    if args.resume_from and os.path.exists(args.resume_from):
        ck = torch.load(args.resume_from, map_location=device, weights_only=False)
        model.load_state_dict(ck['model_state_dict'])
        optimizer.load_state_dict(ck['optimizer_state_dict'])
        start_se, history, best_val = ck.get('superepoch', 0), ck.get('history', []), ck.get('best_val', -1.0)
        print(f"Resumed from superepoch {start_se}")
    with open(os.path.join(args.output_folder, 'train_config.json'), 'w') as f:
        json.dump(vars(args), f, indent=2)

    # Learn the projection once, from raw embeddings. A superepoch checkpoint
    # already contains the learned stem, so resuming must skip this costly phase.
    if args.resume_from:
        model.stem.weight.requires_grad_(False)
        print('Resume checkpoint loaded; skipping raw-input stem warm-up and freezing stem.')
    else:
        warmup_pairs = [(i, j) for i in train_chunks for j in train_chunks if j <= i]
        warmup_learned_stem(model, optimizer, scaler, args, warmup_pairs, amp_dtype)
        model.stem.weight.requires_grad_(False)
        torch.save({'model_state_dict': model.state_dict(), 'args': vars(args)},
                   os.path.join(args.output_folder, 'model_stem_warmup.pt'))
    trainable = [p for p in model.parameters() if p.requires_grad]
    print('Stem frozen. Projected-feature cache will be built from the learned stem.')

    store = ChunkStore(model, args.shared_path, args.n_chunks if args.cache_all_chunks else args.max_cached_chunks + 1,
                       args.stem_batch, pinned=[args.holdout_chunk])
    if args.cache_all_chunks:
        store.preload([args.holdout_chunk] + train_chunks)
    else:
        store.get(args.holdout_chunk)  # keep holdout warm; the LRU will re-fetch it if evicted

    def save(name, se):
        torch.save({'superepoch': se, 'model_state_dict': model.state_dict(),
                    'optimizer_state_dict': optimizer.state_dict(), 'history': history,
                    'best_val': best_val, 'args': vars(args)}, os.path.join(args.output_folder, name))

    step = 0
    model.train()
    for se in range(start_se, args.n_superepochs):
        order = pair_order(pairs_per_se, anchored=not args.cache_all_chunks)
        se_train, se_val = [], []
        for k, pi in enumerate(order):
            i, j = pairs_per_se[pi]
            corr = load_corr_block(i, j, args.shared_path)
            idx, targ_np = prepare_pairs(corr, i == j, args.num_bins, args.min_target_count,
                                         args.agg_method, args.use_adaptive_target)
            del corr
            if len(idx) == 0:
                continue
            emb_i, emb_j = store.get(i), store.get(j)
            idx_t = torch.from_numpy(idx).to(device)
            targ = torch.from_numpy(targ_np).to(device)
            n = len(idx)

            preds_acc, targs_acc = [], []
            optimizer.zero_grad(set_to_none=True)
            pbar = tqdm(range(0, n, args.batch_size), desc=f"SE{se+1} pair {k+1}/{len(order)} ({i},{j})", leave=False)
            for micro, s in enumerate(pbar):
                progress = (se + (k + s / n) / len(order)) / args.n_superepochs
                lr = lr_at(progress, args.lr, args.warmup_frac, args.min_lr_ratio)
                for g in optimizer.param_groups:
                    g['lr'] = lr

                h1 = emb_i[idx_t[s:s + args.batch_size, 0]].float()
                h2 = emb_j[idx_t[s:s + args.batch_size, 1]].float()
                t = targ[s:s + args.batch_size]
                with torch.autocast('cuda', dtype=amp_dtype, enabled=amp_dtype is not None):
                    p = model(h1, h2)
                loss = masked_loss(p, t, args.loss)
                scaler.scale(loss / args.accum_steps).backward()
                if (micro + 1) % args.accum_steps == 0 or s + args.batch_size >= n:
                    scaler.unscale_(optimizer)
                    if args.grad_clip > 0:
                        torch.nn.utils.clip_grad_norm_(trainable, args.grad_clip)
                    scaler.step(optimizer); scaler.update()
                    optimizer.zero_grad(set_to_none=True)
                    step += 1
                with torch.no_grad():
                    m = ~torch.isnan(t)
                    preds_acc.append(p[m].detach().float()); targs_acc.append(t[m])
                pbar.set_postfix(loss=f"{loss.item():.4f}", lr=f"{lr:.2e}")

            tm = compute_metrics(torch.cat(preds_acc), torch.cat(targs_acc))
            se_train.append(tm['pearson_r'])
            rec = {'superepoch': se + 1, 'pair_idx': k, 'chunks': [int(i), int(j)], 'step': step,
                   'n_pairs': int(n), 'lr': lr, **{f'train_{a}': b for a, b in tm.items()}}

            if (k + 1) % args.val_every_n_pairs == 0 or k == len(order) - 1:
                vcorr = load_corr_block(args.holdout_chunk, i, args.shared_path)
                vidx, vtarg = prepare_pairs(vcorr, False, args.num_bins, args.val_target_count,
                                            args.agg_method, use_adaptive_target=False)
                del vcorr
                vm = run_eval(model, store.get(args.holdout_chunk), emb_i, vidx, vtarg, args.batch_size, amp_dtype)
                if vm:
                    rec.update({f'val_{a}': b for a, b in vm.items()})
                    se_val.append(vm['pearson_r'])
                    if vm['pearson_r'] > best_val:
                        best_val = vm['pearson_r']
                        save('model_best.pt', se)
                    print(f"  step {step} | train R={tm['pearson_r']:.4f} MAE={tm['mae_r']:.4f} | "
                          f"holdout({args.holdout_chunk},{i}) R={vm['pearson_r']:.4f} MAE={vm['mae_r']:.4f} | best {best_val:.4f}")
            history.append(rec)
            with open(os.path.join(args.output_folder, 'history.json'), 'w') as f:
                json.dump(history, f, indent=1)

        print(f"\n=== Superepoch {se+1}: mean train R={np.mean(se_train):.4f} | mean holdout R="
              f"{np.mean(se_val) if se_val else float('nan'):.4f} | best holdout R={best_val:.4f} | "
              f"chunk loads so far: {store.n_loads} ===\n")
        save(f'model_superepoch_{se+1}.pt', se + 1)

    save('model_final.pt', args.n_superepochs)
    plot_history(history, os.path.join(args.output_folder, 'training_metrics.png'))
    print(f"Done. Outputs in {args.output_folder} (best holdout Pearson {best_val:.4f} -> model_best.pt)")


def plot_history(history, path):
    if not history:
        return
    steps = [h['step'] for h in history]
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.5))
    for ax, key, ttl in zip(axes, ['mse_z', 'mae_r', 'pearson_r'], ['MSE (Fisher Z)', 'MAE (r)', 'Pearson (r)']):
        ax.plot(steps, [h[f'train_{key}'] for h in history], alpha=0.5, label='train (per chunk pair)')
        vs = [(h['step'], h[f'val_{key}']) for h in history if f'val_{key}' in h]
        if vs:
            ax.plot(*zip(*vs), 'o-', ms=3, label='holdout')
        ax.set_title(ttl); ax.set_xlabel('optimizer step'); ax.grid(alpha=0.3); ax.legend()
    fig.tight_layout(); fig.savefig(path, dpi=130); plt.close(fig)


if __name__ == '__main__':
    main()
