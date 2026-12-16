#!/usr/bin/env python3
"""
train_module_coexpr.py
Module-informed co-expression model on pooled Borzoi embeddings.

Why: the module classifiers showed a gene's Smoothie module is predictable from its own pooled
embedding (33 of 34 testable modules under cross-validation), and 64 windows x 512 channels is
as informative as full resolution. The cross-attention co-expression model has no notion of
modules and is weak at ranking each gene's strongest partners. This model makes each gene's
vector organise by program (module head) while predicting the 16 correlations (co-expression head).

Model
  pooled gene embedding (P windows x C channels; default 64 x 512, cached by module_classifiers.py)
    --encoder mlp : LayerNorm per window -> flatten -> MLP -> gene vector g   (weights tied to positions)
    --encoder attn: LayerNorm -> Linear(C -> attn_dim) + learned position embedding
                    -> attn_layers self-attention blocks over the P windows -> learned-query attention
                    pooling -> Linear -> gene vector g   (learns where to look; works at any P)
  module head        g -> logits over K training modules + 1 "no module" class (softmax)
  co-expression head [g_a + g_b, g_a * g_b, |g_a - g_b|]
                     (+ with --use_module_probs: p_a * p_b and P(same module) = sum_k p_a,k p_b,k)
                     -> MLP -> 16 per-track Fisher-Z correlations.  Symmetric in (a, b).

Training (genes of --train_chunks only; module labels of training genes only)
  per step: n_anchors genes from chunk i, n_partners from chunk j (each anchor contributes
  strong_per_anchor of its most-correlated partners; the rest random); all anchor x partner pairs
  are supervised.
  loss = mse_weight * Fisher-Z MSE + listwise_weight * per-anchor listwise term (rows and columns)
         + module_weight * module cross-entropy on the batch genes
  --module_weight 0 turns the module head off (ablation); --listwise none drops the ranking term.

Selection: every --val_every steps, all --val_chunk x --val_chunk pairs (neither gene trained on):
  Pearson r of mean-over-tracks predictions and top-k partner precision; best on --select_metric.

Auxiliary target (--aux):
  cls  hard Smoothie module label of each training gene (softmax over modules + "no module")
  kme  SOFT membership: for each training gene, its mean true correlation (mean over all tracks)
       with the training members of each module, computed from the TRAINING correlation tensors only.
       Columns are z-scored over training genes so the regression loss sits on the same scale as
       the correlation MSE. Auxiliary only: kME predictions are never fed to the pair head.
  --module_weight is the weight of whichever auxiliary loss is used (0 = none).

Test (--test_chunks, once, best checkpoint): writes <out>/test_evaluation/ with predictions.npz
(pred_r, true_r: N x N x 16 raw r), test_genes.csv and summary.json in evaluate_test_set.py's format,
so compare_runs.py / evaluate_by_module_size.py work unchanged. Also writes:
  test_evaluation_module_similarity/   pair score = P(same module) from the module head alone
                                       (scale-free baseline: use its Pearson / AUROC, not MAE)
  module_probs.npz                     per-test-gene module probabilities and gene vectors
"""
import argparse
import json
import math
import os
import time
import warnings

import h5py
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.stats import spearmanr

DATA = '/ocean/projects/bio260067p/shared/data_chunks'
EMB_KEY = '_orig_mod.transformer.7'


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument('--data_path', default=DATA)
    p.add_argument('--emb_key', default=EMB_KEY)
    p.add_argument('--smoothie_csv', required=True)
    p.add_argument('--gene_col', default=None)
    p.add_argument('--label_col', default='community_label')
    p.add_argument('--min_module_size', type=int, default=5)
    p.add_argument('--min_train_members', type=int, default=3)
    p.add_argument('--train_chunks', default='0-16')
    p.add_argument('--val_chunk', type=int, default=17)
    p.add_argument('--test_chunks', default='18-20')
    p.add_argument('--cache_dir', default='results/module_clf_features')
    p.add_argument('--input_dim', type=int, default=1536)
    p.add_argument('--spatial_dim', type=int, default=4096)
    p.add_argument('--windows', type=int, default=64)
    p.add_argument('--channels', type=int, default=512, help='1536 = full; else fixed random projection')
    # model
    p.add_argument('--encoder', choices=['mlp', 'attn'], default='mlp')
    p.add_argument('--attn_dim', type=int, default=256)
    p.add_argument('--attn_layers', type=int, default=2)
    p.add_argument('--attn_heads', type=int, default=4)
    p.add_argument('--hidden', type=int, default=512)
    p.add_argument('--gene_dim', type=int, default=256)
    p.add_argument('--pair_hidden', type=int, default=256)
    p.add_argument('--dropout', type=float, default=0.2)
    p.add_argument('--use_module_probs', type=int, default=1, help='feed module probabilities to the pair head')
    # loss
    p.add_argument('--mse_weight', type=float, default=1.0)
    p.add_argument('--global_pearson_weight', type=float, default=0.0,
                   help='batch Pearson over ALL pairs in the step (the baseline\'s term; aggregated r is this metric)')
    p.add_argument('--balance_targets', type=int, default=0,
                   help='weight MSE by inverse frequency of each pair\'s true-r bin (like the baseline\'s balanced sampling)')
    p.add_argument('--shift_aug', type=int, default=0, help='random shift of each gene\'s window sequence, +/- windows')
    p.add_argument('--track_heads', type=int, default=0, help='separate small head per track (like the baseline)')
    p.add_argument('--listwise', choices=['none', 'pearson', 'listnet'], default='listnet')
    p.add_argument('--listwise_weight', type=float, default=0.05)
    p.add_argument('--listnet_tau', type=float, default=0.1)
    p.add_argument('--topk_mse_weight', type=float, default=0.0,
                   help='extra Fisher-Z MSE on each anchor\'s (and partner\'s) k strongest true partners in the batch; 0 = off')
    p.add_argument('--topk_k', type=int, default=5)
    p.add_argument('--centered_mse_weight', type=float, default=0.0,
                   help='extra Fisher-Z MSE after double-centering each track\'s batch block (removes per-gene offsets); 0 = off')
    p.add_argument('--module_weight', type=float, default=0.2, help='weight of the auxiliary loss; 0 = none')
    p.add_argument('--cls_balance_power', type=float, default=0.5,
                   help='module cross-entropy class weight = 1/size^power (0.5 = previous runs; 1.0 = every module counts equally)')
    p.add_argument('--aux', choices=['cls', 'kme'], default='cls',
                   help='auxiliary target: hard module label (cls) or soft membership kME (kme)')
    # batches / optimisation
    p.add_argument('--n_anchors', type=int, default=64)
    p.add_argument('--n_partners', type=int, default=128)
    p.add_argument('--strong_per_anchor', type=int, default=2)
    p.add_argument('--strong_pool', type=int, default=20)
    p.add_argument('--steps_per_block', type=int, default=20)
    p.add_argument('--n_superepochs', type=int, default=3)
    p.add_argument('--lr', type=float, default=3e-4)
    p.add_argument('--weight_decay', type=float, default=0.01)
    p.add_argument('--warmup_frac', type=float, default=0.03)
    p.add_argument('--grad_clip', type=float, default=1.0)
    p.add_argument('--val_every', type=int, default=300)
    p.add_argument('--select_metric', choices=['topk', 'pearson'], default='topk')
    p.add_argument('--topk', type=int, default=10)
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--out_dir', required=True)
    return p.parse_args()


def parse_chunks(s):
    out = []
    for part in str(s).split(','):
        a, _, b = part.partition('-')
        out += list(range(int(a), int(b or a) + 1))
    return out


# ============================================================================ data
def feat_path(cache_dir, c, P):
    return os.path.join(cache_dir, f'chunk_{c}_P{P}.npy')


@torch.no_grad()
def ensure_features(args, chunks, device):
    """Pool any chunk missing from the cache (same format as module_classifiers.py)."""
    os.makedirs(args.cache_dir, exist_ok=True)
    P = args.windows
    for c in chunks:
        if os.path.exists(feat_path(args.cache_dir, c, P)):
            continue
        t0 = time.time()
        path = os.path.join(args.data_path, 'chunk_gene_embeddings', f'chunk_{c}_borzoi_embeddings.h5')
        with h5py.File(path, 'r') as f:
            ds = f[args.emb_key]
            n = ds.shape[0]
            transpose = ds.shape[1] != args.input_dim
            out = np.empty((n, P, args.input_dim), np.float16)
            for s in range(0, n, 8):
                x = torch.from_numpy(np.asarray(ds[s:s + 8], dtype=np.float32)).to(device)
                if transpose:
                    x = x.transpose(1, 2)
                b = x.shape[0]
                out[s:s + b] = (x.reshape(b, args.input_dim, P, args.spatial_dim // P)
                                .mean(-1).transpose(1, 2).half().cpu().numpy())
        tmp = feat_path(args.cache_dir, c, P) + f'.{os.getpid()}.tmp.npy'
        np.save(tmp, out)
        os.replace(tmp, feat_path(args.cache_dir, c, P))
        print(f'  pooled chunk {c} in {time.time() - t0:.0f}s', flush=True)


def load_features(args, chunks, device):
    proj = None
    if args.channels != args.input_dim:
        g = torch.Generator().manual_seed(1234)                       # same projection as module_classifiers.py
        proj = (torch.randn(args.input_dim, args.channels, generator=g) / np.sqrt(args.input_dim)).to(device)
    feats = {}
    for c in chunks:
        x = torch.from_numpy(np.load(feat_path(args.cache_dir, c, args.windows))).to(device)
        feats[c] = ((x.float() @ proj).half() if proj is not None else x)
    return feats


def corr_block(data_path, i, j):
    a, b = max(i, j), min(i, j)
    arr = np.load(os.path.join(data_path, 'chunk_gene_corr_tensors', f'chunk_{a}_{b}_gene_corr_tensor.npy'))
    return arr if i >= j else arr.transpose(1, 0, 2)


def gene_names(data_path, c):
    return pd.read_csv(os.path.join(data_path, 'chunk_gene_mappings', f'chunk_{c}_gene_mapping.csv'))['Gene'].astype(str).values


def fisher_z(r):
    return np.arctanh(np.clip(r, -0.9999, 0.9999))


def track_mean(a):
    with np.errstate(all='ignore'), warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        return np.nanmean(a, axis=-1)


# ============================================================================ model
class SelfAttnBlock(nn.Module):
    def __init__(self, d, heads, dropout):
        super().__init__()
        self.ln1, self.ln2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.attn = nn.MultiheadAttention(d, heads, dropout=dropout, batch_first=True)
        self.ffn = nn.Sequential(nn.Linear(d, 2 * d), nn.GELU(), nn.Dropout(dropout), nn.Linear(2 * d, d), nn.Dropout(dropout))

    def forward(self, x):
        h = self.ln1(x)
        x = x + self.attn(h, h, h, need_weights=False)[0]
        return x + self.ffn(self.ln2(x))


class AttnPool(nn.Module):
    def __init__(self, d, heads, dropout):
        super().__init__()
        self.q = nn.Parameter(torch.randn(1, 1, d) * 0.02)
        self.ln = nn.LayerNorm(d)
        self.attn = nn.MultiheadAttention(d, heads, dropout=dropout, batch_first=True)

    def forward(self, x):
        x = self.ln(x)
        return self.attn(self.q.expand(len(x), -1, -1), x, x, need_weights=False)[0].squeeze(1)


class TrackHeads(nn.Module):
    """n_tracks independent 2-layer MLPs in one batched einsum (as in the cross-attention model)."""
    def __init__(self, in_dim, hidden, n_tracks, dropout):
        super().__init__()
        self.W1 = nn.Parameter(torch.empty(n_tracks, in_dim, hidden).uniform_(-1, 1) / math.sqrt(in_dim))
        self.b1 = nn.Parameter(torch.zeros(n_tracks, hidden))
        self.W2 = nn.Parameter(torch.empty(n_tracks, hidden).uniform_(-1, 1) / math.sqrt(hidden))
        self.b2 = nn.Parameter(torch.zeros(n_tracks))
        self.drop = nn.Dropout(dropout)

    def forward(self, e):                                   # (..., in_dim) -> (..., T)
        lead = e.shape[:-1]
        e = e.reshape(-1, e.shape[-1])
        h = self.drop(F.gelu(torch.einsum('nd,tdh->nth', e, self.W1) + self.b1))
        return ((h * self.W2).sum(-1) + self.b2).reshape(*lead, -1)


class ModuleCoexprModel(nn.Module):
    def __init__(self, P, C, hidden, gene_dim, pair_hidden, n_modules, n_tracks, dropout, use_module_probs,
                 aux='cls', encoder='mlp', attn_dim=256, attn_layers=2, attn_heads=4, track_heads=0):
        super().__init__()
        self.shift = 0                                     # set by the training loop (augmentation)
        self.use_mp = bool(use_module_probs)
        self.encoder_type = encoder
        self.ln = nn.LayerNorm(C)
        if encoder == 'mlp':
            self.encoder = nn.Sequential(nn.Dropout(dropout), nn.Linear(P * C, hidden), nn.GELU(), nn.Dropout(dropout),
                                         nn.Linear(hidden, gene_dim), nn.LayerNorm(gene_dim))
        else:
            ad = attn_dim
            self.in_proj = nn.Linear(C, ad)
            self.pos = nn.Parameter(torch.randn(1, P, ad) * 0.02)
            self.in_drop = nn.Dropout(dropout)
            self.blocks = nn.ModuleList([SelfAttnBlock(ad, attn_heads, dropout) for _ in range(attn_layers)])
            self.pool = AttnPool(ad, attn_heads, dropout)
            self.out = nn.Sequential(nn.Linear(ad, gene_dim), nn.LayerNorm(gene_dim))
        # cls: logits over modules + "no module" (last); kme: one soft-membership value per module
        self.module_head = nn.Linear(gene_dim, n_modules + (1 if aux == 'cls' else 0))
        extra = (n_modules + 2) if self.use_mp else 0
        layers = [nn.Linear(3 * gene_dim + extra, pair_hidden), nn.GELU(), nn.Dropout(dropout),
                  nn.Linear(pair_hidden, pair_hidden), nn.GELU()]
        # final layer created last, so runs without --track_heads initialise exactly as before
        layers.append(TrackHeads(pair_hidden, 64, n_tracks, dropout) if track_heads else nn.Linear(pair_hidden, n_tracks))
        self.pair_head = nn.Sequential(*layers)

    def _shift(self, x):
        """Shift each gene's window sequence by a random offset in [-shift, shift]; vacated windows are zero."""
        N, P, _ = x.shape
        s = torch.randint(-self.shift, self.shift + 1, (N, 1), device=x.device)
        idx = torch.arange(P, device=x.device)[None, :] - s
        valid = ((idx >= 0) & (idx < P)).unsqueeze(-1)
        return torch.gather(x, 1, idx.clamp(0, P - 1).unsqueeze(-1).expand_as(x)) * valid

    def encode(self, x):
        if self.training and self.shift > 0:
            x = self._shift(x)
        if self.encoder_type == 'mlp':
            g = self.encoder(self.ln(x.float()).flatten(1))
        else:
            h = self.in_drop(self.in_proj(self.ln(x.float())) + self.pos)
            for blk in self.blocks:
                h = blk(h)
            g = self.out(self.pool(h))
        return g, self.module_head(g)

    def _pair_features(self, ga, gb, pa, pb):
        z = [ga + gb, ga * gb, (ga - gb).abs()]
        if self.use_mp:
            prod = pa * pb
            z += [prod, prod[..., :-1].sum(-1, keepdim=True)]         # P(same real module)
        return torch.cat(z, -1)

    def pair_matrix(self, ga, la, gb, lb):
        """All pairs: (A,d),(B,d) -> (A,B,T) Fisher-Z."""
        A, B = len(ga), len(gb)
        pa, pb = torch.softmax(la, -1), torch.softmax(lb, -1)
        z = self._pair_features(ga[:, None].expand(A, B, -1), gb[None].expand(A, B, -1),
                                pa[:, None].expand(A, B, -1), pb[None].expand(A, B, -1))
        return self.pair_head(z)

    def forward(self, xa, xb):
        """Pairwise interface (matched pairs) -> (N, T) Fisher-Z."""
        ga, la = self.encode(xa)
        gb, lb = self.encode(xb)
        return self.pair_head(self._pair_features(ga, gb, torch.softmax(la, -1), torch.softmax(lb, -1)))


# ============================================================================ batches and losses
def sample_batch(agg, n_anchors, n_partners, strong_per_anchor, strong_pool, rng):
    ni, nj = agg.shape
    a = rng.choice(ni, min(n_anchors, ni), replace=False)
    chosen = []
    if strong_per_anchor > 0:
        pool = min(strong_pool, nj - 1)
        rows = np.where(np.isnan(agg[a]), -np.inf, agg[a])
        top = np.argpartition(-rows, pool, axis=1)[:, :pool]
        for r, cand in zip(rows, top):
            cand = cand[np.isfinite(r[cand])]
            if len(cand):
                chosen.extend(rng.choice(cand, min(strong_per_anchor, len(cand)), replace=False))
    chosen = np.unique(np.array(chosen, dtype=np.int64))
    n_partners = min(n_partners, nj)
    if len(chosen) > n_partners:
        chosen = rng.choice(chosen, n_partners, replace=False)
    rest = np.setdiff1d(np.arange(nj), chosen)
    return a, np.concatenate([chosen, rng.choice(rest, n_partners - len(chosen), replace=False)])


def row_pearson_loss(x, y, m):
    m = m.float()
    n = m.sum(1)
    xm = (x * m).sum(1, keepdim=True) / n.clamp_min(1)[:, None]
    ym = (y * m).sum(1, keepdim=True) / n.clamp_min(1)[:, None]
    xc, yc = (x - xm) * m, (y - ym) * m
    den = (xc.pow(2).sum(1) * yc.pow(2).sum(1)).sqrt()
    ok = (n >= 3) & (den > 1e-8)
    return (1 - (xc * yc).sum(1)[ok] / den[ok]).mean() if ok.any() else x.sum() * 0


def row_listnet_loss(x, y, m, tau):
    neg = torch.finfo(torch.float32).min / 4
    lt = torch.where(m, y / tau, torch.full_like(y, neg))
    lp = torch.where(m, x / tau, torch.full_like(x, neg))
    kl = (torch.softmax(lt, 1) * (torch.log_softmax(lt, 1) - torch.log_softmax(lp, 1))).masked_fill(~m, 0).sum(1)
    ok = m.sum(1) >= 2
    return kl[ok].mean() if ok.any() else x.sum() * 0


def global_pearson_loss(x, y, m):
    x, y = x[m], y[m]
    if len(x) < 3:
        return x.sum() * 0
    xc, yc = x - x.mean(), y - y.mean()
    den = xc.norm() * yc.norm()
    return 1 - (xc @ yc) / den if den > 1e-8 else x.sum() * 0


def topk_mask(t, valid, k):
    """Boolean mask of each row's k largest valid entries of t (A x B)."""
    k = min(k, t.shape[1])
    tt = torch.where(valid, t, torch.full_like(t, -1e9))
    idx = tt.topk(k, dim=1).indices
    m = torch.zeros_like(valid).scatter_(1, idx, True)
    return m & valid


def topk_mse_loss(pz, tz, k):
    """MSE (Fisher-Z, all tracks) on each anchor's k strongest true partners (rows) and each partner's (columns)."""
    valid = ~torch.isnan(tz)
    vagg = valid.any(-1)
    tagg = torch.nan_to_num(tz).sum(-1) / valid.float().sum(-1).clamp_min(1)
    sel = topk_mask(tagg, vagg, k) | topk_mask(tagg.T, vagg.T, k).T
    w = (sel[..., None] & valid).float()
    return ((pz - torch.nan_to_num(tz)) ** 2 * w).sum() / w.sum().clamp_min(1e-8)


def double_center(x, w):
    """Remove weighted row and column means per track (A x B x T), adding back the grand mean."""
    rs, cs = w.sum(1, keepdim=True).clamp_min(1e-8), w.sum(0, keepdim=True).clamp_min(1e-8)
    g = (x * w).sum((0, 1), keepdim=True) / w.sum((0, 1), keepdim=True).clamp_min(1e-8)
    return x - (x * w).sum(1, keepdim=True) / rs - (x * w).sum(0, keepdim=True) / cs + g


def centered_mse_loss(pz, tz):
    valid = ~torch.isnan(tz)
    w = valid.float()
    t = torch.nan_to_num(tz)
    return ((double_center(pz, w) - double_center(t, w)) ** 2 * w).sum() / w.sum().clamp_min(1e-8)


def pair_loss(pz, tz, args, pair_w=None):
    valid = ~torch.isnan(tz)
    vw = valid.float() if pair_w is None else valid.float() * pair_w[..., None]
    mse = ((pz - torch.nan_to_num(tz)) ** 2 * vw).sum() / vw.sum().clamp_min(1e-8)
    parts = {'mse': mse.item()}
    loss = args.mse_weight * mse
    if args.listwise != 'none' or args.global_pearson_weight > 0:
        w = valid.float()
        cnt = w.sum(-1)
        pr = (torch.tanh(pz) * w).sum(-1) / cnt.clamp_min(1)
        tr = (torch.tanh(torch.nan_to_num(tz)) * w).sum(-1) / cnt.clamp_min(1)
        m = cnt > 0
        if args.listwise == 'pearson':
            lw = 0.5 * (row_pearson_loss(pr, tr, m) + row_pearson_loss(pr.T, tr.T, m.T))
        elif args.listwise == 'listnet':
            lw = 0.5 * (row_listnet_loss(pr, tr, m, args.listnet_tau) + row_listnet_loss(pr.T, tr.T, m.T, args.listnet_tau))
        if args.listwise != 'none':
            loss = loss + args.listwise_weight * lw
            parts['listwise'] = lw.item()
        if args.global_pearson_weight > 0:
            gp = global_pearson_loss(pr, tr, m)
            loss = loss + args.global_pearson_weight * gp
            parts['global_pearson'] = gp.item()
    if args.topk_mse_weight > 0:
        tk = topk_mse_loss(pz, tz, args.topk_k)
        loss = loss + args.topk_mse_weight * tk
        parts['topk_mse'] = tk.item()
    if args.centered_mse_weight > 0:
        cm = centered_mse_loss(pz, tz)
        loss = loss + args.centered_mse_weight * cm
        parts['centered_mse'] = cm.item()
    return loss, parts


BAL_EDGES = np.linspace(-1, 1, 21)


def balance_table(agg):
    """Per-bin weights so every true-r bin of this chunk pair carries equal total weight (capped at 20x)."""
    v = agg[np.isfinite(agg)]
    counts, _ = np.histogram(v, bins=BAL_EDGES)
    nz = counts > 0
    w = np.zeros(len(counts))
    w[nz] = counts[nz].sum() / (nz.sum() * counts[nz])
    return np.minimum(w, 20.0)


def compute_kme(args, train_chunks, raw_lab, modules):
    """Soft membership of every TRAINING gene: mean true r (mean over tracks) with each module's training
    members (self excluded). Returns {chunk: (n_c, K)} z-scored per module over training genes. Cached."""
    tag = f"{train_chunks[0]}-{train_chunks[-1]}_m{args.min_module_size}_t{args.min_train_members}_K{len(modules)}"
    cache = os.path.join(args.cache_dir, f'kme_train_{tag}.npz')
    if os.path.exists(cache):
        d = np.load(cache)
        return {c: d[f'c{c}'] for c in train_chunks}
    t0 = time.time()
    col = {m: k for k, m in enumerate(modules)}
    K = len(modules)
    mem = {c: [(col[m], np.where(raw_lab[c] == m)[0]) for m in modules if (raw_lab[c] == m).any()]
           for c in train_chunks}
    sums = {c: np.zeros((len(raw_lab[c]), K)) for c in train_chunks}
    cnts = {c: np.zeros((len(raw_lab[c]), K)) for c in train_chunks}
    for i in train_chunks:
        for j in train_chunks:
            if j > i:
                continue
            agg = track_mean(corr_block(args.data_path, i, j)).astype(np.float64)
            if i == j:
                np.fill_diagonal(agg, np.nan)
            for k, idx in mem[j]:                                    # genes of chunk i vs members in chunk j
                v = agg[:, idx]
                sums[i][:, k] += np.nansum(v, 1)
                cnts[i][:, k] += np.isfinite(v).sum(1)
            if i != j:
                for k, idx in mem[i]:                                # genes of chunk j vs members in chunk i
                    v = agg[idx, :].T
                    sums[j][:, k] += np.nansum(v, 1)
                    cnts[j][:, k] += np.isfinite(v).sum(1)
    raw = {c: np.where(cnts[c] > 0, sums[c] / np.maximum(cnts[c], 1), np.nan) for c in train_chunks}
    allv = np.concatenate([raw[c] for c in train_chunks])
    mu, sd = np.nanmean(allv, 0), np.nanstd(allv, 0) + 1e-6
    out = {c: np.nan_to_num((raw[c] - mu) / sd).astype(np.float32) for c in train_chunks}
    tmp = f'{cache}.{os.getpid()}.tmp.npz'
    np.savez(tmp, **{f'c{c}': v for c, v in out.items()}, mean=mu, std=sd)
    os.replace(tmp, cache)                                           # atomic: safe if two jobs run at once
    print(f'  kME targets for {len(allv)} training genes x {K} modules computed in {time.time() - t0:.0f}s '
          f'(cached: {cache})', flush=True)
    return out


# ============================================================================ evaluation
@torch.no_grad()
def encode_all(model, X, bs=512):
    gs, ls = [], []
    for s in range(0, len(X), bs):
        g, l = model.encode(X[s:s + bs])
        gs.append(g)
        ls.append(l)
    return torch.cat(gs), torch.cat(ls)


@torch.no_grad()
def predict_matrix(model, X, tile=64):
    """(n, n, T) predicted raw r (symmetric), plus module probabilities (n, K+1) and gene vectors."""
    model.eval()
    g, l = encode_all(model, X)
    n = len(X)
    out = None
    for s in range(0, n, tile):
        blk = torch.tanh(model.pair_matrix(g[s:s + tile], l[s:s + tile], g, l).float()).cpu().numpy()
        if out is None:
            out = np.empty((n, n, blk.shape[-1]), np.float32)
        out[s:s + tile] = blk
    model.train()
    out = (out + out.transpose(1, 0, 2)) / 2
    d = np.arange(n)
    out[d, d, :] = np.nan
    return out, torch.softmax(l, -1).cpu().numpy(), g.cpu().numpy()


def panel_metrics(P, T, k):
    """P, T: (n, n) mean-over-tracks predicted / true r with NaN diagonal."""
    iu = np.triu_indices(len(P), 1)
    ok = np.isfinite(P[iu]) & np.isfinite(T[iu])
    pear = float(np.corrcoef(P[iu][ok], T[iu][ok])[0, 1])
    Ps = np.where(np.isfinite(P) & np.isfinite(T), P, -np.inf)
    Ts = np.where(np.isfinite(P) & np.isfinite(T), T, -np.inf)
    tp = np.argpartition(-Ps, k, axis=1)[:, :k]
    tt = np.argpartition(-Ts, k, axis=1)[:, :k]
    return {'pearson_r': pear, 'topk_prec': float(np.mean([len(np.intersect1d(a, b)) / k for a, b in zip(tp, tt)]))}


def basic_metrics(pred, true):
    p, t = np.asarray(pred).ravel(), np.asarray(true).ravel()
    ok = np.isfinite(p) & np.isfinite(t)
    p, t = p[ok], t[ok]
    return {'pearson_r': float(np.corrcoef(p, t)[0, 1]), 'spearman_r': float(spearmanr(p, t).correlation),
            'mae': float(np.mean(np.abs(p - t))), 'rmse': float(np.sqrt(np.mean((p - t) ** 2))),
            'bias': float(np.mean(p - t)), 'n': int(len(p))}


def write_eval_dir(path, pred_r, true_r, meta, extra):
    """Same files as evaluate_test_set.py, so compare_runs.py reads it unchanged."""
    os.makedirs(path, exist_ok=True)
    np.savez_compressed(os.path.join(path, 'predictions.npz'), pred_r=pred_r.astype(np.float32),
                        true_r=true_r.astype(np.float32))
    meta.to_csv(os.path.join(path, 'test_genes.csv'), index=False)
    iu = np.triu_indices(len(meta), 1)
    pa, ta = track_mean(pred_r), track_mean(true_r)
    summary = {'scatter_all_test_pairs': {'all_values': basic_metrics(pred_r[iu], true_r[iu]),
                                          'aggregated': basic_metrics(pa[iu], ta[iu])},
               'agg_method': 'mean', 'n_test_genes': int(len(meta)), **extra}
    with open(os.path.join(path, 'summary.json'), 'w') as f:
        json.dump(summary, f, indent=2)
    return summary


# ============================================================================ main
def main():
    args = parse_args()
    if args.module_weight == 0 or args.aux == 'kme':
        args.use_module_probs = 0          # no head, or kME head (auxiliary only): nothing fed to the pair head
    warnings.simplefilter('ignore', RuntimeWarning)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    os.makedirs(args.out_dir, exist_ok=True)
    train_chunks, test_chunks, V = parse_chunks(args.train_chunks), parse_chunks(args.test_chunks), args.val_chunk
    all_chunks = sorted(set(train_chunks + test_chunks + [V]))
    assert not set(train_chunks) & (set(test_chunks) | {V}), 'train chunks overlap val/test'

    # ---- module labels: from TRAINING genes only
    sm = pd.read_csv(args.smoothie_csv)
    gcol = args.gene_col or next(c for c in ['name', 'gene', 'Gene', 'gene_name'] if c in sm.columns)
    sizes = sm[args.label_col].value_counts()
    keep = set(sizes[sizes >= args.min_module_size].index)
    lab_of = {g: (m if m in keep else -1) for g, m in zip(sm[gcol].astype(str), sm[args.label_col])}
    names = {c: gene_names(args.data_path, c) for c in all_chunks}
    raw_lab = {c: np.array([lab_of.get(g, -1) for g in names[c]]) for c in all_chunks}
    tr_lab = np.concatenate([raw_lab[c] for c in train_chunks])
    modules = sorted(m for m in np.unique(tr_lab) if m >= 0 and (tr_lab == m).sum() >= args.min_train_members)
    col = {m: k for k, m in enumerate(modules)}
    K = len(modules)
    cls = {c: torch.as_tensor([col.get(m, K) for m in raw_lab[c]], device=device) for c in train_chunks}
    freq = np.bincount(np.concatenate([[col.get(m, K) for m in raw_lab[c]] for c in train_chunks]), minlength=K + 1)
    cls_weight = torch.as_tensor(1.0 / np.maximum(freq, 1) ** args.cls_balance_power, dtype=torch.float32, device=device)
    cls_weight = cls_weight / cls_weight.mean()
    print(f'Device {device} | {K} training modules (+ "no module") | train {train_chunks[0]}-{train_chunks[-1]} '
          f'| val {V} | test {test_chunks}', flush=True)

    ensure_features(args, all_chunks, device)
    feats = load_features(args, all_chunks, device)
    n_tracks = int(np.load(os.path.join(args.data_path, 'chunk_gene_corr_tensors',
                                        f'chunk_{train_chunks[0]}_{train_chunks[0]}_gene_corr_tensor.npy'),
                           mmap_mode='r').shape[2])
    kme = None
    if args.aux == 'kme' and args.module_weight > 0:
        kme = {c: torch.as_tensor(v, device=device) for c, v in compute_kme(args, train_chunks, raw_lab, modules).items()}
    model = ModuleCoexprModel(args.windows, args.channels, args.hidden, args.gene_dim, args.pair_hidden,
                              K, n_tracks, args.dropout, args.use_module_probs, aux=args.aux,
                              encoder=args.encoder, attn_dim=args.attn_dim, attn_layers=args.attn_layers,
                              attn_heads=args.attn_heads, track_heads=args.track_heads).to(device)
    model.shift = args.shift_aug
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    print(f'Encoder {args.encoder} on {args.windows} windows x {args.channels} channels | '
          f'Params {sum(p.numel() for p in model.parameters()):,} | loss = {args.mse_weight} MSE + '
          f'{args.listwise_weight} {args.listwise} + {args.global_pearson_weight} global Pearson + '
          f'{args.topk_mse_weight} top-{args.topk_k} MSE + {args.centered_mse_weight} centered MSE + '
          f'{args.module_weight} aux[{args.aux}, balance power {args.cls_balance_power}] | balanced={bool(args.balance_targets)} shift={args.shift_aug} '
          f'track_heads={bool(args.track_heads)} dropout={args.dropout} wd={args.weight_decay} '
          f'layers={args.attn_layers} dim={args.attn_dim}', flush=True)

    T_val = track_mean(corr_block(args.data_path, V, V))
    np.fill_diagonal(T_val, np.nan)
    blocks = [(i, j) for i in train_chunks for j in train_chunks if j <= i]
    total = args.n_superepochs * len(blocks) * args.steps_per_block
    sel_key = 'topk_prec' if args.select_metric == 'topk' else 'pearson_r'
    best, step, hist, t0 = -1.0, 0, [], time.time()
    best_path = os.path.join(args.out_dir, 'model_best.pt')
    run_parts = []

    for se in range(args.n_superepochs):
        for bi in rng.permutation(len(blocks)):
            i, j = blocks[bi]
            corr = corr_block(args.data_path, i, j)
            agg = track_mean(corr)
            targ = fisher_z(corr).astype(np.float32)
            del corr
            if i == j:
                np.fill_diagonal(agg, np.nan)
            btab = balance_table(agg) if args.balance_targets else None
            for _ in range(args.steps_per_block):
                lr = args.lr * min(1.0, step / max(1, args.warmup_frac * total)) * \
                    (0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * min(1.0, step / total))))
                for g_ in opt.param_groups:
                    g_['lr'] = lr
                a, b = sample_batch(agg, args.n_anchors, args.n_partners, args.strong_per_anchor, args.strong_pool, rng)
                tz = torch.from_numpy(targ[np.ix_(a, b)]).to(device)
                if i == j:
                    tz[torch.from_numpy(a[:, None] == b[None, :]).to(device)] = float('nan')
                at, bt = torch.as_tensor(a, device=device), torch.as_tensor(b, device=device)
                ga, la = model.encode(feats[i][at])
                gb, lb = model.encode(feats[j][bt])
                pw = None
                if btab is not None:
                    sub = agg[np.ix_(a, b)]
                    bins = np.clip(np.digitize(np.nan_to_num(sub), BAL_EDGES) - 1, 0, len(btab) - 1)
                    wv = np.where(np.isfinite(sub), btab[bins], 0.0)
                    wv = wv / max(wv[wv > 0].mean(), 1e-8) if (wv > 0).any() else wv
                    pw = torch.as_tensor(wv, dtype=torch.float32, device=device)
                loss, parts = pair_loss(model.pair_matrix(ga, la, gb, lb), tz, args, pw)
                if args.module_weight > 0 and args.aux == 'cls':
                    ce = F.cross_entropy(torch.cat([la, lb]), torch.cat([cls[i][at], cls[j][bt]]), weight=cls_weight)
                    loss = loss + args.module_weight * ce
                    parts['module_ce'] = ce.item()
                elif args.module_weight > 0 and args.aux == 'kme':
                    km = F.mse_loss(torch.cat([la, lb]).float(), torch.cat([kme[i][at], kme[j][bt]]))
                    loss = loss + args.module_weight * km
                    parts['kme_mse'] = km.item()
                opt.zero_grad(set_to_none=True)
                loss.backward()
                if args.grad_clip > 0:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
                opt.step()
                step += 1
                run_parts.append(parts)

                if step % args.val_every == 0 or step == total:
                    pv, _, _ = predict_matrix(model, feats[V])
                    vm = panel_metrics(track_mean(pv), T_val, args.topk)
                    rec = {'step': step, 'superepoch': se + 1, 'lr': lr,
                           **{f'train_{k}': float(np.mean([p[k] for p in run_parts])) for k in run_parts[0]},
                           **{f'zs_{k}': v for k, v in vm.items()}}
                    run_parts = []
                    hist.append(rec)
                    if vm[sel_key] > best:
                        best = vm[sel_key]
                        torch.save({'model_state_dict': model.state_dict(), 'args': vars(args), 'modules': modules,
                                    'step': step, 'best': best}, best_path)
                    extra = ''.join(f" {k[6:]}={v:.3f}" for k, v in rec.items() if k.startswith('train_'))
                    print(f'  step {step}/{total} |{extra} | zero-shot R={vm["pearson_r"]:.4f} '
                          f'top{args.topk}={vm["topk_prec"]:.4f} | best {sel_key}={best:.4f} | '
                          f'{(time.time() - t0) / 60:.1f} min', flush=True)
    with open(os.path.join(args.out_dir, 'history.json'), 'w') as f:
        json.dump(hist, f, indent=1)

    # ---- test evaluation, once, with the selected checkpoint
    ck = torch.load(best_path, map_location=device, weights_only=False)
    model.load_state_dict(ck['model_state_dict'])
    Xt = torch.cat([feats[c] for c in test_chunks])
    meta = pd.DataFrame({'chunk': np.concatenate([[c] * len(names[c]) for c in test_chunks]),
                         'local_idx': np.concatenate([np.arange(len(names[c])) for c in test_chunks]),
                         'name': np.concatenate([names[c] for c in test_chunks])})
    N = len(meta)
    pos = {c: np.where(meta['chunk'].values == c)[0] for c in test_chunks}
    true_r = None
    for a_ in test_chunks:
        for b_ in test_chunks:
            if a_ > b_:
                continue
            blk = corr_block(args.data_path, a_, b_)
            if true_r is None:
                true_r = np.full((N, N, blk.shape[2]), np.nan, np.float32)
            true_r[np.ix_(pos[a_], pos[b_])] = blk
            if a_ != b_:
                true_r[np.ix_(pos[b_], pos[a_])] = blk.transpose(1, 0, 2)
    d = np.arange(N)
    true_r[d, d, :] = np.nan
    pred_r, probs, gvec = predict_matrix(model, Xt)
    info = {'model': 'module_coexpr', 'selected_step': int(ck['step']), f'val_{sel_key}': float(ck['best']),
            'val_selection_metric': sel_key, 'val_score': float(ck['best']),
            'val_at_selected': next((h for h in hist if h['step'] == ck['step']), {}), 'config': vars(args)}
    summ = write_eval_dir(os.path.join(args.out_dir, 'test_evaluation'), pred_r, true_r, meta, info)
    np.savez_compressed(os.path.join(args.out_dir, 'module_probs.npz'), genes=meta['name'].values,
                        modules=np.array(modules), probs=probs, gene_vectors=gvec)

    tm = panel_metrics(track_mean(pred_r), track_mean(true_r), args.topk)
    lines = [f"model: aggregated r={summ['scatter_all_test_pairs']['aggregated']['pearson_r']:.4f} "
             f"MAE={summ['scatter_all_test_pairs']['aggregated']['mae']:.4f} top{args.topk}={tm['topk_prec']:.4f}"]
    if args.module_weight > 0 and args.aux == 'cls':
        same = probs[:, :-1] @ probs[:, :-1].T                       # P(same real module)
        sim = np.repeat(same[:, :, None].astype(np.float32), true_r.shape[2], axis=2)
        sim[d, d, :] = np.nan
        ss = write_eval_dir(os.path.join(args.out_dir, 'test_evaluation_module_similarity'), sim, true_r, meta,
                            {'model': 'module_similarity_only', 'note': 'scale-free score; use Pearson/AUROC, not MAE'})
        sm_ = panel_metrics(same.astype(np.float64) + np.diag(np.full(N, np.nan)), track_mean(true_r), args.topk)
        lines.append(f"module similarity only: aggregated r={ss['scatter_all_test_pairs']['aggregated']['pearson_r']:.4f} "
                     f"top{args.topk}={sm_['topk_prec']:.4f}")
    print('\n== test chunks ' + ','.join(map(str, test_chunks)) + f' ({N} genes), selected step {ck["step"]} ==')
    print('\n'.join(lines))
    print(f'Outputs: {args.out_dir}/test_evaluation (compare_runs.py-compatible)')


if __name__ == '__main__':
    main()
