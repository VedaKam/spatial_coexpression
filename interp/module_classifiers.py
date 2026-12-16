#!/usr/bin/env python3
"""
module_classifiers.py
One "both genes in my module?" classifier per Smoothie module (whiteboard design).

Questions
  Q1  Which Smoothie modules can be predicted from Borzoi embeddings, and which cannot?
  Q2  Does a higher-resolution embedding help (more position windows, all 1536 channels)
      compared with a reduced one (fewer windows, channels projected to 512)?

Model for module m (exactly the sketch, with pooling so the MLP is trainable)
  gene embedding (1536 x 4096) -> average-pool positions into P windows -> (P, C)
      C = 1536 (full) or 512 (fixed random projection of the 1536 channels, like the
      frozen stem in the co-expression model)
  LayerNorm each gene (per window, over channels)
  "stitch": concatenate the two genes along the window axis -> (2P, C) -> flatten
  MLP -> one logit: P(both genes in module m)
  Labels: 1 only if BOTH genes are in m. (3,4), (4,4), (non, non) are all 0 for the module-3 model.

  Implementation note: a linear layer on [gene A ; gene B] equals W_A x_A + W_B x_B, so the
  first layer is split into two halves applied per gene. Identical maths, but every test gene
  is projected once and all test pairs are then scored cheaply. Order symmetry: training
  randomly swaps the two genes; scoring averages both orders.

Why pooling: flattened 2 x 4096 x 1536 = 12.6M inputs per pair (2 x 2048 x 512 = 2.1M) is far
too many weights for modules with tens of positive pairs. --windows sets the resolution, so Q2
becomes a comparison across (windows, channels) settings.

Splits are gene-disjoint (chunks):
  --mode fixed  train 0-16, early-stop on 17, test 18-20 (same test genes as the other models)
  --mode cv     chunks split into --n_folds folds; each fold is the test set once, so (almost)
                every module gets test genes. Use this for Q1 coverage.

Training pairs for module m (training genes only, half positive / half negative):
  positives          two members of m
  negatives (1/3)    member of m x non-member
  negatives (1/3)    two members of the SAME other module      (the sketch's (4,4) case)
  negatives (1/3)    random pair of training genes

Evaluation per module and fold, on ALL pairs of test genes:
  AUROC, AUPRC lift (AUPRC / prevalence), and a z-score of the AUROC against random test-gene
  sets of the same size scored by the same model (small modules are noisy; z accounts for it).

--model separate   one model per module (the whiteboard design)
--model shared     ONE model with one output per module (output k = "both genes in module k?").
                   Same pooling / LayerNorm / concat / MLP, but small modules borrow features learned
                   from all modules. If a module fails with separate models but works shared, it
                   failed for lack of training pairs, not because the embedding lacks it.
--model both       run both on the same features (default), so they compare directly.

Outputs (--out_dir): per_module_P{P}_C{C}.csv per setting, all_results.csv, summary.csv
(per setting), module_comparison.csv (AUROC per module across settings).
"""
import argparse
import itertools
import json
import os
import time
import warnings

import h5py
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from scipy.stats import rankdata
from sklearn.metrics import average_precision_score

DATA = '/ocean/projects/bio260067p/shared/data_chunks'
EMB_KEY = '_orig_mod.transformer.7'


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument('--data_path', default=DATA)
    p.add_argument('--emb_key', default=EMB_KEY)
    p.add_argument('--smoothie_csv', required=True)
    p.add_argument('--gene_col', default=None)
    p.add_argument('--label_col', default='community_label')
    p.add_argument('--n_total_chunks', type=int, default=21)
    p.add_argument('--mode', choices=['fixed', 'cv'], default='fixed')
    p.add_argument('--train_chunks', default='0-16')
    p.add_argument('--val_chunk', type=int, default=17)
    p.add_argument('--test_chunks', default='18-20')
    p.add_argument('--n_folds', type=int, default=7)
    p.add_argument('--input_dim', type=int, default=1536)
    p.add_argument('--spatial_dim', type=int, default=4096)
    p.add_argument('--windows', type=int, nargs='+', default=[64], help='position windows per gene')
    p.add_argument('--channels', type=int, nargs='+', default=[1536, 512], help='1536 = full, else random projection')
    p.add_argument('--min_module_size', type=int, default=5)
    p.add_argument('--min_train_members', type=int, default=3)
    p.add_argument('--min_test_members', type=int, default=2)
    p.add_argument('--modules', type=int, nargs='*', default=None, help='restrict to these module ids')
    p.add_argument('--model', choices=['separate', 'shared', 'both'], default='both')
    p.add_argument('--shared_steps', type=int, default=6000, help='max steps for the shared model')
    p.add_argument('--hidden', type=int, default=128)
    p.add_argument('--dropout', type=float, default=0.2)
    p.add_argument('--lr', type=float, default=3e-4)
    p.add_argument('--weight_decay', type=float, default=0.01)
    p.add_argument('--batch_size', type=int, default=256)
    p.add_argument('--max_steps', type=int, default=2000)
    p.add_argument('--eval_every', type=int, default=100)
    p.add_argument('--patience', type=int, default=5)
    p.add_argument('--n_null', type=int, default=50)
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--cache_dir', default='results/module_clf_features')
    p.add_argument('--out_dir', default='results/module_classifiers')
    return p.parse_args()


def parse_chunks(s):
    out = []
    for part in str(s).split(','):
        a, _, b = part.partition('-')
        out += list(range(int(a), int(b or a) + 1))
    return out


# ============================================================================ features
def feat_path(cache_dir, c, P):
    return os.path.join(cache_dir, f'chunk_{c}_P{P}.npy')


@torch.no_grad()
def build_features(args, chunks, device):
    """Pool each chunk once into (n, P, 1536) for every requested P; cached as float16 .npy."""
    os.makedirs(args.cache_dir, exist_ok=True)
    for P in args.windows:
        assert args.spatial_dim % P == 0, f'--windows {P} must divide spatial_dim {args.spatial_dim}'
    for c in chunks:
        missing = [P for P in args.windows if not os.path.exists(feat_path(args.cache_dir, c, P))]
        if not missing:
            continue
        t0 = time.time()
        path = os.path.join(args.data_path, 'chunk_gene_embeddings', f'chunk_{c}_borzoi_embeddings.h5')
        with h5py.File(path, 'r') as f:
            ds = f[args.emb_key]
            n = ds.shape[0]
            transpose = ds.shape[1] != args.input_dim
            out = {P: np.empty((n, P, args.input_dim), np.float16) for P in missing}
            for s in range(0, n, 8):
                x = torch.from_numpy(np.asarray(ds[s:s + 8], dtype=np.float32)).to(device)
                if transpose:
                    x = x.transpose(1, 2)                       # -> (b, C, L)
                b = x.shape[0]
                for P in missing:
                    y = x.reshape(b, args.input_dim, P, args.spatial_dim // P).mean(-1).transpose(1, 2)
                    out[P][s:s + b] = y.half().cpu().numpy()
        for P in missing:
            np.save(feat_path(args.cache_dir, c, P), out[P])
        print(f'  pooled chunk {c} ({n} genes, P={missing}) in {time.time() - t0:.0f}s', flush=True)


def load_setting(args, chunks, P, C, device):
    """GPU tensor (N, P, C) half for all genes of `chunks`, plus the chunk id of each row."""
    proj = None
    if C != args.input_dim:
        g = torch.Generator().manual_seed(1234)
        proj = (torch.randn(args.input_dim, C, generator=g) / np.sqrt(args.input_dim)).to(device)
    parts, chunk_of = [], []
    for c in chunks:
        x = torch.from_numpy(np.load(feat_path(args.cache_dir, c, P))).to(device)
        if proj is not None:
            x = (x.float() @ proj).half()
        parts.append(x)
        chunk_of += [c] * len(x)
    return torch.cat(parts), np.array(chunk_of)


# ============================================================================ labels
def load_labels(args, chunks):
    sm = pd.read_csv(args.smoothie_csv)
    gcol = args.gene_col or next(c for c in ['name', 'gene', 'Gene', 'gene_name'] if c in sm.columns)
    sizes = sm[args.label_col].value_counts()
    keep = set(sizes[sizes >= args.min_module_size].index)
    lab_of = {g: (m if m in keep else -1) for g, m in zip(sm[gcol].astype(str), sm[args.label_col])}
    names, labels = [], []
    for c in chunks:
        g = pd.read_csv(os.path.join(args.data_path, 'chunk_gene_mappings', f'chunk_{c}_gene_mapping.csv'))
        g = g['Gene'].astype(str).values
        names += list(g)
        labels += [lab_of.get(x, -1) for x in g]
    return np.array(names), np.array(labels), sorted(keep)


# ============================================================================ model
class PairMLP(nn.Module):
    """LayerNorm each gene -> concat along windows -> flatten -> MLP. First layer split per gene."""
    def __init__(self, P, C, hidden, dropout, n_out=1):
        super().__init__()
        self.n_out = n_out
        self.ln = nn.LayerNorm(C)
        self.in_drop = nn.Dropout(dropout)
        self.Wa = nn.Linear(P * C, hidden)                 # weights seeing gene A's half of the concat
        self.Wb = nn.Linear(P * C, hidden, bias=False)     # weights seeing gene B's half
        self.mlp = nn.Sequential(nn.GELU(), nn.Dropout(dropout), nn.Linear(hidden, hidden),
                                 nn.GELU(), nn.Dropout(dropout), nn.Linear(hidden, n_out))

    def _z(self, x):
        return self.in_drop(self.ln(x.float())).flatten(1)

    def half_a(self, x):
        return self.Wa(self._z(x))

    def half_b(self, x):
        return self.Wb(self._z(x))

    def forward(self, xa, xb):
        out = self.mlp(self.half_a(xa) + self.half_b(xb))
        return out.squeeze(-1) if self.n_out == 1 else out


@torch.no_grad()
def score_matrix(model, X, tile=128):
    """Symmetric logits for all pairs of the genes in X: (n, n), or (n, n, K) for a shared model.
    Diagonal NaN."""
    model.eval()
    ha = torch.cat([model.half_a(X[s:s + 512]) for s in range(0, len(X), 512)])
    hb = torch.cat([model.half_b(X[s:s + 512]) for s in range(0, len(X), 512)])
    n = len(X)
    K = model.n_out
    S = np.empty((n, n, K), np.float32)
    for s in range(0, n, tile):
        S[s:s + tile] = model.mlp(ha[s:s + tile, None, :] + hb[None, :, :]).float().cpu().numpy()
    model.train()
    S = (S + S.transpose(1, 0, 2)) / 2
    d = np.arange(n)
    S[d, d, :] = np.nan
    return S[:, :, 0] if K == 1 else S


# ============================================================================ sampling
class ModuleSampler:
    def __init__(self, train_idx, labels, m, rng):
        self.rng, self.lab = rng, labels
        lab_tr = labels[train_idx]
        self.mem = train_idx[lab_tr == m]
        self.non = train_idx[lab_tr != m]
        self.all = train_idx
        others = [train_idx[lab_tr == o] for o in np.unique(lab_tr) if o >= 0 and o != m]
        self.others = [g for g in others if len(g) >= 2]

    def _pairs_within(self, groups, k):
        a, b = np.empty(k, np.int64), np.empty(k, np.int64)
        gi = self.rng.integers(len(groups), size=k)
        for t, g in enumerate(gi):
            a[t], b[t] = self.rng.choice(groups[g], 2, replace=False)
        return a, b

    def batch(self, B):
        rng, h = self.rng, B // 2
        n = len(self.mem)
        i = rng.integers(n, size=h)
        j = (i + 1 + rng.integers(n - 1, size=h)) % n                    # distinct member
        pa, pb = self.mem[i], self.mem[j]
        k = B - h
        k1, k2 = k // 3, k // 3
        k3 = k - k1 - k2
        n1a, n1b = rng.choice(self.mem, k1), rng.choice(self.non, k1)
        if self.others:
            n2a, n2b = self._pairs_within(self.others, k2)
        else:
            n2a, n2b = rng.choice(self.non, k2), rng.choice(self.non, k2)
        n3a, n3b = rng.choice(self.all, k3), rng.choice(self.all, k3)
        both = (self.lab[n3a] == self.lab[n3b]) & (self.lab[n3a] >= 0) & (self.lab[n3a] == self.lab[self.mem[0]])
        n3b[both] = rng.choice(self.non, both.sum())                       # keep random negatives negative
        a = np.concatenate([pa, n1a, n2a, n3a])
        b = np.concatenate([pb, n1b, n2b, n3b])
        y = np.r_[np.ones(h), np.zeros(k)].astype(np.float32)
        swap = rng.random(B) < 0.5                                          # order augmentation
        a[swap], b[swap] = b[swap].copy(), a[swap].copy()
        return a, b, y


# ============================================================================ metrics
def rank_matrix(S):
    n = len(S)
    iu = np.triu_indices(n, 1)
    R = np.full((n, n), np.nan)
    r = rankdata(S[iu])
    R[iu] = r
    R[iu[1], iu[0]] = r
    return R, len(r)


def set_auroc(R, n_pairs, idx):
    """AUROC of 'pairs within idx' vs all other pairs, from precomputed pair ranks."""
    k = len(idx)
    sub = R[np.ix_(idx, idx)][np.triu_indices(k, 1)]
    n_pos = len(sub)
    n_neg = n_pairs - n_pos
    if n_pos == 0 or n_neg == 0:
        return np.nan
    return (sub.sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg)


def module_metrics(S, lab, m, rng, n_null):
    idx = np.where(lab == m)[0]
    R, n_pairs = rank_matrix(S)
    auc = set_auroc(R, n_pairs, idx)
    null = np.array([set_auroc(R, n_pairs, rng.choice(len(lab), len(idx), replace=False)) for _ in range(n_null)])
    iu = np.triu_indices(len(lab), 1)
    y = (lab[iu[0]] == m) & (lab[iu[1]] == m)
    ap = average_precision_score(y, S[iu])
    return {'auroc': auc, 'auprc_lift': ap / y.mean(), 'null_auroc': null.mean(),
            'z': (auc - null.mean()) / null.std() if null.std() > 0 else np.nan,
            'n_pos_pairs': int(y.sum())}


# ============================================================================ training
def train_module(X, lab, m, train_idx, val_idx, args, device, rng):
    model = PairMLP(X.shape[1], X.shape[2], args.hidden, args.dropout).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    lossf = nn.BCEWithLogitsLoss()
    sampler = ModuleSampler(train_idx, lab, m, rng)
    Xv, lv = X[val_idx], lab[val_idx]
    can_stop = (lv == m).sum() >= 2
    best, best_state, bad, best_step = -1.0, None, 0, args.max_steps
    for step in range(1, args.max_steps + 1):
        a, b, y = sampler.batch(args.batch_size)
        loss = lossf(model(X[torch.as_tensor(a, device=device)], X[torch.as_tensor(b, device=device)]),
                     torch.as_tensor(y, device=device))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if can_stop and step % args.eval_every == 0:
            R, n_pairs = rank_matrix(score_matrix(model, Xv))
            v = set_auroc(R, n_pairs, np.where(lv == m)[0])
            if v > best + 1e-4:
                best, bad, best_step = v, 0, step
                best_state = {k: t.detach().clone() for k, t in model.state_dict().items()}
            else:
                bad += 1
                if bad >= args.patience:
                    break
    if best_state is not None:
        model.load_state_dict(best_state)
    return model, (best if can_stop else np.nan), best_step


class SharedSampler:
    """Half positives (two members of a module, module drawn uniformly so small modules count as
    much as large ones), half negatives (module member x gene outside it, or a random pair).
    Targets are a K-vector: y_k = 1 iff both genes are in module k."""
    def __init__(self, train_idx, labels, modules, rng):
        self.rng, self.lab = rng, labels
        self.col = {m: k for k, m in enumerate(modules)}
        lab_tr = labels[train_idx]
        self.groups = [train_idx[lab_tr == m] for m in modules]
        self.active = [k for k, g in enumerate(self.groups) if len(g) >= 2]
        self.all, self.K = train_idx, len(modules)

    def batch(self, B):
        rng, h = self.rng, B // 2
        a, b = np.empty(B, np.int64), np.empty(B, np.int64)
        for t, k in enumerate(rng.choice(self.active, h)):
            a[t], b[t] = rng.choice(self.groups[k], 2, replace=False)
        half_neg = (B - h) // 2
        for t in range(h, h + half_neg):                                    # member x outside
            k = rng.choice(self.active)
            a[t] = rng.choice(self.groups[k])
            b[t] = rng.choice(self.all)
        a[h + half_neg:] = rng.choice(self.all, B - h - half_neg)           # random pairs
        b[h + half_neg:] = rng.choice(self.all, B - h - half_neg)
        y = np.zeros((B, self.K), np.float32)
        same = (self.lab[a] == self.lab[b]) & (self.lab[a] >= 0) & (a != b)
        for t in np.where(same)[0]:
            k = self.col.get(self.lab[a[t]])
            if k is not None:
                y[t, k] = 1.0
        swap = rng.random(B) < 0.5
        a[swap], b[swap] = b[swap].copy(), a[swap].copy()
        return a, b, y


def train_shared(X, lab, modules, train_idx, val_idx, args, device, rng):
    K = len(modules)
    model = PairMLP(X.shape[1], X.shape[2], args.hidden, args.dropout, n_out=K).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    # each output sees a positive in ~1/(2K) of pairs: weight positives so every output is balanced
    lossf = nn.BCEWithLogitsLoss(pos_weight=torch.full((K,), float(K), device=device))
    sampler = SharedSampler(train_idx, lab, modules, rng)
    Xv, lv = X[val_idx], lab[val_idx]
    val_mods = [(k, m) for k, m in enumerate(modules) if (lv == m).sum() >= 2]
    best, best_state, bad, best_step = -1.0, None, 0, args.shared_steps
    for step in range(1, args.shared_steps + 1):
        a, b, y = sampler.batch(args.batch_size)
        loss = lossf(model(X[torch.as_tensor(a, device=device)], X[torch.as_tensor(b, device=device)]),
                     torch.as_tensor(y, device=device))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if val_mods and step % args.eval_every == 0:
            S = score_matrix(model, Xv)
            v = np.nanmean([set_auroc(*rank_matrix(S[:, :, k]), np.where(lv == m)[0]) for k, m in val_mods])
            if v > best + 1e-4:
                best, bad, best_step = v, 0, step
                best_state = {k: t.detach().clone() for k, t in model.state_dict().items()}
            else:
                bad += 1
                if bad >= args.patience:
                    break
    if best_state is not None:
        model.load_state_dict(best_state)
    return model, (best if val_mods else np.nan), best_step


# ============================================================================ main
def main():
    args = parse_args()
    warnings.simplefilter('ignore', RuntimeWarning)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    torch.manual_seed(args.seed)
    os.makedirs(args.out_dir, exist_ok=True)

    if args.mode == 'fixed':
        test_chunks = parse_chunks(args.test_chunks)
        folds = [{'fold': 0, 'train': parse_chunks(args.train_chunks), 'val': args.val_chunk, 'test': test_chunks}]
    else:
        groups = [list(map(int, g)) for g in np.array_split(np.arange(args.n_total_chunks), args.n_folds)]
        folds = []
        for k, g in enumerate(groups):
            val = groups[(k + 1) % len(groups)][0]
            train = [c for c in range(args.n_total_chunks) if c not in g and c != val]
            folds.append({'fold': k, 'train': train, 'val': val, 'test': g})
    all_chunks = sorted({c for f in folds for c in f['train'] + [f['val']] + f['test']})
    print(f'Device {device} | mode {args.mode} | {len(folds)} fold(s) | chunks {all_chunks[0]}-{all_chunks[-1]}')

    names, labels, modules = load_labels(args, all_chunks)
    if args.modules:
        modules = [m for m in modules if m in set(args.modules)]
    print(f'{len(modules)} modules with >= {args.min_module_size} genes; '
          f'{(labels >= 0).sum()} of {len(labels)} genes assigned')

    print('Pooling embeddings (cached after the first run)...')
    build_features(args, all_chunks, device)

    rows = []
    for P, C in itertools.product(args.windows, args.channels):
        tag = f'P{P}_C{C}'
        X, chunk_of = load_setting(args, all_chunks, P, C, device)
        print(f'\n=== setting {tag}: features {tuple(X.shape)}, MLP input per pair {2 * P * C:,} ===', flush=True)
        t_set = time.time()
        for f in folds:
            tr = np.where(np.isin(chunk_of, f['train']))[0]
            va = np.where(chunk_of == f['val'])[0]
            te = np.where(np.isin(chunk_of, f['test']))[0]
            eligible = [m for m in modules
                        if (labels[tr] == m).sum() >= args.min_train_members
                        and (labels[te] == m).sum() >= args.min_test_members]

            def record(kind, m, met, val_auc, best_step):
                n_tr, n_te = int((labels[tr] == m).sum()), int((labels[te] == m).sum())
                rows.append({'model': kind, 'setting': tag, 'windows': P, 'channels': C, 'fold': f['fold'],
                             'test_chunks': ','.join(map(str, f['test'])), 'module': m,
                             'n_train_members': n_tr, 'n_val_members': int((labels[va] == m).sum()),
                             'n_test_members': n_te, 'val_auroc': val_auc, 'best_step': best_step, **met})
                r = rows[-1]
                print(f"  [{kind}] fold {f['fold']} module {m:>5}: train {n_tr:4d} test {n_te:3d} | "
                      f"AUROC {r['auroc']:.3f} (null {r['null_auroc']:.3f}, z {r['z']:+.1f}) "
                      f"lift {r['auprc_lift']:.1f}x", flush=True)

            if args.model in ('separate', 'both'):
                for m in eligible:
                    rng = np.random.default_rng(args.seed + int(m) * 101 + f['fold'])
                    model, val_auc, best_step = train_module(X, labels, m, tr, va, args, device, rng)
                    record('separate', m, module_metrics(score_matrix(model, X[te]), labels[te], m, rng, args.n_null),
                           val_auc, best_step)
                    del model

            if args.model in ('shared', 'both'):
                # one model over every module with enough training genes; evaluated on the same eligible set
                trainable = [m for m in modules if (labels[tr] == m).sum() >= args.min_train_members]
                rng = np.random.default_rng(args.seed + 7 + f['fold'])
                t_sh = time.time()
                model, val_auc, best_step = train_shared(X, labels, trainable, tr, va, args, device, rng)
                print(f"  [shared] fold {f['fold']}: {len(trainable)} outputs, stopped at step {best_step}, "
                      f"val mean AUROC {val_auc:.3f} ({(time.time() - t_sh) / 60:.1f} min)", flush=True)
                S_te = score_matrix(model, X[te])
                col = {m: k for k, m in enumerate(trainable)}
                for m in eligible:
                    record('shared', m, module_metrics(S_te[:, :, col[m]], labels[te], m, rng, args.n_null),
                           val_auc, best_step)
                del model, S_te
        del X
        torch.cuda.empty_cache()
        df_s = pd.DataFrame([r for r in rows if r['setting'] == tag])
        df_s.to_csv(os.path.join(args.out_dir, f'per_module_{tag}.csv'), index=False)
        print(f'  setting {tag} done in {(time.time() - t_set) / 60:.1f} min', flush=True)

    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(args.out_dir, 'all_results.csv'), index=False)
    if df.empty:
        print('No module met the member thresholds.')
        return

    # one row per (setting, module): pool folds weighting by number of positive test pairs
    def pool(g):
        w = g['n_pos_pairs'].values.astype(float)
        return pd.Series({'n_test_members': g['n_test_members'].sum(), 'n_pos_pairs': w.sum(),
                          'auroc': np.average(g['auroc'], weights=w),
                          'auprc_lift': np.average(g['auprc_lift'], weights=w),
                          'z': (g['z'] * np.sqrt(w)).sum() / np.sqrt(w.sum()),   # weighted Stouffer
                          'n_folds': len(g)})
    per_mod = df.groupby(['model', 'setting', 'module']).apply(pool).reset_index()
    per_mod['predictable'] = per_mod['z'] > 2
    per_mod.to_csv(os.path.join(args.out_dir, 'per_module_pooled.csv'), index=False)
    summary = per_mod.groupby(['model', 'setting']).agg(n_modules=('module', 'count'),
                                             median_auroc=('auroc', 'median'),
                                             median_z=('z', 'median'),
                                             frac_z_gt_2=('predictable', 'mean'),
                                             median_lift=('auprc_lift', 'median')).reset_index()
    summary.to_csv(os.path.join(args.out_dir, 'summary.csv'), index=False)
    per_mod.assign(run=per_mod['model'] + '_' + per_mod['setting']).pivot(
        index='module', columns='run', values='auroc').to_csv(
        os.path.join(args.out_dir, 'module_comparison.csv'))
    with open(os.path.join(args.out_dir, 'run_config.json'), 'w') as fh:
        json.dump(vars(args), fh, indent=2)

    pd.set_option('display.width', 200)
    print('\n== summary per model and setting (Q2) ==')
    print(summary.round(3).to_string(index=False))
    best = summary.sort_values('median_auroc').iloc[-1]
    top = per_mod[(per_mod.model == best['model']) & (per_mod.setting == best['setting'])].sort_values('z', ascending=False)
    print(f"\n== modules ranked by predictability, {best['model']} {best['setting']} (Q1) ==")
    print(top[['module', 'n_test_members', 'auroc', 'z', 'auprc_lift', 'predictable']].round(3).to_string(index=False))
    if args.model == 'both':
        sep = per_mod[per_mod.model == 'separate'].set_index(['setting', 'module'])['z']
        sh = per_mod[per_mod.model == 'shared'].set_index(['setting', 'module'])['z']
        j = pd.concat([sep.rename('z_separate'), sh.rename('z_shared')], axis=1).dropna().reset_index()
        j.to_csv(os.path.join(args.out_dir, 'separate_vs_shared.csv'), index=False)
        print('\n== separate vs shared: modules significant (z > 2) per setting ==')
        print(j.groupby('setting').apply(lambda g: pd.Series({
            'modules': len(g), 'separate_only': int(((g.z_separate > 2) & (g.z_shared <= 2)).sum()),
            'shared_only': int(((g.z_shared > 2) & (g.z_separate <= 2)).sum()),
            'both': int(((g.z_separate > 2) & (g.z_shared > 2)).sum())})).to_string())


if __name__ == '__main__':
    main()
