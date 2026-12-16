#!/usr/bin/env python
"""Probe: is same-module information present in pooled Borzoi embeddings for UNSEEN genes?

Decides between two explanations for the model's weak zero-shot discrimination:
  (a) the information is not in the layer-7 embedding, or
  (b) it is there, but the cross-attention model's training does not extract it.

Steps
  1. pool   Read each chunk's embeddings (n, 1536, 4096) once and cache pooled vectors:
            mean over positions, std over positions, mean over a central window.
  2. probe  For each pooling variant:
              - zero-training baseline: cosine similarity of standardized vectors
              - trained probe: shared 1-layer gene encoder, fuse [a+b, a*b, |a-b|], MLP -> logit,
                BCE on "same Smoothie module". Train on chunks 0-16 genes, early-stop on
                chunk 17 x chunk 17 pairs (fully gene-disjoint), test on chunks 18-20.
  3. compare  Same-module AUROC / AUPRC on the IDENTICAL test pairs for every probe, the
            cross-attention model (mean predicted r) and the truth (mean true r = ceiling),
            raw and with median gene offsets removed.

Each variant also writes <out>/<variant>/predictions.npz + test_genes.csv in the format
evaluate_by_module_size.py reads, for the per-module, size-stratified comparison.

Reading:
  probe >= model  -> information is present; the model/training is the bottleneck  (b)
  probe ~ chance, model well above it -> pooling loses what the model uses; inconclusive
                     about the embedding, try other poolings / the attention model itself
  probe and model both low vs ceiling -> consistent with (a); test other layers (--emb_key)

Caveat: the probe is trained on module labels directly and the model on correlations, so
the probe has a label advantage. "Probe beats model" is still strong evidence for (b).
"""
import argparse
import json
import os
import shutil
import time

import h5py
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import average_precision_score, roc_auc_score

DATA = "/ocean/projects/bio260067p/shared/data_chunks"
EMB_KEY = "_orig_mod.transformer.7"


# ============================================================================ pooling
@torch.no_grad()
def pool_chunk(path, key, n_channels, center_width, device, batch=16):
    with h5py.File(path, "r") as f:
        ds = f[key]
        n = ds.shape[0]
        if ds.shape[1] == n_channels:
            transpose = False                      # (n, C, L)
        elif ds.shape[2] == n_channels:
            transpose = True                       # (n, L, C)
        else:
            raise ValueError(f"{path}: shape {ds.shape} has no axis of size {n_channels}")
        out = {"mean": [], "std": [], "center": []}
        for s in range(0, n, batch):
            x = torch.from_numpy(np.asarray(ds[s:s + batch], dtype=np.float32)).to(device)
            if transpose:
                x = x.transpose(1, 2)              # -> (b, C, L)
            L = x.shape[2]
            c0 = max(0, L // 2 - center_width // 2)
            out["mean"].append(x.mean(2).cpu())
            out["std"].append(x.std(2).cpu())
            out["center"].append(x[:, :, c0:c0 + center_width].mean(2).cpu())
    return {k: torch.cat(v).numpy() for k, v in out.items()}


def get_pooled(args, chunk, device):
    cache = os.path.join(args.cache_dir, f"chunk_{chunk}.npz")
    if os.path.exists(cache):
        d = np.load(cache)
        return {k: d[k] for k in d.files}
    t0 = time.time()
    path = os.path.join(args.data_path, "chunk_gene_embeddings", f"chunk_{chunk}_borzoi_embeddings.h5")
    pooled = pool_chunk(path, args.emb_key, args.n_channels, args.center_width, device)
    np.savez(cache, **pooled)
    print(f"  pooled chunk {chunk}: {pooled['mean'].shape[0]} genes in {time.time() - t0:.0f}s")
    return pooled


def features(pooled, variant):
    if variant == "mean":
        return pooled["mean"]
    if variant == "center":
        return pooled["center"]
    if variant == "meanstd":
        return np.concatenate([pooled["mean"], pooled["std"]], axis=1)
    raise ValueError(variant)


# ============================================================================ labels
def load_labels(args):
    sm = pd.read_csv(args.smoothie_csv)
    gene_col = args.gene_col or next(c for c in ["name", "gene", "Gene", "gene_name"] if c in sm.columns)
    sizes = sm[args.label_col].value_counts()
    keep = set(sizes[sizes >= args.min_module_size].index)
    lab = {g: (m if m in keep else -1) for g, m in zip(sm[gene_col].astype(str), sm[args.label_col])}
    print(f"Smoothie: {len(keep)} modules with >= {args.min_module_size} genes "
          f"({sizes[sizes >= args.min_module_size].sum()} genes); smaller modules/singletons -> -1")
    return lab


def chunk_genes(args, chunk):
    f = os.path.join(args.data_path, "chunk_gene_mappings", f"chunk_{chunk}_gene_mapping.csv")
    return pd.read_csv(f)["Gene"].astype(str).values


def assemble(args, chunks, lab, device):
    pooled_parts, labels, names = [], [], []
    for c in chunks:
        p = get_pooled(args, c, device)
        g = chunk_genes(args, c)
        assert len(g) == len(p["mean"]), f"chunk {c}: {len(g)} names vs {len(p['mean'])} embeddings"
        pooled_parts.append(p)
        names.append(g)
        labels.append(np.array([lab.get(x, -1) for x in g]))
    pooled = {k: np.concatenate([p[k] for p in pooled_parts]) for k in pooled_parts[0]}
    return pooled, np.concatenate(labels), np.concatenate(names)


# ============================================================================ metrics
def median_double_center(S):
    S = S.copy()
    np.fill_diagonal(S, np.nan)
    r = np.nanmedian(S, axis=1)
    return S - r[:, None] - r[None, :] + np.nanmedian(S)


def pair_metrics(S, lab, prefix=""):
    n = len(lab)
    iu = np.triu_indices(n, 1)
    y = (lab[iu[0]] == lab[iu[1]]) & (lab[iu[0]] >= 0)
    out = {}
    for tag, M in [("", S), ("_dc", median_double_center(S))]:
        s = M[iu]
        ok = np.isfinite(s)
        auprc = average_precision_score(y[ok], s[ok])
        out[f"{prefix}auroc{tag}"] = float(roc_auc_score(y[ok], s[ok]))
        out[f"{prefix}auprc_lift{tag}"] = float(auprc / y[ok].mean())
    out[f"{prefix}n_pos"] = int(y.sum())
    return out


def cosine_matrix(Z):
    Zn = Z / (np.linalg.norm(Z, axis=1, keepdims=True) + 1e-8)
    return Zn @ Zn.T


# ============================================================================ probe
class PairProbe(nn.Module):
    def __init__(self, d, hidden=512, dropout=0.2):
        super().__init__()
        self.enc = nn.Sequential(nn.Linear(d, hidden), nn.GELU(), nn.Dropout(dropout))
        self.head = nn.Sequential(nn.Linear(3 * hidden, hidden), nn.GELU(), nn.Dropout(dropout),
                                  nn.Linear(hidden, 1))

    def fuse(self, ea, eb):
        return self.head(torch.cat([ea + eb, ea * eb, (ea - eb).abs()], -1)).squeeze(-1)

    def forward(self, a, b):
        return self.fuse(self.enc(a), self.enc(b))


@torch.no_grad()
def score_matrix(model, X, device, batch=65536):
    model.eval()
    E = model.enc(torch.as_tensor(X, device=device))
    n = len(X)
    iu = np.triu_indices(n, 1)
    S = np.full((n, n), np.nan, dtype=np.float32)
    ia, ib = torch.as_tensor(iu[0], device=device), torch.as_tensor(iu[1], device=device)
    vals = []
    for s in range(0, len(ia), batch):
        vals.append(model.fuse(E[ia[s:s + batch]], E[ib[s:s + batch]]).float().cpu().numpy())
    v = np.concatenate(vals)
    S[iu] = v
    S[iu[1], iu[0]] = v
    return S


class PairSampler:
    """Half positives (two members of one module), half negatives (anchor + random non-member).
    Modules are drawn uniformly, not by size, so small modules are not drowned out."""

    def __init__(self, lab, rng, module_sampling="uniform"):
        self.rng, self.lab, self.n = rng, lab, len(lab)
        mods = pd.Series(np.arange(len(lab))).groupby(lab).apply(np.array)
        members = [v for m, v in mods.items() if m >= 0 and len(v) >= 2]
        self.sizes = np.array([len(v) for v in members])
        self.table = np.zeros((len(members), self.sizes.max()), dtype=np.int64)   # padded members
        for i, v in enumerate(members):
            self.table[i, :len(v)] = v
        self.p = None if module_sampling == "uniform" else self.sizes / self.sizes.sum()
        print(f"  sampler: {len(members)} train modules with >= 2 members "
              f"(sizes {self.sizes.min()}-{self.sizes.max()})")

    def batch(self, B):
        h = B // 2
        rng = self.rng
        mi = rng.choice(len(self.sizes), size=B, p=self.p)
        sz = self.sizes[mi]
        i1 = (rng.random(B) * sz).astype(np.int64)
        a = self.table[mi, i1]
        # positives: a distinct second member of the same module
        i2 = (i1[:h] + 1 + (rng.random(h) * (sz[:h] - 1)).astype(np.int64)) % sz[:h]
        bpos = self.table[mi[:h], i2]
        # negatives: random gene with a different label (resample collisions)
        bneg = rng.integers(self.n, size=B - h)
        bad = self.lab[bneg] == self.lab[a[h:]]
        while bad.any():
            bneg[bad] = rng.integers(self.n, size=bad.sum())
            bad = self.lab[bneg] == self.lab[a[h:]]
        y = np.r_[np.ones(h), np.zeros(B - h)].astype(np.float32)
        return a, np.r_[bpos, bneg], y


def train_probe(Xtr, ltr, Xva, lva, args, device, rng):
    model = PairProbe(Xtr.shape[1], args.hidden, args.dropout).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    lossf = nn.BCEWithLogitsLoss()
    sampler = PairSampler(ltr, rng, args.module_sampling)
    Xtr_t = torch.as_tensor(Xtr, device=device)
    best, best_state, bad, hist = -1.0, None, 0, []
    for step in range(1, args.steps + 1):
        model.train()
        a, b, y = sampler.batch(args.batch_size)
        logit = model(Xtr_t[a], Xtr_t[b])
        loss = lossf(logit, torch.as_tensor(y, device=device))
        opt.zero_grad()
        loss.backward()
        opt.step()
        if step % args.eval_every == 0:
            val = pair_metrics(score_matrix(model, Xva, device), lva)["auroc"]
            hist.append({"step": step, "loss": float(loss), "val_auroc": val})
            print(f"    step {step:6d}  loss {float(loss):.4f}  val AUROC {val:.4f}")
            if val > best + 1e-4:
                best, bad = val, 0
                best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
            else:
                bad += 1
                if bad >= args.patience:
                    print("    early stop")
                    break
    model.load_state_dict(best_state)
    return model, best, hist


# ============================================================================ main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_path", default=DATA)
    ap.add_argument("--emb_key", default=EMB_KEY, help="HDF5 key; change to probe another layer")
    ap.add_argument("--smoothie_csv", required=True)
    ap.add_argument("--gene_col")
    ap.add_argument("--label_col", default="community_label")
    ap.add_argument("--model_eval_dir", required=True,
                    help="cross-attention test_evaluation dir (predictions.npz + test_genes.csv)")
    ap.add_argument("--train_chunks", default="0-16")
    ap.add_argument("--val_chunks", default="17")
    ap.add_argument("--n_channels", type=int, default=1536)
    ap.add_argument("--center_width", type=int, default=256, help="positions in central window")
    ap.add_argument("--min_module_size", type=int, default=5)
    ap.add_argument("--variants", default="mean,center,meanstd")
    ap.add_argument("--hidden", type=int, default=512)
    ap.add_argument("--dropout", type=float, default=0.2)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--weight_decay", type=float, default=1e-2)
    ap.add_argument("--batch_size", type=int, default=1024)
    ap.add_argument("--steps", type=int, default=20000)
    ap.add_argument("--eval_every", type=int, default=500)
    ap.add_argument("--patience", type=int, default=8)
    ap.add_argument("--module_sampling", choices=["uniform", "proportional"], default="uniform")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--cache_dir", default="results/pooled_layer7")
    ap.add_argument("--out_dir", default="results/probe_layer7")
    args = ap.parse_args()

    rng = np.random.default_rng(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    os.makedirs(args.cache_dir, exist_ok=True)
    os.makedirs(args.out_dir, exist_ok=True)
    print(f"Device: {device}")

    def parse(s):
        out = []
        for part in s.split(","):
            a, _, b = part.partition("-")
            out += list(range(int(a), int(b or a) + 1))
        return out

    lab = load_labels(args)

    # ---- test set in the model's exact gene order
    meta = pd.read_csv(os.path.join(args.model_eval_dir, "test_genes.csv"))
    test_chunks = sorted(meta["chunk"].unique().tolist())
    overlap = set(test_chunks) & set(parse(args.train_chunks) + parse(args.val_chunks))
    assert not overlap, f"test chunks overlap train/val: {overlap}"

    print("\nPooling (cached after first run)...")
    tr_pool, ltr, _ = assemble(args, parse(args.train_chunks), lab, device)
    va_pool, lva, _ = assemble(args, parse(args.val_chunks), lab, device)
    te_parts, te_names = {}, {}
    for c in test_chunks:
        te_parts[c] = get_pooled(args, c, device)
        te_names[c] = chunk_genes(args, c)
    te_pool = {k: np.stack([te_parts[c][k][i] for c, i in zip(meta["chunk"], meta["local_idx"])])
               for k in tr_pool}
    names = np.array([te_names[c][i] for c, i in zip(meta["chunk"], meta["local_idx"])])
    lte = np.array([lab.get(g, -1) for g in names])
    print(f"train {len(ltr)} genes ({(ltr >= 0).sum()} in modules) | val {len(lva)} "
          f"({(lva >= 0).sum()}) | test {len(lte)} ({(lte >= 0).sum()})")

    # ---- reference rows: cross-attention model and truth on the same pairs
    d = np.load(os.path.join(args.model_eval_dir, "predictions.npz"))
    with np.errstate(all="ignore"):
        S_model = np.nanmean(d["pred_r"].astype(np.float32), axis=-1)
        S_true = np.nanmean(d["true_r"].astype(np.float32), axis=-1)
    assert S_model.shape[0] == len(lte), "model predictions and test_genes.csv disagree"
    rows = [{"method": "cross-attention model (mean pred r)", **pair_metrics(S_model, lte, "test_")},
            {"method": "TRUE mean r (ceiling)", **pair_metrics(S_true, lte, "test_")}]

    def save_for_module_eval(name, S):
        od = os.path.join(args.out_dir, name)
        os.makedirs(od, exist_ok=True)
        np.savez_compressed(os.path.join(od, "predictions.npz"),
                            pred_r=S.astype(np.float32), true_r=S_true.astype(np.float32))
        shutil.copy(os.path.join(args.model_eval_dir, "test_genes.csv"), od)

    histories = {}
    for v in args.variants.split(","):
        print(f"\n=== variant: {v} ===")
        Xtr, Xva, Xte = features(tr_pool, v), features(va_pool, v), features(te_pool, v)
        mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-6
        Xtr, Xva, Xte = [((X - mu) / sd).astype(np.float32) for X in (Xtr, Xva, Xte)]

        S_cos = cosine_matrix(Xte)
        rows.append({"method": f"cosine[{v}] (no training)",
                     "val_auroc": pair_metrics(cosine_matrix(Xva), lva)["auroc"],
                     **pair_metrics(S_cos, lte, "test_")})
        save_for_module_eval(f"cosine_{v}", S_cos)

        model, best_val, hist = train_probe(Xtr, ltr, Xva, lva, args, device, rng)
        histories[v] = hist
        S_probe = score_matrix(model, Xte, device)
        rows.append({"method": f"MLP probe[{v}]", "val_auroc": best_val,
                     **pair_metrics(S_probe, lte, "test_")})
        save_for_module_eval(f"probe_{v}", S_probe)
        torch.save({"state_dict": model.state_dict(), "mu": mu, "sd": sd, "args": vars(args)},
                   os.path.join(args.out_dir, f"probe_{v}.pt"))

    df = pd.DataFrame(rows)
    cols = ["method", "val_auroc", "test_auroc", "test_auroc_dc",
            "test_auprc_lift", "test_auprc_lift_dc", "test_n_pos"]
    df = df[[c for c in cols if c in df.columns]]
    df.to_csv(os.path.join(args.out_dir, "comparison.csv"), index=False)
    with open(os.path.join(args.out_dir, "train_history.json"), "w") as f:
        json.dump(histories, f, indent=1)
    pd.set_option("display.width", 200)
    print("\n== same-module retrieval on identical test pairs (chunks "
          f"{test_chunks}, modules >= {args.min_module_size} genes) ==")
    print(df.round(4).to_string(index=False))
    print(f"\nPer-variant outputs for evaluate_by_module_size.py: {args.out_dir}/<variant>/")


if __name__ == "__main__":
    main()
