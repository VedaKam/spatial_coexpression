#!/usr/bin/env python3
"""
P4 (Borzoi) - gene embeddings via borzoi-pytorch.

Borzoi trunk: conv tower (1 bp -> 128 bp, seven 2x pools) -> 8 transformer
blocks at 128 bp / 1536 dims -> U-Net upsampling to 32 bp -> crop -> heads.
A 524,288 bp window gives 4,096 positions at the transformer.

  --layers last   (default) transformer_block_7, the transformer output and the
                  last layer before the U-Net decoder begins. Same module as
                  'transformer.7' in the original p4_borzoi_embeddings.py.
  --layers=3,5,-1 any blocks (use = when a value starts with -); --list_layers prints them.

The forward pass stops as soon as the deepest requested block has run, so the
upsampling, crop and 7,611-track head are never computed. That also removes
Borzoi's minimum-length requirement (the crop needs >= 6,144 output bins), so
shorter windows such as 196,608 bp work for cross-model comparisons.

Output: no crop by default, every position is kept. At 524,288 bp that is
(4,096 positions x 1,536 channels) per gene per layer, 12.6 MB at fp16.
--crop_bins / --crop_bp keep only a TSS-centered window instead.

Default --variants full,pool8,proj256,pool2_proj512 (20,000 genes, fp16):
  full     4,096 x 1,536   252 GB on disk
  pool8      512 x 1,536    31 GB   1,024 bp per position, all channels
  proj256  4,096 x   256    42 GB   128 bp per position, random 1536 -> 256
  pool2_proj512
           2,048 x   512    42 GB   256 bp per position, random 1536 -> 512

    python p4_borzoi_embeddings.py --chunk_folder CHUNKS --output_folder EMB
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from p4_common import Adapter, StopForward, run


class BorzoiAdapter(Adapter):
    name = 'borzoi'
    bin_size = 128
    default_seq_len = 524_288
    default_variants = 'full,pool8,proj256,pool2_proj512'
    packages = ('borzoi_pytorch', 'transformers', 'einops')

    def add_args(self, p):
        p.add_argument('--model', default='johahi/borzoi-replicate-0',
                       help='Hugging Face id or local directory (replicates 0-3)')
        p.add_argument('--autocast', choices=['off', 'bf16'], default='off',
                       help='bf16 autocast for speed; off matches the original fp32 run')

    def check_seq_len(self, L):
        if L % self.bin_size:
            raise ValueError(f"Borzoi needs a window that is a multiple of {self.bin_size} bp")

    def load(self, args, device):
        import torch
        from borzoi_pytorch import Borzoi
        print(f"Loading Borzoi: {args.model}")
        self.model = Borzoi.from_pretrained(args.model).to(device).eval()
        self.args, self.device = args, device
        self.blocks = [f'transformer_block_{k}' for k in range(len(self.model.transformer))]
        self.cache, self.wanted, self.stop_at = {}, set(), None
        for k, block in enumerate(self.model.transformer):
            block.register_forward_hook(self._hook(k))
        n = sum(p.numel() for p in self.model.parameters()) / 1e6
        print(f"  {n:.0f}M params, {len(self.blocks)} transformer blocks")

    def _hook(self, k):
        name = self.blocks[k]

        def hook(_mod, _inp, out):
            if name in self.wanted:
                self.cache[name] = out.detach()      # (B, positions, dim): blocks run NLC
            if k == self.stop_at:
                raise StopForward
        return hook

    def block_taps(self):
        return self.blocks

    def forward(self, x, taps):
        import torch
        self.cache.clear()
        self.wanted = set(taps)
        self.stop_at = max(self.blocks.index(t) for t in taps)
        ctx = (torch.autocast(self.device.type, dtype=torch.bfloat16)
               if self.args.autocast == 'bf16' else torch.autocast(self.device.type, enabled=False))
        try:
            with ctx:
                self.model.get_embs_after_crop(x)          # (B, 4, L) input
        except StopForward:
            pass
        out = {t: self.cache[t] for t in taps}
        self.cache.clear()
        return out

    def describe(self):
        return {'weights': self.args.model, 'autocast': self.args.autocast,
                'tap_modules': {b: f'transformer.{k}' for k, b in enumerate(self.blocks)}}


if __name__ == '__main__':
    run(BorzoiAdapter())
