#!/usr/bin/env python3
"""
P4 (AlphaGenome) - gene embeddings via alphagenome-pytorch (genomicsxai).

AlphaGenome trunk: conv U-Net encoder (1 bp -> 128 bp) -> 9-block transformer
tower at 128 bp / 1536 dims (with a pair branch) -> output embedders ->
decoder back to 1 bp -> heads.

  --layers last     (default) tower_block_8, the tower output and the last
                    layer before decoding, as in the earlier run
  --layers=4,6,-1   any tower blocks (use = when a value starts with -); --list_layers prints them
  --layers last,embeddings_128bp
                    also store the 3072-dim 128 bp output embedding

The decoder is never run (encode(..., resolutions=(128,))), and when
embeddings_128bp is not requested the pass stops after the deepest requested
block. Tower blocks are nn.ModuleDicts driven by TransformerTower._forward_block,
so forward hooks on them never fire; capture wraps that method instead.

Output: no crop by default, every position is kept. At 1,048,576 bp that is
(8,192 positions x 1,536 channels) per gene per block, 25.2 MB at fp16
((4,096 x 1,536) at 524,288 bp); embeddings_128bp is (8,192 x 3,072).

Default --variants full,pool16,proj128,pool4_proj512 (20,000 genes, fp16):
  full     8,192 x 1,536   503 GB on disk
  pool16     512 x 1,536    31 GB   2,048 bp per position, all channels
  proj128  8,192 x   128    42 GB   128 bp per position, random 1536 -> 128
  pool4_proj512
           2,048 x   512    42 GB   512 bp per position, random 1536 -> 512

Window: any multiple of 2,048 bp up to 1,048,576. Default 1,048,576 (full
context); --seq_len 524288 reads the Borzoi-length one-hot folder instead.

    python p4_alphagenome_embeddings.py --chunk_folder CHUNKS --output_folder EMB \
        --weights model_all_folds.safetensors
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from p4_common import Adapter, StopForward, run

ORGANISM_INDEX = {'human': 0, 'mouse': 1}


class AlphaGenomeAdapter(Adapter):
    name = 'alphagenome'
    bin_size = 128
    default_seq_len = 1_048_576
    default_variants = 'full,pool16,proj128,pool4_proj512'
    packages = ('alphagenome_pytorch', 'safetensors')

    def add_args(self, p):
        p.add_argument('--weights', required=True,
                       help='alphagenome-pytorch checkpoint (.safetensors / .pth), e.g. '
                            'hf download gtca/alphagenome_pytorch model_all_folds.safetensors')
        p.add_argument('--organism', choices=sorted(ORGANISM_INDEX), default='mouse')
        p.add_argument('--precision', choices=['mixed', 'float32'], default='mixed',
                       help="'mixed' = bf16 compute (matches the JAX model)")

    def check_seq_len(self, L):
        if L % 2048 or not 2048 <= L <= 2 ** 20:
            raise ValueError("AlphaGenome needs a multiple of 2,048 bp, at most 1,048,576")

    def load(self, args, device):
        from alphagenome_pytorch import AlphaGenome
        from alphagenome_pytorch.config import DtypePolicy
        policy = (DtypePolicy.mixed_precision() if args.precision == 'mixed'
                  else DtypePolicy.full_float32())
        print(f"Loading AlphaGenome: {args.weights} (precision={args.precision})")
        self.model = AlphaGenome.from_pretrained(args.weights, dtype_policy=policy,
                                                 device=str(device)).eval()
        self.args, self.device = args, device
        tower = self.model.tower
        self.blocks = [f'tower_block_{k}' for k in range(len(tower.blocks))]
        idx = {id(b): k for k, b in enumerate(tower.blocks)}
        original = tower._forward_block
        self.cache, self.wanted, self.stop_at = {}, set(), None

        def recording_forward_block(block, x, pair_x, compute_dtype):
            x, pair_x = original(block, x, pair_x, compute_dtype)
            k = idx[id(block)]
            if self.blocks[k] in self.wanted:
                self.cache[self.blocks[k]] = x.detach()     # (B, positions, dim): tower is NLC
            if k == self.stop_at:
                raise StopForward
            return x, pair_x

        tower._forward_block = recording_forward_block
        n = sum(p.numel() for p in self.model.parameters()) / 1e6
        print(f"  {n:.0f}M params, {len(self.blocks)} tower blocks, organism={args.organism}")

    def block_taps(self):
        return self.blocks

    def extra_taps(self):
        return {'embeddings_128bp': '3072-dim output embedding at 128 bp (what 128 bp heads read)'}

    def forward(self, x, taps):
        import torch
        self.cache.clear()
        self.wanted = set(taps)
        need_embed = 'embeddings_128bp' in taps
        blocks = [t for t in taps if t in self.blocks]
        self.stop_at = None if need_embed else max(self.blocks.index(t) for t in blocks)
        org = torch.full((x.shape[0],), ORGANISM_INDEX[self.args.organism],
                         dtype=torch.long, device=x.device)
        emb = None
        # Mixed precision keeps weights in float32 and computes in bfloat16; like the
        # package's own predict(), that needs autocast around encode()
        compute = self.model.dtype_policy.compute_dtype
        try:
            with torch.autocast(device_type=x.device.type, dtype=compute,
                                enabled=compute != torch.float32):
                emb = self.model.encode(x.permute(0, 2, 1).contiguous(), org,
                                        resolutions=(128,), channels_last=True)  # wants (B, L, 4)
        except StopForward:
            pass
        out = {t: self.cache[t] for t in blocks}
        if need_embed:
            out['embeddings_128bp'] = emb['embeddings_128bp']
        self.cache.clear()
        return out

    def describe(self):
        return {'weights': os.path.abspath(self.args.weights), 'organism': self.args.organism,
                'precision': self.args.precision}


if __name__ == '__main__':
    run(AlphaGenomeAdapter())