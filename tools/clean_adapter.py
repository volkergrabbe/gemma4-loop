"""Strip a bloated adapter.pt down to the real adapter tensors.

The first save used substring matching, so `up`/`down` also matched the base
model's `up_proj`/`down_proj` weights (1.47 GB). This keeps only the adapter's
own top-level modules.
"""
import sys

import torch

PREFIXES = ("step_embeddings", "loop_gates", "loop_norm", "input_norm", "core.", "_bridge_")

src = sys.argv[1]
state = torch.load(src, map_location="cpu", weights_only=True)
clean = {k: v for k, v in state.items() if k.startswith(PREFIXES)}
dropped = len(state) - len(clean)
torch.save(clean, src)
n = sum(v.numel() for v in clean.values())
print(f"kept {len(clean)} tensors ({n:,} params), dropped {dropped}, size now "
      f"{sum(v.numel() * v.element_size() for v in clean.values()) / 1e6:.1f} MB")
for k in sorted(clean)[:12]:
    print("  ", k, tuple(clean[k].shape))
