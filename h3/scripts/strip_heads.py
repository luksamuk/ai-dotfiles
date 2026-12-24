#!/usr/bin/env python3
"""Cria variante do Acc-8Step sem as chaves de final_layer (head banks PDD: 1024/3072)
que o WanGP 29/nov+/mmgp 5.1 nao aceita no modelo pruned (final_layer linear 32/96)."""
import sys
from safetensors import safe_open
from safetensors.torch import save_file

src, dst = sys.argv[1], sys.argv[2]
with safe_open(src, framework="pt", device="cpu") as f:
    meta = dict(f.metadata() or {})
    keys = list(f.keys())
    keep = [k for k in keys if "final_layer." not in k]
    drop = [k for k in keys if "final_layer." in k]
    print("keys:", len(keys), "keep:", len(keep), "drop:", len(drop))
    for k in drop:
        print("  drop:", k)
    tensors = {k: f.get_tensor(k) for k in keep}
save_file(tensors, dst, metadata=meta)
print("saved:", dst, sum(t.numel() * t.element_size() for t in tensors.values()) / 1e6, "MB")
