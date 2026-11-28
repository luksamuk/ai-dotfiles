#!/usr/bin/env python3
"""Training-free loop, GGUF edition: repeat a mid-stack window `REPS` times with
each application damped by `ALPHA` (default 1/REPS), physically duplicating the
window's tensors.

The damping lives in the sandwich norms (`post_attention_norm`, `post_ffw_norm`):
both HF and llama.cpp apply them as RMSNorm on the branch output before the
residual add, so scaling those f32 vectors scales that application's residual
step by exactly ALPHA.

usage: loop_gguf_k.py SRC.gguf DST.gguf A B REPS [ALPHA]
"""
import os, struct, sys
from collections import OrderedDict
import numpy as np

SRC = sys.argv[1]
DST = sys.argv[2]
A, B = int(sys.argv[3]), int(sys.argv[4])
REPS = int(sys.argv[5]) if len(sys.argv) > 5 else 2
ALPHA = float(sys.argv[6]) if len(sys.argv) > 6 else 1.0 / REPS

T = {0: '<B', 1: '<b', 2: '<H', 3: '<h', 4: '<I', 5: '<i', 6: '<f', 7: '<?', 10: '<Q', 11: '<q', 12: '<d'}
SZ = {'<B': 1, '<b': 1, '<H': 2, '<h': 2, '<I': 4, '<i': 4, '<f': 4, '<?': 1, '<Q': 8, '<q': 8, '<d': 8}
PER_LAYER = ('lfm3.attention.head_count_kv', 'lfm3.attention.sliding_window_pattern')


class R:
    def __init__(self, f): self.f = f
    def raw(self, n):
        b = self.f.read(n)
        if len(b) != n: raise EOFError(f"want {n} got {len(b)}")
        return b
    def u32(self): return struct.unpack('<I', self.raw(4))[0]
    def u64(self): return struct.unpack('<Q', self.raw(8))[0]
    def s(self):
        n = self.u64(); return self.raw(n)


f = open(SRC, 'rb'); r = R(f)
assert r.raw(4) == b'GGUF'
ver = r.u32(); n_tensors = r.u64(); n_kv = r.u64()


def read_kv(r):
    key = r.s().decode(); t = r.u32(); et0 = None
    if t == 8:
        val = r.s()
    elif t == 9:
        et = r.u32(); n = r.u64(); et0 = et; vals = []
        for _ in range(n):
            if et == 8: vals.append(r.s())
            elif et == 4: vals.append(struct.unpack('<I', r.raw(4))[0])
            elif et == 5: vals.append(struct.unpack('<i', r.raw(4))[0])
            elif et == 6: vals.append(struct.unpack('<f', r.raw(4))[0])
            elif et == 10: vals.append(struct.unpack('<Q', r.raw(8))[0])
            elif et == 7: vals.append(struct.unpack('<?', r.raw(1))[0])
            else: raise ValueError(f"array elem type {et}")
        val = vals
    else:
        val = struct.unpack(T[t], r.raw(SZ[T[t]]))[0]
    return key, t, val, et0


kvs = [read_kv(r) for _ in range(n_kv)]
kvmap = {k: (t, v) for k, t, v, _e in kvs}
n_layer = kvmap['lfm3.block_count'][1]
alignment = kvmap.get('general.alignment', (6, 32))[1]
assert 0 <= A <= B < n_layer
W = B - A + 1
NEW = (REPS - 1) * W

tensors = []
for _ in range(n_tensors):
    name = r.s().decode(); nd = r.u32()
    dims = [struct.unpack('<Q', r.raw(8))[0] for _ in range(nd)]
    tt = r.u32(); off = r.u64()
    tensors.append([name, dims, tt, off])

data_start = (f.tell() + alignment - 1) // alignment * alignment
data_len = os.path.getsize(SRC) - data_start
order = sorted(range(len(tensors)), key=lambda i: tensors[i][3])
nbytes = {}
for j, i in enumerate(order):
    nxt = tensors[order[j + 1]][3] if j + 1 < len(order) else data_len
    nbytes[i] = nxt - tensors[i][3]

# ---- output tensor order: non-block tensors, layers 0..B, window copies, rest
src_idx, out_names, scale = [], [], []
for i, (name, dims, tt, off) in enumerate(tensors):
    if not name.startswith('blk.'):
        src_idx.append(i); out_names.append(name); scale.append(1.0)


def layer_tensors(il):
    return [j for j, t in enumerate(tensors) if t[0].startswith(f'blk.{il}.')]


def shifted(name, k):
    p = name.split('.')
    if p[0] == 'blk': p[1] = str(int(p[1]) + k)
    return '.'.join(p)


def is_norm(name):
    return name.endswith('post_attention_norm.weight') or name.endswith('post_ffw_norm.weight')


for il in range(n_layer):
    for j in layer_tensors(il):
        nm = tensors[j][0]
        src_idx.append(j)
        out_names.append(nm if il <= B else shifted(nm, NEW))
        # damp the original window applications too
        scale.append(ALPHA if (A <= il <= B and is_norm(nm)) else 1.0)
    if il == B:
        for rep in range(REPS - 1):
            for lay in range(A, B + 1):
                for j in layer_tensors(lay):
                    nm = tensors[j][0]
                    src_idx.append(j); out_names.append(shifted(nm, NEW))
                    scale.append(ALPHA if is_norm(nm) else 1.0)

assert len(src_idx) == len(out_names) == len(scale)

new_kvs = []
for k, t, v, et0 in kvs:
    if k == 'lfm3.block_count':
        new_kvs.append((k, t, n_layer + NEW, et0))
    elif k in PER_LAYER:
        assert len(v) == n_layer, (k, len(v), n_layer)
        nv = list(v[:B + 1]) + [v[i] for _ in range(REPS - 1) for i in range(A, B + 1)] + list(v[B + 1:])
        assert len(nv) == n_layer + NEW, (k, len(nv))
        new_kvs.append((k, t, nv, et0))
    else:
        new_kvs.append((k, t, v, et0))


def enc_s(s):
    b = s.encode() if isinstance(s, str) else s
    return struct.pack('<Q', len(b)) + b


def enc_kv(k, t, v, et0):
    out = enc_s(k) + struct.pack('<I', t)
    if t == 8:
        out += enc_s(v)
    elif t == 9:
        et = et0 if et0 is not None else 8
        out += struct.pack('<I', et) + struct.pack('<Q', len(v))
        for x in v:
            if et == 8: out += enc_s(x)
            elif et == 4: out += struct.pack('<I', int(x))
            elif et == 5: out += struct.pack('<i', int(x))
            elif et == 6: out += struct.pack('<f', x)
            elif et == 10: out += struct.pack('<Q', int(x))
            elif et == 7: out += struct.pack('<?', bool(x))
    else:
        out += struct.pack(T[t], v)
    return out


new_off, cur = [], 0
for j, si in enumerate(src_idx):
    cur = (cur + alignment - 1) // alignment * alignment
    new_off.append(cur)
    cur += nbytes[si]

hdr = bytearray(b'GGUF' + struct.pack('<I', ver))
hdr += struct.pack('<Q', len(src_idx)) + struct.pack('<Q', len(new_kvs))
for k, t, v, et0 in new_kvs:
    hdr += enc_kv(k, t, v, et0)
for j, si in enumerate(src_idx):
    nm, dm, tt, o2 = tensors[si]
    hdr += enc_s(out_names[j]) + struct.pack('<I', len(dm))
    for d in dm:
        hdr += struct.pack('<Q', d)
    hdr += struct.pack('<I', tt) + struct.pack('<Q', new_off[j])
pad = (-len(hdr)) % alignment

print(f"layers {n_layer} -> {n_layer + NEW}  window [{A}-{B}] x{REPS} alpha={ALPHA:.4f}")
print(f"tensors {n_tensors} -> {len(src_idx)}  data {data_len/1e9:.3f} -> {cur/1e9:.3f} GB")

with open(DST, 'wb') as o:
    o.write(hdr); o.write(b'\x00' * pad)
    base = o.tell()
    assert (base + new_off[0]) % alignment == 0
    for j, si in enumerate(src_idx):
        want = base + new_off[j]
        assert o.tell() <= want
        o.write(b'\x00' * (want - o.tell()))
        f.seek(data_start + tensors[si][3])
        if scale[j] != 1.0:
            tt = tensors[si][2]
            assert tt == 0, f"damped tensor {out_names[j]} is type {tt}, expected f32"
            buf = np.frombuffer(f.read(nbytes[si]), dtype=np.float32) * np.float32(scale[j])
            o.write(buf.astype(np.float32).tobytes())
        else:
            left = nbytes[si]
            while left:
                chunk = f.read(min(left, 32 << 20))
                if not chunk: raise EOFError
                o.write(chunk); left -= len(chunk)
print("wrote", DST, os.path.getsize(DST), "bytes")
