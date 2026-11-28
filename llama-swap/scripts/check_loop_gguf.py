#!/usr/bin/env python3
"""Verify a looped GGUF: metadata arrays extended correctly + sandwich-norm scaling exact.

usage: check_loop_gguf.py BASE.gguf LOOP.gguf A B [REPS] [ALPHA]
"""
import os, struct, sys
import numpy as np

SZ = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}


def read(p):
    f = open(p, 'rb')
    assert f.read(4) == b'GGUF'
    f.read(4)
    nt, nkv = struct.unpack('<QQ', f.read(16))

    def s():
        n = struct.unpack('<Q', f.read(8))[0]
        return f.read(n).decode('utf-8', 'replace')

    def val(t):
        if t == 8:
            return s()
        if t == 9:
            et = struct.unpack('<I', f.read(4))[0]
            n = struct.unpack('<Q', f.read(8))[0]
            out = []
            for _ in range(n):
                if et == 8: out.append(s())
                elif et == 7: out.append(struct.unpack('<?', f.read(1))[0])
                elif et == 6: out.append(struct.unpack('<f', f.read(4))[0])
                elif et == 5: out.append(struct.unpack('<i', f.read(4))[0])
                elif et == 4: out.append(struct.unpack('<I', f.read(4))[0])
                elif et == 10: out.append(struct.unpack('<Q', f.read(8))[0])
                else: raise ValueError(et)
            return out
        fmt = {0: '<B', 1: '<b', 2: '<H', 3: '<h', 4: '<I', 5: '<i', 6: '<f', 7: '<?', 10: '<Q', 11: '<q', 12: '<d'}[t]
        return struct.unpack(fmt, f.read(SZ[t]))[0]

    kv = {}
    for _ in range(nkv):
        k = s()
        t = struct.unpack('<I', f.read(4))[0]
        kv[k] = val(t)
    T = {}
    for _ in range(nt):
        name = s()
        nd = struct.unpack('<I', f.read(4))[0]
        dims = [struct.unpack('<Q', f.read(8))[0] for _ in range(nd)]
        tt = struct.unpack('<I', f.read(4))[0]
        off = struct.unpack('<Q', f.read(8))[0]
        T[name] = (tt, dims, off)
    start = (f.tell() + 31) // 32 * 32
    return f, start, T, kv


def raw(f, s, T, name):
    tt, dims, off = T[name]
    k = int(np.prod(dims))
    f.seek(s + off)
    assert tt == 0, f"{name} is not f32"
    return np.frombuffer(f.read(k * 4), dtype=np.float32).copy()


if __name__ == "__main__":
    base_p, loop_p = sys.argv[1], sys.argv[2]
    A, B = int(sys.argv[3]), int(sys.argv[4])
    REPS = int(sys.argv[5]) if len(sys.argv) > 5 else 2
    ALPHA = float(sys.argv[6]) if len(sys.argv) > 6 else 1.0 / REPS
    fA, sA, TA, kvA = read(base_p)
    fB, sB, TB, kvB = read(loop_p)
    W = B - A + 1
    NEW = (REPS - 1) * W
    nb = kvA['lfm3.block_count']
    nl = kvB['lfm3.block_count']
    print(f"block_count {nb} -> {nl} (expected {nb + NEW})  {'OK' if nl == nb + NEW else 'MISMATCH'}")
    for key in ('lfm3.attention.head_count_kv', 'lfm3.attention.sliding_window_pattern'):
        want = list(kvA[key][:B + 1]) + [kvA[key][i] for _ in range(REPS - 1) for i in range(A, B + 1)] + list(kvA[key][B + 1:])
        got = list(kvB[key])
        print(f"{key}: {'OK' if got == want else 'MISMATCH'} (len {len(got)})")
    bad = 0
    for i in range(A, B + 1):
        for nm in ('post_attention_norm.weight', 'post_ffw_norm.weight'):
            a = raw(fA, sA, TA, f'blk.{i}.{nm}')
            for rep in range(REPS):
                dst = i + rep * W
                d = np.abs(raw(fB, sB, TB, f'blk.{dst}.{nm}') - a * np.float32(ALPHA)).max()
                bad += int(d != 0)
                print(f"blk.{i}.{nm} -> blk.{dst}: max|got - {ALPHA}*base| = {d:.2e}")
    # untouched tensor must be byte-identical in the copy
    a = raw(fA, sA, TA, f'blk.{A}.attn_norm.weight')
    b = raw(fB, sB, TB, f'blk.{A + W}.attn_norm.weight')
    print(f"copy of blk.{A}.attn_norm identical: {np.array_equal(a, b)}")
    print("DAMPING EXACT" if bad == 0 else f"{bad} SCALE MISMATCHES")
