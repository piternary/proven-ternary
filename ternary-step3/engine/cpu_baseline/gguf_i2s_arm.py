#!/usr/bin/env python3
"""Repack Microsoft's BitNet b1.58 2B4T GGUF (I2_S packed for x86) into bitnet.cpp's ARM I2_S layout, checking every
ternary weight against Hugging Face's safetensors on the way.

    python3 engine/cpu_baseline/gguf_i2s_arm.py      (after bitnet_e2e.py fetch and engine/fetch_model.py)
        -> engine/cpu_baseline/e2e/ggml-model-i2_s-arm.gguf

Why: bitnet.cpp's I2_S byte layout depends on the CPU it was quantised for (src/ggml-bitnet-mad.cpp, quantize_i2_s):
  x86 (QK 128): lane i*128 + j  ->  byte i*32 + j % 32, bits 6 - 2*(j // 32)
  ARM (QK  64): lane i*64  + j  ->  byte i*16 + j % 16, bits 6 - 2*(j // 16)
(lanes counted over the whole tensor, row after row; code = w + 1). The published GGUF uses the x86 layout, so the ARM
build reads its weights scrambled (it wrote garbage on the KV260). This rewrites only the packed bytes of the 210
I2_S tensors -- what quantize_i2_s would have written on an ARM machine; the per-tensor scale after the data, every
other tensor and all metadata are copied unchanged. Checks: every unpacked weight equals the safetensors weight
(q/k rows compared both as stored and as llama.cpp's RoPE row permutation: they are stored unpermuted); the scale
is reported against HF's weight_scale (within 0.3%, not bit-equal); the ARM bytes unpack back to the same weights. Written 19 Nov 2026 (engine milestone 5)."""
import hashlib, os, struct, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
SRC = os.path.join(HERE, "e2e", "ggml-model-i2_s.gguf")
DST = os.path.join(HERE, "e2e", "ggml-model-i2_s-arm.gguf")
NAMES = {"attn_q": "q_proj", "attn_k": "k_proj", "attn_v": "v_proj", "attn_output": "o_proj", "ffn_gate": "gate_proj",
         "ffn_up": "up_proj", "ffn_down": "down_proj"}

# GGUF value types
SCALAR = {0: "<B", 1: "<b", 2: "<H", 3: "<h", 4: "<I", 5: "<i", 6: "<f", 7: "<?", 10: "<Q", 11: "<q", 12: "<d"}


def read_gguf(path):
    f = open(path, "rb")
    magic, ver, nt, nkv = struct.unpack("<4sIQQ", f.read(24))
    assert magic == b"GGUF", magic

    def rstr():
        n = struct.unpack("<Q", f.read(8))[0]
        return f.read(n).decode("utf-8", "replace")

    def rval(t):
        if t in SCALAR:
            return struct.unpack(SCALAR[t], f.read(struct.calcsize(SCALAR[t])))[0]
        if t == 8:
            return rstr()
        if t == 9:
            at, n = struct.unpack("<IQ", f.read(12))
            return [rval(at) for _ in range(n)]
        raise ValueError(f"GGUF value type {t}")
    kv = {}
    for _ in range(nkv):
        k = rstr()
        kv[k] = rval(struct.unpack("<I", f.read(4))[0])
    tensors = []
    for _ in range(nt):
        name = rstr()
        nd = struct.unpack("<I", f.read(4))[0]
        dims = struct.unpack(f"<{nd}Q", f.read(8 * nd))
        typ, off = struct.unpack("<IQ", f.read(12))
        tensors.append(dict(name=name, dims=dims, type=typ, offset=off))
    align = kv.get("general.alignment", 32)
    base = (f.tell() + align - 1) // align * align
    return kv, tensors, base


def unpack_x86(b, n):
    q = np.frombuffer(b, np.uint8)[:n // 4].reshape(-1, 32)            # (blocks, 32)
    codes = np.stack([(q >> (6 - 2 * g)) & 3 for g in range(4)], axis=1)  # (blocks, group, pos) -> lane g*32+pos
    return codes.reshape(-1).astype(np.int8) - 1


def pack_arm(w):
    c = (w.astype(np.int16) + 1).astype(np.uint8).reshape(-1, 4, 16)   # (blocks of 64, group, pos)
    out = np.zeros((c.shape[0], 16), np.uint8)
    for g in range(4):
        out |= c[:, g, :] << (6 - 2 * g)
    return out.reshape(-1)


def unpack_arm(b, n):
    q = np.frombuffer(b, np.uint8)[:n // 4].reshape(-1, 16)
    codes = np.stack([(q >> (6 - 2 * g)) & 3 for g in range(4)], axis=1)
    return codes.reshape(-1).astype(np.int8) - 1


def rope_permute(W, n_head):
    """llama.cpp's convert permute for q/k rows (HF rotate_half order -> interleaved)."""
    R, K = W.shape
    return W.reshape(n_head, 2, R // n_head // 2, K).swapaxes(1, 2).reshape(R, K)


def main():
    import eng_model as M
    kv, tensors, base = read_gguf(SRC)
    types = {t["type"] for t in tensors}
    i2 = [t for t in tensors if t["name"].startswith("blk.") and t["name"].endswith(".weight")
          and t["name"].split(".")[2] in NAMES]
    i2type = {t["type"] for t in i2}
    print(f"GGUF: {len(tensors)} tensors, types {sorted(types)}; {len(i2)} ternary matrices, type id {i2type}; "
          f"arch {kv.get('general.architecture')}, heads {kv.get('bitnet-b1.58.attention.head_count', kv.get('bitnet.attention.head_count'))}")
    assert len(i2) == 210 and len(i2type) == 1
    st = M.LocalST()
    nh = 20
    nkv = 5
    data = bytearray(open(SRC, "rb").read())
    perm_used, scales = {}, []
    for t in i2:
        _, l, kind, _ = t["name"].split(".")
        l, m = int(l), NAMES[kind]
        K, R = t["dims"]
        n = R * K
        off = base + t["offset"]
        w = unpack_x86(bytes(data[off:off + n // 4]), n).reshape(R, K)
        Wh = st.ternary(M.tname(l, m) + ".weight")
        how = None
        if np.array_equal(w, Wh):
            how = "as stored"
        elif m in ("q_proj", "k_proj") and np.array_equal(w, rope_permute(Wh, nh if m == "q_proj" else nkv)):
            how = "RoPE-permuted rows"
        if how is None:
            sys.exit(f"{t['name']}: GGUF weights (read with the x86 layout) differ from safetensors {M.tname(l, m)}")
        perm_used[m] = how
        sc = struct.unpack("<f", bytes(data[off + n // 4:off + n // 4 + 4]))[0]
        ws = float(st.bf16(M.tname(l, m) + ".weight_scale").reshape(-1)[0])
        scales.append((sc, ws))
        arm = pack_arm(w.reshape(-1))
        if not np.array_equal(unpack_arm(arm.tobytes(), n), w.reshape(-1)):
            sys.exit("ARM repacking does not round-trip")
        data[off:off + n // 4] = arm.tobytes()
    open(DST + ".part", "wb").write(data)
    os.replace(DST + ".part", DST)
    r = [sc / ws for sc, ws in scales]
    print("  every ternary weight of all 210 matrices == Hugging Face's safetensors ("
          + ", ".join(f"{m}: {h}" for m, h in perm_used.items()) + ")")
    print(f"  per-tensor scale in the GGUF / HF weight_scale: {min(r):.4f} .. {max(r):.4f} (the GGUF's scales differ from "
          f"HF's bf16 weight_scale by up to {100 * max(abs(x - 1) for x in r):.2f}%: made from unrounded values)")
    print(f"  wrote {os.path.relpath(DST, os.path.dirname(os.path.dirname(HERE)))}: {len(data):,} bytes, SHA-256 "
          f"{hashlib.sha256(data).hexdigest()[:16]}...; only the 210 matrices' packed bytes changed (ARM layout)")


if __name__ == "__main__":
    main()
