#!/usr/bin/env python3
"""Whole-layer data for the ternary engine: BitNet b1.58 2B4T layer 0 q_proj (2560 x 2560), the demo
sentence's exact int8 activations for every token, and the exact integer results.

    PYTHONPATH=~/.local/lib/ternary-demo python3 engine/eng_layer.py prepare   -> engine/data/l0_qproj.npz

(run from ternary-step3/; uses demo/cache, no download needed after the demo was prepared). Checks:
the q_proj tensor's sha256 equals the one recorded in weights/...64x64.json, and the first 64 rows of
the exact result equal demo/out/ternary_sentence.json's yfull (computed and checked on 17 Nov
against Hugging Face's PyTorch code and the chip). Written 18 Nov 2026 (engine milestone 1)."""
import hashlib, json, os, sys
import numpy as np
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "demo"))
sys.path.insert(0, os.path.join(HERE, "engine"))
import eng_data as D

OUT = os.path.join(HERE, "engine", "data", "l0_qproj.npz")


def prepare():
    import bitnet_demo as B
    st = B.Safetensors()
    cfg = json.loads(B.cached("config.json", lambda: B.http("config.json")))
    qraw = st.raw("model.layers.0.self_attn.q_proj.weight")
    sha = hashlib.sha256(qraw).hexdigest()
    rec = json.load(open(B.WEIGHTS))["source_tensor_sha256"]
    if sha != rec:
        sys.exit(f"q_proj sha256 {sha} != recorded {rec}")
    Wm = B.unpack_qproj(qraw).astype(np.int8)
    s = json.load(open(os.path.join(HERE, "demo", "out", "ternary_sentence.json")))
    xs, scales, ys = [], [], []
    for t in s["tokens"]:
        xq, sc, _ = B.layer0_qproj_input(st, t["id"], cfg["rms_norm_eps"])
        if xq[:64].tolist() != t["xq64"]:
            sys.exit(f"token {t['piece']!r}: activations differ from the verified demo file")
        y = D.reference(Wm, xq)
        if y[:64].tolist() != t["yfull"]:
            sys.exit(f"token {t['piece']!r}: exact result differs from the verified demo file")
        xs.append(xq); scales.append(sc); ys.append(y)
    packed, C, G = D.pack_weights(Wm)
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    np.savez_compressed(OUT, w=Wm, packed=np.frombuffer(packed, dtype=np.uint8), x=np.array(xs),
                        y=np.array(ys), act_scale=np.array(scales), weight_scale=s["weight_scale"],
                        ids=np.array([t["id"] for t in s["tokens"]]),
                        pieces=np.array([t["piece"] for t in s["tokens"]]), sha256=sha, C=C, G=G)
    print(f"  q_proj sha256 matches; {len(xs)} tokens; packed weights {len(packed)} bytes "
          f"({C} chunks x {G} row groups = {C * G} beats); |x| max {np.abs(xs).max()}, |y| max "
          f"{np.abs(ys).max()} (engine range +-{D.AMAX}); first 64 rows match the verified demo file")
    print(f"  saved {os.path.relpath(OUT, HERE)} ({os.path.getsize(OUT) // 1024} KB)")


if __name__ == "__main__":
    if sys.argv[1:] != ["prepare"]:
        sys.exit(__doc__)
    prepare()
