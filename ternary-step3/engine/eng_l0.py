#!/usr/bin/env python3
"""All seven ternary matrices of BitNet b1.58 2B4T layer 0, as exact engine jobs, from the real sentence.

    PYTHONPATH=~/.local/lib/ternary-hf:~/.local/lib/ternary-demo python3 engine/eng_l0.py prepare
        -> engine/data/l0_all.npz           (run from ternary-step3/; ~20 MB of layer-0 tensors fetched once)

How the reference is made (nothing re-implemented: attention, RoPE, RMSNorm, ReLU^2 and the 8-bit
activation quantiser are Hugging Face transformers' own code, v5.21.1, run in PyTorch on the PC):
  run A  - HF's BitNet layer 0 exactly as HF runs it (AutoBitLinear "offline": bf16 matmul of the
           dequantised activations, times weight_scale);
  run B  - the same layer, but each ternary matrix computes its product EXACTLY: the 8-bit
           activations are made with HF's own expression, y = W @ xq in integers (what the engine
           computes), output = y / act_scale * weight_scale. Every matrix's (xq, y) is recorded.
Checks: q/k/v inputs of run B equal the activations verified on 17 Nov (identical to HF on 314 tokens,
and run on the chip), q_proj's y equals the verified l0_qproj.npz, every y is recomputed with numpy
int64; run B vs run A is reported (how far HF's bf16 rounding moves the layer; not required to be 0).
The engine's job is then: for every matrix and token, y = W @ xq, bit-exact.
Written 19 Nov 2026 (engine milestone 4: a whole layer's matrices)."""
import hashlib, json, os, sys
os.environ.setdefault("TORCHDYNAMO_DISABLE", "1")     # HF's ActQuant is @torch.compile: run it eagerly (as on 17 Nov)
import numpy as np

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "demo"))
sys.path.insert(0, os.path.join(HERE, "engine"))
import eng_data as D

OUT = os.path.join(HERE, "engine", "data", "l0_all.npz")
QPROJ = os.path.join(HERE, "engine", "data", "l0_qproj.npz")
P = "model.layers.0."
MATS = [("q_proj", "self_attn"), ("k_proj", "self_attn"), ("v_proj", "self_attn"), ("o_proj", "self_attn"),
        ("gate_proj", "mlp"), ("up_proj", "mlp"), ("down_proj", "mlp")]
NORMS = ["input_layernorm", "post_attention_layernorm", "self_attn.attn_sub_norm", "mlp.ffn_sub_norm"]


def raw_tensor(B, st, name, chunk=1 << 20):
    """A whole tensor from model.safetensors, in 1 MB range requests (the CDN cuts long single downloads)."""
    t = st.hdr[name]
    a, b = t["data_offsets"]

    def fetch():
        return b"".join(B.http("model.safetensors", (st.base + o, st.base + min(o + chunk, b) - 1))
                        for o in range(a, b, chunk))
    data = B.cached(name, fetch)
    if len(data) != b - a:
        sys.exit(f"{name}: cached size {len(data)} != {b - a}")
    return data


def prepare():
    import torch
    import bitnet_demo as B
    from transformers import BitNetConfig
    from transformers.models.bitnet.modeling_bitnet import BitNetModel
    from transformers.integrations.bitnet import AutoBitLinear, unpack_weights
    import transformers
    torch.manual_seed(0)
    st = B.Safetensors()
    cfg = json.loads(B.cached("config.json", lambda: B.http("config.json")))
    Zq = np.load(QPROJ)
    ids = [int(i) for i in Zq["ids"]]
    T = len(ids)

    # ---- tensors of layer 0
    W, ws, sha = {}, {}, {}
    for m, part in MATS:
        name = f"{P}{part}.{m}.weight"
        raw = raw_tensor(B, st, name)
        sha[m] = hashlib.sha256(raw).hexdigest()
        packed = torch.frombuffer(bytearray(raw), dtype=torch.uint8).reshape(st.hdr[name]["shape"])
        Wt = unpack_weights(packed, dtype=torch.int8)                    # HF's own unpacking
        Wn = np.concatenate([((packed.numpy() >> (2 * i)) & 3).astype(np.int8) - 1 for i in range(4)], axis=0)
        if not np.array_equal(Wt.numpy(), Wn):
            sys.exit(f"{m}: HF unpack_weights and numpy unpacking disagree")
        W[m] = Wn
        ws[m] = float(B.bf16_to_f32(raw_tensor(B, st, f"{P}{part}.{m}.weight_scale"))[0])
    if sha["q_proj"] != str(Zq["sha256"]) or not np.array_equal(W["q_proj"], Zq["w"]):
        sys.exit("q_proj differs from the verified l0_qproj.npz")
    norms = {n: B.bf16_to_f32(raw_tensor(B, st, f"{P}{n}.weight")) for n in NORMS}
    emb = np.stack([B.bf16_to_f32(st.raw("model.embed_tokens.weight", row=i)) for i in ids])
    print(f"  layer 0 tensors fetched: " + ", ".join(f"{m} {W[m].shape[0]}x{W[m].shape[1]}" for m, _ in MATS))

    # ---- HF's model with one layer (embedding rows passed in directly)
    c = {k: v for k, v in cfg.items() if k not in ("quantization_config", "auto_map", "architectures")}
    c.update(num_hidden_layers=1, vocab_size=8, bos_token_id=None, eos_token_id=None)
    conf = BitNetConfig(**c)
    conf._attn_implementation = "eager"
    model = BitNetModel(conf).to(torch.bfloat16).eval()
    lay = model.layers[0]
    sd = {}
    for n in NORMS:
        sd[f"layers.0.{n}.weight"] = torch.from_numpy(norms[n]).to(torch.bfloat16)
    model.load_state_dict(sd, strict=False)
    for n in NORMS:
        got = lay.get_submodule(n).weight.detach().float().numpy()
        assert np.array_equal(got, norms[n]), n

    def hf_linear(m, dt=torch.bfloat16):
        R, K = W[m].shape
        lin = AutoBitLinear(K, R, bias=False, dtype=dt, online_quant=False)
        lin.weight.data = torch.from_numpy(W[m]).to(dt)
        lin.weight_scale.data = torch.tensor([ws[m]], dtype=torch.bfloat16).to(dt)
        return lin

    rec = {}

    class ExactLinear(torch.nn.Module):
        """The engine's view: int8 activations (HF's expression), exact integer product, scaled back."""
        def __init__(self, m):
            super().__init__()
            self.m, self.W = m, torch.from_numpy(W[m].astype(np.int64))

        def forward(self, input):
            a = input.float()
            scale = 127 / a.abs().max(dim=-1, keepdim=True).values.clamp_(min=1e-5)   # = HF ActQuant
            xq = (a * scale).round().clamp(-128, 127).to(torch.int64)
            y = xq @ self.W.T                                                       # exact integers
            rec[self.m] = (xq.reshape(-1, xq.shape[-1]).numpy().copy(), y.reshape(-1, y.shape[-1]).numpy().copy(),
                           scale.reshape(-1).numpy().copy())
            return (y.to(torch.float32) / scale * ws[self.m]).to(input.dtype)

    hf_in = {}

    def hook(m):
        def f(mod, args):
            a = args[0].float()
            scale = 127 / a.abs().max(dim=-1, keepdim=True).values.clamp_(min=1e-5)
            hf_in[m] = (a * scale).round().clamp(-128, 127).to(torch.int64).reshape(-1, a.shape[-1]).numpy()
        return f

    out = {}
    lay.register_forward_hook(lambda mod, args, o: out.__setitem__("h", (o[0] if isinstance(o, tuple) else o).float()))
    x_emb = torch.from_numpy(emb).to(torch.bfloat16)[None]
    pos = torch.arange(T)[None]
    for run in ("A", "B"):
        for m, part in MATS:
            mod = hf_linear(m) if run == "A" else ExactLinear(m)
            if run == "A":
                mod.register_forward_pre_hook(hook(m))
            setattr(lay.get_submodule(part), m, mod)
        with torch.no_grad():
            model(inputs_embeds=x_emb, position_ids=pos)
        out[run] = out.pop("h")[0].numpy()
    # run C: HF's layer in float32 throughout (a more precise version of A), to see which of A and B is closer
    model.float()
    for m, part in MATS:
        setattr(lay.get_submodule(part), m, hf_linear(m, torch.float32))
    with torch.no_grad():
        model(inputs_embeds=x_emb.float(), position_ids=pos)
    out["C"] = out.pop("h")[0].numpy()

    # ---- checks
    Xq = Zq["x"]
    for m in ("q_proj", "k_proj", "v_proj"):
        if not np.array_equal(rec[m][0], Xq):
            sys.exit(f"{m}: input activations differ from the verified l0_qproj.npz")
    if not np.array_equal(rec["q_proj"][1], Zq["y"]):
        sys.exit("q_proj results differ from the verified l0_qproj.npz")
    lines, data = [], {}
    for m, _ in MATS:
        xq, y, sc = rec[m]
        y2 = W[m].astype(np.int64) @ xq.T
        if not np.array_equal(y2.T, y):
            sys.exit(f"{m}: torch integer product != numpy int64")
        if np.abs(xq).max() > 128 or np.abs(y).max() > D.AMAX:
            sys.exit(f"{m}: values outside the engine's range")
        same = (hf_in[m] == xq).mean()
        lines.append(f"    {m:9s} {W[m].shape[0]:5d} x {W[m].shape[1]:4d}  |x| max {np.abs(xq).max():3d}  |y| max "
                     f"{np.abs(y).max():7d}  int8 inputs identical to HF's own run: {100 * same:6.2f}%")
        packed, C, G = D.pack_weights(W[m])
        data.update({f"{m}.w": W[m], f"{m}.x": xq.astype(np.int8), f"{m}.y": y.astype(np.int32),
                     f"{m}.act_scale": sc, f"{m}.weight_scale": ws[m], f"{m}.sha256": sha[m]})
    d = out["B"] - out["A"]
    rel = np.linalg.norm(d) / np.linalg.norm(out["A"])
    relc = {r: np.linalg.norm(out[r] - out["C"]) / np.linalg.norm(out["C"]) for r in "AB"}
    print("  checks: q/k/v inputs = the verified activations (all 14 tokens); q_proj results = verified; "
          "every result recomputed with numpy int64")
    print("\n".join(lines))
    print(f"  layer output, exact products vs HF's bf16 products: relative difference {rel:.4%}, max |diff| "
          f"{np.abs(d).max():.4g} (|h| max {np.abs(out['A']).max():.4g})")
    print(f"  against HF's layer in float32: HF bf16 (as shipped) differs by {relc['A']:.4%}, exact products by "
          f"{relc['B']:.4%}")
    macs = sum(W[m].size for m, _ in MATS)
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    np.savez_compressed(OUT, mats=np.array([m for m, _ in MATS]), ids=np.array(ids), pieces=Zq["pieces"],
                        h_exact=out["B"], h_hf=out["A"], h_hf32=out["C"], transformers=transformers.__version__, **data)
    print(f"  {T} tokens x 7 matrices; {macs:,} ternary weights ({macs / 4 / 1e6:.2f} MB at 2 bits)")
    print(f"  saved {os.path.relpath(OUT, HERE)} ({os.path.getsize(OUT) // 1024} KB)")


if __name__ == "__main__":
    if sys.argv[1:] != ["prepare"]:
        sys.exit(__doc__)
    prepare()
