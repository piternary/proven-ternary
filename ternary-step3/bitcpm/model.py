#!/usr/bin/env python3
"""OpenBMB BitCPM-CANN (Apache-2.0): ternary weights with one scale per output row, activations NOT quantized in
training. Can the KV260's engines run it, and what does it cost in quality? (20 Nov 2026)

    PYTHONPATH=~/.local/lib/ternary-hf:~/.local/lib/ternary-demo python3 bitcpm/model.py inspect 3b|8b

Format facts (read from the repos, not run): the inference repos hold "pseudo-quantized" bf16 weights made by
qat-convert.py --quant_type ternary --group_size -1: per output row r, s_r = 1/mean|W_r|, W_r <- clamp(round(W_r s_r),
-1, 1) / s_r. So every row of every ternary matrix holds only 0 and +-m_r (one magnitude per row). The training code
(BitCPM-CANN-3B-unquantized modeling_llama.py, LinearQuantizer) quantizes WEIGHTS ONLY: x stays bf16.

The engines need integer activations. Three modes (Exact module below):
  fp     y = (x @ C.T) * m             as shipped (float32 here; C = ternary codes)
  int8   xq = round(x * (127/max|x|)) per token, like BitNet; y = (xq @ C.T) / sx * m
  int16  x16 = round(x * (Q/max|x|)), Q = 32639 = 127*257, split x16 = 256*hi + lo with hi, lo in [-128, 127]
         (two int8 vectors: the eng5 bitstream's two cores, one weight pass); S = 256*(hi @ C.T) + (lo @ C.T) exact;
         y = S / sx * m
Every integer sum is exact in float32 (|hi|, |lo| <= 128, K <= 16384 -> |sum| < 2^24).
The weights are pytorch_model.bin: loaded only with torch.load(weights_only=True). Remote *.py files are never run."""
import json, os, sys, time
os.environ.setdefault("TORCHDYNAMO_DISABLE", "1")
import numpy as np

DATA = os.environ.get("BITCPM_DATA", "/data/bitcpm")
ROWS = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")
PART = {"q_proj": "self_attn", "k_proj": "self_attn", "v_proj": "self_attn", "o_proj": "self_attn",
        "gate_proj": "mlp", "up_proj": "mlp", "down_proj": "mlp"}
Q16 = 127 * 257
PROMPT = "Question: Which gas do plants take in from the air to make food?\nAnswer:"


def path(which, name=""):
    return os.path.join(DATA, which, name)


def config(which):
    return json.load(open(path(which, "config.json")))


def load_sd(which):
    import torch
    return torch.load(path(which, "pytorch_model.bin"), map_location="cpu", weights_only=True, mmap=True)


def ternary(w):
    """bf16 tensor -> (codes int8 [R, K], m float32 [R]); raises unless every row is 0 / +-m_r exactly."""
    import torch
    a = w.float()
    m = a.abs().amax(dim=1)
    safe = torch.where(m > 0, m, torch.ones_like(m))
    c = a / safe[:, None]
    ok = ((c == 0) | (c == 1) | (c == -1)).all(dim=1)
    if not bool(ok.all()):
        bad = int((~ok).nonzero()[0])
        vals = torch.unique(a[bad].abs())
        raise ValueError(f"row {bad} is not ternary x one scale: {len(vals)} distinct magnitudes, e.g. {vals[:6].tolist()}")
    return c.to(torch.int8), m


def mats(cfg):
    return [(l, n) for l in range(cfg["num_hidden_layers"]) for n in ROWS]


def inspect(which):
    import torch
    cfg = config(which)
    t0 = time.time()
    sd = load_sd(which)
    print(f"{which}: {len(sd)} tensors ({time.time() - t0:.0f} s to open)")
    dt = {}
    for k, v in sd.items():
        dt.setdefault(str(v.dtype), []).append(k)
    for d, ks in dt.items():
        print(f"  {d}: {len(ks)} tensors, e.g. {ks[:3]}")
    nonlin = [k for k in sd if not any(f".{n}." in k for n in ROWS)]
    print("  not ternary-candidate:", [(k, tuple(sd[k].shape)) for k in nonlin if "layers.1." not in k and
                                        "layers.2" not in k][:12], "...")
    tot = zeros = 0
    zero_rows = 0
    for l, n in mats(cfg):
        w = sd[f"model.layers.{l}.{PART[n]}.{n}.weight"]
        c, m = ternary(w)
        tot += c.numel()
        zeros += int((c == 0).sum())
        zero_rows += int((m == 0).sum())
        if l == 0:
            print(f"  layer 0 {n}: {tuple(c.shape)}, zero {float((c == 0).float().mean()):.3f}, m {float(m.min()):.3g}"
                  f"..{float(m.max()):.3g}")
    print(f"ALL {len(mats(cfg))} matrices ternary x one scale per row: {tot:,} weights, {zeros / tot:.3f} zero, "
          f"{zero_rows} all-zero rows; 5-trit packed {tot / 5 / 2**20:.0f} MiB")
    emb = sd["model.embed_tokens.weight"]
    head = sd.get("lm_head.weight")
    print(f"  embed {tuple(emb.shape)} {emb.dtype}; lm_head {None if head is None else (tuple(head.shape), head.dtype)}"
          f"; tied {head is None or head.data_ptr() == emb.data_ptr()}")
    acc = 128 * max(cfg["intermediate_size"], cfg["hidden_size"])
    print(f"  engine accumulator: 128 x max K = {acc:,} (limit 2,391,484) -> {'fits' if acc <= 2391484 else 'SPLIT K'}")


def make_exact(torch):
    class Exact(torch.nn.Module):
        def __init__(self, c, m, act):
            super().__init__()
            self.c, self.m, self.act = c.float(), m.float(), act

        def forward(self, x):
            a = x.float()
            if self.act == "fp":
                return (a @ self.c.T) * self.m
            mx = a.abs().max(dim=-1, keepdim=True).values.clamp_(min=1e-5)
            if self.act == "int8":
                sx = mx.reciprocal() * 127
                xq = (a * sx).round().clamp(-128, 127)
                return (xq @ self.c.T) / sx * self.m
            sx = mx.reciprocal() * Q16
            x16 = (a * sx).round().clamp(-Q16, Q16)
            hi = torch.floor((x16 + 128) / 256)
            lo = x16 - 256 * hi
            s = (hi @ self.c.T).double() * 256 + (lo @ self.c.T).double()
            return (s / sx.double() * self.m.double()).float()
    return Exact


def build(which, act="int16", check=True):
    """HF LlamaForCausalLM (3B is model_type llama: HF's own class is the reference), float32, shipped weights.
    Returns (model, tokenizer, check dict). check: greedy token + logits on PROMPT, plain HF vs Exact."""
    import torch
    from transformers import LlamaConfig, LlamaForCausalLM
    from tokenizers import Tokenizer
    cfg = config(which)
    if cfg.get("model_type") != "llama":
        raise SystemExit(f"{which}: model_type {cfg.get('model_type')} not handled yet (MiniCPM scaling: 8B step)")
    sd = load_sd(which)
    conf = LlamaConfig(**cfg)
    conf._attn_implementation = "eager"
    model = LlamaForCausalLM(conf).float().eval()
    with torch.no_grad():
        miss = model.load_state_dict({k: v.float() for k, v in sd.items()}, strict=False)
    if miss.missing_keys or miss.unexpected_keys:
        raise SystemExit(f"state dict mismatch: missing {miss.missing_keys[:5]}, unexpected {miss.unexpected_keys[:5]}")
    tok = Tokenizer.from_file(path(which, "tokenizer.json"))
    ids = torch.tensor([tok.encode(PROMPT, add_special_tokens=False).ids])
    info = {}
    with torch.no_grad():
        ref = model(input_ids=ids).logits[0, -1].double()
    Exact = make_exact(torch)
    for l, n in mats(cfg):
        part = model.model.layers[l].get_submodule(PART[n])
        c, m = ternary(sd[f"model.layers.{l}.{PART[n]}.{n}.weight"])
        setattr(part, n, Exact(c, m, act))
    del sd
    if check:
        with torch.no_grad():
            got = model(input_ids=ids).logits[0, -1].double()
        info = dict(act=act, ref_token=int(ref.argmax()), token=int(got.argmax()),
                    ref_text=tok.decode([int(ref.argmax())]),
                    max_logit_diff=float((got - ref).abs().max()), logit_range=float(ref.max() - ref.min()))
        print(f"  check ({act}): plain HF greedy token {info['ref_token']} {info['ref_text']!r}, exact model "
              f"{info['token']}; max logit difference {info['max_logit_diff']:.4g} (logit range "
              f"{info['logit_range']:.1f})", flush=True)
    return model, tok, info


def minicpm_ref(which, ids):
    """8B (model_type minicpm, remote code NOT run): a literal float32 forward written from modeling_minicpm.py's
    semantics, streaming one layer's bf16 weights at a time: embed * scale_emb; RMSNorm (float32 variance, rsqrt);
    q/k/v; HF-style RoPE (rotate_half) with inv_freq = 1 / (short_factor * base^(2i/d)) and scaling factor
    sqrt(1 + log(max/orig)/log(orig)) = 1 here; GQA; softmax(q k^T / sqrt(d)) causal; residual + out * scale_depth /
    sqrt(L) for attention and MLP; SiLU(gate) * up -> down; final norm; logits = lm_head(h / (hidden / dim_model_base)).
    Independent of the HF-Llama folding in build() (checks it)."""
    import torch
    import math
    cfg = config(which)
    sd = load_sd(which)
    H, L, nh, nkv = cfg["hidden_size"], cfg["num_hidden_layers"], cfg["num_attention_heads"], cfg["num_key_value_heads"]
    d = H // nh
    eps = cfg["rms_norm_eps"]
    rs = cfg["scale_depth"] / math.sqrt(L)
    W = lambda k: sd[k].float()

    def norm(h, w):
        v = h.pow(2).mean(-1, keepdim=True)
        return h * torch.rsqrt(v + eps) * w

    T = len(ids)
    inv = 1.0 / (torch.tensor(cfg["rope_scaling"]["short_factor"], dtype=torch.float32) *
                 cfg.get("rope_theta", 10000.0) ** (torch.arange(0, d, 2, dtype=torch.float32) / d))
    orig = cfg["rope_scaling"]["original_max_position_embeddings"]
    sf = math.sqrt(1 + math.log(cfg["max_position_embeddings"] / orig) / math.log(orig))
    fr = torch.outer(torch.arange(T, dtype=torch.float32), inv)
    emb = torch.cat((fr, fr), -1)
    cos, sin = emb.cos() * sf, emb.sin() * sf
    rot = lambda x: torch.cat((-x[..., d // 2:], x[..., :d // 2]), -1)
    mask = torch.full((T, T), float("-inf")).triu(1)
    with torch.no_grad():
        h = W("model.embed_tokens.weight")[torch.tensor(ids)] * cfg["scale_emb"]
        for l in range(L):
            p = f"model.layers.{l}."
            x = norm(h, W(p + "input_layernorm.weight"))
            q = (x @ W(p + "self_attn.q_proj.weight").T).view(T, nh, d).transpose(0, 1)
            k = (x @ W(p + "self_attn.k_proj.weight").T).view(T, nkv, d).transpose(0, 1)
            v = (x @ W(p + "self_attn.v_proj.weight").T).view(T, nkv, d).transpose(0, 1)
            q, k = q * cos + rot(q) * sin, k * cos + rot(k) * sin
            k, v = k.repeat_interleave(nh // nkv, 0), v.repeat_interleave(nh // nkv, 0)
            a = torch.softmax(q @ k.transpose(1, 2) / math.sqrt(d) + mask, -1) @ v
            h = h + (a.transpose(0, 1).reshape(T, H) @ W(p + "self_attn.o_proj.weight").T) * rs
            x = norm(h, W(p + "post_attention_layernorm.weight"))
            g = torch.nn.functional.silu(x @ W(p + "mlp.gate_proj.weight").T) * (x @ W(p + "mlp.up_proj.weight").T)
            h = h + (g @ W(p + "mlp.down_proj.weight").T) * rs
        h = norm(h, W("model.norm.weight"))
        return (h[-1] / (H / cfg["dim_model_base"])) @ W("lm_head.weight").T


def rotary_tables(which, n):
    """cos, sin (n x head_dim, float32) from Hugging Face's own LlamaRotaryEmbedding with the same config build_minicpm
    uses (LongRoPE, factor 1), for n positions; needs only config.json, not the weights. (21 Nov 2026, for the live
    demo: bitcpm/bc_demo.py checks that the first rows equal params.npz's tables bit for bit.)"""
    import torch
    from transformers import LlamaConfig
    from transformers.models.llama.modeling_llama import LlamaRotaryEmbedding
    cfg = config(which)
    keep = {k: v for k, v in cfg.items() if k not in ("auto_map", "architectures", "scale_emb", "scale_depth",
                                                      "dim_model_base", "mup_denominator", "_name_or_path")}
    keep["model_type"] = "llama"
    keep["rope_scaling"] = dict(cfg["rope_scaling"], factor=cfg["max_position_embeddings"] /
                                cfg["rope_scaling"]["original_max_position_embeddings"])
    keep["head_dim"] = cfg["hidden_size"] // cfg["num_attention_heads"]
    rot = LlamaRotaryEmbedding(config=LlamaConfig(**keep))
    with torch.no_grad():
        ch, sh = rot(torch.zeros(1, 1, dtype=torch.float32), torch.arange(n)[None])
    return ch[0].numpy().copy(), sh[0].numpy().copy()


def build_minicpm(which, act="int16", check=True):
    """8B: HF LlamaForCausalLM with MiniCPM's constants folded in: embedding x scale_emb, lm_head / (hidden /
    dim_model_base), o_proj and down_proj row scales x scale_depth / sqrt(L). Built on the meta device and only the
    real parts materialised (float32 codes ~30 GB + embeddings). Check: same greedy token as minicpm_ref."""
    import torch
    import math
    from transformers import LlamaConfig, LlamaForCausalLM
    from transformers.models.llama.modeling_llama import LlamaRotaryEmbedding
    from tokenizers import Tokenizer
    cfg = config(which)
    keep = {k: v for k, v in cfg.items() if k not in ("auto_map", "architectures", "scale_emb", "scale_depth",
                                                      "dim_model_base", "mup_denominator", "_name_or_path")}
    keep["model_type"] = "llama"
    keep["rope_scaling"] = dict(cfg["rope_scaling"], factor=cfg["max_position_embeddings"] /
                                cfg["rope_scaling"]["original_max_position_embeddings"])
    keep["head_dim"] = cfg["hidden_size"] // cfg["num_attention_heads"]
    conf = LlamaConfig(**keep)
    conf._attn_implementation = "eager"
    with torch.device("meta"):
        model = LlamaForCausalLM(conf).eval()
    rs = cfg["scale_depth"] / math.sqrt(cfg["num_hidden_layers"])
    Exact = make_exact(torch)
    sd = load_sd(which)
    for l, n in mats(cfg):
        part = model.model.layers[l].get_submodule(PART[n])
        c, m = ternary(sd[f"model.layers.{l}.{PART[n]}.{n}.weight"])
        setattr(part, n, Exact(c, m * rs if n in ("o_proj", "down_proj") else m, act))
    model.to_empty(device="cpu")
    with torch.no_grad():
        model.model.embed_tokens.weight.copy_(sd["model.embed_tokens.weight"].float() * cfg["scale_emb"])
        model.lm_head.weight.copy_(sd["lm_head.weight"].float() / (cfg["hidden_size"] / cfg["dim_model_base"]))
        model.model.norm.weight.copy_(sd["model.norm.weight"].float())
        for l in range(cfg["num_hidden_layers"]):
            for nm in ("input_layernorm", "post_attention_layernorm"):
                model.model.layers[l].get_submodule(nm).weight.copy_(sd[f"model.layers.{l}.{nm}.weight"].float())
    model.model.rotary_emb = LlamaRotaryEmbedding(config=conf)          # buffers were created on meta: rebuild
    del sd
    tok = Tokenizer.from_file(path(which, "tokenizer.json"))
    info = {}
    if check:
        ids = tok.encode(PROMPT, add_special_tokens=False).ids
        ref = minicpm_ref(which, ids).double()
        with torch.no_grad():
            got = model(input_ids=torch.tensor([ids])).logits[0, -1].double()
        info = dict(act=act, ref_token=int(ref.argmax()), token=int(got.argmax()),
                    ref_text=tok.decode([int(ref.argmax())]),
                    max_logit_diff=float((got - ref).abs().max()), logit_range=float(ref.max() - ref.min()))
        print(f"  check ({act}): literal MiniCPM reference greedy token {info['ref_token']} {info['ref_text']!r}, "
              f"exact model {info['token']}; max logit difference {info['max_logit_diff']:.4g} (logit range "
              f"{info['logit_range']:.1f})", flush=True)
    return model, tok, info


if __name__ == "__main__":
    if sys.argv[1] == "inspect":
        inspect(sys.argv[2])
    elif sys.argv[1] == "check":
        b = build_minicpm if config(sys.argv[2]).get("model_type") == "minicpm" else build
        for a in (sys.argv[3:] or ("fp", "int16", "int8")):
            b(sys.argv[2], a)
