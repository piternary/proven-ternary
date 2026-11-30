#!/usr/bin/env python3
"""Check bitnet_demo.py's numpy emulation against PyTorch running Hugging Face's own BitNet code.

    PYTHONPATH=~/.local/lib/ternary-demo python3 demo/crosscheck_torch.py [N_RANDOM_TOKENS]

(run from ternary-step3/). The torch lines below are copied from Hugging Face transformers
(models/bitnet/modeling_bitnet.py BitNetRMSNorm.forward; integrations/bitnet.py
BitLinear.activation_quant, ActQuant.forward, AutoBitLinear.forward in "offline" mode).
For each token it compares:
  1. the 8-bit activations (integers) - must be IDENTICAL to bitnet_demo's;
  2. q_proj rows 0-63 as Hugging Face computes them (bf16 matmul of dequantised activations,
     times weight_scale) vs the exact integer result (what the chip computes) times the scales.
     These differ only by Hugging Face's bf16 rounding: reported, not required to be 0.
"""
import os, random, sys
import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bitnet_demo as bd


def hf_rmsnorm(hidden_states, weight, eps):                  # BitNetRMSNorm.forward
    input_dtype = hidden_states.dtype
    hidden_states = hidden_states.to(torch.float32)
    variance = hidden_states.pow(2).mean(-1, keepdim=True)
    hidden_states = hidden_states * torch.rsqrt(variance + eps)
    return weight * hidden_states.to(input_dtype)


def hf_activation_quant(input, num_bits=8):                  # BitLinear.activation_quant
    Qn = -(2 ** (num_bits - 1))
    Qp = 2 ** (num_bits - 1) - 1
    scale = Qp / input.abs().max(dim=-1, keepdim=True).values.clamp(min=1e-5)
    result = (input * scale).round().clamp(Qn, Qp)
    return result.to(torch.int8), scale


def hf_actquant(activation):                                 # ActQuant.forward (used by AutoBitLinear)
    dtype = activation.dtype
    activation = activation.float()
    scale = 127 / activation.abs().max(dim=-1, keepdim=True).values.clamp_(min=1e-5)
    activation = (activation * scale).round().clamp(-128, 127) / scale
    return activation.to(dtype)


def bf16(b):
    return torch.frombuffer(bytearray(b), dtype=torch.bfloat16).clone()


def main():
    os.chdir(bd.HERE)
    n_rand = int(sys.argv[1]) if len(sys.argv) > 1 else 300
    st = bd.Safetensors()
    import json
    eps = json.loads(bd.cached("config.json", lambda: bd.http("config.json")))["rms_norm_eps"]
    g = bf16(st.raw("model.layers.0.input_layernorm.weight"))
    Wfull = bd.unpack_qproj(st.raw("model.layers.0.self_attn.q_proj.weight"))
    W64 = torch.tensor(Wfull[:64], dtype=torch.bfloat16)                 # rows 0-63, all 2560 inputs
    wscale = bf16(st.raw("model.layers.0.self_attn.q_proj.weight_scale"))
    toks = [r["id"] for r in json.load(open(os.path.join(bd.OUT, "ternary_sentence.json")))["tokens"]]
    rnd = random.Random(2026)
    toks += [rnd.randrange(128256) for _ in range(n_rand)]
    same_int = same_scale = 0
    rel = []
    for i, t in enumerate(toks):
        h = bf16(st.raw("model.embed_tokens.weight", row=t))
        a = hf_rmsnorm(h, g, eps)
        q_int, sc = hf_activation_quant(a.float())
        xq, scale, _ = bd.layer0_qproj_input(st, t, eps)
        same_int += np.array_equal(q_int.numpy().astype(np.int64), xq)
        same_scale += float(sc) == scale
        y_hf = (F.linear(hf_actquant(a), W64) * wscale).float().numpy()   # AutoBitLinear, offline mode
        y_exact = (Wfull[:64].astype(np.int64) @ xq) * float(wscale) / scale
        rel.append(np.abs(y_hf - y_exact).max() / max(np.abs(y_exact).max(), 1e-9))
        if (i + 1) % 50 == 0:
            print(f"  {i + 1}/{len(toks)} tokens", flush=True)
    n = len(toks)
    print(f"8-bit activations identical to Hugging Face/PyTorch: {same_int}/{n} tokens "
          f"({n * 2560} values); scales identical: {same_scale}/{n}")
    print(f"q_proj rows 0-63: Hugging Face bf16 result vs exact integer result x scales: "
          f"max relative difference {max(rel):.2e}, median {np.median(rel):.2e} (bf16 rounding in HF's matmul)")
    ok = same_int == n and same_scale == n
    print("CROSSCHECK: " + ("PASS" if ok else "FAIL"))
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
