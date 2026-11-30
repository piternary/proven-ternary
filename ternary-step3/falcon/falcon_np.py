"""Falcon3-7B-Instruct-1.58bit forward pass in numpy, one token at a time, ternary products plugged in from outside.

The Falcon counterpart of engine/bitnet_np.py (same conventions, so the same audit ideas carry over). Written from
Hugging Face transformers 5.21.1: models/llama/modeling_llama.py (LlamaRMSNorm, RoPE, eager attention, LlamaMLP with
SiLU) and integrations/bitnet.py BitLinear (the class quant_method "bitnet" uses by default):
    xq, s = int8 activations, per token: s = 127 / max|x| (clamped at 1e-5), xq = clamp(round_half_even(x * s))
    y = (W @ xq) / (weight_scale * s)              <- weight_scale DIVIDES here (BitNet 2B4T's AutoBitLinear multiplies)
Differences from BitNet b1.58 2B4T: 28 layers, hidden 3072, 12 query / 4 key-value heads of 256, FFN 23040 with SiLU
(gate * up), no attn_sub_norm / ffn_sub_norm, RMSNorm eps 1e-6, RoPE theta 1000042, separate (untied) bf16 lm_head.

Precision (as bitnet_np): float32 values; RMSNorm's mean of squares, attention scores, softmax and weighted sum in
float64; SiLU's sigmoid in float64 (exp of a float64, rounded to float32 once: the same bits on any machine whose exp
is correctly rounded or nearly so, unlike float32 SIMD exp implementations); RoPE tables computed once on the PC.
A product is prod(layer, job, xq) -> integer y. Written 20 Nov 2026 (7B milestone 1)."""
import numpy as np

H, NH, NKV, HD, FF, NL = 3072, 12, 4, 256, 23040, 28
EPS = 1e-6
THETA = 1000042.0
VOCAB = 131080
JOBS = [("qkv", ["q_proj", "k_proj", "v_proj"]), ("o", ["o_proj"]), ("gate_up", ["gate_proj", "up_proj"]),
        ("down", ["down_proj"])]
PART = {"q_proj": "self_attn", "k_proj": "self_attn", "v_proj": "self_attn", "o_proj": "self_attn",
        "gate_proj": "mlp", "up_proj": "mlp", "down_proj": "mlp"}
ROWS = {"q_proj": NH * HD, "k_proj": NKV * HD, "v_proj": NKV * HD, "o_proj": H, "gate_proj": FF, "up_proj": FF,
        "down_proj": H}
COLS = {"q_proj": H, "k_proj": H, "v_proj": H, "o_proj": NH * HD, "gate_proj": H, "up_proj": H, "down_proj": FF}
NORMS = ["input_layernorm", "post_attention_layernorm"]


def rope_tables(maxlen, inv):
    """cos, sin (maxlen x HD, float32) as HF's LlamaRotaryEmbedding (emb = [f, f]); inv = HF's own float32 inv_freq
    (torch's pow differs from numpy's by 1 ulp for some entries, so model.py takes HF's values and checks the tables
    against HF's rotary_emb output)."""
    f = np.arange(maxlen, dtype=np.float32)[:, None] * inv[None, :]
    emb = np.concatenate([f, f], axis=1)
    return np.cos(emb).astype(np.float32), np.sin(emb).astype(np.float32)


def rmsnorm(x, w):
    var = np.mean(np.square(x.astype(np.float64)))
    return (w * (x * np.float32(1.0 / np.sqrt(var + EPS)))).astype(np.float32)


def quant(a):
    """HF BitLinear.activation_quant on one token: (int8 activations, float32 scale). torch evaluates the Python
    number / tensor as tensor.reciprocal() * number (found for BitNet's ActQuant, 17 Nov), so the scale is
    float32(1 / m) * 127, not 127 / m."""
    m = np.float32(max(float(np.abs(a).max()), 1e-5))
    scale = (np.float32(1.0) / m) * np.float32(127.0)
    return np.clip(np.rint(a * scale), -128, 127).astype(np.int8), np.float32(scale)


def silu(x):
    x64 = x.astype(np.float64)
    return (x64 / (1.0 + np.exp(-x64))).astype(np.float32)


def rotate_half(x):
    return np.concatenate([-x[..., HD // 2:], x[..., :HD // 2]], axis=-1)


class Falcon:
    """P: 'norm.{l}.{name}' (float32), 'ws.{l}.{mat}' (float32 weight scales), 'final_norm', 'cos', 'sin'.
    prod(l, job, xq) -> integer y. rec(l, job, xq, y) after every product if given. qhook(t, l, job, a), if given,
    replaces the quantiser (the replay audit forces recorded activations with it)."""

    def __init__(self, P, prod, rec=None, qhook=None):
        self.P, self.prod, self.rec, self.qhook = P, prod, rec, qhook
        self.maxlen = P["cos"].shape[0]
        self.reset()

    def reset(self):
        self.K = np.zeros((NL, NKV, self.maxlen, HD), np.float32)
        self.V = np.zeros((NL, NKV, self.maxlen, HD), np.float32)
        self.t = 0

    def _mat(self, l, job, a):
        xq, s = quant(a) if self.qhook is None else self.qhook(self.t, l, job, a)
        y = self.prod(l, job, xq)
        if self.rec is not None:
            self.rec(l, job, xq, y)
        out, r0 = [], 0
        for m in dict(JOBS)[job]:
            n = ROWS[m]
            out.append(y[r0:r0 + n].astype(np.float32) / (np.float32(self.P[f"ws.{l}.{m}"]) * s))
            r0 += n
        return out

    def step(self, h):
        """h: this token's embedding row (float32, H). Returns the final-normed hidden state (float32, H)."""
        t, P = self.t, self.P
        if t >= self.maxlen:
            raise ValueError("sequence longer than the RoPE tables")
        cos, sin = P["cos"][t], P["sin"][t]
        h = h.astype(np.float32)
        for l in range(NL):
            q, k, v = self._mat(l, "qkv", rmsnorm(h, P[f"norm.{l}.input_layernorm"]))
            q, k, v = q.reshape(NH, HD), k.reshape(NKV, HD), v.reshape(NKV, HD)
            q = (q * cos + rotate_half(q) * sin).astype(np.float32)
            k = (k * cos + rotate_half(k) * sin).astype(np.float32)
            self.K[l, :, t], self.V[l, :, t] = k, v
            Kc = self.K[l, :, :t + 1].astype(np.float64)
            Vc = self.V[l, :, :t + 1].astype(np.float64)
            qg = q.reshape(NKV, NH // NKV, HD).astype(np.float64)
            s = np.matmul(qg, Kc.transpose(0, 2, 1)) * (HD ** -0.5)
            s = np.exp(s - s.max(axis=-1, keepdims=True))
            p = s / s.sum(axis=-1, keepdims=True)
            att = np.matmul(p, Vc).reshape(NH * HD).astype(np.float32)
            (o,) = self._mat(l, "o", att)
            h = (h + o).astype(np.float32)
            g, u = self._mat(l, "gate_up", rmsnorm(h, P[f"norm.{l}.post_attention_layernorm"]))
            m = (silu(g) * u).astype(np.float32)
            (d,) = self._mat(l, "down", m)
            h = (h + d).astype(np.float32)
        self.t += 1
        return rmsnorm(h, P["final_norm"])
