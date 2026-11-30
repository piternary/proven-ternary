"""BitNet b1.58 2B4T forward pass in numpy, one token at a time, with the ternary products plugged in from outside.

Shared by the PC (products by numpy, to make the reference and to audit the board) and the KV260 (products by the
engines). Everything that is not a ternary product (embedding row, RMSNorm, 8-bit activation quantiser, RoPE,
grouped-query attention with a KV cache, ReLU^2, residuals, final norm) is here, written from Hugging Face
transformers 5.21.1's modeling_bitnet.py / integrations/bitnet.py and checked against it on the PC
(engine/eng_model.py prepare: HF's own model in float32 with exact products must give the same tokens and
logits within float rounding). numpy only; runs on numpy 1.21 (the board) and 2.x (the PC).

Precision: float32 like HF's float32 run, with the reductions that decide an int8 activation (RMSNorm's mean of
squares, attention scores, softmax, weighted sum) in float64, and the RoPE tables computed once on the PC and
shipped, so the PC and the board round the same way as far as possible. Whether they do is measured, not assumed. They cannot be bit-identical in general: an activation that lands on a
rounding boundary (x.5) rounds either way with the last bit of float rounding, one int8 step moves a product by ~0.1%,
and that flips more activations downstream (Hugging Face's own bf16 and float32 runs differ by ~7% in the logits for
the same reason). So the audit replays a run with its recorded int8 activations forced, and requires every recorded
activation to be the one this code computes, or this code's value to lie within 0.01 of a rounding boundary.

A product is prod(layer, job, xq) -> integer y, job in JOBS; xq is int8 (HF's ActQuant: scale = 127 / max|x|,
round half to even, clamp to [-128, 127]); the layer then uses y / scale * weight_scale per matrix.
Written 19 Nov 2026 (engine milestone 5)."""
import numpy as np

H, NH, NKV, HD, FF, NL = 2560, 20, 5, 128, 6912, 30
EPS = 1e-5
JOBS = [("qkv", ["q_proj", "k_proj", "v_proj"]), ("o", ["o_proj"]), ("gate_up", ["gate_proj", "up_proj"]),
        ("down", ["down_proj"])]
PART = {"q_proj": "self_attn", "k_proj": "self_attn", "v_proj": "self_attn", "o_proj": "self_attn",
        "gate_proj": "mlp", "up_proj": "mlp", "down_proj": "mlp"}
ROWS = {"q_proj": NH * HD, "k_proj": NKV * HD, "v_proj": NKV * HD, "o_proj": H, "gate_proj": FF, "up_proj": FF,
        "down_proj": H}
NORMS = ["input_layernorm", "post_attention_layernorm", "self_attn.attn_sub_norm", "mlp.ffn_sub_norm"]


def rope_tables(maxlen, theta=500000.0):
    """cos, sin (maxlen x HD, float32) as HF's BitNetRotaryEmbedding makes them (float32 inv_freq, emb = [f, f])."""
    inv = (1.0 / (np.float32(theta) ** (np.arange(0, HD, 2, dtype=np.float32) / np.float32(HD)))).astype(np.float32)
    f = np.arange(maxlen, dtype=np.float32)[:, None] * inv[None, :]
    emb = np.concatenate([f, f], axis=1)
    return np.cos(emb).astype(np.float32), np.sin(emb).astype(np.float32)


def rmsnorm(x, w):
    var = np.mean(np.square(x.astype(np.float64)))
    return (w * (x * np.float32(1.0 / np.sqrt(var + EPS)))).astype(np.float32)


def quant(a):
    """HF's ActQuant on one token: (int8 activations, float32 scale)."""
    m = np.float32(max(float(np.abs(a).max()), 1e-5))
    scale = np.float32(127.0) / m
    return np.clip(np.rint(a * scale), -128, 127).astype(np.int8), scale


def rotate_half(x):
    return np.concatenate([-x[..., HD // 2:], x[..., :HD // 2]], axis=-1)


class BitNet:
    """P: dict with 'norm.{l}.{name}' (float32), 'ws.{l}.{mat}' (float32 weight scales), 'final_norm', 'cos', 'sin'.
    prod(l, job, xq) -> integer y. rec(l, job, xq, y) is called after every product if given. qhook(t, l, job, a), if
    given, replaces the quantiser (used by the PC's replay audit to force recorded activations)."""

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
            out.append((y[r0:r0 + n].astype(np.float32) / s) * np.float32(self.P[f"ws.{l}.{m}"]))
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
            Kc = self.K[l, :, :t + 1].astype(np.float64)                  # (NKV, T, HD)
            Vc = self.V[l, :, :t + 1].astype(np.float64)
            qg = q.reshape(NKV, NH // NKV, HD).astype(np.float64)        # query head i uses kv head i // 4 (repeat_kv)
            s = np.matmul(qg, Kc.transpose(0, 2, 1)) * (HD ** -0.5)       # (NKV, 4, T)
            s = np.exp(s - s.max(axis=-1, keepdims=True))
            p = s / s.sum(axis=-1, keepdims=True)
            att = np.matmul(p, Vc).reshape(NH * HD).astype(np.float32)
            (o,) = self._mat(l, "o", rmsnorm(att, P[f"norm.{l}.self_attn.attn_sub_norm"]))
            h = (h + o).astype(np.float32)
            g, u = self._mat(l, "gate_up", rmsnorm(h, P[f"norm.{l}.post_attention_layernorm"]))
            m = (np.square(np.maximum(g, np.float32(0))) * u).astype(np.float32)
            (d,) = self._mat(l, "down", rmsnorm(m, P[f"norm.{l}.mlp.ffn_sub_norm"]))
            h = (h + d).astype(np.float32)
        self.t += 1
        return rmsnorm(h, P["final_norm"])
