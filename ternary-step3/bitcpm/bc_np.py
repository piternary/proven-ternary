"""BitCPM-CANN-8B forward pass in numpy, one token at a time, ternary products plugged in from outside.

The BitCPM counterpart of falcon/falcon_np.py. Written from bitcpm/model.py's build_minicpm (HF Llama with MiniCPM's
constants folded in, checked against a literal MiniCPM forward) and its Exact module, int16 mode:
    sx = float32(1 / max|x|) * 32639 (max clamped at 1e-5), x16 = clamp(round_half_even(x * sx), +-32639)
    S = W_codes @ x16 (exact integer; on the engines as hi/lo bytes: x16 = 256 hi + lo, S = 256 (W@hi) + (W@lo))
    y = float32((float64(S) * (1 / float64(sx))) * float64(m_r))  m_r = the row's ternary scale (x scale_depth/sqrt(L)
                                                                 = 1.4/sqrt(32) for o_proj and down_proj, folded in)
Model: 32 layers, hidden 4096, 32 query / 2 key-value heads of 128, FFN 16384 with SiLU (gate * up), RMSNorm eps 1e-6,
LongRoPE tables (factor 1 here: plain RoPE with per-frequency short factors; HF's own tables are used), embedding row
x 12, untied bf16 lm_head. The PC model's logits are (lm_head / 16) @ h; dividing by 16 is exact in float32, so the
argmax over lm_head @ h is the same token: the output layer here uses lm_head as stored.

Precision: float32 values; float64 where noted. Every float64 sum has a FIXED order, written out so falcon-style C
(bitcpm/bc_host.c) reproduces it bit for bit: RMSNorm's sum of squares in 8 lanes (lane i % 8, combined
((l0+l1)+(l2+l3))+((l4+l5)+(l6+l7))); attention scores the same over the head dimension; softmax sum and weighted sum
sequential over positions (cumsum). SiLU's sigmoid in float64 with exp_det (a fixed exp, v2). A product is prod(layer, job, x16) -> integer S.
Written 21 Nov 2026."""
import numpy as np

H, NH, NKV, HD, FF, NL = 4096, 32, 2, 128, 16384, 32
EPS = 1e-6
VOCAB = 73448
Q16 = 127 * 257                      # 32639: x16 = 256 hi + lo with hi in [-127, 127], lo in [-128, 127]
SCALE_EMB = 12.0
ATT = 128 ** -0.5                    # python float64, same literal in the C code
JOBS = [("qkv", ["q_proj", "k_proj", "v_proj"]), ("o", ["o_proj"]), ("gate_up", ["gate_proj", "up_proj"]),
        ("down", ["down_proj"])]
PART = {"q_proj": "self_attn", "k_proj": "self_attn", "v_proj": "self_attn", "o_proj": "self_attn",
        "gate_proj": "mlp", "up_proj": "mlp", "down_proj": "mlp"}
ROWS = {"q_proj": NH * HD, "k_proj": NKV * HD, "v_proj": NKV * HD, "o_proj": H, "gate_proj": FF, "up_proj": FF,
        "down_proj": H}
COLS = {"q_proj": H, "k_proj": H, "v_proj": H, "o_proj": NH * HD, "gate_proj": H, "up_proj": H, "down_proj": FF}
NORMS = ["input_layernorm", "post_attention_layernorm"]
RJ = {job: sum(ROWS[m] for m in mats) for job, mats in JOBS}          # rows per job: 4608, 4096, 32768, 4096
MOFF, _o = {}, 0                                                     # job offsets in a layer's row-scale vector
for _j, _ in JOBS:
    MOFF[_j], _o = _o, _o + RJ[_j]
MS = _o                                                              # 45568 row scales per layer


def lanes8(x64):
    """float64 sum in 8 fixed lanes (element i in lane i % 8, each lane sequential), combined pairwise."""
    a = x64.reshape(x64.shape[:-1] + (-1, 8))
    s = np.cumsum(a, axis=-2)[..., -1, :]
    return ((s[..., 0] + s[..., 1]) + (s[..., 2] + s[..., 3])) + ((s[..., 4] + s[..., 5]) + (s[..., 6] + s[..., 7]))


def rmsnorm(x, w):
    x64 = x.astype(np.float64)
    var = lanes8(x64 * x64) / x.shape[-1]
    return (w * (x * np.float32(1.0 / np.sqrt(var + EPS)))).astype(np.float32)


def quant16(a):
    """Exact.forward's int16 quantiser on one token: (x16 int16, sx float32). torch: mx.reciprocal() * Q16."""
    m = np.float32(max(float(np.abs(a).max()), 1e-5))
    sx = (np.float32(1.0) / m) * np.float32(Q16)
    return np.clip(np.rint(a * sx), -Q16, Q16).astype(np.int16), np.float32(sx)


def split16(x16):
    """x16 = 256 hi + lo: hi = floor((x16 + 128) / 256) in [-127, 127], lo in [-128, 127] (both int8)."""
    hi = (x16.astype(np.int32) + 128) >> 8
    return hi.astype(np.int8), (x16.astype(np.int32) - 256 * hi).astype(np.int8)


def deq(S, sx, m):
    """float32((S * (1 / sx)) * m) in float64. (The PC model divides, S / sx * m; one reciprocal per vector instead of a
    division per row changes the float64 value by ~1e-16 relative, far below float32's 6e-8: v2, 21 Nov 2026, for the
    ARM's speed. bc_prep.py's replay against the PC model checks the effect.)"""
    inv = np.float64(1.0) / np.float64(sx)
    return ((S.astype(np.float64) * inv) * m.astype(np.float64)).astype(np.float32)


LOG2E, LN2_HI, LN2_LO = 1.4426950408889634, 6.93147180369123816490e-01, 1.90821492927058770002e-10
EXP_C = [1.0 / __import__("math").factorial(i) for i in range(12)]          # Taylor coefficients 1/i!, i = 0..11


def exp_det(x):
    """A fixed float64 exp, the same operations in bc_host.c (v2, 21 Nov 2026: library exp was 2/3 of the SiLU time on
    the ARM and cannot be vectorised): x clamped to [-700, 700]; k = rint(x log2 e); r = (x - k ln2_hi) - k ln2_lo
    (Cody-Waite); p = Horner sum of r^i / i!, i <= 11 (|r| <= 0.35: truncation < 4e-15 relative); exp = p * 2^k (exact:
    the result is a normal number)."""
    x = np.clip(x, -700.0, 700.0)
    k = np.rint(x * LOG2E)
    r = (x - k * LN2_HI) - k * LN2_LO
    p = np.full_like(r, EXP_C[11])
    for c in EXP_C[10::-1]:
        p = p * r + c
    return np.ldexp(p, k.astype(np.int32))


def silu(x):
    x64 = x.astype(np.float64)
    return (x64 / (1.0 + exp_det(-x64))).astype(np.float32)


def rotate_half(x):
    return np.concatenate([-x[..., HD // 2:], x[..., :HD // 2]], axis=-1)


def attend(q, Kc, Vc):
    """q (NH, HD) float32; Kc, Vc (NKV, T, HD) float32 -> (NH*HD) float32, in bc_host.c's order."""
    T = Kc.shape[1]
    g = np.arange(NH) // (NH // NKV)
    prod = q.astype(np.float64)[:, None, :] * Kc.astype(np.float64)[g]          # (NH, T, HD), each product rounded
    scr = lanes8(prod) * ATT                                                     # (NH, T)
    e = np.exp(scr - scr.max(axis=-1, keepdims=True))
    tot = np.cumsum(e, axis=-1)[:, -1:]
    p = e / tot
    acc = np.cumsum(p[:, :, None] * Vc.astype(np.float64)[g], axis=1)[:, T - 1]   # (NH, HD)
    return acc.reshape(NH * HD).astype(np.float32)


class BitCPM:
    """P: 'norm.{l}.{name}' (float32), 'm.{l}' (float32, MS row scales: qkv, o, gate_up, down rows), 'final_norm',
    'cos', 'sin'. prod(l, job, x16) -> integer S (RJ[job]). rec(l, job, x16, S) after every product if given.
    qhook(t, l, job, a), if given, replaces the quantiser (the replay audit forces recorded activations with it)."""

    def __init__(self, P, prod, rec=None, qhook=None):
        self.P, self.prod, self.rec, self.qhook = P, prod, rec, qhook
        self.maxlen = P["cos"].shape[0]
        self.reset()

    def reset(self):
        self.K = np.zeros((NL, NKV, self.maxlen, HD), np.float32)
        self.V = np.zeros((NL, NKV, self.maxlen, HD), np.float32)
        self.t = 0

    def _mat(self, l, job, a):
        x16, sx = quant16(a) if self.qhook is None else self.qhook(self.t, l, job, a)
        S = self.prod(l, job, x16)
        if self.rec is not None:
            self.rec(l, job, x16, S)
        y = deq(S, sx, self.P[f"m.{l}"][MOFF[job]:MOFF[job] + RJ[job]])
        out, r0 = [], 0
        for m in dict(JOBS)[job]:
            out.append(y[r0:r0 + ROWS[m]])
            r0 += ROWS[m]
        return out

    def step(self, e):
        """e: this token's embedding row (float32, H, as stored). Returns the final-normed hidden state (float32, H)."""
        t, P = self.t, self.P
        if t >= self.maxlen:
            raise ValueError("sequence longer than the RoPE tables")
        cos, sin = P["cos"][t], P["sin"][t]
        h = (e.astype(np.float32) * np.float32(SCALE_EMB)).astype(np.float32)
        for l in range(NL):
            q, k, v = self._mat(l, "qkv", rmsnorm(h, P[f"norm.{l}.input_layernorm"]))
            q, k, v = q.reshape(NH, HD), k.reshape(NKV, HD), v.reshape(NKV, HD)
            q = (q * cos + rotate_half(q) * sin).astype(np.float32)
            k = (k * cos + rotate_half(k) * sin).astype(np.float32)
            self.K[l, :, t], self.V[l, :, t] = k, v
            att = attend(q, self.K[l, :, :t + 1], self.V[l, :, :t + 1])
            (o,) = self._mat(l, "o", att)
            h = (h + o).astype(np.float32)
            g, u = self._mat(l, "gate_up", rmsnorm(h, P[f"norm.{l}.post_attention_layernorm"]))
            m = (silu(g) * u).astype(np.float32)
            (d,) = self._mat(l, "down", m)
            h = (h + d).astype(np.float32)
        self.t += 1
        return rmsnorm(h, P["final_norm"])
