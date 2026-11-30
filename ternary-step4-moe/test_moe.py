#!/usr/bin/env python3
"""Tests for moe.py; each property also has a planted fault that MUST be caught.

    PYTHONPATH=~/.local/lib/ternary-demo python3 test_moe.py
"""
import sys
import torch
import torch.nn as nn
import torch.nn.functional as F
import moe

torch.manual_seed(0)
results = []


def check(name, ok, detail=""):
    results.append(ok)
    print(f"  {'ok  ' if ok else 'FAIL'}  {name}" + (f": {detail}" if detail else ""))


# 1. BitLinear really is ternary weights x 8-bit activations, and the integer path matches
lin = moe.BitLinear(64, 32)
x = torch.randn(5, 64)
wq, ws = moe.BitLinear.quant_weight(lin.weight)
xq, xs = moe.BitLinear.quant_act(x)
check("weights are in {-1, 0, +1}", set(wq.unique().tolist()) <= {-1.0, 0.0, 1.0},
      f"{sorted(set(wq.unique().tolist()))}, {float((wq == 0).float().mean()) * 100:.0f}% zero")
check("activations are 8-bit integers", bool(((xq == xq.round()) & (xq.abs() <= 128)).all()))
y = lin(x)
y_int = (xq.double() @ wq.double().T) * float(ws.detach()) / xs.double()          # int8 x ternary, then scales
check("forward = integer matmul x scales (the hardware's job)",
      torch.allclose(y.double(), y_int, rtol=1e-5, atol=1e-6), f"max diff {float((y.double() - y_int).abs().max()):.1e}")
y.sum().backward()
check("gradient reaches the latent weights (straight-through)", lin.weight.grad is not None and float(lin.weight.grad.abs().sum()) > 0)
# planted: an off-by-one weight in the integer path must break the match
wbad = wq.clone(); wbad[3, 7] = 1 - wbad[3, 7] if wbad[3, 7] != 1 else 0
y_bad = (xq.double() @ wbad.double().T) * float(ws.detach()) / xs.double()
check("planted: one changed weight is detected", not torch.allclose(y.double(), y_bad, rtol=1e-5, atol=1e-6))


# 2. MoE equals a slow per-token reference
def moe_reference(m, x):
    xf = x.reshape(-1, x.shape[-1])
    out = torch.zeros_like(xf)
    for n in range(xf.shape[0]):
        p = m.router(xf[n]).softmax(-1)
        v, i = p.topk(m.k)
        v = v / v.sum()
        for j in range(m.k):
            out[n] += v[j] * m.experts[int(i[j])](xf[n:n + 1])[0]
    return out.view_as(x)


for tern in (False, True):
    m = moe.MoE(32, 48, experts=6, k=2, ternary=tern)
    nn.init.normal_(m.router.weight, std=0.5)
    x = torch.randn(3, 7, 32)
    got, ref = m(x), moe_reference(m, x)
    check(f"MoE (ternary={tern}) = per-token reference", torch.allclose(got, ref, atol=1e-5),
          f"max diff {float((got - ref).abs().max()):.1e}")


class BuggyMoE(moe.MoE):          # planted: tokens sent to the next expert along
    def forward(self, x):
        B, T, D = x.shape
        xf = x.reshape(-1, D)
        probs = self.router(xf).softmax(-1)
        topv, topi = probs.topk(self.k, dim=-1)
        topv = topv / topv.sum(-1, keepdim=True)
        topi = (topi + 1) % self.E
        out = torch.zeros_like(xf)
        for e in range(self.E):
            tok, slot = (topi == e).nonzero(as_tuple=True)
            if tok.numel():
                out.index_add_(0, tok, self.experts[e](xf[tok]) * topv[tok, slot, None])
        return out.view(B, T, D)


b = BuggyMoE(32, 48, experts=6, k=2, ternary=False)
nn.init.normal_(b.router.weight, std=0.5)
x = torch.randn(3, 7, 32)
check("planted: misrouted MoE is detected", not torch.allclose(b(x), moe_reference(b, x), atol=1e-5))

# 3. one expert, k=1 is exactly the dense FFN
m1 = moe.MoE(32, 48, experts=1, k=1, ternary=True)
f = moe.FFN(32, 48, ternary=True)
f.load_state_dict(m1.experts[0].state_dict())
x = torch.randn(2, 5, 32)
check("MoE with 1 expert = dense FFN", torch.allclose(m1(x), f(x), atol=1e-6))

# 4. load-balancing loss: ~1 when balanced, large when collapsed onto one expert
m = moe.MoE(32, 48, experts=8, k=2, ternary=False)
nn.init.normal_(m.router.weight, std=0.02)
m(torch.randn(4, 64, 32))
bal = float(m.aux)
with torch.no_grad():
    m.router.weight.zero_(); m.router.weight[0] = 5.0                   # everything prefers expert 0
m(torch.randn(4, 64, 32).abs())
col = float(m.aux)
check("balance loss ~1 when spread, >3 when collapsed", 0.8 < bal < 1.5 and col > 3, f"{bal:.2f} vs {col:.2f}")

# 5. equal active compute: dense and MoE do the same multiply-adds per token
a = {v: moe.accounting(moe.LM(moe.config(v))) for v in moe.VARIANTS}
cfg = moe.config("moe_fp")
router = cfg["layers"] * cfg["d"] * cfg["experts"]                       # the router's own cost
dm, mm = a["dense_fp"]["active_macs_per_token"], a["moe_fp"]["active_macs_per_token"]
check("equal active compute apart from the router", mm - router == dm == a["moe_tern"]["active_macs_per_token"] - router,
      f"dense {dm:,}, MoE {mm:,} MACs/token (router +{router:,} = {router / dm * 100:.2f}%)")
check("MoE stores more weights than dense", a["moe_fp"]["matrix_params"] > 2 * a["dense_fp"]["matrix_params"],
      f"{a['moe_fp']['matrix_params']:,} vs {a['dense_fp']['matrix_params']:,}")
check("ternary MoE is smaller on disk than full-precision dense",
      a["moe_tern"]["matrix_MB"] < a["dense_fp"]["matrix_MB"],
      f"{a['moe_tern']['matrix_MB']:.2f} MB vs {a['dense_fp']['matrix_MB']:.2f} MB")

n_bad = results.count(False)
print("ALL TESTS PASS" if not n_bad else f"{n_bad} TESTS FAILED")
sys.exit(1 if n_bad else 0)
