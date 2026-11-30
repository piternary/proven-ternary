#!/usr/bin/env python3
"""bc_host.c's quant16 (NEON on the board, plain C on the PC) against bc_np.quant16 + split16, bit for bit, on random
vectors with many exact .5 ties and values at the clamp. (21 Nov 2026)   python3 test_quant16.py [path/to/bchost.so]"""
import ctypes, os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import bc_np as F
import bc_hostlib as Hs
lib = ctypes.CDLL(sys.argv[1]) if len(sys.argv) > 1 else Hs.build_lib(HERE)
lib.quant16_test.restype = ctypes.c_float
lib.quant16_test.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p]
rng = np.random.default_rng(7)
bad = 0
for t in range(400):
    n = 16384 if t % 4 == 0 else 4096
    a = (rng.standard_normal(n) * rng.uniform(1e-4, 100)).astype(np.float32)
    if t % 3 == 0:                      # exact ties: values whose a * sx lands on k + 0.5
        m = np.float32(np.abs(a).max())
        sx = (np.float32(1) / m) * np.float32(F.Q16)
        k = rng.integers(-32000, 32000, n // 4)
        a[: n // 4] = ((k + 0.5) / sx).astype(np.float32)
        a[0] = m                         # keep the max (so sx is the same)
    if t == 5:
        a[:] = 0
    x16, hi, lo = np.zeros(n, np.int16), np.zeros(n, np.int8), np.zeros(n, np.int8)
    sx_c = lib.quant16_test(a.ctypes.data, n, x16.ctypes.data, hi.ctypes.data, lo.ctypes.data)
    rx, rs = F.quant16(a)
    rh, rl = F.split16(rx)
    ok = np.float32(sx_c) == rs and np.array_equal(x16, rx) and np.array_equal(hi, rh) and np.array_equal(lo, rl)
    bad += not ok
print(f"quant16 C vs bc_np: {400 - bad}/400 vectors bit-identical")
# negative control: a deliberately wrong reference (round half away from zero) must differ on the tie vectors
a = np.array([0.5, 1.5, -2.5, 32639.0] * 1024, np.float32)
x16 = np.zeros(4096, np.int16); hi = np.zeros(4096, np.int8); lo = np.zeros(4096, np.int8)
lib.quant16_test(a.ctypes.data, 4096, x16.ctypes.data, hi.ctypes.data, lo.ctypes.data)
wrong = np.clip(np.sign(a) * np.floor(np.abs(a) + 0.5), -F.Q16, F.Q16).astype(np.int16)
print(f"NEGATIVE CONTROL (half-away-from-zero reference): differs: {not np.array_equal(x16, wrong)}")
print("QUANT16 TEST:", "PASS" if bad == 0 and not np.array_equal(x16, wrong) else "FAIL")

# SiLU(gate) * up: C (NEON on the board) vs bc_np's deq + silu, on gate_up records with random hi/lo results
lib.silu_test.argtypes = [ctypes.c_void_p] * 3 + [ctypes.c_double, ctypes.c_void_p]
bad = 0
for t in range(40):
    yg = np.concatenate([rng.integers(-130000, 130000, 2 * F.FF), rng.integers(-1000000, 1000000, 2 * F.FF)]).astype(np.int32)
    if t % 2:
        yg[:2 * F.FF] = rng.integers(-3000, 3000, 2 * F.FF)        # small hi: values near 0 (SiLU's curved part)
    mg, mu = (rng.uniform(0.03, 0.3, F.FF).astype(np.float32) for _ in range(2))
    sx = np.float32(rng.uniform(10, 5e4))
    out = np.zeros(F.FF, np.float32)
    lib.silu_test(yg.ctypes.data, mg.ctypes.data, mu.ctypes.data, float(np.float64(1.0) / np.float64(sx)), out.ctypes.data)
    S = 256 * yg[:2 * F.FF].astype(np.int64) + yg[2 * F.FF:]
    y = F.deq(S, sx, np.concatenate([mg, mu]))
    ref = (F.silu(y[:F.FF]) * y[F.FF:]).astype(np.float32)
    bad += not np.array_equal(out, ref)
print(f"SiLU C vs bc_np: {40 - bad}/40 vectors bit-identical")
print("SILU TEST:", "PASS" if bad == 0 else "FAIL")
