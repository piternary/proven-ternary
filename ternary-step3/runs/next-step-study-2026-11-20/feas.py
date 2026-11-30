# Feasibility: a 4-bit output layer copy as level 1 of a two-level certificate.
import sys, os, time, numpy as np
ENG = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "engine")
sys.path.insert(0, ENG)
import lm_head as L
t0 = time.time()
Z = np.load(os.path.join(ENG, "out5", "board_out.npz"))
H = Z["hfinal"]
E = L.load_embed()
E64 = E.astype(np.float64)
M = np.abs(E64).max(1)
res = {}
for QW in (7, 15):
    e = M / QW; e[e == 0] = 1
    q = np.rint(E64 / e[:, None])
    d = E64 - e[:, None] * q
    dmax = np.abs(d).max(1) * (1 + 1e-12)
    d2 = np.sqrt((d * d).sum(1)) * (1 + 1e-9)
    q1 = np.abs(q).sum(1)
    res[QW] = (q.astype(np.float32), e, dmax, d2, q1)
    del d
print("quantised", time.time() - t0)
q8 = np.fromfile(os.path.join(L.DATA, "head_w.bin"), np.int8).reshape(L.V, L.K).astype(np.float32)
P = np.load(os.path.join(L.DATA, "head.npz"))
gam = L.gamma(L.K)
for t in range(H.shape[0]):
    h = H[t]; h64 = h.astype(np.float64)
    xq, s, rmax, h1 = L.quant_x(h)
    h2 = np.sqrt((h64 * h64).sum()) * (1 + 1e-9)
    T = E64 @ h64
    true = int(np.argmax(T))
    line = f"pos {t:2d}"
    # int8 level (as now)
    S8 = (q8 @ xq.astype(np.float32)).astype(np.float64)  # float32 not exact; experiment only
    A8, U8, c8 = L.certify(S8, P["e"], P["dmax"], P["q1"], P["M"], s, rmax, h1, L.K)
    line += f" | int8 {len(c8):5d}"
    for QW, (q, e, dmax, d2, q1) in res.items():
        S = (q.astype(np.float64) @ xq.astype(np.float64))
        A = e * s * S
        base = e * rmax * q1 + gam * M * h1
        Uinf = dmax * h1 + base
        Ucs = np.minimum(dmax * h1, d2 * h2) + base
        for name, U in (("inf", Uinf), ("cs", Ucs)):
            LB = (A - U).max(); C1 = np.nonzero(A + U >= LB)[0]
            assert true in C1
            # level 2 within C1 using int8 bounds
            LB2 = (A8[C1] - U8[C1]).max(); C2 = C1[A8[C1] + U8[C1] >= LB2]
            line += f" | int{4 if QW==7 else 5} {name} C1 {len(C1):6d} C2 {len(C2):4d}"
    print(line, flush=True)
print("done", time.time() - t0)
