#!/usr/bin/env python3
"""The output layer (lm_head) as int8 weights x int16 activations, with a CERTIFIED argmax.

BitNet b1.58 2B4T's output layer is the tied bf16 embedding E (128256 x 2560, 657 MB). Reading it on the ARM takes
~112 ms per generated token. Here the FPGA reads an int8 copy instead (328 MB) and computes EXACT integer sums
    S_r = sum_j q[r, j] * xq[j]          q = rint(E / e_r) (int8, per-row scale e_r = max|E_r| / 127)
                                         xq = rint(h / s)  (int16, s = max|h| / 32767)
and the ARM turns them into approximate logits A_r = e_r * s * S_r with a rigorous error bound:
    T_r = E_r . h  (real-valued)  =  e_r s S_r  +  sum_j d_rj h_j  +  e_r sum_j q_rj r_j      (d = E - e q, r = h - s xq)
    |T_r - A_r| <= B_r = dmax_r * ||h||_1 + e_r * rmax * ||q_r||_1
and F_r, the float32 dot product the board's C code computes, obeys |F_r - T_r| <= phi_r = gamma_n * max|E_r| * ||h||_1
(gamma_n = n u / (1 - n u), u = 2^-24, n = 2560: the standard bound for any summation order). With U_r = B_r + phi_r
(+ a tiny margin for the float64 arithmetic of this check itself) and LB = max_r (A_r - U_r), every row with
A_r + U_r < LB is beaten by row argmax(A - U) for certain, so the first argmax of F over ALL rows lies in the candidate
set C = {r : A_r + U_r >= LB}. The ARM computes F exactly as before for the rows in C only (median ~23 rows, at most
~150 on the demo text) and takes the first argmax: the token is IDENTICAL to the full float32 computation's, by proof,
not by luck.

    python3 engine/lm_head.py selftest     the certificate on random cases (must always give the full argmax) and a
                                           negative control (bound shrunk 20x: must give a WRONG token somewhere)
    python3 engine/lm_head.py prepare      engine/data/model/embed.bf16 -> head_w.bin (int8 rows, 328 MB) + head.npz
                                           (per-row e, dmax, q1, M; engine row split); adds their SHA-256 to meta.json
    python3 engine/lm_head.py check        the certificate on the 29 real hidden states of the last board run
                                           (engine/out4/board_out.npz): candidates per token, token == full argmax
Shared by the PC (prepare, audit) and the board (numpy 1.21). Written 19 Nov 2026 (engine milestone 6)."""
import math, os
import numpy as np

QW = 127                     # int8 weights in [-127, 127]
QX = 32767                   # int16 activations in [-32767, 32767]
U32 = 2.0 ** -24
U64 = 2.0 ** -53


def gamma(n):
    return n * U32 / (1 - n * U32)


def quant_rows(E):
    """E: float32 (V, K). Returns q (int8), e (float64 per-row scale), dmax (float64 per-row bound on |E - e q|),
    q1 (int64 per-row sum |q|), M (float64 per-row max |E|)."""
    E64 = E.astype(np.float64)
    M = np.abs(E64).max(1)
    e = M / QW
    e[e == 0] = 1.0                                       # an all-zero row: q = 0, residual 0
    q = np.rint(E64 / e[:, None])
    assert np.abs(q).max() <= QW
    # float64 residual + a margin for its own rounding (|E| and |e q| are both <= M, so <= 4 ulp of M)
    dmax = np.abs(E64 - e[:, None] * q).max(1) + 4 * U64 * M
    return q.astype(np.int8), e, dmax, np.abs(q).sum(1).astype(np.int64), M


def quant_x(h):
    """h: float32 (K). Returns xq (int16), s (float64), rmax (float64 bound on |h - s xq|), h1 (float64 bound on ||h||_1)."""
    h64 = h.astype(np.float64)
    mx = np.abs(h64).max()
    s = mx / QX if mx > 0 else 1.0
    xq = np.rint(h64 / s)
    assert np.abs(xq).max() <= QX
    rmax = np.abs(h64 - s * xq).max() + 4 * U64 * mx
    h1 = math.fsum(np.abs(h64).tolist()) * (1 + 4 * U64)        # exactly rounded: identical on every machine
    return xq.astype(np.int16), s, rmax, h1


def certify(S, e, dmax, q1, M, s, rmax, h1, n, shrink=1.0):
    """S: exact int64 sums (V,). Returns (A, U, cand): approximate logits, error bound, candidate rows (sorted).
    shrink > 1 divides the bound (negative control only: the guarantee is then void)."""
    A = e * s * S.astype(np.float64)
    U = dmax * h1 + e * rmax * q1.astype(np.float64) + gamma(n) * M * h1
    U = U * (1 + 1e-12) + 8 * U64 * np.abs(A) + 1e-300     # this check's own float64 rounding
    U = U / shrink
    LB = (A - U).max()
    cand = np.nonzero(A + U >= LB)[0]
    return A, U, cand


def f32_logits(E_rows, h):
    """Float32 dot products, sequential sum (one valid float32 evaluation order: the bound covers every order)."""
    acc = np.zeros(E_rows.shape[0], np.float32)
    for j in range(E_rows.shape[1]):
        acc = acc + E_rows[:, j] * h[j]
    return acc


def pick(E, h, S, Q):
    """Token chosen by the certified method (Q = quant_rows(E) without q)."""
    _, e, dmax, q1, M = Q
    xq, s, rmax, h1 = quant_x(h)
    A, U, cand = certify(S, e, dmax, q1, M, s, rmax, h1, len(h))
    F = f32_logits(E[cand], h)
    return int(cand[int(np.argmax(F))]), cand


def selftest(trials=400, seed=3):
    """Random small output layers with deliberately coarse weights (few distinct values per row -> int8 exactness is
    not the reason it works) and near-tied rows. The certified pick must equal the first argmax of the full float32
    logits every time; with the bound shrunk 20x the same procedure must pick a wrong token at least once."""
    rng = np.random.default_rng(seed)
    bad, wrong_shrunk, sizes = 0, 0, []
    for t in range(trials):
        V, K = int(rng.integers(50, 400)), int(rng.integers(16, 300))
        E = (rng.standard_normal((V, K)) * rng.uniform(0.01, 0.2, (V, 1))).astype(np.float32)
        # near-ties: copy the top row with small perturbations
        h = (rng.standard_normal(K) * rng.uniform(0.05, 2)).astype(np.float32)
        if K > 4:
            h[rng.integers(0, K)] *= 20                      # an activation outlier, like the real model's
        top = int(np.argmax(E.astype(np.float64) @ h))
        for k in range(int(rng.integers(0, 6))):
            r = int(rng.integers(0, V))
            E[r] = E[top] + (rng.standard_normal(K) * 10 ** rng.uniform(-6, -2)).astype(np.float32)
        q, e, dmax, q1, M = quant_rows(E)
        xq, s, rmax, h1 = quant_x(h)
        S = q.astype(np.int64) @ xq.astype(np.int64)
        F_all = f32_logits(E, h)
        want = int(np.argmax(F_all))
        got, cand = pick(E, h, S, (q, e, dmax, q1, M))
        sizes.append(len(cand))
        bad += got != want
        # negative control: shrink the bound, keep the rest identical
        A, U, c2 = certify(S, e, dmax, q1, M, s, rmax, h1, K, shrink=20.0)
        g2 = int(c2[int(np.argmax(f32_logits(E[c2], h)))])
        wrong_shrunk += g2 != want
    return bad, wrong_shrunk, sizes


V, K, NENG = 128256, 2560, 4
DATA = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "engine", "data", "model")


def load_embed():
    raw = np.fromfile(os.path.join(DATA, "embed.bf16"), np.uint16).reshape(V, K)
    return (raw.astype(np.uint32) << 16).view(np.float32)


def split_rows(n=V, k=NENG):
    """Equal row slices, each a multiple of 8 rows (8 rows x 2560 bytes = 5 x 4 KB, so every slice starts 4 KB aligned)."""
    base = (n // k) // 8 * 8
    rows = [base] * k
    rows[-1] = n - base * (k - 1)
    return rows


def prepare():
    import hashlib, json, time
    t0 = time.time()
    E = load_embed()
    out = open(os.path.join(DATA, "head_w.bin.part"), "wb")
    parts = []
    for a in range(0, V, 16384):
        q, e, dmax, q1, M = quant_rows(E[a:a + 16384])
        out.write(q.tobytes())
        parts.append((e, dmax, q1, M))
    out.close()
    os.replace(os.path.join(DATA, "head_w.bin.part"), os.path.join(DATA, "head_w.bin"))
    e, dmax, q1, M = (np.concatenate([p[i] for p in parts]) for i in range(4))
    np.savez(os.path.join(DATA, "head.npz"), e=e, dmax=dmax, q1=q1, M=M, rows=np.array(split_rows()))
    sha = {f: hashlib.sha256(open(os.path.join(DATA, f), "rb").read()).hexdigest() for f in ("head_w.bin", "head.npz")}
    mp = os.path.join(DATA, "meta.json")
    meta = json.load(open(mp))
    meta.update(head_w_sha256=sha["head_w.bin"], head_npz_sha256=sha["head.npz"], head_rows=split_rows())
    json.dump(meta, open(mp, "w"), indent=1)
    rel = np.abs(dmax / np.where(M > 0, M, 1))
    print(f"  head_w.bin: {V} x {K} int8 ({V * K / 1e6:.0f} MB), SHA-256 {sha['head_w.bin'][:16]}...; rows per engine "
          f"{split_rows()}; per-row residual <= {rel.max():.5f} of the row's max (int8 step / 2 = {0.5 / QW:.5f}); "
          f"{time.time() - t0:.0f} s")


def check_real():
    """The certificate on the last board run's 29 hidden states, with the int8 sums computed here exactly."""
    Z = np.load(os.path.join(os.path.dirname(DATA), "..", "out4", "board_out.npz"))
    H, LG, n_prompt = Z["hfinal"], Z["logits"], len(Z["ids"])
    q = np.fromfile(os.path.join(DATA, "head_w.bin"), np.int8).reshape(V, K)
    P = np.load(os.path.join(DATA, "head.npz"))
    E = load_embed()
    qf = q.astype(np.float64)                       # exact: |sum| < 2^53
    ok, sizes = True, []
    for t in range(H.shape[0]):
        h = H[t]
        xq, s, rmax, h1 = quant_x(h)
        S = (qf @ xq.astype(np.float64)).astype(np.int64)
        A, U, cand = certify(S, P["e"], P["dmax"], P["q1"], P["M"], s, rmax, h1, K)
        T = E.astype(np.float64) @ h.astype(np.float64)
        held = bool((np.abs(T - A) <= U).all())
        F = f32_logits(E[cand], h)
        tok = int(cand[int(np.argmax(F))])
        sizes.append(len(cand))
        line = f"  position {t:2d}: {len(cand):4d} candidates, bound holds on all {V} rows: {held}"
        if t >= n_prompt - 1 and t - (n_prompt - 1) < LG.shape[0]:
            g = t - (n_prompt - 1)
            want = int(np.argmax(LG[g]))
            same = tok == want and int(Z["gen"][g]) == want
            line += f"; token {tok} == board's full float32 argmax {want}: {same}"
            ok &= same
        ok &= held and tok == int(np.argmax(T))
        print(line)
    print(f"  candidates per position: median {int(np.median(sizes))}, max {max(sizes)}")
    print("LM HEAD CERTIFICATE ON REAL DATA: " + ("PASS" if ok else "FAIL"))
    return ok


def audit_head(Z, log=print):
    """PC audit of a board run with --head (board_out.npz arrays in Z). Returns (ok, summary)."""
    import json
    H, gen, LG, n_prompt = Z["hfinal"], Z["gen"], Z["logits"], len(Z["ids"])
    G = len(gen)
    q = np.fromfile(os.path.join(DATA, "head_w.bin"), np.int8).reshape(V, K)
    P = np.load(os.path.join(DATA, "head.npz"))
    E = load_embed()
    pos = [n_prompt - 1 + g for g in range(G)]
    ok = True
    # 1. the board's int16 activations and scalars are exactly what quant_x gives here (same maths on both machines)
    same_q = all(np.array_equal(quant_x(H[t])[0], Z["head_xq"][g]) and
                 tuple(quant_x(H[t])[1:]) == tuple(Z["head_scal"][g]) for g, t in enumerate(pos))
    log(f"  int16 activations and scales (s, rmax, ||h||_1) bit-identical to the PC's: {same_q}")
    ok &= same_q
    # 2. every int8 x int16 sum from the head engines, exact (float64 products of integers below 2^53 are exact)
    X = Z["head_xq"].astype(np.float64).T                                    # (K, G)
    S_pc = (q.astype(np.float64) @ X).T.astype(np.int64)                     # (G, V)
    S_b = Z["head_S"]
    wrong = int((S_pc != S_b).sum())
    log(f"  head engine sums: {S_b.size:,} ({G} tokens x {V} rows), wrong: {wrong}")
    ok &= wrong == 0
    neg = S_b.copy(); neg[3, 77777] += 1
    nc = np.argwhere(neg != S_pc).tolist() == [[3, 77777]]
    log(f"  NEGATIVE CONTROL (a copy with one sum + 1): found exactly that one: {nc}")
    ok &= nc
    # 3. candidates: the board's set == the PC's; the bound held on EVERY row (vs float64 logits); token == full argmax
    held_all, same_c, same_tok, sizes = True, True, True, []
    T = E.astype(np.float64) @ H[pos].astype(np.float64).T                   # (V, G)
    for g, t in enumerate(pos):
        xq, s, rmax, h1 = quant_x(H[t])
        A, U, cand = certify(S_pc[g], P["e"], P["dmax"], P["q1"], P["M"], s, rmax, h1, K)
        cb = Z["head_cand"][g]; cb = cb[cb >= 0]
        same_c &= np.array_equal(cand, cb)
        held_all &= bool((np.abs(T[:, g] - A) <= U).all())
        same_tok &= int(gen[g]) == int(np.argmax(LG[g])) and int(gen[g]) in set(cand.tolist())
        sizes.append(len(cand))
    log(f"  candidate sets identical to the PC's: {same_c} (sizes {sizes}); bound held on all {V} rows of every token: "
        f"{held_all}; every token == argmax of the board's full float32 logits: {same_tok}")
    ok &= same_c and held_all and same_tok
    # 4. planted weight change in the head memory
    pl = json.loads(str(Z["head_planted"]))
    d = Z["head_pl_S"] - S_b[0]
    pl_ok = np.nonzero(d)[0].tolist() == [pl["row"]] and int(d[pl["row"]]) == pl["delta_expected"] \
        and int(q[pl["row"], pl["lane"]]) == pl["q_old"]
    rs_ok = bool(np.array_equal(Z["head_rs_S"], S_b[0]))
    log(f"  planted int8 weight [{pl['row']}][{pl['lane']}] {pl['q_old']} -> {pl['q_new']}: the audit finds exactly that row, "
        f"off by exactly {pl['delta_expected']}: {pl_ok}; restored run identical: {rs_ok}")
    ok &= pl_ok and rs_ok
    return bool(ok), dict(head_sums=int(S_b.size), head_wrong=wrong, negative_control=nc, candidates=sizes,
                          candidate_sets_identical=bool(same_c), bound_held_all_rows=bool(held_all),
                          tokens_equal_full_argmax=bool(same_tok), planted_found=bool(pl_ok), restored=rs_ok)


if __name__ == "__main__":
    import sys
    if sys.argv[1:] == ["prepare"]:
        prepare(); sys.exit(0)
    if sys.argv[1:] == ["check"]:
        sys.exit(0 if check_real() else 1)
    if sys.argv[1:] != ["selftest"]:
        sys.exit(__doc__)
    bad, wrong, sizes = selftest()
    print(f"  certified pick == full float32 argmax: {len(sizes) - bad}/{len(sizes)} random output layers "
          f"(candidates per case: median {int(np.median(sizes))}, max {max(sizes)})")
    print(f"  NEGATIVE CONTROL (bound shrunk 20x): wrong token in {wrong}/{len(sizes)} cases (must be > 0)")
    ok = bad == 0 and wrong > 0
    print("LM HEAD CERTIFICATE SELFTEST: " + ("PASS" if ok else "FAIL"))
    sys.exit(0 if ok else 1)
