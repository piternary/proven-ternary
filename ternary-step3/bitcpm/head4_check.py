#!/usr/bin/env python3
"""Would a 4-bit first pass shrink the ARM's share of BitCPM-8B's output layer? (experiment, 21 Nov 2026)

    python3 bitcpm/head4_check.py          (PC; after bc_prep.py prepare + head)

The board's DMA area holds only ~18k of the 73,448 int8 output rows; the ARM reads the other ~55k (225 MB) each token,
~44 ms. Idea: the ARM first reads a 4-bit copy of its rows (half the bytes) and bounds each row's float32 logit the
same rigorous way engine/lm_head.py does for int8 (weights q4 = rint(E / e4), e4 = max|E_r| / 7, |E - e4 q4| <= dmax4);
any row whose upper bound is below the best lower bound (from the engines' int8 rows and the 4-bit rows) cannot win.
Only the survivors are read again in int8 and go through the usual certificate. This script measures the survivors
per position on the real hidden states of the reference run (all 44 positions), for two engine/ARM splits, and checks
that the final candidate set equals the one-stage certificate's (it must: the first stage only removes rows that
cannot be candidates). Nothing here runs on the board."""
import math, os, sys, time
import numpy as np
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(HERE, "bitcpm"))
sys.path.insert(0, os.path.join(HERE, "engine"))
import bc_np as F
import bc_prep as BP
import lm_head as LH

U64 = 2.0 ** -53


def main():
    t0 = time.time()
    E = BP.bf16_file("lm_head.bf16")
    V, K = E.shape
    PH = np.load(os.path.join(BP.OUTD, "head.npz"))
    e8, dmax8, q18, M = PH["e"], PH["dmax"], PH["q1"], PH["M"]
    q8 = np.fromfile(os.path.join(BP.OUTD, "head_w.bin"), np.int8).reshape(V, K)
    # 4-bit copy, the same construction as LH.quant_rows with 7 levels
    e4 = M / 7
    e4[e4 == 0] = 1.0
    q4 = np.empty((V, K), np.int8)
    dmax4 = np.empty(V)
    for a in range(0, V, 8192):
        E64 = E[a:a + 8192].astype(np.float64)
        q = np.rint(E64 / e4[a:a + 8192, None])
        assert np.abs(q).max() <= 7
        q4[a:a + 8192] = q
        dmax4[a:a + 8192] = np.abs(E64 - e4[a:a + 8192, None] * q).max(1) + 4 * U64 * M[a:a + 8192]
    q14 = np.abs(q4.astype(np.int64)).sum(1)
    print(f"  4-bit copy built ({time.time() - t0:.0f} s); dmax4 / dmax8 median {np.median(dmax4 / dmax8):.1f}", flush=True)
    H = np.load(os.path.join(BP.OUTD, "ref.npz"))["hN"]
    g = LH.gamma(K)
    q8d, q4d = q8.astype(np.float64), q4.astype(np.float64)       # float64 sums are exact here (< 2^53)
    for Fr in (14336, 18432):
        surv, cands, ok = [], [], True
        for t in range(H.shape[0]):
            h = H[t]
            xq, s, rmax, h1 = LH.quant_x(h)
            x = xq.astype(np.float64)
            S8 = (q8d @ x).astype(np.int64)
            S4 = (q4d @ x).astype(np.int64)
            A8, U8, cand = LH.certify(S8, e8, dmax8, q18, M, s, rmax, h1, K)
            A4 = e4 * s * S4.astype(np.float64)
            U4 = dmax4 * h1 + e4 * rmax * q14.astype(np.float64) + g * M * h1
            U4 = U4 * (1 + 1e-12) + 8 * U64 * np.abs(A4) + 1e-300
            LB1 = max((A8[:Fr] - U8[:Fr]).max(), (A4[Fr:] - U4[Fr:]).max())
            sv = Fr + np.nonzero(A4[Fr:] + U4[Fr:] >= LB1)[0]
            # stage 2: the usual certificate over the engine rows + the survivors (int8)
            keep = np.concatenate([np.arange(Fr), sv])
            LB2 = (A8[keep] - U8[keep]).max()
            cand2 = keep[A8[keep] + U8[keep] >= LB2]
            ok &= np.array_equal(np.sort(cand2), cand)
            surv.append(len(sv))
            cands.append(len(cand))
        print(f"  engine rows {Fr}, ARM rows {V - Fr}: survivors of the 4-bit pass per position: median "
              f"{int(np.median(surv))}, max {max(surv)} (of {V - Fr}); final candidates identical to the one-stage "
              f"certificate: {ok}; candidates median {int(np.median(cands))}, max {max(cands)}", flush=True)
        print(f"    survivors: {surv}")
    by4 = (V - 18432) * K / 2 / 1e6
    print(f"  bytes the ARM would read per token with 18432 engine rows: 4-bit {by4:.0f} MB + survivors x 4 KB "
          f"(now {(V - 18432) * K / 1e6:.0f} MB int8) ({time.time() - t0:.0f} s)")


if __name__ == "__main__":
    main()
