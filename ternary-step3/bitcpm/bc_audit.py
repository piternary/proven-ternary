#!/usr/bin/env python3
"""PC audit of a BitCPM-8B board run (board_out.npz from bc_board.py). (21 Nov 2026)

    PYTHONPATH=~/.local/lib/ternary-hf:~/.local/lib/ternary-demo python3 bitcpm/bc_audit.py BOARD_OUT.npz

Nothing the board says is trusted; everything is recomputed from the original checkpoint (pytorch_model.bin, read with
torch.load(weights_only=True); codes from bitcpm/model.py's ternary(), which checks every row is 0 / +-m_r):
  products   every recorded engine result (hi and lo slot of every run) == W @ hi, W @ lo exactly, with hi/lo the split
             of the recorded int16 activations; NEGATIVE CONTROL: a copy with one result +1 must be found exactly
  planted    the planted run differs from the main run's first position only in the planted row of layer 17's down
             part 1 (hi and lo slot), by exactly the predicted amounts; the restored run equals the main run bit for bit
  replay     bc_np fed with the board's int16 activations finds each one to be its OWN value (no boundary cases: the C
             code is bc_np operation for operation); the board's final hidden states == the replay's, bit for bit
  head       per generated position: the board's int16 activations and scalars == the PC's quant_x of the board's own
             hidden state; every head-engine sum == q8 @ xq exactly (NEGATIVE CONTROL: a sum + 1 found); candidate set
             == the PC's certify(); the bound held on all 73448 rows; the token is the first argmax of the float32
             logits; planted output-layer weight found exactly, restored identical
  tokens     vs bc_np's and the exact Hugging Face model's reference runs (reported)"""
import json, os, sys, time
import numpy as np
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(HERE, "bitcpm"))
sys.path.insert(0, os.path.join(HERE, "engine"))
import bc_np as F
import bc_hostlib as Hs
import bc_prep as BP

DATA = BP.OUTD
KD = F.FF // 2
PL_LAYER, PL_PART = 17, 1


def layer_codes(sd, l):
    """{job: float32 fused codes} of layer l from the original checkpoint."""
    W = BP.codes(sd, l)
    return {job: np.concatenate([W[m] for m in mats]).astype(np.float32) for job, mats in F.JOBS}


def expect_y(Wj, job, x16):
    """x16 (T, K) int16 -> the engines' expected records (T, RY[job]) int64."""
    hi, lo = (v.astype(np.float32) for v in F.split16(x16))
    if job == "down":
        parts = []
        for p in range(2):
            Wp = Wj[:, p * KD:(p + 1) * KD]
            parts += [hi[:, p * KD:(p + 1) * KD] @ Wp.T, lo[:, p * KD:(p + 1) * KD] @ Wp.T]
        return np.concatenate(parts, 1).astype(np.int64)
    return np.concatenate([hi @ Wj.T, lo @ Wj.T], 1).astype(np.int64)


def products(sd, X, Y, T, layers=None):
    """X[job]: (T, NL, K) int16; Y[job]: (T, NL, RY) int32. Returns list of (layer, job, n wrong)."""
    bad = []
    for l in (range(F.NL) if layers is None else layers):
        Wl = layer_codes(sd, l)
        for job in Hs.JOBS:
            nb = int((expect_y(Wl[job], job, X[job][:T, l]) != Y[job][:T, l]).sum())
            if nb:
                bad.append((l, job, nb))
    return bad


def code_prod(sd):
    """prod(l, job, x16) for bc_np from the checkpoint's codes (float32, all layers: ~30 GB)."""
    import torch
    Wt = {}
    for l in range(F.NL):
        for job, w in layer_codes(sd, l).items():
            Wt[l, job] = torch.from_numpy(w)

    def prod(l, job, x16):
        hl = torch.from_numpy(np.stack(F.split16(x16), axis=1).astype(np.float32))
        with torch.no_grad():
            y = (Wt[l, job] @ hl).numpy().astype(np.int64)
        return 256 * y[:, 0] + y[:, 1]
    return prod, Wt


def planted_expect(x16_down0, pl):
    """Expected change of the layer's down record (4 * H) for the planted weight."""
    d = np.zeros(4 * F.H, np.int64)
    hi, lo = F.split16(x16_down0)
    lane = PL_PART * KD + pl["lane"]                       # pl["lane"]: input index within the part
    dw = pl["w_new"] - pl["w_old"]
    d[(2 * PL_PART + 0) * F.H + pl["row"]] = dw * int(hi[lane])
    d[(2 * PL_PART + 1) * F.H + pl["row"]] = dw * int(lo[lane])
    return d


def audit(path, log=print):
    import model as BM
    import lm_head as LH
    t0 = time.time()
    Z = np.load(path)
    P = dict(np.load(os.path.join(DATA, "params.npz")))
    ref = np.load(os.path.join(DATA, "ref.npz"))
    ids, gen = [int(i) for i in Z["ids"]], [int(t) for t in Z["gen"]]
    T = len(ids) + len(gen) - 1
    X = {j: Z[f"x_{j}"] for j in Hs.JOBS}
    Y = {j: Z[f"y_{j}"] for j in Hs.JOBS}
    sd = BM.load_sd("8b")
    S = {}

    bad = products(sd, X, Y, T)
    S["products_exact"] = not bad
    log(f"  products: {T} positions x 32 layers x 6 runs x 2 slots, {sum(Y[j][:T].size for j in Hs.JOBS):,} results "
        f"recomputed from the original checkpoint: {'every one exact' if not bad else 'WRONG ' + str(bad[:5])} "
        f"({time.time() - t0:.0f} s)", flush=True)
    Yc = {j: v[:4].copy() for j, v in Y.items()}
    Yc["gate_up"][2, 9, 12345] += 1
    found = products(sd, {j: v[:4] for j, v in X.items()}, Yc, 3, layers=[8, 9])
    S["neg_control"] = found == [(9, "gate_up", 1)]
    log(f"  audit negative control (one result changed by +1 in a copy): "
        f"{'found exactly it' if S['neg_control'] else 'NOT FOUND: ' + str(found)}", flush=True)

    pl = json.loads(str(Z["planted"]))
    want = planted_expect(X["down"][0, PL_LAYER], pl)
    dy = Z["py_down"][0, PL_LAYER].astype(np.int64) - Y["down"][0, PL_LAYER]
    S["planted"] = (bool(np.array_equal(dy, want)) and bool(want.any())
                    and all(np.array_equal(Z[f"px_{j}"][0, l], X[j][0, l]) for j in Hs.JOBS for l in range(PL_LAYER + 1))
                    and all(np.array_equal(Z[f"py_{j}"][0, l], Y[j][0, l]) for j in Hs.JOBS for l in range(PL_LAYER)))
    S["restored"] = all(np.array_equal(Z[f"rx_{j}"][0], X[j][0]) and np.array_equal(Z[f"ry_{j}"][0], Y[j][0])
                        for j in Hs.JOBS)
    pbad = products(sd, {j: Z[f"px_{j}"] for j in Hs.JOBS}, {j: Z[f"py_{j}"] for j in Hs.JOBS}, 1)
    S["planted_products"] = pbad == [(PL_LAYER, "down", int((want != 0).sum()))]
    log(f"  planted weight (layer {PL_LAYER} down part {PL_PART}, engine {pl['engine']}, row {pl['row']}, input "
        f"{pl['lane'] + PL_PART * KD}, {pl['w_old']} -> {pl['w_new']}): "
        f"{'exactly that row moved (hi slot ' + str(want[(2 * PL_PART) * F.H + pl['row']]) + ', lo slot ' + str(want[(2 * PL_PART + 1) * F.H + pl['row']]) + ')' if S['planted'] else 'NOT AS EXPECTED'}; "
        f"the audit finds only that product wrong: {S['planted_products']}; restored run identical: {S['restored']}",
        flush=True)

    prod, Wt = code_prod(sd)
    E32 = Hs.bf16_rows(np.memmap(os.path.join(DATA, "embed.bf16"), dtype="<u2", mode="r").reshape(F.VOCAB, F.H),
                       slice(None))
    RS, hR = BP.replay(P, E32, (ids + gen)[:T], {j: X[j][:T] for j in Hs.JOBS}, prod, tol=0.0)
    dh = float(np.abs(hR - Z["H"][:T]).max())
    S["replay_ok"] = RS["ok"] and RS["boundary_flips"] == 0 and dh == 0.0
    S["replay"] = dict(values=RS["values"], boundary=RS["boundary_flips"], wrong=RS["wrong"], max_hidden_diff=dh)
    log(f"  ARM side replayed on the PC ({RS['values']:,} int16 activations): wrong {len(RS['wrong'])} {RS['wrong'][:3]}, "
        f"boundary cases {RS['boundary_flips']}; final hidden states board vs PC: max |diff| {dh:.1e} "
        f"({time.time() - t0:.0f} s)", flush=True)
    del Wt, prod, E32

    LMH = BP.bf16_file("lm_head.bf16")
    E64 = LMH.astype(np.float64)
    q8 = np.fromfile(os.path.join(DATA, "head_w.bin"), np.int8).reshape(F.VOCAB, F.H).astype(np.float64)
    PH = np.load(os.path.join(DATA, "head.npz"))
    cand_all = np.split(Z["head_cand"], np.cumsum(Z["head_ncand"])[:-1])
    ok_x = ok_c = ok_b = ok_t = True
    sums_wrong, sizes = 0, []
    for g in range(len(gen)):
        h = Z["H"][len(ids) - 1 + g]
        xq, s, rmax, h1 = LH.quant_x(h)
        ok_x &= np.array_equal(xq, Z["head_xq"][g]) and tuple(Z["head_scal"][g]) == (s, rmax, h1)
        sums_wrong += int(((q8 @ xq.astype(np.float64)).astype(np.int64) != Z["head_S"][g]).sum())
        A, U, cand = LH.certify(Z["head_S"][g], PH["e"], PH["dmax"], PH["q1"], PH["M"], s, rmax, h1, F.H)
        ok_c &= np.array_equal(cand, cand_all[g])
        ok_b &= bool((np.abs(E64 @ h.astype(np.float64) - A) <= U).all())
        ok_t &= int(np.argmax(LH.f32_logits(LMH, h))) == gen[g]
        sizes.append(len(cand))
    ok_s = sums_wrong == 0
    g3 = min(3, len(gen) - 1)
    Sc = Z["head_S"][g3].copy()
    Sc[55555] += 1
    neg_h = np.nonzero(Sc != (q8 @ Z["head_xq"][g3].astype(np.float64)).astype(np.int64))[0].tolist() == [55555]
    ph = json.loads(str(Z["planted_head"]))
    dS = Z["head_S_planted"] - Z["head_S"][0]
    S["head_planted"] = np.nonzero(dS)[0].tolist() == [ph["row"]] and int(dS[ph["row"]]) == ph["delta_expected"]
    S["head_restored"] = np.array_equal(Z["head_S_restored"], Z["head_S"][0])
    S["head"] = dict(activations_identical=bool(ok_x), sums_exact=bool(ok_s), neg_control=bool(neg_h),
                     candidates_identical=bool(ok_c), bound_held=bool(ok_b), tokens_are_argmax=bool(ok_t), sizes=sizes)
    log(f"  output layer: int16 activations + scalars bit-identical to the PC's: {ok_x}; head-engine sums "
        f"{len(gen)} x {F.VOCAB} = {len(gen) * F.VOCAB:,}, wrong: {sums_wrong} (NEGATIVE CONTROL, one sum + 1: "
        f"{'found exactly' if neg_h else 'NOT FOUND'}); candidate sets identical: {ok_c} (sizes {sizes}); bound held on "
        f"all rows: {ok_b}; every token == first argmax of the float32 logits: {ok_t}")
    log(f"  planted output-layer weight [{ph['row']}][{ph['lane']}] {ph['q_old']} -> {ph['q_new']}: "
        f"{'found exactly, by ' + str(ph['delta_expected']) if S['head_planted'] else 'NOT AS EXPECTED'}; restored "
        f"identical: {S['head_restored']}")

    same = lambda a: f"{sum(x == int(y) for x, y in zip(gen, a))}/{len(gen)}"
    S["tokens_vs_N"], S["tokens_vs_X"] = same(ref["genN"]), same(ref["genX"])
    log(f"  tokens: {same(ref['genN'])} identical to bc_np's run, {same(ref['genX'])} to the exact Hugging Face "
        f"model's (reported, not required)")
    ok = (S["products_exact"] and S["neg_control"] and S["planted"] and S["planted_products"] and S["restored"]
          and S["replay_ok"] and ok_x and ok_s and neg_h and ok_c and ok_b and ok_t and S["head_planted"]
          and S["head_restored"])
    log(f"BITCPM AUDIT: {'PASS' if ok else 'FAIL'} ({time.time() - t0:.0f} s)")
    return ok, S


if __name__ == "__main__":
    ok, _ = audit(sys.argv[1])
    sys.exit(0 if ok else 1)
