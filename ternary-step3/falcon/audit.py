#!/usr/bin/env python3
"""PC audit of a Falcon board run (board_out.npz from falcon_board.py). (7B milestone 1, 20 Nov 2026)

    python3 falcon/audit.py BOARD_OUT.npz

Nothing the board says is trusted; everything is recomputed from the original model file:
  products   every recorded ternary product y == W @ xq exactly (W from the safetensors; down's 3 input parts each);
             NEGATIVE CONTROL: a copy with one result +1 must be found exactly
  planted    the planted run differs from the main run's first position only in the planted row of layer 17's down
             part 1, by exactly the predicted amount; the restored run equals the main run's first position bit for bit
  replay     falcon_np fed with the board's int8 activations finds each one to be its own value or a rounding-boundary
             case; the board's final hidden states are compared with the replay's (reported)
  head       per generated position: the board's int16 activations and scalars == the PC's quant_x of the board's own
             hidden state, bit for bit; every head-engine sum == q8 @ xq exactly (NEGATIVE CONTROL: a sum + 1 found);
             candidate set == the PC's certify(); the bound held on all 131080 rows (float64 products); the token is
             the first argmax of the float32 logits; planted output-layer weight found exactly, restored identical
  tokens     vs falcon_np's and Hugging Face's reference runs (reported: a free run may split on a rounding boundary)"""
import json, os, sys, time
import numpy as np
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(HERE, "falcon"))
sys.path.insert(0, os.path.join(HERE, "engine"))
import falcon_np as F
import host as Hs
import lm_head as LH
import model as MD

DATA = os.path.join(HERE, "falcon", "data")
KD = F.FF // 3


def products(st, X, Y, T, log):
    """X[job]: (T, NL, K) int8; Y[job]: (T, NL, R) int32. Returns list of (layer, job, n wrong)."""
    bad = []
    for l in range(F.NL):
        Wl = {m: st.ternary(MD.tname(l, m) + ".weight").astype(np.float32) for m in F.ROWS}
        Wj = {job: np.concatenate([Wl[m] for m in mats]) for job, mats in F.JOBS}
        for job in Hs.JOBS:
            x = X[job][:T, l].astype(np.float32)
            if job == "down":
                y = np.concatenate([x[:, p * KD:(p + 1) * KD] @ Wj[job][:, p * KD:(p + 1) * KD].T for p in range(3)], 1)
            else:
                y = x @ Wj[job].T
            nb = int((y.astype(np.int64) != Y[job][:T, l]).sum())
            if nb:
                bad.append((l, job, nb))
    return bad


def audit(path, log=print):
    t0 = time.time()
    Z = np.load(path)
    meta = json.load(open(os.path.join(DATA, "meta.json")))
    P = dict(np.load(os.path.join(DATA, "params.npz")))
    ref = np.load(os.path.join(DATA, "ref.npz"))
    ids, gen = [int(i) for i in Z["ids"]], [int(t) for t in Z["gen"]]
    T = len(ids) + len(gen) - 1
    X = {j: Z[f"x_{j}"] for j in Hs.JOBS}
    Y = {j: Z[f"y_{j}"] for j in Hs.JOBS}
    st = MD.LocalST()
    S = {}

    bad = products(st, X, Y, T, log)
    S["products_exact"] = not bad
    log(f"  products: {T} positions x 28 layers x 8 runs, {sum(Y[j][:T].size for j in Hs.JOBS):,} results recomputed "
        f"from the original safetensors: {'every one exact' if not bad else 'WRONG ' + str(bad[:5])} ({time.time() - t0:.0f} s)")
    Yc = {j: v[:4].copy() for j, v in Y.items()}
    Yc["gate_up"][2, 9, 12345] += 1
    found = products(st, {j: v[:4] for j, v in X.items()}, Yc, 3, log)
    S["neg_control"] = found == [(9, "gate_up", 1)]
    log(f"  audit negative control (one result changed by +1 in a copy): {'found exactly it' if S['neg_control'] else 'NOT FOUND: ' + str(found)}")

    pl = json.loads(str(Z["planted"]))
    dy = Z["py_down"][0, 17].astype(np.int64) - Y["down"][0, 17]
    others = all(np.array_equal(Z[f"py_{j}"][0, l], Y[j][0, l]) for j in Hs.JOBS for l in range(F.NL)
                 if not (j == "down" and l == 17))
    S["planted"] = (np.nonzero(dy)[0].tolist() == [F.H + pl["row"]] and int(dy[F.H + pl["row"]]) == pl["delta_expected"]
                    and all(np.array_equal(Z[f"px_{j}"][0, l], X[j][0, l]) for j in Hs.JOBS for l in range(18)))
    S["restored"] = all(np.array_equal(Z[f"rx_{j}"][0], X[j][0]) and np.array_equal(Z[f"ry_{j}"][0], Y[j][0]) for j in Hs.JOBS)
    # the planted run's own products must also be exact apart from the planted row
    pbad = products(st, {j: Z[f"px_{j}"] for j in Hs.JOBS}, {j: Z[f"py_{j}"] for j in Hs.JOBS}, 1, log)
    S["planted_products"] = pbad == [(17, "down", 1)]
    log(f"  planted weight (layer 17 down part 1, engine {pl['engine']}, row {pl['row']}, input {pl['lane']}, "
        f"{pl['w_old']} -> {pl['w_new']}): {'exactly that row moved, by exactly ' + str(pl['delta_expected']) if S['planted'] else 'NOT AS EXPECTED'}; "
        f"the audit finds only that product wrong: {S['planted_products']}; restored run identical to the main run: {S['restored']}")

    Wjob = {}
    for l in range(F.NL):
        Wl = {m: st.ternary(MD.tname(l, m) + ".weight") for m in F.ROWS}
        for job, mats in F.JOBS:
            Wjob[l, job] = np.concatenate([Wl[m] for m in mats]).astype(np.float32)
    prod = lambda l, job, xq: (Wjob[l, job] @ xq.astype(np.float32)).astype(np.int64)
    emb_mm = np.memmap(os.path.join(DATA, "embed.bf16"), dtype="<u2", mode="r").reshape(F.VOCAB, F.H)
    E32 = Hs.bf16_rows(emb_mm, slice(None))
    RS, hR = MD.replay(P, E32, (ids + gen)[:T], {j: X[j][:T] for j in Hs.JOBS}, prod)
    dh = float(np.abs(hR - Z["H"][:T]).max())
    S["replay_ok"] = RS["ok"]
    S["replay"] = dict(values=RS["values"], boundary=RS["boundary_flips"], wrong=RS["wrong"], max_hidden_diff=dh)
    log(f"  ARM side replayed on the PC ({RS['values']:,} int8 activations): wrong {len(RS['wrong'])} {RS['wrong'][:3]}, "
        f"boundary cases {RS['boundary_flips']}; final hidden states board vs PC: max |diff| {dh:.1e} ({time.time() - t0:.0f} s)")
    del Wjob, E32

    lmh_mm = np.memmap(os.path.join(DATA, "lm_head.bf16"), dtype="<u2", mode="r").reshape(F.VOCAB, F.H)
    LMH = Hs.bf16_rows(lmh_mm, slice(None))
    E64 = LMH.astype(np.float64)
    q8 = np.fromfile(os.path.join(DATA, "head_w.bin"), np.int8).reshape(F.VOCAB, F.H).astype(np.float64)
    PH = np.load(os.path.join(DATA, "head.npz"))
    cand_all = np.split(Z["head_cand"], np.cumsum(Z["head_ncand"])[:-1])
    ok_x = ok_s = ok_c = ok_b = ok_t = True
    sums_wrong, sizes = 0, []
    for g in range(len(gen)):
        h = Z["H"][len(ids) - 1 + g]
        xq, s, rmax, h1 = LH.quant_x(h)
        ok_x &= np.array_equal(xq, Z["head_xq"][g]) and tuple(Z["head_scal"][g]) == (s, rmax, h1)
        Sx = (q8 @ xq.astype(np.float64)).astype(np.int64)
        sums_wrong += int((Sx != Z["head_S"][g]).sum())
        A, U, cand = LH.certify(Z["head_S"][g], PH["e"], PH["dmax"], PH["q1"], PH["M"], s, rmax, h1, F.H)
        ok_c &= np.array_equal(cand, cand_all[g])
        Tt = E64 @ h.astype(np.float64)
        ok_b &= bool((np.abs(Tt - A) <= U).all())
        Fl = LH.f32_logits(LMH, h)
        ok_t &= int(np.argmax(Fl)) == gen[g]
        sizes.append(len(cand))
    ok_s = sums_wrong == 0
    Sc = Z["head_S"][3].copy()
    Sc[77777] += 1
    neg_h = np.nonzero(Sc != (q8 @ Z["head_xq"][3].astype(np.float64)).astype(np.int64))[0].tolist() == [77777]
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
        f"{'found exactly, by ' + str(ph['delta_expected']) if S['head_planted'] else 'NOT AS EXPECTED'}; restored identical: {S['head_restored']}")

    same = lambda a: f"{sum(x == int(y) for x, y in zip(gen, a))}/{len(gen)}"
    S["tokens_vs_N"], S["tokens_vs_X"] = same(ref["genN"]), same(ref["genX"])
    log(f"  tokens: {same(ref['genN'])} identical to falcon_np's run, {same(ref['genX'])} to Hugging Face float32's "
        f"(reported, not required)")
    ok = (S["products_exact"] and S["neg_control"] and S["planted"] and S["planted_products"] and S["restored"]
          and S["replay_ok"] and ok_x and ok_s and neg_h and ok_c and ok_b and ok_t and S["head_planted"]
          and S["head_restored"])
    log(f"FALCON AUDIT: {'PASS' if ok else 'FAIL'} ({time.time() - t0:.0f} s)")
    return ok, S


if __name__ == "__main__":
    ok, _ = audit(sys.argv[1])
    sys.exit(0 if ok else 1)
