#!/usr/bin/env python3
"""PC dry run of the Falcon board program: falcon_host.c with every product computed from the packed eng_w5.bin
bytes (the engines' exact input), then the audit the board run will get. (7B milestone 1, 20 Nov 2026)

    python3 falcon/pc_check.py          (after falcon/model.py prepare, head, pack)

Checks (all must hold):
  1. generated tokens == run N (falcon_np) and run X (Hugging Face float32) from prepare;
  2. every recorded product y == W @ xq exactly, W unpacked from the ORIGINAL safetensors (so the packing, the run
     split (gate_up row parts, down input parts) and the 5-trit layout are all checked against the source);
  3. replay: falcon_np fed with the C code's recorded int8 activations finds each one to be its own value or a
     rounding-boundary case; final hidden states of the replay vs the C code reported;
  4. output layer: certified token == argmax of the full float32 logits at every generated position;
  5. planted weight (layer 17 down part 1, engine 2): only that row of that run moves, by exactly the predicted
     amount; restored run identical; planted invalid byte (243) -> the run is flagged."""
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


def main():
    t0 = time.time()
    meta = json.load(open(os.path.join(DATA, "meta.json")))
    Z = dict(np.load(os.path.join(DATA, "params.npz")))
    ids, ngen, stop = [int(i) for i in Z.pop("ids")], int(Z.pop("ngen")), [int(s) for s in Z.pop("stop")]
    ref = np.load(os.path.join(DATA, "ref.npz"))
    wbuf = np.fromfile(os.path.join(DATA, "eng_w5.bin"), np.uint8)
    os.makedirs(os.path.join(HERE, "falcon", "build"), exist_ok=True)
    lib = Hs.build_lib(os.path.join(HERE, "falcon", "build"))
    maxlen = len(ids) + ngen

    def fill(c, keep):
        c.emulate = 1
        for r, j in enumerate(meta["jobs5"]):
            c.wemu[r] = wbuf.ctypes.data + j["offset"]
    cs = Hs.CStep(lib, meta, Z, maxlen, fill)
    emb_mm = np.memmap(os.path.join(DATA, "embed.bf16"), dtype="<u2", mode="r").reshape(F.VOCAB, F.H)
    lmh_mm = np.memmap(os.path.join(DATA, "lm_head.bf16"), dtype="<u2", mode="r").reshape(F.VOCAB, F.H)
    LMH = Hs.bf16_rows(lmh_mm, slice(None))
    q8 = np.fromfile(os.path.join(DATA, "head_w.bin"), np.int8).reshape(F.VOCAB, F.H).astype(np.float64)
    PH = np.load(os.path.join(DATA, "head.npz"))
    print(f"  loaded: eng_w5.bin {wbuf.nbytes / 1e6:.0f} MB ({len(meta['jobs5'])} runs), output layer, C library "
          f"({time.time() - t0:.0f} s)", flush=True)

    def emb(tok):
        return Hs.bf16_rows(emb_mm, tok)

    def pick(h):
        xq, s, rmax, h1 = LH.quant_x(h)
        S = (q8 @ xq.astype(np.float64)).astype(np.int64)
        A, U, cand = LH.certify(S, PH["e"], PH["dmax"], PH["q1"], PH["M"], s, rmax, h1, F.H)
        Fc = LH.f32_logits(LMH[cand], h)
        tok = int(cand[int(np.argmax(Fc))])
        full = int(np.argmax(LH.f32_logits(LMH, h)))
        return tok, dict(ncand=len(cand), full=full)

    def log(rr):
        if "next" in rr:
            print(f"  pos {rr['pos']:2d}: C step {1e3 * rr['step_s']:6.0f} ms (emulated products {1e3 * rr['host_c_s']:6.0f}, "
                  f"rest {1e3 * rr['glue_s']:5.1f}) -> {rr['next']} ({rr['ncand']} candidates; full argmax "
                  f"{'same' if rr['full'] == rr['next'] else 'DIFFERENT'})", flush=True)
    rec = Hs.Recorder(maxlen)
    gen, H, per = Hs.generate(cs, emb, ids, ngen, stop, rec, pick, log)
    T = len(ids) + len(gen) - 1
    ok_tok = gen == [int(t) for t in ref["genN"]] and gen == [int(t) for t in ref["genX"]]
    ok_full = all(r["full"] == r["next"] for r in per if "next" in r)
    hw = sum(r["hw_bad"] for r in per)
    print(f"  1. tokens == falcon_np's and Hugging Face's: {ok_tok}; 4. certified == full float32 argmax at every "
          f"position: {ok_full}; runs flagged: {hw}", flush=True)

    # 2. products against the original safetensors
    st = MD.LocalST()
    nrow, bad = 0, []
    for l in range(F.NL):
        Wl = {m: st.ternary(MD.tname(l, m) + ".weight").astype(np.float32) for m in F.ROWS}
        Wj = {job: np.concatenate([Wl[m] for m in mats]) for job, mats in F.JOBS}
        for job in Hs.JOBS:
            X = rec.x[job][:T, l].astype(np.float32)
            if job == "down":
                Y = np.concatenate([X[:, p * KD:(p + 1) * KD] @ Wj[job][:, p * KD:(p + 1) * KD].T
                                    for p in range(3)], axis=1)
            else:
                Y = X @ Wj[job].T
            diff = np.nonzero(Y.astype(np.int64) != rec.y[job][:T, l])
            nrow += Y.size
            if diff[0].size:
                bad.append((l, job, diff[0].size))
    ok_prod = not bad
    print(f"  2. products: {nrow:,} results ({T} positions x 28 layers x 8 runs) recomputed from the original "
          f"safetensors: {'every one exact' if ok_prod else 'WRONG ' + str(bad[:5])} ({time.time() - t0:.0f} s)",
          flush=True)

    # 3. replay
    Wjob = {}
    for l in range(F.NL):
        Wl = {m: st.ternary(MD.tname(l, m) + ".weight") for m in F.ROWS}
        for job, mats in F.JOBS:
            Wjob[l, job] = np.concatenate([Wl[m] for m in mats]).astype(np.float32)
    prod = lambda l, job, xq: (Wjob[l, job] @ xq.astype(np.float32)).astype(np.int64)
    E32 = Hs.bf16_rows(emb_mm, slice(None))
    Xr = {j: rec.x[j][:T] for j in Hs.JOBS}
    MD.LMH = LMH
    RS, hR = MD.replay(Z, E32, (ids + gen)[:T], Xr, prod)
    dh = float(np.abs(hR - H[:T]).max())
    print(f"  3. replay of the C code's {RS['values']:,} int8 activations in falcon_np: wrong {len(RS['wrong'])} "
          f"{RS['wrong'][:3]}, boundary cases {RS['boundary_flips']}; final hidden states C vs replay: max |diff| "
          f"{dh:.1e} ({time.time() - t0:.0f} s)", flush=True)
    del Wjob, E32

    # 5. planted weight: layer 17, down part 1 (run 17*8 + 6), engine 2, local row 100, the last lane of that part with
    #    a non-zero activation for position 0
    r = 17 * Hs.NRUN + 6
    j = meta["jobs5"][r]
    x0 = rec.x["down"][0, 17, j["c0"]:j["c1"]]
    lane = int(np.nonzero(x0)[0][-1])
    e, lrow = 2, 100
    G = j["G"][e]
    cc, kk = lane // 16, lane % 16
    off = j["offset"] + e * j["region"] + (cc * G + lrow // 5) * 16 + kk
    mdig = lrow % 5
    b0 = int(wbuf[off])
    code = (b0 // 3 ** mdig) % 3
    wold = {0: 0, 1: 1, 2: -1}[code]
    wnew = 1 if wold != 1 else -1
    wbuf[off] = b0 + ((1 if wnew == 1 else 2) - code) * 3 ** mdig
    pr = Hs.Recorder(1)
    cs.step(emb(ids[0]), 0, pr)
    wbuf[off] = b0
    rr = Hs.Recorder(1)
    cs.step(emb(ids[0]), 0, rr)
    row = sum(j["rows"][:e]) + lrow
    dy = pr.y["down"][0, 17].astype(np.int64) - rec.y["down"][0, 17]
    want = (wnew - wold) * int(x0[lane])
    same_before = np.array_equal(pr.x["down"][0, 17], rec.x["down"][0, 17])
    ok_pl = same_before and np.nonzero(dy)[0].tolist() == [1 * F.H + row] and int(dy[1 * F.H + row]) == want
    ok_rs = all(np.array_equal(rr.x[jb][0], rec.x[jb][0]) and np.array_equal(rr.y[jb][0], rec.y[jb][0]) for jb in Hs.JOBS)
    wbuf[off] = 243                                                     # not a valid 5-trit byte
    br = Hs.Recorder(1)
    _, Sb = cs.step(emb(ids[0]), 0, br)
    wbuf[off] = b0
    ok_wbad = Sb.hw_bad > 0
    print(f"  5. planted weight (layer 17 down part 1, engine 2, row {row}, lane {lane}, {wold} -> {wnew}): "
          f"{'only that row moved, by exactly ' + str(want) if ok_pl else 'NOT as expected'}; restored identical: "
          f"{ok_rs}; invalid byte 243 flagged: {ok_wbad}", flush=True)
    ok = ok_tok and ok_full and hw == 0 and ok_prod and RS["ok"] and ok_pl and ok_rs and ok_wbad
    np.savez(os.path.join(DATA, "pc_check.npz"), gen=np.array(gen), H=H, **{f"x_{k}": v[:T] for k, v in rec.x.items()},
             **{f"y_{k}": v[:T] for k, v in rec.y.items()})
    print(f"  text: {MD.tokenizer().decode(gen)!r}")
    print(f"PC DRY RUN OF THE FALCON BOARD PROGRAM: {'PASS' if ok else 'FAIL'} ({time.time() - t0:.0f} s)")
    return ok


if __name__ == "__main__":
    sys.exit(0 if main() else 1)
