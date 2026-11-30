#!/usr/bin/env python3
"""PC dry run of the BitCPM-8B board program: bc_host.c with every product computed from the packed eng_w5.bin bytes
(the engines' exact input), then the checks the board run will get. (21 Nov 2026)

    PYTHONPATH=~/.local/lib/ternary-hf:~/.local/lib/ternary-demo python3 bitcpm/bc_pc_check.py
        (after bc_prep.py prepare, head, pack)

Checks (all must hold):
  1. generated tokens == run N (bc_np) from prepare; vs run X (the exact Hugging Face model) reported;
  2. every recorded engine result (hi and lo slot) == W @ hi, W @ lo exactly, W from the ORIGINAL checkpoint (so the
     packing, the run split and the 5-trit layout are all checked against the source);
  3. replay: bc_np fed with the C code's recorded int16 activations finds every one to be its own value, and its final
     hidden states equal the C code's bit for bit (the C code is bc_np operation for operation);
  4. output layer: certified token == argmax of the full float32 logits at every generated position;
  5. planted weight (layer 17 down part 1, engine 2): only that row's hi and lo results move, by exactly the predicted
     amounts; restored run identical; planted invalid byte (243) -> the run is flagged."""
import json, os, sys, time
import numpy as np
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(HERE, "bitcpm"))
sys.path.insert(0, os.path.join(HERE, "engine"))
import bc_np as F
import bc_hostlib as Hs
import bc_prep as BP
import bc_audit as AU
import lm_head as LH

DATA = BP.OUTD


def main():
    import model as BM
    t0 = time.time()
    meta = json.load(open(os.path.join(DATA, "meta.json")))
    Z = dict(np.load(os.path.join(DATA, "params.npz")))
    ids, ngen, stop = [int(i) for i in Z.pop("ids")], int(Z.pop("ngen")), [int(s) for s in Z.pop("stop")]
    ref = np.load(os.path.join(DATA, "ref.npz"))
    wbuf = np.fromfile(os.path.join(DATA, "eng_w5.bin"), np.uint8)
    os.makedirs(os.path.join(HERE, "bitcpm", "build"), exist_ok=True)
    lib = Hs.build_lib(os.path.join(HERE, "bitcpm", "build"))
    maxlen = len(ids) + ngen

    def fill(c, keep):
        c.emulate = 1
        for r, j in enumerate(meta["jobs5"]):
            c.wemu[r] = wbuf.ctypes.data + j["offset"]
    cs = Hs.CStep(lib, meta, Z, maxlen, fill)
    emb_mm = np.memmap(os.path.join(DATA, "embed.bf16"), dtype="<u2", mode="r").reshape(F.VOCAB, F.H)
    LMH = BP.bf16_file("lm_head.bf16")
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
        tok = int(cand[int(np.argmax(LH.f32_logits(LMH[cand], h)))])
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
    genN, genX = [int(t) for t in ref["genN"]], [int(t) for t in ref["genX"]]
    ok_tok = gen == genN
    ok_full = all(r["full"] == r["next"] for r in per if "next" in r)
    hw = sum(r["hw_bad"] for r in per)
    print(f"  1. tokens == bc_np's: {ok_tok} (== the exact HF model's: {gen == genX}); 4. certified == full float32 "
          f"argmax at every position: {ok_full}; runs flagged: {hw}", flush=True)

    sd = BM.load_sd("8b")
    bad = AU.products(sd, rec.x, rec.y, T)
    ok_prod = not bad
    print(f"  2. products: {sum(rec.y[j][:T].size for j in Hs.JOBS):,} results ({T} positions x 32 layers x 6 runs x 2 "
          f"slots) recomputed from the original checkpoint: {'every one exact' if ok_prod else 'WRONG ' + str(bad[:5])} "
          f"({time.time() - t0:.0f} s)", flush=True)

    prod, Wt = AU.code_prod(sd)
    E32 = Hs.bf16_rows(emb_mm, slice(None))
    RS, hR = BP.replay(Z, E32, (ids + gen)[:T], {j: rec.x[j][:T] for j in Hs.JOBS}, prod, tol=0.0)
    dh = float(np.abs(hR - H[:T]).max())
    ok_rep = RS["ok"] and RS["boundary_flips"] == 0 and dh == 0.0
    print(f"  3. replay of the C code's {RS['values']:,} int16 activations in bc_np: wrong {len(RS['wrong'])} "
          f"{RS['wrong'][:3]}, boundary cases {RS['boundary_flips']}; final hidden states C vs replay: max |diff| "
          f"{dh:.1e} ({time.time() - t0:.0f} s)", flush=True)
    del Wt, prod, E32

    # 5. planted weight: layer 17, down part 1, engine 2, local row 100, last input of the part whose hi and lo are both non-zero at pos 0
    r = AU.PL_LAYER * Hs.NRUN + 4 + AU.PL_PART
    j = meta["jobs5"][r]
    assert (j["l"], j["job"], j["part"]) == (AU.PL_LAYER, "down", AU.PL_PART)
    x0 = rec.x["down"][0, AU.PL_LAYER, j["c0"]:j["c1"]]
    lane = int(np.nonzero((F.split16(x0)[0] != 0) & (F.split16(x0)[1] != 0))[0][-1])   # both slots non-zero
    e, lrow = 2, 100
    G = j["G"][e]
    off = j["offset"] + e * j["region"] + ((lane // 16) * G + lrow // 5) * 16 + lane % 16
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
    pl = dict(row=row, lane=lane, w_old=wold, w_new=wnew)
    want = AU.planted_expect(rec.x["down"][0, AU.PL_LAYER], pl)
    dy = pr.y["down"][0, AU.PL_LAYER].astype(np.int64) - rec.y["down"][0, AU.PL_LAYER]
    ok_pl = (np.array_equal(pr.x["down"][0, AU.PL_LAYER], rec.x["down"][0, AU.PL_LAYER]) and np.array_equal(dy, want)
             and want.any())
    ok_rs = all(np.array_equal(rr.x[jb][0], rec.x[jb][0]) and np.array_equal(rr.y[jb][0], rec.y[jb][0]) for jb in Hs.JOBS)
    wbuf[off] = 243                                                     # not a valid 5-trit byte
    br = Hs.Recorder(1)
    _, Sb = cs.step(emb(ids[0]), 0, br)
    wbuf[off] = b0
    ok_wbad = Sb.hw_bad > 0
    print(f"  5. planted weight (layer 17 down part 1, engine 2, row {row}, input {lane}, {wold} -> {wnew}): "
          f"{'only that row moved (hi slot ' + str(want[2 * AU.PL_PART * F.H + row]) + ', lo slot ' + str(want[(2 * AU.PL_PART + 1) * F.H + row]) + ')' if ok_pl else 'NOT as expected'}; "
          f"restored identical: {ok_rs}; invalid byte 243 flagged: {ok_wbad}", flush=True)
    ok = ok_tok and ok_full and hw == 0 and ok_prod and ok_rep and ok_pl and ok_rs and ok_wbad
    print(f"  text: {BP.tokenizer().decode(gen)!r}")
    print(f"PC DRY RUN OF THE BITCPM-8B BOARD PROGRAM: {'PASS' if ok else 'FAIL'} ({time.time() - t0:.0f} s)")
    return ok


if __name__ == "__main__":
    sys.exit(0 if main() else 1)
