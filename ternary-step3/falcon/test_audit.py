#!/usr/bin/env python3
"""Test of falcon/audit.py before any board run (7B milestone 1, 20 Nov 2026).

    PYTHONPATH=~/.local/lib/ternary-demo python3 falcon/test_audit.py

Builds a stand-in board_out.npz exactly as falcon_board.py lays it out, but with the PC engine emulation (falcon_host.c
emulate=1 on the packed bytes) and the certified output layer computed on the PC; the planted ternary run is real
(a byte of the packed weights changed and restored); the planted output-layer sums are made from the exact sums.
Then: the audit must PASS on it, and FAIL on each corrupted copy: one product result + 1, one head sum + 1, one
candidate dropped, one recorded token changed, one recorded activation moved by 1."""
import json, os, sys, time
import numpy as np
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(HERE, "falcon"))
sys.path.insert(0, os.path.join(HERE, "engine"))
import falcon_np as F
import host as Hs
import lm_head as LH
import audit as AU

DATA = os.path.join(HERE, "falcon", "data")
OUT = os.path.join(HERE, "falcon", "build", "test_audit")


def make():
    meta = json.load(open(os.path.join(DATA, "meta.json")))
    Z = dict(np.load(os.path.join(DATA, "params.npz")))
    ids, ngen, stop = [int(i) for i in Z.pop("ids")], int(Z.pop("ngen")), [int(s) for s in Z.pop("stop")]
    ngen = 8                                               # shorter run: the audit logic is what is tested
    wbuf = np.fromfile(os.path.join(DATA, "eng_w5.bin"), np.uint8)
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
    emb = lambda tok: Hs.bf16_rows(emb_mm, tok)
    hrec = []

    def pick(h):
        xq, s, rmax, h1 = LH.quant_x(h)
        S = (q8 @ xq.astype(np.float64)).astype(np.int64)
        A, U, cand = LH.certify(S, PH["e"], PH["dmax"], PH["q1"], PH["M"], s, rmax, h1, F.H)
        tok = int(cand[int(np.argmax(LH.f32_logits(LMH[cand], h)))])
        hrec.append(dict(xq=xq, scal=(s, rmax, h1), cand=cand.astype(np.int32), S=S))
        return tok, {}
    rec = Hs.Recorder(maxlen)
    gen, H, per = Hs.generate(cs, emb, ids, ngen, stop, rec, pick, log=lambda rr: None)
    T = len(ids) + len(gen) - 1
    # planted ternary weight, as falcon_board.py
    r = 17 * Hs.NRUN + 6
    j = meta["jobs5"][r]
    x0 = rec.x["down"][0, 17, j["c0"]:j["c1"]]
    lane = int(np.nonzero(x0)[0][-1])
    e, lrow = 2, 100
    off = j["offset"] + e * j["region"] + ((lane // 16) * j["G"][e] + lrow // 5) * 16 + lane % 16
    mdig, b0 = lrow % 5, int(wbuf[off])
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
    planted = dict(layer=17, run=r, engine=e, row=row, lane=j["c0"] + lane, w_old=wold, w_new=wnew,
                   delta_expected=(wnew - wold) * int(x0[lane]))
    xq0 = hrec[0]["xq"]
    hl = int(np.nonzero(xq0)[0][-1])
    prow = 3 * 32768 + 1000
    qold = int(q8[prow, hl])
    qnew = qold - 50 if qold > -78 else qold + 50
    S_pl = hrec[0]["S"].copy()
    S_pl[prow] += (qnew - qold) * int(xq0[hl])
    planted_head = dict(engine=3, row=prow, lane=hl, q_old=qold, q_new=qnew, delta_expected=(qnew - qold) * int(xq0[hl]))
    os.makedirs(OUT, exist_ok=True)
    path = os.path.join(OUT, "board_out.npz")
    D = dict(ids=np.array(ids), gen=np.array(gen), H=H[:T + 1],
             **{f"x_{k}": v[:T + 1] for k, v in rec.x.items()}, **{f"y_{k}": v[:T + 1] for k, v in rec.y.items()},
             **{f"px_{k}": v for k, v in pr.x.items()}, **{f"py_{k}": v for k, v in pr.y.items()},
             **{f"rx_{k}": v for k, v in rr.x.items()}, **{f"ry_{k}": v for k, v in rr.y.items()},
             head_xq=np.stack([h["xq"] for h in hrec]), head_scal=np.array([h["scal"] for h in hrec]),
             head_S=np.stack([h["S"] for h in hrec]), head_cand=np.concatenate([h["cand"] for h in hrec]),
             head_ncand=np.array([len(h["cand"]) for h in hrec]), head_S_planted=S_pl, head_S_restored=hrec[0]["S"].copy(),
             planted=json.dumps(planted), planted_head=json.dumps(planted_head))
    np.savez(path, **D)
    return path, D


def main():
    t0 = time.time()
    path, D = make()
    print(f"  stand-in board output made ({time.time() - t0:.0f} s); generated {D['gen'].tolist()}", flush=True)
    ok_good, _ = AU.audit(path, log=lambda s: print("   " + s, flush=True))
    bad_cases = []

    def corrupt(name, f):
        C = {k: (v.copy() if isinstance(v, np.ndarray) else v) for k, v in D.items()}
        f(C)
        p = os.path.join(OUT, f"bad_{name}.npz")
        np.savez(p, **C)
        ok, _ = AU.audit(p, log=lambda s: None)
        bad_cases.append((name, not ok))
        print(f"  corrupted copy '{name}': audit {'FAILS as it must' if not ok else 'PASSES (WRONG)'}", flush=True)

    corrupt("product+1", lambda C: C["y_down"].__setitem__((30, 5, 2000), C["y_down"][30, 5, 2000] + 1))
    corrupt("headsum+1", lambda C: C["head_S"].__setitem__((2, 4242), C["head_S"][2, 4242] + 1))
    corrupt("candidate_dropped", lambda C: (C.__setitem__("head_cand", C["head_cand"][1:]),
                                            C["head_ncand"].__setitem__(0, C["head_ncand"][0] - 1)))
    corrupt("token_changed", lambda C: C["gen"].__setitem__(3, C["gen"][3] + 1))
    corrupt("activation+1", lambda C: C["x_o"].__setitem__((10, 3, 100), np.int8(min(int(C["x_o"][10, 3, 100]) + 1, 127))))
    ok = ok_good and all(b for _, b in bad_cases)
    print(f"AUDIT TEST: {'PASS' if ok else 'FAIL'} (good run passes: {ok_good}; corrupted copies caught: "
          f"{sum(b for _, b in bad_cases)}/{len(bad_cases)}) ({time.time() - t0:.0f} s)")
    return ok


if __name__ == "__main__":
    sys.exit(0 if main() else 1)
