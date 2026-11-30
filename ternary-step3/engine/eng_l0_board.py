#!/usr/bin/env python3
"""Every ternary matrix of BitNet b1.58 2B4T layer 0 on the KV260's engines (board side; milestone 3 bitstream).

    sudo python3 eng_l0_board.py         (in the unpacked ternary-eng4 package, with l0_all.npz beside it;
                                          the PC runs it with python3 engine/run_l0.py)

l0_all.npz (made on the PC by engine/eng_l0.py) holds, for the 14 tokens of the demo sentence, every matrix's exact
int8 inputs and int32 results, taken from Hugging Face's own layer-0 code with exact integer products. Here the
engines compute all of them and every row is compared:
  fused   - the way a driver would run a layer: q, k and v share their input, so they run as one 3840-row matrix;
            gate and up likewise (13824 rows); then o_proj and down_proj (6912 inputs): 4 runs per token;
  single  - the 7 matrices one by one.
Rows of each run are split equally over the engines; one start signal starts all of them. Engine time comes from the
engines' own counters (max DONE - min START per run, summed over the runs of a token); the host time is the whole
host side in C per run (write the run's configuration registers, copy x in, flush, start all, poll, invalidate, copy y
out), summed. Planted faults: one weight in the gate/up run and one in down_proj (each must change exactly its own
row by exactly the expected amount), one activation of down_proj's input near the end of its 6912 lanes (results
must follow exactly), then everything restored. Saves l0_result.json. Written 19 Nov 2026 (engine milestone 4)."""
import ctypes, json, os, struct, sys, time
import numpy as np
import eng_data as D
import eng_board as E

JOBS = [("qkv", ["q_proj", "k_proj", "v_proj"]), ("o", ["o_proj"]), ("gate_up", ["gate_proj", "up_proj"]),
        ("down", ["down_proj"])]

HOST_C = r"""
#include <stddef.h>
#include <stdint.h>
#include <string.h>
#include <time.h>
static void flush(void *p, size_t n) {          /* DC CIVAC over [p, p + n): see eng_board.py */
    uint64_t ctr;
    __asm__ volatile("mrs %0, ctr_el0" : "=r"(ctr));
    size_t line = (size_t)4 << ((ctr >> 16) & 15);
    uintptr_t a = (uintptr_t)p & ~(uintptr_t)(line - 1), e = (uintptr_t)p + n;
    __asm__ volatile("dsb sy" ::: "memory");
    for (; a < e; a += line) __asm__ volatile("dc civac, %0" :: "r"(a) : "memory");
    __asm__ volatile("dsb sy" ::: "memory");
}
/* One run as a driver would do it: write each engine's configuration (cfg: n * ncfg (offset, value) pairs), copy x in
   and flush it, start all engines (CTRL 0x04 = 2 on engine 0), poll every STATUS (0x08) for done, invalidate the
   results and copy them out. Returns nanoseconds, or -1 if an engine never finishes. */
long run_job(volatile uint32_t **regs, int n, const uint32_t *cfg, int ncfg, void *xdst, const void *xsrc,
             size_t xlen, const void *ysrc, void *ydst, size_t ylen) {
    struct timespec t0, t1;
    clock_gettime(CLOCK_MONOTONIC, &t0);
    for (int e = 0; e < n; e++)
        for (int i = 0; i < ncfg; i++) regs[e][cfg[2 * (e * ncfg + i)] / 4] = cfg[2 * (e * ncfg + i) + 1];
    memcpy(xdst, xsrc, xlen);
    flush(xdst, xlen);
    regs[0][1] = 2;
    for (int e = 0; e < n; e++) {
        long k = 0;
        while (!(regs[e][2] & 2)) if (++k > 200000000L) return -1;
    }
    flush((void *)ysrc, ylen);
    memcpy(ydst, ysrc, ylen);
    clock_gettime(CLOCK_MONOTONIC, &t1);
    return (t1.tv_sec - t0.tv_sec) * 1000000000L + (t1.tv_nsec - t0.tv_nsec);
}
"""
_lib = None


def host_lib(here):
    global _lib
    if _lib is None:
        import subprocess
        so, src = os.path.join(here, "l0host.so"), os.path.join(here, "l0host.c")
        if not (os.path.exists(so) and os.path.exists(src) and open(src).read() == HOST_C):
            open(src, "w").write(HOST_C)
            subprocess.run(["gcc", "-O2", "-shared", "-fPIC", "-o", so, src], check=True)
        _lib = ctypes.CDLL(so)
        _lib.run_job.restype = ctypes.c_long
        _lib.run_job.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_int, ctypes.c_void_p, ctypes.c_int,
                                 ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p, ctypes.c_void_p,
                                 ctypes.c_size_t]
    return _lib


def equal_rows(R, n):
    g = R // D.M
    base, rem = divmod(g, n)
    return [(base + (1 if k < rem else 0)) * D.M for k in range(n)]


class _Rec:
    """Records the register writes Layout.configure makes, so the C path writes exactly the same ones."""
    def __init__(self):
        self.w = []

    def wr(self, off, v):
        self.w.append((off, int(v) & 0xFFFFFFFF))


def run_c(lib, lay, regs, xbuf, x):
    n = len(lay.rows)
    recs = [_Rec() for _ in range(n)]
    lay.configure(recs, xbuf.phys)
    ncfg = len(recs[0].w)
    cfg = np.array([v for r in recs for p in r.w for v in p], dtype=np.uint32)
    lay.ybuf.write(struct.pack("<I", E.MARK) * (lay.ybuf.size // 4))     # not timed
    xb = np.zeros(lay.packs[0][1] * D.L, dtype=np.int8)
    xb[:len(x)] = x
    out = np.empty(n * lay.yregion // 4, dtype="<i4")
    ptrs = (ctypes.c_void_p * n)(*[ctypes.addressof(ctypes.c_char.from_buffer(r.mm)) for r in regs[:n]])
    ns = lib.run_job(ptrs, n, cfg.ctypes.data, ncfg, xbuf.va, xb.ctypes.data, xb.nbytes, lay.ybuf.va,
                     out.ctypes.data, out.nbytes)
    if ns < 0:
        raise RuntimeError("engine did not finish (C host path)")
    yall = out.reshape(n, -1)
    return np.concatenate([yall[e, :lay.rows[e]] for e in range(n)]).astype(np.int64), ns * 1e-9


def run_py(lay, regs, xbuf, x, nbytes):
    """One run through eng_board's Python path: (y, engine ticks, ok-apart-from-values)."""
    lay.configure(regs, xbuf.phys)
    y, span, stats, eq, _ = E.layer(lay, regs, xbuf, x, True)
    hw_ok = all(s["status"] == 2 and s["yerr"] == 0 for s in stats) and sum(s["beats"] for s in stats) == nbytes // 16
    return y, span, hw_ok and eq


def plant(lay, Wj, xbuf, regs, x, ywant, e, lrow, lane, nbytes):
    """Change one weight in engine e's slice (local row lrow, input lane), run, restore. Caught = only that row
    differs, by exactly (w_new - w_old) * x[lane]."""
    data, C, G = lay.packs[e]
    row = sum(lay.rows[:e]) + lrow
    wold = int(Wj[row, lane])
    wnew = 1 if wold != 1 else -1
    c, kk = lane // D.L, lane % D.L
    beat, slot = c * G + lrow // D.M, (lrow % D.M) * D.L + kk
    off = e * lay.region + beat * 16 + (2 * slot) // 8
    sh = (2 * slot) % 8
    b0 = data[beat * 16 + (2 * slot) // 8]
    lay.wbuf.write(bytes([(b0 & ~(3 << sh)) | ((1 if wnew == 1 else 2) << sh)]), off)
    y, _, _ = run_py(lay, regs, xbuf, x, nbytes)
    lay.wbuf.write(bytes([b0]), off)                                     # restore
    diff = np.nonzero(y != ywant)[0].tolist()
    want = (wnew - wold) * int(x[lane])
    caught = diff == [row] and int(y[row] - ywant[row]) == want
    return caught, dict(engine=e, row=row, lane=lane, w_old=wold, w_new=wnew, delta_expected=want, rows_differing=diff[:5],
                        caught=caught)


def main():
    if os.geteuid() != 0:
        sys.exit("Run with sudo (it maps the engine's registers through /dev/mem and reads pagemap).")
    here = os.path.dirname(os.path.abspath(__file__))
    Z = np.load(os.path.join(here, "l0_all.npz"))
    build = json.load(open(os.path.join(here, "build.json")))
    N = int(build.get("engines", 1))
    regs = [E.Regs(E.ENG + k * E.STRIDE) for k in range(N)]
    for k, r in enumerate(regs):
        if r.rd(0x00) != E.IDENT:
            sys.exit(f"engine {k} not found (ID {r.rd(0x00):#x}): is the milestone 3 bitstream loaded? (sudo sh install.sh)")
    mhz = E.measure_mhz(regs[0])
    clock_ok = abs(mhz - build["mhz"]) <= 0.01 * build["mhz"]
    agree, why = E.ticks_agree(regs)
    print(f"BitNet b1.58 2B4T layer 0, all 7 ternary matrices, on {N} engines; clock measured {mhz:.3f} MHz "
          f"(built for {build['mhz']}){'' if clock_ok else ' CLOCK WRONG'}; tick counters agree: {'yes' if agree else 'NO ' + str(why)}")
    T = len(Z["ids"])
    pieces = [str(p) for p in Z["pieces"]]
    jobs = []
    for name, ms in JOBS:
        x = Z[ms[0] + ".x"]
        for m in ms[1:]:
            if not np.array_equal(Z[m + ".x"], x):
                sys.exit(f"{m} and {ms[0]} do not share their input: cannot fuse")
        jobs.append(dict(name=name, mats=ms, w=np.concatenate([Z[m + ".w"] for m in ms]), x=x,
                         y=np.concatenate([Z[m + ".y"] for m in ms], axis=1).astype(np.int64)))
    singles = [dict(name=m, mats=[m], w=Z[m + ".w"], x=Z[m + ".x"], y=Z[m + ".y"].astype(np.int64))
               for _, ms in JOBS for m in ms]
    xbuf = E.DmaBuffer(max(j["w"].shape[1] for j in jobs))
    t0 = time.time()
    for j in jobs + singles:
        j["lay"] = E.Layout(j["w"], equal_rows(j["w"].shape[0], N))
        j["nbytes"] = sum(len(p[0]) for p in j["lay"].packs)
    wtotal = sum(j["nbytes"] for j in jobs)
    print(f"  weights packed and placed in DMA memory ({time.time() - t0:.0f} s): {wtotal:,} bytes per layer "
          f"({sum(j['w'].size for j in jobs):,} ternary weights)")
    use_c = all(hasattr(r, "mm") for r in regs)                          # (not in the PC software model)
    lib = host_lib(here) if use_c else None
    res = dict(date=time.strftime("%Y-%m-%d %H:%M"), engines=N, milestone=4, clock_mhz=round(mhz, 3), clock_ok=clock_ok,
               ticks_agree=agree, transformers=str(Z["transformers"]), tokens=pieces, runs={})
    allok = True
    for group, lst in (("fused", jobs), ("single", singles)):
        for j in lst:
            spans, cns, ok, bad = [], [], True, []
            for t in range(T):
                y, span, hw = run_py(j["lay"], regs, xbuf, j["x"][t], j["nbytes"])
                good = hw and bool(np.array_equal(y, j["y"][t]))
                if use_c:
                    yc, sec = run_c(lib, j["lay"], regs, xbuf, j["x"][t])
                    good &= bool(np.array_equal(yc, j["y"][t]))
                    cns.append(sec * 1e6)
                ok &= good
                spans.append(span / mhz)
                if not good:
                    bad.append((t, np.nonzero(y != j["y"][t])[0][:5].tolist()))
            R, K = j["w"].shape
            rec = dict(rows=R, inputs=K, mats=j["mats"], split=j["lay"].rows, exact=ok, engine_us=[round(s, 2) for s in spans],
                       host_c_us=[round(s, 1) for s in cns], bytes=j["nbytes"], bad=bad[:3])
            res["runs"].setdefault(group, {})[j["name"]] = rec
            allok &= ok
            print(f"  {group:6s} {j['name']:9s} {R:5d} x {K:4d}: {'all ' + str(T) + ' tokens exact' if ok else 'WRONG ' + str(bad[:3])}; "
                  f"engines {np.median(spans):7.1f} us ({j['nbytes'] / (np.median(spans) * 1e-6) / 1e9:5.2f} GB/s)"
                  + (f", host end to end in C {np.median(cns):7.1f} us" if cns else ""))
    # per token: the whole layer's matrices
    for group, lst in (("fused", jobs), ("single", singles)):
        eng = [sum(res["runs"][group][j["name"]]["engine_us"][t] for j in lst) for t in range(T)]
        res[f"{group}_engine_us"] = round(float(np.median(eng)), 1)
        if use_c:
            hc = [sum(res["runs"][group][j["name"]]["host_c_us"][t] for j in lst) for t in range(T)]
            res[f"{group}_host_c_us"] = round(float(np.median(hc)), 1)
    res["gbytes_per_s"] = round(wtotal / (res["fused_engine_us"] * 1e-6) / 1e9, 3)
    print(f"RESULT: layer 0, all 7 matrices, {T} tokens: " + ("every row exact" if allok else "WRONG ROWS"))
    print(f"  per token, all of layer 0's matrices ({sum(j['w'].size for j in jobs) / 1e6:.1f} M weights): engines "
          f"{res['fused_engine_us']} us fused (4 runs, {res['gbytes_per_s']} GB/s), {res['single_engine_us']} us as 7 runs"
          + (f"; host end to end in C {res['fused_host_c_us']} us fused, {res['single_host_c_us']} us as 7 runs" if use_c else ""))

    # planted faults
    t = 1
    res["planted"] = []
    pl_ok = True
    gu, dn = jobs[2], jobs[3]
    x = gu["x"][t]
    lane = int(np.nonzero(x != 0)[0][-1])
    e = 2
    lrow = gu["lay"].rows[e] - 5                                         # near the end of engine 2's slice (up_proj half)
    c1, r1 = plant(gu["lay"], gu["w"], xbuf, regs, x, gu["y"][t], e, lrow, lane, gu["nbytes"])
    xd = dn["x"][t]
    lane2 = int(np.nonzero(xd != 0)[0][-1])                              # a high lane of the 6912
    c2, r2 = plant(dn["lay"], dn["w"], xbuf, regs, xd, dn["y"][t], 3, 7, lane2, dn["nbytes"])
    for name, (c, r) in (("gate_up", (c1, r1)), ("down", (c2, r2))):
        pl_ok &= c
        res["planted"].append(dict(what="weight", run=name, **r))
        print(f"  planted in {name}, engine {r['engine']}: weight [{r['row']}][{r['lane']}] {r['w_old']} -> {r['w_new']}: "
              + (f"caught, only row {r['row']} differs, by exactly {r['delta_expected']}" if c else f"NOT as expected: {r['rows_differing']}"))
    x2 = xd.copy()
    x2[lane2] = -xd[lane2] if xd[lane2] != -128 else 127
    y2, _, hw = run_py(dn["lay"], regs, xbuf, x2, dn["nbytes"])
    want2 = dn["y"][t] + dn["w"][:, lane2].astype(np.int64) * (int(x2[lane2]) - int(xd[lane2]))
    moved = int(np.count_nonzero(want2 != dn["y"][t]))
    c3 = hw and bool(np.array_equal(y2, want2)) and moved > 0
    pl_ok &= c3
    res["planted"].append(dict(what="activation", run="down", lane=lane2, x_old=int(xd[lane2]), x_new=int(x2[lane2]),
                               rows_changed=moved, followed_exactly=c3))
    print(f"  planted: down_proj input {lane2} of 6912 changed {int(xd[lane2])} -> {int(x2[lane2])}: "
          + (f"all engines followed it exactly ({moved} rows changed)" if c3 else "NOT as expected"))
    restored = True
    for j in jobs:
        y, _, hw = run_py(j["lay"], regs, xbuf, j["x"][t], j["nbytes"])
        restored &= hw and bool(np.array_equal(y, j["y"][t]))
    print(f"  restored: {'every run exact again' if restored else 'STILL WRONG'}")
    res["temps_c"] = E.temps()
    res["loadavg_1min"] = float(open("/proc/loadavg").read().split()[0])
    res["ok"] = bool(allok and pl_ok and restored and clock_ok and agree)
    json.dump(res, open(os.path.join(here, "l0_result.json"), "w"), indent=1)
    print("LAYER 0 BOARD RUN: " + ("PASS" if res["ok"] else "FAIL"))
    sys.exit(0 if res["ok"] else 1)


if __name__ == "__main__":
    main()
