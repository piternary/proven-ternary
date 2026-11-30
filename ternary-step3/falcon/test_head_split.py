#!/usr/bin/env python3
"""PC test of the board-side changes for the board's DMA (CMA) limit (7B milestone 1, 20 Nov 2026).

    python3 falcon/test_head_split.py

The KV260's boot layout caps the DMA area at ~1616 MiB, less than the ternary weights + every int8 output-layer row
(~1700 MiB). So falcon_board.py now (1) puts each layer's 8 runs in one DMA buffer (View) and (2) splits the output
layer: the head engines take sum(fpga_rows) rows, the ARM the rest while they run (eng_model_board.Head fpga_rows,
C run_job_arm). This test runs that board code on the PC with stand-in hardware: DMA buffers are anonymous memory with
made-up physical addresses; the stand-in engines read exactly what the configuration registers point at; head_cert
and logits_rows are numpy versions with the C's segment addressing (S + i * seg_stride[i]).
Checks:
  runs     every run's configured weight address (per engine) holds exactly that run's bytes of eng_w5.bin
  split    on the 24 real generated positions (ref.npz hN): with the split (cma=1600M: 4 x 19968 rows on the engines, 51208
           on the ARM) and without it: S == q8 @ xq exactly for all 131080 rows, same candidate sets, same token, == the
           reference run's token
  planted  a changed int8 weight on head engine 3 (local row 1000, as falcon_board) moves only that row of S
  NEGATIVE CONTROLS (must be caught): the ARM segment placed one row off; the engines given the wrong row offset"""
import ctypes, json, mmap, os, sys, time
import numpy as np
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(HERE, "falcon"))
sys.path.insert(0, os.path.join(HERE, "engine"))
DATA = os.path.join(HERE, "falcon", "data")
import eng_board as E_real
import lm_head as LH
import falcon_np as F
import host as Hs


class FakeE:
    """Stand-in for eng_board: DmaBuffer with a made-up physical address; Regs that answer the head engine ID."""
    ENG, STRIDE, PAGE = E_real.ENG, E_real.STRIDE, E_real.PAGE
    mem = {}                                     # phys -> buffer
    next_phys = [0x10000000]

    class DmaBuffer:
        def __init__(self, size):
            self.size = size
            self.mm = mmap.mmap(-1, max(size, 1))
            self.va = ctypes.addressof(ctypes.c_char.from_buffer(self.mm))
            self.phys = FakeE.next_phys[0]
            FakeE.next_phys[0] += (size + (1 << 20) - 1) // (1 << 20) * (1 << 20)      # 1 MiB aligned, like the CMA heap
            FakeE.mem[self.phys] = self

        def write(self, data, off=0):
            self.mm[off:off + len(data)] = data

    class Regs:
        def __init__(self, base, size=0x10000):
            self.mm = mmap.mmap(-1, size)

        def rd(self, off):
            return 0x7E2E8001

    @staticmethod
    def at(phys, n):
        for p, b in FakeE.mem.items():
            if p <= phys and phys + n <= p + b.size:
                return np.frombuffer(b.mm, np.uint8, n, phys - p)
        raise KeyError(hex(phys))


def u32(ptr, n):
    return np.ctypeslib.as_array(ctypes.cast(ptr, ctypes.POINTER(ctypes.c_uint32)), (n,))


class FakeLib:
    """The C functions Head calls, in numpy, reading what the registers/pointers say (not Head's Python fields)."""
    def __init__(self, K):
        self.K = K
        self.arm_shift = 0                   # negative control: ARM rows written one row off
        self.row_shift = 0                   # negative control: engines read from the wrong row

    def _engines(self, n, cfg, ncfg, xptr, out, ylen, st):
        c = u32(cfg, 2 * n * ncfg).reshape(n, ncfg, 2)
        x = np.ctypeslib.as_array(ctypes.cast(xptr, ctypes.POINTER(ctypes.c_int16)), (self.K,)).astype(np.int64)
        o = np.ctypeslib.as_array(ctypes.cast(out, ctypes.POINTER(ctypes.c_int64)), (ylen // 8,))
        s = u32(st, 5 * n)
        for e in range(n):
            reg = {int(a): int(v) for a, v in c[e]}
            assert reg[0x0C] == self.K // 16
            rows, w = reg[0x10], reg[0x14] | reg[0x18] << 32
            q = FakeE.at(w + self.row_shift * self.K, rows * self.K).view(np.int8).reshape(rows, self.K)
            o[e * (ylen // n // 8): e * (ylen // n // 8) + rows] = q.astype(np.int64) @ x
            s[5 * e: 5 * e + 5] = [2, rows * self.K // 16, 0, 0, 0]

    def run_job(self, ptrs, n, cfg, ncfg, xbuf, xptr, xlen, ybuf, out, ylen, st):
        self._engines(n, cfg, ncfg, xptr, out, ylen, st)
        return 1000

    def run_job_arm(self, ptrs, n, cfg, ncfg, xbuf, xptr, xlen, ybuf, out, ylen, st, qa, xa, Sa, Va, K, arm_ns):
        self._engines(n, cfg, ncfg, xptr, out, ylen, st)
        q = np.ctypeslib.as_array(ctypes.cast(qa, ctypes.POINTER(ctypes.c_int8)), (Va * K,)).reshape(Va, K)
        x = np.ctypeslib.as_array(ctypes.cast(xa, ctypes.POINTER(ctypes.c_int16)), (K,)).astype(np.int64)
        o = np.ctypeslib.as_array(ctypes.cast(Sa + 8 * self.arm_shift, ctypes.POINTER(ctypes.c_int64)), (Va,))
        o[:] = q.astype(np.int64) @ x
        ctypes.cast(arm_ns, ctypes.POINTER(ctypes.c_long))[0] = 500
        return 1000

    def head_cert(self, S, nseg, seg_rows, seg_stride, e, dmax, q1, M, s, rmax, h1, g, cand, maxc):
        rows = np.ctypeslib.as_array(ctypes.cast(seg_rows, ctypes.POINTER(ctypes.c_int32)), (nseg,))
        strd = np.ctypeslib.as_array(ctypes.cast(seg_stride, ctypes.POINTER(ctypes.c_int32)), (nseg,))
        parts = [np.ctypeslib.as_array(ctypes.cast(S + 8 * i * int(strd[i]), ctypes.POINTER(ctypes.c_int64)),
                                       (int(rows[i]),)).copy() for i in range(nseg)]
        Sall = np.concatenate(parts)
        V = len(Sall)
        arr = lambda p: np.ctypeslib.as_array(ctypes.cast(p, ctypes.POINTER(ctypes.c_double)), (V,))
        A, U, c = LH.certify(Sall, arr(e), arr(dmax), arr(q1), arr(M), s, rmax, h1, self.K)
        if len(c) > maxc:
            return -1
        np.ctypeslib.as_array(ctypes.cast(cand, ctypes.POINTER(ctypes.c_int32)), (len(c),))[:] = c
        return len(c)

    def logits_rows(self, Eb, h, cand, n, Fout, K):
        c = np.ctypeslib.as_array(ctypes.cast(cand, ctypes.POINTER(ctypes.c_int32)), (n,)).copy()
        hv = np.ctypeslib.as_array(ctypes.cast(h, ctypes.POINTER(ctypes.c_float)), (K,))
        np.ctypeslib.as_array(ctypes.cast(Fout, ctypes.POINTER(ctypes.c_float)), (n,))[:] = \
            LH.f32_logits(Hs.bf16_rows(self.Eb, c), hv)


def main():
    t0 = time.time()
    import eng_model_board as MB
    import falcon_board as FB
    MB.E = FB.E = FakeE
    meta = json.load(open(os.path.join(DATA, "meta.json")))
    # falcon_board/Head read their files from their own folder (the package on the board): point them at falcon/data
    MB.HERE = FB.HERE = DATA
    ok = True

    # 1. per-layer DMA buffers: every run's configured addresses hold that run's bytes
    regs = [FakeE.Regs(0) for _ in range(meta["engines"])]
    runs = FB.Runs(meta, regs)
    c = Hs.Ctx()
    keep = []
    runs.fill(c, keep)
    wfile = np.memmap(os.path.join(DATA, "eng_w5.bin"), np.uint8, mode="r")
    bad = 0
    for r, j in enumerate(meta["jobs5"]):
        cf = u32(c.cfg[r], 2 * runs.n * c.ncfg[r]).reshape(runs.n, -1, 2)
        for e in range(runs.n):
            reg = {int(a): int(v) for a, v in cf[e]}
            w = reg[0x14] | reg[0x18] << 32
            got = FakeE.at(w, j["region"])
            bad += not np.array_equal(got, wfile[j["offset"] + e * j["region"]: j["offset"] + (e + 1) * j["region"]])
    print(f"  runs: {len(meta['jobs5'])} runs x {runs.n} engines in {len(runs.lbufs)} layer buffers; configured weight "
          f"address holds the run's own bytes: {'all' if bad == 0 else f'{bad} WRONG'} ({time.time() - t0:.0f} s)", flush=True)
    ok &= bad == 0
    pv = runs.wbufs[17 * Hs.NRUN + 6]
    b = pv.byte(12345)
    pv.write(bytes([(b + 1) % 243]), 12345)
    j = meta["jobs5"][17 * Hs.NRUN + 6]
    moved = int(wfile[j["offset"] + 12345]) != pv.byte(12345) and pv.buf.mm[pv.base + 12345] == pv.byte(12345)
    pv.write(bytes([b]), 12345)
    print(f"  planted-weight path (View.byte / View.write on layer 17 down part 1): {'ok' if moved else 'WRONG'}")
    ok &= moved
    del runs, keep
    FakeE.mem.clear()

    # 2. output layer with and without the split, on the reference run's generated positions
    ref = np.load(os.path.join(DATA, "ref.npz"))
    ids, genN, hN = [int(i) for i in ref["ids"]], [int(t) for t in ref["genN"]], ref["hN"]
    lmh = np.memmap(os.path.join(DATA, "lm_head.bf16"), dtype="<u2", mode="r").reshape(F.VOCAB, F.H)
    q8 = np.fromfile(os.path.join(DATA, "head_w.bin"), np.int8).reshape(F.VOCAB, F.H)
    lib = FakeLib(F.H)
    lib.Eb = lmh
    split = Hs.head_split(1600 - 1316 - 8, F.VOCAB, F.H, 4)
    hm = dict(vocab=F.VOCAB, hidden=F.H, head_rows=meta["head_rows"])
    Hsplit = MB.Head(hm, lib, lmh, 250.0, ram_copy=False, fpga_rows=split)
    Hfull = MB.Head(hm, lib, lmh, 250.0, ram_copy=False)
    print(f"  split for cma=1600M: {split} rows per head engine, {Hsplit.Va} rows on the ARM ({time.time() - t0:.0f} s)",
          flush=True)
    pos = list(range(len(ids) - 1, len(ids) - 1 + len(genN)))
    n_ok = 0
    for g, p in enumerate(pos):
        h = hN[p]
        t1, i1 = Hsplit.pick(h)
        S1 = i1["_S"]
        t2, i2 = Hfull.pick(h)
        Sx = q8.astype(np.int64) @ i1["_xq"].astype(np.int64)
        good = (np.array_equal(S1, Sx) and np.array_equal(i2["_S"], Sx) and np.array_equal(i1["_cand"], i2["_cand"])
                and t1 == t2 == genN[g])
        n_ok += good
    print(f"  {len(pos)} real positions: S exact on all {F.VOCAB} rows, same candidates, same token, == reference: "
          f"{n_ok}/{len(pos)} ({time.time() - t0:.0f} s)", flush=True)
    ok &= n_ok == len(pos)

    # 3. planted head weight on engine 3 (as falcon_board)
    xq0 = Hsplit.pick(hN[pos[0]])[1]["_xq"]
    S0 = Hsplit.S().copy()
    hl = int(np.nonzero(xq0)[0][-1])
    pe, hrow = Hsplit.n - 1, 1000
    off = hrow * Hsplit.K + hl
    qold = int(np.frombuffer(Hsplit.wbufs[pe].mm, np.int8, 1, off)[0])
    qnew = qold - 50 if qold > -78 else qold + 50
    Hsplit.wbufs[pe].write(np.int8(qnew).tobytes(), off)
    Hsplit.sums(xq0)
    dS = Hsplit.S() - S0
    prow = int(Hsplit.r0[pe] + hrow)
    pl = np.nonzero(dS)[0].tolist() == [prow] and int(dS[prow]) == (qnew - qold) * int(xq0[hl])
    Hsplit.wbufs[pe].write(np.int8(qold).tobytes(), off)
    Hsplit.sums(xq0)
    rs = np.array_equal(Hsplit.S(), S0)
    print(f"  planted head weight engine {pe} row {prow}: only that row moved by the predicted amount: {pl}; restored: {rs}")
    ok &= pl and rs

    # 4. negative controls: the checks above must notice layout mistakes
    h = hN[pos[3]]
    caught = []
    for name, attr in (("ARM rows one row off", "arm_shift"), ("engines read one row late", "row_shift")):
        setattr(lib, attr, 1)
        try:
            t, i = Hsplit.pick(h)
            Sx = q8.astype(np.int64) @ i["_xq"].astype(np.int64)
            caught.append(not np.array_equal(i["_S"], Sx))
        except Exception:
            caught.append(True)
        setattr(lib, attr, 0)
        print(f"  NEGATIVE CONTROL ({name}): {'caught' if caught[-1] else 'NOT CAUGHT'}")
    ok &= all(caught)
    print(f"HEAD SPLIT TEST: {'PASS' if ok else 'FAIL'} ({time.time() - t0:.0f} s)")
    return ok


if __name__ == "__main__":
    sys.exit(0 if main() else 1)
