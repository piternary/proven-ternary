#!/usr/bin/env python3
"""The ternary engine on the KV260, milestone 3 (board side; numpy + stdlib; run with sudo after install.sh).

    sudo python3 eng_board.py all        whole BitNet layer 0 q_proj (2560 x 2560) for every token of
                                         the demo sentence, checked row by row against the exact
                                         results computed on the PC; planted faults; timing. Saves eng_result.json.

The engines read the activations from DDR themselves (int8, one buffer shared by all engines) and write their
results to DDR as int32 (one 4 KB-aligned region per engine): Python only writes 2560 bytes, starts the engines
with one register write (start all: engine 0's go_out is wired to every engine) and reads 10 KB back. Before
every run the result buffer is filled with a marker, so stale results from an earlier run cannot pass.

With N engines (build.json "engines"; engine i at 0xA000_0000 + i * 64 KB, reading DDR through S_AXI_HP{i}) the
rows are split into slices, one per engine, and the layer is timed with 1, 2, ... N engines on equal slices
(fewer than N: started one by one), then with N engines on slices balanced by measured speed (HP1 and HP2 share
a DDR port). Engine time = max(DONE_TICK) - min(START_TICK), read from the engines' own counters; host time =
Python's wall-clock time from writing x to having y as a numpy array.

Weights, activations and results live in physically contiguous memory from Linux's DMA heap
(/dev/dma_heap/reserved, the board's CMA area; no kernel module), whose physical address is read from
/proc/self/pagemap (root). The CPU cache is flushed (x, weights) or invalidated (y) with DMA_BUF_IOCTL_SYNC:
the HP ports are not cache-coherent. Engine registers: see engine/eng_shell.v. Written 18 Nov 2026."""
import ctypes, fcntl, json, mmap, os, struct, subprocess, sys, time
import numpy as np
import eng_data as D

ENG = 0xA0000000
STRIDE = 0x10000                         # engine i at ENG + i * STRIDE
IDENT = 0x7E2E0003
DMA_HEAP_IOCTL_ALLOC = 0xC0184800        # _IOWR('H', 0, struct dma_heap_allocation_data) (24 bytes)
DMA_BUF_IOCTL_SYNC = 0x40086200          # _IOW('b', 0, struct dma_buf_sync) (8 bytes)
SYNC_READ, SYNC_WRITE, SYNC_END = 1, 2, 4
PAGE = 4096


class Regs:
    def __init__(self, base=ENG, size=0x10000):
        self.fd = os.open("/dev/mem", os.O_RDWR | os.O_SYNC)
        self.mm = mmap.mmap(self.fd, size, mmap.MAP_SHARED, mmap.PROT_READ | mmap.PROT_WRITE, offset=base)
        self.w = memoryview(self.mm).cast("I")          # 32-bit accesses only (AXI-Lite)

    def rd(self, off):
        return self.w[off // 4]

    def wr(self, off, v):
        self.w[off // 4] = int(v) & 0xFFFFFFFF


# Cache maintenance. DMA_BUF_IOCTL_SYNC does nothing on this board for our buffers: the CMA heap only syncs the
# caches for devices attached to the buffer, and none is (measured 18 Nov 2026: activations written by Python
# stayed in the CPU cache and the engines read zeros until 8 MB of other data had pushed them out). So the
# lines are cleaned and invalidated explicitly with DC CIVAC, which Linux allows user programs to run (SCTLR_EL1.UCI).
CACHE_C = r"""
#include <stddef.h>
#include <stdint.h>
void flush_range(void *p, size_t n) {          /* clean + invalidate [p, p + n) to the point of coherency */
    uint64_t ctr;
    __asm__ volatile("mrs %0, ctr_el0" : "=r"(ctr));
    size_t line = (size_t)4 << ((ctr >> 16) & 15);
    uintptr_t a = (uintptr_t)p & ~(uintptr_t)(line - 1), e = (uintptr_t)p + n;
    __asm__ volatile("dsb sy" ::: "memory");
    for (; a < e; a += line) __asm__ volatile("dc civac, %0" :: "r"(a) : "memory");
    __asm__ volatile("dsb sy" ::: "memory");
}

#include <string.h>
#include <time.h>
/* The whole host side of one layer, in C (what a driver would do): copy x into its DMA buffer and flush it, start
   the engines (CTRL at 0x04: 2 = start all through engine 0, 1 = start each), poll each STATUS (0x08) for done,
   invalidate the result buffer and copy it out. Returns nanoseconds, or -1 if an engine never finishes. */
long run_layer(volatile uint32_t **regs, int n, int start_all, void *xdst, const void *xsrc, size_t xlen,
               const void *ysrc, void *ydst, size_t ylen) {
    struct timespec t0, t1;
    clock_gettime(CLOCK_MONOTONIC, &t0);
    memcpy(xdst, xsrc, xlen);
    flush_range(xdst, xlen);
    if (start_all) regs[0][1] = 2;
    else for (int e = 0; e < n; e++) regs[e][1] = 1;
    for (int e = 0; e < n; e++) {
        long k = 0;
        while (!(regs[e][2] & 2)) if (++k > 200000000L) return -1;
    }
    flush_range((void *)ysrc, ylen);
    memcpy(ydst, ysrc, ylen);
    clock_gettime(CLOCK_MONOTONIC, &t1);
    return (t1.tv_sec - t0.tv_sec) * 1000000000L + (t1.tv_nsec - t0.tv_nsec);
}
"""
_flush = None
_lib = None


def flush_range(va, n):
    global _flush
    if _flush is None:
        here = os.path.dirname(os.path.abspath(__file__))
        so, src = os.path.join(here, "cacheflush.so"), os.path.join(here, "cacheflush.c")
        if not (os.path.exists(so) and os.path.exists(src) and open(src).read() == CACHE_C):
            open(src, "w").write(CACHE_C)
            subprocess.run(["gcc", "-O2", "-shared", "-fPIC", "-o", so, src], check=True)
        global _lib
        _lib = ctypes.CDLL(so)
        _flush = _lib.flush_range
        _flush.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
        _lib.run_layer.restype = ctypes.c_long
        _lib.run_layer.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_int, ctypes.c_int, ctypes.c_void_p,
                                   ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t]
    _flush(va, n)


def layer_c(lay, regs, xbuf, x, start_all):
    """layer() with the host side in C (run_layer above). Returns (y, host seconds)."""
    n = len(lay.rows)
    lay.ybuf.write(struct.pack("<I", MARK) * (lay.ybuf.size // 4))      # not timed
    xb = np.zeros(lay.packs[0][1] * D.L, dtype=np.int8)
    xb[:len(x)] = x
    out = np.empty(n * lay.yregion // 4, dtype="<i4")
    ptrs = (ctypes.c_void_p * n)(*[ctypes.addressof(ctypes.c_char.from_buffer(r.mm)) for r in regs[:n]])
    ns = _lib.run_layer(ptrs, n, int(start_all), xbuf.va, xb.ctypes.data, xb.nbytes, lay.ybuf.va,
                        out.ctypes.data, out.nbytes)
    if ns < 0:
        raise RuntimeError("engine did not finish (C host path)")
    yall = out.reshape(n, -1)
    return np.concatenate([yall[e, :lay.rows[e]] for e in range(n)]).astype(np.int64), ns * 1e-9


class DmaBuffer:
    """Physically contiguous buffer from the DMA heap, mapped into this process."""
    def __init__(self, size):
        size = (size + PAGE - 1) // PAGE * PAGE
        for heap in ("/dev/dma_heap/reserved", "/dev/dma_heap/linux,cma"):
            if os.path.exists(heap):
                break
        else:
            sys.exit("no contiguous DMA heap (/dev/dma_heap/reserved)")
        hfd = os.open(heap, os.O_RDWR)
        arg = bytearray(struct.pack("QIIQ", size, 0, os.O_RDWR | os.O_CLOEXEC, 0))
        fcntl.ioctl(hfd, DMA_HEAP_IOCTL_ALLOC, arg, True)
        os.close(hfd)
        self.fd, self.size, self.heap = struct.unpack("QIIQ", bytes(arg))[1], size, heap
        self.mm = mmap.mmap(self.fd, size, mmap.MAP_SHARED, mmap.PROT_READ | mmap.PROT_WRITE)
        va = self.va = ctypes.addressof(ctypes.c_char.from_buffer(self.mm))
        self.write(b"\0" * size)                                    # touch every page
        with open("/proc/self/pagemap", "rb") as f:
            f.seek(va // PAGE * 8)
            ent = struct.unpack(f"{size // PAGE}Q", f.read(size // PAGE * 8))
        if not all(e >> 63 for e in ent):
            sys.exit("DMA buffer pages not present")
        pfn = [e & ((1 << 55) - 1) for e in ent]
        if pfn[0] == 0:
            sys.exit("pagemap gives no physical addresses (run as root)")
        if any(pfn[i] != pfn[0] + i for i in range(len(pfn))):
            sys.exit("DMA buffer is not physically contiguous")
        self.phys = pfn[0] * PAGE

    def sync(self, flags):
        fcntl.ioctl(self.fd, DMA_BUF_IOCTL_SYNC, struct.pack("Q", flags))

    def write(self, data, off=0):
        self.sync(SYNC_WRITE)
        self.mm[off:off + len(data)] = data
        self.sync(SYNC_WRITE | SYNC_END)
        flush_range(self.va + off, len(data))                       # to DDR, before an engine reads it

    def read(self, off, n):
        """Bytes the engine wrote to DDR (the CPU cache is invalidated first)."""
        self.sync(SYNC_READ)
        flush_range(self.va + off, n)                               # drop stale lines: read what the engine wrote
        b = self.mm[off:off + n]
        self.sync(SYNC_READ | SYNC_END)
        return b


def measure_mhz(r, seconds=0.5, repeats=3):
    """The engine's real clock: its free-running TICKS counter (0x30) against the ARM's monotonic clock."""
    out = []
    for _ in range(repeats):
        t0, k0 = time.monotonic(), r.rd(0x30)
        time.sleep(seconds)
        k1, t1 = r.rd(0x30), time.monotonic()
        out.append(((k1 - k0) & 0xFFFFFFFF) / (t1 - t0) / 1e6)
    return sorted(out)[len(out) // 2]


def pl_clock_mhz():
    for p in ("/sys/kernel/debug/clk/pl0_ref/clk_rate", "/sys/kernel/debug/clk/fabric_clk/clk_rate"):
        try:
            return int(open(p).read()) / 1e6
        except (OSError, ValueError):
            pass
    return None


def temps():
    out = []
    root = "/sys/bus/iio/devices"
    for dev in (os.listdir(root) if os.path.isdir(root) else []):
        p = os.path.join(root, dev)
        for f in sorted(os.listdir(p)):
            if f.startswith("in_temp") and f.endswith("_raw"):
                b = f[:-4]
                try:
                    raw = float(open(os.path.join(p, f)).read())
                    sc = float(open(os.path.join(p, b + "_scale")).read())
                    off = float(open(os.path.join(p, b + "_offset")).read()) if os.path.exists(os.path.join(p, b + "_offset")) else 0
                    out.append(round((raw + off) * sc / 1000, 1))
                except (OSError, ValueError):
                    pass
    return out


def sdiff(a, b):
    """a - b for 32-bit tick counters (wrap-around safe)."""
    d = (a - b) & 0xFFFFFFFF
    return d - (1 << 32) if d & 0x80000000 else d


def ticks_agree(regs):
    """All engines count the same clock from the same configuration-time origin: engine k's TICKS, read between
    two reads of engine 0's, must lie between them (else times across engines cannot be compared)."""
    for k, r in enumerate(regs[1:], 1):
        a, b, c = regs[0].rd(0x30), r.rd(0x30), regs[0].rd(0x30)
        if not (0 <= sdiff(b, a) <= sdiff(c, a)):
            return False, (k, a, b, c)
    return True, None


def sdiff(a, b):
    """a - b for 32-bit tick counters (wrap-around safe)."""
    d = (a - b) & 0xFFFFFFFF
    return d - (1 << 32) if d & 0x80000000 else d


def ticks_agree(regs):
    """All engines count the same clock from the same configuration-time origin: engine k's TICKS, read between
    two reads of engine 0's, must lie between them (else times across engines cannot be compared)."""
    for k, r in enumerate(regs[1:], 1):
        a, b, c = regs[0].rd(0x30), r.rd(0x30), regs[0].rd(0x30)
        if not (0 <= sdiff(b, a) <= sdiff(c, a)):
            return False, (k, a, b, c)
    return True, None


def split(Zw, rows):
    """Weights for len(rows) engines: consecutive row slices of the given sizes, each packed in beat order
    and padded to 4 KB."""
    assert sum(rows) == Zw.shape[0] and all(r % D.M == 0 and r // D.M >= 11 for r in rows)
    edges = np.cumsum([0] + list(rows))
    packs = [D.pack_weights(Zw[edges[k]:edges[k + 1]]) for k in range(len(rows))]
    region = (max(len(p[0]) for p in packs) + PAGE - 1) // PAGE * PAGE
    return packs, region


def balanced_rows(R, rates):
    """Row counts (multiples of M) in proportion to each engine's measured speed (beats per clock)."""
    groups = R // D.M
    g = [int(groups * r / sum(rates)) for r in rates]
    for k in sorted(range(len(g)), key=lambda k: -rates[k])[:groups - sum(g)]:
        g[k] += 1
    return [x * D.M for x in g]


MARK = 0x5A5A5A5A                       # fills the result buffer before every run


class Layout:
    """Weights of each engine's row slice in one DMA buffer; a result region per engine in another."""
    def __init__(self, Zw, rows):
        self.rows = list(rows)
        self.packs, self.region = split(Zw, rows)
        self.wbuf = DmaBuffer(self.region * len(rows))
        for e, (data, C, G) in enumerate(self.packs):
            self.wbuf.write(data, e * self.region)
        self.yregion = (max(rows) * 4 + PAGE - 1) // PAGE * PAGE
        self.ybuf = DmaBuffer(self.yregion * len(rows))

    def configure(self, regs, xphys, maxout=16):
        for e, (_, C, G) in enumerate(self.packs):
            r, w, y = regs[e], self.wbuf.phys + e * self.region, self.ybuf.phys + e * self.yregion
            r.wr(0x0C, C); r.wr(0x10, G); r.wr(0x14, w & 0xFFFFFFFF); r.wr(0x18, w >> 32); r.wr(0x28, maxout)
            r.wr(0x3C, 3)                                           # x from DDR, y to DDR
            r.wr(0x40, xphys & 0xFFFFFFFF); r.wr(0x44, xphys >> 32); r.wr(0x48, y & 0xFFFFFFFF); r.wr(0x4C, y >> 32)


def layer(lay, regs, xbuf, x, start_all):
    """One matrix-vector product on len(lay.rows) engines. Returns (y, engine span in ticks, per-engine stats,
    starts equal?, host seconds)."""
    n = len(lay.rows)
    used = regs[:n]
    lay.ybuf.write(struct.pack("<I", MARK) * (lay.ybuf.size // 4))      # not timed: marker, so stale results fail
    xb = np.zeros(lay.packs[0][1] * D.L, dtype=np.int8)
    xb[:len(x)] = x
    t0 = time.perf_counter()
    xbuf.write(xb.tobytes())
    t1 = time.perf_counter()
    if start_all:
        regs[0].wr(0x04, 2)                                         # every engine starts on the same clock
    else:
        for r in used:
            r.wr(0x04, 1)
    for r in used:
        st, k = r.rd(0x08), 0
        while not (st & 2):
            st, k = r.rd(0x08), k + 1
            if k > 2_000_000:
                raise RuntimeError(f"engine did not finish (status {st:#x}, beats {r.rd(0x20)})")
    t2 = time.perf_counter()
    yall = np.frombuffer(lay.ybuf.read(0, n * lay.yregion), dtype="<i4").reshape(n, -1)   # one read for all engines
    y = np.concatenate([yall[e, :lay.rows[e]] for e in range(n)]).astype(np.int64)
    t3 = time.perf_counter()
    stats = [dict(cycles=r.rd(0x1C), beats=r.rd(0x20), status=r.rd(0x08), xcyc=r.rd(0x54), ycyc=r.rd(0x58),
                  yerr=r.rd(0x50)) for r in used]
    ts = [r.rd(0x34) for r in used]
    td = [r.rd(0x38) for r in used]
    span = max(sdiff(d, ts[0]) for d in td) - min(sdiff(s, ts[0]) for s in ts)
    return y, span, stats, len(set(ts)) == 1, dict(x_in=t1 - t0, run=t2 - t1, y_out=t3 - t2, host=t3 - t0)


def main():
    if sys.argv[1:] != ["all"]:
        sys.exit(__doc__)
    if os.geteuid() != 0:
        sys.exit("Run with sudo (it maps the engine's registers through /dev/mem and reads pagemap).")
    here = os.path.dirname(os.path.abspath(__file__))
    Z = np.load(os.path.join(here, "l0_qproj.npz"))
    build = json.load(open(os.path.join(here, "build.json")))
    N = int(build.get("engines", 1))
    regs = [Regs(ENG + k * STRIDE) for k in range(N)]
    for k, r in enumerate(regs):
        ident = r.rd(0x00)
        if ident != IDENT:
            sys.exit(f"engine {k} not found at {ENG + k * STRIDE:#x} (ID {ident:#x}): is the bitstream loaded? (sudo sh install.sh)")
    r = regs[0]
    params = r.rd(0x24)
    mhz = measure_mhz(r)                                    # measured, not assumed
    clock_ok = abs(mhz - build["mhz"]) <= 0.01 * build["mhz"]
    if not clock_ok:
        print(f"CLOCK WRONG: the engine runs at {mhz:.3f} MHz, but it was built and timed for {build['mhz']} MHz")
    print(f"ternary engine x {N} (milestone 3: x and y by DMA, start all): ID {IDENT:#x}, params {params:#010x} "
          f"(M {params >> 28}, L {(params >> 20) & 255}, W {(params >> 16) & 15}, A {(params >> 8) & 255}, "
          f"latency {params & 255}); clock measured {mhz:.3f} MHz (built for {build['mhz']})")
    agree, why = ticks_agree(regs)
    print(f"  tick counters of the {N} engines agree: {'yes' if agree else 'NO ' + str(why)}")
    nbytes = len(Z["packed"].tobytes())
    R = len(Z["w"])
    xbuf = DmaBuffer(PAGE)
    counts = [k for k in (1, 2, 4) if k <= N] + ([N] if N not in (1, 2, 4) else [])
    layouts = {k: Layout(Z["w"], [R // k] * k) for k in counts}
    print(f"  weights: {nbytes} bytes; activations at {xbuf.phys:#x}; all in {xbuf.heap}")
    res = dict(date=time.strftime("%Y-%m-%d %H:%M"), engines=N, milestone=3, clock_mhz=round(mhz, 3), clock_ok=clock_ok,
               pl_clk0_mhz=pl_clock_mhz(), build=build, ticks_agree=agree, scaling=[], tokens=[])
    allok = True
    runs = list(counts) + (["bal"] if N > 1 else [])
    percyc, tokrec = [], {}
    for k in runs:
        if k == "bal":
            cyc = np.median(np.array([[s["cycles"] - s["xcyc"] - s["ycyc"] for s in st] for st in percyc]), axis=0)
            beats = [p[2] * p[1] for p in layouts[N].packs]
            rates = [float(b / c) for b, c in zip(beats, cyc)]
            layouts["bal"] = Layout(Z["w"], balanced_rows(R, rates))
            print(f"  measured weight beats per clock per engine (equal slices): {[round(x, 3) for x in rates]}; "
                  f"balanced rows: {layouts['bal'].rows}")
        lay = layouts[k]
        lay.configure(regs, xbuf.phys)
        n = len(lay.rows)
        start_all = n == N
        spans, hosts, kok, percyc, equal = [], [], True, [], True
        tokrec[k] = []
        for t in range(len(Z["x"])):
            y, span, stats, eq, tm = layer(lay, regs, xbuf, Z["x"][t], start_all)
            ok = (bool(np.array_equal(y, Z["y"][t])) and all(s["status"] == 2 and s["yerr"] == 0 for s in stats)
                  and sum(s["beats"] for s in stats) == nbytes // 16)
            kok &= ok
            equal &= eq or not start_all
            spans.append(span); hosts.append(tm["host"]); percyc.append(stats)
            if n == N:
                bad = np.nonzero(y != Z["y"][t])[0][:5].tolist()
                tokrec[k].append(dict(piece=str(Z["pieces"][t]), exact=ok, span_ticks=span, stats=stats, bad_rows=bad,
                                          **{kk: round(v * 1e6, 1) for kk, v in tm.items()}))
                print(f"  {str(Z['pieces'][t])[:16]:>16}: {'all 2560 rows exact' if ok else 'WRONG rows ' + str(bad)}"
                      f"  engines {span / mhz:.1f} us; host: x in {tm['x_in'] * 1e6:.0f} us, run {tm['run'] * 1e6:.0f} us, "
                      f"y out {tm['y_out'] * 1e6:.0f} us, total {tm['host'] * 1e6:.0f} us")
        us, hus = float(np.median(spans)) / mhz, float(np.median(hosts)) * 1e6
        med = lambda key: [int(v) for v in np.median(np.array([[s[key] for s in st] for st in percyc]), axis=0)]
        res["scaling"].append(dict(engines=n, balanced=k == "bal", rows=lay.rows, start_all=start_all, exact=kok,
                                   us=round(us, 2), host_us=round(hus, 1), gbytes_per_s=round(nbytes / (us * 1e-6) / 1e9, 3),
                                   cycles=med("cycles"), xcyc=med("xcyc"), ycyc=med("ycyc"),
                                   starts_equal=equal if start_all else None))
        label = f"{N} engines, balanced" if k == "bal" else f"{n} engine{'s' if n > 1 else ' '}"
        print(f"  {label}: engines {us:6.1f} us per layer ({nbytes / (us * 1e-6) / 1e9:5.2f} GB/s), host total "
              f"{hus:6.0f} us, {'all 14 tokens exact' if kok else 'NOT EXACT'}"
              + (f", start all: START_TICK {'equal' if equal else 'NOT EQUAL'}" if start_all else ", started one by one"))
        allok &= kok and (equal or not start_all)
    # the faster of equal and balanced slices is used from here on (with all engines starting together the
    # shared-port engines are less slowed than with one-by-one starts, so balancing can lose)
    full = [sc for sc in res["scaling"] if sc["engines"] == N]
    last = min(full, key=lambda sc: sc["us"])
    final = "bal" if last["balanced"] else N
    res["final_split"] = last["rows"]
    res["tokens"] = tokrec[final]
    res["engine_us"], res["host_us"], res["gbytes_per_s"] = last["us"], last["host_us"], last["gbytes_per_s"]
    print(f"RESULT: all {len(Z['x'])} tokens, every one of 2560 rows exact" if allok else "RESULT: WRONG ROWS on the real chip")
    print(f"  engine: {res['engine_us']} us per 2560 x 2560 layer with {N} engines, rows {last['rows']} "
          f"({res['gbytes_per_s']} GB/s of weights from DDR); host end to end {res['host_us']} us")

    # the same layer with the host side in C (as a driver would do it): every token again, exact or not
    lay = layouts[final]
    lay.configure(regs, xbuf.phys)
    c_ok, c_us = True, []
    if all(hasattr(r, "mm") for r in regs):                   # (not in the PC software model)
        for t in range(len(Z["x"])):
            y, sec = layer_c(lay, regs, xbuf, Z["x"][t], True)
            c_ok &= bool(np.array_equal(y, Z["y"][t]))
            c_us.append(sec * 1e6)
        res["host_c_us"] = round(float(np.median(c_us)), 1)
        res["host_c_exact"] = c_ok
        print(f"  host side in C (copy x in, flush, start all, poll, invalidate, copy y out): {res['host_c_us']} us per layer "
              f"end to end, {'all 14 tokens exact' if c_ok else 'NOT EXACT'}")

    # planted faults on the final layout
    lay.configure(regs, xbuf.phys)
    t = 1
    x = Z["x"][t].copy()
    first = np.cumsum([0] + lay.rows)
    lane = int(np.nonzero(x != 0)[0][0])
    res["planted"] = []
    planted_all = True
    for e, (data, C, G) in enumerate(lay.packs):            # one weight in each engine's slice
        lrow = 150 % lay.rows[e]
        row = int(first[e]) + lrow
        wold = int(Z["w"][row, lane])
        wnew = 1 if wold != 1 else -1
        c, kk = lane // D.L, lane % D.L
        beat, slot = c * G + lrow // D.M, (lrow % D.M) * D.L + kk
        off = e * lay.region + beat * 16 + (2 * slot) // 8
        sh = (2 * slot) % 8
        b0 = data[beat * 16 + (2 * slot) // 8]
        lay.wbuf.write(bytes([(b0 & ~(3 << sh)) | ((1 if wnew == 1 else 2) << sh)]), off)
        y, *_ = layer(lay, regs, xbuf, x, N == len(lay.rows))
        lay.wbuf.write(bytes([b0]), off)                            # restore
        diff = np.nonzero(y != Z["y"][t])[0].tolist()
        want = (wnew - wold) * int(x[lane])
        caught = diff == [row] and int(y[row] - Z["y"][t][row]) == want
        planted_all &= caught
        res["planted"].append(dict(what="weight", engine=e, row=row, lane=lane, w_old=wold, w_new=wnew,
                                   rows_differing=diff[:5], caught=caught))
        print(f"  planted in engine {e}'s slice: weight [{row}][{lane}] {wold} -> {wnew}: "
              f"{'caught, only row ' + str(row) + ' differs, by exactly ' + str(want) if caught else 'NOT as expected: ' + str(diff[:5])}")
    # one activation changed in the DDR buffer the engines read: the result must follow it exactly
    x2 = x.copy()
    x2[lane] = -x[lane] if x[lane] != -128 else 127
    y2, *_ = layer(lay, regs, xbuf, x2, N == len(lay.rows))
    want2 = Z["y"][t] + Z["w"][:, lane].astype(np.int64) * (int(x2[lane]) - int(x[lane]))
    moved = int(np.count_nonzero(want2 != Z["y"][t]))
    caught = bool(np.array_equal(y2, want2)) and moved > 0
    planted_all &= caught
    res["planted"].append(dict(what="activation", lane=lane, x_old=int(x[lane]), x_new=int(x2[lane]), rows_changed=moved,
                               engine_followed_exactly=caught))
    print(f"  planted: activation {lane} changed {int(x[lane])} -> {int(x2[lane])} in DDR: "
          + (f"all engines followed it exactly ({moved} rows changed)" if caught else "NOT as expected"))
    y, *_ = layer(lay, regs, xbuf, x, N == len(lay.rows))
    restored = bool(np.array_equal(y, Z["y"][t]))
    print(f"  restored: {'exact again' if restored else 'STILL WRONG'}")

    # this board's ARM CPU on the same product (numpy; float32 uses BLAS). A WEAK baseline: the fair one is
    # bitnet.cpp's 2-bit kernel (engine/cpu_baseline/run_cpu_baseline.py)
    Wf, xf = Z["w"].astype(np.float32), x.astype(np.float32)
    def best(f, n=5):
        ts = []
        for _ in range(n):
            t0 = time.perf_counter(); f(); ts.append(time.perf_counter() - t0)
        return min(ts)
    cpu_f = best(lambda: Wf @ xf)
    res["cpu"] = dict(float32_blas_us=round(cpu_f * 1e6, 1))
    res["temps_c"] = temps()
    res["loadavg_1min"] = float(open("/proc/loadavg").read().split()[0])
    print(f"  numpy float32 on this board's CPU: {cpu_f * 1e6:.0f} us (weak baseline; see the bitnet.cpp comparison)")
    res["ok"] = bool(allok and planted_all and restored and clock_ok and agree and c_ok)
    json.dump(res, open(os.path.join(here, "eng_result.json"), "w"), indent=1)
    print("ENGINE BOARD RUN: " + ("PASS" if res["ok"] else "FAIL"))
    sys.exit(0 if res["ok"] else 1)


if __name__ == "__main__":
    main()
