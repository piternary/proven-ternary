#!/usr/bin/env python3
"""Where BitCPM-8B's time goes on the KV260 (profiling only; 21 Nov 2026).

    sudo python3 -B bc_prof.py          (run by `bitcpm/run_bitcpm.py --profile` in the unpacked package)

Same set-up and the same generation as bc_board.py (same prompt, same 20 tokens), with bc_host.c's phase timers read
after every generated token, and side measurements: RAM headroom, the output layer's rescore cold vs warm, the ARM's
int8 rows with and without the head engines running, a plain memory-read rate. Writes nothing but prof_result.json."""
import ctypes, json, os, sys, time
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import eng_board as E
import eng_model_board as MB
import bc_np as F
import bc_hostlib as Hs
import bc_board as BB

PH = ["norm", "quant16", "qkv deq+rope", "attention", "o deq+residual", "gate_up deq+SiLU", "down deq+residual",
      "record copies", "run prep (cfg, y memset/flush, x copy)", "engine wait", "status registers", "result unpack"]


def meminfo():
    m = {}
    for line in open("/proc/meminfo"):
        k, v = line.split(":")
        m[k] = int(v.split()[0]) // 1024
    rss = int(open("/proc/self/statm").read().split()[1]) * os.sysconf("SC_PAGE_SIZE") // 2 ** 20
    return dict(avail=m["MemAvailable"], free=m["MemFree"], cma_free=m["CmaFree"], rss=rss)


def main():
    if os.geteuid() != 0:
        sys.exit("Run with sudo.")
    for a in sys.argv[1:]:                     # e.g. --spin=infinite: OpenMP workers keep spinning between regions
        if a.startswith("--spin="):
            os.environ["GOMP_SPINCOUNT"] = a.split("=", 1)[1]
    print(f"GOMP_SPINCOUNT={os.environ.get('GOMP_SPINCOUNT', '(default)')}", flush=True)
    meta = json.load(open(os.path.join(HERE, "meta.json")))
    build = json.load(open(os.path.join(HERE, "build.json")))
    regs = [E.Regs(E.ENG + k * E.STRIDE) for k in range(meta["engines"])]
    if any(r.rd(0x00) != MB.ENG5_ID for r in regs):
        sys.exit("ternary-eng5 not loaded")
    mhz = E.measure_mhz(regs[0])
    BB.drop_page_cache()
    cma_free0 = BB.cma_mib("CmaFree")
    m0 = meminfo()
    runs = BB.Runs(meta, regs)
    Z = dict(np.load(os.path.join(HERE, "params.npz")))
    ids, ngen, stop = [int(i) for i in Z.pop("ids")], int(Z.pop("ngen")), [int(s) for s in Z.pop("stop")]
    maxlen = len(ids) + ngen
    lib = Hs.build_lib(HERE)
    lib.prof_get.argtypes, lib.prof_reset.argtypes = [ctypes.c_void_p], []
    cs = Hs.CStep(lib, meta, Z, maxlen, runs.fill)
    mlib = MB.host_lib()
    emb_mm = np.memmap(os.path.join(HERE, "embed.bf16"), dtype="<u2", mode="r").reshape(F.VOCAB, F.H)
    lmh_mm = np.memmap(os.path.join(HERE, "lm_head.bf16"), dtype="<u2", mode="r").reshape(F.VOCAB, F.H)
    import mmap as mmap_
    for m_ in (emb_mm, lmh_mm):
        m_._mmap.madvise(mmap_.MADV_RANDOM)
    free = cma_free0 - BB.mib_used([b for b, _ in runs.lbufs] + [runs.xbuf] + list(runs.ybufs.values()))
    fr = Hs.head_split(free, F.VOCAB, F.H, len(meta["head_rows"]))
    head = MB.Head(dict(vocab=F.VOCAB, hidden=F.H, head_rows=meta["head_rows"]), mlib, lmh_mm, mhz, ram_copy=False,
                   fpga_rows=fr)
    head.pick(Hs.bf16_rows(lmh_mm, 2075))
    rec = Hs.Recorder(maxlen)
    BB.drop_page_cache()
    m1 = meminfo()
    print(f"RAM (MiB): before set-up available {m0['avail']}, free {m0['free']}; after set-up + records available "
          f"{m1['avail']}, free {m1['free']}, this process {m1['rss']}; CMA free {m1['cma_free']}; head rows per engine "
          f"{head.rows}, ARM rows {head.Va}", flush=True)

    prof = np.zeros(len(PH), np.int64)
    buf = np.zeros(len(PH), np.int64)
    heads, steps, hs = [], [], []

    def pick(h):
        nxt, info = head.pick(h)
        heads.append(info)
        hs.append(h.copy())
        return nxt, {k: v for k, v in info.items() if not k.startswith("_")}

    def log(rr):
        if rr["pos"] >= len(ids):                       # generated positions (their own step)
            lib.prof_get(buf.ctypes.data)
            prof[:] += buf
            steps.append(rr)
        lib.prof_reset()

    lib.prof_reset()
    gen, H, per = Hs.generate(cs, lambda t: Hs.bf16_rows(emb_mm, t), ids, ngen, stop, rec, pick, log)
    n = len(steps)
    ms = lambda v: 1e3 * float(np.mean(v))
    print(f"generated {len(gen)} tokens (same as the audited run: "
          f"{gen == [59351, 3097, 1629, 18514, 6391, 1358, 2189, 1379, 3259, 3756, 2351, 5157, 1571, 2661, 59342, 1525, 59320, 59349, 59500, 59384]})")
    print(f"per generated token (mean of {n}): step {ms([s['step_s'] for s in steps]):.1f} ms; phases in the C step:")
    for name, v in zip(PH, prof):
        print(f"  {name:42s} {v / n / 1e6:7.2f} ms")
    print(f"  {'sum of phases':42s} {prof.sum() / n / 1e6:7.2f} ms")
    hh = heads[1:]
    for k in ("quant_s", "head_host_s", "head_engine_s", "head_arm_s", "cert_s", "rescore_s", "head_total_s"):
        print(f"  output layer {k:28s} {ms([x[k] for x in hh]):7.2f} ms")

    # rescore cold vs warm: the same candidate rows again (now in the page cache)
    t = []
    for x, h in zip(hh, hs[1:]):
        c = np.ascontiguousarray(x["_cand"], dtype=np.int32)
        out = np.zeros(len(c), np.float32)
        hc = np.ascontiguousarray(h, dtype=np.float32)
        t0 = time.perf_counter()
        mlib.logits_rows(head.Eb.ctypes.data, hc.ctypes.data,
                         c.ctypes.data, len(c), out.ctypes.data, F.H)
        t.append(time.perf_counter() - t0)
    print(f"  rescore again on the same rows (warm page cache): {ms(t):.3f} ms (cold in the run: "
          f"{ms([x['rescore_s'] for x in hh]):.2f} ms); single-candidate positions: {sum(x['ncand'] == 1 for x in hh)}/{len(hh)}")

    # rescore from cold storage, done right: rows never touched in this process (pages the run mapped stay cached even
    # after drop_caches), fresh random rows for each method, as many per position as the run's candidate sets
    import mmap, threading
    fd = os.open(os.path.join(HERE, "lm_head.bf16"), os.O_RDONLY)
    rowb = F.H * 2
    used = set(int(r) for x in heads for r in x["_cand"]) | {2075}
    rng = np.random.default_rng(11)
    pool = np.array([r for r in rng.permutation(F.VOCAB)[:4000] if r not in used], np.int32)
    sizes = [len(x["_cand"]) for x in hh]
    hsets = [np.ascontiguousarray(h, dtype=np.float32) for h in hs[1:]]
    pos = [0]

    def take(k):
        r = np.sort(pool[pos[0]:pos[0] + k]); pos[0] += k
        return np.ascontiguousarray(r, dtype=np.int32)

    def pread_rows(c, nthreads=1):
        rows = np.empty((len(c), F.H), "<u2")
        def work(ii):
            for i in ii:
                os.preadv(fd, [memoryview(rows[i]).cast("B")], int(c[i]) * rowb)
        parts = [list(range(len(c)))[k::nthreads] for k in range(nthreads)]
        th = [threading.Thread(target=work, args=(pp,)) for pp in parts[1:]]
        for t_ in th: t_.start()
        work(parts[0])
        for t_ in th: t_.join()
        return rows

    for name in ("mmap default", "mmap MADV_RANDOM", "pread, 1 thread", "pread, 4 threads"):
        mm = mmap.mmap(fd, 0, mmap.MAP_SHARED, mmap.PROT_READ)
        if name == "mmap MADV_RANDOM":
            mm.madvise(mmap.MADV_RANDOM)
        Em = np.frombuffer(mm, dtype="<u2").reshape(F.VOCAB, F.H)
        t = []
        for k, h in zip(sizes, hsets):
            c = take(k)
            out = np.zeros(len(c), np.float32)
            t0 = time.perf_counter()
            if name.startswith("pread"):
                rows = pread_rows(c, 4 if "4" in name else 1)
                mlib.logits_rows(rows.ctypes.data, h.ctypes.data, np.arange(len(c), dtype=np.int32).ctypes.data,
                                 len(c), out.ctypes.data, F.H)
            else:
                mlib.logits_rows(Em.ctypes.data, h.ctypes.data, c.ctypes.data, len(c), out.ctypes.data, F.H)
            t.append(time.perf_counter() - t0)
        del Em
        mm.close()
        print(f"  rescore of untouched rows ({sum(sizes)} rows over {len(sizes)} positions), {name:17s}: mean "
              f"{ms(t):6.2f} ms, max {1e3 * max(t):6.2f} ms", flush=True)
    t0 = time.perf_counter()
    whole = np.fromfile(os.path.join(HERE, "lm_head.bf16"), dtype="<u2")
    tl = time.perf_counter() - t0
    print(f"  reading all of lm_head.bf16 into RAM ({whole.nbytes / 1e6:.0f} MB): {tl:.1f} s; RAM then available "
          f"{meminfo()['avail']} MiB", flush=True)
    del whole
    os.close(fd)

    # ARM rows alone (engines idle), and a plain read of the same bytes
    xq = hh[-1]["_xq"]
    t = []
    for _ in range(5):
        S = np.empty(head.Va, np.int64)
        x16 = np.ascontiguousarray(xq, dtype="<i2")
        t0 = time.perf_counter()
        mlib.head_arm(head.qa.ctypes.data, x16.ctypes.data, S.ctypes.data, head.Va, head.K)
        t.append(time.perf_counter() - t0)
    print(f"  ARM int8 rows alone ({head.Va} x {head.K}, {head.Va * head.K / 1e6:.0f} MB): median "
          f"{1e3 * float(np.median(t)):.1f} ms = {head.Va * head.K / float(np.median(t)) / 1e9:.2f} GB/s")
    a = head.qa.view(np.uint64)
    t = []
    for _ in range(3):
        t0 = time.perf_counter()
        a.sum()
        t.append(time.perf_counter() - t0)
    print(f"  numpy read of the same bytes (1 core): {head.Va * head.K / min(t) / 1e9:.2f} GB/s")
    m2 = meminfo()
    print(f"RAM at the end (MiB): available {m2['avail']}, free {m2['free']}, this process {m2['rss']}")
    json.dump(dict(phases=dict(zip(PH, (prof / n / 1e6).round(3).tolist())), n=n, mem=[m0, m1, m2],
                   head={k: ms([x[k] for x in hh]) for k in ("quant_s", "head_engine_s", "head_arm_s", "cert_s",
                                                            "rescore_s", "head_total_s")},
                   step_ms=ms([s["step_s"] for s in steps])), open(os.path.join(HERE, "prof_result.json"), "w"), indent=1)
    print("PROFILE DONE")


if __name__ == "__main__":
    main()
