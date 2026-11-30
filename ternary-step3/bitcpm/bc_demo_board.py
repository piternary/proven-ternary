"""Live demo on the KV260: BitCPM-CANN-8B answers question after question (21 Nov 2026).

    sudo python3 -B -u bc_demo_board.py MAXLEN      (started by bitcpm/bc_demo.py on the PC, over ssh)

The same set-up as bc_board.py (clock + tick check, SHA-256 of every file, ternary weights in DMA memory as 192 runs,
output layer split between head engines and the ARM, certified argmax), using its helpers, then a loop on stdin:
    Q <max_new> <token ids ...>   -> one line "TOK <id> <ms>" per generated token, then "DONE <json>"
    QUIT (or end of input)        -> exit (DMA memory is freed when the process ends)
Each question starts again at position 0 (no conversation memory). Rotary tables for MAXLEN positions come from
demo_rope.npz (the PC checked that its first rows equal params.npz's). No per-run records (the audited run is
bc_board.py): the C step writes every position's records into one reused row."""
import json, mmap, os, sys, time
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import bc_board as B
import eng_board as E
import eng_model_board as MB
import bc_np as F
import bc_hostlib as Hs


def say(kind, msg):
    print(f"{kind} {msg}", flush=True)


def probe(sizes):
    """Can these DMA buffers be allocated right now? Allocates them, then releases them explicitly (unmap + close:
    a dropped DmaBuffer keeps its memory while its file descriptor is open)."""
    got = []
    try:
        for n in sizes:
            got.append(E.DmaBuffer(n))
        return True
    except OSError:
        return False
    finally:
        for b in got:
            b.mm.close()
            os.close(b.fd)


def choose_split(free_mib, n):
    """CmaFree under-counts (pages of running programs inside the DMA area can be moved out on demand), so splits
    from larger to smaller are PROBED: the largest that really allocates (with 8 MiB more left over) wins, down to the
    audited run's own estimate (16 MiB margin). Returns (True, rows per head engine), (True, None) if every row fits
    on the engines (the package's own split), or (False, None)."""
    best = Hs.head_split(free_mib, F.VOCAB, F.H, n)
    if best is None:
        return True, None
    for extra in (96, 64, 48, 32, 16, 0):
        fr = Hs.head_split(free_mib + extra, F.VOCAB, F.H, n)
        if not fr:
            continue
        yreg = ((max(fr) + 1) // 2 * 16 + E.PAGE - 1) // E.PAGE * E.PAGE
        if probe([r * F.H for r in fr] + [F.H * 2, yreg * n, 8 * 2 ** 20]):
            say("LOG", f"output layer: {fr[0]} rows per head engine fit (DMA estimate {free_mib:.0f} MiB + {extra})")
            return True, fr
    return (True, best) if best else (False, None)


def setup(maxlen):
    if os.geteuid() != 0:
        sys.exit("ERR run with sudo")
    t0 = time.time()
    meta = json.load(open(os.path.join(HERE, "meta.json")))
    build = json.load(open(os.path.join(HERE, "build.json")))
    if not build.get("eng5") or int(build.get("engines", 0)) != meta["engines"]:
        say("ERR", "needs the milestone 8 package (ternary-eng5, 4 engines)")
        sys.exit(1)
    regs = [E.Regs(E.ENG + k * E.STRIDE) for k in range(meta["engines"])]
    for k, r in enumerate(regs):
        if r.rd(0x00) != MB.ENG5_ID:
            say("ERR", f"engine {k} not found: is ternary-eng5 loaded?")
            sys.exit(1)
    mhz = E.measure_mhz(regs[0])
    agree, why = E.ticks_agree(regs)
    if abs(mhz - build["mhz"]) > 0.01 * build["mhz"] or not agree:
        say("ERR", f"clock {mhz:.3f} MHz (built for {build['mhz']}), tick counters agree: {agree} {why}")
        sys.exit(1)
    say("LOG", f"engine clock measured {mhz:.3f} MHz, tick counters agree")
    for f, k in (("eng_w5.bin", "eng_w5_sha256"), ("head_w.bin", "head_w_bin_sha256"), ("head.npz", "head_npz_sha256"),
                 ("params.npz", "params_npz_sha256"), ("embed.bf16", "embed_bf16_sha256"),
                 ("lm_head.bf16", "lm_head_bf16_sha256")):
        if B.sha256_file(os.path.join(HERE, f)) != meta[k]:
            say("ERR", f"{f} does not match meta.json (SHA-256)")
            sys.exit(1)
    say("LOG", f"SHA-256 of all model files checked ({time.time() - t0:.0f} s)")
    t1 = time.time()
    B.drop_page_cache()
    cma_free0 = B.cma_mib("CmaFree")
    runs = B.Runs(meta, regs)
    say("LOG", f"{meta['eng_w5_bytes'] / 1e6:.0f} MB of ternary weights in DMA memory ({time.time() - t1:.0f} s)")
    Z = dict(np.load(os.path.join(HERE, "params.npz")))
    stop = [int(s) for s in Z.pop("stop")]
    for k in ("ids", "ngen"):
        Z.pop(k)
    R = np.load(os.path.join(HERE, "demo_rope.npz"))
    n0 = Z["cos"].shape[0]
    if R["cos"].shape[0] < maxlen or not (np.array_equal(R["cos"][:n0], Z["cos"]) and np.array_equal(R["sin"][:n0], Z["sin"])):
        say("ERR", "demo_rope.npz does not extend params.npz's rotary tables")
        sys.exit(1)
    Z["cos"], Z["sin"] = R["cos"][:maxlen], R["sin"][:maxlen]
    lib = Hs.build_lib(HERE)
    cs = Hs.CStep(lib, meta, Z, maxlen, runs.fill)
    mlib = MB.host_lib()
    emb_mm = np.memmap(os.path.join(HERE, "embed.bf16"), dtype="<u2", mode="r").reshape(F.VOCAB, F.H)
    lmh_mm = np.memmap(os.path.join(HERE, "lm_head.bf16"), dtype="<u2", mode="r").reshape(F.VOCAB, F.H)
    for m_ in (emb_mm, lmh_mm):
        m_._mmap.madvise(mmap.MADV_RANDOM)
    free = cma_free0 - B.mib_used([b for b, _ in runs.lbufs] + [runs.xbuf] + list(runs.ybufs.values()))
    fits, fr = choose_split(free, len(meta["head_rows"]))
    if not fits:
        say("ERR", f"no output-layer split fits in the DMA memory left (estimate {free:.0f} MiB)")
        sys.exit(1)
    head = MB.Head(dict(vocab=F.VOCAB, hidden=F.H, head_rows=meta["head_rows"]), mlib, lmh_mm, mhz, ram_copy=False,
                   fpga_rows=fr)
    say("LOG", f"output layer: {head.n} head engines x {head.rows[0]} rows + {head.Va} rows on the ARM; certified argmax")
    head.pick(Hs.bf16_rows(lmh_mm, 2075))           # warm-up, as bc_board.py
    rec = Hs.Recorder(1)                             # one reused row: the C step needs somewhere to write
    B.drop_page_cache()
    # keep everything the C code points into alive for the whole session: the DMA buffers (runs), the engine register
    # mappings (regs) and the libraries. As locals of this function they would be freed on return, unmapping memory
    # the C step still uses (segmentation fault on the first token, found 22 Nov 2026).
    cs.alive = (runs, regs, lib, mlib, emb_mm, lmh_mm)
    info = dict(engines=meta["engines"], mhz=mhz, weights_mb=meta["eng_w5_bytes"] / 1e6, maxlen=maxlen,
                head_rows=head.rows, arm_rows=head.Va, setup_s=time.time() - t0)
    return cs, head, emb_mm, stop, rec, info


def answer(cs, head, emb_mm, stop, rec, ids, max_new, maxlen):
    if not ids or len(ids) + max_new > maxlen:
        return dict(error=f"{len(ids)} + {max_new} tokens is more than {maxlen} positions")
    feed, gen, i = list(ids), [], 0
    prompt_s, gen_s, hw_bad, ncand_max = 0.0, 0.0, False, 0
    while True:
        ta = time.perf_counter()
        h, S = cs.step(Hs.bf16_rows(emb_mm, feed[i]), i, rec, row=0)
        hw_bad |= bool(S.hw_bad)
        if i >= len(ids) - 1:
            nxt, hi = head.pick(h)
            hw_bad |= bool(hi.get("head_hw_bad"))
            ncand_max = max(ncand_max, int(hi["ncand"]))
            dt = time.perf_counter() - ta
            gen_s += dt
            print(f"TOK {nxt} {1e3 * dt:.1f}", flush=True)
            gen.append(nxt)
            if nxt in stop or len(gen) >= max_new:
                break
            feed.append(nxt)
        else:
            prompt_s += time.perf_counter() - ta
        i += 1
    return dict(n=len(gen), gen_ms=1e3 * gen_s / len(gen), prompt_ms=1e3 * prompt_s / max(1, len(ids) - 1),
                hw_bad=hw_bad, ncand_max=ncand_max, positions=i + 1)


def main():
    maxlen = int(sys.argv[1]) if len(sys.argv) > 1 else 1024
    cs, head, emb_mm, stop, rec, info = setup(maxlen)
    print("READY " + json.dumps(info), flush=True)
    for line in sys.stdin:
        parts = line.split()
        if not parts or parts[0] == "QUIT":
            break
        if parts[0] != "Q" or len(parts) < 3:
            print("ERR expected: Q <max_new> <token ids>", flush=True)
            continue
        res = answer(cs, head, emb_mm, stop, rec, [int(t) for t in parts[2:]], int(parts[1]), maxlen)
        print("DONE " + json.dumps(res), flush=True)


if __name__ == "__main__":
    main()
