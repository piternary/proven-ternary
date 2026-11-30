#!/usr/bin/env python3
"""Falcon3-7B-Instruct-1.58bit generating text on the KV260 (7B milestone 1, 20 Nov 2026).

    sudo python3 -B falcon_board.py          (run by falcon/run_falcon.py inside the unpacked ternary-eng5 package)

Same bitstream as BitNet milestone 8 (ternary-eng5: 4 tern_eng5 engines, 2 tokens per pass, + 4 head engines); no
hardware change. All 28 layers' ternary matrices (6.65 G weights, 1332 MB at 5 trits per byte, 224 runs) in DMA
memory; the ARM's part of each token in C (falcon_host.c, the code the PC dry run checked bit for bit against
falcon_np); the untied output layer's int8 copy (403 MB) on the 4 head engines + the certificate + an exact float32
rescore of the candidates from lm_head.bf16 (memory-mapped). Prompt in pairs, then greedy tokens.
Nothing is checked against stored answers here: every product's int8 input and int32 result, the head engines'
sums and the candidate sets are recorded and sent back; the PC recomputes all of them (falcon/audit.py). This script
checks the hardware side of every run (done, no write error, no invalid weight byte, every beat read) and makes two
planted runs (one ternary weight, one output-layer weight changed in DMA memory, then restored).
Saves board_out.npz + falcon_result.json."""
import ctypes, hashlib, json, os, sys, time
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import eng_board as E
import eng_data as D
import eng_model_board as MB
import falcon_np as F
import host as Hs

P_ = ctypes.c_void_p


def sha256_file(path, chunk=1 << 24):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                return h.hexdigest()
            h.update(b)


class View:
    """Run r's weights inside its layer's DMA buffer (offset base)."""
    def __init__(self, buf, base):
        self.buf, self.base, self.phys = buf, base, buf.phys + base

    def byte(self, off):
        return self.buf.mm[self.base + off]

    def write(self, data, off=0):
        self.buf.write(data, self.base + off)


def cma_mib(key="CmaFree"):
    for line in open("/proc/meminfo"):
        if line.startswith(key + ":"):
            return int(line.split()[1]) / 1024
    return 0.0


def drop_page_cache():
    """Clean file pages (e.g. from reading 3.3 GB of model files) sit in the DMA (CMA) area until an allocation moves
    them out; drop them so the allocations do not have to migrate them (nothing is lost: they are copies of files)."""
    os.sync()
    open("/proc/sys/vm/drop_caches", "w").write("1")


def mib_used(bufs):
    """DMA memory our buffers take: each rounded up to the CMA heap's 1 MiB alignment."""
    return sum(-(-b.size // 2 ** 20) for b in bufs)


class Runs:
    """The 224 runs in DMA memory (one buffer per layer = 8 runs of 4 engine regions; 224 separate buffers would lose
    ~46 MiB to the DMA area's 1 MiB alignment), their configuration, result buffers."""
    def __init__(self, meta, regs):
        self.n = meta["engines"]
        self.jobs = meta["jobs5"]
        self.xbuf = E.DmaBuffer(max(j["K"] for j in self.jobs) * D.B5)
        self.wbufs, self.ybufs, self.keep, self.lbufs = [], {}, [], []
        self.regs = regs
        with open(os.path.join(HERE, "eng_w5.bin"), "rb") as f:
            for l in range(F.NL):
                js = [j for j in self.jobs if j["l"] == l]
                a, b = js[0]["offset"], js[-1]["offset"] + js[-1]["region"] * self.n
                assert all(j["offset"] % E.PAGE == 0 for j in js) and b - a == sum(j["region"] * self.n for j in js)
                f.seek(a)
                lb = E.DmaBuffer(b - a)
                lb.write(f.read(b - a))
                self.lbufs.append((lb, a))
            for j in self.jobs:
                lb, a = self.lbufs[j["l"]]
                self.wbufs.append(View(lb, j["offset"] - a))
                yreg = (max(j["G"]) * D.nb5(D.B5) * 16 + E.PAGE - 1) // E.PAGE * E.PAGE
                if yreg not in self.ybufs:
                    self.ybufs[yreg] = E.DmaBuffer(yreg * self.n)

    def fill(self, c, keep):
        c.emulate = 0
        ptrs = (P_ * self.n)(*[ctypes.addressof(ctypes.c_char.from_buffer(r.mm)) for r in self.regs[:self.n]])
        keep.append(ptrs)
        c.regs, c.xbuf = ctypes.cast(ptrs, P_), self.xbuf.va
        for r, j in enumerate(self.jobs):
            yreg = (max(j["G"]) * D.nb5(D.B5) * 16 + E.PAGE - 1) // E.PAGE * E.PAGE
            yb = self.ybufs[yreg]
            cfg = []
            for e in range(self.n):
                w, y, xp = self.wbufs[r].phys + e * j["region"], yb.phys + e * yreg, self.xbuf.phys
                cfg += [0x0C, j["C"], 0x10, j["G"][e], 0x14, w & 0xFFFFFFFF, 0x18, w >> 32, 0x28, 16, 0x3C, 3,
                        0x40, xp & 0xFFFFFFFF, 0x44, xp >> 32, 0x48, y & 0xFFFFFFFF, 0x4C, y >> 32, 0x5C, 1]
            a = np.array(cfg, dtype=np.uint32)
            keep.append(a)
            c.cfg[r], c.ncfg[r] = a.ctypes.data, len(cfg) // (2 * self.n)
            c.ybuf[r], c.ystride[r] = yb.va, yreg // 4


def main():
    if os.geteuid() != 0:
        sys.exit("Run with sudo (engine registers through /dev/mem, pagemap).")
    t0 = time.time()
    meta = json.load(open(os.path.join(HERE, "meta.json")))
    build = json.load(open(os.path.join(HERE, "build.json")))
    if not build.get("eng5") or int(build.get("engines", 0)) != meta["engines"]:
        sys.exit("needs the milestone 8 package (ternary-eng5, 4 engines)")
    regs = [E.Regs(E.ENG + k * E.STRIDE) for k in range(meta["engines"])]
    for k, r in enumerate(regs):
        if r.rd(0x00) != MB.ENG5_ID:
            sys.exit(f"engine {k} not found (ID {r.rd(0x00):#x}): is ternary-eng5 loaded? (sudo sh install.sh)")
    mhz = E.measure_mhz(regs[0])
    clock_ok = abs(mhz - build["mhz"]) <= 0.01 * build["mhz"]
    agree, why = E.ticks_agree(regs)
    print(f"Falcon3-7B-Instruct-1.58bit, all 28 layers, on {meta['engines']} engines + the ARM; clock measured {mhz:.3f} "
          f"MHz (built for {build['mhz']}){'' if clock_ok else ' CLOCK WRONG'}; tick counters agree: "
          f"{'yes' if agree else 'NO ' + str(why)}", flush=True)
    for f, k in (("eng_w5.bin", "eng_w5_sha256"), ("head_w.bin", "head_w_bin_sha256"), ("head.npz", "head_npz_sha256"),
                 ("params.npz", "params_npz_sha256"), ("embed.bf16", "embed_bf16_sha256"),
                 ("lm_head.bf16", "lm_head_bf16_sha256")):
        if sha256_file(os.path.join(HERE, f)) != meta[k]:
            sys.exit(f"{f} does not match meta.json (SHA-256)")
    print(f"  SHA-256 of eng_w5.bin, head_w.bin, head.npz, params.npz, embed.bf16, lm_head.bf16 checked "
          f"({time.time() - t0:.0f} s)", flush=True)
    t1 = time.time()
    drop_page_cache()
    cma_total, cma_free0 = cma_mib("CmaTotal"), cma_mib("CmaFree")
    runs = Runs(meta, regs)
    print(f"  {meta['eng_w5_bytes'] / 1e6:.0f} MB of ternary weights (5 per byte) in DMA memory as {len(runs.jobs)} runs "
          f"({time.time() - t1:.0f} s)", flush=True)
    Z = dict(np.load(os.path.join(HERE, "params.npz")))
    ids, ngen, stop = [int(i) for i in Z.pop("ids")], int(Z.pop("ngen")), [int(s) for s in Z.pop("stop")]
    maxlen = len(ids) + ngen
    lib = Hs.build_lib(HERE)
    cs = Hs.CStep(lib, meta, Z, maxlen, runs.fill)
    mlib = MB.host_lib()                                  # run_job, head_cert, logits_rows (milestones 6-8, unchanged)
    emb_mm = np.memmap(os.path.join(HERE, "embed.bf16"), dtype="<u2", mode="r").reshape(F.VOCAB, F.H)
    lmh_mm = np.memmap(os.path.join(HERE, "lm_head.bf16"), dtype="<u2", mode="r").reshape(F.VOCAB, F.H)
    t1 = time.time()
    # CmaFree is not what is left for us (file pages also sit in the CMA area and are moved out on allocation): count it
    # from the total, the system's own use at start (cma_total - cma_free0 right after dropping the page cache) and ours
    ours = mib_used([b for b, _ in runs.lbufs] + [runs.xbuf] + list(runs.ybufs.values()))
    free = cma_total - (cma_total - cma_free0) - ours
    fr = Hs.head_split(free, F.VOCAB, F.H, len(meta["head_rows"]))
    for a in sys.argv[1:]:
        if a.startswith("--head-fpga-rows="):                          # testing: force a split
            fr = [int(a.split("=")[1])] * len(meta["head_rows"])
    if fr == []:
        sys.exit(f"DMA (CMA) memory left after the ternary weights: {free:.0f} MiB, too little even for a split output "
                 f"layer (needs > {Hs.HEAD_MARGIN_MIB + 8 + 4 * 2048 * F.H / 2 ** 20:.0f} MiB): raise cma= (see run_falcon.py --check)")
    head = MB.Head(dict(vocab=F.VOCAB, hidden=F.H, head_rows=meta["head_rows"]), mlib, lmh_mm, mhz, ram_copy=False,
                   fpga_rows=fr)
    print(f"  output layer: {head.F * head.K / 1e6:.0f} MB of int8 rows on {head.n} head engines (rows per engine "
          f"{head.rows}), {head.Va * head.K / 1e6:.0f} MB ({head.Va} rows) on the ARM at the same time (DMA memory free "
          f"after the ternary weights: {free:.0f} MiB; {time.time() - t1:.0f} s); certified argmax + exact float32 "
          f"rescore from lm_head.bf16", flush=True)

    def emb(tok):
        return Hs.bf16_rows(emb_mm, tok)

    hrec = []

    def pick(h):
        nxt, hi = head.pick(h)
        hrec.append(dict(xq=hi["_xq"], scal=hi["_scal"], cand=hi["_cand"], S=hi["_S"]))
        return nxt, {k: v for k, v in hi.items() if not k.startswith("_")}

    def log(rr):
        line = (f"  pos {rr['pos']:2d} token {rr['token']:6d}: {1e3 * rr['step_s']:6.1f} ms (engines "
                f"{rr['ticks'] / mhz * 1e-3:5.1f}, host C {1e3 * rr['host_c_s']:5.1f}, rest of the layers "
                f"{1e3 * rr['glue_s']:5.1f})")
        if "next" in rr:
            line += (f" + output layer {1e3 * rr['head_total_s']:5.1f} ms -> {rr['next']} [head engines "
                     f"{1e3 * rr['head_engine_s']:.1f} ms, ARM rows {1e3 * rr['head_arm_s']:.1f} ms, {rr['ncand']} candidates]")
        if rr["batched"] == 2:
            line += " [2 tokens per pass: half the pair's time]"
        if rr["hw_bad"] or rr.get("head_hw_bad"):
            line += " HW ERROR"
        print(line, flush=True)

    # warm-up of the output layer's file pages and threads (not timed): one rescore row
    head.pick(Hs.bf16_rows(lmh_mm, 2075))           # h = one output row: that row wins clearly (few candidates)
    rec = Hs.Recorder(maxlen)
    gen, H, per = Hs.generate(cs, emb, ids, ngen, stop, rec, pick, log)
    T = len(ids) + len(gen) - 1
    hw_ok = all(not r["hw_bad"] and not r.get("head_hw_bad") for r in per)

    # planted ternary weight: layer 17, down part 1 (run 17*8 + 6), engine 2, local row 100, last non-zero lane
    r = 17 * Hs.NRUN + 6
    j = runs.jobs[r]
    x0 = rec.x["down"][0, 17, j["c0"]:j["c1"]]
    lane = int(np.nonzero(x0)[0][-1])
    e, lrow = 2, 100
    G = j["G"][e]
    off = e * j["region"] + ((lane // 16) * G + lrow // 5) * 16 + lane % 16
    mdig = lrow % 5
    wb = runs.wbufs[r]
    b0 = wb.byte(off)
    code = (b0 // 3 ** mdig) % 3
    wold = {0: 0, 1: 1, 2: -1}[code]
    wnew = 1 if wold != 1 else -1
    wb.write(bytes([b0 + ((1 if wnew == 1 else 2) - code) * 3 ** mdig]), off)
    pr = Hs.Recorder(1)
    _, S1 = cs.step(emb(ids[0]), 0, pr)
    wb.write(bytes([b0]), off)
    rr_ = Hs.Recorder(1)
    _, S2 = cs.step(emb(ids[0]), 0, rr_)
    row = sum(j["rows"][:e]) + lrow
    want = (wnew - wold) * int(x0[lane])
    dy = pr.y["down"][0, 17].astype(np.int64) - rec.y["down"][0, 17]
    self_pl = (np.array_equal(pr.x["down"][0, 17], rec.x["down"][0, 17]) and np.nonzero(dy)[0].tolist() == [F.H + row]
               and int(dy[F.H + row]) == want)
    self_rs = all(np.array_equal(rr_.x[jb][0], rec.x[jb][0]) and np.array_equal(rr_.y[jb][0], rec.y[jb][0])
                  for jb in Hs.JOBS)
    hw_ok &= not S1.hw_bad and not S2.hw_bad
    print(f"  planted: layer 17 down part 1 weight [{row}][{j['c0'] + lane}] {wold} -> {wnew} on engine {e}: "
          + ("only that row moved, by exactly " + str(want) if self_pl else "NOT as expected")
          + f"; restored: {'identical to the main run' if self_rs else 'DIFFERENT'}", flush=True)

    # planted output-layer weight: head engine 3, local row 1000, last lane with a non-zero activation
    xq0 = hrec[0]["xq"]
    hl = int(np.nonzero(xq0)[0][-1])
    pe, hrow = head.n - 1, 1000
    hoff = hrow * head.K + hl
    qold = int(np.frombuffer(head.wbufs[pe].mm, np.int8, 1, hoff)[0])
    qnew = qold - 50 if qold > -78 else qold + 50
    head.wbufs[pe].write(np.int8(qnew).tobytes(), hoff)
    head.sums(xq0)
    S_pl = head.S()
    head.wbufs[pe].write(np.int8(qold).tobytes(), hoff)
    head.sums(xq0)
    S_rs = head.S()
    prow = int(head.r0[pe] + hrow)
    dS = S_pl - hrec[0]["S"]
    hwant = (qnew - qold) * int(xq0[hl])
    head_pl = np.nonzero(dS)[0].tolist() == [prow] and int(dS[prow]) == hwant
    head_rs = np.array_equal(S_rs, hrec[0]["S"])
    print(f"  planted (output layer): int8 weight [{prow}][{hl}] {qold} -> {qnew} on head engine {pe}: "
          + ("only that row moved, by exactly " + str(hwant) if head_pl else "NOT as expected")
          + f"; restored: {'identical' if head_rs else 'DIFFERENT'}", flush=True)

    gp = [p for p in per if "next" in p and p["pos"] > len(ids) - 1]          # generated positions (one per pass)
    pp = [p for p in per if p["pos"] < len(ids) - 1]                          # prompt positions (pairs)
    ms = lambda v: round(1e3 * float(np.mean(v)), 2)
    res = dict(milestone="7B-1", model="Falcon3-7B-Instruct-1.58bit", mhz=mhz, clock_ok=clock_ok, ticks_agree=agree,
               prompt_tokens=len(ids), generated=gen, hw_ok=bool(hw_ok),
               per_prompt_token_ms=ms([p["step_s"] for p in pp]),
               prompt_engines_ms=round(float(np.mean([p["ticks"] for p in pp])) / mhz * 1e-3, 2),
               per_generated_token_ms=ms([p["step_s"] + p["head_total_s"] for p in gp]),
               layers_ms=ms([p["step_s"] for p in gp]), engines_ms=round(float(np.mean([p["ticks"] for p in gp])) / mhz * 1e-3, 2),
               host_c_ms=ms([p["host_c_s"] for p in gp]), rest_ms=ms([p["glue_s"] for p in gp]),
               output_layer_ms=ms([p["head_total_s"] for p in gp]), head_engines_ms=ms([p["head_engine_s"] for p in gp]),
               head_arm_ms=ms([p["head_arm_s"] for p in gp]), head_rows_fpga=head.rows, head_rows_arm=head.Va,
               cma_free_after_weights_mib=round(free, 1),
               cert_ms=ms([p["cert_s"] for p in gp]), quant_ms=ms([p["quant_s"] for p in gp]),
               rescore_ms=ms([p["rescore_s"] for p in gp]), candidates=[p["ncand"] for p in per if "next" in p],
               planted=dict(layer=17, run=r, engine=e, row=row, lane=j["c0"] + lane, w_old=wold, w_new=wnew,
                            delta_expected=want, self_check=bool(self_pl), restored_identical=bool(self_rs)),
               planted_head=dict(engine=pe, row=prow, lane=hl, q_old=qold, q_new=qnew, delta_expected=hwant,
                                 self_check=bool(head_pl), restored_identical=bool(head_rs)),
               per=[{k: v for k, v in p.items() if isinstance(v, (int, float, str, list))} for p in per])
    res["tokens_per_s"] = round(1000.0 / res["per_generated_token_ms"], 2)
    json.dump(res, open(os.path.join(HERE, "falcon_result.json"), "w"), indent=1)
    np.savez(os.path.join(HERE, "board_out.npz"), ids=np.array(ids), gen=np.array(gen), H=H[:T + 1],
             **{f"x_{k}": v[:T + 1] for k, v in rec.x.items()}, **{f"y_{k}": v[:T + 1] for k, v in rec.y.items()},
             **{f"px_{k}": v for k, v in pr.x.items()}, **{f"py_{k}": v for k, v in pr.y.items()},
             **{f"rx_{k}": v for k, v in rr_.x.items()}, **{f"ry_{k}": v for k, v in rr_.y.items()},
             head_xq=np.stack([h_["xq"] for h_ in hrec]), head_scal=np.array([h_["scal"] for h_ in hrec]),
             head_S=np.stack([h_["S"] for h_ in hrec]), head_cand=np.array([c for h_ in hrec for c in h_["cand"]]),
             head_ncand=np.array([len(h_["cand"]) for h_ in hrec]), head_S_planted=S_pl, head_S_restored=S_rs,
             planted=json.dumps(res["planted"]), planted_head=json.dumps(res["planted_head"]))
    print(f"RESULT: prompt {len(ids)} tokens, {len(gen)} generated: {gen}")
    print(f"  per prompt token: {res['per_prompt_token_ms']} ms (engines {res['prompt_engines_ms']}); per generated "
          f"token: {res['per_generated_token_ms']} ms = layers {res['layers_ms']} (engines {res['engines_ms']}, host C "
          f"{res['host_c_ms']}, rest {res['rest_ms']}) + output layer {res['output_layer_ms']} (head engines "
          f"{res['head_engines_ms']}, ARM rows {res['head_arm_ms']} at the same time, certificate {res['cert_ms']}, quantise {res['quant_ms']}, rescore "
          f"{res['rescore_ms']}) -> {res['tokens_per_s']} tokens/s")
    print(f"FALCON BOARD RUN: DONE, hardware checks {'ok' if hw_ok and clock_ok and agree else 'FAILED'} (the PC audit decides)")


if __name__ == "__main__":
    main()
