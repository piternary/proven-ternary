"""Shared by the PC dry run (falcon/pc_check.py) and the board run: the C library (falcon_host.c), its Ctx, the
records, and the generation loop (prompt in pairs, then one token at a time, certified output layer).
numpy only (the board has numpy 1.21). Written 20 Nov 2026 (7B milestone 1)."""
import ctypes, json, os, subprocess, sys, time
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import falcon_np as F

P_ = ctypes.c_void_p
NRUN = 8
NR = F.NL * NRUN
JOBS = [j for j, _ in F.JOBS]
KX = {"qkv": F.H, "o": F.H, "gate_up": F.H, "down": F.FF}                       # recorded x per job
RY = {"qkv": F.NH * F.HD + 2 * F.NKV * F.HD, "o": F.H, "gate_up": 2 * F.FF, "down": 3 * F.H}   # recorded y per job


class Ctx(ctypes.Structure):
    _fields_ = [("n", ctypes.c_int), ("maxlen", ctypes.c_int), ("emulate", ctypes.c_int), ("regs", P_), ("xbuf", P_),
                ("cfg", P_ * NR), ("ncfg", ctypes.c_int * NR), ("ybuf", P_ * NR), ("ystride", ctypes.c_int * NR),
                ("rows", (ctypes.c_int * 4) * NR), ("G", (ctypes.c_int * 4) * NR), ("C", ctypes.c_int * NR),
                ("beats", ctypes.c_long * NR), ("wemu", P_ * NR), ("region", ctypes.c_long * NR),
                ("in_ln", P_), ("post_ln", P_), ("final_norm", P_), ("ws", P_), ("cosT", P_), ("sinT", P_),
                ("K", P_), ("V", P_)]


class Stats(ctypes.Structure):
    _fields_ = [(k, ctypes.c_long) for k in ("ns", "ticks", "runs", "hw_bad", "first_bad", "glue_ns")]


def build_lib(outdir):
    src = os.path.join(HERE, "falcon_host.c")
    so = os.path.join(outdir, "falconhost.so")
    if not os.path.exists(so) or os.path.getmtime(so) < os.path.getmtime(src):
        subprocess.run(["gcc", "-O3", "-fopenmp", "-ffp-contract=off", "-shared", "-fPIC", "-o", so, src, "-lm"],
                       check=True)
    lib = ctypes.CDLL(so)
    lib.step.restype = lib.step2.restype = lib.ctx_size.restype = ctypes.c_int
    lib.step.argtypes = [P_, P_, ctypes.c_int, P_, P_, P_, P_]
    lib.step2.argtypes = [P_, P_, P_, ctypes.c_int, P_, P_, P_, P_, P_]
    if lib.ctx_size() != ctypes.sizeof(Ctx):
        sys.exit(f"Ctx layout differs between C ({lib.ctx_size()}) and Python ({ctypes.sizeof(Ctx)})")
    return lib


class Recorder:
    """x / y of every product, per position (row t), touched at start-up (page faults outside the timed step)."""
    def __init__(self, T):
        self.x = {j: np.zeros((T, F.NL, KX[j]), np.int8) for j in JOBS}
        self.y = {j: np.zeros((T, F.NL, RY[j]), np.int32) for j in JOBS}
        for d in (self.x, self.y):
            for v in d.values():
                v.fill(0)

    def ptrs(self, t, ntok):
        xp = (P_ * (4 * ntok))(*[self.x[j][t + b].ctypes.data for b in range(ntok) for j in JOBS])
        yp = (P_ * (4 * ntok))(*[self.y[j][t + b].ctypes.data for b in range(ntok) for j in JOBS])
        return xp, yp


class CStep:
    """The C token step with its Ctx. `engine` fills the product side: for the PC, emulate=1 + wemu pointers into the
    packed weight file; for the board, the DMA runs (filled by the board script)."""
    def __init__(self, lib, meta, P, maxlen, fill_engine):
        self.lib, self.keep = lib, []
        c = Ctx()
        c.n, c.maxlen = meta["engines"], maxlen
        jobs = meta["jobs5"]
        if len(jobs) != NR:
            sys.exit(f"meta.json has {len(jobs)} runs, expected {NR}")
        for r, j in enumerate(jobs):
            want = ["qkv", "o", "gate_up", "gate_up", "gate_up", "down", "down", "down"][r % NRUN]
            if j["l"] != r // NRUN or j["job"] != want:
                sys.exit(f"run {r} is layer {j['l']} {j['job']}, expected layer {r // NRUN} {want}")
            for e in range(c.n):
                c.rows[r][e], c.G[r][e] = j["rows"][e], j["G"][e]
            c.C[r], c.beats[r], c.region[r] = j["C"], j["nbytes"] // 16, j["region"]
        fill_engine(c, self.keep)

        def arr(a):
            a = np.ascontiguousarray(a, dtype=np.float32)
            self.keep.append(a)
            return a.ctypes.data
        c.in_ln = arr([P[f"norm.{l}.input_layernorm"] for l in range(F.NL)])
        c.post_ln = arr([P[f"norm.{l}.post_attention_layernorm"] for l in range(F.NL)])
        c.final_norm = arr(P["final_norm"])
        mats = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
        c.ws = arr([[P[f"ws.{l}.{m}"] for m in mats] for l in range(F.NL)])
        c.cosT, c.sinT = arr(P["cos"][:maxlen]), arr(P["sin"][:maxlen])
        self.K = np.zeros((F.NL, F.NKV, maxlen, F.HD), np.float32)
        self.V = np.zeros_like(self.K)
        self.K.fill(0), self.V.fill(0)
        c.K, c.V = self.K.ctypes.data, self.V.ctypes.data
        self.c = c

    def step(self, emb, t, rec):
        S = Stats()
        h = np.empty(F.H, np.float32)
        e = np.ascontiguousarray(emb, dtype=np.float32)
        xp, yp = rec.ptrs(t, 1)
        if self.lib.step(ctypes.byref(self.c), e.ctypes.data, t, xp, yp, h.ctypes.data, ctypes.byref(S)):
            raise RuntimeError("a run failed (or sequence too long)")
        return h, S

    def step2(self, e0, e1, t, rec):
        S = Stats()
        h0, h1 = np.empty(F.H, np.float32), np.empty(F.H, np.float32)
        e0, e1 = (np.ascontiguousarray(e, dtype=np.float32) for e in (e0, e1))
        xp, yp = rec.ptrs(t, 2)
        if self.lib.step2(ctypes.byref(self.c), e0.ctypes.data, e1.ctypes.data, t, xp, yp, h0.ctypes.data,
                          h1.ctypes.data, ctypes.byref(S)):
            raise RuntimeError("a run failed (or sequence too long)")
        return h0, h1, S


def bf16_rows(mm, rows):
    return (np.asarray(mm[rows]).astype(np.uint32) << 16).view(np.float32)


def generate(cs, emb, ids, ngen, stop, rec, pick, log=print):
    """Prompt in pairs (step2), then one token per step; pick(h) -> (token, info) is the output layer.
    Returns (generated tokens, final hiddens per position, per-position info)."""
    feed, gen, hs, per = list(ids), [], [], []
    i = 0
    while True:
        if i + 1 < len(ids):
            ta = time.perf_counter()
            h0, h1, S = cs.step2(emb(feed[i]), emb(feed[i + 1]), i, rec)
            dt = time.perf_counter() - ta
            pair = [(i, h0), (i + 1, h1)]
        else:
            ta = time.perf_counter()
            h, S = cs.step(emb(feed[i]), i, rec)
            dt = time.perf_counter() - ta
            pair = [(i, h)]
        info = dict(step_s=dt / len(pair), host_c_s=S.ns * 1e-9 / len(pair), glue_s=S.glue_ns * 1e-9 / len(pair),
                    ticks=S.ticks / len(pair), runs=S.runs, hw_bad=int(S.hw_bad), batched=len(pair))
        done = False
        for (pos, h) in pair:
            hs.append(h)
            rr = dict(pos=pos, token=feed[pos], **info)
            if pos >= len(ids) - 1:
                nxt, pinfo = pick(h)
                rr.update(pinfo, next=nxt)
                gen.append(nxt)
                if nxt in stop or len(gen) == ngen:
                    done = True
                else:
                    feed.append(nxt)
            per.append(rr)
            log(rr)
        i += len(pair)
        if done:
            return gen, np.stack(hs), per


HEAD_MARGIN_MIB = 32          # DMA memory left free for the rest of the system when the output layer is split


def head_split(free_mib, V, K, n, margin=HEAD_MARGIN_MIB):
    """Rows per head engine that fit in free_mib of DMA memory (None = all rows fit: meta's split). Each engine gets the
    same multiple of 256 rows; besides the rows each engine needs ~1 MiB of results + alignment, x 2 pages."""
    per = int(((free_mib - margin - 2 * n - 1) * 2 ** 20) // (n * K)) // 256 * 256
    if per * n >= V:
        return None
    return [per] * n if per >= 2048 else []
