"""Shared by the PC dry run (bitcpm/bc_pc_check.py) and the board run (bc_board.py): the C library (bc_host.c), its
Ctx, the records, and the generation loop (one token per pass: the engines' two slots carry its hi and lo bytes; the
certified output layer picks each token). numpy only (the board has numpy 1.21). Written 21 Nov 2026."""
import ctypes, os, subprocess, sys, time
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import bc_np as F

P_ = ctypes.c_void_p
NRUN = 6
NR = F.NL * NRUN
RUNJOB = ["qkv", "o", "gate_up", "gate_up", "down", "down"]
JOBS = [j for j, _ in F.JOBS]
KX = {"qkv": F.H, "o": F.H, "gate_up": F.H, "down": F.FF}                         # recorded x16 per job
RY = {"qkv": 2 * F.RJ["qkv"], "o": 2 * F.H, "gate_up": 2 * F.RJ["gate_up"], "down": 4 * F.H}   # recorded y per job


class Ctx(ctypes.Structure):
    _fields_ = [("n", ctypes.c_int), ("maxlen", ctypes.c_int), ("emulate", ctypes.c_int), ("regs", P_), ("xbuf", P_),
                ("cfg", P_ * NR), ("ncfg", ctypes.c_int * NR), ("ybuf", P_ * NR), ("ystride", ctypes.c_int * NR),
                ("rows", (ctypes.c_int * 4) * NR), ("G", (ctypes.c_int * 4) * NR), ("C", ctypes.c_int * NR),
                ("beats", ctypes.c_long * NR), ("wemu", P_ * NR), ("region", ctypes.c_long * NR),
                ("in_ln", P_), ("post_ln", P_), ("final_norm", P_), ("msc", P_), ("cosT", P_), ("sinT", P_),
                ("K", P_), ("V", P_)]


class Stats(ctypes.Structure):
    _fields_ = [(k, ctypes.c_long) for k in ("ns", "ticks", "runs", "hw_bad", "first_bad", "glue_ns")]


def build_lib(outdir):
    src = os.path.join(HERE, "bc_host.c")
    so = os.path.join(outdir, "bchost.so")
    if not os.path.exists(so) or os.path.getmtime(so) < os.path.getmtime(src):
        subprocess.run(["gcc", "-O3", "-fopenmp", "-ffp-contract=off", "-shared", "-fPIC", "-o", so, src, "-lm"],
                       check=True)
    lib = ctypes.CDLL(so)
    lib.step.restype = lib.ctx_size.restype = ctypes.c_int
    lib.step.argtypes = [P_, P_, ctypes.c_int, P_, P_, P_, P_]
    if lib.ctx_size() != ctypes.sizeof(Ctx):
        sys.exit(f"Ctx layout differs between C ({lib.ctx_size()}) and Python ({ctypes.sizeof(Ctx)})")
    return lib


def split_y(job, y):
    """A recorded y row of one layer -> the integer products S (as bc_np's prod returns them)."""
    y = y.astype(np.int64)
    if job == "down":
        return 256 * y[:F.H] + y[F.H:2 * F.H] + 256 * y[2 * F.H:3 * F.H] + y[3 * F.H:]
    R = F.RJ[job]
    return 256 * y[:R] + y[R:]


class Recorder:
    """x16 / y of every product, per position (row t), touched at start-up (page faults outside the timed step)."""
    def __init__(self, T):
        self.x = {j: np.zeros((T, F.NL, KX[j]), np.int16) for j in JOBS}
        self.y = {j: np.zeros((T, F.NL, RY[j]), np.int32) for j in JOBS}
        for d in (self.x, self.y):
            for v in d.values():
                v.fill(0)

    def ptrs(self, t):
        return ((P_ * 4)(*[self.x[j][t].ctypes.data for j in JOBS]),
                (P_ * 4)(*[self.y[j][t].ctypes.data for j in JOBS]))


class CStep:
    """The C token step with its Ctx. fill_engine fills the product side: for the PC, emulate=1 + wemu pointers into
    the packed weight file; for the board, the DMA runs."""
    def __init__(self, lib, meta, P, maxlen, fill_engine):
        self.lib, self.keep = lib, []
        c = Ctx()
        c.n, c.maxlen = meta["engines"], maxlen
        jobs = meta["jobs5"]
        if len(jobs) != NR:
            sys.exit(f"meta.json has {len(jobs)} runs, expected {NR}")
        for r, j in enumerate(jobs):
            if j["l"] != r // NRUN or j["job"] != RUNJOB[r % NRUN]:
                sys.exit(f"run {r} is layer {j['l']} {j['job']}, expected layer {r // NRUN} {RUNJOB[r % NRUN]}")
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
        c.msc = arr([P[f"m.{l}"] for l in range(F.NL)])
        c.cosT, c.sinT = arr(P["cos"][:maxlen]), arr(P["sin"][:maxlen])
        self.K = np.zeros((F.NL, F.NKV, maxlen, F.HD), np.float32)
        self.V = np.zeros_like(self.K)
        self.K.fill(0), self.V.fill(0)
        c.K, c.V = self.K.ctypes.data, self.V.ctypes.data
        self.c = c

    def step(self, emb, t, rec, row=None):
        """row: the recorder row to write (default t)."""
        S = Stats()
        h = np.empty(F.H, np.float32)
        e = np.ascontiguousarray(emb, dtype=np.float32)
        xp, yp = rec.ptrs(t if row is None else row)
        if self.lib.step(ctypes.byref(self.c), e.ctypes.data, t, xp, yp, h.ctypes.data, ctypes.byref(S)):
            raise RuntimeError("a run failed (or sequence too long)")
        return h, S


def bf16_rows(mm, rows):
    return (np.asarray(mm[rows]).astype(np.uint32) << 16).view(np.float32)


def generate(cs, emb, ids, ngen, stop, rec, pick, log=print):
    """One token per step; pick(h) -> (token, info) is the output layer. Returns (generated tokens, final hiddens per
    position, per-position info)."""
    feed, gen, hs, per = list(ids), [], [], []
    i = 0
    while True:
        ta = time.perf_counter()
        h, S = cs.step(emb(feed[i]), i, rec)
        dt = time.perf_counter() - ta
        hs.append(h)
        rr = dict(pos=i, token=feed[i], step_s=dt, host_c_s=S.ns * 1e-9, glue_s=S.glue_ns * 1e-9, ticks=S.ticks,
                  runs=S.runs, hw_bad=int(S.hw_bad))
        done = False
        if i >= len(ids) - 1:
            nxt, pinfo = pick(h)
            rr.update(pinfo, next=nxt)
            gen.append(nxt)
            if nxt in stop or len(gen) == ngen:
                done = True
            else:
                feed.append(nxt)
        per.append(rr)
        log(rr)
        i += 1
        if done:
            return gen, np.stack(hs), per


HEAD_MARGIN_MIB = 16          # DMA memory left free for the rest of the system when the output layer is split.
# 16, not Falcon's 32 (21 Nov 2026): the 8B weights take 1472 MiB; CmaFree measured after dropping the page cache
# also excludes movable pages of running programs (the kernel migrates them on allocation), so it is conservative.


def head_split(free_mib, V, K, n, margin=HEAD_MARGIN_MIB):
    """Rows per head engine that fit in free_mib of DMA memory (None = all rows fit: meta's split). Each engine gets the
    same multiple of 256 rows; besides the rows each engine needs ~1 MiB of results + alignment, x 2 pages."""
    per = int(((free_mib - margin - 2 * n - 1) * 2 ** 20) // (n * K)) // 256 * 256
    if per * n >= V:
        return None
    return [per] * n if per >= 2048 else []
