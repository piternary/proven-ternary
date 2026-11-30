"""PC test of the board script eng_board.py against a software model of N engines (no hardware needed).

    python3 engine/eng_board_model.py            both runs below (~3 min); exit 0 only if both behave
    python3 engine/eng_board_model.py one N [swap]
    python3 engine/eng_board_model.py --l0      the same three runs for eng_l0_board.py (all 7 matrices of layer 0)

The model decodes the weights from the (fake) DMA buffers exactly as the hardware lays them out (beat c*G + g),
returns results in the acc-memory format, and gives engines 1 and 2 the slower DDR path that HP1/HP2 have on
the KV260 (0.73 beats per clock, HP0/HP3 0.94), so the speed-balanced split is exercised. Milestone 3: the model
reads x from and writes int32 y to the fake DDR, and CTRL bit 1 starts every engine. A correct board script must
PASS; with `swap` (engine 1 returns its rows reversed) or `nowrite` (engine 2 writes nothing) it must FAIL. Written 18 Nov 2026."""
import json, os, subprocess, sys, shutil, tempfile, numpy as np
ENG = os.path.dirname(os.path.abspath(__file__))
L0 = "--l0" in sys.argv
if L0:
    sys.argv.remove("--l0")
if sys.argv[1:2] != ["one"]:
    out = {}
    for args in (["4"], ["4", "swap"], ["4", "nowrite"]):
        p = subprocess.run([sys.executable, __file__, "one"] + args + (["--l0"] if L0 else []), capture_output=True,
                           text=True, timeout=3600)
        out[" ".join(args)] = ("ENGINE BOARD RUN: PASS" in p.stdout, p.returncode, p.stdout)
        print("\n".join(l for l in p.stdout.splitlines() if "rows exact  4 engines" not in l and "WRONG rows" not in l))
    if L0:
        for k in out:
            out[k] = ("LAYER 0 BOARD RUN: PASS" in out[k][2],) + out[k][1:]
    fails = lambda k: not out[k][0] and out[k][1] != 0
    good = out["4"][0] and out["4"][1] == 0 and fails("4 swap") and fails("4 nowrite")
    what = "layer-0 board script (7 matrices)" if L0 else "board script"
    print(f"  {'ok  ' if out['4'][0] else 'FAIL'}  model of 4 engines: {what} passes")
    print(f"  {'ok  ' if fails('4 swap') else 'FAIL'}  PLANTED engine 1 returns its rows reversed: board script fails")
    print(f"  {'ok  ' if fails('4 nowrite') else 'FAIL'}  PLANTED engine 2 writes no results (stale buffer): board script fails")
    print("BOARD SCRIPT MODEL TEST: " + ("PASS" if good else "FAILED"))
    sys.exit(0 if good else 1)
N = int(sys.argv[2]); BREAK = sys.argv[3] if len(sys.argv) > 3 else ""
sys.path.insert(0, ENG)
import eng_data as D, eng_board as B
MEM = {}                      # phys -> bytearray
CLK = [10**6]

class FakeBuf:
    nxt = [0x7000_0000]
    def __init__(self, size):
        size = (size + 4095) // 4096 * 4096
        self.phys = FakeBuf.nxt[0]; FakeBuf.nxt[0] += size + 0x100000
        self.size, self.heap = size, "fake"; MEM[self.phys] = bytearray(size)
    def write(self, data, off=0): MEM[self.phys][off:off + len(data)] = data
    def read(self, off, n): return bytes(MEM[self.phys][off:off + n])


def mem_at(phys, n):
    base = max(p for p in MEM if p <= phys)
    return MEM[base], phys - base


ENGINES = []


class FakeRegs:
    """Software model of one engine (milestone 3 register map)."""
    def __init__(self, base, size=0x10000):
        self.k = (base - B.ENG) // B.STRIDE; self.r = {0x00: B.IDENT, 0x24: 0x41060e07, 0x08: 0}
        ENGINES.append(self)
    def rd(self, off):
        CLK[0] += 250
        if off == 0x30: return CLK[0] & 0xFFFFFFFF
        return self.r.get(off, 0)
    def wr(self, off, v):
        CLK[0] += 250
        self.r[off] = v
        if off == 0x04:
            if v & 2:
                t = CLK[0]
                for e in ENGINES: e.run(t)
            elif v & 1:
                self.run(CLK[0])
    def run(self, t):
        C, G = self.r[0x0C], self.r[0x10]
        assert self.r.get(0x3C) == 3, "model expects MODE 3"
        mem, off = mem_at(self.r[0x14] | (self.r[0x18] << 32), C * G * 16)
        raw = np.frombuffer(bytes(mem[off:off + C * G * 16]), np.uint8).reshape(C * G, 16)
        codes = np.stack([(raw >> s) & 3 for s in (0, 2, 4, 6)], -1).reshape(C * G, 64)
        w = np.where(codes == 1, 1, np.where(codes == 2, -1, 0)).reshape(C, G, D.M, D.L)
        W = w.transpose(1, 2, 0, 3).reshape(G * D.M, C * D.L)
        xm, xo = mem_at(self.r[0x40] | (self.r[0x44] << 32), C * 16)
        x = np.frombuffer(bytes(xm[xo:xo + C * 16]), np.int8).astype(np.int64)
        y = W @ x
        if BREAK == "swap" and self.k == 1: y = y[::-1]
        if not (BREAK == "nowrite" and self.k == 2):
            ym, yo = mem_at(self.r[0x48] | (self.r[0x4C] << 32), len(y) * 4)
            ym[yo:yo + len(y) * 4] = y.astype("<i4").tobytes()
        cyc = int(C * G / (0.73 if self.k in (1, 2) else 0.94)) + C + G + 60
        self.r[0x34] = t & 0xFFFFFFFF; self.r[0x38] = (t + cyc) & 0xFFFFFFFF
        self.r[0x1C] = cyc; self.r[0x20] = C * G; self.r[0x08] = 2
        self.r[0x54] = C + 20; self.r[0x58] = G + 40; self.r[0x50] = 0


def decode_x(xw):
    C = xw.shape[0]; out = []
    for c in range(C):
        v = sum(int(xw[c, j]) << (32 * j) for j in range(D.XW))
        for k in range(D.L):
            s = 0
            for i in range(D.WT):
                cd = (v >> (2 * (k * D.WT + i))) & 3
                s += {0: 0, 1: 1, 2: -1}[cd] * 3 ** i
            out.append(s)
    return np.array(out)

B.Regs, B.DmaBuffer = FakeRegs, FakeBuf
B.measure_mhz = lambda r: 249.99
B.os.geteuid = lambda: 0
work = tempfile.mkdtemp(prefix="engmodel")
shutil.copy(os.path.join(ENG, "data", "l0_all.npz" if L0 else "l0_qproj.npz"), work)
json.dump(dict(engines=N, mhz=250), open(os.path.join(work, "build.json"), "w"))
B.__file__ = os.path.join(os.path.abspath(work), "eng_board.py")
sys.argv = ["eng_board.py", "all"]
try:
    if L0:
        import eng_l0_board as L
        L.__file__ = os.path.join(os.path.abspath(work), "eng_l0_board.py")
        L.main()
    else:
        B.main()
finally:
    shutil.rmtree(work, ignore_errors=True)
