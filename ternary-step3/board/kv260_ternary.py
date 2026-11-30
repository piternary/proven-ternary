#!/usr/bin/env python3
"""Test the ternary design on the KV260 itself (runs ON THE BOARD, Python 3 standard library only).

    sudo python3 kv260_ternary.py check            correctness at 100 MHz (manual vectors + self-test)
    sudo python3 kv260_ternary.py freq 300         set the design clock to ~300 MHz and measure it
    sudo python3 kv260_ternary.py sweep 300 600 10 raise the clock step by step until results go wrong
    sudo python3 kv260_ternary.py vectors IN.json OUT.json   run given inputs (list of hex strings,
                                                    the chip's input bits) at 100 MHz, save outputs

Needs the design loaded first (sudo sh install.sh, or: sudo xmutil loadapp ternary-hw16).
Everything it compares against comes from expected.json, computed on the PC from the
weights alone (make_board.py), plus the same formula recomputed here for random inputs.
"""
import json, mmap, os, random, struct, sys, time

HERE = os.path.dirname(os.path.abspath(__file__))
E = json.load(open(os.path.join(HERE, "expected.json")))
R = E["regs"]
G = E["geometry"]
F_AXI = 99.999001            # MHz: pl_clk0 as requested by the overlay; read_pl0() reads the real rate


def read_pl0():
    """The real pl_clk0 rate from Linux's clock tree (debugfs), if available."""
    global F_AXI
    for p in ("/sys/kernel/debug/clk/pl0_ref/clk_rate", "/sys/kernel/debug/clk/fabric_clk/clk_rate"):
        try:
            F_AXI = int(open(p).read()) / 1e6
            return p
        except (OSError, ValueError):
            pass
    return None


class Regs:
    def __init__(self, base, size=0x10000):
        self.fd = os.open("/dev/mem", os.O_RDWR | os.O_SYNC)
        self.mm = mmap.mmap(self.fd, size, mmap.MAP_SHARED, mmap.PROT_READ | mmap.PROT_WRITE, offset=base)
        self.w = memoryview(self.mm).cast("I")          # 32-bit accesses only

    def rd(self, off):
        return self.w[off // 4]

    def wr(self, off, v):
        self.w[off // 4] = v & 0xFFFFFFFF


def words(v, n):
    return [(v >> (32 * i)) & 0xFFFFFFFF for i in range(n)]


def join(ws):
    return sum(w << (32 * i) for i, w in enumerate(ws))


T = C = None


def open_hw():
    global T, C
    T, C = Regs(E["base"]), Regs(E["clkw"])
    ident = T.rd(R["ID"])
    if ident != E["id"]:
        sys.exit(f"Register block not found at {E['base']:#x} (ID read {ident:#x}, expected {E['id']:#x}). "
                 f"Is the design loaded? sudo xmutil loadapp {E['app']}")
    info = (T.rd(R["NI"]), T.rd(R["NO"]), T.rd(R["LAT"]), T.rd(R["FW"]))
    want = (G["NI"], G["NO"], E["latency"], G["FW"])
    if info != want:
        sys.exit(f"Loaded design does not match expected.json: (NI, NO, LAT, FW) = {info}, expected {want}")


# ------------------------------------------------------------------ clock (Clocking Wizard, AXI DRP)

def mmcm_plan(target):
    """Integer D, M, O with VCO = F_AXI*M/D in [800, 1600] MHz, PFD >= 10 MHz, closest to target."""
    best = None
    for d in range(1, 11):
        for m in range(2, 129):
            vco = F_AXI * m / d
            if not 800 <= vco <= 1600 or F_AXI / d < 10:
                continue
            o = max(1, min(128, round(vco / target)))
            f = vco / o
            key = (abs(f - target), -vco)
            if best is None or key < best[0]:
                best = (key, d, m, o, f)
    return best[1:]


def set_clock(target):
    d, m, o, f = mmcm_plan(target)
    for _ in range(2):                      # written twice (the IP latches 0x200 one write late)
        C.wr(0x200, d | (m << 8))
        C.wr(0x208, o)
    C.wr(0x25C, 0x3)                        # LOAD + SADDR: apply
    t0 = time.time()
    time.sleep(0.01)
    while not (T.rd(R["STATUS"]) & 1):
        if time.time() - t0 > 2:
            sys.exit(f"MMCM did not lock for D={d} M={m} O={o}")
        time.sleep(0.001)
    time.sleep(0.01)
    return f, (d, m, o)


def measure_clock():
    T.wr(R["FSTART"], 1)
    time.sleep(E["gate"] / (F_AXI * 1e6) + 0.005)
    while T.rd(R["FBUSY"]) & 1:
        time.sleep(0.001)
    time.sleep(0.001)
    return T.rd(R["FCOUNT"]) * F_AXI / E["gate"]


# ------------------------------------------------------------------ tests

def enc(v, n):
    bits = 0
    for i in range(n):
        t = ((v + 1) % 3) - 1
        v = (v - t) // 3
        bits |= (1 if t == 1 else 2 if t == -1 else 0) << (2 * i)
    assert v == 0
    return bits


def random_vectors(n, seed):
    """Same formula as the PC's judge.chip_vectors, recomputed here."""
    rnd = random.Random(seed)
    W, A, L, M = G["W"], G["A"], G["L"], G["M"]
    Cw = E["weights"]
    xmax, amax = (3 ** W - 1) // 2, (3 ** A - 1) // 2
    out = []
    for _ in range(n):
        xs = [rnd.randint(-xmax, xmax) for _ in range(L)]
        ins = outs = 0
        for i, x in enumerate(xs):
            ins |= enc(x, W) << (2 * W * i)
        for m in range(M):
            s = sum(Cw[m][i] * xs[i] for i in range(L))
            room = amax - sum(1 for c in Cw[m] if c) * xmax
            acc = rnd.randint(-room, room)
            ins |= enc(acc, A) << (2 * W * L + 2 * A * m)
            outs |= enc(acc + s, A) << (2 * A * m)
        out.append((ins, outs))
    return out


def manual_test(vectors):
    nwi, nwo = -(-G["NI"] // 32), -(-G["NO"] // 32)
    T.wr(R["MODE"], 0)
    bad = 0
    for k, (ins, outs) in enumerate(vectors):
        for j, w in enumerate(words(ins, nwi)):
            T.wr(R["MAN"] + 4 * j, w)
        time.sleep(0.0005)
        got = join([T.rd(R["OUT"] + 4 * j) for j in range(nwo)])
        if got != outs:
            bad += 1
            if bad <= 3:
                diff = got ^ outs
                print(f"    vector {k}: WRONG output, first differing bit {(diff & -diff).bit_length() - 1}")
    return bad


def selftest(seed, n, timeout=120):
    nwf = -(-G["FW"] // 32)
    T.wr(R["MODE"], 1)
    T.wr(R["SEED"], seed)
    T.wr(R["NCYC"], n)
    T.wr(R["START"], 1)
    t0 = time.time()
    while not (T.rd(R["STATUS"]) & 2):
        if time.time() - t0 > timeout:
            sys.exit("self-test did not finish (fast clock stopped?)")
        time.sleep(0.0005)
    vc = T.rd(R["VCOUNT"])
    misr = join([T.rd(R["MISR"] + 4 * j) for j in range(nwf)])
    return misr, vc


def selftest_expected():
    bad = 0
    for seed, n, h in E["selftest"]:
        misr, vc = selftest(seed, n)
        ok = misr == int(h, 16) and vc == n
        bad += not ok
        print(f"    self-test seed {seed}, {n} cycles: {'OK' if ok else 'WRONG'}"
              + ("" if ok else f" (checksum {misr:#x}, expected {h}; vectors {vc})"))
    return bad


def temp_list():
    """[(name, degrees C)] from the chip's sensors (iio)."""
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
                    out.append((b[3:], (raw + off) * sc / 1000))
                except (OSError, ValueError):
                    pass
    return out


def temps():
    return ", ".join(f"{n} {c:.1f} C" for n, c in temp_list())


TEMP_LIMIT = 85.0       # C: the sweep stops if any sensor reads above this


def cmd_check():
    f, dmo = set_clock(100)
    print(f"Design {E['design']} ({E['problem']}, latency {E['latency']}), built {E['built']}")
    print(f"  clock set to {f:.2f} MHz (D, M, O = {dmo}); measured {measure_clock():.2f} MHz")
    t = temps()
    if t:
        print(f"  temperatures: {t}")
    vec = [(int(i, 16), int(o, 16)) for i, o in E["vectors"]]
    b1 = manual_test(vec)
    print(f"  manual mode, {len(vec)} vectors from the PC (zero, extremes, random): {'all correct' if not b1 else f'{b1} WRONG'}")
    rv = random_vectors(200, int(time.time()))
    b2 = manual_test(rv)
    print(f"  manual mode, 200 new random vectors checked with the formula here: {'all correct' if not b2 else f'{b2} WRONG'}")
    b3 = selftest_expected()
    print("RESULT: " + ("ALL CORRECT on the real chip" if not (b1 or b2 or b3) else "ERRORS FOUND"))
    return not (b1 or b2 or b3)


def cmd_freq(target):
    f, dmo = set_clock(target)
    print(f"  requested {target} MHz -> MMCM {f:.2f} MHz (D, M, O = {dmo}); measured {measure_clock():.2f} MHz")


def cmd_sweep(lo, hi, step, long_n=400_000_000):
    print(f"Reference at 100 MHz (seed 7, {long_n} cycles) ...", flush=True)
    set_clock(100)
    ref, vc = selftest(7, long_n, timeout=60)
    if vc != long_n:
        sys.exit("reference run incomplete")
    print(f"{'target':>7} {'actual':>8} {'measured':>9}  short checks  long run   temperatures")
    fails = 0
    best = first_bad = None
    f = lo
    while f <= hi:
        fa, dmo = set_clock(f)
        meas = measure_clock()
        bad_short = 0
        for seed, n, h in E["selftest"][:3]:
            misr, vc = selftest(seed, n)
            bad_short += not (misr == int(h, 16) and vc == n)
        misr, vc = selftest(7, long_n, timeout=60)
        long_ok = misr == ref and vc == long_n
        ok = not bad_short and long_ok
        print(f"{f:7.0f} {fa:8.2f} {meas:9.2f}  {'OK' if not bad_short else f'{bad_short}/3 WRONG':>12}  "
              f"{'OK' if long_ok else 'WRONG':>8}   {temps()}", flush=True)
        if ok and first_bad is None:
            best = f
        if not ok and first_bad is None:
            first_bad = f
        fails = 0 if ok else fails + 1
        if fails >= 2:
            print("Two failing steps in a row: stopping.")
            break
        hot = max((c for _, c in temp_list()), default=0)
        if hot > TEMP_LIMIT:
            print(f"Chip at {hot:.0f} C (limit {TEMP_LIMIT:.0f} C): stopping.")
            break
        f += step
    set_clock(100)
    print("Clock set back to 100 MHz.")
    print(f"SWEEP RESULT: highest correct {best} MHz; first failure {first_bad} MHz; range {lo:g}-{hi:g} step {step:g}")


def cmd_vectors(fin, fout):
    """Real data (e.g. BitNet activations from the PC): the chip computes, the PC compares."""
    f, _ = set_clock(100)
    vin = [int(v, 16) for v in json.load(open(fin))]
    nwi, nwo = -(-G["NI"] // 32), -(-G["NO"] // 32)
    T.wr(R["MODE"], 0)
    outs = []
    t0 = time.time()
    for ins in vin:
        if ins >> G["NI"]:
            sys.exit("input vector wider than the design")
        for j, w in enumerate(words(ins, nwi)):
            T.wr(R["MAN"] + 4 * j, w)
        time.sleep(0.0005)
        outs.append(hex(join([T.rd(R["OUT"] + 4 * j) for j in range(nwo)])))
    json.dump(dict(design=E["design"], clock_mhz=f, outputs=outs), open(fout, "w"))
    print(f"  {len(vin)} input vectors through {E['design']} at {f:.0f} MHz in {time.time() - t0:.2f} s -> {fout}")


def main():
    if os.geteuid() != 0:
        sys.exit("Run with sudo (it maps the chip's registers through /dev/mem).")
    src = read_pl0()
    open_hw()
    print(f"  pl_clk0 (AXI and clock-generator input): {F_AXI:.4f} MHz "
          + (f"(read from {src})" if src else "(assumed: Linux clock tree not readable)"))
    a = sys.argv[1:] or ["check"]
    if a[0] == "check":
        sys.exit(0 if cmd_check() else 1)
    elif a[0] == "freq":
        cmd_freq(float(a[1]))
    elif a[0] == "vectors":
        cmd_vectors(a[1], a[2])
    elif a[0] == "sweep":
        lo, hi, st = (float(x) for x in (a[1:4] + ["300", "600", "10"][len(a[1:4]):]))
        cmd_sweep(lo, hi, st)
    else:
        sys.exit(__doc__)


if __name__ == "__main__":
    main()
