#!/usr/bin/env python3
"""PC simulation of the 5-trits-per-byte, 2-tokens-per-pass engine (tern_eng5, engine/eng_shell5.v) against numpy.

    python3 engine/eng_sim5.py              all checks (decoder on all 256 bytes, random cases, extremes, planted faults)
    python3 engine/eng_sim5.py --layer      plus the real layer 0 q_proj (2560 x 2560), two tokens in one pass

(run from ternary-step3/). The core (engine/core_5x16.tdl) is compiled and PROVEN first (prove.py tile at (2,6) and
(6,14)). iverilog runs the shell + B = 2 cores with the DDR model of eng_sim.py (every read and write burst checked:
alignment, 4 KB, inside its buffer, wlast, W after AW, strobes; random stalls on every channel). Results are compared
with exact integer arithmetic (numpy). Written 19 Nov 2026 (engine milestone 8)."""
import os, re, subprocess, sys, time
import numpy as np
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "engine"))
import eng_data as D
import eng_sim as S1
import gen_conv5

CORE_TDL = "engine/core_5x16.tdl"
WORK = "engine/sim5"
BASE = S1.BASE
LIB = S1.LIB
CONV = ["engine/eng_conv.v", "engine/eng_conv5.v"]
SHELL = "engine/eng_shell5.v"

# The DDR model and AXI-Lite tasks of eng_sim.py's testbench, with this engine's own program.
_head = S1.TB[:S1.TB.index("    reg [31:0] xw [0:{nxw}-1];")]
_head = _head.replace("tern_eng #(.LAT({lat})) dut", "tern_eng5 #(.LAT({lat})) dut")
TB = _head + r"""    reg [31:0] d, t0r;
    integer i, t;
    initial begin
        $readmemh("{wfile}", mem);
        $readmemh("{xbfile}", mem, {xidx});
        repeat (4) @(posedge aclk); prst <= 0; @(posedge aclk); aresetn <= 1; repeat (5) @(posedge aclk);
        rd(16'h0000, d); $display("ID %h", d);
        rd(16'h0024, d); $display("PARAMS %h", d);
        rd(16'h0060, d); $display("BATCH %0d", d);
        rd(16'h4000, d); $display("WINDOW %h", d);
        rd(16'h0030, t0r); repeat (1000) @(posedge aclk); rd(16'h0030, d); $display("TICKS %0d", d - t0r);
        wr(16'h000C, {nchunk}); wr(16'h0010, {ngroup});
        wr(16'h0014, 32'h{base_lo:x}); wr(16'h0018, 32'h{base_hi:x}); wr(16'h0028, {maxout});
        wr(16'h003C, {mode}); wr(16'h005C, {ntok});
        wr(16'h0040, 32'h{xaddr_lo:x}); wr(16'h0044, 32'h{xaddr_hi:x});
        wr(16'h0048, 32'h{yaddr_lo:x}); wr(16'h004C, 32'h{yaddr_hi:x});
        wr(16'h0004, {ctrl});
        t = 0;
        rd(16'h0008, d);
        while (d[1] !== 1'b1 && t < {timeout}) begin repeat (200) @(posedge aclk); t = t + 1; rd(16'h0008, d); end
        $display("STATUS %h", d);
        rd(16'h001C, d); $display("CYCLES %0d", d);
        rd(16'h0020, d); $display("BEATS %0d", d);
        rd(16'h002C, d); $display("RRESP %0d", d);
        rd(16'h0034, d); $display("TSTART %0d", d);
        rd(16'h0038, d); $display("TDONE %0d", d);
        rd(16'h0050, d); $display("YERR %0d", d);
        rd(16'h0054, d); $display("XCYC %0d", d);
        rd(16'h0058, d); $display("YCYC %0d", d);
        rd(16'h0064, d); $display("WBAD %0d", d);
        for (i = 0; i < {ybeats}; i = i + 1) $display("YB %0d %h", i, mem[{yidx} + i]);
        $display("NWRITES %0d", nwrites);
        $display("AXIBAD %0d", bad);
        $finish;
    end
endmodule
"""

DEC_TB = r"""`timescale 1ns/1ps
module tb;
    reg [7:0] b; wire [9:0] t; wire bad; integer i;
    byte5_to_trits u (.b(b), .t(t), .bad(bad));
    initial begin
        for (i = 0; i < 256; i = i + 1) begin b = i; #1; $display("D %0d %h %0d", i, t, bad); end
        $finish;
    end
endmodule
"""


def build_core():
    import tdl
    src = open(CORE_TDL).read()
    lat = int(re.search(r"latency (\d+)", src).group(1))
    v = tdl.compile_full(src, CORE_TDL, D.L, "eng_core", D.M5, False, True)[0]
    gen = CORE_TDL[:-4] + ".gen.v"
    open(gen, "w").write(v)
    for w, a in ((2, 6), (D.WT, D.A)):
        p = subprocess.run([sys.executable, "../ternary-step2/prove.py", "tile", "--rows", str(D.M5), "--lanes",
                            str(D.L), "--w", str(w), "--a", str(a), "--candidate", gen, "--top", "eng_core"],
                           capture_output=True, text=True)
        if p.returncode or f"LATENCY={lat}" not in p.stdout:
            sys.exit(f"core NOT proven at W={w}, A={a}:\n{p.stdout[-1500:]}{p.stderr[-800:]}")
    print(f"  core {CORE_TDL}: proven at (2,6) and ({D.WT},{D.A}), latency {lat}", flush=True)
    return gen, lat


def check_decoder(vfile):
    """byte5_to_trits on all 256 bytes vs eng_data's unpacking. Returns the number of wrong bytes."""
    os.makedirs(WORK, exist_ok=True)
    open(os.path.join(WORK, "dec_tb.v"), "w").write(DEC_TB)
    p = subprocess.run(["iverilog", "-g2005", "-o", "dec.vvp", "-s", "tb", "dec_tb.v", os.path.relpath(vfile, WORK)],
                       cwd=WORK, capture_output=True, text=True)
    if p.returncode:
        sys.exit("iverilog failed:\n" + p.stderr[-2000:])
    out = subprocess.run(["vvp", "-n", "dec.vvp"], cwd=WORK, capture_output=True, text=True).stdout
    rows = re.findall(r"^D (\d+) (\S+) (\d)", out, re.M)
    wrong = 0 if len(rows) == 256 else 999
    for b, t, bad in rows:
        b = int(b)
        if b >= 243:
            wrong += bad != "1"
            continue
        if bad != "0" or not re.fullmatch(r"[0-9a-f]{3}", t):
            wrong += 1
            continue
        v = int(t, 16)
        codes = [(v >> (2 * m)) & 3 for m in range(5)]
        if any(c == 3 for c in codes):
            wrong += 1
            continue
        trits = [{0: 0, 1: 1, 2: -1}[c] for c in codes]
        want = D.unpack5_weights(bytes([b] + [0] * 15), 5, 16)[:, 0].tolist()
        wrong += trits != want
    return wrong


def case_files(name, Wm, X, lat, gap=64, ardly=64, maxout=8, seed=1, corrupt=None, ngroup=None, mode=3, ctrl=2,
               wdly=64, bdly=64, bresp_bad_at=-1, y_misalign=False, ntok=None, dut="tern_eng5", ports=None, pwropt=()):
    """DDR image (weights, activations of len(X) tokens, room for results) + testbench. corrupt=(beat, byte, value):
    that weight byte becomes `value` (a planted fault: another valid packing, or an invalid byte >= 243)."""
    os.makedirs(WORK, exist_ok=True)
    X = np.atleast_2d(np.asarray(X, dtype=np.int64))
    nt = len(X) if ntok is None else ntok
    data, C, G = D.pack5_weights(Wm)
    beats = np.frombuffer(data, dtype=np.uint8).reshape(-1, 16).copy()
    if corrupt:
        b, byte, val = corrupt
        beats[b, byte] = val
    wfile = f"{name}.w.hex"
    with open(os.path.join(WORK, wfile), "w") as f:
        for row in beats:
            f.write(row[::-1].tobytes().hex() + "\n")
    ng = G if ngroup is None else ngroup
    al = lambda n: (n + 255) // 256 * 256
    xidx = al(len(beats))
    xb = X.astype(np.int8).view(np.uint8).reshape(-1, 16)                    # token-major, C beats per token
    yidx = al(xidx + len(xb))
    ybeats = max(ng * D.nb5(max(nt, 1)), 1)
    nbeats = yidx + ybeats
    xbfile = f"{name}.xb.hex"
    with open(os.path.join(WORK, xbfile), "w") as f:
        for row in xb:
            f.write(row[::-1].tobytes().hex() + "\n")
    xaddr, yaddr = BASE + xidx * 16, BASE + yidx * 16 + (16 if y_misalign else 0)
    timeout = max(200, 4 * len(beats) // 200 + 200)
    tb = TB.format(lat=lat, nbeats=nbeats, seed=seed, gap=gap, ardly=ardly, base=BASE, wfile=wfile, nchunk=C,
                   ngroup=ng, maxout=maxout, base_lo=BASE & 0xFFFFFFFF, base_hi=BASE >> 32, timeout=timeout,
                   watch=4 * (timeout * 220 + 20 * ybeats + 40000), wdly=wdly, bdly=bdly, bresp_bad_at=bresp_bad_at,
                   mode=mode, ctrl=ctrl, ntok=nt, xbfile=xbfile, xidx=xidx, yidx=yidx, ybase=BASE + yidx * 16,
                   ybeats=ybeats, xaddr_lo=xaddr & 0xFFFFFFFF, xaddr_hi=xaddr >> 32, yaddr_lo=yaddr & 0xFFFFFFFF,
                   yaddr_hi=yaddr >> 32)
    if dut != "tern_eng5":
        tb = tb.replace(f"tern_eng5 #(.LAT({lat})) dut", f"{dut} dut")
    if ports is not None:
        tb = re.sub(r"\.(s_axi_\w+|m_axi_\w+)\(([^()]*)\),?\s*", lambda m: m.group(0) if m.group(1) in ports else "", tb)
        tb = re.sub(r",\s*\);", ");", tb)
    if pwropt:
        conn = "".join(f".{pn}(prst), " for pn in pwropt)
        assert tb.count("dut (.aclk(aclk),") == 1
        tb = tb.replace("dut (.aclk(aclk),", f"dut ({conn}.aclk(aclk),")
    tbf = f"{name}_tb.v"
    open(os.path.join(WORK, tbf), "w").write(tb)
    return tbf, ng, nt, ybeats


def check_output(out, Wm, X, ng, nt, ybeats):
    """Returns (ok per token and row (nt, R) bool, info)."""
    X = np.atleast_2d(np.asarray(X, dtype=np.int64))
    info = {k: int(v, 16) if k == "STATUS" else int(v)
            for k, v in re.findall(r"^(STATUS|CYCLES|BEATS|RRESP|AXIBAD|TICKS|TSTART|TDONE|YERR|XCYC|YCYC|NWRITES|WBAD|BATCH) (\S+)",
                                   out, re.M)}
    R = np.asarray(Wm).shape[0]
    bad = np.zeros((max(nt, 1), R), bool)
    if not 1000 <= info.get("TICKS", -1) <= 1020:
        return bad, dict(info, broken="TICKS clock counter wrong")
    if "ID 7e2e0005" not in out or "WINDOW deadbeef" not in out or info.get("BATCH") != D.B5:
        return bad, dict(info, broken="ID / BATCH register wrong or an AXI-Lite window answers: " + out[-400:])
    if info.get("STATUS") == 2 and info.get("TDONE", -1) - info.get("TSTART", 0) != info.get("CYCLES"):
        return bad, dict(info, broken="DONE_TICK - START_TICK != CYCLES")
    yb = re.findall(r"^YB (\d+) (\S+)", out, re.M)
    if len(yb) != ybeats:
        return bad, dict(info, broken="result lines missing")
    if not all(re.fullmatch(r"[0-9a-f]{32}", v) for _, v in yb):
        info["unknown_beats"] = sum(not re.fullmatch(r"[0-9a-f]{32}", v) for _, v in yb)
        return bad, info
    words = np.frombuffer(b"".join(bytes.fromhex(v)[::-1] for _, v in yb), dtype="<i4").astype(np.int64)
    got = D.y5_rows(words[:ng * D.nb5(nt) * 4], ng, nt)
    want = np.stack([D.reference(Wm, x) for x in X[:nt]])
    pad = words[:ng * D.nb5(nt) * 4].reshape(ng, -1)[:, nt * D.M5:]
    info["pad_nonzero"] = int(np.count_nonzero(pad))
    ok = got[:, :R] == want[:, :got.shape[1]]
    info["bad_rows"] = [(int(t), int(r)) for t, r in zip(*np.nonzero(~ok))][:8]
    return ok, info


def run(name, Wm, X, gen, lat, **kw):
    tbf, ng, nt, ybeats = case_files(name, Wm, X, lat, **kw)
    exe = f"{name}.vvp"
    src = [os.path.relpath(f, WORK) for f in [SHELL] + CONV + [gen] + LIB]
    p = subprocess.run(["iverilog", "-g2005", "-o", exe, "-s", "tb", tbf] + src, cwd=WORK, capture_output=True, text=True)
    if p.returncode:
        sys.exit("iverilog failed:\n" + p.stderr[-3000:])
    t0 = time.time()
    p = subprocess.run(["vvp", "-n", exe], cwd=WORK, capture_output=True, text=True)
    ok, info = check_output(p.stdout, Wm, X, ng, nt, ybeats)
    info["seconds"] = round(time.time() - t0, 1)
    return ok, info


def main():
    os.chdir(HERE)
    t_all = time.time()
    gen_conv5.main()
    gen, lat = build_core()
    rng = np.random.default_rng(8)
    good = True

    def check(cond, what, info):
        nonlocal good
        good &= bool(cond)
        print(f"  {'ok   ' if cond else 'FAIL '} {what}  ({info})", flush=True)

    # 0. the weight decoder on every byte, and a planted wrong table entry
    wrong = check_decoder("engine/eng_conv5.v")
    check(wrong == 0, "weight decoder: all 256 bytes as eng_data unpacks them (243..255 raise bad)", f"wrong {wrong}")
    planted = gen_conv5.main(plant=196)
    wrong_p = check_decoder(planted)
    os.remove(planted)
    check(wrong_p == 1, "PLANTED decoder with one wrong table entry (byte 196): caught", f"wrong {wrong_p}")
    clean = lambda ok, info, n=None: ok.all() and info.get("STATUS") == 2 and info.get("AXIBAD") == 0 and \
        info.get("WBAD") == 0 and info.get("YERR") == 0 and info.get("pad_nonzero") == 0
    # 1. random, one token and two tokens, random gaps
    Wm = rng.integers(-1, 2, (80, 96)); X = rng.integers(-128, 128, (2, 96))
    ok, info = run("one_tok", Wm, X[:1], gen, lat)
    check(clean(ok, info) and info.get("BEATS") == 6 * 16 and info.get("NWRITES") == 16 * 2,
          "80 x 96 random, ONE token, random bus gaps: exact (2 result beats per group)", info)
    ok, info = run("two_tok", Wm, X, gen, lat)
    check(clean(ok, info) and ok.shape == (2, 80) and info.get("BEATS") == 6 * 16 and info.get("NWRITES") == 16 * 3,
          "same matrix, TWO tokens in one pass: both exact, weights read once (96 beats)", info)
    ok, info = run("two_tok_nogap", Wm, X, gen, lat, gap=0, ardly=0, wdly=0, bdly=0, maxout=16)
    check(clean(ok, info) and info["CYCLES"] <= info["BEATS"] + 12 + 48 + 60,
          "two tokens, no bus gaps: about one weight beat per clock (+ x 12 beats, y 48 beats)", info)
    # 2. extremes: full int8 range, token 1 = -token 0 (and -128), K = 1024 (16 read bursts)
    Wm = np.ones((60, 1024), dtype=int); Wm[1::2] = -1; Wm[2::5] = 0
    x0 = np.full(1024, 127); x0[1::3] = -128
    X = np.stack([x0, np.where(x0 == 127, -128, 127)])
    ok, info = run("extreme", Wm, X, gen, lat, gap=32)
    check(clean(ok, info), "extreme values (+127 / -128 on 1024 lanes, 16 bursts), two tokens: exact", info)
    # 3. planted: one weight byte changed to another valid packing -> only that row (of both tokens) wrong
    Wm = rng.integers(-1, 2, (80, 96)); X = rng.integers(-128, 128, (2, 96))
    data, C, G = D.pack5_weights(Wm)
    beat, byte = 37, 9
    old = data[beat * 16 + byte]
    new = (old + 81) % 243                                      # trit 4 of that byte changes
    ok, info = run("planted_weight", Wm, X, gen, lat, corrupt=(beat, byte, new))
    row = (beat % G) * 5 + 4
    check(info.get("STATUS") == 2 and sorted(set(r for _, r in info["bad_rows"])) == [row] and (~ok).sum() == 2,
          f"PLANTED one weight byte changed in memory: caught, only row {row} wrong (both tokens)", info)
    ok, info = run("planted_badbyte", Wm, X, gen, lat, corrupt=(beat, byte, 243))
    check(info.get("STATUS") == 6 and info.get("WBAD") == 1,
          "PLANTED invalid weight byte 243 in memory: engine reports it (error bit, WBAD = 1)", info)
    # 4. smallest allowed G, no gaps; too small G refused
    Wm = rng.integers(-1, 2, ((lat + 4) * 5, 64)); X = rng.integers(-128, 128, (2, 64))
    ok, info = run("min_g", Wm, X, gen, lat, gap=0, ardly=0, maxout=16)
    check(clean(ok, info), f"smallest allowed G = {lat + 4} row groups, no bus gaps, two tokens: exact", info)
    Wm = rng.integers(-1, 2, (8 * 5, 32)); X = rng.integers(-128, 128, (1, 32))
    ok, info = run("planted_small_g", Wm, X, gen, lat, ngroup=8)
    check(info.get("STATUS") == 6 and info.get("BEATS") == 0, "PLANTED G = 8 < latency + 4: refused (error bit)", info)
    # 5. many groups: results across 4 KB boundaries
    Wm = rng.integers(-1, 2, (300 * 5, 32)); X = rng.integers(-128, 128, (2, 32))
    ok, info = run("big_g", Wm, X, gen, lat, gap=16, ardly=16, wdly=32, bdly=32)
    check(clean(ok, info) and info.get("NWRITES") == 900,
          "300 row groups, two tokens: 900 result beats in 4 bursts across 4 KB boundaries: exact", info)
    # 6. planted bus / register faults
    Wm = rng.integers(-1, 2, (80, 96)); X = rng.integers(-128, 128, (2, 96))
    ok, info = run("planted_bresp", Wm, X, gen, lat, bresp_bad_at=0)
    check(info.get("STATUS") == 6 and (info.get("YERR", 0) >> 16) == 1,
          "PLANTED one result write answered with an error: error bit, YERR", info)
    ok, info = run("planted_yalign", Wm, X, gen, lat, y_misalign=True)
    check(info.get("STATUS") == 6 and info.get("BEATS") == 0 and info.get("NWRITES") == 0,
          "PLANTED result address not 4 KB aligned: refused", info)
    ok, info = run("planted_ntok3", Wm, X, gen, lat, ntok=3)
    check(info.get("STATUS") == 6 and info.get("BEATS") == 0, "PLANTED NTOK = 3 > B = 2: refused", info)
    ok, info = run("planted_mode", Wm, X, gen, lat, mode=1)
    check(info.get("STATUS") == 6 and info.get("BEATS") == 0, "PLANTED MODE = 1 (must be 3): refused", info)
    ok, info = run("start_self", Wm, X, gen, lat, ctrl=1)
    check(clean(ok, info), "started by CTRL bit 0 (not start-all): exact", info)
    if "--layer" in sys.argv:
        npz = "engine/data/l0_qproj.npz"
        Z = np.load(npz)
        ok, info = run("layer", Z["w"], Z["x"][1:3], gen, lat, gap=16, ardly=16, maxout=16, wdly=16, bdly=16)
        check(clean(ok, info) and ok.shape == (2, 2560),
              f"REAL layer 0 q_proj, 2560 x 2560, tokens {[str(p) for p in Z['pieces'][1:3]]} in one pass: every row exact",
              info)
    print(f"ENGINE 5 SIMULATION: {'ALL PASS' if good else 'FAILED'} ({time.time() - t_all:.0f} s)")
    sys.exit(0 if good else 1)


if __name__ == "__main__":
    main()
