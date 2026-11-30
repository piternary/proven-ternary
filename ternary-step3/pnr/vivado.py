#!/usr/bin/env python3
"""Measure a judged design on the KV260's FPGA (AMD Zynq UltraScale+ XCK26) with Vivado.

    python3 pnr/vivado.py hw16 designs/hw16_deepseek_pipe6.tdl      (from ternary-step3/)
    python3 pnr/vivado.py hw16 designs/hw16_tree.tdl --dry          (write the files, run nothing)
    python3 pnr/vivado.py hw16 designs/X.tdl --period=1.6 --all     (--all: 5 placer directives)
    python3 pnr/vivado.py hw16 designs/X.tdl --period=1.6           (clock target in ns; keep it well
                                                                     below what the design reaches)
    python3 pnr/vivado.py hw16 designs/hw16_tree.tdl --rtl-check    (test the netlist check on the
                                                                     design itself, with iverilog)

Written 14 Nov 2026 before Vivado was installed: --dry and --rtl-check are tested, the
Vivado run itself is NOT yet. Same idea as pnr.py (ECP5): the design sits in the same
shift-register wrapper (pnr.WRAP), so every timed path is register -> design -> register,
and the implemented netlist is simulated against exact expected results
(judge.chip_vectors) before any number is reported.

Flow (Vivado batch mode, out-of-context: the wrapper has 4 ports, no pin constraints needed):
synth_design -> opt_design -> place_design -> route_design for part xck26-sfvc784-2LV-c
(the K26 SOM on the KV260), with a clock target of PERIOD ns. Fmax = 1000 / (PERIOD - WNS).
The routed netlist is written as a functional-simulation Verilog netlist and simulated
with Vivado's own simulator (xsim, UNISIM library). Results go to pnr/out_vivado/<design>/.

Area on this chip: CLB LUTs (6-input) and CLB registers (2 per LUT). This script reports
both, plus two candidate scores, LUTs x ns and max(LUTs, FFs/2) x ns. Which one becomes
official is a decision for the user once real numbers exist.

Vivado is found via $VIVADO (path to the vivado binary), then PATH, then the usual
install folders (~/tools/Xilinx, /tools/Xilinx, /opt/Xilinx, ~/Xilinx).
"""
import glob, os, re, shutil, subprocess, sys, time
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "pnr"))
import pnr

PART = "xck26-sfvc784-2LV-c"
PERIOD = 2.5            # ns clock target (400 MHz): above what hw16 reaches, so the tools try hard


# Ubuntu 26.04 has only ncurses/tinfo .so.6; Vivado 2025.2 wants .so.5. The links live in a
# private folder (no sudo, nothing else on the system sees them) and only Vivado's processes
# get it on LD_LIBRARY_PATH. Fix from an AMD forum post (14 Nov 2026).
COMPAT = os.path.expanduser("~/.local/lib/vivado-compat")


def vivado_env():
    env = dict(os.environ)
    if os.path.isdir(COMPAT):
        env["LD_LIBRARY_PATH"] = COMPAT + (":" + env["LD_LIBRARY_PATH"] if env.get("LD_LIBRARY_PATH") else "")
    return env


def find_vivado():
    cands = [os.environ.get("VIVADO"), shutil.which("vivado")]
    for root in ("~/tools/Xilinx", "/tools/Xilinx", "/opt/Xilinx", "~/Xilinx"):
        root = os.path.expanduser(root)
        cands += sorted(glob.glob(f"{root}/Vivado/*/bin/vivado"), reverse=True)   # 2025.1 and older
        cands += sorted(glob.glob(f"{root}/*/Vivado/bin/vivado"), reverse=True)   # 2025.2 and newer
    for c in cands:
        if c and os.path.isfile(c) and os.access(c, os.X_OK):
            return c
    return None


def rel(path, out):
    """Path as seen from the output folder, where Vivado runs. Relative paths avoid the
    spaces in the project folder's name, which Vivado's Tcl commands split on (14 Nov 2026:
    read_verilog took '.../Design' as a file)."""
    r = os.path.relpath(path, out)
    if " " in r:
        raise RuntimeError(f"path with a space even relative to the output folder: {r}")
    return r


# ExtraNetDelay_high was replaced by WLDrivenBlockPlacement on 14 Nov 2026: it took 12-14 min
# per hw16 run against 2-6 min for the others, with a result inside their range.
DIRECTIVES = ("Default", "Explore", "WLDrivenBlockPlacement", "AltSpreadLogic_high", "ExtraTimingOpt")


def write_tcl(out, sources, directives, period=None):
    """synth.tcl: one synthesis, saved as a checkpoint. impl_<D>.tcl: place and route from that
    checkpoint with place_design -directive D. Different placer strategies play the role of the
    ECP5's placement seeds: Vivado is deterministic, so the spread over strategies is the
    measurement noise a fair 'better' margin must exceed."""
    open(os.path.join(out, "clock.xdc"), "w").write(
        f"create_clock -name clk -period {period or PERIOD:.3f} [get_ports clk]\n")
    open(os.path.join(out, "synth.tcl"), "w").write(f"""set_param general.maxThreads 4
read_verilog [list {' '.join(rel(p, out) for p in sources)}]
read_xdc -mode out_of_context clock.xdc
synth_design -top pnr_top -part {PART} -mode out_of_context -flatten_hierarchy full
report_utilization -file util_synth.txt
write_checkpoint -force synth.dcp
""")
    for d in directives:
        open(os.path.join(out, f"impl_{d}.tcl"), "w").write(f"""set_param general.maxThreads 4
open_checkpoint synth.dcp
opt_design
place_design -directive {d}
route_design
report_utilization -file util_{d}.txt
report_timing_summary -max_paths 5 -file timing_{d}.txt
write_verilog -force -mode funcsim net_{d}.v
set p [lindex [get_timing_paths -delay_type max -max_paths 1 -nworst 1] 0]
set f [open results_{d}.txt w]
puts $f "wns [get_property SLACK $p]"
puts $f "datapath [get_property DATAPATH_DELAY $p]"
puts $f "logic_levels [get_property LOGIC_LEVELS $p]"
puts $f "startpoint [get_property STARTPOINT_PIN $p]"
puts $f "endpoint [get_property ENDPOINT_PIN $p]"
close $f
""")
    return os.path.join(out, "synth.tcl")


def parse_util(text):
    """CLB LUTs and CLB registers from a report_utilization file."""
    def num(label):
        m = re.search(r"^\|\s*" + label + r"\*?\s*\|\s*(\d+)", text, re.M)
        if not m:
            raise RuntimeError(f"'{label}' not found in the utilization report")
        return int(m.group(1))
    return num("CLB LUTs"), num("CLB Registers")


def parse_results(text):
    kv = dict(l.split(" ", 1) for l in text.splitlines() if " " in l)
    return {"wns": float(kv["wns"]), "datapath_ns": float(kv["datapath"]),
            "logic_levels": int(kv["logic_levels"]), "start": kv["startpoint"], "end": kv["endpoint"]}


def simulate(out, sources, ni, no, vectors, backend):
    """Run pnr.VERIFY_TB on `sources` (a netlist or RTL). backend 'xsim' (Vivado, for the
    UNISIM funcsim netlist) or 'iverilog' (to test this check without Vivado). Returns None
    if every result matches the formula, else a description of the first mismatch."""
    vin, tb = os.path.join(out, "verify_in.txt"), os.path.join(out, "verify_tb.v")
    open(vin, "w").write("".join(format(i, f"0{ni}b") + "\n" for i, _ in vectors))
    # xsim runs inside `out`, iverilog from ternary-step3: give each the path it can open
    open(tb, "w").write(pnr.VERIFY_TB.format(ni=ni, no=no, nv=len(vectors),
                                             vin="verify_in.txt" if backend == "xsim" else vin))
    if backend == "iverilog":
        exe = os.path.join(out, "verify_sim")
        c = subprocess.run(["iverilog", "-g2012", "-o", exe, *sources, tb], capture_output=True, text=True, timeout=600)
        if c.returncode != 0:
            return "simulation build failed: " + (c.stdout + c.stderr)[-300:]
        r = subprocess.run(["vvp", "-n", exe], capture_output=True, text=True, timeout=3600)
        os.remove(exe)
    else:
        bindir = os.path.dirname(find_vivado())
        glbl = os.path.join(os.path.dirname(bindir), "data", "verilog", "src", "glbl.v")
        steps = [[os.path.join(bindir, "xvlog"), *(rel(x, out) for x in sources), rel(tb, out), glbl],
                 [os.path.join(bindir, "xelab"), "-L", "unisims_ver", "tb", "glbl", "-s", "verify_snap"],
                 [os.path.join(bindir, "xsim"), "verify_snap", "-R"]]
        for s in steps:
            r = subprocess.run(s, capture_output=True, text=True, timeout=7200, cwd=out, env=vivado_env())
            if r.returncode != 0:
                return f"{os.path.basename(s[0])} failed: " + (r.stdout + r.stderr)[-400:]
    outs = [l.split()[1] for l in r.stdout.splitlines() if l.startswith("OUT ")]
    if len(outs) != len(vectors):
        return f"simulation gave {len(outs)} results for {len(vectors)} inputs"
    for n, ((_, want), got) in enumerate(zip(vectors, outs)):
        if "x" in got or "z" in got or int(got, 2) != want:
            bad = [i for i in range(no) if got[no - 1 - i] != str((want >> i) & 1)]
            return f"input {n}: result differs from the formula at output bits {bad[:12]}"
    return None


def run_vivado(out, script, what, log):
    t0 = time.time()
    p = subprocess.run([find_vivado(), "-mode", "batch", "-nojournal", "-log", script.replace(".tcl", ".log"),
                        "-source", script], capture_output=True, text=True, timeout=4 * 3600, cwd=out,
                       env=vivado_env())
    if p.returncode != 0:
        raise RuntimeError(f"Vivado {what} failed (code {p.returncode}):\n{(p.stdout + p.stderr)[-1500:]}")
    log(f"  {what} {time.time() - t0:.0f} s")


def measure(design_v, out, lib, top, lanes, rows, w, a, clocked, vectors, dry=False, log=print,
            directives=("Default",), period=None, keep_net=False):
    """Synthesize once, then place and route once per directive; every routed netlist is
    simulated against `vectors`. Returns the median measurement (by LUTs x ns) with
    'each': all measurements."""
    os.makedirs(out, exist_ok=True)
    nx, nacc = 2 * w * lanes, 2 * a * rows
    ni = nx + nacc
    wrap = os.path.join(out, "wrap.v")
    open(wrap, "w").write(pnr.WRAP.format(ni=ni, no=nacc, nx=nx, top=top, w=w, a=a,
                                          clk=".clk(clk), " if clocked else ""))
    period = period or PERIOD
    tcl = write_tcl(out, list(lib) + [design_v, wrap], directives, period)
    if dry:
        log(f"  wrote {tcl} and impl_<directive>.tcl, {wrap} (dry run: Vivado not started)")
        return None
    if not find_vivado():
        raise RuntimeError("Vivado not found: set VIVADO=/path/to/vivado or add it to PATH")
    run_vivado(out, "synth.tcl", "Vivado synthesis", log)
    each = []
    for d in directives:
        run_vivado(out, f"impl_{d}.tcl", f"place + route ({d})", log)
        luts, regs = parse_util(open(os.path.join(out, f"util_{d}.txt")).read())
        r = parse_results(open(os.path.join(out, f"results_{d}.txt")).read())
        t0 = time.time()
        net = os.path.join(out, f"net_{d}.v")
        bad = simulate(out, [net], ni, nacc, vectors, "xsim")
        if bad:
            raise RuntimeError(f"The implemented netlist ({d}) is WRONG (a tool bug, not the design: "
                               f"the design itself was proven): {bad}")
        if not keep_net:
            os.remove(net)                            # ~10-50 MB each; the reports are kept
        ffs = max(0, regs - 2 * ni - nacc)            # the wrapper's own registers subtracted
        ns = period - r["wns"]
        r.update(directive=d, luts=luts, ffs=ffs, ns=round(ns, 3), fmax=round(1000 / ns, 1),
                 score_luts=round(luts * ns), score_luts_ffs=round(max(luts, ffs / 2) * ns))
        log(f"    {d}: netlist checked ({time.time() - t0:.0f} s); {luts} LUTs, {ffs} design FFs, "
            f"{r['fmax']} MHz, LUTs x ns = {r['score_luts']}")
        each.append(r)
    med = sorted(each, key=lambda r: r["score_luts_ffs"])[len(each) // 2]
    return dict(med, each=each)


def main():
    if len(sys.argv) < 3:
        sys.exit(__doc__)
    os.chdir(HERE)
    import judge, tdl
    global PERIOD
    for x in sys.argv:
        if x.startswith("--period="):
            PERIOD = float(x.split("=", 1)[1])     # clock target in ns (default 2.5)
    flags = {x for x in sys.argv if x.startswith("--")}
    problem, design = [x for x in sys.argv[1:] if not x.startswith("--")][:2]
    judge.use(problem)
    if not judge.HW:
        sys.exit("vivado.py wraps hard-wired designs (hw16, hw64) only.")
    w, a = judge.METRIC_SIZE
    out = os.path.join("pnr", "out_vivado", os.path.splitext(os.path.basename(design))[0])
    os.makedirs(out, exist_ok=True)
    gen = os.path.join(out, "design.v")
    open(gen, "w").write(tdl.compile_tdl(open(design).read(), design, judge.lanes_count(),
                                         judge.TOP, judge.ROWS, True))
    clocked = "trit_reg" in open(gen).read()
    vectors = judge.chip_vectors()
    if "--rtl-check" in flags:
        nx, nacc = 2 * w * judge.lanes_count(), 2 * a * judge.ROWS
        wrap = os.path.join(out, "wrap.v")
        open(wrap, "w").write(pnr.WRAP.format(ni=nx + nacc, no=nacc, nx=nx, top=judge.TOP, w=w, a=a,
                                              clk=".clk(clk), " if clocked else ""))
        bad = simulate(out, list(judge.LIB) + [gen, wrap], nx + nacc, nacc, vectors, "iverilog")
        print(f"{design}: RTL through the wrapper: " + ("all results match the formula" if bad is None else bad))
        sys.exit(1 if bad else 0)
    print(f"{design} on AMD {PART} (KV260), clock target {PERIOD} ns:", flush=True)
    directives = DIRECTIVES if "--all" in flags else ("Default",)
    r = measure(gen, out, judge.LIB, judge.TOP, judge.lanes_count(), judge.ROWS, w, a, clocked,
                vectors, dry="--dry" in flags, log=lambda s: print(s, flush=True), directives=directives)
    if r:
        print(f"  median ({r['directive']}): {r['luts']} LUTs, {r['ffs']} design FFs, max clock {r['fmax']} MHz "
              f"({r['logic_levels']} logic levels, {r['datapath_ns']} ns data path)")
        print(f"  LUTs x ns = {r['score_luts']};  max(LUTs, FFs/2) x ns = {r['score_luts_ffs']}")
        if len(r["each"]) > 1:
            sc = sorted(x["score_luts_ffs"] for x in r["each"])
            print(f"  max(LUTs, FFs/2) x ns per directive: {[x['score_luts_ffs'] for x in r['each']]}; "
                  f"spread {sc[0]}-{sc[-1]} ({100 * (sc[-1] - sc[0]) / sc[len(sc) // 2]:.1f}% of the median)")


if __name__ == "__main__":
    main()
