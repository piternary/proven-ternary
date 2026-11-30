#!/usr/bin/env python3
"""Place and route a judged design on a real FPGA (Lattice ECP5, open-source nextpnr).

    python3 pnr/pnr.py hw16 designs/hw16_greedy_cse.tdl            (from ternary-step3/)
    python3 pnr/pnr.py hw16 designs/hw16_greedy_cse.tdl 1 2 3 4 5  (several placement seeds)
    --stock: plain synth_ecp5 (with Yosys 0.52's cmp2lut bug), to see the netlist check fail

The design has far more inputs and outputs than the chip has pins, so it is wrapped:
input bits arrive through a shift register (1 pin), results are captured in a register
and shifted out (1 pin). Every timed path is then register -> design -> register, so the
reported maximum clock (Fmax) is the speed of the design itself. This is NOT the KV260
(AMD); it shows the design really places and routes, and how fast it runs on a real chip.
The judge uses place_and_route() for the official score of problems marked "chip".
Results go to pnr/out/<design>/ (report_seed<N>.json, logs).
"""
import json, os, subprocess, sys, time
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)

WRAP = """module pnr_top (input clk, input din, input load, output dout);
    localparam NI = {ni}, NO = {no};
    // in_q (loaded from the shift register on 'load') feeds the design. It must not be the
    // shift register itself: there, "input one cycle ago" is just the neighbouring bit, so
    // Yosys would reuse wrapper flip-flops for the design's own delay registers for free.
    reg [NI-1:0] in_sr, in_q;
    reg [NO-1:0] out_sr;
    wire [NO-1:0] result;
    always @(posedge clk) begin
        in_sr <= {{in_sr[NI-2:0], din}};
        if (load) in_q <= in_sr;
        out_sr <= load ? result : {{out_sr[NO-2:0], 1'b0}};
    end
    assign dout = out_sr[NO-1];
    {top} #(.W({w}), .A({a})) dut ({clk}.x(in_q[{nx}-1:0]), .acc_in(in_q[NI-1:{nx}]), .acc_out(result));
endmodule
"""


# synth_ecp5, except the coarse step runs WITHOUT `techmap -map +/cmp2lut.v`. Yosys 0.52's
# cmp2lut miscompiles our trit adder when an input is the constant 0 (13 Nov 2026: 0+0 gave
# carry -1; fixed in Yosys 0.70). The chip netlist of a DeepSeek design came out wrong and
# scored 42% "better" than it was. cmp2lut only optimises comparisons; leaving it out keeps
# the function. Every netlist is ALSO checked by simulation (verify_netlist), so another
# tool bug can't produce a fake score either.
# no "fsm" (13 Nov 2026): it re-encoded pipeline registers as state machines and segfaults
# in FSM_EXTRACT on some pipelined designs (hw16_cse_pipe3); a datapath has no FSMs.
COARSE = ("proc; flatten; tribuf -logic; deminout; opt_expr; opt_clean; check; "
          "opt -nodffe -nosdff; opt; wreduce; peepopt; opt_clean; share; opt_expr; opt_clean; "
          "techmap -map +/mul2dsp.v -map +/ecp5/dsp_map.v -D DSP_A_MAXWIDTH=18 -D DSP_B_MAXWIDTH=18 "
          "-D DSP_A_MINWIDTH=2 -D DSP_B_MINWIDTH=2 -D DSP_NAME=$__MUL18X18; "
          "chtype -set $mul t:$__soft_mul; alumacc; opt; memory -nomap; opt_clean")


def synth_script(net, stock=False):
    if stock:                       # the unpatched flow (tests use it to show the check works)
        return f"synth_ecp5 -top pnr_top -json {net}"
    return (f"synth_ecp5 -top pnr_top -run begin:coarse; {COARSE}; "
            f"synth_ecp5 -top pnr_top -run map_ram: -json {net}")


VERIFY_TB = """`timescale 1ns/1ps
module tb;
    localparam NI = {ni}, NO = {no}, NV = {nv};
    reg clk = 0, din = 0, load = 0;
    wire dout;
    reg [NI-1:0] vin [0:NV-1];
    reg [NO-1:0] got;
    integer v, i;
    pnr_top t (.clk(clk), .din(din), .load(load), .dout(dout));
    task tick; begin #1 clk = 1; #1 clk = 0; end endtask
    task shift_in(input [NI-1:0] d); begin
        load = 0;
        for (i = NI - 1; i >= 0; i = i - 1) begin din = d[i]; tick; end
    end endtask
    initial begin
        $readmemb("{vin}", vin);
        for (v = 0; v < NV; v = v + 1) begin
            shift_in(vin[v]); load = 1; tick;       // in_q <= input v
            shift_in(vin[v]); load = 1; tick;       // in_q unchanged for NI cycles (> latency):
            load = 0;                               // out_sr <= the design's result for v
            for (i = NO - 1; i >= 0; i = i - 1) begin got[i] = dout; tick; end
            $display("OUT %b", got);
        end
        $finish;
    end
endmodule
"""


def verify_netlist(net, out, ni, no, vectors):
    """Simulate the synthesized ECP5 netlist (exactly what nextpnr places) through the
    wrapper's shift registers. vectors: list of (input bits as int, expected result bits
    as int). Returns None if every result matches, else a description of the first
    mismatch. Independent of the prover and of the RTL simulation."""
    import shutil
    share = os.path.join(os.path.dirname(os.path.dirname(shutil.which("yosys"))), "share", "yosys", "ecp5")
    sim_v, tb, vin, exe = (os.path.join(out, n) for n in ("net_sim.v", "verify_tb.v", "verify_in.txt", "verify_sim"))
    # ECP5 cells replaced by their Yosys simulation models and flattened into plain logic:
    # ~50x faster in iverilog than simulating cell instances (10 inputs in ~50 s, hw16)
    y = subprocess.run(["yosys", "-q", "-p", f"read_json {net}; read_verilog -overwrite -I{share} "
                        f"{os.path.join(share, 'cells_sim.v')}; hierarchy -top pnr_top; flatten; proc; "
                        f"opt -fast; opt_clean -purge; write_verilog -noattr {sim_v}"],
                       capture_output=True, text=True, timeout=1200)
    if y.returncode != 0:
        return "could not export the netlist: " + (y.stderr or y.stdout)[-300:]
    open(vin, "w").write("".join(format(i, f"0{ni}b") + "\n" for i, _ in vectors))
    open(tb, "w").write(VERIFY_TB.format(ni=ni, no=no, nv=len(vectors), vin=vin))
    c = subprocess.run(["iverilog", "-g2012", "-o", exe, sim_v, tb],
                       capture_output=True, text=True, timeout=600)
    if c.returncode != 0:
        return "netlist simulation build failed: " + (c.stdout + c.stderr)[-300:]
    r = subprocess.run(["vvp", "-n", exe], capture_output=True, text=True, timeout=1800)
    outs = [l.split()[1] for l in r.stdout.splitlines() if l.startswith("OUT ")]
    for f in (sim_v, exe):
        os.remove(f)
    if len(outs) != len(vectors):
        return f"netlist simulation gave {len(outs)} results for {len(vectors)} inputs"
    for n, ((_, want), got) in enumerate(zip(vectors, outs)):
        if "x" in got or "z" in got or int(got, 2) != want:
            bad = [i for i in range(no) if got[no - 1 - i] != str((want >> i) & 1)]
            return (f"input {n}: the chip netlist's result differs from the formula at "
                    f"output bits {bad[:12]}{' ...' if len(bad) > 12 else ''}")
    return None


def variant_file(out, n):
    """An unused module read before everything else. It changes nothing in the design, but
    it shifts Yosys's internal numbering, which changes the order of its optimisations and
    so the exact logic it builds (measured: 5-9% score changes from an unrelated library
    edit). Synthesising with several variants measures that noise instead of hiding it."""
    f = os.path.join(out, f"variant{n}.v")
    body = "".join(f"    assign y[{i}] = a[{i}] ^ a[{i + 1}];\n" for i in range(n))
    open(f, "w").write(f"module pnr_variant_{n} (input [{n}:0] a, output [{n}:0] y);\n{body}endmodule\n")
    return f


def place_and_route(design_v, out, lib, top, lanes, rows, w, a, seeds=(1, 2, 3), cap=None, log=None,
                    clocked=False, variants=True, vectors=None, stock=False):
    """Synthesize design_v (+ the cell library) for the ECP5 inside the shift-register
    wrapper, then place and route once per seed. Paths are relative to ternary-step3
    (the caller's working directory). clocked: the design has a clk input (pipeline
    registers). Returns {"cells": logic cells, "ffs": flip-flops of the design itself
    (the wrapper's own are subtracted), "fmax": [per seed], "scores_each", and the median
    measurement's "fmax_med_run"}.
    vectors: (input bits, expected result bits) pairs; every synthesized netlist is
    simulated with them before it is placed (see verify_netlist). Raises RuntimeError if a
    tool fails or a netlist computes something else than the formula."""
    os.makedirs(out, exist_ok=True)
    nx, nacc = 2 * w * lanes, 2 * a * rows
    wrap = os.path.join(out, "wrap.v")
    open(wrap, "w").write(WRAP.format(ni=nx + nacc, no=nacc, nx=nx, top=top, w=w, a=a,
                                      clk=".clk(clk), " if clocked else ""))
    net = os.path.join(out, "net.json")

    def synth(variant):
        t0 = time.time()
        first = [variant_file(out, variant)] if variant else []
        y = subprocess.run(["yosys", "-l", os.path.join(out, "yosys.log"), "-q", "-p",
                            f"read_verilog {' '.join(first + list(lib))} {design_v} {wrap}; "
                            + synth_script(net, stock)],
                           capture_output=True, text=True, timeout=3600, preexec_fn=cap)
        if y.returncode != 0:
            raise RuntimeError(f"ECP5 synthesis failed (code {y.returncode}):\n{(y.stderr or y.stdout)[-800:]}")
        if log:
            log(f"  ECP5 synthesis{f' (variant {variant})' if variant else ''} {time.time() - t0:.0f} s")
        if vectors:
            t0 = time.time()
            bad = verify_netlist(net, out, nx + nacc, nacc, vectors)
            if bad:
                raise RuntimeError("The synthesized chip netlist is WRONG (a synthesis tool bug, "
                                   f"not the design: the design itself was proven): {bad}")
            if log:
                log(f"  netlist checked by simulation ({len(vectors)} inputs) {time.time() - t0:.0f} s")

    res = {"fmax": [], "cells_each": [], "ffs_each": []}
    if not variants:
        synth(0)
    for seed in seeds:
        if variants:
            synth(seed)          # each seed: its own synthesis variant AND placement seed
        rep = os.path.join(out, f"report_seed{seed}.json")
        t1 = time.time()
        p = subprocess.run(["nextpnr-ecp5", "--85k", "--package", "CABGA381", "--speed", "6",
                            "--json", net, "--freq", "100", "--timing-allow-fail",
                            "--lpf-allow-unconstrained", "--seed", str(seed), "--report", rep,
                            "--log", os.path.join(out, f"nextpnr_seed{seed}.log")],
                           capture_output=True, text=True, timeout=7200, preexec_fn=cap)
        if p.returncode != 0:
            raise RuntimeError(f"Place and route failed (code {p.returncode}):\n{(p.stderr or p.stdout)[-1500:]}")
        r = json.load(open(rep))
        f = min(v["achieved"] for v in r["fmax"].values())
        res["fmax"].append(round(f, 2))
        res["cells_each"].append(r["utilization"]["TRELLIS_COMB"]["used"])
        res["ffs_each"].append(max(0, r["utilization"]["TRELLIS_FF"]["used"] - 2 * (nx + nacc) - nacc))
        if log:
            log(f"  seed {seed}: {res['cells_each'][-1]} cells + {res['ffs_each'][-1]} design FFs, "
                f"max clock {f:5.1f} MHz, place and route {time.time() - t1:.0f} s")
    # one number per measurement: area x clock period; report the median one. Area = logic
    # cells, or the design's flip-flops if it has more of them: every ECP5 logic cell comes
    # with its own flip-flop, and measured pipeline registers already raise the cell count by
    # about one cell each (hw16: +978 FFs, +~1000 cells), so adding them on top counts twice.
    scores = [max(c, q) * 1000 / f for c, q, f in zip(res["cells_each"], res["ffs_each"], res["fmax"])]
    i = sorted(range(len(scores)), key=lambda j: scores[j])[len(scores) // 2]
    res["cells"], res["ffs"], res["fmax_med_run"] = res["cells_each"][i], res["ffs_each"][i], res["fmax"][i]
    res["scores_each"] = [round(x) for x in scores]
    return res


def main():
    if len(sys.argv) < 3:
        sys.exit(__doc__)
    os.chdir(HERE)                    # Yosys can't take paths with spaces: stay relative
    import judge, tdl
    flags = [x for x in sys.argv if x.startswith("--")]
    args = [x for x in sys.argv if not x.startswith("--")]
    problem, design = args[1], args[2]
    seeds = [int(s) for s in args[3:]] or [1]
    judge.use(problem)
    if not judge.HW:
        sys.exit("pnr.py currently wraps hard-wired designs (hw16, hw64) only.")
    w, a = judge.METRIC_SIZE
    out = os.path.join("pnr", "out", os.path.splitext(os.path.basename(design))[0])
    os.makedirs(out, exist_ok=True)
    gen = os.path.join(out, "design.v")
    open(gen, "w").write(tdl.compile_tdl(open(design).read(), design, judge.lanes_count(),
                                         judge.TOP, judge.ROWS, True))
    print(f"{design} on Lattice ECP5-85F (speed 6):", flush=True)
    r = place_and_route(gen, out, judge.LIB, judge.TOP, judge.lanes_count(), judge.ROWS, w, a,
                        seeds, judge._cap_memory, log=lambda s: print(s, flush=True),
                        clocked="trit_reg" in open(gen).read(), vectors=judge.chip_vectors(),
                        stock="--stock" in flags)
    sc = sorted(r["scores_each"])
    print(f"  score max(cells, design FFs) x ns per measurement: {r['scores_each']}")
    print(f"  median {sc[len(sc) // 2]}, spread {sc[0]}-{sc[-1]} "
          f"({100 * (sc[-1] - sc[0]) / sc[len(sc) // 2]:.1f}% of the median)")


if __name__ == "__main__":
    main()
