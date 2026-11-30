#!/usr/bin/env python3
"""PC simulation of the whole ternary engine (shell + proven core) against numpy, with planted faults.

    python3 engine/eng_sim.py                 all checks (small random cases, extremes, planted faults)
    python3 engine/eng_sim.py --layer         plus the real BitNet layer 0 q_proj (2560 x 2560) with the
                                              demo sentence's first token (~ a few minutes)

(run from ternary-step3/). iverilog runs engine/eng_shell.v + the core (compiled from
engine/core_4x16.tdl, proven first) with a testbench that plays DDR: an AXI4 slave memory that
checks every burst (16-byte beats, INCR, no 4 KB crossing, inside the buffer), accepts bursts with
random delays and returns data with random gaps. The results are compared with exact integer
arithmetic in numpy (eng_data.reference). Written 18 Nov 2026 (engine milestone 1)."""
import os, re, subprocess, sys, time
import numpy as np
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "engine"))
import eng_data as D

CORE_TDL = "engine/core_4x16.tdl"
WORK = "engine/sim"
BASE = 0x0070000000
LIB = ["../ternary-step2/trit_lib.v", "../ternary-step2/tadd_n.v"]
CONV = "engine/eng_conv.v"                      # number-format converters (checked by engine/conv_check.py)

TB = r"""`timescale 1ns/1ps
module tb;
    reg aclk = 0, aresetn = 0;
    reg prst = 1;     // proc_sys_reset's internal active-high reset (pr_reg): released one clock before aresetn
    always #2 aclk = ~aclk;                       // 250 MHz
    initial begin #({watch}); $display("WATCHDOG: no finish after {watch} ns"); $finish; end
    reg  [15:0] awaddr = 0, araddr = 0; reg awvalid = 0, wvalid = 0, arvalid = 0, bready = 1, rready = 1;
    reg  [31:0] wdata = 0;
    wire awready, wready, bvalid, arready, rvalid; wire [31:0] rdata; wire [1:0] bresp, rresp;
    wire [39:0] m_araddr; wire [7:0] m_arlen; wire [2:0] m_arsize; wire [1:0] m_arburst; wire m_arvalid;
    reg  m_arready = 0; reg [127:0] m_rdata = 0; reg m_rlast = 0, m_rvalid = 0; reg [1:0] m_rresp = 0;
    wire m_rready;
    wire [39:0] m_awaddr; wire [7:0] m_awlen; wire [2:0] m_awsize; wire [1:0] m_awburst; wire m_awvalid;
    wire [127:0] m_wdata; wire [15:0] m_wstrb; wire m_wlast, m_wvalid, m_bready;
    reg  m_awready = 0, m_wready = 0, m_bvalid = 0; reg [1:0] m_bresp = 0;
    wire go;
    tern_eng #(.LAT({lat})) dut (.aclk(aclk), .aresetn(aresetn), .go_in(go), .go_out(go),
        .s_axi_awaddr(awaddr), .s_axi_awprot(3'b0), .s_axi_awvalid(awvalid), .s_axi_awready(awready),
        .s_axi_wdata(wdata), .s_axi_wstrb(4'hf), .s_axi_wvalid(wvalid), .s_axi_wready(wready),
        .s_axi_bresp(bresp), .s_axi_bvalid(bvalid), .s_axi_bready(bready),
        .s_axi_araddr(araddr), .s_axi_arprot(3'b0), .s_axi_arvalid(arvalid), .s_axi_arready(arready),
        .s_axi_rdata(rdata), .s_axi_rresp(rresp), .s_axi_rvalid(rvalid), .s_axi_rready(rready),
        .m_axi_araddr(m_araddr), .m_axi_arlen(m_arlen), .m_axi_arsize(m_arsize), .m_axi_arburst(m_arburst),
        .m_axi_arcache(), .m_axi_arprot(), .m_axi_arlock(), .m_axi_arqos(),
        .m_axi_arvalid(m_arvalid), .m_axi_arready(m_arready), .m_axi_rdata(m_rdata), .m_axi_rresp(m_rresp),
        .m_axi_rlast(m_rlast), .m_axi_rvalid(m_rvalid), .m_axi_rready(m_rready),
        .m_axi_awaddr(m_awaddr), .m_axi_awlen(m_awlen), .m_axi_awsize(m_awsize), .m_axi_awburst(m_awburst),
        .m_axi_awcache(), .m_axi_awprot(), .m_axi_awlock(), .m_axi_awqos(), .m_axi_awvalid(m_awvalid),
        .m_axi_awready(m_awready), .m_axi_wdata(m_wdata), .m_axi_wstrb(m_wstrb), .m_axi_wlast(m_wlast),
        .m_axi_wvalid(m_wvalid), .m_axi_wready(m_wready), .m_axi_bresp(m_bresp), .m_axi_bvalid(m_bvalid),
        .m_axi_bready(m_bready));
    // ---- DDR model: weights at BASE, activations (int8) at XBASE, results (int32) at YBASE ----
    reg [127:0] mem [0:{nbeats}-1];
    integer seed = {seed}, gap = {gap}, ardly = {ardly}, wdly = {wdly}, bdly = {bdly}, bad = 0, nwrites = 0;
    reg [39:0] qa [0:63]; reg [8:0] ql [0:63]; integer qh = 0, qt = 0, bi = 0;
    always @(posedge aclk) begin
        // read address channel
        if (m_arvalid && m_arready) begin
            if (m_araddr[3:0] != 0 || m_arsize != 3'b100 || m_arburst != 2'b01) begin
                $display("AXI ERROR: burst at %h size %0d type %0d", m_araddr, m_arsize, m_arburst); bad = bad + 1; end
            if ({{28'd0, m_araddr[11:0]}} + (m_arlen + 1) * 16 > 4096) begin
                $display("AXI ERROR: burst at %h len %0d crosses 4 KB", m_araddr, m_arlen + 1); bad = bad + 1; end
            if (m_araddr < 40'h{base:x} || m_araddr + (m_arlen + 1) * 16 > 40'h{base:x} + {nbeats} * 16) begin
                $display("AXI ERROR: burst at %h len %0d outside the buffer", m_araddr, m_arlen + 1); bad = bad + 1; end
            qa[qt % 64] = m_araddr; ql[qt % 64] = m_arlen; qt = qt + 1;
        end
        m_arready <= (qt - qh < 32) && (($random(seed) & 255) >= ardly);
        // read data channel
        if (m_rvalid && m_rready) begin
            if (bi == ql[qh % 64]) begin bi = 0; qh = qh + 1; end else bi = bi + 1;
        end
        if (qh < qt && (($random(seed) & 255) >= gap)) begin
            m_rvalid <= 1;
            m_rdata <= mem[(qa[qh % 64] - 40'h{base:x}) / 16 + bi];
            m_rlast <= (bi == ql[qh % 64]);
        end else begin
            m_rvalid <= 0; m_rlast <= 0;
        end
    end
    // write channels: every burst checked, data stored into mem, one response per burst after its last beat
    reg [39:0] wqa [0:63]; reg [8:0] wql [0:63]; integer wqh = 0, wqt = 0, wbi = 0, bpend = 0, nb = 0;
    always @(posedge aclk) begin
        if (m_awvalid && m_awready) begin
            if (m_awaddr[3:0] != 0 || m_awsize != 3'b100 || m_awburst != 2'b01) begin
                $display("AXI ERROR: write burst at %h size %0d type %0d", m_awaddr, m_awsize, m_awburst); bad = bad + 1; end
            if ({{28'd0, m_awaddr[11:0]}} + (m_awlen + 1) * 16 > 4096) begin
                $display("AXI ERROR: write burst at %h len %0d crosses 4 KB", m_awaddr, m_awlen + 1); bad = bad + 1; end
            if (m_awaddr < 40'h{ybase:x} || m_awaddr + (m_awlen + 1) * 16 > 40'h{ybase:x} + {ybeats} * 16) begin
                $display("AXI ERROR: write burst at %h len %0d outside the result buffer", m_awaddr, m_awlen + 1); bad = bad + 1; end
            wqa[wqt % 64] = m_awaddr; wql[wqt % 64] = m_awlen; wqt = wqt + 1;
        end
        m_awready <= (($random(seed) & 255) >= wdly);
        if (m_wvalid && m_wready) begin
            if (wqh >= wqt) begin $display("AXI ERROR: write data before its address"); bad = bad + 1; end
            else begin
                if (m_wstrb != 16'hFFFF) begin $display("AXI ERROR: write strobes %h", m_wstrb); bad = bad + 1; end
                if (m_wlast != (wbi == wql[wqh % 64])) begin $display("AXI ERROR: wlast %0d at beat %0d of %0d", m_wlast, wbi, wql[wqh % 64] + 1); bad = bad + 1; end
                mem[(wqa[wqh % 64] - 40'h{base:x}) / 16 + wbi] = m_wdata;
                nwrites = nwrites + 1;
                if (wbi == wql[wqh % 64]) begin wbi = 0; wqh = wqh + 1; bpend = bpend + 1; end else wbi = wbi + 1;
            end
        end
        m_wready <= (($random(seed) & 255) >= wdly);
        if (m_bvalid) m_bvalid <= 0;
        else if (bpend > 0 && (($random(seed) & 255) >= bdly)) begin
            m_bvalid <= 1; m_bresp <= (nb == {bresp_bad_at}) ? 2'b10 : 2'b00; bpend = bpend - 1; nb = nb + 1;
        end
    end
    // ---- AXI-Lite master ----
    task wr(input [15:0] a, input [31:0] d);
        begin
            @(posedge aclk); awaddr <= a; wdata <= d; awvalid <= 1; wvalid <= 1;
            @(posedge aclk); while (!awready) @(posedge aclk);
            awvalid <= 0; wvalid <= 0;
            while (!bvalid) @(posedge aclk);
        end
    endtask
    task rd(input [15:0] a, output [31:0] d);
        begin
            @(posedge aclk); araddr <= a; arvalid <= 1;
            @(posedge aclk); while (!arready) @(posedge aclk);
            arvalid <= 0;
            while (!rvalid) @(posedge aclk);
            d = rdata;
        end
    endtask
    reg [31:0] xw [0:{nxw}-1];
    reg [31:0] d, t0r;
    integer i, j, t;
    initial begin
        $readmemh("{wfile}", mem);
        $readmemh("{xfile}", xw);
        if ({mode} & 1) $readmemh("{xbfile}", mem, {xidx});
        repeat (4) @(posedge aclk); prst <= 0; @(posedge aclk); aresetn <= 1; repeat (5) @(posedge aclk);
        rd(16'h0000, d); $display("ID %h", d);
        rd(16'h0024, d); $display("PARAMS %h", d);
        rd(16'h0030, t0r); repeat (1000) @(posedge aclk); rd(16'h0030, d); $display("TICKS %0d", d - t0r);
        if (!({mode} & 1))
            for (i = 0; i < {nchunk}; i = i + 1)
                for (j = 0; j < {xwords}; j = j + 1) wr(16'h4000 + i * 32 + j * 4, xw[i * {xwords} + j]);
        wr(16'h000C, {nchunk}); wr(16'h0010, {ngroup});
        wr(16'h0014, 32'h{base_lo:x}); wr(16'h0018, 32'h{base_hi:x}); wr(16'h0028, {maxout});
        wr(16'h003C, {mode});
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
        for (i = 0; i < {ngroup}; i = i + 1)
            for (j = 0; j < {awords}; j = j + 1) begin rd(16'h8000 + i * 16 + j * 4, d); $display("ACC %0d %0d %h", i, j, d); end
        if ({mode} & 2)
            for (i = 0; i < {ngroup}; i = i + 1) $display("YB %0d %h", i, mem[{yidx} + i]);
        $display("NWRITES %0d", nwrites);
        $display("AXIBAD %0d", bad);
        $finish;
    end
endmodule
"""


def build_core():
    """Compile the core TDL and prove it at the engine's own size (and a small one) before use."""
    import tdl
    src = open(CORE_TDL).read()
    lat = int(re.search(r"latency (\d+)", src).group(1))
    v = tdl.compile_full(src, CORE_TDL, D.L, "eng_core", D.M, False, True)[0]
    gen = CORE_TDL[:-4] + ".gen.v"
    open(gen, "w").write(v)
    for w, a in ((2, 6), (D.WT, D.A)):
        p = subprocess.run([sys.executable, "../ternary-step2/prove.py", "tile", "--rows", str(D.M), "--lanes",
                            str(D.L), "--w", str(w), "--a", str(a), "--candidate", gen, "--top", "eng_core"],
                           capture_output=True, text=True)
        if p.returncode or f"LATENCY={lat}" not in p.stdout:
            sys.exit(f"core NOT proven at W={w}, A={a}:\n{p.stdout[-1500:]}{p.stderr[-800:]}")
    print(f"  core {CORE_TDL}: proven at (2,6) and ({D.WT},{D.A}), latency {lat}", flush=True)
    return gen, lat


def case_files(name, Wm, x, lat, work, gap=64, ardly=64, maxout=8, seed=1, corrupt=None, ngroup=None,
               dut="tern_eng", ports=None, pwropt=(), mode=0, ctrl=1, wdly=64, bdly=64, bresp_bad_at=-1,
               y_misalign=False):
    """Write the DDR image, the x words and the testbench for y = Wm @ x into `work`; returns
    (tb file name, number of row groups read back). corrupt=(beat, slot) changes one weight in the
    DDR image to another valid trit (a planted fault; the expected result stays the true one). dut/ports: the module to
    test and the port names it has (a routed netlist drops unused ports). pwropt: extra inputs that Vivado's BRAM power
    optimisation added and wired to proc_sys_reset's internal reset register; the testbench drives them from `prst`.
    mode: MODE register (bit 0 activations from DDR, bit 1 results to DDR); ctrl: CTRL value (1 start, 2 start all
    through go_out -> go_in); wdly/bdly: random stalls of the write channels; bresp_bad_at: that write burst gets a
    SLVERR response (planted); y_misalign: YADDR 16 bytes off a 4 KB boundary (planted)."""
    os.makedirs(work, exist_ok=True)
    data, C, G = D.pack_weights(Wm)
    beats = np.frombuffer(data, dtype=np.uint8).reshape(-1, 16).copy()
    if corrupt:                               # (beat, slot): that weight becomes another valid trit
        b, slot = corrupt
        byte, sh = (2 * slot) // 8, (2 * slot) % 8
        old = (beats[b, byte] >> sh) & 3
        beats[b, byte] = (int(beats[b, byte]) & (0xFF ^ (3 << sh))) | ({0: 1, 1: 2, 2: 0}[int(old)] << sh)
    wfile, xfile = f"{name}.w.hex", f"{name}.x.hex"
    with open(os.path.join(work, wfile), "w") as f:
        for row in beats:
            f.write(row[::-1].tobytes().hex() + "\n")          # little-endian bytes -> 128-bit hex
    xw = D.x_words(x)
    with open(os.path.join(work, xfile), "w") as f:
        for v in xw.reshape(-1):
            f.write(f"{int(v):08x}\n")
    ng = G if ngroup is None else ngroup
    # DDR image: weights, then the activations (int8, 16 lanes per beat), then room for the results (int32,
    # M rows per beat), each region starting on a 4 KB boundary (256 beats)
    al = lambda n: (n + 255) // 256 * 256
    xidx = al(len(beats))
    yidx = al(xidx + C)
    nbeats = yidx + max(ng, 1)
    xbfile = f"{name}.xb.hex"
    xb = np.asarray(x, dtype=np.int64).astype(np.int8).view(np.uint8).reshape(C, 16)
    with open(os.path.join(work, xbfile), "w") as f:
        for row in xb:
            f.write(row[::-1].tobytes().hex() + "\n")
    xaddr, yaddr = BASE + xidx * 16, BASE + yidx * 16 + (16 if y_misalign else 0)
    timeout = max(200, 4 * len(beats) // 200 + 200)
    tb = TB.format(lat=lat, nbeats=nbeats, seed=seed, gap=gap, ardly=ardly, base=BASE, nxw=xw.size,
                   wfile=wfile, xfile=xfile, nchunk=C, ngroup=ng, xwords=D.XW, awords=D.AW, maxout=maxout,
                   base_lo=BASE & 0xFFFFFFFF, base_hi=BASE >> 32, timeout=timeout,
                   watch=4 * (timeout * 220 + 20 * (xw.size + 4 * ng) + 20000),
                   wdly=wdly, bdly=bdly, bresp_bad_at=bresp_bad_at, mode=mode, ctrl=ctrl, xbfile=xbfile, xidx=xidx,
                   yidx=yidx, ybase=BASE + yidx * 16, ybeats=max(ng, 1),
                   xaddr_lo=xaddr & 0xFFFFFFFF, xaddr_hi=xaddr >> 32, yaddr_lo=yaddr & 0xFFFFFFFF, yaddr_hi=yaddr >> 32)
    if dut != "tern_eng":
        tb = tb.replace(f"tern_eng #(.LAT({lat})) dut", f"{dut} dut")
    if ports is not None:                     # keep only connections the module really has
        tb = re.sub(r"\.(s_axi_\w+|m_axi_\w+)\(([^()]*)\),?\s*",
                    lambda m: m.group(0) if m.group(1) in ports else "", tb)
        tb = re.sub(r",\s*\);", ");", tb)
    if pwropt:
        conn = "".join(f".{pn}(prst), " for pn in pwropt)
        assert tb.count("dut (.aclk(aclk),") == 1
        tb = tb.replace("dut (.aclk(aclk),", f"dut ({conn}.aclk(aclk),")
    tbf = f"{name}_tb.v"
    open(os.path.join(work, tbf), "w").write(tb)
    return tbf, ng


def check_output(out, Wm, x, ng, mode=0):
    """Parse the testbench output; returns (rows_ok, info). With mode bit 1 a row is ok only if both the acc memory
    and the int32 result the engine wrote to DDR are right."""
    info = {k: int(v, 16) if k in ("STATUS",) else int(v)
            for k, v in re.findall(r"^(STATUS|CYCLES|BEATS|RRESP|AXIBAD|TICKS|TSTART|TDONE|YERR|XCYC|YCYC|NWRITES) (\S+)",
                                   out, re.M)}
    acc = re.findall(r"^ACC (\d+) (\d+) (\S+)", out, re.M)
    words = np.zeros((ng, D.AW), dtype=np.uint32)
    unknown = 0
    for g, j, v in acc:
        if re.fullmatch(r"[0-9a-f]{8}", v):
            words[int(g), int(j)] = int(v, 16)
        else:
            unknown += 1                       # x/z bits: memory never written
    info["unknown_words"] = unknown
    want = D.reference(Wm, x)
    if not 1000 <= info.get("TICKS", -1) <= 1020:  # 1000 clocks + one register read between the two TICKS reads
        return np.zeros(len(want), bool), dict(info, broken="TICKS clock counter wrong")
    if info.get("STATUS") == 2 and info.get("TDONE", -1) - info.get("TSTART", 0) != info.get("CYCLES"):
        return np.zeros(len(want), bool), dict(info, broken="DONE_TICK - START_TICK != CYCLES")
    if not (mode & 2) and info.get("NWRITES", 0):
        return np.zeros(len(want), bool), dict(info, broken="engine wrote to DDR without MODE bit 1")
    if "ID 7e2e0003" not in out or len(acc) != ng * D.AW:
        return np.zeros(len(want), bool), dict(info, broken="ID register wrong or results missing: " + out[-600:])
    if unknown:
        return np.zeros(len(want), bool), info
    try:
        got = D.acc_rows(words)
    except ValueError as e:
        return np.zeros(len(want), bool), dict(info, decode_error=str(e))
    ok = got[:len(want)] == want[:len(got)]
    if mode & 2:                               # the int32 results the engine wrote to DDR
        yb = re.findall(r"^YB (\d+) (\S+)", out, re.M)
        if len(yb) != ng or not all(re.fullmatch(r"[0-9a-f]{32}", v) for _, v in yb):
            return np.zeros(len(want), bool), dict(info, broken="results missing in DDR")
        ydd = np.frombuffer(b"".join(bytes.fromhex(v)[::-1] for _, v in yb), dtype="<i4").astype(np.int64)
        yok = ydd[:len(want)] == want[:len(ydd)]
        info["ddr_bad_rows"] = [int(r) for r in np.nonzero(~yok)[0][:8]]
        ok = ok & yok
    info["bad_rows"] = [int(r) for r in np.nonzero(~ok)[0][:8]]
    return ok, info


def run(name, Wm, x, gen, lat, **kw):
    """Simulate y = Wm @ x in iverilog (shell RTL + compiled core); returns (rows_ok, info)."""
    tbf, ng = case_files(name, Wm, x, lat, WORK, **kw)
    exe = f"{name}.vvp"
    src = [os.path.relpath(f, WORK) for f in ["engine/eng_shell.v", CONV, gen] + LIB]
    p = subprocess.run(["iverilog", "-g2005", "-o", exe, "-s", "tb", tbf] + src, cwd=WORK,
                       capture_output=True, text=True)
    if p.returncode:
        sys.exit("iverilog failed:\n" + p.stderr[-3000:])
    t0 = time.time()
    p = subprocess.run(["vvp", "-n", exe], cwd=WORK, capture_output=True, text=True)
    ok, info = check_output(p.stdout, Wm, x, ng, kw.get("mode", 0))
    info["seconds"] = round(time.time() - t0, 1)
    return ok, info


def main():
    os.chdir(HERE)
    t_all = time.time()
    gen, lat = build_core()
    rng = np.random.default_rng(7)
    good = True

    def check(cond, what, info):
        nonlocal good
        good &= bool(cond)
        print(f"  {'ok   ' if cond else 'FAIL '} {what}  ({info})", flush=True)

    # 1. small random case, random bus gaps and delays
    Wm = rng.integers(-1, 2, (64, 96)); x = rng.integers(-127, 128, 96)
    ok, info = run("small", Wm, x, gen, lat)
    check(ok.all() and info.get("STATUS") == 2 and info.get("AXIBAD") == 0 and info.get("BEATS") == 6 * 16,
          "64 x 96 random matrix, random bus gaps: all rows exact", info)
    # 2. no gaps (one beat per clock): cycles close to beats
    ok, info = run("nogap", Wm, x, gen, lat, gap=0, ardly=0, maxout=16)
    check(ok.all() and info.get("STATUS") == 2 and info["CYCLES"] <= info["BEATS"] + 64,
          "same matrix, no bus gaps: exact, about one beat per clock", info)
    # 3. extremes: the full activation range (+-364) with all-equal weights; multi-burst (K = 1024)
    Wm = np.ones((64, 1024), dtype=int); Wm[1::2] = -1; Wm[2::4] = 0
    x = np.full(1024, D.XMAX); x[1::3] = -D.XMAX
    ok, info = run("extreme", Wm, x, gen, lat, gap=32)
    check(ok.all() and info.get("STATUS") == 2 and info.get("AXIBAD") == 0,
          "extreme values (|x| = 364, 1024 lanes, 16 bursts): exact", info)
    # 4. planted: one weight bit flipped in DDR (beat 37, bit 77 -> row g*M + m with g = 37 % G)
    Wm = rng.integers(-1, 2, (64, 96)); x = rng.integers(-127, 128, 96)
    G = 64 // D.M
    ok, info = run("planted_weight", Wm, x, gen, lat, corrupt=(37, 38))
    row = (37 % G) * D.M + 38 // D.L
    check((not ok.all()) and info["bad_rows"] == [row] or info.get("decode_error"),
          f"PLANTED one weight changed in memory: caught, only row {row} wrong", info)
    # 4b. the smallest allowed number of row groups (G = latency + 4): results come back just in time
    Wm = rng.integers(-1, 2, ((lat + 4) * D.M, 64)); x = rng.integers(-128, 128, 64)
    ok, info = run("min_g", Wm, x, gen, lat, gap=0, ardly=0, maxout=16)
    check(ok.all() and info.get("STATUS") == 2, f"smallest allowed G = {lat + 4} row groups, no bus gaps: exact", info)
    # 5. planted: too few row groups for the pipeline -> the engine refuses (error bit)
    Wm = rng.integers(-1, 2, (8 * D.M, 32)); x = rng.integers(-127, 128, 32)
    ok, info = run("planted_small_g", Wm, x, gen, lat, ngroup=8)
    check(info.get("STATUS") == 6 and info.get("BEATS") == 0,
          "PLANTED G = 8 < latency + 4: engine refuses to start (error bit)", info)
    # ---- milestone 3: activations from DDR, results to DDR, start all ----
    Wm = rng.integers(-1, 2, (64, 96)); x = rng.integers(-128, 128, 96); x[:2] = [-128, 127]
    ok, info = run("dma", Wm, x, gen, lat, mode=3, ctrl=2)
    check(ok.all() and info.get("STATUS") == 2 and info.get("AXIBAD") == 0 and info.get("NWRITES") == 16
          and info.get("YERR") == 0 and info.get("XCYC", 0) > 0 and info.get("YCYC", 0) > 0,
          "x from DDR, y to DDR, started by start-all (go_out -> go_in), random stalls on every channel: exact", info)
    ok, info = run("dma_nogap", Wm, x, gen, lat, mode=3, ctrl=2, gap=0, ardly=0, wdly=0, bdly=0, maxout=16)
    check(ok.all() and info.get("STATUS") == 2 and info.get("YCYC", 1e9) <= 16 + 40 and info.get("XCYC", 1e9) <= 6 + 40,
          "same, no stalls: x phase and y phase each about one beat per clock", info)
    for m, what in ((1, "x from DDR only (results read over AXI-Lite)"), (2, "y to DDR only (x written over AXI-Lite)")):
        ok, info = run(f"mode{m}", Wm, x, gen, lat, mode=m)
        check(ok.all() and info.get("STATUS") == 2 and info.get("AXIBAD") == 0, f"{what}: exact", info)
    Wm2 = rng.integers(-1, 2, (300 * D.M, 32)); x2 = rng.integers(-128, 128, 32)
    ok, info = run("dma_big_g", Wm2, x2, gen, lat, mode=3, ctrl=2, gap=16, ardly=16, wdly=32, bdly=32)
    check(ok.all() and info.get("STATUS") == 2 and info.get("AXIBAD") == 0 and info.get("NWRITES") == 300,
          "300 row groups: results in two write bursts (256 + 44) across a 4 KB boundary: exact", info)
    ok, info = run("planted_bresp", Wm, x, gen, lat, mode=3, ctrl=2, bresp_bad_at=0)
    check(info.get("STATUS") == 6 and (info.get("YERR", 0) >> 16) == 1,
          "PLANTED the memory answers one result write with an error: engine reports it (error bit, YERR)", info)
    ok, info = run("planted_yalign", Wm, x, gen, lat, mode=3, y_misalign=True)
    check(info.get("STATUS") == 6 and info.get("BEATS") == 0 and info.get("NWRITES") == 0,
          "PLANTED result address not 4 KB aligned: engine refuses to start", info)
    if "--layer" in sys.argv:
        npz = "engine/data/l0_qproj.npz"
        if not os.path.exists(npz):
            sys.exit(f"no {npz}: run  PYTHONPATH=~/.local/lib/ternary-demo python3 engine/eng_layer.py prepare")
        Z = np.load(npz)
        t = 1                                                    # token 'T'
        ok, info = run("layer", Z["w"], Z["x"][t], gen, lat, gap=16, ardly=16, maxout=16, mode=3, ctrl=2, wdly=16, bdly=16)
        check(ok.all() and info.get("STATUS") == 2 and info.get("AXIBAD") == 0,
              f"REAL layer 0 q_proj, all 2560 x 2560, token {str(Z['pieces'][t])!r}: every row exact", info)
    print(f"ENGINE SIMULATION: {'ALL PASS' if good else 'FAILED'} ({time.time() - t_all:.0f} s)")
    sys.exit(0 if good else 1)


if __name__ == "__main__":
    main()
