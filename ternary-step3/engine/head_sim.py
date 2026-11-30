#!/usr/bin/env python3
"""PC simulation of the output-layer engine (engine/head_eng.v) against exact integer numpy, with planted faults.

    python3 engine/head_sim.py           all checks (~1 min)
    python3 engine/head_sim.py --real    plus 4096 real rows of the output layer with a real hidden state (~2 min;
                                         needs engine/data/model/head_w.bin from engine/lm_head.py prepare)

(run from ternary-step3/). iverilog runs head_eng.v with a testbench that plays DDR: an AXI4 slave that checks every
burst (16-byte beats, INCR, no 4 KB crossing, inside its buffer, W never before its AW, wlast in place, all strobes)
with random accept delays and data gaps. Expected sums are computed in int64. Written 19 Nov 2026 (engine milestone 6)."""
import os, re, subprocess, sys, time
import numpy as np
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
WORK = "engine/sim_head"
BASE = 0x0070000000
SRC = "engine/head_eng.v"

TB = r"""`timescale 1ns/1ps
module tb;
    reg aclk = 0, aresetn = 0;
    reg prst = 1;
    always #2 aclk = ~aclk;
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
    head_eng dut (.aclk(aclk), .aresetn(aresetn), .go_in(go), .go_out(go),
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
    // ---- DDR model: weights at BASE, activations (int16) at XBASE, results (int64 pairs) at YBASE ----
    reg [127:0] mem [0:{nbeats}-1];
    integer seed = {seed}, gap = {gap}, ardly = {ardly}, wdly = {wdly}, bdly = {bdly}, bad = 0, nwrites = 0;
    reg [39:0] qa [0:63]; reg [8:0] ql [0:63]; integer qh = 0, qt = 0, bi = 0;
    always @(posedge aclk) begin
        if (m_arvalid && m_arready) begin
            if (m_araddr[3:0] != 0 || m_arsize != 3'b100 || m_arburst != 2'b01) begin
                $display("AXI ERROR: burst at %h size %0d type %0d", m_araddr, m_arsize, m_arburst); bad = bad + 1; end
            if ({{28'd0, m_araddr[11:0]}} + (m_arlen + 1) * 16 > 4096) begin
                $display("AXI ERROR: burst at %h len %0d crosses 4 KB", m_araddr, m_arlen + 1); bad = bad + 1; end
            if (m_araddr < 40'h{base:x} || m_araddr + (m_arlen + 1) * 16 > 40'h{base:x} + {yidx} * 16) begin
                $display("AXI ERROR: burst at %h len %0d outside the input buffers", m_araddr, m_arlen + 1); bad = bad + 1; end
            qa[qt % 64] = m_araddr; ql[qt % 64] = m_arlen; qt = qt + 1;
        end
        m_arready <= (qt - qh < 32) && (($random(seed) & 255) >= ardly);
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
    reg [31:0] d, t0r;
    integer i, t;
    initial begin
        $readmemh("{memfile}", mem);
        repeat (4) @(posedge aclk); prst <= 0; @(posedge aclk); aresetn <= 1; repeat (5) @(posedge aclk);
        rd(16'h0000, d); $display("ID %h", d);
        rd(16'h0024, d); $display("PARAMS %h", d);
        rd(16'h0030, t0r); repeat (1000) @(posedge aclk); rd(16'h0030, d); $display("TICKS %0d", d - t0r);
        wr(16'h000C, {nchunk}); wr(16'h0010, {nrows});
        wr(16'h0014, 32'h{base_lo:x}); wr(16'h0018, 32'h{base_hi:x}); wr(16'h0028, {maxout});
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
        rd(16'h0058, d); $display("ROWS %0d", d);
        for (i = 0; i < {ybeats}; i = i + 1) $display("YB %0d %h", i, mem[{yidx} + i]);
        $display("NWRITES %0d", nwrites);
        $display("AXIBAD %0d", bad);
        $finish;
    end
endmodule
"""


def layout(q, x):
    """DDR image (list of 16-byte beats): weights row-major from beat 0, x (int16) and results each 4 KB aligned."""
    R, K = q.shape
    assert K % 16 == 0
    C = K // 16
    al = lambda n: (n + 255) // 256 * 256
    wb = np.ascontiguousarray(q.astype(np.int8)).view(np.uint8).reshape(-1, 16)
    xidx = al(len(wb))
    xb = np.asarray(x, np.int64).astype("<i2").view(np.uint8).reshape(-1, 16)
    yidx = al(xidx + len(xb))
    ybeats = (R + 1) // 2
    return C, wb, xidx, xb, yidx, ybeats


def case(name, q, x, work=WORK, gap=64, ardly=64, wdly=64, bdly=64, maxout=8, seed=1, ctrl=1, corrupt=None,
         bresp_bad_at=-1, y_misalign=False, nchunk=None, dut="head_eng", ports=None, pwropt=()):
    """Write the DDR image + testbench for S = q @ x. corrupt=(row, lane, new int8 value): a planted weight change in
    DDR (the expected result stays the true one). Returns (tb file, ybeats)."""
    os.makedirs(work, exist_ok=True)
    C, wb, xidx, xb, yidx, ybeats = layout(q, x)
    wb = wb.copy()
    if corrupt:
        r, k, v = corrupt
        wb.reshape(-1)[r * q.shape[1] + k] = np.uint8(np.int8(v).view(np.uint8))
    nbeats = yidx + ybeats
    img = np.zeros((nbeats, 16), np.uint8)
    img[:len(wb)] = wb
    img[xidx:xidx + len(xb)] = xb
    memfile = f"{name}.mem.hex"
    with open(os.path.join(work, memfile), "w") as f:
        for row in img:
            f.write(row[::-1].tobytes().hex() + "\n")
    xaddr, yaddr = BASE + xidx * 16, BASE + yidx * 16 + (16 if y_misalign else 0)
    timeout = max(200, 4 * len(wb) // 200 + 200)
    tb = TB.format(watch=4 * (timeout * 220 + 20000), nbeats=nbeats, seed=seed, gap=gap, ardly=ardly, wdly=wdly,
                   bdly=bdly, base=BASE, yidx=yidx, ybase=BASE + yidx * 16, ybeats=ybeats, bresp_bad_at=bresp_bad_at,
                   memfile=memfile, nchunk=C if nchunk is None else nchunk, nrows=q.shape[0],
                   base_lo=BASE & 0xFFFFFFFF, base_hi=BASE >> 32, maxout=maxout,
                   xaddr_lo=xaddr & 0xFFFFFFFF, xaddr_hi=xaddr >> 32, yaddr_lo=yaddr & 0xFFFFFFFF, yaddr_hi=yaddr >> 32,
                   ctrl=ctrl, timeout=timeout)
    if dut != "head_eng":
        tb = tb.replace("head_eng dut", f"{dut} dut")
    if ports is not None:
        tb = re.sub(r"\.(s_axi_\w+|m_axi_\w+)\(([^()]*)\),?\s*", lambda m: m.group(0) if m.group(1) in ports else "", tb)
        tb = re.sub(r",\s*\);", ");", tb)
    if pwropt:
        conn = "".join(f".{pn}(prst), " for pn in pwropt)
        tb = tb.replace("dut (.aclk(aclk),", f"dut ({conn}.aclk(aclk),")
    tbf = f"{name}_tb.v"
    open(os.path.join(work, tbf), "w").write(tb)
    return tbf, ybeats


def check(out, q, x):
    """Parse the testbench output. Returns (rows_ok bool array, info)."""
    info = {k: int(v, 16) if k == "STATUS" else int(v)
            for k, v in re.findall(r"^(STATUS|CYCLES|BEATS|RRESP|AXIBAD|TICKS|TSTART|TDONE|YERR|XCYC|ROWS|NWRITES) (\S+)",
                                   out, re.M)}
    R = q.shape[0]
    want = q.astype(np.int64) @ np.asarray(x, np.int64)
    zero = np.zeros(R, bool)
    if "WATCHDOG" in out:
        return zero, dict(info, broken="simulation hung")
    if "ID 7e2e8001" not in out:
        return zero, dict(info, broken="ID register wrong: " + out[-400:])
    if not 1000 <= info.get("TICKS", -1) <= 1020:
        return zero, dict(info, broken="TICKS clock counter wrong")
    if info.get("STATUS") == 2 and info.get("TDONE", -1) - info.get("TSTART", 0) != info.get("CYCLES"):
        return zero, dict(info, broken="DONE_TICK - START_TICK != CYCLES")
    yb = re.findall(r"^YB (\d+) (\S+)", out, re.M)
    if len(yb) != (R + 1) // 2:
        return zero, dict(info, broken="results missing")
    if not all(re.fullmatch(r"[0-9a-f]{32}", v) for _, v in yb):
        return zero, dict(info, unknown="x/z in results")
    got = np.frombuffer(b"".join(bytes.fromhex(v)[::-1] for _, v in yb), "<i8")[:R]
    ok = got == want
    info["bad_rows"] = [int(r) for r in np.nonzero(~ok)[0][:8]]
    return ok, info


def run(name, q, x, **kw):
    tbf, _ = case(name, q, x, **kw)
    exe = f"{name}.vvp"
    p = subprocess.run(["iverilog", "-g2005", "-o", exe, "-s", "tb", tbf, os.path.relpath(SRC, WORK)], cwd=WORK,
                       capture_output=True, text=True)
    if p.returncode:
        sys.exit("iverilog failed:\n" + p.stderr[-3000:])
    t0 = time.time()
    p = subprocess.run(["vvp", "-n", exe], cwd=WORK, capture_output=True, text=True)
    ok, info = check(p.stdout, q, x)
    info["seconds"] = round(time.time() - t0, 1)
    return ok, info


def main():
    os.chdir(HERE)
    t_all = time.time()
    rng = np.random.default_rng(5)
    good = True

    def ck(cond, what, info):
        nonlocal good
        good &= bool(cond)
        print(f"  {'ok   ' if cond else 'FAIL '} {what}  ({info})", flush=True)

    fin = lambda i: i.get("STATUS") == 2 and i.get("AXIBAD") == 0 and i.get("YERR") == 0
    q = rng.integers(-128, 128, (37, 96)); x = rng.integers(-32768, 32768, 96)
    ok, info = run("small", q, x)
    ck(ok.all() and fin(info) and info["BEATS"] == 37 * 6 and info["ROWS"] == 37,
       "37 x 96 random int8 x int16 (odd row count), random bus gaps and stalls: every sum exact", info)
    ok, info = run("nogap", q, x, gap=0, ardly=0, wdly=0, bdly=0, maxout=16)
    ck(ok.all() and fin(info) and info["CYCLES"] <= info["BEATS"] + 12 + 80,
       "same, no stalls: about one weight beat per clock", info)
    qe = np.full((4, 8192), -128); qe[1] = 127; qe[2, ::2] = 127; qe[3] = -128
    xe = np.full(8192, -32768); xe[3::2] = 32767
    ok, info = run("extreme", qe, xe, gap=8, ardly=8)
    ck(ok.all() and fin(info), "extremes: K = 8192 (C = 512), |q| = 128, |x| = 32768: 36-bit sums exact", info)
    q2 = rng.integers(-128, 128, (701, 16)); x2 = rng.integers(-32768, 32768, 16)
    ok, info = run("manyrows", q2, x2, gap=16, ardly=16, wdly=16, bdly=16, ctrl=2)
    ck(ok.all() and fin(info) and info["NWRITES"] == 351,
       "701 rows of one chunk (a result every clock), 23 write bursts across 4 KB boundaries, start-all: exact", info)
    ok, info = run("planted_weight", q, x, corrupt=(22, 40, 99 if q[22, 40] != 99 else -99))
    ck((not ok.all()) and info["bad_rows"] == [22] and info.get("STATUS") == 2,
       "PLANTED one weight changed in DDR (row 22, lane 40): only row 22 wrong", info)
    ok, info = run("planted_bresp", q, x, bresp_bad_at=1)
    ck(info.get("STATUS") == 6 and (info.get("YERR", 0) >> 16) == 1,
       "PLANTED the memory answers one result burst with an error: error bit + YERR", info)
    ok, info = run("planted_yalign", q, x, y_misalign=True)
    ck(info.get("STATUS") == 6 and info.get("BEATS") == 0 and info.get("NWRITES") == 0,
       "PLANTED result address not 4 KB aligned: refused", info)
    ok, info = run("planted_c0", q, x, nchunk=0)
    ck(info.get("STATUS") == 6 and info.get("BEATS") == 0, "PLANTED NCHUNK = 0: refused", info)
    q3 = rng.integers(-128, 128, (1200, 16)); x3 = rng.integers(-32768, 32768, 16)
    ok, info = run("planted_overflow", q3, x3, gap=0, ardly=0, wdly=250, bdly=250)
    ck(info.get("STATUS") == 6 and (info.get("YERR", 0) & 0xFFFF) > 0,
       "PLANTED write channel nearly blocked, a result every clock: queue overflow REPORTED (error bit), not silent", info)
    if "--real" in sys.argv:
        f = "engine/data/model/head_w.bin"
        if not os.path.exists(f):
            sys.exit(f"no {f}: run python3 engine/lm_head.py prepare")
        import lm_head as LH
        Q = np.memmap(f, np.int8, "r", shape=(LH.V, LH.K))
        h = np.load("engine/out4/board_out.npz")["hfinal"][20]
        xq = LH.quant_x(h)[0]
        ok, info = run("real", np.asarray(Q[:4096]), xq, gap=16, ardly=16, wdly=16, bdly=16, maxout=16)
        ck(ok.all() and fin(info), "REAL output layer rows 0-4095 (int8) x a real hidden state (int16): every sum exact", info)
    print(f"HEAD ENGINE SIMULATION: {'ALL PASS' if good else 'FAILED'} ({time.time() - t_all:.0f} s)")
    sys.exit(0 if good else 1)


if __name__ == "__main__":
    sys.path.insert(0, os.path.join(HERE, "engine"))
    main()
