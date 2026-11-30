// head_eng: the output-layer engine (engine milestone 6, 19 Nov 2026). NOT proven: checked by simulation against
// exact integer numpy (engine/head_sim.py), as a routed netlist in xsim (build_eng.py --head), and on the board, where
// the PC audit recomputes every sum (engine/eng_model.py).
//
// Computes S[r] = sum_k q[r][k] * x[k] for an int8 matrix q (R x K, K = 16*C) streamed from DDR row by row
// (row r = C beats of 16 int8 weights, lane k of beat c at byte k) and int16 activations x (K values from DDR at
// XADDR, 8 lanes per beat: chunk c = beats 2c and 2c+1). Each sum is exact (36 bits worst case: 127 * 32767 * 8192),
// written to DDR at YADDR as int64, two rows per 128-bit beat (row 2i in the low half), in bursts of up to 16 beats
// that start only when all their data is queued (one beat per clock). The read pipeline never stalls (rready = 1); the result queue holds
// QD beats (2*QD rows): if the write channel stalls longer than that, the engine sets the error bit (QOVF), never
// silently drops a result.
//
// AXI-Lite (16-bit byte addresses), 32-bit words:
//   0x00 ID (0x7E2E8001)   0x04 CTRL (bit0 start, bit1 start all heads via go_out)   0x08 STATUS (bit0 busy, bit1 done, bit2 error)
//   0x0C NCHUNK C (1..XD)  0x10 NROWS R (>= 1)    0x14 ADDR_LO 0x18 ADDR_HI (weights, 4 KB aligned)
//   0x1C CYCLES   0x20 BEATS (weight beats received)   0x24 PARAMS {L:8, wbits:8, xbits:8, pipeline:8}
//   0x28 MAXOUT (read bursts in flight, default 8)    0x2C RRESP errors   0x30 TICKS   0x34 START_TICK   0x38 DONE_TICK
//   0x40 XADDR_LO 0x44 XADDR_HI   0x48 YADDR_LO 0x4C YADDR_HI (4 KB aligned)
//   0x50 YERR {BRESP errors[31:16], queue overflows[15:0]}   0x54 XCYCLES   0x58 ROWS (results queued)
(* DONT_TOUCH = "yes" *)
module head_eng #(parameter XD = 512, parameter QD = 64, parameter QB = 6) (
    (* X_INTERFACE_INFO = "xilinx.com:signal:clock:1.0 aclk CLK" *)
    (* X_INTERFACE_PARAMETER = "ASSOCIATED_BUSIF s_axi:m_axi, ASSOCIATED_RESET aresetn" *)
    input  wire          aclk,
    (* X_INTERFACE_INFO = "xilinx.com:signal:reset:1.0 aresetn RST" *)
    (* X_INTERFACE_PARAMETER = "POLARITY ACTIVE_LOW" *)
    input  wire          aresetn,
    input  wire          go_in,
    output reg           go_out,
    input  wire [15:0]   s_axi_awaddr,
    input  wire [2:0]    s_axi_awprot,
    input  wire          s_axi_awvalid,
    output reg           s_axi_awready,
    input  wire [31:0]   s_axi_wdata,
    input  wire [3:0]    s_axi_wstrb,
    input  wire          s_axi_wvalid,
    output reg           s_axi_wready,
    output wire [1:0]    s_axi_bresp,
    output reg           s_axi_bvalid,
    input  wire          s_axi_bready,
    input  wire [15:0]   s_axi_araddr,
    input  wire [2:0]    s_axi_arprot,
    input  wire          s_axi_arvalid,
    output reg           s_axi_arready,
    output reg  [31:0]   s_axi_rdata,
    output wire [1:0]    s_axi_rresp,
    output reg           s_axi_rvalid,
    input  wire          s_axi_rready,
    output reg  [39:0]   m_axi_araddr,
    output reg  [7:0]    m_axi_arlen,
    output wire [2:0]    m_axi_arsize,
    output wire [1:0]    m_axi_arburst,
    output wire [3:0]    m_axi_arcache,
    output wire [2:0]    m_axi_arprot,
    output wire          m_axi_arlock,
    output wire [3:0]    m_axi_arqos,
    output reg           m_axi_arvalid,
    input  wire          m_axi_arready,
    input  wire [127:0]  m_axi_rdata,
    input  wire [1:0]    m_axi_rresp,
    input  wire          m_axi_rlast,
    input  wire          m_axi_rvalid,
    output wire          m_axi_rready,
    output reg  [39:0]   m_axi_awaddr,
    output reg  [7:0]    m_axi_awlen,
    output wire [2:0]    m_axi_awsize,
    output wire [1:0]    m_axi_awburst,
    output wire [3:0]    m_axi_awcache,
    output wire [2:0]    m_axi_awprot,
    output wire          m_axi_awlock,
    output wire [3:0]    m_axi_awqos,
    output reg           m_axi_awvalid,
    input  wire          m_axi_awready,
    output wire [127:0]  m_axi_wdata,
    output wire [15:0]   m_axi_wstrb,
    output wire          m_axi_wlast,
    output wire          m_axi_wvalid,
    input  wire          m_axi_wready,
    input  wire [1:0]    m_axi_bresp,
    input  wire          m_axi_bvalid,
    output wire          m_axi_bready
);
    localparam PL = 5;                                   // weight beat -> accumulator: x read, x reg, products, 4-sums, sum
    localparam [31:0] PARAMS = (16 << 24) | (8 << 16) | (16 << 8) | PL;
    localparam [1:0] PI = 2'd0, PX = 2'd1, PW = 2'd2, PE = 2'd3;   // init (latch totals), x, weights, end (drain + writes)
    localparam BL = 16;                                  // result beats per write burst

    assign s_axi_bresp = 2'b00; assign s_axi_rresp = 2'b00;
    assign m_axi_arsize = 3'b100; assign m_axi_arburst = 2'b01; assign m_axi_arcache = 4'b0011;
    assign m_axi_arprot = 3'b000; assign m_axi_arlock = 1'b0; assign m_axi_arqos = 4'b0000;
    assign m_axi_rready = 1'b1;
    assign m_axi_awsize = 3'b100; assign m_axi_awburst = 2'b01; assign m_axi_awcache = 4'b0011;
    assign m_axi_awprot = 3'b000; assign m_axi_awlock = 1'b0; assign m_axi_awqos = 4'b0000;
    assign m_axi_wstrb = 16'hFFFF;
    assign m_axi_bready = 1'b1;

    // ---------------- control registers ----------------
    reg         busy, done, err;
    reg  [1:0]  ph;
    reg  [15:0] nchunk;
    reg  [31:0] nrows;
    reg  [39:0] base, xaddr, yaddr;
    reg  [31:0] cycles, beats, rresp_err, xcyc, rows_q;
    reg  [15:0] bresp_err, qovf;
    reg  [7:0]  maxout;
    reg  [39:0] rbase;
    reg  [31:0] rtotal, ar_beats, wtotal, ybeats;
    reg  [8:0]  outstanding;
    reg  [15:0] rc, clast;                             // chunk of the next weight beat, nchunk - 1
    reg  [15:0] xrecv;
    reg  [2:0]  icnt;
    reg  [31:0] ticks = 0;
    reg  [31:0] t_start, t_done;
    always @(posedge aclk) ticks <= ticks + 1;
    reg  [31:0] prod0, prod1;                           // nrows * nchunk, two registered stages (latched in phase PI)
    always @(posedge aclk) begin prod0 <= nrows * nchunk; prod1 <= prod0; end

    // ---------------- AXI-Lite ----------------
    reg  [15:0] rd_addr;
    reg         rd_stage;
    wire        lite_start = s_axi_awvalid && s_axi_wvalid && !s_axi_bvalid && s_axi_awaddr == 16'h0004
                             && s_axi_wdata[0] && !busy;
    wire        start_req = lite_start || (go_in && !busy);
    always @(posedge aclk) begin
        if (!aresetn) begin
            s_axi_awready <= 0; s_axi_wready <= 0; s_axi_bvalid <= 0;
            s_axi_arready <= 0; s_axi_rvalid <= 0; rd_stage <= 0; go_out <= 0;
            nchunk <= 0; nrows <= 0; base <= 0; maxout <= 8; xaddr <= 0; yaddr <= 0;
        end else begin
            s_axi_awready <= 0; s_axi_wready <= 0; go_out <= 0;
            if (s_axi_awvalid && s_axi_wvalid && !s_axi_bvalid && !s_axi_awready) begin
                s_axi_awready <= 1; s_axi_wready <= 1; s_axi_bvalid <= 1;
                if (s_axi_awaddr[7:0] == 8'h04) go_out <= s_axi_wdata[1];
                else if (!busy) case (s_axi_awaddr[7:0])
                    8'h0C: nchunk <= s_axi_wdata[15:0];
                    8'h10: nrows <= s_axi_wdata;
                    8'h14: base[31:0] <= s_axi_wdata;
                    8'h18: base[39:32] <= s_axi_wdata[7:0];
                    8'h28: maxout <= s_axi_wdata[7:0];
                    8'h40: xaddr[31:0] <= s_axi_wdata;
                    8'h44: xaddr[39:32] <= s_axi_wdata[7:0];
                    8'h48: yaddr[31:0] <= s_axi_wdata;
                    8'h4C: yaddr[39:32] <= s_axi_wdata[7:0];
                    default: ;
                endcase
            end
            if (s_axi_bvalid && s_axi_bready && !s_axi_awready) s_axi_bvalid <= 0;
            s_axi_arready <= 0;
            if (s_axi_arvalid && !rd_stage && !s_axi_rvalid && !s_axi_arready) begin
                s_axi_arready <= 1; rd_addr <= s_axi_araddr; rd_stage <= 1;
            end else if (rd_stage) begin
                rd_stage <= 0; s_axi_rvalid <= 1;
                case (rd_addr[7:0])
                    8'h00: s_axi_rdata <= 32'h7E2E8001;
                    8'h08: s_axi_rdata <= {29'd0, err, done, busy};
                    8'h0C: s_axi_rdata <= nchunk;
                    8'h10: s_axi_rdata <= nrows;
                    8'h14: s_axi_rdata <= base[31:0];
                    8'h18: s_axi_rdata <= base[39:32];
                    8'h1C: s_axi_rdata <= cycles;
                    8'h20: s_axi_rdata <= beats;
                    8'h24: s_axi_rdata <= PARAMS;
                    8'h28: s_axi_rdata <= maxout;
                    8'h2C: s_axi_rdata <= rresp_err;
                    8'h30: s_axi_rdata <= ticks;
                    8'h34: s_axi_rdata <= t_start;
                    8'h38: s_axi_rdata <= t_done;
                    8'h40: s_axi_rdata <= xaddr[31:0];
                    8'h44: s_axi_rdata <= xaddr[39:32];
                    8'h48: s_axi_rdata <= yaddr[31:0];
                    8'h4C: s_axi_rdata <= yaddr[39:32];
                    8'h50: s_axi_rdata <= {bresp_err, qovf};
                    8'h54: s_axi_rdata <= xcyc;
                    8'h58: s_axi_rdata <= rows_q;
                    default: s_axi_rdata <= 32'hDEADBEEF;
                endcase
            end
            if (s_axi_rvalid && s_axi_rready) s_axi_rvalid <= 0;
        end
    end

    // ---------------- read stream ----------------
    wire        beat_ok = busy && m_axi_rvalid;
    wire        beat_w = beat_ok && ph == PW;
    wire        beat_x = beat_ok && ph == PX;
    wire [31:0] remain = rtotal - ar_beats;
    wire [8:0]  blen = remain >= 32'd256 ? 9'd256 : remain[8:0];
    wire        issue = busy && (ph == PX || ph == PW) && !m_axi_arvalid && ar_beats < rtotal && outstanding < maxout;
    wire        burst_end = beat_ok && m_axi_rlast;

    // x memory: two block-RAM banks (lanes 0-7 and 8-15 of a chunk), written in phase X
    reg            xw_v, xw_b;
    reg  [8:0]     xw_a;
    reg  [127:0]   xw_d;
    reg  [127:0]   xlo0, xhi0, xlo, xhi;
    (* ram_style = "block" *) reg [127:0] xm_lo [0:XD-1];
    (* ram_style = "block" *) reg [127:0] xm_hi [0:XD-1];
    always @(posedge aclk) begin
        if (xw_v && !xw_b) xm_lo[xw_a] <= xw_d;
        if (xw_v && xw_b) xm_hi[xw_a] <= xw_d;
        xlo0 <= xm_lo[rc[8:0]];
        xhi0 <= xm_hi[rc[8:0]];
        xw_v <= beat_x; xw_b <= xrecv[0]; xw_a <= xrecv[9:1]; xw_d <= m_axi_rdata;
    end

    // ---------------- datapath: 16 int8 x int16 products per beat, accumulated per row ----------------
    reg          v0, v1, v2, v3;
    reg          f0, f1, f2, f3, l0, l1, l2, l3;      // first / last chunk of a row
    reg  [127:0] w0, w1;
    wire [255:0] x1 = {xhi, xlo};
    reg  signed [23:0] p2 [0:15];
    reg  signed [25:0] s3 [0:3];
    reg  signed [27:0] s4;
    reg          v4, f4, l4;
    reg  signed [47:0] acc;
    wire signed [47:0] s4x = {{20{s4[27]}}, s4};
    wire signed [47:0] nsum = f4 ? s4x : acc + s4x;
    integer k;
    always @(posedge aclk) begin
        v0 <= beat_w; w0 <= m_axi_rdata; f0 <= (rc == 0); l0 <= (rc == clast);
        v1 <= v0; w1 <= w0; f1 <= f0; l1 <= l0; xlo <= xlo0; xhi <= xhi0;
        v2 <= v1; f2 <= f1; l2 <= l1;
        for (k = 0; k < 16; k = k + 1) p2[k] <= $signed(w1[8*k +: 8]) * $signed(x1[16*k +: 16]);
        v3 <= v2; f3 <= f2; l3 <= l2;
        for (k = 0; k < 4; k = k + 1) s3[k] <= p2[4*k] + p2[4*k+1] + p2[4*k+2] + p2[4*k+3];
        v4 <= v3; f4 <= f3; l4 <= l3;
        s4 <= s3[0] + s3[1] + s3[2] + s3[3];
        if (v4) acc <= nsum;
    end
    wire         row_done = v4 && l4;

    // ---------------- result queue (int64 pairs, distributed RAM) and write bursts ----------------
    (* ram_style = "distributed" *) reg [127:0] qm [0:QD-1];
    reg  [63:0]  lowres;
    reg          half;
    reg          qpush;
    reg  [127:0] qdat;
    reg  [31:0]  qwp, qrp;                              // beats pushed / beats sent (counters, never wrap in a run)
    reg  [31:0]  aw_beats;                              // beats covered by issued AWs
    reg  [31:0]  nbursts, aw_n, b_recv;
    wire [31:0]  qfill = qwp - qrp;
    wire [31:0]  nleft = ybeats - aw_beats;
    wire [31:0]  nlen = nleft >= BL ? BL : nleft;
    assign m_axi_wvalid = busy && qrp < qwp && qrp < aw_beats;     // never before its burst's AW
    assign m_axi_wdata = qm[qrp[QB-1:0]];
    reg  [3:0]   wbi;                                   // beat index inside the current burst
    assign m_axi_wlast = (wbi == BL - 1) || (qrp == ybeats - 1);
    wire         wfire = m_axi_wvalid && m_axi_wready;
    always @(posedge aclk) if (qpush) qm[qwp[QB-1:0]] <= qdat;

    always @(posedge aclk) begin
        if (!aresetn) begin
            busy <= 0; done <= 0; err <= 0; m_axi_arvalid <= 0; m_axi_awvalid <= 0; outstanding <= 0; ph <= PI;
            cycles <= 0; beats <= 0; rresp_err <= 0; t_start <= 0; t_done <= 0; xcyc <= 0; rows_q <= 0;
            bresp_err <= 0; qovf <= 0; xrecv <= 0; qpush <= 0; half <= 0; qwp <= 0; qrp <= 0; aw_beats <= 0;
            aw_n <= 0; b_recv <= 0; wbi <= 0; icnt <= 0;
        end else begin
            qpush <= 0;
            if (start_req) begin
                if (nchunk == 0 || nchunk > XD || nrows == 0 || base[11:0] != 0 || xaddr[11:0] != 0 || yaddr[11:0] != 0) begin
                    err <= 1; done <= 1;
                end else begin
                    busy <= 1; done <= 0; err <= 0; ph <= PI; icnt <= 0;
                    cycles <= 0; beats <= 0; rresp_err <= 0; xcyc <= 0; rows_q <= 0; bresp_err <= 0; qovf <= 0;
                    xrecv <= 0; half <= 0; qwp <= 0; qrp <= 0; aw_beats <= 0; aw_n <= 0; b_recv <= 0;
                    wbi <= 0; outstanding <= 0; ar_beats <= 0;
                    clast <= nchunk - 1; rc <= 0;
                    ybeats <= (nrows + 1) >> 1;
                    t_start <= ticks;
                end
            end else if (busy) begin
                cycles <= cycles + 1;
                if (ph == PI) begin                                // let nrows * nchunk settle through prod0/prod1
                    icnt <= icnt + 1;
                    if (icnt == 3'd4) begin
                        wtotal <= prod1; nbursts <= (ybeats + BL - 1) / BL;
                        ph <= PX; rbase <= xaddr; rtotal <= {15'd0, nchunk, 1'b0}; ar_beats <= 0;
                    end
                end
                if (issue) begin
                    m_axi_arvalid <= 1;
                    m_axi_araddr <= rbase + {ar_beats, 4'b0000};
                    m_axi_arlen <= blen - 1;
                    ar_beats <= ar_beats + blen;
                end else if (m_axi_arvalid && m_axi_arready) m_axi_arvalid <= 0;
                outstanding <= outstanding + (issue ? 1 : 0) - (burst_end ? 1 : 0);
                if (beat_ok && m_axi_rresp != 2'b00) begin rresp_err <= rresp_err + 1; err <= 1; end

                if (ph == PX) begin
                    xcyc <= xcyc + 1;
                    if (beat_x) xrecv <= xrecv + 1;
                    if (xrecv == {nchunk, 1'b0} && !xw_v) begin
                        ph <= PW; rbase <= base; rtotal <= wtotal; ar_beats <= 0;
                    end
                end
                if (beat_w) begin
                    beats <= beats + 1;
                    rc <= (rc == clast) ? 16'd0 : rc + 1;
                end
                if (ph == PW && beats == wtotal && !v0 && !v1 && !v2 && !v3 && !v4) ph <= PE;
                // results: pair rows into beats
                if (row_done) begin
                    rows_q <= rows_q + 1;
                    if (!half) begin lowres <= {{16{nsum[47]}}, nsum}; half <= 1; end
                    else begin qpush <= 1; qdat <= {{16{nsum[47]}}, nsum, lowres}; half <= 0; end
                end else if (ph == PE && half) begin
                    qpush <= 1; qdat <= {64'd0, lowres}; half <= 0;
                end
                if (qpush) begin
                    qwp <= qwp + 1;
                    if (qfill >= QD) begin qovf <= qovf + 1; err <= 1; end
                end
                // write address: a burst only when all its beats are queued
                if (!m_axi_awvalid) begin
                    if (aw_beats < ybeats && qwp - aw_beats >= nlen) begin
                        m_axi_awvalid <= 1;
                        m_axi_awaddr <= yaddr + {aw_beats, 4'b0000};
                        m_axi_awlen <= nlen - 1;
                    end
                end else if (m_axi_awready) begin
                    m_axi_awvalid <= 0; aw_n <= aw_n + 1; aw_beats <= aw_beats + nlen;
                end
                if (wfire) begin
                    qrp <= qrp + 1;
                    wbi <= m_axi_wlast ? 4'd0 : wbi + 1;
                end
                if (m_axi_bvalid) begin
                    b_recv <= b_recv + 1;
                    if (m_axi_bresp != 2'b00) begin bresp_err <= bresp_err + 1; err <= 1; end
                end
                if (ph == PE && !half && !qpush && b_recv == nbursts && qrp == ybeats && aw_beats == ybeats) begin
                    busy <= 0; done <= 1; t_done <= ticks;
                end
            end
        end
    end
endmodule
