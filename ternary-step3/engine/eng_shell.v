// tern_eng: the general ternary engine (milestone 3, 18 Nov 2026). Shell around the PROVEN core
// eng_core (engine/gen_eng.py -> TDL -> prove.py tile). The shell itself is NOT proven: it is
// checked by simulation against numpy (engine/eng_sim.py), then on the board. Its number-format
// converters (engine/eng_conv.v) are checked on every possible input (engine/conv_check.py).
//
// Computes y = Wmat * x for a ternary matrix Wmat (R x K, R = M*G rows, K = L*C columns) streamed
// from DDR by an AXI4 read master, one 128-bit beat (M x L = 64 two-bit weights) per clock:
//   beat b = c*G + g holds Wmat[g*M + m][c*L + k] at bits 2*(m*L + k) +: 2   (01 = +1, 10 = -1)
// For each beat the core adds its M x L products to the M accumulators of row group g (acc memory),
// using activation chunk c (x memory). Row group g comes back G beats later; its result is written LAT + 2 clocks after its
// read (block RAM read + output register + core), so start refuses G < LAT + 4 (error bit). Chunk 0 starts from 0 (no clearing needed).
//
// A run has up to three phases (MODE register):
//   X (MODE bit 0): the activations are read from DDR at XADDR as K signed bytes (int8, lane order; one 128-bit
//      beat = the 16 lanes of one chunk), converted to trits (int8_to_trits) and written to the x memory.
//      Without bit 0 the x memory is written over AXI-Lite (0x4000) as before.
//   W: the weights stream through the core (unchanged from milestone 1).
//   Y (MODE bit 1): the M x G results are converted to 32-bit integers (acc_to_int) and written to DDR at YADDR
//      by an AXI4 write master: int32[R] in row order (one beat = the M rows of one group). Without bit 1 the
//      acc memory is read over AXI-Lite (0x8000) as before.
// Start: CTRL bit 0 starts this engine. CTRL bit 1 pulses go_out for one clock; the block design wires engine 0's
// go_out to every engine's go_in, so all engines start on the same clock edge (START_TICK equal).
//
// AXI-Lite (16-bit byte addresses), all 32-bit words:
//   0x0000 ID (0x7E2E0003)  0x0004 CTRL (bit0 start, bit1 start all)  0x0008 STATUS (bit0 busy, bit1 done, bit2 error)
//   0x000C NCHUNK C         0x0010 NGROUP G                0x0014 ADDR_LO  0x0018 ADDR_HI (weights, 4 KB aligned)
//   0x001C CYCLES (start -> done, all phases)   0x0020 BEATS of weights received  0x0024 PARAMS {M:4, L:8, W:4, A:8, LAT:8}
//   0x0028 MAXOUT (bursts in flight, default 8)            0x002C RRESP errors seen
//   0x0030 TICKS: free-running clock counter (the board measures the real engine clock with it)
//   0x0034 START_TICK, 0x0038 DONE_TICK: TICKS at the accepted start and at done (DONE_TICK - START_TICK = CYCLES)
//   0x003C MODE (bit0 x from DDR, bit1 y to DDR)
//   0x0040 XADDR_LO, 0x0044 XADDR_HI, 0x0048 YADDR_LO, 0x004C YADDR_HI (4 KB aligned)
//   0x0050 YERR {BRESP errors[31:16], invalid result trit codes[15:0]} (either sets the error bit)
//   0x0054 XCYCLES (phase X), 0x0058 YCYCLES (phase Y)
//   0x4000 + c*32 + j*4, j < 6 : x memory, chunk c, word j of L lanes x W trits (write only, when idle)
//   0x8000 + g*16 + j*4, j < 4 : acc memory, row group g, word j of M rows x A trits (read, when idle)
// The converters are fixed to W = 6 (int8 activations) and A = 14, with L = 16 lanes = one 128-bit beat of bytes.
// DONT_TOUCH: Vivado must keep this module's ports exactly as written (no inverters pushed across the boundary, no
// power-optimisation ports), so that its routed netlist can be simulated on its own against numpy (build_eng.py).
(* DONT_TOUCH = "yes" *)
module tern_eng #(parameter W = 6, parameter A = 14, parameter M = 4, parameter L = 16,
                  parameter LAT = 7, parameter XD = 512, parameter GD = 2048) (
    (* X_INTERFACE_INFO = "xilinx.com:signal:clock:1.0 aclk CLK" *)
    (* X_INTERFACE_PARAMETER = "ASSOCIATED_BUSIF s_axi:m_axi, ASSOCIATED_RESET aresetn" *)
    input  wire          aclk,
    (* X_INTERFACE_INFO = "xilinx.com:signal:reset:1.0 aresetn RST" *)
    (* X_INTERFACE_PARAMETER = "POLARITY ACTIVE_LOW" *)
    input  wire          aresetn,
    input  wire          go_in,              // start (from engine 0's go_out)
    output reg           go_out,             // one-clock pulse on CTRL bit 1
    // AXI4-Lite slave (control)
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
    // AXI4 master: reads activations and weights, writes results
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
    localparam XB = 2 * W * L, AB = 2 * A * M;
    localparam XW = (XB + 31) / 32, AWD = (AB + 31) / 32;
    localparam [31:0] PARAMS = (M << 28) | (L << 20) | (W << 16) | (A << 8) | LAT;
    localparam [1:0] PX = 2'd0, PW = 2'd1, PY = 2'd2;
    localparam FD = 16;                      // result queue depth (phase Y)
    localparam YPL = 7;                      // phase Y pipeline: amem read, output register, converter input register, acc_to_int (4)

    assign s_axi_bresp = 2'b00;
    assign s_axi_rresp = 2'b00;
    assign m_axi_arsize = 3'b100;          // 16 bytes per beat
    assign m_axi_arburst = 2'b01;          // INCR
    assign m_axi_arcache = 4'b0011;
    assign m_axi_arprot = 3'b000;
    assign m_axi_arlock = 1'b0;
    assign m_axi_arqos = 4'b0000;
    assign m_axi_rready = 1'b1;            // the pipeline never stalls: every beat is taken at once
    assign m_axi_awsize = 3'b100; assign m_axi_awburst = 2'b01; assign m_axi_awcache = 4'b0011;
    assign m_axi_awprot = 3'b000; assign m_axi_awlock = 1'b0; assign m_axi_awqos = 4'b0000;
    assign m_axi_wstrb = 16'hFFFF;
    assign m_axi_bready = 1'b1;

    // ---------------- control registers ----------------
    reg         busy, done, err;
    reg  [1:0]  ph;                         // phase while busy
    reg  [15:0] nchunk, ngroup;
    reg  [39:0] base, xaddr, yaddr;
    reg  [1:0]  mode;
    reg  [31:0] cycles, beats, rresp_err, xcyc, ycyc;
    reg  [15:0] bresp_err, badcode;
    reg  [7:0]  maxout;
    reg  [31:0] total;                      // C * G beats
    reg  [39:0] rbase;                      // read stream of the current phase: start address, length in beats
    reg  [31:0] rtotal;
    reg  [31:0] ar_beats;                   // beats requested so far (this phase)
    reg  [8:0]  outstanding;                // bursts requested, not yet finished
    reg  [31:0] writes;                     // results written back to acc memory
    reg  [15:0] rc, rg;                     // chunk / group of the next weight beat
    reg  [15:0] xrecv;                      // x chunks received (phase X)

    // ---------------- memories ----------------
    // memories in block RAM: registered read (stage 0) + output register (stage 1)
    (* ram_style = "block" *) reg [AB-1:0] amem [0:GD-1];
    reg [XB-1:0]   xq0, xq;                 // x chunk: BRAM read, then output register
    reg [AB-1:0]   aq0, aq;                 // acc row group (engine, phase Y) or AXI read data (idle)
    reg            xwe;                     // x memory write from AXI-Lite (registered)
    reg  [8:0]     xwa;
    reg  [2:0]     xws;
    reg  [31:0]    xwd;
    reg            xcw;                     // x memory write from phase X (whole chunk, registered)
    reg  [8:0]     xca;
    reg  [XB-1:0]  xcv;
    reg  [15:0]    glast;                   // ngroup - 1, latched at start
    reg  [31:0]    ticks = 0;               // free-running: TICKS register
    reg  [31:0]    t_start, t_done;         // START_TICK, DONE_TICK
    always @(posedge aclk) ticks <= ticks + 1;
    wire [32*AWD-1:0] aq_pad = {{(32*AWD-AB){1'b0}}, aq};   // readout: top word zero-filled

    // ---------------- AXI-Lite ----------------
    reg  [15:0] rd_addr;
    reg  [1:0]  rd_stage;                   // 1: address latched, 2: BRAM read, 3: output register
    wire        lite_start = s_axi_awvalid && s_axi_wvalid && !s_axi_bvalid && s_axi_awaddr == 16'h0004
                             && s_axi_wdata[0] && !busy;
    wire        start_req = lite_start || (go_in && !busy);
    wire [15:0] lite_g = rd_addr[14:4];

    integer j;
    always @(posedge aclk) begin
        if (!aresetn) begin
            s_axi_awready <= 0; s_axi_wready <= 0; s_axi_bvalid <= 0;
            s_axi_arready <= 0; s_axi_rvalid <= 0; rd_stage <= 0; go_out <= 0;
            nchunk <= 0; ngroup <= 0; base <= 0; maxout <= 8; mode <= 0; xaddr <= 0; yaddr <= 0;
        end else begin
            s_axi_awready <= 0; s_axi_wready <= 0; xwe <= 0; go_out <= 0;
            if (s_axi_awvalid && s_axi_wvalid && !s_axi_bvalid && !s_axi_awready) begin
                s_axi_awready <= 1; s_axi_wready <= 1; s_axi_bvalid <= 1;
                if (s_axi_awaddr[15:14] == 2'b01) begin
                    if (!busy) begin xwe <= 1; xwa <= s_axi_awaddr[13:5]; xws <= s_axi_awaddr[4:2]; xwd <= s_axi_wdata; end
                end else if (!s_axi_awaddr[15] && s_axi_awaddr[7:0] == 8'h04) begin
                    go_out <= s_axi_wdata[1];
                end else if (!s_axi_awaddr[15] && !busy) begin
                    case (s_axi_awaddr[7:0])
                        8'h0C: nchunk <= s_axi_wdata[15:0];
                        8'h10: ngroup <= s_axi_wdata[15:0];
                        8'h14: base[31:0] <= s_axi_wdata;
                        8'h18: base[39:32] <= s_axi_wdata[7:0];
                        8'h28: maxout <= s_axi_wdata[7:0];
                        8'h3C: mode <= s_axi_wdata[1:0];
                        8'h40: xaddr[31:0] <= s_axi_wdata;
                        8'h44: xaddr[39:32] <= s_axi_wdata[7:0];
                        8'h48: yaddr[31:0] <= s_axi_wdata;
                        8'h4C: yaddr[39:32] <= s_axi_wdata[7:0];
                        default: ;
                    endcase
                end
            end
            if (s_axi_bvalid && s_axi_bready && !s_axi_awready) s_axi_bvalid <= 0;

            s_axi_arready <= 0;
            if (s_axi_arvalid && rd_stage == 0 && !s_axi_rvalid && !s_axi_arready) begin
                s_axi_arready <= 1; rd_addr <= s_axi_araddr; rd_stage <= 1;
            end else if (rd_stage == 1) rd_stage <= 2;     // aq0 <= amem[lite_g]
            else if (rd_stage == 2) rd_stage <= 3;         // aq <= aq0
            else if (rd_stage == 3) begin
                rd_stage <= 0; s_axi_rvalid <= 1;
                if (rd_addr[15]) begin
                    s_axi_rdata <= 32'd0;
                    for (j = 0; j < AWD; j = j + 1)
                        if (rd_addr[3:2] == j) s_axi_rdata <= aq_pad[32*j +: 32];
                end else case (rd_addr[7:0])
                    8'h00: s_axi_rdata <= 32'h7E2E0003;
                    8'h08: s_axi_rdata <= {29'd0, err, done, busy};
                    8'h0C: s_axi_rdata <= nchunk;
                    8'h10: s_axi_rdata <= ngroup;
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
                    8'h3C: s_axi_rdata <= mode;
                    8'h40: s_axi_rdata <= xaddr[31:0];
                    8'h44: s_axi_rdata <= xaddr[39:32];
                    8'h48: s_axi_rdata <= yaddr[31:0];
                    8'h4C: s_axi_rdata <= yaddr[39:32];
                    8'h50: s_axi_rdata <= {bresp_err, badcode};
                    8'h54: s_axi_rdata <= xcyc;
                    8'h58: s_axi_rdata <= ycyc;
                    default: s_axi_rdata <= 32'hDEADBEEF;
                endcase
            end
            if (s_axi_rvalid && s_axi_rready) s_axi_rvalid <= 0;
        end
    end

    // ---------------- read stream (phase X: activations, phase W: weights) ----------------
    wire        beat_ok = busy && m_axi_rvalid;          // rready is always 1
    wire        beat_w = beat_ok && ph == PW;
    wire        beat_x = beat_ok && ph == PX;
    wire [31:0] remain = rtotal - ar_beats;
    wire [8:0]  blen = remain >= 32'd256 ? 9'd256 : remain[8:0];
    wire        issue = busy && (ph == PX || ph == PW) && !m_axi_arvalid && ar_beats < rtotal && outstanding < maxout;
    wire        burst_end = beat_ok && m_axi_rlast;

    // phase X: 16 bytes -> 16 lanes of 6 trits
    wire [XB-1:0] xconv;
    genvar xk;
    generate for (xk = 0; xk < L; xk = xk + 1) begin : g_x2t
        int8_to_trits cv (.b(m_axi_rdata[8*xk +: 8]), .t(xconv[2*W*xk +: 2*W]));
    end endgenerate

    // stage 1: the beat's weights with its x chunk and acc row group (both read this cycle)
    reg              v1, f1;
    reg  [127:0]     w1;
    reg  [15:0]      g1;
    wire [AB-1:0]    acc_in = f1 ? {AB{1'b0}} : aq;
    wire [AB-1:0]    acc_out;
    eng_core #(.W(W), .A(A)) core (.clk(aclk), .w(w1[2*M*L-1:0]), .x(xq), .acc_in(acc_in), .acc_out(acc_out));
    // valid flag and row group travel beside the core's LAT pipeline stages
    reg  [LAT-1:0]   vd;
    reg  [15:0]      gd [0:LAT-1];
    integer i;

    genvar xj;
    generate for (xj = 0; xj < XW; xj = xj + 1) begin : g_xmem   // one 32-bit block RAM column per word
        (* ram_style = "block" *) reg [31:0] xm [0:XD-1];
        always @(posedge aclk) begin
            if (xcw) xm[xca] <= xcv[32*xj +: 32];
            else if (xwe && xws == xj) xm[xwa] <= xwd;
            xq0[32*xj +: 32] <= xm[rc];
        end
    end endgenerate

    // ---------------- phase Y: acc memory -> int32 -> result queue -> AXI write ----------------
    reg  [15:0]      ya;                    // next row group to read
    reg  [YPL-1:0]   yp;                    // pipeline valid flags (YPL stages)
    reg  [4:0]       fcount;                // queue entries
    reg  [3:0]       fwp, frp;
    reg  [AB-1:0]    aqc;                   // converter input register
    reg  [127:0]     fq [0:FD-1];
    reg  [31:0]      w_sent;                // result beats written
    reg  [7:0]       aw_n, b_recv;          // bursts issued (AW handshakes), responses received
    wire [7:0]       ybursts = (ngroup + 16'd255) >> 8;
    reg  [3:0]       inflight;
    integer ii;
    always @* begin inflight = 0; for (ii = 0; ii < YPL; ii = ii + 1) inflight = inflight + yp[ii]; end
    wire             yissue = busy && ph == PY && ya < ngroup && fcount + inflight < FD;
    wire [31:0]      yv [0:M-1];
    wire [M-1:0]     ybad;
    genvar ym;
    generate for (ym = 0; ym < M; ym = ym + 1) begin : g_a2i
        acc_to_int cv (.clk(aclk), .c(aqc[2*A*ym +: 2*A]), .y(yv[ym]), .bad(ybad[ym]));
    end endgenerate
    wire [127:0]     ybeat = {yv[3], yv[2], yv[1], yv[0]};
    wire             ypush = yp[YPL-1];
    assign m_axi_wvalid = busy && ph == PY && fcount != 0 && aw_n > w_sent[15:8];   // never before its burst's AW
    assign m_axi_wdata = fq[frp];
    assign m_axi_wlast = w_sent[7:0] == 8'hFF || w_sent == ngroup - 1;
    wire             wfire = m_axi_wvalid && m_axi_wready;

    reg              v0, f0;
    reg  [127:0]     w0;
    reg  [15:0]      g0;
    always @(posedge aclk) begin
        aq0 <= amem[(busy && ph == PY) ? ya : busy ? rg : lite_g];
        aq <= aq0; xq <= xq0; aqc <= aq;
        v0 <= beat_w; w0 <= m_axi_rdata; g0 <= rg; f0 <= (rc == 0);
        v1 <= v0; w1 <= w0; g1 <= g0; f1 <= f0;
        vd <= {vd[LAT-2:0], v1};
        gd[0] <= g1;
        for (i = 1; i < LAT; i = i + 1) gd[i] <= gd[i-1];
        if (vd[LAT-1]) amem[gd[LAT-1]] <= acc_out;
        xcw <= beat_x; xca <= xrecv[8:0]; xcv <= xconv;
        if (ypush) fq[fwp] <= ybeat;
    end

    always @(posedge aclk) begin
        if (!aresetn) begin
            busy <= 0; done <= 0; err <= 0; m_axi_arvalid <= 0; m_axi_awvalid <= 0; outstanding <= 0; ph <= PW;
            cycles <= 0; beats <= 0; writes <= 0; rresp_err <= 0; t_start <= 0; t_done <= 0;
            xcyc <= 0; ycyc <= 0; bresp_err <= 0; badcode <= 0; xrecv <= 0;
            yp <= 0; fcount <= 0; fwp <= 0; frp <= 0; w_sent <= 0; aw_n <= 0; b_recv <= 0; ya <= 0;
        end else begin
            if (start_req) begin
                if (ngroup < LAT + 4 || nchunk == 0 || nchunk > XD || ngroup > GD || base[11:0] != 0
                    || (mode[0] && xaddr[11:0] != 0) || (mode[1] && yaddr[11:0] != 0)) begin
                    err <= 1; done <= 1;
                end else begin
                    busy <= 1; done <= 0; err <= 0;
                    ph <= mode[0] ? PX : PW;
                    rbase <= mode[0] ? xaddr : base;
                    rtotal <= mode[0] ? {16'd0, nchunk} : nchunk * ngroup;
                    total <= nchunk * ngroup; ar_beats <= 0; outstanding <= 0;
                    cycles <= 0; beats <= 0; writes <= 0; rc <= 0; rg <= 0; rresp_err <= 0; glast <= ngroup - 1;
                    xcyc <= 0; ycyc <= 0; bresp_err <= 0; badcode <= 0; xrecv <= 0;
                    yp <= 0; fcount <= 0; fwp <= 0; frp <= 0; w_sent <= 0; aw_n <= 0; b_recv <= 0; ya <= 0;
                    t_start <= ticks;
                end
            end else if (busy) begin
                cycles <= cycles + 1;
                // read stream, shared by phases X and W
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
                    if (xrecv == nchunk && !xcw) begin           // last chunk written: weights next
                        ph <= PW; rbase <= base; rtotal <= total; ar_beats <= 0;
                    end
                end
                if (ph == PW) begin
                    if (beat_w) begin
                        beats <= beats + 1;
                        if (rg == glast) begin rg <= 0; rc <= rc + 1; end else rg <= rg + 1;
                    end
                    if (vd[LAT-1]) writes <= writes + 1;
                    if (writes == total) begin
                        if (mode[1]) ph <= PY;
                        else begin busy <= 0; done <= 1; t_done <= ticks; end
                    end
                end
                if (ph == PY) begin
                    ycyc <= ycyc + 1;
                    yp <= {yp[YPL-2:0], yissue};
                    if (yissue) ya <= ya + 1;
                    if (ypush) begin
                        fwp <= fwp + 1;
                        if (|ybad) begin badcode <= badcode + 1; err <= 1; end
                    end
                    fcount <= fcount + (ypush ? 1 : 0) - (wfire ? 1 : 0);
                    if (wfire) begin frp <= frp + 1; w_sent <= w_sent + 1; end
                    if (!m_axi_awvalid && aw_n < ybursts) begin
                        m_axi_awvalid <= 1;
                        m_axi_awaddr <= yaddr + {aw_n, 12'h000};
                        m_axi_awlen <= (ngroup - {aw_n, 8'h00} >= 16'd256) ? 8'd255 : ngroup - {aw_n, 8'h00} - 1;
                    end else if (m_axi_awvalid && m_axi_awready) begin
                        m_axi_awvalid <= 0; aw_n <= aw_n + 1;
                    end
                    if (m_axi_bvalid) begin
                        b_recv <= b_recv + 1;
                        if (m_axi_bresp != 2'b00) begin bresp_err <= bresp_err + 1; err <= 1; end
                    end
                    if (b_recv == ybursts && w_sent == ngroup) begin busy <= 0; done <= 1; t_done <= ticks; end
                end
            end
        end
    end
endmodule
