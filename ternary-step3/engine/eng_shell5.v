// tern_eng5: the ternary engine with 5 trits per byte and 2 tokens per pass (milestone 8, 19 Nov 2026).
// Shell around B copies of the PROVEN core eng_core (5 rows x 16 lanes; engine/gen_eng.py 5 16 -> core_5x16.tdl ->
// prove.py tile). The shell is NOT proven: it is checked by simulation against numpy (engine/eng_sim5.py), by
// simulating its routed netlist (build_eng.py), then on the board. Its converters are checked on every input.
//
// Computes Y[t] = Wmat * X[t] for up to B tokens t at once (NTOK), reading the ternary matrix Wmat (R x K,
// R = 5*G rows, K = 16*C columns) from DDR ONCE: every 128-bit beat feeds all B cores.
//   beat b = c*G + g; byte k of the beat packs Wmat[g*5 + m][c*16 + k], m = 0..4, as sum_m code * 3^m
//   (code 0 = 0, 1 = +1, 2 = -1). Byte values 243..255 are invalid: counted in WBAD, error bit.
// Phases of every run (MODE must be 3):
//   X: NTOK * C beats from XADDR: token t's K int8 activations at XADDR + t*K (one beat = 16 lanes of a chunk),
//      int8_to_trits -> x memory of token t.
//   W: the weights stream through the B cores; core t adds its 5 x 16 products to token t's accumulators.
//   Y: per row group, the NTOK*5 accumulators (token-major) padded with zeros to NB = ceil(NTOK*5/4) beats of four
//      int32, written to YADDR (AXI4 write master, 256-beat bursts on 4 KB boundaries).
// Row group g is read back G beats after its read; it is written LAT + 2 clocks after the read, so start refuses
// G < LAT + 4. Chunk 0 starts from 0.
// Start: CTRL bit 0 starts this engine. CTRL bit 1 pulses go_out; the block design wires engine 0's go_out to every
// engine's go_in (all start on the same clock edge).
//
// AXI-Lite (16-bit byte addresses), all 32-bit words:
//   0x00 ID (0x7E2E0005)  0x04 CTRL (bit0 start, bit1 start all)  0x08 STATUS (bit0 busy, bit1 done, bit2 error)
//   0x0C NCHUNK C  0x10 NGROUP G  0x14 ADDR_LO  0x18 ADDR_HI (weights, 4 KB aligned)
//   0x1C CYCLES (start -> done)  0x20 BEATS of weights received  0x24 PARAMS {M:4, L:8, W:4, A:8, LAT:8}
//   0x28 MAXOUT (bursts in flight, default 8)  0x2C RRESP errors  0x30 TICKS (free-running)
//   0x34 START_TICK  0x38 DONE_TICK  0x3C MODE (must be 3)  0x40/0x44 XADDR  0x48/0x4C YADDR (4 KB aligned)
//   0x50 YERR {BRESP errors[31:16], invalid result trit codes[15:0]}  0x54 XCYCLES  0x58 YCYCLES
//   0x5C NTOK (1..B)  0x60 BATCH = B (read only)  0x64 WBAD (weight beats with an invalid byte)
// No AXI-Lite windows into the memories (milestone 3's 0x4000 / 0x8000): with one write port each, the x memories
// and the accumulator memory map to block RAM.
// DONT_TOUCH: Vivado keeps this module's ports as written, so its routed netlist can be simulated on its own.
(* DONT_TOUCH = "yes" *)
module tern_eng5 #(parameter W = 6, parameter A = 14, parameter M = 5, parameter L = 16, parameter B = 2,
                   parameter LAT = 7, parameter XD = 512, parameter GD = 1024) (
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
    localparam XB = 2 * W * L, AB = 2 * A * M, CW = 2 * A;     // x chunk bits, acc bits per token, one acc code
    localparam NF = B * M;                                    // accumulators per group (all tokens)
    localparam NFP = (NF + 3) / 4 * 4;                        // padded to whole beats
    localparam [31:0] PARAMS = (M << 28) | (L << 20) | (W << 16) | (A << 8) | LAT;
    localparam [1:0] PX = 2'd0, PW = 2'd1, PY = 2'd2;
    localparam FD = 16;                      // result queue depth (phase Y)
    localparam YPL = 7;                      // phase Y pipeline: amem read, output register, select register, acc_to_int (4)

    assign s_axi_bresp = 2'b00;
    assign s_axi_rresp = 2'b00;
    assign m_axi_arsize = 3'b100;
    assign m_axi_arburst = 2'b01;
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
    reg  [1:0]  ph;
    reg  [15:0] nchunk, ngroup;
    reg  [39:0] base, xaddr, yaddr;
    reg  [1:0]  mode;
    reg  [3:0]  ntok;
    reg  [31:0] cycles, beats, rresp_err, xcyc, ycyc, wbad;
    reg  [15:0] bresp_err, badcode;
    reg  [7:0]  maxout;
    reg  [31:0] total;                      // C * G weight beats
    reg  [39:0] rbase;
    reg  [31:0] rtotal;
    reg  [31:0] ar_beats;
    reg  [8:0]  outstanding;
    reg  [31:0] writes;
    reg  [15:0] rc, rg;                     // chunk / group of the next weight beat
    reg  [15:0] xrecv;                      // x beats received (phase X)
    reg  [15:0] xc;                         // chunk of the next x beat
    reg  [3:0]  xt;                         // token of the next x beat
    reg  [2:0]  nb;                         // result beats per group: ceil(ntok * M / 4), latched at start
    reg  [15:0] glast;
    reg  [31:0] ticks = 0;
    reg  [31:0] t_start, t_done;
    always @(posedge aclk) ticks <= ticks + 1;

    // ---------------- AXI-Lite ----------------
    reg         rpend;
    reg  [15:0] rd_addr;
    wire        lite_start = s_axi_awvalid && s_axi_wvalid && !s_axi_bvalid && s_axi_awaddr == 16'h0004
                             && s_axi_wdata[0] && !busy;
    wire        start_req = lite_start || (go_in && !busy);

    always @(posedge aclk) begin
        if (!aresetn) begin
            s_axi_awready <= 0; s_axi_wready <= 0; s_axi_bvalid <= 0;
            s_axi_arready <= 0; s_axi_rvalid <= 0; go_out <= 0; rpend <= 0;
            nchunk <= 0; ngroup <= 0; base <= 0; maxout <= 8; mode <= 0; ntok <= 1; xaddr <= 0; yaddr <= 0;
        end else begin
            s_axi_awready <= 0; s_axi_wready <= 0; go_out <= 0;
            if (s_axi_awvalid && s_axi_wvalid && !s_axi_bvalid && !s_axi_awready) begin
                s_axi_awready <= 1; s_axi_wready <= 1; s_axi_bvalid <= 1;
                if (s_axi_awaddr[7:0] == 8'h04 && s_axi_awaddr[15:8] == 0) begin
                    go_out <= s_axi_wdata[1];
                end else if (s_axi_awaddr[15:8] == 0 && !busy) begin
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
                        8'h5C: ntok <= s_axi_wdata[3:0];
                        default: ;
                    endcase
                end
            end
            if (s_axi_bvalid && s_axi_bready && !s_axi_awready) s_axi_bvalid <= 0;

            s_axi_arready <= 0;
            if (s_axi_arvalid && !rpend && !s_axi_rvalid && !s_axi_arready) begin
                s_axi_arready <= 1; rd_addr <= s_axi_araddr; rpend <= 1;     // data one clock after the handshake
            end else if (rpend) begin
                rpend <= 0; s_axi_rvalid <= 1;
                if (rd_addr[15:8] != 0) s_axi_rdata <= 32'hDEADBEEF;
                else case (rd_addr[7:0])
                    8'h00: s_axi_rdata <= 32'h7E2E0005;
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
                    8'h5C: s_axi_rdata <= ntok;
                    8'h60: s_axi_rdata <= B;
                    8'h64: s_axi_rdata <= wbad;
                    default: s_axi_rdata <= 32'hDEADBEEF;
                endcase
            end
            if (s_axi_rvalid && s_axi_rready) s_axi_rvalid <= 0;
        end
    end

    // ---------------- read stream (phase X: activations, phase W: weights) ----------------
    wire        beat_ok = busy && m_axi_rvalid;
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
    reg            xcw;                     // x memory write (registered): token xct, chunk xca
    reg  [3:0]     xct;
    reg  [8:0]     xca;
    reg  [XB-1:0]  xcv;

    // x memories: one per token, one write port each -> block RAM; registered read + output register
    wire [B*XB-1:0] xq;
    genvar bt;
    generate for (bt = 0; bt < B; bt = bt + 1) begin : g_xmem
        (* ram_style = "block" *) reg [XB-1:0] xm [0:XD-1];
        reg [XB-1:0] r0, r1;
        always @(posedge aclk) begin
            if (xcw && xct == bt) xm[xca] <= xcv;
            r0 <= xm[rc[8:0]];
            r1 <= r0;
        end
        assign xq[XB*bt +: XB] = r1;
    end endgenerate

    // weight decode: stage 0 = the raw beat, stage 1 = its 80 trits (5 rows x 16 lanes, core layout
    // w[2*(m*L + k) +: 2]) beside the x chunks and acc row group read for it
    reg              v0, f0;
    reg  [127:0]     w0;
    reg  [15:0]      g0;
    wire [10*L-1:0]  wdec;                  // per lane k: rows 0..4 at [10k +: 10]
    wire [L-1:0]     wbadk;
    genvar wk;
    generate for (wk = 0; wk < L; wk = wk + 1) begin : g_b2t
        byte5_to_trits cv (.b(w0[8*wk +: 8]), .t(wdec[10*wk +: 10]), .bad(wbadk[wk]));
    end endgenerate
    reg  [2*M*L-1:0] w1;
    reg              v1, f1, wb1;
    reg  [15:0]      g1;
    integer mm, kk;
    always @(posedge aclk) begin
        for (mm = 0; mm < M; mm = mm + 1)
            for (kk = 0; kk < L; kk = kk + 1)
                w1[2*(mm*L + kk) +: 2] <= wdec[10*kk + 2*mm +: 2];
        wb1 <= v0 && (|wbadk);
    end

    // ---------------- accumulators and the B proven cores ----------------
    (* ram_style = "block" *) reg [B*AB-1:0] amem [0:GD-1];
    reg  [B*AB-1:0]  aq0, aq;
    wire [B*AB-1:0]  acc_out;
    genvar ct;
    generate for (ct = 0; ct < B; ct = ct + 1) begin : g_core
        eng_core #(.W(W), .A(A)) core (.clk(aclk), .w(w1), .x(xq[XB*ct +: XB]),
                                       .acc_in(f1 ? {AB{1'b0}} : aq[AB*ct +: AB]), .acc_out(acc_out[AB*ct +: AB]));
    end endgenerate
    reg  [LAT-1:0]   vd;
    reg  [15:0]      gd [0:LAT-1];
    integer i;

    // ---------------- phase Y: acc memory -> select 4 codes -> int32 -> result queue -> AXI write ----------------
    reg  [15:0]      ya;                    // row group of the next result beat
    reg  [2:0]       yj;                    // beat within the group
    reg  [2:0]       yj1, yj2;              // yj beside the amem read and its output register
    reg  [31:0]      yissued;               // result beats issued
    reg  [31:0]      ybeats;                // ngroup * nb, latched at start
    reg  [YPL-1:0]   yp;
    reg  [4:0]       fcount;
    reg  [3:0]       fwp, frp;
    reg  [4*CW-1:0]  aqc;                   // the beat's four accumulator codes (zero beyond ntok*M)
    reg  [127:0]     fq [0:FD-1];
    reg  [31:0]      w_sent;
    reg  [15:0]      aw_n, b_recv;
    wire [15:0]      ybursts = (ybeats + 32'd255) >> 8;
    reg  [3:0]       inflight;
    integer ii;
    always @* begin inflight = 0; for (ii = 0; ii < YPL; ii = ii + 1) inflight = inflight + yp[ii]; end
    wire             yissue = busy && ph == PY && yissued < ybeats && fcount + inflight < FD;
    wire [NFP*CW-1:0] aq_pad = {{((NFP - NF) * CW){1'b0}}, aq};
    wire [31:0]      yv [0:3];
    wire [3:0]       ybad;
    genvar ym;
    generate for (ym = 0; ym < 4; ym = ym + 1) begin : g_a2i
        acc_to_int cv (.clk(aclk), .c(aqc[CW*ym +: CW]), .y(yv[ym]), .bad(ybad[ym]));
    end endgenerate
    wire [127:0]     ybeat = {yv[3], yv[2], yv[1], yv[0]};
    wire             ypush = yp[YPL-1];
    assign m_axi_wvalid = busy && ph == PY && fcount != 0 && aw_n > w_sent[23:8];   // never before its burst's AW
    assign m_axi_wdata = fq[frp];
    assign m_axi_wlast = w_sent[7:0] == 8'hFF || w_sent == ybeats - 1;
    wire             wfire = m_axi_wvalid && m_axi_wready;
    integer q, f;
    reg  [4:0]       nvalid;                // ntok * M
    always @(posedge aclk) begin
        aq0 <= amem[(ph == PY) ? ya : rg];
        aq <= aq0;
        yj1 <= yj; yj2 <= yj1;
        for (q = 0; q < 4; q = q + 1) begin
            f = 4 * yj2 + q;
            aqc[CW*q +: CW] <= (f < nvalid && f < NFP) ? aq_pad[CW*f +: CW] : {CW{1'b0}};
        end
        v0 <= beat_w; w0 <= m_axi_rdata; g0 <= rg; f0 <= (rc == 0);
        v1 <= v0; g1 <= g0; f1 <= f0;
        vd <= {vd[LAT-2:0], v1};
        gd[0] <= g1;
        for (i = 1; i < LAT; i = i + 1) gd[i] <= gd[i-1];
        if (vd[LAT-1]) amem[gd[LAT-1]] <= acc_out;
        xcw <= beat_x; xct <= xt; xca <= xc[8:0]; xcv <= xconv;
        if (ypush) fq[fwp] <= ybeat;
    end

    always @(posedge aclk) begin
        if (!aresetn) begin
            busy <= 0; done <= 0; err <= 0; m_axi_arvalid <= 0; m_axi_awvalid <= 0; outstanding <= 0; ph <= PW;
            cycles <= 0; beats <= 0; writes <= 0; rresp_err <= 0; t_start <= 0; t_done <= 0; wbad <= 0;
            xcyc <= 0; ycyc <= 0; bresp_err <= 0; badcode <= 0; xrecv <= 0; xc <= 0; xt <= 0; nb <= 1;
            yp <= 0; fcount <= 0; fwp <= 0; frp <= 0; w_sent <= 0; aw_n <= 0; b_recv <= 0; ya <= 0; yj <= 0;
            yissued <= 0; ybeats <= 0; nvalid <= 0;
        end else begin
            if (start_req) begin
                if (ngroup < LAT + 4 || nchunk == 0 || nchunk > XD || ngroup > GD || base[11:0] != 0
                    || xaddr[11:0] != 0 || yaddr[11:0] != 0 || mode != 2'd3 || ntok == 0 || ntok > B) begin
                    err <= 1; done <= 1;
                end else begin
                    busy <= 1; done <= 0; err <= 0;
                    ph <= PX; rbase <= xaddr; rtotal <= ntok * nchunk;
                    total <= nchunk * ngroup; ar_beats <= 0; outstanding <= 0;
                    cycles <= 0; beats <= 0; writes <= 0; rc <= 0; rg <= 0; rresp_err <= 0; glast <= ngroup - 1;
                    xcyc <= 0; ycyc <= 0; bresp_err <= 0; badcode <= 0; xrecv <= 0; xc <= 0; xt <= 0; wbad <= 0;
                    nb <= (ntok * M + 3) / 4; nvalid <= ntok * M;
                    ybeats <= ngroup * ((ntok * M + 3) / 4);
                    yp <= 0; fcount <= 0; fwp <= 0; frp <= 0; w_sent <= 0; aw_n <= 0; b_recv <= 0; ya <= 0; yj <= 0;
                    yissued <= 0;
                    t_start <= ticks;
                end
            end else if (busy) begin
                cycles <= cycles + 1;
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
                    if (beat_x) begin
                        xrecv <= xrecv + 1;
                        if (xc == nchunk - 1) begin xc <= 0; xt <= xt + 1; end else xc <= xc + 1;
                    end
                    if (xrecv == rtotal[15:0] && !xcw) begin    // last chunk written (rtotal = NTOK * C here): weights next
                        ph <= PW; rbase <= base; rtotal <= total; ar_beats <= 0;
                    end
                end
                if (ph == PW) begin
                    if (beat_w) begin
                        beats <= beats + 1;
                        if (rg == glast) begin rg <= 0; rc <= rc + 1; end else rg <= rg + 1;
                    end
                    if (wb1) begin wbad <= wbad + 1; err <= 1; end
                    if (vd[LAT-1]) writes <= writes + 1;
                    if (writes == total) ph <= PY;
                end
                if (ph == PY) begin
                    ycyc <= ycyc + 1;
                    yp <= {yp[YPL-2:0], yissue};
                    if (yissue) begin
                        yissued <= yissued + 1;
                        if (yj == nb - 1) begin yj <= 0; ya <= ya + 1; end else yj <= yj + 1;
                    end
                    if (ypush) begin
                        fwp <= fwp + 1;
                        if (|ybad) begin badcode <= badcode + 1; err <= 1; end
                    end
                    fcount <= fcount + (ypush ? 1 : 0) - (wfire ? 1 : 0);
                    if (wfire) begin frp <= frp + 1; w_sent <= w_sent + 1; end
                    if (!m_axi_awvalid && aw_n < ybursts) begin
                        m_axi_awvalid <= 1;
                        m_axi_awaddr <= yaddr + {aw_n, 12'h000};
                        m_axi_awlen <= (ybeats - {aw_n, 8'h00} >= 32'd256) ? 8'd255 : ybeats - {aw_n, 8'h00} - 1;
                    end else if (m_axi_awvalid && m_axi_awready) begin
                        m_axi_awvalid <= 0; aw_n <= aw_n + 1;
                    end
                    if (m_axi_bvalid) begin
                        b_recv <= b_recv + 1;
                        if (m_axi_bresp != 2'b00) begin bresp_err <= bresp_err + 1; err <= 1; end
                    end
                    if (b_recv == ybursts && w_sent == ybeats) begin busy <= 0; done <= 1; t_done <= ticks; end
                end
            end
        end
    end
endmodule
