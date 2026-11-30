/* BitCPM-CANN-8B: the ARM's part of each token (21 Nov 2026).

   The same arithmetic as bitcpm/bc_np.py, operation by operation (compile with -ffp-contract=off: no fused
   multiply-add; float64 where bc_np uses float64, in the same fixed summation orders). Portable C + OpenMP, so the SAME
   file runs:
     - on the KV260 (aarch64): every product on the tern_eng5 engines (job5, unchanged from falcon/falcon_host.c);
     - on the PC (emulate = 1): every product computed from the SAME packed 5-trit bytes the engines read (emu5).
   int16 activations on the unchanged bitstream: x16 = 256 hi + lo (hi in [-127, 127], lo in [-128, 127]); the
   engines' two token slots take hi and lo of ONE token in one pass over the weights; S = 256 y_hi + y_lo (exact).
   Runs per layer (meta.json jobs5 order): 0 qkv (4608 x 4096), 1 o (4096 x 4096), 2..3 gate_up rows in 2 parts of
   16384, 4..5 down (4096 x 16384) as 2 parts of 8192 inputs, whose results are added here (exact).
   Records (for the PC audit): x16 per job (qkv, o, gate_up: 4096; down: 16384) and the engines' y per run:
   qkv/o/gate_up [y_hi (R) | y_lo (R)], down [part0 y_hi | part0 y_lo | part1 y_hi | part1 y_lo] (4096 each).
   v2 (21 Nov 2026, speed, profiled on the board): the engines' results are unpacked straight into the records and the
   arithmetic reads them there (no copies); quant16 on all cores with NEON on aarch64 (same bits: round-to-nearest-even,
   clamp, exact conversions); one reciprocal per vector instead of a division per row (bc_np.deq changed the same way);
   elementwise loops on all cores. */
#include <stddef.h>
#include <stdint.h>
#include <string.h>
#include <math.h>
#include <time.h>
#include <omp.h>
#ifdef __aarch64__
#include <arm_neon.h>
#endif

#define NL 32
#define HID 4096
#define NH 32
#define NKV 2
#define HD 128
#define FF 16384
#define NRUN 6
#define KD (FF / 2)
#define GU FF
#define QKV (NH * HD + 2 * NKV * HD)
#define MS (QKV + HID + 2 * FF + HID)
#define MO_O QKV
#define MO_GU (QKV + HID)
#define MO_D (QKV + HID + 2 * FF)
#define Q16 32639
#define MAXE 4
#define MAXT 4096
#define NR (NL * NRUN)

static void flush(void *p, size_t n) {          /* DC CIVAC over [p, p + n) (engine/eng_board.py's cache finding) */
#ifdef __aarch64__
    uint64_t ctr;
    __asm__ volatile("mrs %0, ctr_el0" : "=r"(ctr));
    size_t line = (size_t)4 << ((ctr >> 16) & 15);
    uintptr_t a = (uintptr_t)p & ~(uintptr_t)(line - 1), e = (uintptr_t)p + n;
    __asm__ volatile("dsb sy" ::: "memory");
    for (; a < e; a += line) __asm__ volatile("dc civac, %0" :: "r"(a) : "memory");
    __asm__ volatile("dsb sy" ::: "memory");
#else
    (void)p; (void)n;
#endif
}

typedef struct {
    int n, maxlen, emulate;
    volatile uint32_t **regs;                     /* board: engine register windows */
    void *xbuf;                                   /* board: DMA buffer for x (2 slots x 8192) */
    const uint32_t *cfg[NR]; int ncfg[NR];        /* board: per run, n * ncfg (offset, value) pairs */
    void *ybuf[NR]; int ystride[NR];              /* board: per run result buffer, int32 words per engine */
    int rows[NR][MAXE], G[NR][MAXE], C[NR]; long beats[NR];
    const uint8_t *wemu[NR]; long region[NR];     /* PC: packed 5-trit weights of each run (n regions) */
    const float *in_ln, *post_ln, *final_norm;    /* NL*HID, NL*HID, HID */
    const float *msc;                             /* NL*MS row scales (qkv, o, gate_up, down rows) */
    const float *cosT, *sinT;                     /* maxlen*HD */
    float *K, *V;                                 /* NL*NKV*maxlen*HD */
} Ctx;
typedef struct { long ns, ticks, runs, hw_bad, first_bad, glue_ns; } Stats;

static long now_ns(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec * 1000000000L + t.tv_nsec; }

/* Phase timers (profiling only; no effect on any result): ns per phase, summed over calls. */
enum { P_NORM, P_QUANT, P_QKV, P_ATT, P_ORES, P_SILU, P_DRES, P_REC, P_PREP, P_WAIT, P_STAT, P_UNPACK, P_N };
static long PROF[P_N];
void prof_get(long *out) { memcpy(out, PROF, sizeof PROF); }
void prof_reset(void) { memset(PROF, 0, sizeof PROF); }
#define TICK(i) do { long _n = now_ns(); PROF[i] += _n - _pt; _pt = _n; } while (0)

/* ---- products (unchanged from falcon/falcon_host.c) */
static int8_t DIG[256][5];
static int dig_ready;
static void dig_init(void) {
    for (int b = 0; b < 256; b++)
        for (int m = 0, v = b; m < 5; m++, v /= 3) DIG[b][m] = (int8_t)(b < 243 ? (v % 3 == 2 ? -1 : v % 3) : 99);
    dig_ready = 1;
}
static int emu5(const Ctx *c, int r, int8_t *const *xq, int ntok, int K, int32_t **y, Stats *S) {
    long t0 = now_ns();
    if (!dig_ready) dig_init();
    int bad = 0, off = 0;
    if (K != 16 * c->C[r]) return -1;
    for (int e = 0; e < c->n; e++) {
        const uint8_t *w = c->wemu[r] + (long)e * c->region[r];
        int G = c->G[r][e], rows = c->rows[r][e], Cc = c->C[r];
        #pragma omp parallel for schedule(static) reduction(|:bad)
        for (int g = 0; g < G; g++) {
            long acc[2][5] = {{0}};
            for (int cc = 0; cc < Cc; cc++) {
                const uint8_t *bt = w + ((long)cc * G + g) * 16;
                for (int k = 0; k < 16; k++) {
                    const int8_t *d = DIG[bt[k]];
                    if (d[0] == 99) { bad = 1; continue; }
                    for (int b = 0; b < ntok; b++) {
                        int x = xq[b][cc * 16 + k];
                        for (int m = 0; m < 5; m++) acc[b][m] += d[m] * x;
                    }
                }
            }
            for (int b = 0; b < ntok; b++)
                for (int m = 0; m < 5; m++)
                    if (g * 5 + m < rows) y[b][off + g * 5 + m] = (int32_t)acc[b][m];
        }
        off += rows;
    }
    S->runs++;
    if (bad) { if (!S->hw_bad) S->first_bad = r; S->hw_bad++; }
    S->ns += now_ns() - t0;
    return 0;
}
static int job5(const Ctx *c, int r, int8_t *const *xq, int ntok, int K, int32_t **y, Stats *S) {
    long t0 = now_ns(), _pt = t0;
    int n = c->n, nbw = (ntok * 5 + 3) / 4 * 4;
    /* v2: no marker fill of the result buffers before a run (15 MB per token of memset + cache flush): a result the
       engine did not write would hold another run's value, which the PC audit finds exactly as it would the marker.
       The lines are invalidated before they are read (below), and none is dirty (they are only read). */
    const uint32_t *cfg = c->cfg[r];
    int ncfg = c->ncfg[r];
    for (int e = 0; e < n; e++) {
        for (int i = 0; i < ncfg; i++) c->regs[e][cfg[2 * (e * ncfg + i)] / 4] = cfg[2 * (e * ncfg + i) + 1];
        c->regs[e][0x5C / 4] = ntok;
    }
    for (int b = 0; b < ntok; b++) memcpy((int8_t *)c->xbuf + (long)b * K, xq[b], K);
    flush(c->xbuf, (size_t)ntok * K);
    c->regs[0][1] = 2;
    TICK(P_PREP);
    for (int e = 0; e < n; e++) {
        long k = 0;
        while (!(c->regs[e][2] & 2)) if (++k > 200000000L) return -1;
    }
    TICK(P_WAIT);
    long beats = 0; int bad = 0;
    uint32_t st0 = c->regs[0][0x34 / 4];
    long smin = 0, dmax = 0;
    for (int e = 0; e < n; e++) {
        uint32_t status = c->regs[e][0x08 / 4], yerr = c->regs[e][0x50 / 4], wbad = c->regs[e][0x64 / 4];
        beats += c->regs[e][0x20 / 4];
        if (status != 2 || yerr != 0 || wbad != 0) bad = 1;
        long s = (int32_t)(c->regs[e][0x34 / 4] - st0), d = (int32_t)(c->regs[e][0x38 / 4] - st0);
        if (e == 0 || s < smin) smin = s;
        if (e == 0 || d > dmax) dmax = d;
    }
    if (beats != c->beats[r]) bad = 1;
    TICK(P_STAT);
    int offs[MAXE];
    for (int e = 0, o = 0; e < n; e++) { offs[e] = o; o += c->rows[r][e]; }
    #pragma omp parallel for schedule(static)
    for (int e = 0; e < n; e++) {                 /* v2: one engine's results per core */
        const int32_t *w = (const int32_t *)c->ybuf[r] + (long)e * c->ystride[r];
        int rows = c->rows[r][e], groups = (rows + 4) / 5;
        flush((void *)w, (size_t)groups * nbw * 4);
        for (int b = 0; b < ntok; b++) {
            int32_t *d = y[b] + offs[e];
            for (int g = 0; g < rows / 5; g++) memcpy(d + 5 * g, w + (long)g * nbw + 5 * b, 20);
            for (int i = rows / 5 * 5; i < rows; i++) d[i] = w[(long)(i / 5) * nbw + 5 * b + i % 5];
        }
    }
    TICK(P_UNPACK);
    S->ticks += dmax - smin;
    S->runs++;
    if (bad) { if (!S->hw_bad) S->first_bad = r; S->hw_bad++; }
    S->ns += now_ns() - t0;
    return 0;
}
/* one token's hi and lo bytes in the two slots; results go straight to yhi / ylo (the records) */
static int run_mat(const Ctx *c, int r, int8_t *hi, int8_t *lo, int K, int32_t *yhi, int32_t *ylo, Stats *S) {
    int8_t *xq[2] = {hi, lo};
    int32_t *y[2] = {yhi, ylo};
    if (c->emulate == 2) {                        /* timing of the rest only: products replaced by a cheap stand-in */
        int R = 0;
        for (int e = 0; e < c->n; e++) R += c->rows[r][e];
        for (int i = 0; i < R; i++) { yhi[i] = (i & 255) - 128; ylo[i] = (i & 127) - 64; }
        S->runs++;
        return 0;
    }
    return c->emulate ? emu5(c, r, xq, 2, K, y, S) : job5(c, r, xq, 2, K, y, S);
}

/* ---- bc_np's operations */
/* float64 sum of squares in 8 fixed lanes (lane i % 8), combined ((l0+l1)+(l2+l3)) + ((l4+l5)+(l6+l7)). */
static double sumsq(const float *x, int n) {
    double a[8] = {0};
    for (int i = 0; i < n; i += 8)
        for (int k = 0; k < 8; k++) { double d = x[i + k]; a[k] = a[k] + d * d; }
    return ((a[0] + a[1]) + (a[2] + a[3])) + ((a[4] + a[5]) + (a[6] + a[7]));
}
static void rmsnorm(const float *x, const float *w, int n, float *out) {
    float r = (float)(1.0 / sqrt(sumsq(x, n) / n + 1e-6));
    for (int i = 0; i < n; i++) out[i] = w[i] * (x[i] * r);
}
/* quant16(): sx = float32(1 / m) * 32639, x16 = clamp(round_half_even(a * sx), +-32639); hi = floor((x16 + 128) / 256),
   lo = x16 - 256 hi. n is a multiple of 8. The max is exact in any order; every element's arithmetic is the same
   (NEON: vrndnq = round to nearest even, as rintf in the default rounding mode; min/max = the clamp; the integral
   float converts exactly). */
static float quant16(const float *a, int n, int16_t *x16, int8_t *hi, int8_t *lo) {
    float m = 0.f, sx = 0.f;
    #pragma omp parallel
    {
    float mt = 0.f;
    #pragma omp for schedule(static) nowait
    for (int i = 0; i < n; i++) { float v = fabsf(a[i]); if (v > mt) mt = v; }
    #pragma omp critical
    { if (mt > m) m = mt; }
    #pragma omp barrier
    #pragma omp single
    {
        if (m < 1e-5f) m = (float)1e-5;
        sx = (1.0f / m) * 32639.0f;
    }
    #pragma omp for schedule(static)
    for (int blk = 0; blk < n / 8; blk++) {
        int i = blk * 8;
#ifdef __aarch64__
        float32x4_t vs = vdupq_n_f32(sx), vmx = vdupq_n_f32((float)Q16), vmn = vdupq_n_f32(-(float)Q16);
        int32x4_t q[2], hh[2], ll[2];
        for (int u = 0; u < 2; u++) {
            float32x4_t v = vrndnq_f32(vmulq_f32(vld1q_f32(a + i + 4 * u), vs));
            q[u] = vcvtq_s32_f32(vminq_f32(vmaxq_f32(v, vmn), vmx));
            hh[u] = vsubq_s32(vshrq_n_s32(vaddq_s32(q[u], vdupq_n_s32(128 + 32768)), 8), vdupq_n_s32(128));
            ll[u] = vsubq_s32(q[u], vshlq_n_s32(hh[u], 8));
        }
        vst1q_s16(x16 + i, vcombine_s16(vmovn_s32(q[0]), vmovn_s32(q[1])));
        vst1_s8(hi + i, vmovn_s16(vcombine_s16(vmovn_s32(hh[0]), vmovn_s32(hh[1]))));
        vst1_s8(lo + i, vmovn_s16(vcombine_s16(vmovn_s32(ll[0]), vmovn_s32(ll[1]))));
#else
        for (int k = i; k < i + 8; k++) {
            float v = rintf(a[k] * sx);
            int q = (int)(v > (float)Q16 ? (float)Q16 : v < -(float)Q16 ? -(float)Q16 : v);
            int h = ((q + 128 + 32768) >> 8) - 128;
            x16[k] = (int16_t)q;
            hi[k] = (int8_t)h;
            lo[k] = (int8_t)(q - 256 * h);
        }
#endif
    }
    }
    return sx;
}
static inline float deq(long s, double inv, float m) { return (float)(((double)s * inv) * (double)m); }
/* bc_np.exp_det, operation for operation: clamp to [-700, 700]; k = rint(x log2 e); Cody-Waite r; Horner sum of
   r^i / i! (i <= 11, coefficients as python's 1.0 / math.factorial(i)); times 2^k built from its bits (exact: the result
   is normal, |k| <= 1010). No library call, so the loop vectorises. */
static inline double exp_det(double x) {
    x = x < -700.0 ? -700.0 : x > 700.0 ? 700.0 : x;
    double k = rint(x * 1.4426950408889634);
    double r = (x - k * 6.93147180369123816490e-01) - k * 1.90821492927058770002e-10;
    double p = 1.0 / 39916800.0;
    p = p * r + 1.0 / 3628800.0; p = p * r + 1.0 / 362880.0; p = p * r + 1.0 / 40320.0; p = p * r + 1.0 / 5040.0;
    p = p * r + 1.0 / 720.0; p = p * r + 1.0 / 120.0; p = p * r + 1.0 / 24.0; p = p * r + 1.0 / 6.0;
    p = p * r + 1.0 / 2.0; p = p * r + 1.0; p = p * r + 1.0;
    int64_t bits = ((int64_t)k + 1023) << 52;
    double tk;
    memcpy(&tk, &bits, 8);
    return p * tk;
}
#ifdef __aarch64__
/* exp_det on two lanes: the same operations (min/max = the clamp, vrndnq = rint, vcvtq_s64 exact on an integral value) */
static inline float64x2_t exp_det2(float64x2_t x) {
    x = vminq_f64(vmaxq_f64(x, vdupq_n_f64(-700.0)), vdupq_n_f64(700.0));
    float64x2_t k = vrndnq_f64(vmulq_f64(x, vdupq_n_f64(1.4426950408889634)));
    float64x2_t r = vsubq_f64(vsubq_f64(x, vmulq_f64(k, vdupq_n_f64(6.93147180369123816490e-01))),
                              vmulq_f64(k, vdupq_n_f64(1.90821492927058770002e-10)));
    static const double C[12] = {1.0, 1.0, 1.0 / 2.0, 1.0 / 6.0, 1.0 / 24.0, 1.0 / 120.0, 1.0 / 720.0, 1.0 / 5040.0,
                                 1.0 / 40320.0, 1.0 / 362880.0, 1.0 / 3628800.0, 1.0 / 39916800.0};
    float64x2_t p = vdupq_n_f64(C[11]);
    for (int i = 10; i >= 0; i--) p = vaddq_f64(vmulq_f64(p, r), vdupq_n_f64(C[i]));
    int64x2_t bits = vshlq_n_s64(vaddq_s64(vcvtq_s64_f64(k), vdupq_n_s64(1023)), 52);
    return vmulq_f64(p, vreinterpretq_f64_s64(bits));
}
/* SiLU(gate) * up for 4 rows i..i+3, as the scalar loop in step() (deq to float32, then float64 SiLU, then float32
   product), on NEON */
static inline void silu4(const int32_t *yg, const float *mg, const float *mu, float64x2_t vinv, float *out, int i) {
    float32x4_t gu[2];
    for (int w = 0; w < 2; w++) {                       /* w = 0: gate rows, 1: up rows */
        const int32_t *hp = yg + w * FF + i, *lp = yg + 2 * FF + w * FF + i;
        int32x4_t hv = vld1q_s32(hp), lv = vld1q_s32(lp);
        int64x2_t s0 = vaddq_s64(vshlq_n_s64(vmovl_s32(vget_low_s32(hv)), 8), vmovl_s32(vget_low_s32(lv)));
        int64x2_t s1 = vaddq_s64(vshlq_n_s64(vmovl_high_s32(hv), 8), vmovl_high_s32(lv));
        float32x4_t mv = vld1q_f32((w ? mu : mg) + i);
        float64x2_t d0 = vmulq_f64(vmulq_f64(vcvtq_f64_s64(s0), vinv), vcvt_f64_f32(vget_low_f32(mv)));
        float64x2_t d1 = vmulq_f64(vmulq_f64(vcvtq_f64_s64(s1), vinv), vcvt_high_f64_f32(mv));
        gu[w] = vcvt_high_f32_f64(vcvt_f32_f64(d0), d1);
    }
    float64x2_t x0 = vcvt_f64_f32(vget_low_f32(gu[0])), x1 = vcvt_high_f64_f32(gu[0]);
    float64x2_t e0 = exp_det2(vnegq_f64(x0)), e1 = exp_det2(vnegq_f64(x1));
    float64x2_t q0 = vdivq_f64(x0, vaddq_f64(vdupq_n_f64(1.0), e0)), q1 = vdivq_f64(x1, vaddq_f64(vdupq_n_f64(1.0), e1));
    vst1q_f32(out + i, vmulq_f32(vcvt_high_f32_f64(vcvt_f32_f64(q0), q1), gu[1]));
}
#endif
static void rope(float *v, const float *cs, const float *sn) {
    float r[HD];
    for (int d = 0; d < HD; d++) r[d] = d < HD / 2 ? -v[d + HD / 2] : v[d - HD / 2];
    for (int d = 0; d < HD; d++) v[d] = v[d] * cs[d] + r[d] * sn[d];
}

/* One token at position t: emb -> hout (final-normed hidden). xrec[j] / yrec[j]: record rows for job j
   (x: + l*Kx_j int16; y: + l*Ry_j int32; the engines write y there and the code below reads it there).
   Returns 0, or -1 if a run failed. */
int step(const Ctx *c, const float *emb, int t, int16_t **xrec, int32_t **yrec, float *hout, Stats *S) {
    static float h[HID], a[HID], qkv[QKV], att[NH * HD], mm[FF];
    static int8_t hi[FF], lo[FF];
    if (t < 0 || t >= c->maxlen) return -1;
    long g0 = now_ns(), jn0 = S->ns, _pt = g0;
    const int Kx[4] = {HID, HID, HID, FF}, Ry[4] = {2 * QKV, 2 * HID, 4 * FF, 4 * HID};
    const int NV = NH + 2 * NKV;
    for (int i = 0; i < HID; i++) h[i] = emb[i] * 12.0f;
    for (int l = 0; l < NL; l++) {
        const float *ms = c->msc + (long)l * MS;
        int32_t *yq = yrec[0] + (long)l * Ry[0], *yo = yrec[1] + (long)l * Ry[1];
        int32_t *yg = yrec[2] + (long)l * Ry[2], *yd = yrec[3] + (long)l * Ry[3];
        int r0 = NRUN * l;
        double inv;
        /* attention: qkv */
        rmsnorm(h, c->in_ln + (long)l * HID, HID, a);
        TICK(P_NORM);
        inv = 1.0 / (double)quant16(a, HID, xrec[0] + (long)l * Kx[0], hi, lo);
        TICK(P_QUANT);
        if (run_mat(c, r0 + 0, hi, lo, HID, yq, yq + QKV, S)) return -1;
        _pt = now_ns();
        #pragma omp parallel for schedule(static)
        for (int j = 0; j < NV; j++) {
            float *v = qkv + j * HD;
            for (int i = 0; i < HD; i++) {
                int row = j * HD + i;
                v[i] = deq(256L * yq[row] + yq[QKV + row], inv, ms[row]);
            }
            if (j < NH + NKV) rope(v, c->cosT + (long)t * HD, c->sinT + (long)t * HD);
            if (j >= NH && j < NH + NKV) memcpy(c->K + (((long)l * NKV + (j - NH)) * c->maxlen + t) * HD, v, HD * 4);
            if (j >= NH + NKV) memcpy(c->V + (((long)l * NKV + (j - NH - NKV)) * c->maxlen + t) * HD, v, HD * 4);
        }
        TICK(P_QKV);
        #pragma omp parallel for schedule(static)
        for (int hh = 0; hh < NH; hh++) {
            int g = hh / (NH / NKV);
            const float *q = qkv + hh * HD;
            const float *Kc = c->K + ((long)l * NKV + g) * c->maxlen * HD, *Vc = c->V + ((long)l * NKV + g) * c->maxlen * HD;
            double scr[MAXT], mx = -1e300, sum = 0, acc[HD];
            for (int tt = 0; tt <= t; tt++) {
                double s8[8] = {0};
                for (int k = 0; k < HD; k += 8)
                    for (int u = 0; u < 8; u++) s8[u] = s8[u] + (double)q[k + u] * (double)Kc[tt * HD + k + u];
                double d = ((s8[0] + s8[1]) + (s8[2] + s8[3])) + ((s8[4] + s8[5]) + (s8[6] + s8[7]));
                scr[tt] = d * 0.08838834764831845;                      /* 128 ** -0.5 (python float64) */
                if (scr[tt] > mx) mx = scr[tt];
            }
            for (int tt = 0; tt <= t; tt++) { scr[tt] = exp(scr[tt] - mx); sum = sum + scr[tt]; }
            for (int k = 0; k < HD; k++) acc[k] = 0;
            for (int tt = 0; tt <= t; tt++) {
                double p = scr[tt] / sum;
                for (int k = 0; k < HD; k++) acc[k] = acc[k] + p * (double)Vc[tt * HD + k];
            }
            for (int k = 0; k < HD; k++) att[hh * HD + k] = (float)acc[k];
        }
        TICK(P_ATT);
        /* o_proj + residual (row scales include scale_depth / sqrt(L)) */
        inv = 1.0 / (double)quant16(att, HID, xrec[1] + (long)l * Kx[1], hi, lo);
        TICK(P_QUANT);
        if (run_mat(c, r0 + 1, hi, lo, HID, yo, yo + HID, S)) return -1;
        _pt = now_ns();
        #pragma omp parallel for schedule(static)
        for (int i = 0; i < HID; i++) h[i] = h[i] + deq(256L * yo[i] + yo[HID + i], inv, ms[MO_O + i]);
        TICK(P_ORES);
        /* MLP: gate_up in 2 row parts, SiLU(gate) * up, down in 2 input parts */
        rmsnorm(h, c->post_ln + (long)l * HID, HID, a);
        TICK(P_NORM);
        inv = 1.0 / (double)quant16(a, HID, xrec[2] + (long)l * Kx[2], hi, lo);
        TICK(P_QUANT);
        for (int p = 0; p < 2; p++)
            if (run_mat(c, r0 + 2 + p, hi, lo, HID, yg + p * GU, yg + 2 * FF + p * GU, S)) return -1;
        _pt = now_ns();
        {
            const float *mg = ms + MO_GU, *mu = ms + MO_GU + FF;
#ifdef __aarch64__
            float64x2_t vinv = vdupq_n_f64(inv);
            #pragma omp parallel for schedule(static)
            for (int i = 0; i < FF; i += 8) {           /* two independent groups of 4 in flight */
                silu4(yg, mg, mu, vinv, mm, i);
                silu4(yg, mg, mu, vinv, mm, i + 4);
            }
#else
            #pragma omp parallel for schedule(static)
            for (int i = 0; i < FF; i++) {
                float g = deq(256L * yg[i] + yg[2 * FF + i], inv, mg[i]);
                float u = deq(256L * yg[FF + i] + yg[3 * FF + i], inv, mu[i]);
                double g64 = g;
                float s = (float)(g64 / (1.0 + exp_det(-g64)));
                mm[i] = s * u;
            }
#endif
        }
        TICK(P_SILU);
        inv = 1.0 / (double)quant16(mm, FF, xrec[3] + (long)l * Kx[3], hi, lo);
        TICK(P_QUANT);
        for (int p = 0; p < 2; p++)
            if (run_mat(c, r0 + 4 + p, hi + p * KD, lo + p * KD, KD, yd + (2 * p) * HID, yd + (2 * p + 1) * HID, S))
                return -1;
        _pt = now_ns();
        #pragma omp parallel for schedule(static)
        for (int i = 0; i < HID; i++) {
            long s = 256L * yd[i] + yd[HID + i] + 256L * yd[2 * HID + i] + yd[3 * HID + i];
            h[i] = h[i] + deq(s, inv, ms[MO_D + i]);
        }
        TICK(P_DRES);
    }
    rmsnorm(h, c->final_norm, HID, hout);
    TICK(P_NORM);
    S->glue_ns += (now_ns() - g0) - (S->ns - jn0);
    return 0;
}
int ctx_size(void) { return (int)sizeof(Ctx); }
/* test entry: SiLU(gate) * up over FF rows from a gate_up record (the NEON path on the board), for test_quant16.py */
void silu_test(const int32_t *yg, const float *mg, const float *mu, double inv, float *out) {
#ifdef __aarch64__
    float64x2_t vinv = vdupq_n_f64(inv);
    for (int i = 0; i < FF; i += 4) silu4(yg, mg, mu, vinv, out, i);
#else
    for (int i = 0; i < FF; i++) {
        float g = deq(256L * yg[i] + yg[2 * FF + i], inv, mg[i]);
        float u = deq(256L * yg[FF + i] + yg[3 * FF + i], inv, mu[i]);
        double g64 = g;
        out[i] = (float)(g64 / (1.0 + exp_det(-g64))) * u;
    }
#endif
}
/* test entry: quant16 on one vector (bitcpm/test_quant16.py compares it with bc_np on the board) */
float quant16_test(const float *a, int n, int16_t *x16, int8_t *hi, int8_t *lo) { return quant16(a, n, x16, hi, lo); }
