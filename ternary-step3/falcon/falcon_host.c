/* Falcon3-7B-Instruct-1.58bit: the ARM's part of each token (7B milestone 1, 20 Nov 2026).

   The same arithmetic as falcon/falcon_np.py, operation by operation (compile with -ffp-contract=off: no fused
   multiply-add, so a*b+c rounds like numpy; float64 where falcon_np uses float64). Portable C + OpenMP (no NEON
   intrinsics), so the SAME file runs:
     - on the KV260 (aarch64): every product on the tern_eng5 engines (job5: up to 2 tokens per run);
     - on the PC (emulate = 1): every product computed from the SAME packed 5-trit bytes the engines read
       (emu5), so the PC test checks the packing, the run layout and this code before the board sees them.
   Runs per layer (meta.json jobs5 order): 0 qkv (5120 x 3072), 1 o (3072 x 3072), 2..4 gate_up rows in 3 parts of
   15360, 5..7 down (3072 x 23040) as 3 parts of 7680 inputs, whose int32 results are added here (exact).
   Records (for the PC audit): x per job (qkv, o, gate_up: 3072; down: 23040) and y per run part (qkv 5120, o 3072,
   gate_up 46080, down 3 x 3072, the three parts before the sum). */
#include <stddef.h>
#include <stdint.h>
#include <string.h>
#include <math.h>
#include <time.h>
#include <omp.h>

#define NL 28
#define HID 3072
#define NH 12
#define NKV 4
#define HD 256
#define FF 23040
#define NRUN 8
#define KD (FF / 3)
#define GU (2 * FF / 3)
#define QKV (NH * HD + 2 * NKV * HD)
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
    void *xbuf;                                   /* board: DMA buffer for x (2 tokens x 8192) */
    const uint32_t *cfg[NR]; int ncfg[NR];        /* board: per run, n * ncfg (offset, value) pairs */
    void *ybuf[NR]; int ystride[NR];              /* board: per run result buffer, int32 words per engine */
    int rows[NR][MAXE], G[NR][MAXE], C[NR]; long beats[NR];
    const uint8_t *wemu[NR]; long region[NR];     /* PC: packed 5-trit weights of each run (n regions) */
    const float *in_ln, *post_ln, *final_norm;    /* NL*HID, NL*HID, HID */
    const float *ws;                              /* NL*7: q k v o gate up down */
    const float *cosT, *sinT;                     /* maxlen*HD */
    float *K, *V;                                 /* NL*NKV*maxlen*HD */
} Ctx;
typedef struct { long ns, ticks, runs, hw_bad, first_bad, glue_ns; } Stats;

static long now_ns(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec * 1000000000L + t.tv_nsec; }

/* ---- products */
static int8_t DIG[256][5];
static int dig_ready;
static void dig_init(void) {
    for (int b = 0; b < 256; b++)
        for (int m = 0, v = b; m < 5; m++, v /= 3) DIG[b][m] = (int8_t)(b < 243 ? (v % 3 == 2 ? -1 : v % 3) : 99);
    dig_ready = 1;
}
/* PC: what the engines compute, from the packed bytes: byte k of beat c*G + g of engine e's region holds
   W[g*5 + m][c*16 + k] as base-3 digit m (0, +1, -1 = 0, 1, 2); a byte >= 243 is an error (the engine's WBAD). */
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
/* Board: one run on the tern_eng5 engines for ntok (1 or 2) tokens (engine/eng_model_board.py job5, unchanged
   apart from the Ctx layout): marker over the bytes written, configuration + NTOK, x in, flush, start all, poll,
   status/YERR/WBAD/beat checks, unpack the 5-row groups. */
static int job5(const Ctx *c, int r, int8_t *const *xq, int ntok, int K, int32_t **y, Stats *S) {
    long t0 = now_ns();
    int n = c->n, nbw = (ntok * 5 + 3) / 4 * 4;
    for (int e = 0; e < n; e++) {
        void *ye = (int32_t *)c->ybuf[r] + (long)e * c->ystride[r];
        size_t nb = (size_t)((c->rows[r][e] + 4) / 5) * nbw * 4;
        memset(ye, 0x5A, nb);
        flush(ye, nb);
    }
    const uint32_t *cfg = c->cfg[r];
    int ncfg = c->ncfg[r];
    for (int e = 0; e < n; e++) {
        for (int i = 0; i < ncfg; i++) c->regs[e][cfg[2 * (e * ncfg + i)] / 4] = cfg[2 * (e * ncfg + i) + 1];
        c->regs[e][0x5C / 4] = ntok;
    }
    for (int b = 0; b < ntok; b++) memcpy((int8_t *)c->xbuf + (long)b * K, xq[b], K);
    flush(c->xbuf, (size_t)ntok * K);
    c->regs[0][1] = 2;
    for (int e = 0; e < n; e++) {
        long k = 0;
        while (!(c->regs[e][2] & 2)) if (++k > 200000000L) return -1;
    }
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
    int off = 0;
    for (int e = 0; e < n; e++) {
        const int32_t *w = (const int32_t *)c->ybuf[r] + (long)e * c->ystride[r];
        int rows = c->rows[r][e], groups = (rows + 4) / 5;
        flush((void *)w, (size_t)groups * nbw * 4);
        for (int b = 0; b < ntok; b++) {
            int32_t *d = y[b] + off;
            for (int g = 0; g < rows / 5; g++) memcpy(d + 5 * g, w + (long)g * nbw + 5 * b, 20);
            for (int i = rows / 5 * 5; i < rows; i++) d[i] = w[(long)(i / 5) * nbw + 5 * b + i % 5];
        }
        off += rows;
    }
    S->ticks += dmax - smin;
    S->runs++;
    if (bad) { if (!S->hw_bad) S->first_bad = r; S->hw_bad++; }
    S->ns += now_ns() - t0;
    return 0;
}
static int run_mat(const Ctx *c, int r, int ntok, int8_t *const *xq, int K, int32_t **y, Stats *S) {
    if (c->emulate == 2) {                        /* timing of the rest only: products replaced by a cheap stand-in */
        int R = 0;
        for (int e = 0; e < c->n; e++) R += c->rows[r][e];
        for (int b = 0; b < ntok; b++)
            for (int i = 0; i < R; i++) y[b][i] = (i & 255) - 128;
        S->runs++;
        return 0;
    }
    return c->emulate ? emu5(c, r, xq, ntok, K, y, S) : job5(c, r, xq, ntok, K, y, S);
}

/* ---- falcon_np's operations */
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
/* quant(): scale = float32(1 / m) * 127 (torch's 127 / t), xq = clamp(round_half_even(a * scale)) */
static float quant(const float *a, int n, int8_t *xq) {
    float m = 0.f;
    for (int i = 0; i < n; i++) { float v = fabsf(a[i]); if (v > m) m = v; }
    if (m < 1e-5f) m = (float)1e-5;
    float scale = (1.0f / m) * 127.0f;
    #pragma omp parallel for schedule(static) if (n > 8192)
    for (int i = 0; i < n; i++) {
        float v = rintf(a[i] * scale);
        xq[i] = (int8_t)(v > 127.f ? 127.f : v < -128.f ? -128.f : v);
    }
    return scale;
}
static void rope(float *v, const float *cs, const float *sn) {
    float r[HD];
    for (int d = 0; d < HD; d++) r[d] = d < HD / 2 ? -v[d + HD / 2] : v[d - HD / 2];
    for (int d = 0; d < HD; d++) v[d] = v[d] * cs[d] + r[d] * sn[d];
}

/* ntok (1 or 2) consecutive tokens at positions t, t+1: emb[b] -> hout[b] (final-normed hidden). xrec[4*b+j] /
   yrec[4*b+j]: token b's record rows for job j (x: + l*K_j; y: + l*Ry_j). Returns 0, or -1 if a run failed. */
static int step_n(const Ctx *c, int ntok, const float *const *emb, int t, int8_t **xrec, int32_t **yrec, float **hout,
                  Stats *S) {
    static float h[2][HID], a[2][HID], qkv[2][QKV], att[2][NH * HD], m[2][FF];
    static int32_t y[2][2 * FF], yd[3][2][HID];
    if (ntok < 1 || ntok > 2 || t + ntok > c->maxlen) return -1;
    long g0 = now_ns(), jn0 = S->ns;
    const int Kj[4] = {HID, HID, HID, FF}, Ry[4] = {QKV, HID, 2 * FF, 3 * HID};
    const int NV = NH + 2 * NKV;
    int8_t *xq[2]; int32_t *yp[2]; float sc[2];
    for (int b = 0; b < ntok; b++) memcpy(h[b], emb[b], sizeof h[b]);
    for (int l = 0; l < NL; l++) {
        const float *ws = c->ws + 7 * l;
        int r0 = NRUN * l;
        /* attention: qkv */
        for (int b = 0; b < ntok; b++) {
            xq[b] = xrec[4 * b + 0] + (long)l * Kj[0];
            rmsnorm(h[b], c->in_ln + (long)l * HID, HID, a[b]);
            sc[b] = quant(a[b], HID, xq[b]);
            yp[b] = y[b];
        }
        if (run_mat(c, r0 + 0, ntok, xq, HID, yp, S)) return -1;
        for (int b = 0; b < ntok; b++) memcpy(yrec[4 * b + 0] + (long)l * Ry[0], y[b], QKV * 4);
        #pragma omp parallel for schedule(static)
        for (int jj = 0; jj < ntok * NV; jj++) {
            int b = jj / NV, j = jj % NV, tb = t + b;
            float *v = qkv[b] + j * HD;
            float d = (j < NH ? ws[0] : j < NH + NKV ? ws[1] : ws[2]) * sc[b];
            for (int i = 0; i < HD; i++) v[i] = (float)y[b][j * HD + i] / d;
            if (j < NH + NKV) rope(v, c->cosT + (long)tb * HD, c->sinT + (long)tb * HD);
            if (j >= NH && j < NH + NKV) memcpy(c->K + (((long)l * NKV + (j - NH)) * c->maxlen + tb) * HD, v, HD * 4);
            if (j >= NH + NKV) memcpy(c->V + (((long)l * NKV + (j - NH - NKV)) * c->maxlen + tb) * HD, v, HD * 4);
        }
        #pragma omp parallel for schedule(static)
        for (int hb = 0; hb < ntok * NH; hb++) {
            int b = hb / NH, hh = hb % NH, tb = t + b, g = hh / (NH / NKV);
            const float *q = qkv[b] + hh * HD;
            const float *Kc = c->K + ((long)l * NKV + g) * c->maxlen * HD, *Vc = c->V + ((long)l * NKV + g) * c->maxlen * HD;
            double scr[MAXT], mx = -1e300, sum = 0, acc[HD];
            for (int tt = 0; tt <= tb; tt++) {
                double s8[8] = {0};
                for (int k = 0; k < HD; k += 8)
                    for (int u = 0; u < 8; u++) s8[u] = s8[u] + (double)q[k + u] * (double)Kc[tt * HD + k + u];
                double d = ((s8[0] + s8[1]) + (s8[2] + s8[3])) + ((s8[4] + s8[5]) + (s8[6] + s8[7]));
                scr[tt] = d * 0.0625;                                   /* HD ** -0.5 */
                if (scr[tt] > mx) mx = scr[tt];
            }
            for (int tt = 0; tt <= tb; tt++) { scr[tt] = exp(scr[tt] - mx); sum += scr[tt]; }
            for (int k = 0; k < HD; k++) acc[k] = 0;
            for (int tt = 0; tt <= tb; tt++) {
                double p = scr[tt] / sum;
                for (int k = 0; k < HD; k++) acc[k] = acc[k] + p * (double)Vc[tt * HD + k];
            }
            for (int k = 0; k < HD; k++) att[b][hh * HD + k] = (float)acc[k];
        }
        /* o_proj (no sub-norm in Falcon) + residual */
        for (int b = 0; b < ntok; b++) {
            xq[b] = xrec[4 * b + 1] + (long)l * Kj[1];
            sc[b] = quant(att[b], HID, xq[b]);
        }
        if (run_mat(c, r0 + 1, ntok, xq, HID, yp, S)) return -1;
        for (int b = 0; b < ntok; b++) {
            memcpy(yrec[4 * b + 1] + (long)l * Ry[1], y[b], HID * 4);
            float d = ws[3] * sc[b];
            for (int i = 0; i < HID; i++) h[b][i] = h[b][i] + (float)y[b][i] / d;
        }
        /* MLP: gate_up in 3 row parts, SiLU(gate) * up, down in 3 input parts */
        for (int b = 0; b < ntok; b++) {
            xq[b] = xrec[4 * b + 2] + (long)l * Kj[2];
            rmsnorm(h[b], c->post_ln + (long)l * HID, HID, a[b]);
            sc[b] = quant(a[b], HID, xq[b]);
        }
        for (int p = 0; p < 3; p++) {
            int32_t *ypp[2] = {y[0] + p * GU, y[1] + p * GU};
            if (run_mat(c, r0 + 2 + p, ntok, xq, HID, ypp, S)) return -1;
        }
        for (int b = 0; b < ntok; b++) {
            memcpy(yrec[4 * b + 2] + (long)l * Ry[2], y[b], 2 * FF * 4);
            float dg = ws[4] * sc[b], du = ws[5] * sc[b];
            const int32_t *yb = y[b];
            float *mb = m[b];
            #pragma omp parallel for schedule(static)
            for (int i = 0; i < FF; i++) {
                float g = (float)yb[i] / dg, u = (float)yb[FF + i] / du;
                double g64 = g;
                float s = (float)(g64 / (1.0 + exp(-g64)));
                mb[i] = s * u;
            }
        }
        for (int b = 0; b < ntok; b++) {
            xq[b] = xrec[4 * b + 3] + (long)l * Kj[3];
            sc[b] = quant(m[b], FF, xq[b]);
        }
        for (int p = 0; p < 3; p++) {
            int8_t *xp[2] = {xq[0] + p * KD, ntok > 1 ? xq[1] + p * KD : NULL};
            int32_t *ypp[2] = {yd[p][0], yd[p][1]};
            if (run_mat(c, r0 + 5 + p, ntok, xp, KD, ypp, S)) return -1;
        }
        for (int b = 0; b < ntok; b++) {
            for (int p = 0; p < 3; p++) memcpy(yrec[4 * b + 3] + (long)l * Ry[3] + p * HID, yd[p][b], HID * 4);
            float d = ws[6] * sc[b];
            for (int i = 0; i < HID; i++) {
                int32_t s = yd[0][b][i] + yd[1][b][i] + yd[2][b][i];
                h[b][i] = h[b][i] + (float)s / d;
            }
        }
    }
    for (int b = 0; b < ntok; b++) rmsnorm(h[b], c->final_norm, HID, hout[b]);
    S->glue_ns += (now_ns() - g0) - (S->ns - jn0);
    return 0;
}
int step(const Ctx *c, const float *emb, int t, int8_t **xrec, int32_t **yrec, float *hout, Stats *S) {
    return step_n(c, 1, &emb, t, xrec, yrec, &hout, S);
}
int step2(const Ctx *c, const float *e0, const float *e1, int t, int8_t **xrec, int32_t **yrec, float *h0, float *h1,
          Stats *S) {
    const float *emb[2] = {e0, e1};
    float *hout[2] = {h0, h1};
    return step_n(c, 2, emb, t, xrec, yrec, hout, S);
}
int ctx_size(void) { return (int)sizeof(Ctx); }
