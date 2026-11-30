#!/usr/bin/env python3
"""BitNet b1.58 2B4T generating text on the KV260: every ternary product on the four engines, the rest on the ARM.

    sudo python3 -B eng_model_board.py      (in the unpacked ternary-eng4 package, beside bitnet_np.py, eng_w.bin,
                                             embed.bf16, params.npz, meta.json; the PC runs it with engine/run_model.py)
    sudo python3 -B eng_model_board.py --head   (milestone 6, ternary-eng4h package + head_w.bin, head.npz, lm_head.py:
                                             the output layer on the 4 head engines with the certified argmax)

All 30 layers' ternary matrices (2.1 G weights, 521 MB packed) are placed in DMA memory once; per token the ARM runs
engine/bitnet_np.py (norms, 8-bit activations, RoPE, attention with a KV cache, ReLU^2, residuals) and every one of
the 120 matrix-vector products per token goes to the engines (4 runs per layer: qkv, o, gate+up, down; rows split
equally over 4 engines, one start signal). The output layer (128256 x 2560, bf16, tied to the embedding) runs on the
4 ARM cores in C (NEON, OpenMP). Greedy decoding of the demo sentence + 16 tokens.

Nothing is checked against stored answers here: every product's int8 input and int32 result is recorded and sent
back, and the PC recomputes all of them (engine/eng_model.py audit). This script checks the hardware side of every
run (status done, no write error, every weight beat read) and makes a planted run: one weight of layer 17's down_proj
changed in DMA memory, the first token run again, the weight restored, the first token run once more.
Saves board_out.npz + model_result.json. Written 19 Nov 2026 (engine milestone 5).

Milestone 7 (19 Nov 2026): the ARM's part of each token runs on all 4 cores with bit-identical arithmetic (fused
rmsnorm+quant keeping rmsnorm's 8-lane sum order, dequant fused with the residual add and with ReLU^2, NEON ReLU^2
instead of a branchy scalar loop), the record arrays and KV cache are touched once at start-up (their first-touch
page faults were ~6 ms per token), and the certificate runs in one OpenMP region that keeps only rows that can still
be candidates (A and U are no longer stored)."""
import ctypes, hashlib, json, os, subprocess, sys, time
import numpy as np
import eng_data as D
import eng_board as E
import bitnet_np as BN

HOST_C = r"""
#include <stddef.h>
#include <stdint.h>
#include <string.h>
#include <time.h>
#include <arm_neon.h>
static void flush(void *p, size_t n) {          /* DC CIVAC over [p, p + n): see eng_board.py */
    uint64_t ctr;
    __asm__ volatile("mrs %0, ctr_el0" : "=r"(ctr));
    size_t line = (size_t)4 << ((ctr >> 16) & 15);
    uintptr_t a = (uintptr_t)p & ~(uintptr_t)(line - 1), e = (uintptr_t)p + n;
    __asm__ volatile("dsb sy" ::: "memory");
    for (; a < e; a += line) __asm__ volatile("dc civac, %0" :: "r"(a) : "memory");
    __asm__ volatile("dsb sy" ::: "memory");
}
/* One run: fill the result buffer with the marker (so a missing write cannot pass), write each engine's
   configuration (n * ncfg (offset, value) pairs), copy x in, flush, start all (CTRL 0x04 = 2 on engine 0), poll
   every STATUS for done, read each engine's status/beats/write-error/start tick/done tick into st (5 per engine),
   invalidate the results and copy them out. Returns nanoseconds, or -1 if an engine never finishes. */
long run_job(volatile uint32_t **regs, int n, const uint32_t *cfg, int ncfg, void *xdst, const void *xsrc,
             size_t xlen, void *ysrc, void *ydst, size_t ylen, uint32_t *st) {
    struct timespec t0, t1;
    clock_gettime(CLOCK_MONOTONIC, &t0);
    memset(ysrc, 0x5A, ylen);
    flush(ysrc, ylen);
    for (int e = 0; e < n; e++)
        for (int i = 0; i < ncfg; i++) regs[e][cfg[2 * (e * ncfg + i)] / 4] = cfg[2 * (e * ncfg + i) + 1];
    memcpy(xdst, xsrc, xlen);
    flush(xdst, xlen);
    regs[0][1] = 2;
    for (int e = 0; e < n; e++) {
        long k = 0;
        while (!(regs[e][2] & 2)) if (++k > 200000000L) return -1;
    }
    for (int e = 0; e < n; e++) {
        st[5 * e] = regs[e][0x08 / 4]; st[5 * e + 1] = regs[e][0x20 / 4]; st[5 * e + 2] = regs[e][0x50 / 4];
        st[5 * e + 3] = regs[e][0x34 / 4]; st[5 * e + 4] = regs[e][0x38 / 4];
    }
    flush(ysrc, ylen);
    memcpy(ydst, ysrc, ylen);
    clock_gettime(CLOCK_MONOTONIC, &t1);
    return (t1.tv_sec - t0.tv_sec) * 1000000000L + (t1.tv_nsec - t0.tv_nsec);
}
/* ---------------------------------------------------------------- one whole token in C (engine milestone 5)
   The same arithmetic as engine/bitnet_np.py, operation by operation (compiled with -ffp-contract=off so a*b+c*d
   rounds like numpy; float64 where bitnet_np uses float64). Every product goes to the engines through job(). */
#include <math.h>
#define NL 30
#define HID 2560
#define NH 20
#define NKV 5
#define HD 128
#define FF 6912
#define MAXE 4
#define MAXT 4096
typedef struct {
    int n, maxlen;
    volatile uint32_t **regs;
    void *xbuf;
    const uint32_t *cfg[NL * 4]; int ncfg[NL * 4];
    void *ybuf[NL * 4]; long ylen[NL * 4]; int ystride[NL * 4]; int rows[NL * 4][MAXE]; long beats[NL * 4];
    const float *in_ln, *attn_sub, *post_ln, *ffn_sub, *final_norm;   /* NL*HID, NL*HID, NL*HID, NL*FF, HID */
    const float *ws;                                                   /* NL*7: q k v o gate up down */
    const float *cosT, *sinT;                                          /* maxlen*HD */
    float *K, *V;                                                      /* NL*NKV*maxlen*HD */
    int eng5;                                                          /* milestone 8: tern_eng5 engines (job5) */
} Ctx;
typedef struct { long ns, ticks, runs, hw_bad, first_bad, glue_ns; } Stats;

static long now_ns(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec * 1000000000L + t.tv_nsec; }

static int job(const Ctx *c, int r, const int8_t *xq, int K, int32_t *y, Stats *S) {
    long t0 = now_ns();
    int n = c->n;
    memset(c->ybuf[r], 0x5A, c->ylen[r]);
    flush(c->ybuf[r], c->ylen[r]);
    const uint32_t *cfg = c->cfg[r];
    int ncfg = c->ncfg[r];
    for (int e = 0; e < n; e++)
        for (int i = 0; i < ncfg; i++) c->regs[e][cfg[2 * (e * ncfg + i)] / 4] = cfg[2 * (e * ncfg + i) + 1];
    memcpy(c->xbuf, xq, K);
    flush(c->xbuf, K);
    c->regs[0][1] = 2;
    for (int e = 0; e < n; e++) {
        long k = 0;
        while (!(c->regs[e][2] & 2)) if (++k > 200000000L) return -1;
    }
    long beats = 0; int bad = 0;
    uint32_t st0 = c->regs[0][0x34 / 4];
    long smin = 0, dmax = 0;
    for (int e = 0; e < n; e++) {
        uint32_t status = c->regs[e][0x08 / 4], yerr = c->regs[e][0x50 / 4];
        beats += c->regs[e][0x20 / 4];
        if (status != 2 || yerr != 0) bad = 1;
        long s = (int32_t)(c->regs[e][0x34 / 4] - st0), d = (int32_t)(c->regs[e][0x38 / 4] - st0);
        if (e == 0 || s < smin) smin = s;
        if (e == 0 || d > dmax) dmax = d;
    }
    if (beats != c->beats[r]) bad = 1;
    flush(c->ybuf[r], c->ylen[r]);
    int off = 0;
    for (int e = 0; e < n; e++) {
        memcpy(y + off, (int32_t *)c->ybuf[r] + (long)e * c->ystride[r], c->rows[r][e] * 4);
        off += c->rows[r][e];
    }
    S->ticks += dmax - smin;
    S->runs++;
    if (bad) { if (!S->hw_bad) S->first_bad = r; S->hw_bad++; }
    S->ns += now_ns() - t0;
    return 0;
}

/* NEON versions (n is a multiple of 16 everywhere here). Per element the arithmetic is bitnet_np's exactly (float32
   multiply, divide, round half to even, clamp); only rmsnorm's float64 sum of squares is added in 8 partial sums
   (numpy's pairwise sum has its own order too), which can at most move a value on a rounding boundary. */
static void rmsnorm(const float *x, const float *w, int n, float *out) {
    float64x2_t a0 = vdupq_n_f64(0), a1 = a0, a2 = a0, a3 = a0;
    for (int i = 0; i < n; i += 8) {
        float32x4_t v0 = vld1q_f32(x + i), v1 = vld1q_f32(x + i + 4);
        float64x2_t d0 = vcvt_f64_f32(vget_low_f32(v0)), d1 = vcvt_high_f64_f32(v0);
        float64x2_t d2 = vcvt_f64_f32(vget_low_f32(v1)), d3 = vcvt_high_f64_f32(v1);
        a0 = vaddq_f64(a0, vmulq_f64(d0, d0)); a1 = vaddq_f64(a1, vmulq_f64(d1, d1));
        a2 = vaddq_f64(a2, vmulq_f64(d2, d2)); a3 = vaddq_f64(a3, vmulq_f64(d3, d3));
    }
    double acc = vaddvq_f64(vaddq_f64(vaddq_f64(a0, a1), vaddq_f64(a2, a3)));
    float32x4_t vi = vdupq_n_f32((float)(1.0 / sqrt(acc / n + 1e-5)));
    for (int i = 0; i < n; i += 4) vst1q_f32(out + i, vmulq_f32(vld1q_f32(w + i), vmulq_f32(vld1q_f32(x + i), vi)));
}

static void rope(float *v, const float *cs, const float *sn) {
    float r[HD];
    for (int d = 0; d < HD; d++) r[d] = d < HD / 2 ? -v[d + HD / 2] : v[d - HD / 2];
    for (int d = 0; d < HD; d++) v[d] = v[d] * cs[d] + r[d] * sn[d];
}

/* ---- engine milestone 7: the ARM's part of each token on all 4 cores. Every value is computed with exactly the
   operations of the single-core version (milestone 5): the same float32/float64 operations in the same order per
   element, and the same 8-lane order for rmsnorm's float64 sum of squares, so the results are bit-identical; only
   which core computes which elements changed (OpenMP, fixed static split). */
#include <omp.h>
static double rq_part[4][2];
static float rq_max[16];
/* rmsnorm() then quant(), fused. The float64 sum of squares keeps rmsnorm's 8 lanes (lane pair p = elements
   i + 2p, i + 2p + 1 of every 8, ascending) and combines them as rmsnorm does: ((a0 + a1) + (a2 + a3)), then the
   two halves. Lane pair p runs on thread p mod nt, so every bit is rmsnorm's. Max |.| is exact in any order. */
static float rmsnorm_quant(const float *x, const float *w, int n, float *out, int8_t *xq) {
    float sc = 0.f;
    #pragma omp parallel num_threads(omp_get_max_threads() < 16 ? omp_get_max_threads() : 16)
    {
        int k = omp_get_thread_num(), nt = omp_get_num_threads();
        for (int p = k; p < 4; p += nt) {
            double s0 = 0, s1 = 0;
            for (int i = 2 * p; i < n; i += 8) { double d0 = x[i], d1 = x[i + 1]; s0 = s0 + d0 * d0; s1 = s1 + d1 * d1; }
            rq_part[p][0] = s0; rq_part[p][1] = s1;
        }
        #pragma omp barrier
        double l0 = (rq_part[0][0] + rq_part[1][0]) + (rq_part[2][0] + rq_part[3][0]);
        double l1 = (rq_part[0][1] + rq_part[1][1]) + (rq_part[2][1] + rq_part[3][1]);
        double acc = l0 + l1;
        float32x4_t vi = vdupq_n_f32((float)(1.0 / sqrt(acc / n + 1e-5)));
        int nb = n / 16, b0 = k * nb / nt, b1 = (k + 1) * nb / nt;
        float32x4_t mx = vdupq_n_f32(0);
        for (int i = 16 * b0; i < 16 * b1; i += 4) {
            float32x4_t v = vmulq_f32(vld1q_f32(w + i), vmulq_f32(vld1q_f32(x + i), vi));
            vst1q_f32(out + i, v);
            mx = vmaxq_f32(mx, vabsq_f32(v));
        }
        rq_max[k] = vmaxvq_f32(mx);
        #pragma omp barrier
        float32x4_t mm = vdupq_n_f32(0);
        for (int j = 0; j < nt; j++) mm = vmaxq_f32(mm, vdupq_n_f32(rq_max[j]));
        float m = vgetq_lane_f32(mm, 0);
        if (m < 1e-5f) m = (float)1e-5;
        float scale = 127.0f / m;
        if (k == 0) sc = scale;
        float32x4_t s = vdupq_n_f32(scale), hi = vdupq_n_f32(127.f), lo = vdupq_n_f32(-128.f);
        for (int i = 16 * b0; i < 16 * b1; i += 16) {
            int32x4_t r[4];
            for (int q = 0; q < 4; q++)
                r[q] = vcvtq_s32_f32(vmaxq_f32(lo, vminq_f32(hi, vrndnq_f32(vmulq_f32(vld1q_f32(out + i + 4 * q), s)))));
            int16x8_t h0 = vcombine_s16(vmovn_s32(r[0]), vmovn_s32(r[1])), h1 = vcombine_s16(vmovn_s32(r[2]), vmovn_s32(r[3]));
            vst1q_s8(xq + i, vcombine_s8(vmovn_s16(h0), vmovn_s16(h1)));
        }
    }
    return sc;
}
/* h[i] = h[i] + (y[i] / s) * ws: dequant() then the residual add, element by element. */
static void dq_add(const int32_t *y, int n, float s, float ws, float *h) {
    float32x4_t vs = vdupq_n_f32(s), vw = vdupq_n_f32(ws);
    #pragma omp parallel for schedule(static)
    for (int b = 0; b < n / 64; b++)
        for (int i = 64 * b; i < 64 * b + 64; i += 4)
            vst1q_f32(h + i, vaddq_f32(vld1q_f32(h + i), vmulq_f32(vdivq_f32(vcvtq_f32_s32(vld1q_s32(y + i)), vs), vw)));
}
static void dq16(const int32_t *y, float s, float ws, float *out, int n) {
    float32x4_t vs = vdupq_n_f32(s), vw = vdupq_n_f32(ws);
    for (int i = 0; i < n; i += 4) vst1q_f32(out + i, vmulq_f32(vdivq_f32(vcvtq_f32_s32(vld1q_s32(y + i)), vs), vw));
}

/* Milestone 8: one run on tern_eng5 engines for ntok (1 or 2) tokens at once: the weights are read once for all of
   them. Each engine writes, per row group of 5 rows, the ntok*5 results (token-major) padded to whole 16-byte beats;
   they are unpacked here into y[b] (row order, all engines). Checks as job(); NTOK is written after the configuration. */
static int job5(const Ctx *c, int r, int8_t *const *xq, int ntok, int K, int32_t **y, Stats *S) {
    long t0 = now_ns();
    int n = c->n, nbw = (ntok * 5 + 3) / 4 * 4;                        /* int32 words per row group */
    for (int e = 0; e < n; e++) {                                      /* marker over exactly the bytes written */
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
    for (int e = 0; e < n; e++) {                                      /* unpack: group g -> rows 5g .. 5g+4 */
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
    if (c->eng5) return job5(c, r, xq, ntok, K, y, S);
    return ntok == 1 ? job(c, r, xq[0], K, y[0], S) : -1;
}

/* ntok (1 or 2) consecutive tokens at positions t, t+1: emb[b] (HID floats) -> hout[b] (final-normed hidden, HID).
   xrec[4*b + j] / yrec[4*b + j]: token b's record rows for job j (xrec + l*K_j, yrec + l*R_j). Every token's arithmetic
   is exactly the one-token arithmetic (milestones 5 and 7): only the products of both tokens share one engine run
   (milestone 8). Token 1's attention sees position t's keys and values of the same layer, as it would one at a time.
   Returns 0, or -1 if an engine never finished. */
static int step_n(const Ctx *c, int ntok, const float *const *emb, int t, int8_t **xrec, int32_t **yrec, float **hout,
                  Stats *S) {
    static float h[2][HID], a[2][FF], qkv[2][NH * HD + 2 * NKV * HD], att[2][NH * HD], m[2][FF];
    static int32_t y[2][2 * FF];
    if (ntok < 1 || ntok > 2) return -1;
    long g0 = now_ns(), jn0 = S->ns;
    const int Kj[4] = {HID, HID, HID, FF}, Rj[4] = {NH * HD + 2 * NKV * HD, HID, 2 * FF, HID};
    const int NV = NH + 2 * NKV;
    int8_t *xq[2]; int32_t *yp[2] = {y[0], y[1]}; float sc[2];
    for (int b = 0; b < ntok; b++) memcpy(h[b], emb[b], sizeof h[b]);
    for (int l = 0; l < NL; l++) {
        const float *ws = c->ws + 7 * l;
        /* attention */
        for (int b = 0; b < ntok; b++) {
            xq[b] = xrec[4 * b + 0] + (long)l * Kj[0];
            sc[b] = rmsnorm_quant(h[b], c->in_ln + (long)l * HID, HID, a[b], xq[b]);
        }
        if (run_mat(c, 4 * l + 0, ntok, xq, HID, yp, S)) return -1;
        for (int b = 0; b < ntok; b++) memcpy(yrec[4 * b + 0] + (long)l * Rj[0], y[b], Rj[0] * 4);
        /* per token, 30 vectors of HD: 20 q heads, 5 k, 5 v: dequant, RoPE on q and k, k and v into the cache */
        #pragma omp parallel for schedule(static)
        for (int jj = 0; jj < ntok * NV; jj++) {
            int b = jj / NV, j = jj % NV, tb = t + b;
            float *v = qkv[b] + j * HD;
            float wsj = j < NH ? ws[0] : j < NH + NKV ? ws[1] : ws[2];
            dq16(y[b] + j * HD, sc[b], wsj, v, HD);
            if (j < NH + NKV) rope(v, c->cosT + (long)tb * HD, c->sinT + (long)tb * HD);
            if (j >= NH && j < NH + NKV) memcpy(c->K + (((long)l * NKV + (j - NH)) * c->maxlen + tb) * HD, v, HD * 4);
            if (j >= NH + NKV) memcpy(c->V + (((long)l * NKV + (j - NH - NKV)) * c->maxlen + tb) * HD, v, HD * 4);
        }
        #pragma omp parallel for schedule(static)                    /* heads are independent: 4 cores */
        for (int hb = 0; hb < ntok * NH; hb++) {
            int b = hb / NH, hh = hb % NH, tb = t + b;
            const float *q = qkv[b];
            double scr[MAXT];
            int g = hh / (NH / NKV);
            const float *Kc = c->K + ((long)l * NKV + g) * c->maxlen * HD, *Vc = c->V + ((long)l * NKV + g) * c->maxlen * HD;
            double mx = -1e300, sum = 0;
            float64x2_t qd[HD / 2];
            for (int k = 0; k < HD; k += 4) {
                float32x4_t v = vld1q_f32(q + hh * HD + k);
                qd[k / 2] = vcvt_f64_f32(vget_low_f32(v)); qd[k / 2 + 1] = vcvt_high_f64_f32(v);
            }
            for (int tt = 0; tt <= tb; tt++) {
                float64x2_t s0 = vdupq_n_f64(0), s1 = s0, s2 = s0, s3 = s0;
                const float *kr = Kc + tt * HD;
                for (int k = 0; k < HD; k += 8) {
                    float32x4_t v0 = vld1q_f32(kr + k), v1 = vld1q_f32(kr + k + 4);
                    s0 = vaddq_f64(s0, vmulq_f64(qd[k / 2], vcvt_f64_f32(vget_low_f32(v0))));
                    s1 = vaddq_f64(s1, vmulq_f64(qd[k / 2 + 1], vcvt_high_f64_f32(v0)));
                    s2 = vaddq_f64(s2, vmulq_f64(qd[k / 2 + 2], vcvt_f64_f32(vget_low_f32(v1))));
                    s3 = vaddq_f64(s3, vmulq_f64(qd[k / 2 + 3], vcvt_high_f64_f32(v1)));
                }
                double d = vaddvq_f64(vaddq_f64(vaddq_f64(s0, s1), vaddq_f64(s2, s3)));
                scr[tt] = d * 0.08838834764831845;
                if (scr[tt] > mx) mx = scr[tt];
            }
            for (int tt = 0; tt <= tb; tt++) { scr[tt] = exp(scr[tt] - mx); sum += scr[tt]; }
            float64x2_t acc[HD / 2];
            for (int k = 0; k < HD / 2; k++) acc[k] = vdupq_n_f64(0);
            for (int tt = 0; tt <= tb; tt++) {
                float64x2_t p = vdupq_n_f64(scr[tt] / sum);
                const float *vr = Vc + tt * HD;
                for (int k = 0; k < HD; k += 4) {
                    float32x4_t v = vld1q_f32(vr + k);
                    acc[k / 2] = vaddq_f64(acc[k / 2], vmulq_f64(p, vcvt_f64_f32(vget_low_f32(v))));
                    acc[k / 2 + 1] = vaddq_f64(acc[k / 2 + 1], vmulq_f64(p, vcvt_high_f64_f32(v)));
                }
            }
            for (int k = 0; k < HD; k += 4)
                vst1q_f32(att[b] + hh * HD + k, vcombine_f32(vcvt_f32_f64(acc[k / 2]), vcvt_f32_f64(acc[k / 2 + 1])));
        }
        for (int b = 0; b < ntok; b++) {
            xq[b] = xrec[4 * b + 1] + (long)l * Kj[1];
            sc[b] = rmsnorm_quant(att[b], c->attn_sub + (long)l * HID, HID, a[b], xq[b]);
        }
        if (run_mat(c, 4 * l + 1, ntok, xq, HID, yp, S)) return -1;
        for (int b = 0; b < ntok; b++) {
            memcpy(yrec[4 * b + 1] + (long)l * Rj[1], y[b], Rj[1] * 4);
            dq_add(y[b], HID, sc[b], ws[3], h[b]);
        }
        /* MLP */
        for (int b = 0; b < ntok; b++) {
            xq[b] = xrec[4 * b + 2] + (long)l * Kj[2];
            sc[b] = rmsnorm_quant(h[b], c->post_ln + (long)l * HID, HID, a[b], xq[b]);
        }
        if (run_mat(c, 4 * l + 2, ntok, xq, HID, yp, S)) return -1;
        for (int b = 0; b < ntok; b++) {
            memcpy(yrec[4 * b + 2] + (long)l * Rj[2], y[b], Rj[2] * 4);
            /* gate, up dequant and ReLU^2 * up, fused: m = (relu(g) * relu(g)) * u */
            const int32_t *yb = y[b];
            float *mb = m[b];
            float32x4_t vs = vdupq_n_f32(sc[b]), w4 = vdupq_n_f32(ws[4]), w5 = vdupq_n_f32(ws[5]), z = vdupq_n_f32(0.f);
            #pragma omp parallel for schedule(static)
            for (int bl = 0; bl < FF / 64; bl++)
                for (int i = 64 * bl; i < 64 * bl + 64; i += 4) {
                    float32x4_t gg = vmulq_f32(vdivq_f32(vcvtq_f32_s32(vld1q_s32(yb + i)), vs), w4);
                    float32x4_t uu = vmulq_f32(vdivq_f32(vcvtq_f32_s32(vld1q_s32(yb + FF + i)), vs), w5);
                    float32x4_t gr = vbslq_f32(vcgtq_f32(gg, z), gg, z);
                    vst1q_f32(mb + i, vmulq_f32(vmulq_f32(gr, gr), uu));
                }
        }
        for (int b = 0; b < ntok; b++) {
            xq[b] = xrec[4 * b + 3] + (long)l * Kj[3];
            sc[b] = rmsnorm_quant(m[b], c->ffn_sub + (long)l * FF, FF, a[b], xq[b]);
        }
        if (run_mat(c, 4 * l + 3, ntok, xq, FF, yp, S)) return -1;
        for (int b = 0; b < ntok; b++) {
            memcpy(yrec[4 * b + 3] + (long)l * Rj[3], y[b], Rj[3] * 4);
            dq_add(y[b], HID, sc[b], ws[6], h[b]);
        }
    }
    for (int b = 0; b < ntok; b++) rmsnorm(h[b], c->final_norm, HID, hout[b]);
    S->glue_ns += (now_ns() - g0) - (S->ns - jn0);
    return 0;
}
/* One token at position t (xrec/yrec: its 4 record rows). Returns 0, or -1 if an engine never finished. */
int step(const Ctx *c, const float *emb, int t, int8_t **xrec, int32_t **yrec, float *hout, Stats *S) {
    return step_n(c, 1, &emb, t, xrec, yrec, &hout, S);
}
/* Two tokens at positions t and t+1, one engine run per matrix for both (milestone 8; tern_eng5 engines only).
   xrec/yrec: 8 record rows (token 0's 4 jobs, then token 1's). */
int step2(const Ctx *c, const float *e0, const float *e1, int t, int8_t **xrec, int32_t **yrec, float *h0, float *h1,
          Stats *S) {
    const float *emb[2] = {e0, e1};
    float *hout[2] = {h0, h1};
    return c->eng5 ? step_n(c, 2, emb, t, xrec, yrec, hout, S) : -1;
}
/* Output layer: out[r] = sum_k bf16(E[r][k]) * h[k], rows over the 4 cores (OpenMP), 16 lanes per step (NEON).
   row_dot is the one routine both logits() and logits_rows() use, so a row's value is the same bits either way. */
static inline float row_dot(const uint16_t *e, const float *h, int H) {
    float32x4_t a0 = vdupq_n_f32(0), a1 = a0, a2 = a0, a3 = a0;
    for (int k = 0; k < H; k += 16) {
        uint16x8_t u0 = vld1q_u16(e + k), u1 = vld1q_u16(e + k + 8);
        a0 = vfmaq_f32(a0, vreinterpretq_f32_u32(vshll_n_u16(vget_low_u16(u0), 16)), vld1q_f32(h + k));
        a1 = vfmaq_f32(a1, vreinterpretq_f32_u32(vshll_high_n_u16(u0, 16)), vld1q_f32(h + k + 4));
        a2 = vfmaq_f32(a2, vreinterpretq_f32_u32(vshll_n_u16(vget_low_u16(u1), 16)), vld1q_f32(h + k + 8));
        a3 = vfmaq_f32(a3, vreinterpretq_f32_u32(vshll_high_n_u16(u1, 16)), vld1q_f32(h + k + 12));
    }
    return vaddvq_f32(vaddq_f32(vaddq_f32(a0, a1), vaddq_f32(a2, a3)));
}
void logits(const uint16_t *E, const float *h, float *out, long V, int H) {
    #pragma omp parallel for schedule(static)
    for (long r = 0; r < V; r++) out[r] = row_dot(E + r * H, h, H);
}
void logits_rows(const uint16_t *E, const float *h, const int32_t *rows, int n, float *out, int H) {
    for (int i = 0; i < n; i++) out[i] = row_dot(E + (long)rows[i] * H, h, H);
}
/* ---------------------------------------------------------------- output layer milestone 6: the certificate
   S: exact int64 sums from the head engines (nseg slices: rows seg_rows[i], stride seg_stride[i] int64s apart).
   The same float64 operations, in the same order, as engine/lm_head.py certify() (numpy ufuncs: no FMA; this file is
   compiled with -ffp-contract=off): A = (e*s)*S; U = ((dmax*h1) + ((e*rmax)*q1)) + ((g*M)*h1);
   U = (U*(1+1e-12) + (8*u64)*|A|) + 1e-300; LB = max(A - U); candidates: A + U >= LB, in row order.
   Returns the number of candidates (at most maxc; -1 if more); nseg <= 8.
   Milestone 7: one OpenMP region; thread k takes slice k of every segment (each row's arithmetic unchanged). A row
   can only be a candidate if A + U >= the largest A - U seen so far by its thread (that running max is <= LB), so
   each thread keeps just those rows (with A + U) while it goes; after the exact max LB it filters them. If a thread's
   list would overflow, it recomputes A + U for its rows instead (same arithmetic, same bits). Candidates are written
   at offsets that keep row order (segment, then slice): the same list as the serial definition above. */
#define CERT_KEEP 8192
static inline double cert_au(const int64_t *Si, long j, long r, const double *e, const double *dmax, const double *q1,
                             const double *M, double s, double rmax, double h1, double g, double *lo) {
    const double u64 = 1.1102230246251565e-16;        /* 2^-53 */
    double a = (e[r] * s) * (double)Si[j];
    double u = ((dmax[r] * h1) + ((e[r] * rmax) * q1[r])) + ((g * M[r]) * h1);
    u = (u * (1 + 1e-12) + (8 * u64) * fabs(a)) + 1e-300;
    *lo = a - u;
    return a + u;
}
int head_cert(const int64_t *restrict S, int nseg, const int32_t *seg_rows, const int32_t *seg_stride,
              const double *restrict e, const double *restrict dmax, const double *restrict q1,
              const double *restrict M, double s, double rmax, double h1, double g, int32_t *cand, int maxc) {
    static double lbt[16], kv[16][CERT_KEEP];
    static int32_t kr[16][CERT_KEEP];
    static int cnt[8][16], nk[16];
    if (nseg > 8) return -2;
    long r0[9] = {0};
    for (int i = 0; i < nseg; i++) r0[i + 1] = r0[i] + seg_rows[i];
    int total = 0;
    #pragma omp parallel num_threads(omp_get_max_threads() < 16 ? omp_get_max_threads() : 16)
    {
        int k = omp_get_thread_num(), nt = omp_get_num_threads(), n_k = 0;
        double lbl = -INFINITY, lo;
        for (int i = 0; i < nseg; i++) {
            const int64_t *Si = S + (long)i * seg_stride[i];
            long b = r0[i], n = seg_rows[i], k0 = k * n / nt, k1 = (k + 1) * n / nt;
            for (long j = k0; j < k1; j++) {
                double v = cert_au(Si, j, b + j, e, dmax, q1, M, s, rmax, h1, g, &lo);
                if (lo > lbl) lbl = lo;
                if (v >= lbl) { if (n_k < CERT_KEEP) { kr[k][n_k] = (int32_t)(b + j); kv[k][n_k] = v; } n_k++; }
            }
        }
        lbt[k] = lbl; nk[k] = n_k;
        #pragma omp barrier
        double lb = -INFINITY;
        for (int j = 0; j < nt; j++) if (lbt[j] > lb) lb = lbt[j];
        int full = n_k > CERT_KEEP;                                 /* list overflowed: recompute this slice */
        for (int i = 0; i < nseg; i++) cnt[i][k] = 0;
        if (!full) {
            for (int q = 0; q < n_k; q++)
                if (kv[k][q] >= lb) { int i = 0; while (kr[k][q] >= r0[i + 1]) i++; cnt[i][k]++; }
        } else
            for (int i = 0; i < nseg; i++) {
                const int64_t *Si = S + (long)i * seg_stride[i];
                long b = r0[i], n = seg_rows[i], k0 = k * n / nt, k1 = (k + 1) * n / nt;
                for (long j = k0; j < k1; j++) cnt[i][k] += cert_au(Si, j, b + j, e, dmax, q1, M, s, rmax, h1, g, &lo) >= lb;
            }
        #pragma omp barrier
        int tot = 0;
        for (int i = 0; i < nseg; i++)
            for (int j = 0; j < nt; j++) tot += cnt[i][j];
        if (k == 0) total = tot;
        if (tot <= maxc) {
            int off[8];
            for (int i = 0; i < nseg; i++) {
                off[i] = 0;
                for (int i2 = 0; i2 < nseg; i2++)
                    for (int j = 0; j < nt; j++) if (i2 < i || (i2 == i && j < k)) off[i] += cnt[i2][j];
            }
            if (!full) {
                for (int q = 0; q < n_k; q++)
                    if (kv[k][q] >= lb) { int i = 0; while (kr[k][q] >= r0[i + 1]) i++; cand[off[i]++] = kr[k][q]; }
            } else
                for (int i = 0; i < nseg; i++) {
                    const int64_t *Si = S + (long)i * seg_stride[i];
                    long b = r0[i], n = seg_rows[i], k0 = k * n / nt, k1 = (k + 1) * n / nt;
                    for (long j = k0; j < k1; j++)
                        if (cert_au(Si, j, b + j, e, dmax, q1, M, s, rmax, h1, g, &lo) >= lb) cand[off[i]++] = (int32_t)(b + j);
                }
        }
    }
    return total <= maxc ? total : -1;
}
/* The same int8 x int16 sums on the ARM alone (NEON + OpenMP), for comparison: S[r] = sum_k q[r][k] * x[k].
   int32 lanes are safe for K <= 2560 * 3 (each lane adds K/16 products of at most 128 * 32768). */
void head_arm(const int8_t *q, const int16_t *x, int64_t *S, long V, int K) {
    #pragma omp parallel for schedule(static)
    for (long r = 0; r < V; r++) {
        const int8_t *w = q + r * K;
        int32x4_t a0 = vdupq_n_s32(0), a1 = a0, a2 = a0, a3 = a0;
        for (int k = 0; k < K; k += 16) {
            int8x16_t b = vld1q_s8(w + k);
            int16x8_t lo = vmovl_s8(vget_low_s8(b)), hi = vmovl_high_s8(b);
            int16x8_t x0 = vld1q_s16(x + k), x1 = vld1q_s16(x + k + 8);
            a0 = vmlal_s16(a0, vget_low_s16(lo), vget_low_s16(x0));
            a1 = vmlal_high_s16(a1, lo, x0);
            a2 = vmlal_s16(a2, vget_low_s16(hi), vget_low_s16(x1));
            a3 = vmlal_high_s16(a3, hi, x1);
        }
        S[r] = vaddlvq_s32(a0) + vaddlvq_s32(a1) + vaddlvq_s32(a2) + vaddlvq_s32(a3);
    }
}
/* run_job() with part of the output layer on the ARM (Falcon 7B, 20 Nov 2026: the DMA (CMA) area cannot hold every
   int8 row): the head engines are started exactly as in run_job(), the ARM computes S for its Va rows (qa, row-major,
   K int8 each) with head_arm() while they run, then the engines are waited for and read out as in run_job().
   *arm_ns gets the ARM part's time. Returns nanoseconds for the whole call, or -1 if an engine never finishes. */
long run_job_arm(volatile uint32_t **regs, int n, const uint32_t *cfg, int ncfg, void *xdst, const void *xsrc,
                 size_t xlen, void *ysrc, void *ydst, size_t ylen, uint32_t *st,
                 const int8_t *qa, const int16_t *xa, int64_t *Sa, long Va, int K, long *arm_ns) {
    struct timespec t0, t1, a0, a1;
    clock_gettime(CLOCK_MONOTONIC, &t0);
    memset(ysrc, 0x5A, ylen);
    flush(ysrc, ylen);
    for (int e = 0; e < n; e++)
        for (int i = 0; i < ncfg; i++) regs[e][cfg[2 * (e * ncfg + i)] / 4] = cfg[2 * (e * ncfg + i) + 1];
    memcpy(xdst, xsrc, xlen);
    flush(xdst, xlen);
    regs[0][1] = 2;
    clock_gettime(CLOCK_MONOTONIC, &a0);
    if (Va > 0) head_arm(qa, xa, Sa, Va, K);
    clock_gettime(CLOCK_MONOTONIC, &a1);
    *arm_ns = (a1.tv_sec - a0.tv_sec) * 1000000000L + (a1.tv_nsec - a0.tv_nsec);
    for (int e = 0; e < n; e++) {
        long k = 0;
        while (!(regs[e][2] & 2)) if (++k > 200000000L) return -1;
    }
    for (int e = 0; e < n; e++) {
        st[5 * e] = regs[e][0x08 / 4]; st[5 * e + 1] = regs[e][0x20 / 4]; st[5 * e + 2] = regs[e][0x50 / 4];
        st[5 * e + 3] = regs[e][0x34 / 4]; st[5 * e + 4] = regs[e][0x38 / 4];
    }
    flush(ysrc, ylen);
    memcpy(ydst, ysrc, ylen);
    clock_gettime(CLOCK_MONOTONIC, &t1);
    return (t1.tv_sec - t0.tv_sec) * 1000000000L + (t1.tv_nsec - t0.tv_nsec);
}
"""
HERE = os.path.dirname(os.path.abspath(__file__))
P_ = ctypes.c_void_p


def host_lib():
    so, src = os.path.join(HERE, "modelhost.so"), os.path.join(HERE, "modelhost.c")
    if not (os.path.exists(so) and os.path.exists(src) and open(src).read() == HOST_C):
        open(src, "w").write(HOST_C)
        subprocess.run(["gcc", "-O3", "-fopenmp", "-ffp-contract=off", "-shared", "-fPIC", "-o", so, src, "-lm"],
                       check=True)
    lib = ctypes.CDLL(so)
    lib.run_job.restype = ctypes.c_long
    lib.run_job.argtypes = [ctypes.POINTER(P_), ctypes.c_int, P_, ctypes.c_int, P_, P_, ctypes.c_size_t, P_, P_,
                            ctypes.c_size_t, P_]
    lib.step.restype = ctypes.c_int
    lib.step.argtypes = [P_, P_, ctypes.c_int, P_, P_, P_, P_]
    lib.step2.restype = ctypes.c_int
    lib.step2.argtypes = [P_, P_, P_, ctypes.c_int, P_, P_, P_, P_, P_]
    lib.logits.restype = None
    lib.logits.argtypes = [P_, P_, P_, ctypes.c_long, ctypes.c_int]
    lib.logits_rows.restype = None
    lib.logits_rows.argtypes = [P_, P_, P_, ctypes.c_int, P_, ctypes.c_int]
    lib.head_cert.restype = ctypes.c_int
    lib.head_cert.argtypes = [P_, ctypes.c_int, P_, P_, P_, P_, P_, P_] + [ctypes.c_double] * 4 + [P_, ctypes.c_int]
    lib.head_arm.restype = None
    lib.head_arm.argtypes = [P_, P_, P_, ctypes.c_long, ctypes.c_int]
    lib.run_job_arm.restype = ctypes.c_long
    lib.run_job_arm.argtypes = lib.run_job.argtypes + [P_, P_, P_, ctypes.c_long, ctypes.c_int, P_]
    return lib


def sha256_file(path, chunk=1 << 24):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                return h.hexdigest()
            h.update(b)


class Runs:
    """All 120 runs (30 layers x qkv, o, gate_up, down) placed in DMA memory, run from C. eng5 (milestone 8): the
    tern_eng5 engines, weights from eng_w5.bin (5 trits per byte, meta["jobs5"]), up to 2 tokens per run."""

    def __init__(self, meta, regs, lib, mhz, eng5=False):
        self.regs, self.lib, self.mhz, self.n, self.eng5 = regs, lib, mhz, meta["engines"], eng5
        self.ptrs = (P_ * self.n)(*[ctypes.addressof(ctypes.c_char.from_buffer(r.mm)) for r in regs[:self.n]])
        jobs = meta["jobs5"] if eng5 else meta["jobs"]
        Kmax = max(j["K"] for j in jobs)
        self.xbuf = E.DmaBuffer(Kmax * (D.B5 if eng5 else 1))
        self.jobs, self.ybufs = {}, {}
        with open(os.path.join(HERE, "eng_w5.bin" if eng5 else "eng_w.bin"), "rb") as f:
            for j in jobs:
                f.seek(j["offset"])
                blob = f.read(j["region"] * self.n)
                wbuf = E.DmaBuffer(len(blob))
                wbuf.write(blob)
                ybytes = max(j["G"]) * D.nb5(D.B5) * 16 if eng5 else max(j["rows"]) * 4
                yreg = (ybytes + E.PAGE - 1) // E.PAGE * E.PAGE
                if (j["job"], yreg) not in self.ybufs:
                    self.ybufs[j["job"], yreg] = E.DmaBuffer(yreg * self.n)
                ybuf = self.ybufs[j["job"], yreg]
                cfg = []
                for e in range(self.n):
                    w, y = wbuf.phys + e * j["region"], ybuf.phys + e * yreg
                    xp = self.xbuf.phys
                    cfg += [0x0C, j["C"], 0x10, j["G"][e], 0x14, w & 0xFFFFFFFF, 0x18, w >> 32, 0x28, 16, 0x3C, 3,
                            0x40, xp & 0xFFFFFFFF, 0x44, xp >> 32, 0x48, y & 0xFFFFFFFF, 0x4C, y >> 32]
                    if eng5:
                        cfg += [0x5C, 1]                    # NTOK (job5 in C writes it again per run)
                self.jobs[j["l"], j["job"]] = dict(j, wbuf=wbuf, ybuf=ybuf, yreg=yreg, cfg=np.array(cfg, dtype=np.uint32),
                                                   ncfg=len(cfg) // (2 * self.n),
                                                   out=np.empty(self.n * yreg // 4, dtype="<i4"),
                                                   xb=np.zeros(j["C"] * D.L, dtype=np.int8))
        self.st = np.zeros(5 * self.n, dtype=np.uint32)
        self.reset_counters()

    def reset_counters(self):
        self.ns, self.ticks, self.nruns, self.hw_bad = 0, 0, 0, []

    def prod(self, l, job, xq):
        j = self.jobs[l, job]
        xb = j["xb"]
        xb[:len(xq)] = xq
        ns = self.lib.run_job(self.ptrs, self.n, j["cfg"].ctypes.data, j["ncfg"], self.xbuf.va, xb.ctypes.data,
                              xb.nbytes, j["ybuf"].va, j["out"].ctypes.data, self.n * j["yreg"], self.st.ctypes.data)
        if ns < 0:
            raise RuntimeError(f"layer {l} {job}: an engine did not finish")
        s = self.st.reshape(self.n, 5).astype(np.int64)
        if not ((s[:, 0] == 2).all() and (s[:, 2] == 0).all() and s[:, 1].sum() == j["nbytes"] // 16):
            self.hw_bad.append((l, job, s[:, :3].tolist()))
        st0 = s[0, 3]
        start = (s[:, 3] - st0 + (1 << 31)) % (1 << 32) - (1 << 31)
        done = (s[:, 4] - st0 + (1 << 31)) % (1 << 32) - (1 << 31)
        self.ticks += int(done.max() - start.min())
        self.ns += ns
        self.nruns += 1
        yall = j["out"].reshape(self.n, -1)
        if self.eng5:
            return np.concatenate([D.y5_rows(yall[e, :j["G"][e] * D.nb5(1) * 4], j["G"][e], 1)[0, :j["rows"][e]]
                                   for e in range(self.n)]).astype(np.int64)
        return np.concatenate([yall[e, :j["rows"][e]] for e in range(self.n)]).astype(np.int64)


HEAD_BASE, HEAD_ID = 0x40000, 0x7E2E8001
ENG5_ID = 0x7E2E0005                    # milestone 8: tern_eng5 (5 trits per byte, 2 tokens per pass)


class Head:
    """Milestone 6: the output layer on the 4 head engines (int8 rows in DMA memory) + the certificate + an exact
    float32 rescore of the candidate rows (engine/lm_head.py has the maths and the proof)."""

    def __init__(self, meta, lib, Eb, mhz, ram_copy=True, fpga_rows=None):
        """ram_copy=False (Falcon 7B, 20 Nov 2026): the int8 rows are read from head_w.bin through a memory map instead
        of a 400 MB RAM copy (arm_int8() then reads them from the file); everything else unchanged.
        fpga_rows (Falcon 7B, 20 Nov 2026; the board's DMA area is too small for every row): rows per head engine; the
        engines take rows 0 .. sum(fpga_rows) - 1 in order, the ARM computes the remaining Va rows (a RAM copy) while
        the engines run (run_job_arm). The sums are the same exact integers either way. None = meta's split, no ARM."""
        import lm_head as LH
        self.LH, self.lib, self.Eb, self.mhz = LH, lib, Eb, mhz
        self.V, self.K = meta["vocab"], meta["hidden"]
        self.rows_meta = [int(r) for r in meta["head_rows"]]
        self.rows = self.rows_meta if fpga_rows is None else [int(r) for r in fpga_rows]
        self.n = len(self.rows)
        self.F = sum(self.rows)
        self.Va = self.V - self.F
        assert sum(self.rows_meta) == self.V and self.K % 16 == 0 and 0 <= self.Va and min(self.rows) > 0
        self.regs = [E.Regs(E.ENG + HEAD_BASE + k * E.STRIDE) for k in range(self.n)]
        for k, r in enumerate(self.regs):
            if r.rd(0x00) != HEAD_ID:
                sys.exit(f"head engine {k} not found (ID {r.rd(0x00):#x}): is the milestone 6 bitstream (ternary-eng4h) loaded?")
        self.ptrs = (P_ * self.n)(*[ctypes.addressof(ctypes.c_char.from_buffer(r.mm)) for r in self.regs])
        self.q = (np.fromfile if ram_copy else lambda f, dtype: np.memmap(f, dtype=dtype, mode="r"))(
            os.path.join(HERE, "head_w.bin"), dtype=np.int8).reshape(self.V, self.K)            # RAM copy (ARM int8)
        self.qa = np.ascontiguousarray(self.q[self.F:]) if self.Va else np.zeros((1, self.K), np.int8)   # ARM's rows
        self.wbufs, self.r0 = [], np.cumsum([0] + self.rows)
        for e in range(self.n):
            b = E.DmaBuffer(self.rows[e] * self.K)
            b.write(self.q[self.r0[e]:self.r0[e + 1]].tobytes())
            self.wbufs.append(b)
        self.xbuf = E.DmaBuffer(self.K * 2)
        self.yreg = ((max(self.rows) + 1) // 2 * 16 + E.PAGE - 1) // E.PAGE * E.PAGE
        self.ybuf = E.DmaBuffer(self.yreg * self.n)
        cfg = []
        for e in range(self.n):
            w, y, x = self.wbufs[e].phys, self.ybuf.phys + e * self.yreg, self.xbuf.phys
            cfg += [0x0C, self.K // 16, 0x10, self.rows[e], 0x14, w & 0xFFFFFFFF, 0x18, w >> 32, 0x28, 16,
                    0x40, x & 0xFFFFFFFF, 0x44, x >> 32, 0x48, y & 0xFFFFFFFF, 0x4C, y >> 32]
        self.cfg = np.array(cfg, dtype=np.uint32)
        self.ncfg = len(cfg) // (2 * self.n)
        self.out = np.empty(self.n * self.yreg // 8 + self.Va, dtype="<i8")      # engines' results, then the ARM's
        self.st = np.zeros(5 * self.n, dtype=np.uint32)
        Pn = np.load(os.path.join(HERE, "head.npz"))
        self.e, self.dmax, self.M = (np.ascontiguousarray(Pn[k], np.float64) for k in ("e", "dmax", "M"))
        self.q1 = np.ascontiguousarray(Pn["q1"].astype(np.float64))
        if [int(r) for r in Pn["rows"]] != self.rows_meta:
            sys.exit("head.npz row split differs from meta.json")
        # head_cert segment i starts at out + i * seg_stride[i]: the ARM's segment (index n) at n * yreg / 8
        self.nseg = self.n + (1 if self.Va else 0)
        self.seg_rows = np.array(self.rows + ([self.Va] if self.Va else []), np.int32)
        self.seg_stride = np.full(self.nseg, self.yreg // 8, np.int32)
        self.arm_ns = ctypes.c_long(0)
        self.cand = np.empty(4096, np.int32)
        self.Fr = np.empty(4096, np.float32)
        self.g = LH.gamma(self.K)

    def sums(self, xq):
        """Exact int64 sums from the 4 head engines (one start signal). Returns (S view per engine, host ns, engine
        ticks, hardware problems)."""
        xq = np.ascontiguousarray(xq, dtype="<i2")
        if self.Va:
            ns = self.lib.run_job_arm(self.ptrs, self.n, self.cfg.ctypes.data, self.ncfg, self.xbuf.va, xq.ctypes.data,
                                      xq.nbytes, self.ybuf.va, self.out.ctypes.data, self.n * self.yreg,
                                      self.st.ctypes.data, self.qa.ctypes.data, xq.ctypes.data,
                                      self.out.ctypes.data + self.n * self.yreg, self.Va, self.K,
                                      ctypes.byref(self.arm_ns))
        else:
            ns = self.lib.run_job(self.ptrs, self.n, self.cfg.ctypes.data, self.ncfg, self.xbuf.va, xq.ctypes.data,
                                  xq.nbytes, self.ybuf.va, self.out.ctypes.data, self.n * self.yreg, self.st.ctypes.data)
        if ns < 0:
            raise RuntimeError("a head engine did not finish")
        st = self.st.reshape(self.n, 5).astype(np.int64)
        bad = [] if ((st[:, 0] == 2).all() and (st[:, 2] == 0).all()
                     and (st[:, 1] == np.array(self.rows) * (self.K // 16)).all()) else st[:, :3].tolist()
        st0 = st[0, 3]
        start = (st[:, 3] - st0 + (1 << 31)) % (1 << 32) - (1 << 31)
        done = (st[:, 4] - st0 + (1 << 31)) % (1 << 32) - (1 << 31)
        return ns, int(done.max() - start.min()), bad, (done - start).tolist()

    def S(self):
        m = self.n * self.yreg // 8
        o = self.out[:m].reshape(self.n, -1)
        return np.concatenate([o[e, :self.rows[e]] for e in range(self.n)] + [self.out[m:m + self.Va]])

    def pick(self, h):
        """The token for final hidden state h: certified argmax. Returns (token, info)."""
        t0 = time.perf_counter()
        xq, s, rmax, h1 = self.LH.quant_x(h)
        t1 = time.perf_counter()
        ns, ticks, bad, eng_ticks = self.sums(xq)
        t2 = time.perf_counter()
        n = self.lib.head_cert(self.out.ctypes.data, self.nseg, self.seg_rows.ctypes.data, self.seg_stride.ctypes.data,
                               self.e.ctypes.data, self.dmax.ctypes.data, self.q1.ctypes.data, self.M.ctypes.data,
                               s, rmax, h1, self.g, self.cand.ctypes.data,
                               len(self.cand))
        if n < 1:
            raise RuntimeError(f"certificate: {n} candidates (more than {len(self.cand)}?)")
        t3 = time.perf_counter()
        hc = np.ascontiguousarray(h, dtype=np.float32)
        self.lib.logits_rows(self.Eb.ctypes.data, hc.ctypes.data, self.cand.ctypes.data, n, self.Fr.ctypes.data, self.K)
        tok = int(self.cand[int(np.argmax(self.Fr[:n]))])
        t4 = time.perf_counter()
        return tok, dict(quant_s=t1 - t0, head_host_s=ns * 1e-9, head_engine_s=ticks / self.mhz * 1e-6,
                         head_engine_each_us=[round(t / self.mhz, 1) for t in eng_ticks], cert_s=t3 - t2,
                         rescore_s=t4 - t3, head_total_s=t4 - t0, ncand=int(n), head_hw_bad=bad,
                         head_arm_s=self.arm_ns.value * 1e-9 if self.Va else 0.0,
                         _xq=xq, _scal=(s, rmax, h1), _cand=self.cand[:n].copy(), _S=self.S())

    def arm_int8(self, xq):
        S = np.empty(self.V, np.int64)
        xq = np.ascontiguousarray(xq, dtype="<i2")
        t0 = time.perf_counter()
        self.lib.head_arm(self.q.ctypes.data, xq.ctypes.data, S.ctypes.data, self.V, self.K)
        return S, time.perf_counter() - t0


class Ctx(ctypes.Structure):
    R = BN.NL * 4
    _fields_ = [("n", ctypes.c_int), ("maxlen", ctypes.c_int), ("regs", P_), ("xbuf", P_),
                ("cfg", P_ * R), ("ncfg", ctypes.c_int * R), ("ybuf", P_ * R), ("ylen", ctypes.c_long * R),
                ("ystride", ctypes.c_int * R), ("rows", (ctypes.c_int * 4) * R), ("beats", ctypes.c_long * R),
                ("in_ln", P_), ("attn_sub", P_), ("post_ln", P_), ("ffn_sub", P_), ("final_norm", P_), ("ws", P_),
                ("cosT", P_), ("sinT", P_), ("K", P_), ("V", P_), ("eng5", ctypes.c_int)]


class Stats(ctypes.Structure):
    _fields_ = [(k, ctypes.c_long) for k in ("ns", "ticks", "runs", "hw_bad", "first_bad", "glue_ns")]


class CStep:
    """The whole token in C (step() in HOST_C): same arithmetic as bitnet_np, products on the engines."""
    MATS = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]

    def __init__(self, runs, P):
        assert runs.n <= 4
        c, keep = Ctx(), []
        self.maxlen = P["cos"].shape[0]
        assert self.maxlen <= 4096, "step() keeps at most MAXT = 4096 attention scores per head"
        c.n, c.maxlen, c.regs, c.xbuf = runs.n, self.maxlen, ctypes.cast(runs.ptrs, P_), runs.xbuf.va
        for l in range(BN.NL):
            for k, (job, _) in enumerate(BN.JOBS):
                j, r = runs.jobs[l, job], 4 * l + k
                c.cfg[r], c.ncfg[r] = j["cfg"].ctypes.data, j["ncfg"]
                c.ybuf[r], c.ylen[r], c.ystride[r] = j["ybuf"].va, runs.n * j["yreg"], j["yreg"] // 4
                for e in range(runs.n):
                    c.rows[r][e] = j["rows"][e]
                c.beats[r] = j["nbytes"] // 16

        def arr(a):
            a = np.ascontiguousarray(a, dtype=np.float32)
            keep.append(a)
            return a.ctypes.data
        c.in_ln = arr([P[f"norm.{l}.input_layernorm"] for l in range(BN.NL)])
        c.attn_sub = arr([P[f"norm.{l}.self_attn.attn_sub_norm"] for l in range(BN.NL)])
        c.post_ln = arr([P[f"norm.{l}.post_attention_layernorm"] for l in range(BN.NL)])
        c.ffn_sub = arr([P[f"norm.{l}.mlp.ffn_sub_norm"] for l in range(BN.NL)])
        c.final_norm = arr(P["final_norm"])
        c.ws = arr([[P[f"ws.{l}.{m}"] for m in self.MATS] for l in range(BN.NL)])
        c.cosT, c.sinT = arr(P["cos"]), arr(P["sin"])
        self.K = np.zeros((BN.NL, BN.NKV, self.maxlen, BN.HD), np.float32)
        self.V = np.zeros_like(self.K)
        self.K.fill(0), self.V.fill(0)                                   # touch the pages now, not inside a token
        c.K, c.V = self.K.ctypes.data, self.V.ctypes.data
        c.eng5 = 1 if runs.eng5 else 0
        self.c, self.keep, self.runs = c, keep, runs

    def step(self, emb, t, rec):
        """One token at position t; records into rec (row t). Returns (final hidden, Stats)."""
        S = Stats()
        e = np.ascontiguousarray(emb, dtype=np.float32)
        h = np.empty(BN.H, np.float32)
        xp = (P_ * 4)(*[rec.x[job][rec.t].ctypes.data for job, _ in BN.JOBS])
        yp = (P_ * 4)(*[rec.y[job][rec.t].ctypes.data for job, _ in BN.JOBS])
        if t >= self.maxlen or self.runs.lib.step(ctypes.byref(self.c), e.ctypes.data, t, xp, yp, h.ctypes.data,
                                                  ctypes.byref(S)):
            raise RuntimeError("an engine did not finish (or sequence too long)")
        return h, S


    def step2(self, e0, e1, t, rec):
        """Two tokens at positions t, t+1 in one engine run per matrix (milestone 8); records into rows t, t+1."""
        S = Stats()
        e0, e1 = (np.ascontiguousarray(e, dtype=np.float32) for e in (e0, e1))
        h0, h1 = np.empty(BN.H, np.float32), np.empty(BN.H, np.float32)
        xp = (P_ * 8)(*[rec.x[job][rec.t + b].ctypes.data for b in range(2) for job, _ in BN.JOBS])
        yp = (P_ * 8)(*[rec.y[job][rec.t + b].ctypes.data for b in range(2) for job, _ in BN.JOBS])
        if t + 1 >= self.maxlen or self.runs.lib.step2(ctypes.byref(self.c), e0.ctypes.data, e1.ctypes.data, t, xp, yp,
                                                       h0.ctypes.data, h1.ctypes.data, ctypes.byref(S)):
            raise RuntimeError("an engine did not finish (or sequence too long, or not tern_eng5)")
        return h0, h1, S


class Recorder:
    def __init__(self, T, meta):
        self.x, self.y = {}, {}
        for job, _ in BN.JOBS:
            j = next(q for q in meta["jobs"] if q["job"] == job)
            self.x[job] = np.zeros((T, BN.NL, j["K"]), np.int8)
            self.y[job] = np.zeros((T, BN.NL, j["R"]), np.int32)
            self.x[job].fill(0)          # touch every page now (milestone 7): np.zeros pages are mapped on first
            self.y[job].fill(0)          # write, and those page faults cost ~6 ms per token inside the timed step
        self.t = 0

    def __call__(self, l, job, xq, y):
        self.x[job][self.t, l] = xq
        self.y[job][self.t, l] = y


def main():
    if os.geteuid() != 0:
        sys.exit("Run with sudo (it maps the engine's registers through /dev/mem and reads pagemap).")
    meta = json.load(open(os.path.join(HERE, "meta.json")))
    P = dict(np.load(os.path.join(HERE, "params.npz")))
    build = json.load(open(os.path.join(HERE, "build.json")))
    N = int(build.get("engines", 1))
    if N != meta["engines"]:
        sys.exit(f"weights packed for {meta['engines']} engines, bitstream has {N}")
    use5 = "--eng5" in sys.argv
    if use5 and not build.get("eng5"):
        sys.exit("--eng5 needs the milestone 8 package (ternary-eng5)")
    ident = ENG5_ID if use5 else E.IDENT
    regs = [E.Regs(E.ENG + k * E.STRIDE) for k in range(N)]
    for k, r in enumerate(regs):
        if r.rd(0x00) != ident:
            sys.exit(f"engine {k} not found (ID {r.rd(0x00):#x}): is the milestone 3 bitstream loaded? (sudo sh install.sh)")
    mhz = E.measure_mhz(regs[0])
    clock_ok = abs(mhz - build["mhz"]) <= 0.01 * build["mhz"]
    agree, why = E.ticks_agree(regs)
    print(f"BitNet b1.58 2B4T, all 30 layers, on {N} engines + the ARM; clock measured {mhz:.3f} MHz "
          f"(built for {build['mhz']}){'' if clock_ok else ' CLOCK WRONG'}; tick counters agree: {'yes' if agree else 'NO ' + str(why)}",
          flush=True)
    t0 = time.time()
    wname = "eng_w5.bin" if use5 else "eng_w.bin"
    sha_ok = (sha256_file(os.path.join(HERE, wname)) == meta["eng_w5_sha256" if use5 else "eng_w_sha256"]
              and sha256_file(os.path.join(HERE, "embed.bf16")) == meta["embed_sha256"])
    if not sha_ok:
        sys.exit(f"{wname} or embed.bf16 does not match meta.json (SHA-256)")
    lib = host_lib()
    runs = Runs(meta, regs, lib, mhz, eng5=use5)
    Eb = np.fromfile(os.path.join(HERE, "embed.bf16"), dtype="<u2").reshape(meta["vocab"], meta["hidden"])
    print(f"  {meta['eng_w5_bytes' if use5 else 'eng_w_bytes'] / 1e6:.0f} MB of packed ternary weights "
          f"({'5 trits per byte, tern_eng5: 2 tokens per pass' if use5 else '2 bits each'}) placed in DMA memory as {len(runs.jobs)} runs; "
          f"embedding/output layer {Eb.nbytes / 1e6:.0f} MB in RAM; SHA-256 of both files checked ({time.time() - t0:.0f} s)",
          flush=True)

    def emb(tok):
        return (Eb[tok].astype(np.uint32) << 16).view(np.float32)

    def lm_head(h):
        out = np.empty(meta["vocab"], np.float32)
        hc = np.ascontiguousarray(h, dtype=np.float32)
        lib.logits(Eb.ctypes.data, hc.ctypes.data, out.ctypes.data, meta["vocab"], meta["hidden"])
        return out

    ids = [int(i) for i in P.pop("ids")]
    ngen = int(P.pop("ngen"))
    stop = [int(s) for s in P.pop("stop")]
    Tmax = len(ids) + ngen - 1
    rec = Recorder(Tmax, meta)
    use_c = "--py" not in sys.argv
    model = BN.BitNet(P, runs.prod, rec)
    cstep = CStep(runs, P) if use_c else None
    print(f"  the ARM's part of each token runs in {'C (step() in modelhost.c)' if use_c else 'Python (bitnet_np.py)'}",
          flush=True)

    def token(t, tok, r):
        """One token at position t into recorder r (row r.t). Returns (h, info)."""
        ta = time.perf_counter()
        if use_c:
            h, S = cstep.step(emb(tok), t, r)
            tb = time.perf_counter()
            bad = [] if not S.hw_bad else [(S.first_bad // 4, BN.JOBS[S.first_bad % 4][0], S.hw_bad)]
            return h, dict(step_s=tb - ta, host_c_s=S.ns * 1e-9, engine_s=S.ticks / mhz * 1e-6, glue_s=S.glue_ns * 1e-9,
                           runs=S.runs, hw_bad=bad)
        runs.reset_counters()
        model.rec, model.t = r, t
        h = model.step(emb(tok))
        tb = time.perf_counter()
        return h, dict(step_s=tb - ta, host_c_s=runs.ns * 1e-9, engine_s=runs.ticks / mhz * 1e-6,
                       glue_s=tb - ta - runs.ns * 1e-9, runs=runs.nruns, hw_bad=runs.hw_bad[:3])

    use_head = "--head" in sys.argv
    head = None
    if use_head:
        t0 = time.time()
        if sha256_file(os.path.join(HERE, "head_w.bin")) != meta["head_w_sha256"] or \
                sha256_file(os.path.join(HERE, "head.npz")) != meta["head_npz_sha256"]:
            sys.exit("head_w.bin or head.npz does not match meta.json (SHA-256)")
        head = Head(meta, lib, Eb, mhz)
        print(f"  output layer on {head.n} head engines: {head.V * head.K / 1e6:.0f} MB of int8 rows placed in DMA memory "
              f"(rows per engine {head.rows}; SHA-256 checked; {time.time() - t0:.0f} s); certified argmax + exact rescore",
              flush=True)
        head.arm_int8(np.zeros(head.K, np.int16))                         # warm-up; not timed
    lm_head(np.zeros(meta["hidden"], np.float32))                        # warm-up (pages, threads); not timed
    feed, gen, lgs, hs, per = list(ids), [], [], [], []
    hrec = []                                                            # head records per generated token
    batch = use5 and use_c and "--nobatch" not in sys.argv

    def after(i, h, info):
        """Everything after the layers for position i: output layer (from the last prompt token on), records, print.
        Returns True when generation is over."""
        tb = time.perf_counter()
        nxt = None
        hs.append(h)
        rr = dict(pos=i, token=feed[i], **info)
        if i >= len(ids) - 1 and use_head:
            nxt, hi = head.pick(h)                                       # the timed path: FPGA + certificate
            tc = time.perf_counter()
            lg = lm_head(h)                                              # checks, not timed in the token time:
            td = time.perf_counter()                                     # the full bf16 output layer on the ARM
            S_arm, arm_s = head.arm_int8(hi["_xq"])                      # and the same int8 sums on the ARM alone
            full = int(np.argmax(lg))
            hrec.append(dict(xq=hi["_xq"], scal=hi["_scal"], cand=hi["_cand"], S=hi["_S"],
                             arm_same=bool(np.array_equal(S_arm, hi["_S"]))))
            gen.append(nxt)
            lgs.append(lg)
            rr.update({k: v for k, v in hi.items() if not k.startswith("_")})
            rr.update(lm_head_s=tc - tb, next=nxt, full_argmax=full, same_as_full=full == nxt,
                      arm_bf16_s=td - tc, arm_int8_s=arm_s, arm_int8_same=hrec[-1]["arm_same"])
            if rr["head_hw_bad"]:
                rr["hw_bad"] = list(rr["hw_bad"]) + [("head", rr["head_hw_bad"])]
        elif i >= len(ids) - 1:
            lg = lm_head(h)
            tc = time.perf_counter()
            nxt = int(np.argmax(lg))
            gen.append(nxt)
            lgs.append(lg)
            rr.update(lm_head_s=tc - tb, next=nxt)
        per.append(rr)
        print(f"  pos {i:2d} token {feed[i]:6d}: {1e3 * rr['step_s']:6.1f} ms (engines {1e3 * rr['engine_s']:5.1f}, host C "
              f"{1e3 * rr['host_c_s']:5.1f}, rest of the layers {1e3 * rr['glue_s']:5.1f})" + (f" + output layer {1e3 * rr['lm_head_s']:5.1f} ms -> {nxt}"
                                                                    if 'next' in rr else "")
              + (f" [head engines {1e3 * rr['head_engine_s']:.1f} ms, {rr['ncand']} candidates; full bf16 argmax "
                 f"{'same' if rr['same_as_full'] else 'DIFFERENT'}; ARM bf16 {1e3 * rr['arm_bf16_s']:.0f} ms, ARM int8 "
                 f"{1e3 * rr['arm_int8_s']:.0f} ms {'same sums' if rr['arm_int8_same'] else 'SUMS DIFFER'}]" if 'ncand' in rr else "")
              + (" [2 tokens per pass: half the pair's time]" if rr.get("batched") else "")
              + (" HW ERROR" if rr["hw_bad"] else ""),
              flush=True)
        if "next" in rr:
            if nxt in stop or len(gen) == ngen:
                return True
            feed.append(nxt)
        return False

    i = 0
    while True:
        rec.t = i
        if batch and i + 1 < len(ids):                                   # two prompt tokens in one pass (milestone 8)
            ta = time.perf_counter()
            h0, h1, S = cstep.step2(emb(feed[i]), emb(feed[i + 1]), i, rec)
            tb = time.perf_counter()
            bad = [] if not S.hw_bad else [(S.first_bad // 4, BN.JOBS[S.first_bad % 4][0], S.hw_bad)]
            info = dict(step_s=(tb - ta) / 2, host_c_s=S.ns * 0.5e-9, engine_s=S.ticks / mhz * 0.5e-6,
                        glue_s=S.glue_ns * 0.5e-9, runs=S.runs, hw_bad=bad, batched=2)
            after(i, h0, info)                                           # i < len(ids) - 1: no output layer
            i += 1
            if after(i, h1, info):
                break
            i += 1
            continue
        h, info = token(i, feed[i], rec)
        if after(i, h, info):
            break
        i += 1
    T = i + 1
    hw_ok = all(not r["hw_bad"] for r in per)

    # planted weight: layer 17 down_proj, engine 2, local row 100, the last input lane that is not zero for token 0
    pl_l, pl_job, pl_e, lrow = 17, "down", 2, 100
    j = runs.jobs[pl_l, pl_job]
    x0 = rec.x[pl_job][0, pl_l]
    lane = int(np.nonzero(x0)[0][-1])
    G = j["G"][pl_e]
    c, kk = lane // D.L, lane % D.L
    if use5:                                            # byte k of beat c*G + g packs rows g*5 + m as digit m (base 3)
        beat, mdig = c * G + lrow // D.M5, lrow % D.M5
        off = pl_e * j["region"] + beat * 16 + kk
        b0 = j["wbuf"].mm[off]
        code = (b0 // 3 ** mdig) % 3
    else:
        beat, slot = c * G + lrow // D.M, (lrow % D.M) * D.L + kk
        off = pl_e * j["region"] + beat * 16 + (2 * slot) // 8
        sh = (2 * slot) % 8
        b0 = j["wbuf"].mm[off]
        code = (b0 >> sh) & 3
    wold = {0: 0, 1: 1, 2: -1}[code]
    wnew = 1 if wold != 1 else -1
    row = sum(j["rows"][:pl_e]) + lrow
    planted = dict(layer=pl_l, job=pl_job, engine=pl_e, row=row, lane=lane, w_old=wold, w_new=wnew,
                   delta_expected=(wnew - wold) * int(x0[lane]))
    prec, rrec = Recorder(1, meta), Recorder(1, meta)
    if use5:
        j["wbuf"].write(bytes([b0 + ((1 if wnew == 1 else 2) - code) * 3 ** mdig]), off)
    else:
        j["wbuf"].write(bytes([(b0 & ~(3 << sh)) | ((1 if wnew == 1 else 2) << sh)]), off)
    _, i1 = token(0, ids[0], prec)
    j["wbuf"].write(bytes([b0]), off)                                   # restore
    _, i2 = token(0, ids[0], rrec)
    hw_ok &= not i1["hw_bad"] and not i2["hw_bad"]
    # the board's own quick look (the PC audit is the real check): before layer 17's down_proj everything is equal;
    # there, exactly the planted row moves by exactly the expected amount; the restored run equals the main run
    dy = prec.y[pl_job][0, pl_l].astype(np.int64) - rec.y[pl_job][0, pl_l]
    same_x = np.array_equal(prec.x[pl_job][0, pl_l], x0)
    self_pl = same_x and np.nonzero(dy)[0].tolist() == [row] and int(dy[row]) == planted["delta_expected"]
    self_rs = all(np.array_equal(rrec.x[jb][0], rec.x[jb][0]) and np.array_equal(rrec.y[jb][0], rec.y[jb][0])
                  for jb, _ in BN.JOBS)
    print(f"  planted: layer {pl_l} down_proj weight [{row}][{lane}] {wold} -> {wnew} on engine {pl_e}, first token again: "
          + ("only that row moved, by exactly " + str(planted["delta_expected"]) if self_pl else "NOT as expected")
          + f"; restored: {'identical to the main run' if self_rs else 'DIFFERENT'}", flush=True)

    head_ok, head_pl = True, None
    if use_head:
        head_ok = all(r["same_as_full"] and r["arm_int8_same"] and not r["head_hw_bad"] for r in per if "ncand" in r)
        # planted: one int8 weight of engine 3's slice (local row 1000, the last lane with a non-zero activation) changed
        # in DMA memory, the head run again on the first generated position's activations, restored, run again
        xq0 = hrec[0]["xq"]
        lane = int(np.nonzero(xq0)[0][-1])
        pe, lrow = head.n - 1, 1000
        off = lrow * head.K + lane
        qold = int(head.q[head.r0[pe] + lrow, lane])
        qnew = qold + 50 if qold < 0 else qold - 50
        head.wbufs[pe].write(np.int8(qnew).tobytes(), off)
        head.sums(xq0); S_pl = head.S()
        head.wbufs[pe].write(np.int8(qold).tobytes(), off)
        head.sums(xq0); S_rs = head.S()
        prow = int(head.r0[pe] + lrow)
        d = S_pl - hrec[0]["S"]
        head_pl = dict(engine=pe, row=prow, lane=lane, q_old=qold, q_new=qnew, delta_expected=(qnew - qold) * int(xq0[lane]))
        pl_ok = np.nonzero(d)[0].tolist() == [prow] and int(d[prow]) == head_pl["delta_expected"]
        rs_ok = bool(np.array_equal(S_rs, hrec[0]["S"]))
        head_pl.update(board_sees_only_that_row=pl_ok, restored_identical=rs_ok)
        print(f"  planted (output layer): int8 weight [{prow}][{lane}] {qold} -> {qnew} on head engine {pe}: "
              + (f"only that row moved, by exactly {head_pl['delta_expected']}" if pl_ok else "NOT as expected")
              + f"; restored: {'identical' if rs_ok else 'DIFFERENT'}", flush=True)
        head_ok &= pl_ok and rs_ok
    gen_steps = [r for r in per if "next" in r and r["pos"] >= len(ids)]
    pre = [r for r in per if r["pos"] < len(ids)]
    res = dict(date=time.strftime("%Y-%m-%d %H:%M"), milestone=8 if use5 else 6 if use_head else 5,
               eng5=use5, prompt_batch=2 if batch else 1, weight_bytes=meta["eng_w5_bytes" if use5 else "eng_w_bytes"],
               output_layer="head engines + certificate" if use_head else "ARM bf16", head_planted=head_pl, arm_part="C" if use_c else "Python", engines=N, clock_mhz=round(mhz, 3), clock_ok=clock_ok,
               ticks_agree=agree, hw_ok=hw_ok, files_sha_ok=sha_ok, prompt_tokens=len(ids), generated=gen, per_token=per,
               planted=planted, board_self_check=dict(planted=self_pl, restored=self_rs),
               temps_c=E.temps(), loadavg_1min=float(open("/proc/loadavg").read().split()[0]))
    for name, sel in (("prompt", pre), ("generation", gen_steps)):
        if sel:
            res[name] = {k: round(float(np.median([r[k] for r in sel])) * 1e3, 2)
                         for k in ("step_s", "engine_s", "host_c_s", "glue_s")}
    if gen_steps:
        res["generation"]["lm_head_ms"] = round(float(np.median([r["lm_head_s"] for r in gen_steps])) * 1e3, 1)
        tot = [r["step_s"] + r["lm_head_s"] for r in gen_steps]
        res["generation"]["ms_per_token"] = round(float(np.median(tot)) * 1e3, 1)
        res["generation"]["tokens_per_s"] = round(1 / float(np.median(tot)), 2)
        if use_head:
            for k in ("quant_s", "head_host_s", "head_engine_s", "cert_s", "rescore_s", "arm_bf16_s", "arm_int8_s"):
                res["generation"][k.replace("_s", "_ms")] = round(float(np.median([r[k] for r in gen_steps])) * 1e3, 2)
            nc = [r["ncand"] for r in per if "ncand" in r]
            res["generation"]["candidates"] = dict(median=int(np.median(nc)), max=max(nc), all=nc)
    out = dict(ids=np.array(ids), gen=np.array(gen), logits=np.stack(lgs), hfinal=np.stack(hs),
               planted=json.dumps(planted))
    if use_head:
        out["head_xq"] = np.stack([r["xq"] for r in hrec])
        out["head_scal"] = np.array([r["scal"] for r in hrec], np.float64)
        out["head_S"] = np.stack([r["S"] for r in hrec])
        mc = max(len(r["cand"]) for r in hrec)
        out["head_cand"] = np.array([np.pad(r["cand"], (0, mc - len(r["cand"])), constant_values=-1) for r in hrec])
        out["head_pl_S"], out["head_rs_S"] = S_pl, S_rs
        out["head_planted"] = json.dumps(head_pl)
    for jb, _ in BN.JOBS:
        out[f"x_{jb}"], out[f"y_{jb}"] = rec.x[jb][:T], rec.y[jb][:T]
        out[f"px_{jb}"], out[f"py_{jb}"] = prec.x[jb], prec.y[jb]
        out[f"rx_{jb}"], out[f"ry_{jb}"] = rrec.x[jb], rrec.y[jb]
    np.savez(os.path.join(HERE, "board_out.npz"), **out)
    json.dump(res, open(os.path.join(HERE, "model_result.json"), "w"), indent=1)
    g = res.get("generation", {})
    print(f"RESULT: prompt {len(ids)} tokens, {len(gen)} generated: {gen}")
    print(f"  per prompt token: {res['prompt']['step_s']} ms (engines {res['prompt']['engine_s']}, host C {res['prompt']['host_c_s']}); "
          f"per generated token: {g.get('ms_per_token')} ms = layers {g.get('step_s')} (engines {g.get('engine_s')}, host C "
          f"{g.get('host_c_s')}, rest {g.get('glue_s')}) + output layer {g.get('lm_head_ms')} -> {g.get('tokens_per_s')} tokens/s")
    if use_head:
        print(f"  output layer: head engines {g.get('head_engine_ms')} ms (host {g.get('head_host_ms')}), quantise "
              f"{g.get('quant_ms')}, certificate {g.get('cert_ms')}, rescore {g.get('rescore_ms')}; candidates "
              f"{g['candidates']['median']} median, {g['candidates']['max']} max; for comparison on the ARM alone: bf16 "
              f"{g.get('arm_bf16_ms')} ms, int8 {g.get('arm_int8_ms')} ms; tokens == full bf16 argmax and ARM sums == "
              f"FPGA sums: {'yes' if head_ok else 'NO'}")
    ok = hw_ok and clock_ok and agree and self_pl and self_rs and head_ok
    print("MODEL BOARD RUN: " + ("DONE, hardware checks ok (the PC audit decides)" if ok else "FAIL"))
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
