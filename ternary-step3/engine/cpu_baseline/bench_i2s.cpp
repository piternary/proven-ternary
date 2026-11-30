// Fair CPU baseline for the ternary engine: bitnet.cpp's own 2-bit kernel (I2_S, W2A8) on this CPU.
//
//   g++ -O3 -march=native -fopenmp -Istubs -Ibitnet-src/include bench_i2s.cpp bitnet-src/src/ggml-bitnet-mad.cpp
//   ./bench_i2s DIR REPS          (DIR holds w.i8, x.i8, y.i32 and shape.txt, written by run_cpu_baseline.py)
//
// The kernel file is compiled unchanged; only llama.cpp's headers are replaced by stubs/. Weights are packed
// by bitnet.cpp's quantize_i2_s (codes w+1 = 0/1/2), so the kernel returns sum((w+1)*x); llama.cpp subtracts
// sum(x) afterwards, and so do we. Every row of every token is compared with the exact integer result y.
// Written 18 Nov 2026.
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cstdint>
#include <vector>
#include <algorithm>
#include <time.h>
#include <omp.h>
#include "ggml-bitnet.h"

static double now() { timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + 1e-9 * t.tv_nsec; }

template <class T> static std::vector<T> load(const char * dir, const char * name, size_t n) {
    char p[4096]; snprintf(p, sizeof p, "%s/%s", dir, name);
    FILE * f = fopen(p, "rb"); if (!f) { perror(p); exit(2); }
    std::vector<T> v(n);
    if (fread(v.data(), sizeof(T), n, f) != n) { fprintf(stderr, "%s: short file\n", p); exit(2); }
    fclose(f); return v;
}

int main(int argc, char ** argv) {
    if (argc < 3) { fprintf(stderr, "usage: bench_i2s DIR REPS\n"); return 2; }
    const char * dir = argv[1]; int reps = atoi(argv[2]);
    int R, K, T; { char p[4096]; snprintf(p, sizeof p, "%s/shape.txt", dir); FILE * f = fopen(p, "r");
        if (!f || fscanf(f, "%d %d %d", &R, &K, &T) != 3) { fprintf(stderr, "bad shape.txt\n"); return 2; } fclose(f); }
    auto w = load<int8_t>(dir, "w.i8", (size_t)R * K);
    auto x = load<int8_t>(dir, "x.i8", (size_t)T * K);
    auto y = load<int32_t>(dir, "y.i32", (size_t)T * R);

    std::vector<float> wf((size_t)R * K);
    for (size_t i = 0; i < wf.size(); i++) wf[i] = w[i];
    size_t rowb = K / 4;                                     // bytes per packed row
    uint8_t * packed = (uint8_t *)aligned_alloc(64, ((size_t)R * rowb + 64 + 63) / 64 * 64);
    quantize_i2_s(wf.data(), packed, R, K, nullptr);         // bitnet.cpp's own packing (whole tensor)
    int8_t * xs = (int8_t *)aligned_alloc(64, (size_t)T * K);
    memcpy(xs, x.data(), (size_t)T * K);
    std::vector<int> sumx(T, 0);
    for (int t = 0; t < T; t++) for (int k = 0; k < K; k++) sumx[t] += x[(size_t)t * K + k];
    std::vector<float> s(R);

    // A: one kernel call per row (nrc = 1), rows split over threads
    auto gemv_rows = [&](int t, int nth) {
        const int8_t * xt = xs + (size_t)t * K;
        #pragma omp parallel for num_threads(nth) schedule(static)
        for (int r = 0; r < R; r++) ggml_vec_dot_i2_i8_s(K, &s[r], 0, packed + (size_t)r * rowb, K, xt, 0, 1);
    };
    // B: one kernel call per thread over its block of rows (the 1x1 kernel's own row loop, nrc = rows)
    auto gemv_block = [&](int t, int nth) {
        const int8_t * xt = xs + (size_t)t * K;
        #pragma omp parallel num_threads(nth)
        {
            int id = omp_get_thread_num(), n = omp_get_num_threads();
            int r0 = (int)((long)R * id / n), r1 = (int)((long)R * (id + 1) / n);
            ggml_vec_dot_i2_i8_s_1x1(K, &s[r0], 1, packed + (size_t)r0 * rowb, K, xt, 0, r1 - r0);
        }
    };
    auto exact = [&](int t, int * bad) {
        int nb = 0;
        for (int r = 0; r < R; r++) if ((long)s[r] - sumx[t] != y[(size_t)t * R + r]) { if (nb < 5) bad[nb] = r; nb++; }
        return nb;
    };

    int maxth = omp_get_max_threads();
    printf("{\"R\":%d,\"K\":%d,\"tokens\":%d,\"reps\":%d,\"cores\":%d,\"runs\":[", R, K, T, reps, maxth);
    const char * names[2] = {"per_row_call", "block_call"};
    int nths[2] = {1, maxth};
    bool first = true;
    for (int v = 0; v < 2; v++) for (int ti = 0; ti < 2; ti++) {
        int nth = nths[ti];
        int wrong_rows = 0, bad[5] = {-1, -1, -1, -1, -1};
        for (int t = 0; t < T; t++) {                          // correctness: every row of every token
            v ? gemv_block(t, nth) : gemv_rows(t, nth);
            int nb = exact(t, bad); wrong_rows += nb;
        }
        std::vector<double> us;
        for (int i = 0; i < reps; i++) for (int t = 0; t < T; t++) {
            double t0 = now(); v ? gemv_block(t, nth) : gemv_rows(t, nth); us.push_back((now() - t0) * 1e6);
        }
        std::sort(us.begin(), us.end());
        printf("%s{\"variant\":\"%s\",\"threads\":%d,\"wrong_rows\":%d,\"first_bad\":[%d,%d,%d,%d,%d],"
               "\"min_us\":%.1f,\"median_us\":%.1f}", first ? "" : ",", names[v], nth, wrong_rows,
               bad[0], bad[1], bad[2], bad[3], bad[4], us.front(), us[us.size() / 2]);
        first = false;
        fflush(stdout);
    }
    printf("]");
    // planted: change one packed weight code of row 150, at a lane whose activation is not 0 (else the change could
    // not show: down_proj's inputs are often 0 after ReLU^2). bitnet.cpp's I2_S layout (quantize_i2_s): in each block
    // of QK lanes, byte blk*QK/4 + pos holds lane blk*QK + pos in its top 2 bits (pos < QK/4). Exactly row 150 must
    // then be wrong, by exactly (new code - old code) * x[lane]; and exact again after restoring the byte.
    {
#if defined(__AVX__) || defined(__AVX2__) || defined(__AVX512F__) || defined(__SSSE3__)
        const int QK = 128;
#else
        const int QK = 64;
#endif
        int t = 1, row = 150, bad[5] = {-1, -1, -1, -1, -1}, lane = -1, byte = 0;
        for (int blk = 0; blk < K / QK && lane < 0; blk++)
            for (int pos = 0; pos < QK / 4; pos++)
                if (x[(size_t)t * K + blk * QK + pos] != 0) { lane = blk * QK + pos; byte = blk * (QK / 4) + pos; break; }
        if (lane < 0) { lane = 0; byte = 0; }
        uint8_t * b = packed + (size_t)row * rowb + byte, old = *b;
        uint8_t code = old >> 6, nc = code == 2 ? 0 : 2;          // +1 <-> -1 or 0 -> +1 (codes w+1)
        *b = (uint8_t)((old & 0x3f) | (nc << 6));
        gemv_rows(t, 1);
        int nb = exact(t, bad);
        long got = (long)s[row] - sumx[t] - y[(size_t)t * R + row];
        long want = ((long)nc - (long)code) * x[(size_t)t * K + lane];
        *b = old;
        gemv_rows(t, 1);
        int nb2 = exact(t, bad + 1);
        printf(",\"planted\":{\"row\":%d,\"lane\":%d,\"wrong_rows\":%d,\"which\":%d,\"after_restore\":%d,"
               "\"delta\":%ld,\"delta_expected\":%ld}", row, lane, nb, bad[0], nb2, got, want);
    }
    printf("}\n");
    return 0;
}
