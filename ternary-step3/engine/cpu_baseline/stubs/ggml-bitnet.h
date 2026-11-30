// Stub: replaces bitnet.cpp's include/ggml-bitnet.h so src/ggml-bitnet-mad.cpp compiles without llama.cpp.
#pragma once
#include <stddef.h>
#include <stdint.h>
#ifdef __ARM_NEON
#include <arm_neon.h>
#endif
enum ggml_type { GGML_TYPE_I2_S = 36 };
static inline size_t ggml_row_size(enum ggml_type, int64_t n) { return (size_t)n; }  // only feeds the return value
size_t quantize_i2_s(const float * src, void * dst, int64_t nrow, int64_t n_per_row, const float * quant_weights);
void ggml_vec_dot_i2_i8_s(int n, float * s, size_t bs, const void * vx, size_t bx, const void * vy, size_t by, int nrc);
void ggml_vec_dot_i2_i8_s_1x1(int n, float * s, size_t bs, const void * vx, size_t bx, const void * vy, size_t by, int nrc);
