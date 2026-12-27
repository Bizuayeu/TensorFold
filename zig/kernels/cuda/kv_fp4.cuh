// 4-bit latent cache rows, TFP6 5.4's KV4 and KV8 values; the design is MiaAI-Lab's GLM-5.3 recipe's (Apache-2.0).
#pragma once
#include <math.h>
#include <stdint.h>
#include <string.h>
#if defined(__CUDACC__)
#include <cuda_bf16.h>
#endif

#if defined(__CUDACC__)
#define TF_KV4_FN __device__ __forceinline__
#else
#define TF_KV4_FN static inline
#endif

namespace tf_kv_fp4 {

// A row's bytes: 32 blocks of 16 e2m1 codes, a block's e4m3 scale each, 64 e4m3 rotary codes, two fp32 row scales.
constexpr int LATENT = 512, ROPE = 64, BLOCK = 16, LAT_BLOCKS = LATENT / BLOCK, BLOCKS = LAT_BLOCKS + ROPE / BLOCK;
constexpr int AT_SCALE = LATENT / 2, AT_ROPE = AT_SCALE + LAT_BLOCKS, AT_ROW = AT_ROPE + ROPE, ROW = AT_ROW + 8;
static_assert(ROW == 360 && ROW % 8 == 0 && AT_ROPE % 8 == 0, "codes load eight bytes at a time");
// An index key's bytes: 128 e4m3 codes, then its fp32 scale.
constexpr int KEY = 128, KEY_ROW = KEY + 4;

TF_KV4_FN uint32_t bits(float v) { uint32_t u; memcpy(&u, &v, 4); return u; }
TF_KV4_FN float real(uint32_t u) { float v; memcpy(&v, &u, 4); return v; }
// fp32 to bf16 bits, nearest even (finite values).
TF_KV4_FN uint16_t bf16(float v) { const uint32_t u = bits(v); return (uint16_t)((u + 0x7fffu + ((u >> 16) & 1u)) >> 16); }

// The power of two s with |x| / s <= 256 for a row's largest |x|, as its fp32 exponent field: 2^-126 at the least.
TF_KV4_FN uint32_t scale_field(float amax) {
  const uint32_t u = bits(amax);
  const int f = (int)(u >> 23) + ((u & 0x7fffffu) != 0u) - 8;
  return amax == 0.0f ? 127u : (uint32_t)(f < 1 ? 1 : f);
}
TF_KV4_FN float scale_of(uint32_t field) { return real(field << 23); }
TF_KV4_FN float inverse_of(uint32_t field) { return real((254u - field) << 23); }

// A magnitude to 448 as its e4m3 code, nearest even, subnormals included; and a code's magnitude.
TF_KV4_FN uint32_t e4m3(float a) {
  if (a < 0x1p-6f) return (uint32_t)rintf(a * 512.0f);
  const uint32_t u = bits(a);
  return ((u + 0x7ffffu + ((u >> 20) & 1u)) >> 20) - (120u << 3);
}
// A code's bits at the top of an fp32's exponent and mantissa are its value times a power of two, subnormals included.
TF_KV4_FN float e4m3_value(uint32_t c) { return real(c << 20) * 0x1p120f; }
// The code nearest to |z| / b, a tie to the larger; every bound times b is exact, so no quotient is rounded.
TF_KV4_FN uint32_t e2m1(float z, float b) {
  const float a = fabsf(z);
  const uint32_t m = (uint32_t)(a >= 0.25f * b) + (a >= 0.75f * b) + (a >= 1.25f * b) + (a >= 1.75f * b) +
                     (a >= 2.5f * b) + (a >= 3.5f * b) + (a >= 5.0f * b);
  return b == 0.0f || m == 0u ? 0u : m | (z < 0.0f ? 8u : 0u);
}

// A rotary or index key's value as its signed e4m3 code.
TF_KV4_FN uint32_t key_code(float x, float inv) { return e4m3(fabsf(x) * inv) | (x < 0.0f ? 0x80u : 0u); }

TF_KV4_FN float block_max(const float* x) {
  float m = 0.0f;
  for (int j = 0; j < BLOCK; ++j) m = fmaxf(m, fabsf(x[j]));
  return m;
}

// Block b of a row from its 16 values, `field` its segment's row scale (the latent's to block 31, then the rotary's).
TF_KV4_FN void put_block(unsigned char* row, int b, const float* x, uint32_t field) {
  const float inv = inverse_of(field);
  uint64_t lo = 0, hi = 0;
  if (b < LAT_BLOCKS) {
    const uint32_t c = e4m3(block_max(x) * inv / 6.0f);
    const float scale = e4m3_value(c);
    for (int j = 0; j < BLOCK; ++j) lo |= (uint64_t)e2m1(x[j] * inv, scale) << (4 * j);
    memcpy(row + 8 * b, &lo, 8);
    row[AT_SCALE + b] = (unsigned char)c;
    return;
  }
  for (int j = 0; j < BLOCK; ++j) {
    const uint64_t c = key_code(x[j], inv);
    if (j < 8) lo |= c << (8 * j);
    else hi |= c << (8 * (j - 8));
  }
  memcpy(row + AT_ROPE + 16 * (b - LAT_BLOCKS), &lo, 8);
  memcpy(row + AT_ROPE + 16 * (b - LAT_BLOCKS) + 8, &hi, 8);
}
// A segment's row scale: 0 the latent's, 1 the rotary's.
TF_KV4_FN void put_scale(unsigned char* row, int segment, uint32_t field) {
  const float s = scale_of(field);
  memcpy(row + AT_ROW + 4 * segment, &s, 4);
}

// Two values as bf16 bits, the first in the low half.
TF_KV4_FN uint32_t pair(float a, float b) {
#if defined(__CUDACC__)
  const __nv_bfloat162 v = __floats2bfloat162_rn(a, b);
  uint32_t u;
  memcpy(&u, &v, 4);
  return u;
#else
  return bf16(a) | (uint32_t)bf16(b) << 16;
#endif
}

// Values 8 u to 8 u + 7 of a row read back as bf16 pairs; both scales multiply exactly, so only an underflow rounds.
constexpr int LAT_UNITS = LATENT / 8, UNITS = (LATENT + ROPE) / 8;
TF_KV4_FN void get_latent(const unsigned char* row, int u, uint32_t* out) {
  float s, v[8];
  uint32_t w;
  memcpy(&s, row + AT_ROW, 4);
  memcpy(&w, row + 4 * u, 4);
  s = e4m3_value(row[AT_SCALE + (u >> 1)]) * s;
  for (int j = 0; j < 8; ++j) {
    const uint32_t m = (j < 6 ? w << (22 - 4 * j) : w >> (4 * j - 22)) & 0x01c00000u;
    v[j] = real(m | ((w << (28 - 4 * j)) & 0x80000000u)) * 0x1p126f * s;
  }
  for (int j = 0; j < 4; ++j) out[j] = pair(v[2 * j], v[2 * j + 1]);
}
// Eight e4m3 codes times s, as bf16 pairs.
TF_KV4_FN void get_codes(const unsigned char* codes, float s, uint32_t* out) {
  float v[8];
  uint32_t w[2];
  memcpy(w, codes, 4);
  memcpy(w + 1, codes + 4, 4);
  for (int j = 0; j < 8; ++j) {
    const uint32_t c = w[j >> 2] << (24 - 8 * (j & 3));
    v[j] = real((c & 0x80000000u) | ((c >> 4) & 0x07f00000u)) * 0x1p120f * s;
  }
  for (int j = 0; j < 4; ++j) out[j] = pair(v[2 * j], v[2 * j + 1]);
}
TF_KV4_FN void get_rope(const unsigned char* row, int u, uint32_t* out) {
  float s;
  memcpy(&s, row + AT_ROW + 4, 4);
  get_codes(row + AT_ROPE + 8 * u, s, out);
}
// A key beside TFQ v6 rows (TFP6 5.5): int8 codes over twice scale_field's scale, nearest even; eight times s, exact.
TF_KV4_FN uint32_t int8_code(float x, float inv) { return (uint32_t)(int)fminf(fmaxf(rintf(x * inv), -127.0f), 127.0f) & 0xffu; }
TF_KV4_FN void get_int8(const unsigned char* codes, float s, uint32_t* out) {
  for (int j = 0; j < 4; ++j) out[j] = pair((float)(signed char)codes[2 * j] * s, (float)(signed char)codes[2 * j + 1] * s);
}
TF_KV4_FN void get_eight(const unsigned char* row, int u, uint32_t* out) {
  if (u < LAT_UNITS) get_latent(row, u, out);
  else get_rope(row, u - LAT_UNITS, out);
}

}  // namespace tf_kv_fp4
