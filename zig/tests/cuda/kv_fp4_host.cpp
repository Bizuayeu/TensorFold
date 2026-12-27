// kv_fp4.cuh for the device checks' host side: a row encoded, and read back, by the code the kernels run.
#include "kv_fp4.cuh"

namespace kv = tf_kv_fp4;

// An index key turned by the orthonormal Hadamard transform, its 132 stored bytes, and the bf16 values they read back.
extern "C" void tf_kv4_host_key(const float* x, unsigned char* row, uint16_t* back, bool int8) {
  float y[kv::KEY], top = 0.0f;
  memcpy(y, x, sizeof y);
  for (int step = 1; step < kv::KEY; step *= 2)
    for (int i = 0; i < kv::KEY; ++i)
      if ((i & step) == 0) {
        const float a = y[i], b = y[i + step];
        y[i] = a + b;
        y[i + step] = a - b;
      }
  for (float& v : y) {
    v = kv::real((uint32_t)kv::bf16(v * 0x1.6a09e6p-4f) << 16);
    top = fmaxf(top, fabsf(v));
  }
  const uint32_t field = kv::scale_field(top) + int8;
  const float s = kv::scale_of(field), inv = kv::inverse_of(field);
  for (int i = 0; i < kv::KEY; ++i) row[i] = (unsigned char)(int8 ? kv::int8_code(y[i], inv) : kv::key_code(y[i], inv));
  memcpy(row + kv::KEY, &s, 4);
  for (int u = 0; u < kv::KEY / 8; ++u) {
    uint32_t v[4];
    (int8 ? kv::get_int8 : kv::get_codes)(row + 8 * u, s, v);
    memcpy(back + 8 * u, v, 16);
  }
}

// The rotary key of a TFP6 5.5 row: its 64 codes and scale, and the bf16 values they read back.
extern "C" void tf_kvt_host_rope(const float* x, unsigned char* codes, float* scale, uint16_t* back) {
  float top = 0.0f;
  for (int i = 0; i < kv::ROPE; ++i) top = fmaxf(top, fabsf(x[i]));
  const uint32_t field = kv::scale_field(top) + 1u;
  *scale = kv::scale_of(field);
  for (int i = 0; i < kv::ROPE; ++i) codes[i] = (unsigned char)kv::int8_code(x[i], kv::inverse_of(field));
  for (int u = 0; u < kv::ROPE / 8; ++u) {
    uint32_t v[4];
    kv::get_int8(codes + 8 * u, *scale, v);
    memcpy(back + 8 * u, v, 16);
  }
}

extern "C" void tf_kv4_host_row(const float* x, unsigned char* row, uint16_t* back) {
  float top[2] = {0.0f, 0.0f};
  for (int b = 0; b < kv::BLOCKS; ++b) top[b >= kv::LAT_BLOCKS] = fmaxf(top[b >= kv::LAT_BLOCKS], kv::block_max(x + b * kv::BLOCK));
  for (int b = 0; b < kv::BLOCKS; ++b) kv::put_block(row, b, x + b * kv::BLOCK, kv::scale_field(top[b >= kv::LAT_BLOCKS]));
  for (int i = 0; i < 2; ++i) kv::put_scale(row, i, kv::scale_field(top[i]));
  for (int u = 0; u < kv::UNITS; ++u) {
    uint32_t v[4];
    kv::get_eight(row, u, v);
    memcpy(back + 8 * u, v, 16);
  }
}
