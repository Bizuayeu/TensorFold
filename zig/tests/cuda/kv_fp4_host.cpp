// kv_fp4.cuh for the device checks' host side: a row encoded, and read back, by the code the kernels run.
#include "kv_fp4.cuh"

namespace kv = tf_kv_fp4;

// An index key turned by the orthonormal Hadamard transform, its 132 stored bytes, and the bf16 values they read back.
extern "C" void tf_kv4_host_key(const float* x, unsigned char* row, uint16_t* back) {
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
  const uint32_t field = kv::scale_field(top);
  const float s = kv::scale_of(field);
  for (int i = 0; i < kv::KEY; ++i) row[i] = (unsigned char)kv::key_code(y[i], kv::inverse_of(field));
  memcpy(row + kv::KEY, &s, 4);
  for (int u = 0; u < kv::KEY / 8; ++u) {
    uint32_t v[4];
    kv::get_codes(row + 8 * u, s, v);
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
