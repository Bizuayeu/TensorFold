// GLM's latent rows as TFQ v6 turbo tiles, turned by a 512-wide Hadamard transform over their rms: read back, or kept.
#include <cuda_bf16.h>
#include "kv_fp4.cuh"
#include "glm_pdl.cuh"
#include "tfq6_beam.cuh"
#include "tfq6_common.cuh"

namespace {

constexpr int LATENT = 512, TILE = 256, ROPE = 64, WIDE = LATENT + ROPE;

// x[512] in shared memory through the orthonormal Hadamard transform, its own inverse. The whole block calls it.
__device__ __forceinline__ void hadamard512(float* x) {
  for (int len = 1; len < LATENT; len <<= 1) {
    for (int b = threadIdx.x; b < LATENT / 2; b += blockDim.x) {
      const int i = b / len * 2 * len + b % len;
      const float u = x[i], v = x[i + len];
      x[i] = u + v;
      x[i + len] = u - v;
    }
    __syncthreads();
  }
  for (int i = threadIdx.x; i < LATENT; i += blockDim.x) x[i] *= 0x1.6a09e6p-5f;  // 512^-0.5
  __syncthreads();
}

// The block's sum of each thread's v, in one order whatever the thread count's timing.
template <int THREADS>
__device__ __forceinline__ float ordered_sum(float* s, float v) {
  s[threadIdx.x] = v;
  __syncthreads();
  for (int o = THREADS / 2; o > 0; o >>= 1) {
    if ((int)threadIdx.x < o) s[threadIdx.x] += s[threadIdx.x + o];
    __syncthreads();
  }
  const float all = s[0];
  __syncthreads();  // read by every thread before a later sum writes it
  return all;
}

// The int8 scale's exponent field for a rotary key whose 64 values a block's threads hold.
__device__ __forceinline__ uint32_t rope_field(float* top, float x) {
  top[threadIdx.x] = fabsf(x);
  __syncthreads();
  for (int o = 32; o > 0; o >>= 1) {
    if ((int)threadIdx.x < o) top[threadIdx.x] = fmaxf(top[threadIdx.x], top[threadIdx.x + o]);
    __syncthreads();
  }
  return tf_kv_fp4::scale_field(top[0]) + 1u;
}

// Row b of sets of turned bf16 rows, `each` a set: `step` apart from `first` on, in rings of `ring` rows.
__device__ __forceinline__ const __nv_bfloat16* source(const __nv_bfloat16* src, int64_t ring, int64_t first, int step, int each, int64_t b) {
  return src + (b / each * ring + (first + b % each * step) % ring) * WIDE;
}

}  // namespace

// Rows of x (bf16, stride values apart), their first 512 values turned in place: latent rows, or weights they meet.
extern "C" __global__ void __launch_bounds__(128) tf_glm_kvt_rows(__nv_bfloat16* x, int64_t stride) {
  glm_pdl::enter_weights();  // or a dependent reads the weights early
  __shared__ float v[LATENT];
  __nv_bfloat16* row = x + (int64_t)blockIdx.x * stride;
  for (int i = threadIdx.x; i < LATENT; i += 128) v[i] = __bfloat162float(row[i]);
  __syncthreads();
  hadamard512(v);
  for (int i = threadIdx.x; i < LATENT; i += 128) row[i] = __float2bfloat16_rn(v[i]);
}

// Turned rows from + b of `src` over their rms into tiles, as tf_glm_kvt_turn leaves unturned ones.
extern "C" __global__ void __launch_bounds__(128)
    tf_glm_kvt_unit(const __nv_bfloat16* __restrict__ src, int64_t ring, int64_t first, int step, int each, int64_t from,
                    float* __restrict__ tiles, float* __restrict__ rms) {
  glm_pdl::enter();
  __shared__ float sum[128];
  const int64_t r = blockIdx.x;
  const __nv_bfloat16* row = source(src, ring, first, step, each, from + r);
  float own = 0.0f;
  for (int i = threadIdx.x; i < LATENT; i += 128) own += __bfloat162float(row[i]) * __bfloat162float(row[i]);
  const float s = sqrtf(ordered_sum<128>(sum, own) / LATENT);
  const bool some = s > 0.0f && s < INFINITY;  // a NaN or an infinity keeps out of the search; rms carries it
  const float by = some ? 1.0f / s : 0.0f;
  for (int i = threadIdx.x; i < LATENT; i += 128) tiles[r * LATENT + i] = some ? __bfloat162float(row[i]) * by : 0.0f;
  if (threadIdx.x == 0) rms[r] = s;
}

// Rows of `lat` (bf16, stride values apart), turned and over their rms into tiles [rows][512]; the rms into rms.
extern "C" __global__ void __launch_bounds__(128)
    tf_glm_kvt_turn(const __nv_bfloat16* __restrict__ lat, int64_t stride, float* __restrict__ tiles, float* __restrict__ rms) {
  glm_pdl::enter();
  __shared__ float x[LATENT], sum[128];
  const int64_t r = blockIdx.x;
  for (int i = threadIdx.x; i < LATENT; i += 128) x[i] = __bfloat162float(lat[r * stride + i]);
  __syncthreads();
  hadamard512(x);
  float own = 0.0f;
  for (int i = threadIdx.x; i < LATENT; i += 128) own += x[i] * x[i];
  const float s = sqrtf(ordered_sum<128>(sum, own) / LATENT);
  const bool some = s > 0.0f && s < INFINITY;  // a NaN or an infinity keeps out of the search; rms carries it
  const float by = some ? 1.0f / s : 0.0f;
  for (int i = threadIdx.x; i < LATENT; i += 128) tiles[r * LATENT + i] = some ? x[i] * by : 0.0f;
  if (threadIdx.x == 0) rms[r] = s;
}

// Row r's two tiles read back into y, and the scale that fits them best to `tiles`. Blocks of 64, a warp a tile.
template <uint32_t RATE_X2>
__device__ __forceinline__ float fitted(const uint32_t* __restrict__ words, const float* __restrict__ tiles, const float* __restrict__ rms,
                                        float* y, float* sum) {
  const int64_t r = blockIdx.x;
  const int lane = threadIdx.x & 31, half = threadIdx.x >> 5;
  uint32_t lo, hi;
  tfq6_decode_steps_i8<RATE_X2>(words + (2 * r + half) * (4 * RATE_X2), lane, lo, hi);
  float xy = 0.0f, yy = 0.0f;
  for (int j = 0; j < 8; ++j) {
    const int at = half * TILE + (lane + (j & 4) * 8) * 4 + (j & 3);
    const float v = (float)(int8_t)((j < 4 ? lo : hi) >> (8 * (j & 3)));
    y[at] = v;
    xy += tiles[r * LATENT + at] * v;
    yy += v * v;
  }
  xy = ordered_sum<64>(sum, xy);
  yy = ordered_sum<64>(sum, yy);
  return yy > 0.0f ? xy / yy * rms[r] : 0.0f;
}

// The words of a row's two tiles read back at their scale over the latent of `lat`, turned back unless `turned`.
template <uint32_t RATE_X2>
__device__ __forceinline__ void back(const uint32_t* __restrict__ words, const float* __restrict__ tiles, const float* __restrict__ rms,
                                     __nv_bfloat16* __restrict__ lat, int64_t stride, int turned) {
  __shared__ float y[LATENT], sum[64];
  const float s = fitted<RATE_X2>(words, tiles, rms, y, sum);
  for (int i = threadIdx.x; i < LATENT; i += 64) y[i] *= s;
  __syncthreads();
  if (!turned) hadamard512(y);
  for (int i = threadIdx.x; i < LATENT; i += 64) lat[blockIdx.x * stride + i] = __float2bfloat16_rn(y[i]);
}

// beam_rR, a tile a block: tiles [n][256] into words [n][4 R] and stats [n][3], bt [n][8192] its own; back_rR: back().
#define TF_GLM_KVT_RATE(R, KS, FB, A, B) \
  extern "C" __global__ void __launch_bounds__(256, 2) \
      tf_glm_kvt_beam_r##R(const float* tiles, uint32_t* bt, uint32_t* words, float* stats, int n, int keep) { \
    glm_pdl::enter(); \
    const float unit = __uint_as_float(Tfq6RateTraits<R>::unit_u32); \
    tfq6_beam18<KS, FB, A, B>(tiles, nullptr, bt, words, nullptr, stats, n, keep, 0, 0, unit, 1.0f / unit, unit * unit); \
  } \
  extern "C" __global__ void __launch_bounds__(64) \
      tf_glm_kvt_back_r##R(const uint32_t* words, const float* tiles, const float* rms, __nv_bfloat16* lat, int64_t stride, int turned) { \
    glm_pdl::enter(); \
    back<R>(words, tiles, rms, lat, stride, turned); \
  }
TF_GLM_KVT_RATE(9, 6u, 3u, 3, 5)
TF_GLM_KVT_RATE(10, 8u, 3u, 3, 5)
TF_GLM_KVT_RATE(11, 6u, 4u, 3, 2)

// tf_glm_kvt_unit's rows as kv_fp4.cuh's, words for the e2m1 codes and int8 keys: b's in its set's cache, or in `out`.
extern "C" __global__ void __launch_bounds__(64)
    tf_glm_kvt_put(const uint32_t* __restrict__ words, const float* __restrict__ tiles, const float* __restrict__ rms,
                   const __nv_bfloat16* __restrict__ src, int64_t ring, int64_t first, int step, int each, int64_t from,
                   unsigned char* out, const uint64_t* caches, int64_t to) {
  glm_pdl::enter();
  namespace kv = tf_kv_fp4;
  constexpr int WORDS = 2 * 4 * 9;
  static_assert(WORDS * 4 == kv::AT_ROPE, "the words end where the roped codes start");
  __shared__ float y[LATENT], sum[64];
  __shared__ __align__(8) unsigned char codes[ROPE];
  const int t = threadIdx.x;
  const int64_t r = blockIdx.x, b = from + r;
  unsigned char* row = (caches ? reinterpret_cast<unsigned char*>(caches[b / each]) : out) + (to + b % each) * kv::ROW;
  const float s = fitted<9>(words, tiles, rms, y, sum), x = __bfloat162float(source(src, ring, first, step, each, b)[LATENT + t]);
  for (int i = t; i < WORDS; i += 64) reinterpret_cast<uint32_t*>(row)[i] = words[r * WORDS + i];
  const uint32_t field = rope_field(sum, x);
  codes[t] = (unsigned char)kv::int8_code(x, kv::inverse_of(field));
  __syncthreads();
  if (t < ROPE / 8) reinterpret_cast<uint64_t*>(row + kv::AT_ROPE)[t] = reinterpret_cast<const uint64_t*>(codes)[t];
  if (t == 0) {
    reinterpret_cast<float*>(row + kv::AT_ROW)[0] = s;
    reinterpret_cast<float*>(row + kv::AT_ROW)[1] = kv::scale_of(field);
  }
}

// The 64 roped values of rows of `lat` (stride values apart) in place, as tf_glm_kvt_put's rows read them back.
extern "C" __global__ void __launch_bounds__(64) tf_glm_kvt_rope(__nv_bfloat16* lat, int64_t stride) {
  glm_pdl::enter();
  __shared__ float top[64];
  __nv_bfloat16* at = lat + blockIdx.x * stride + LATENT + threadIdx.x;
  const float x = __bfloat162float(*at);
  const uint32_t field = rope_field(top, x);
  const uint32_t code = tf_kv_fp4::int8_code(x, tf_kv_fp4::inverse_of(field));
  *at = __float2bfloat16_rn((float)(signed char)code * tf_kv_fp4::scale_of(field));
}

// The ranks' stored rows [world][each] as the window's: row r is rank r % world's, its r / world th.
extern "C" __global__ void tf_glm_kvt_weave(const uint64_t* __restrict__ in, uint64_t* __restrict__ out, int each, int world) {
  glm_pdl::enter();
  constexpr int UNITS8 = tf_kv_fp4::ROW / 8;
  const int64_t r = blockIdx.x, from = r % world * each + r / world;
  for (int i = threadIdx.x; i < UNITS8; i += blockDim.x) out[r * UNITS8 + i] = in[from * UNITS8 + i];
}

// An ascending list's keys apart at `reach`: far counts the older, near names the rest, p % ring or p - base.
extern "C" __global__ void tf_glm_kvt_split(const int* __restrict__ tokens, const int* __restrict__ counts, const int* __restrict__ pos, int w,
                                            int reach, int ring, int base, int* __restrict__ far, int* __restrict__ near,
                                            int* __restrict__ near_counts) {
  glm_pdl::enter();
  const int64_t r = blockIdx.x;
  const int q = *pos + (int)r, cut = q - reach;  // keys to `cut` are far
  const int* list = tokens + r * w;
  int lo = 0, n = q < reach ? q + 1 : reach;
  if (counts) {
    const int all = counts[r] < w ? counts[r] : w;
    for (int hi = all; lo < hi;) {
      const int mid = (lo + hi) / 2;
      if (list[mid] <= cut) lo = mid + 1;
      else hi = mid;
    }
    n = all - lo < reach ? all - lo : reach;
  }
  for (int i = threadIdx.x; i < n; i += blockDim.x) {
    const int p = counts ? list[lo + i] : q - n + 1 + i;
    near[r * reach + i] = ring > 0 ? p % ring : p - base;
  }
  if (threadIdx.x == 0) {
    far[r] = lo;
    near_counts[r] = n;
  }
}
