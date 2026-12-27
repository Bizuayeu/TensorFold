// GLM's 4-bit latent cache rows and 8-bit index keys: written, rounded in place, and read as tiles.
#include "common/mla.cuh"
#include "glm_pdl.cuh"
#include "kv_fp4.cuh"
#include "glm_index_rope.cuh"
#define GLM_INDEX_BODY
#include "glm_index_scores.cuh"
#include "tfq6_common.cuh"

namespace glm_kv4 {

using namespace tf_kv_fp4;

// One 64-thread block encodes a row of 576 bf16 values into `row`: thread b owns block b, the threads past them idle.
__device__ __forceinline__ void encode(const __nv_bfloat16* src, unsigned char* row) {
  __shared__ float top[BLOCKS];
  const int t = threadIdx.x, segment = t >= LAT_BLOCKS;
  float x[BLOCK];
  if (t < BLOCKS) {
    for (int j = 0; j < BLOCK; ++j) x[j] = __bfloat162float(src[t * BLOCK + j]);
    top[t] = block_max(x);
  }
  __syncthreads();
  if (t >= BLOCKS) return;
  float amax = 0.0f;
  for (int b = segment ? LAT_BLOCKS : 0; b < (segment ? BLOCKS : LAT_BLOCKS); ++b) amax = fmaxf(amax, top[b]);
  const uint32_t field = scale_field(amax);
  put_block(row, t, x, field);
  if (t == 0 || t == LAT_BLOCKS) put_scale(row, segment, field);
}

// A lane's four of a row's 128 values through the orthonormal Hadamard transform GLM-5.4's indexer gives its rows.
__device__ __forceinline__ void hadamard(float (&x)[4]) {
  const float a = x[0] + x[1], b = x[0] - x[1], c = x[2] + x[3], d = x[2] - x[3];
  x[0] = a + c;
  x[1] = b + d;
  x[2] = a - c;
  x[3] = b - d;
  for (int o = 1; o < 32; o <<= 1)
    for (int j = 0; j < 4; ++j) {
      const float v = __shfl_xor_sync(0xffffffffu, x[j], o);
      x[j] = (threadIdx.x & o) ? v - x[j] : x[j] + v;
    }
  for (int j = 0; j < 4; ++j) x[j] = __fmul_rn(x[j], 0x1.6a09e6p-4f);  // 128^-0.5
}

// Eight-bit index keys for glm_index_scores.cuh's tiles: two stages of stored rows after one bf16 tile without scales.
template <bool INT8>
struct Keys8 {
  static constexpr bool packed = true;
  static constexpr int BP = glm_index::BP, D = glm_index::D, extra = 128;
  static_assert(D == KEY && BP * D + 2 * extra == BP * KEY_ROW && BP * KEY_ROW % 16 == 0 && 512 % BP == 0, "two stages fill what one bf16 tile leaves");
  static __device__ __forceinline__ unsigned char* row(__nv_bfloat16* tile, int buf, int key) {
    return reinterpret_cast<unsigned char*>(tile + BP * D) + (buf * BP + key) * KEY_ROW;
  }
  static __device__ __forceinline__ void stage(__nv_bfloat16* tile, const __nv_bfloat16* pk, const int* pt, int64_t ps,
                                               int buf, int64_t pb, int64_t nmax) {
    // a tile's rows lie end to end, on a page or not; a chunk that starts in a visible row is read whole
    const int64_t p = pb * BP, bytes = (nmax - p) * KEY_ROW;
    const unsigned char* src = reinterpret_cast<const unsigned char*>(pk) + (pt && bytes > 0 ? (int64_t)pt[p >> 9] * ps + (p & 511) * KEY_ROW : p * KEY_ROW);
    for (int at = threadIdx.x * 16; at < BP * KEY_ROW; at += blockDim.x * 16)
      tf_common::cp16z(row(tile, buf, 0) + at, bytes > at ? src + at : reinterpret_cast<const unsigned char*>(pk), bytes > at);
  }
  static __device__ __forceinline__ void widen(__nv_bfloat16* tile, int buf) {
    for (int idx = threadIdx.x; idx < BP * (D / 8); idx += blockDim.x) {
      const int key = idx / (D / 8), u = idx % (D / 8);
      uint4 v;
      if constexpr (INT8) get_int8(row(tile, buf, key) + 8 * u, 1.0f, &v.x);
      else get_codes(row(tile, buf, key) + 8 * u, 1.0f, &v.x);
      *reinterpret_cast<uint4*>(tile + glm_index::tile_at(key, u)) = v;
    }
  }
  static __device__ __forceinline__ float scale(__nv_bfloat16* tile, int buf, int key) {
    return *reinterpret_cast<const float*>(row(tile, buf, key) + KEY);
  }
};

// A stored row's latent as two TFQ v6 tiles of 4.5 bits, 256 values each, over its row scale, a warp a tile; int8 keys.
struct Turbo {
  static constexpr bool own = true;
  static constexpr int WORDS = 36;
  static_assert(2 * WORDS * 4 == AT_ROPE, "the tiles take the bytes of the e2m1 codes and their block scales");
  template <int KW>
  static __device__ __forceinline__ void widen(const unsigned char* rows, __nv_bfloat16* kvs) {
    const int lane = threadIdx.x & 31;
    for (int tile = threadIdx.x >> 5; tile < 2 * glm_attn::KT; tile += blockDim.x >> 5) {
      const unsigned char* row = rows + (tile >> 1) * ROW;
      const uint32_t* w = reinterpret_cast<const uint32_t*>(row) + (tile & 1) * WORDS;
      const float s = *reinterpret_cast<const float*>(row + AT_ROW);
      uint32_t v[2];
      tfq6_decode_words_i8<9>(w[lane], lane < WORDS - 32 ? w[32 + lane] : 0u, lane, v[0], v[1]);
      for (int i = 0; i < 2; ++i) {
        const int at = (tile & 1) * 256 + i * 128 + lane * 4;
        const uint2 four = make_uint2(pair(__fmul_rn((float)(int8_t)v[i], s), __fmul_rn((float)(int8_t)(v[i] >> 8), s)),
                                      pair(__fmul_rn((float)(int8_t)(v[i] >> 16), s), __fmul_rn((float)(int8_t)(v[i] >> 24), s)));
        *reinterpret_cast<uint2*>(kvs + glm_attn::wide<KW>(tile >> 1, at >> 3) + (at & 7)) = four;
      }
    }
  }
  static __device__ __forceinline__ void rope(const unsigned char* row, int u, uint32_t* out) {
    get_int8(row + AT_ROPE + 8 * u, reinterpret_cast<const float*>(row + AT_ROW)[1], out);
  }
};

}  // namespace glm_kv4

// Rows of `lat` (stride values apart) into slots pos + r: in order, or on 512-row pages through `pt`, pstep bytes on.
extern "C" __global__ void __launch_bounds__(64)
    tf_glm_kv4_write(const __nv_bfloat16* lat, int64_t stride, unsigned char* cache, const int* pos, const int* pt,
                     int64_t pstep) {
  glm_pdl::enter();
  const int64_t slot = (int64_t)pos[0] + blockIdx.x;
  unsigned char* base = pt ? cache + (int64_t)pt[slot >> 9] * pstep + (slot & 511) * glm_kv4::ROW : cache + slot * glm_kv4::ROW;
  glm_kv4::encode(lat + blockIdx.x * stride, base);
}

// Rows of `lat` rounded in place to what their 4-bit rows read back: a bf16 cache then holds the 4-bit cache's values.
extern "C" __global__ void __launch_bounds__(64) tf_glm_kv4_round(__nv_bfloat16* lat, int64_t stride) {
  glm_pdl::enter();
  __shared__ __align__(8) unsigned char row[glm_kv4::ROW];
  __nv_bfloat16* x = lat + blockIdx.x * stride;
  glm_kv4::encode(x, row);
  __syncthreads();
  for (int u = threadIdx.x; u < glm_kv4::UNITS; u += blockDim.x) {
    uint32_t v[4];
    glm_kv4::get_eight(row, u, v);
    memcpy(x + 8 * u, v, 16);
  }
}

// GLM-5.4's second cycle, its own keys bf16: a block a row at q, its newest `window` positions (all q + 1 before that).
extern "C" __global__ void tf_glm_kv4_window(const int* pos, int window, int* tokens, int* counts) {
  glm_pdl::enter();
  const int r = blockIdx.x, q = *pos + r, own = q + 1 < window ? q + 1 : window;
  for (int i = threadIdx.x; i < own; i += blockDim.x) tokens[(int64_t)r * window + i] = q - own + 1 + i;
  if (threadIdx.x == 0) counts[r] = own;
}

// tf_mla_chunks_r16 over 4-bit rows: `lc` their first, the page step in bytes, every sum after the read the same.
extern "C" __global__ void __launch_bounds__(256)
    tf_glm_kv4_chunks_r16(const __nv_bfloat16* qa, const __nv_bfloat16* lc, const int* pos, const int* tok,
                          const int* cnt, float* po, float* pm, float* pl, int64_t rows, int64_t heads, int64_t w,
                          float scale, int sparse, const int* pt, int64_t pstep) {
  glm_pdl::enter();
  glm_attn::chunks_wide<16, false, 64, false, false, true>(qa, lc, pos, tok, cnt, po, pm, pl, rows, heads, w, scale,
                                                           sparse, pt, pstep);
}

// The same over rows whose latent is glm_kvt.cu's: turned, so qa's is too.
extern "C" __global__ void __launch_bounds__(256)
    tf_glm_kvt_chunks_r16(const __nv_bfloat16* qa, const __nv_bfloat16* lc, const int* pos, const int* tok,
                          const int* cnt, float* po, float* pm, float* pl, int64_t rows, int64_t heads, int64_t w,
                          float scale, int sparse, const int* pt, int64_t pstep) {
  glm_pdl::enter();
  glm_attn::chunks_wide<16, false, 64, false, false, true, glm_kv4::Turbo>(qa, lc, pos, tok, cnt, po, pm, pl, rows, heads,
                                                                           w, scale, sparse, pt, pstep);
}

// Both for a rank of 17 to 24 heads in one block, which reads each key once: the same partials.
extern "C" __global__ void __launch_bounds__(256)
    tf_glm_kv4_chunks_r24(const __nv_bfloat16* qa, const __nv_bfloat16* lc, const int* pos, const int* tok,
                          const int* cnt, float* po, float* pm, float* pl, int64_t rows, int64_t heads, int64_t w,
                          float scale, int sparse, const int* pt, int64_t pstep) {
  glm_pdl::enter();
  glm_attn::chunks_wide<32, false, 64, false, false, true, glm_attn::Eights, 16, 24>(qa, lc, pos, tok, cnt, po, pm, pl, rows,
                                                                                     heads, w, scale, sparse, pt, pstep);
}
extern "C" __global__ void __launch_bounds__(256)
    tf_glm_kvt_chunks_r24(const __nv_bfloat16* qa, const __nv_bfloat16* lc, const int* pos, const int* tok,
                          const int* cnt, float* po, float* pm, float* pl, int64_t rows, int64_t heads, int64_t w,
                          float scale, int sparse, const int* pt, int64_t pstep) {
  glm_pdl::enter();
  glm_attn::chunks_wide<32, false, 64, false, false, true, glm_kv4::Turbo, 16, 24>(qa, lc, pos, tok, cnt, po, pm, pl, rows,
                                                                                   heads, w, scale, sparse, pt, pstep);
}

// tf_mla_chunks_r16 for lists of 64 keys at most: a chunk's first two tiles.
extern "C" __global__ void __launch_bounds__(256)
    tf_glm_kvt_near_r16(const __nv_bfloat16* qa, const __nv_bfloat16* lc, const int* pos, const int* tok,
                        const int* cnt, float* po, float* pm, float* pl, int64_t rows, int64_t heads, int64_t w,
                        float scale, int sparse, const int* pt, int64_t pstep) {
  glm_pdl::enter();
  glm_attn::chunks_wide<16, false, 64, false, false, false, glm_attn::Eights, 2>(qa, lc, pos, tok, cnt, po, pm, pl, rows,
                                                                                 heads, w, scale, sparse, pt, pstep);
}

// Index keys ik [pos + r][128] turned and stored in 8 bits at pk, `int8` as beside TFQ v6 rows, on pages of 512 or not; `round`: bf16.
extern "C" __global__ void __launch_bounds__(32)
    tf_glm_kv4_key(const __nv_bfloat16* ik, void* pk, const int* pos, const int* pt, int64_t ps, int round, int int8) {
  glm_pdl::enter();
  using namespace glm_kv4;
  const int64_t at = (int64_t)pos[0] + blockIdx.x;
  const int d0 = threadIdx.x * 4;
  float x[4], amax = 0.0f;
  for (int j = 0; j < 4; ++j) x[j] = __bfloat162float(ik[at * KEY + d0 + j]);
  hadamard(x);
  for (int j = 0; j < 4; ++j) {
    x[j] = __bfloat162float(__float2bfloat16_rn(x[j]));
    amax = fmaxf(amax, fabsf(x[j]));
  }
  for (int o = 1; o < 32; o <<= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
  const uint32_t field = scale_field(amax) + (int8 != 0);
  const float s = scale_of(field), inv = inverse_of(field);
  uint32_t c[4];
  for (int j = 0; j < 4; ++j) c[j] = int8 ? int8_code(x[j], inv) : key_code(x[j], inv);
  const int64_t bytes = round ? 2 * KEY : KEY_ROW;
  unsigned char* row = static_cast<unsigned char*>(pk) + (pt ? (int64_t)pt[at >> 9] * ps + (at & 511) * bytes : at * bytes);
  if (round) {
    float v[4];
    for (int j = 0; j < 4; ++j) v[j] = int8 ? (float)(signed char)c[j] * s : (c[j] & 0x80u ? -s : s) * e4m3_value(c[j] & 0x7fu);
    const uint2 w = make_uint2(pair(v[0], v[1]), pair(v[2], v[3]));
    *reinterpret_cast<uint2*>(row + 2 * d0) = w;
    return;
  }
  *reinterpret_cast<uint32_t*>(row + d0) = c[0] | c[1] << 8 | c[2] << 16 | c[3] << 24;
  if (threadIdx.x == 0) *reinterpret_cast<float*>(row + KEY) = s;
}

// Index queries qi [r][h][128] (bf16) in place: dims below `rope` roped at pos + r, then turned as the stored keys are.
extern "C" __global__ void __launch_bounds__(32)
    tf_glm_kv4_query(__nv_bfloat16* qi, const int* pos, int rope, const float* inv) {
  glm_pdl::enter();
  using namespace glm_kv4;
  __nv_bfloat16* q = qi + ((int64_t)blockIdx.x * gridDim.y + blockIdx.y) * KEY + threadIdx.x * 4;
  const int d0 = threadIdx.x * 4;
  float x[4];
  for (int j = 0; j < 4; ++j) x[j] = __bfloat162float(q[j]);
  if (d0 < rope)
    for (int j = 0; j < 4; j += 2) glm_rope::pair(x[j], x[j + 1], (int64_t)pos[0] + blockIdx.x, inv, (d0 + j) / 2);
  hadamard(x);
  for (int j = 0; j < 4; ++j) q[j] = __float2bfloat16_rn(x[j]);
}

// tf_glm_index_scores over 8-bit keys and queries tf_glm_kv4_query has turned: a bf16 cache of the same values' scores.
extern "C" __global__ void __launch_bounds__(glm_index::RB * 32)
    tf_glm_kv4_scores(const __nv_bfloat16* qi, const __nv_bfloat16* wts, int64_t w_stride, const __nv_bfloat16* pk,
                      float* out, const int* pos, int64_t rows, int64_t np, int64_t nb, float scale, float wscale,
                      int64_t heads, int loop, const int* pt, int64_t ps) {
  glm_pdl::enter();
  tf_glm_index_scores_body<false, glm_kv4::Keys8<false>>(qi, wts, w_stride, pk, out, pos, rows, np, nb, scale, wscale,
                                                         heads, loop, pt, ps, 1, 0, nullptr);
}
extern "C" __global__ void __launch_bounds__(glm_index::RB * 32)
    tf_glm_kvt_scores(const __nv_bfloat16* qi, const __nv_bfloat16* wts, int64_t w_stride, const __nv_bfloat16* pk,
                      float* out, const int* pos, int64_t rows, int64_t np, int64_t nb, float scale, float wscale,
                      int64_t heads, int loop, const int* pt, int64_t ps) {
  glm_pdl::enter();
  tf_glm_index_scores_body<false, glm_kv4::Keys8<true>>(qi, wts, w_stride, pk, out, pos, rows, np, nb, scale, wscale,
                                                        heads, loop, pt, ps, 1, 0, nullptr);
}
