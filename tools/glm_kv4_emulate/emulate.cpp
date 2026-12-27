// The 4-bit cache row's own header on the host against a plain float64 model of TFP6 5.4, with planted faults.
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

#include "kv_fp4.cuh"

namespace kv = tf_kv_fp4;

namespace {

double e4m3_near(double a) {  // nearest of every e4m3 magnitude, a tie to the even code
  int best = 0;
  double gap = a;
  for (int c = 1; c < 0x7f; ++c) {
    const double v = c < 8 ? std::ldexp(c, -9) : std::ldexp(8 + (c & 7), (c >> 3) - 10);
    const double g = std::fabs(a - v);
    if (g < gap || (g == gap && c % 2 == 0)) best = c, gap = g;
  }
  return best < 8 ? std::ldexp(best, -9) : std::ldexp(8 + (best & 7), (best >> 3) - 10);
}

double row_scale(const float* x, int n) {
  double amax = 0;
  for (int j = 0; j < n; ++j) amax = std::fmax(amax, std::fabs((double)x[j]));
  if (amax == 0) return 1;
  int e = -200;
  while (amax > std::ldexp(1.0, e)) ++e;
  return std::fmax(std::ldexp(1.0, e - 8), std::ldexp(1.0, -126));
}

// What attention reads back for a row, by the section's words.
void model(const float* x, float* y, int fault) {
  const double mags[8] = {0, 0.5, 1, 1.5, 2, 3, 4, 6};
  const double s = row_scale(x, kv::LATENT), r = row_scale(x + kv::LATENT, kv::ROPE);
  for (int b = 0; b < kv::LAT_BLOCKS; ++b) {
    double top = 0;
    for (int j = 0; j < 16; ++j) top = std::fmax(top, std::fabs(x[b * 16 + j] / s));
    const double scale = e4m3_near((double)(float)(top / 6));
    for (int j = 0; j < 16; ++j) {
      const double q = scale == 0 ? 0 : std::fabs(x[b * 16 + j] / s) / scale;
      int best = 0;
      for (int c = 1; c < 8; ++c) {
        const double now = std::fabs(q - mags[c]), was = std::fabs(q - mags[best]);
        if (now < was || (now == was && fault != 1)) best = c;  // fault 1: a tie takes the smaller
      }
      const double v = mags[best] * scale * s;
      y[b * 16 + j] = (float)(x[b * 16 + j] < 0 ? -v : v);
    }
  }
  for (int j = 0; j < kv::ROPE; ++j) {
    const double v = e4m3_near(std::fabs(x[kv::LATENT + j] / (fault == 2 ? s : r))) * (fault == 2 ? s : r);
    y[kv::LATENT + j] = (float)(x[kv::LATENT + j] < 0 ? -v : v);
  }
}

// The kernel's steps in order: block maxima, the two row scales, then every block's store.
void encode(const float* x, unsigned char* row) {
  float latent = 0, rope = 0;
  for (int b = 0; b < kv::BLOCKS; ++b) {
    float& m = b < kv::LAT_BLOCKS ? latent : rope;
    m = fmaxf(m, kv::block_max(x + 16 * b));
  }
  const uint32_t fields[2] = {kv::scale_field(latent), kv::scale_field(rope)};
  for (int b = 0; b < kv::BLOCKS; ++b) kv::put_block(row, b, x + 16 * b, fields[b >= kv::LAT_BLOCKS]);
  for (int i = 0; i < 2; ++i) kv::put_scale(row, i, fields[i]);
}

long differ(const std::vector<float>& x, int fault, const char* dump) {
  constexpr int W = kv::LATENT + kv::ROPE;
  long bad = 0;
  std::FILE* out = dump ? std::fopen(dump, "wb") : nullptr;
  for (size_t r = 0; r < x.size() / W; ++r) {
    unsigned char row[kv::ROW];
    std::memset(row, 0xa5, sizeof row);
    encode(&x[r * W], row);
    float want[W], got[W];
    model(&x[r * W], want, fault);
    for (int u = 0; u < kv::UNITS; ++u) {
      uint32_t v[4];
      kv::get_eight(row, u, v);
      for (int j = 0; j < 8; ++j) got[u * 8 + j] = kv::real(v[j / 2] >> (j % 2 * 16) << 16);
    }
    for (int j = 0; j < W; ++j) {
      const float w = kv::real((uint32_t)kv::bf16(want[j]) << 16);
      bad += !(got[j] == w);  // a stored zero has no sign to compare
    }
    if (out) std::fwrite(got, 4, W, out);
  }
  if (out) std::fclose(out);
  return bad;
}

std::vector<float> rows(int n, unsigned seed) {
  constexpr int W = kv::LATENT + kv::ROPE;
  std::mt19937 g(seed);
  std::normal_distribution<float> normal;
  std::uniform_real_distribution<float> flat(0, 1);
  std::vector<float> x((size_t)n * W);
  for (int r = 0; r < n; ++r) {
    const int kind = r % 8;
    const float size = std::ldexp(1.0f, (int)(flat(g) * 24) - 12), tail = flat(g) * 2;
    for (int j = 0; j < W; ++j) {
      float v = normal(g) * size * std::exp(tail * normal(g));
      if (kind == 5) v = std::ldexp((float)(int)(flat(g) * 65 - 32), (int)(flat(g) * 6) - 3) * size;  // ties
      if (kind == 6) v *= 0x1p-116f;                             // row scales at their floor
      if (kind == 7 && (j / 16) % 3 == 0) v = 0;                 // blocks of zeros
      if (r == 7) v = 0;                                         // a row of zeros
      x[(size_t)r * W + j] = kv::real((uint32_t)kv::bf16(v) << 16);
    }
  }
  return x;
}

}  // namespace

int main(int argc, char** argv) {
  for (int c = 0; c < 0x7f; ++c)
    if (kv::e4m3(kv::e4m3_value(c)) != (uint32_t)c) return std::printf("FAIL e4m3 code %d does not return\n", c), 1;
  for (uint32_t u = 0; u <= 0x4380; ++u) {  // every bf16 magnitude to 256
    const float a = kv::real(u << 16);
    if (kv::e4m3_value(kv::e4m3(a)) != (float)e4m3_near(a)) return std::printf("FAIL e4m3 of %a\n", a), 1;
  }
  const std::vector<float> x = argc > 2 ? std::vector<float>() : rows(4096, 1);
  if (argc > 2) {  // INPUT OUTPUT: fp32 rows of 576 read back into OUTPUT, for another implementation to compare
    std::vector<float> given;
    std::FILE* in = std::fopen(argv[1], "rb");
    if (!in) return std::printf("FAIL cannot open %s\n", argv[1]), 1;
    float v;
    while (std::fread(&v, 4, 1, in) == 1) given.push_back(v);
    std::fclose(in);
    const long bad = differ(given, 0, argv[2]);
    return std::printf("%s %zu values given, %ld apart from the model\n", bad ? "FAIL" : "PASS", given.size(), bad), bad != 0;
  }
  const long bad = differ(x, 0, nullptr);
  if (bad) return std::printf("FAIL %ld of %zu values apart from the model\n", bad, x.size()), 1;
  for (int fault = 1; fault <= 2; ++fault)
    if (differ(x, fault, nullptr) == 0) return std::printf("FAIL planted fault %d passes\n", fault), 1;
  std::printf("PASS kv_fp4: %zu values equal the float64 model, 2 planted faults caught\n", x.size());
}
