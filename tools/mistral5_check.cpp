#include "model/mistral5_kernels.h"
#include "bench/bench.h"
#include "model/mistral5_oq.h"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <random>
#include <numeric>
#include <cstring>

using namespace ni;

// Undo the packet transpose before walking a circular bitstream, one quad at a time.
static void reference(const uint32_t* src, const float* x, float* dst, int n, int k, int bits2) {
  constexpr uint32_t mul[] = {0x229c08b7, 0x1721c301, 0x1cbe79b1, 0xef93fded};
  int words = bits2 * 4;
  std::fill_n(dst, n, 0.f);
  for (int r = 0; r < n; r += 16) {
    for (int col = 0; col < k; col += 512) {
      int count = std::min(k - col, 512) / 16;
      for (int t = 0; t < count; ++t) {
        uint32_t tile[24];
        for (int i = 0; i < words; ++i) {
          int group = i / bits2, j = i % bits2;
          int p = j < 4 ? 4 * group + j : 16 + (bits2 - 4) * group + j - 4;
          tile[i] = src[(p / 4 * count + t) * 4 + p % 4];
        }
        uint64_t window = tile[words - 1];
        int left = 0, pos = 0;
        for (int q = 0; q < 64; ++q) {
          if (left < 2 * bits2) {
            window = (window << 32) | tile[pos++];
            left += 32;
          }
          left -= 2 * bits2;
          uint32_t v = uint32_t(window >> left) * mul[q % 4];
          v += (v & 0x87878787u) * 17;
          for (int b = 0; b < 4; ++b)
            dst[r + q / 4] += (float((v >> (8 * b)) & 255) - 32347.f / 256) * x[col + 16 * t + 4 * (q % 4) + b];
        }
      }
      src += count * words;
    }
  }
}

static void expert_check(const SafetensorsIndex& idx, const mistral5::Projection& d) {
  auto& g = Gpu::get();
  const auto& w = idx.get(d.prefix + "tq_words");
  constexpr int n = 32, slots = 2;
  int k = d.k, bytes = n * k * d.bits2 / 16;
  auto weights = g.alloc(slots * bytes), x = g.alloc(slots * k * 4), y = g.alloc(slots * n * 4), ids = g.alloc(8);
  std::mt19937 rng(123);
  for (int i = 0; i < slots; i++) {
    idx.read(w, i * (w.len / 512), weights.as<char>() + i * bytes, bytes);
    ids.as<int>()[i] = 1 - i;
  }
  for (int i = 0; i < slots * k; i++) x.as<float>()[i] = (int(rng() % 3) - 1) / 64.f;
  std::string bits = std::to_string(d.bits2 * 5);
  for (int rows : {1, 2, 4, 0}) {
    std::string name = rows ? "m5_t" + bits + "_r" + std::to_string(rows) : "m5_route" + bits;
    std::fill_n(y.as<float>(), slots * n, NAN);
    auto e = g.begin();
    e->use(g.pipeline(name));
    e->buf(0, weights);
    e->buf(1, x);
    e->buf(2, y);
    if (!rows) e->buf(3, ids);
    e->val(rows ? 3 : 4, std::array<int, 2>{n, k});
    e->dispatch(n / (rows ? rows : 4), slots, 1, 32);
    e->commit_and_wait();
    for (int i = 0; i < slots; i++) {
      float expected[n];
      int expert = rows ? i : 1 - i;
      reference(weights.as<uint32_t>() + expert * bytes / 4, x.as<float>() + i * k, expected, n, k, d.bits2);
      if (!std::equal(expected, expected + n, y.as<float>() + i * n))
        throw std::runtime_error(name + " mismatch at width " + std::to_string(k));
    }
  }
  for (auto buf : {weights, x, y, ids}) g.release(buf);
  printf("T%.1f width %d passed r1/r2/r4 and reversed routing\n", d.bits2 * .5, k);
}

// Exact, non-constant binary fractions keep the two accumulation orders comparable.
static void dense_check(const SafetensorsIndex& idx) {
  auto& g = Gpu::get();
  for (auto& [key, w] : idx.all()) {
    if (!key.ends_with("wqkv_gate.tq_words") || w.shape.size() != 2) continue;
    constexpr int n = 128, k = 3072, m = 64;
    auto packed = g.alloc(n * k * 3 / 4), unpacked = g.alloc(n * k), x = g.alloc(m * k * 4);
    auto ref = g.alloc(n * m * 4), y = g.alloc(n * m * 4);
    idx.read(w, 0, packed.ptr(), packed.size);
    std::mt19937 rng(37);
    for (int i = 0; i < m; i++)
      for (int j = 0; j < k; j++) {
        float v = (int(rng() % 17) - 8) / 64.f;
        x.as<float>()[i * k + j] = v;
      }
    auto enc = g.begin();
    std::array<int, 2> shape{n, k};
    enc->use(g.pipeline("m5_unpack"));
    enc->buf(0, packed);
    enc->buf(1, unpacked);
    enc->val(2, shape);
    enc->dispatch(n / 4, 1, 1, 32);
    enc->use(g.pipeline("m5_t6"));
    enc->buf(0, packed);
    enc->buf(1, x);
    enc->buf(2, ref);
    enc->val(3, shape);
    enc->dispatch(n / 4, m, 1, 32);
    enc->commit_and_wait();
    for (auto [mode, rows] : {std::pair{0, m}, {1, m}, {2, m}, {3, m}, {1, 41}, {5, m}, {2, 41}, {2, 42}, {2, 1}}) {
      auto input = x;
      if (mode == 2) {
        input = g.alloc(rows * k * 2);
        for (int j = 0; j < k; j++)
          for (int i = 0; i < rows; i++) input.as<_Float16>()[j * rows + i] = x.as<float>()[i * k + j] / 64.f;
      }
      auto e = g.begin();
      e->use(g.pipeline(mode == 0 ? "m5_dense_vec" : mode == 3 ? "m5_mm64" : mode == 5 ? "m5_mm16k" : "m5_dense_mm"));
      e->buf(0, unpacked);
      e->buf(1, input);
      e->buf(2, y);
      if (mode == 0)
        e->val(3, shape);
      else
        e->val(3, std::array<int, 4>{n, k, rows, mode == 2});
      std::fill_n(y.as<float>(), n * m, NAN);
      if (mode == 0)
        e->dispatch(n / 4, m, 1, 32);
      else if (mode == 3)
        e->dispatch(n / 64, 1, 1, 128);
      else
        e->dispatch(n / 32, (rows + 31) / 32, 1, 32);
      e->commit_and_wait();
      if (mode == 2) g.release(input);
      for (int i = 0; i < n * m; i++) {
        if (i < n * rows ? ref.as<float>()[i] != y.as<float>()[i] : !std::isnan(y.as<float>()[i]))
          throw std::runtime_error("T6 projection mismatch, mode " + std::to_string(mode) + ", rows " + std::to_string(rows));
      }
    }
    printf("T6 decode, MM32, transposed, MM64 and partial tile passed\n");
    for (auto b : {packed, unpacked, x, ref, y}) g.release(b);
    return;
  }
  throw std::runtime_error("No T6 fixture");
}

static void transform_check() {
  auto& g = Gpu::get();
  std::mt19937 rng(44);
  for (int width : {256, 512, 1024, 4096}) {
    int k = width * 3, rows = 10;
    auto x = g.alloc(rows * k * 4), y = g.alloc(x.size), ref = g.alloc(x.size), ids = g.alloc(rows * 4),
         signs = g.alloc(rows * k / 8);
    for (int i = 0; i < rows * k; i++) x.as<float>()[i] = (int(rng() % 4097) - 2048) / 2048.f;
    for (int i = 0; i < rows * k / 32; i++) signs.as<unsigned>()[i] = rng();
    for (int i = 0; i < rows; i++) ids.as<int>()[i] = rows - 1 - i;
    for (int wide = 0; wide <= (width != 256); wide++)
      for (int mode = 0; mode < 3; mode++)
        for (int layout : {0, -1, rows}) {
          auto e = g.begin();
          for (int fast : {0, 1}) {
            e->use(g.pipeline(fast ? (wide ? "m5_wide" : "m5_fht") + std::to_string(width) : "m5_in"));
            e->buf(0, x);
            e->buf(1, signs);
            e->buf(2, fast ? y : ref);
            e->buf(3, ids);
            e->val(4, std::array<int, 4>{k, width, mode, layout});
            e->dispatch(3, rows, 1, wide && fast ? (width == 1024 ? 1024 : 512) : 256);
          }
          e->commit_and_wait();
          if (std::memcmp(y.ptr(), ref.ptr(), rows * k * (layout ? 2 : 4)))
            throw std::runtime_error("transform mismatch");
        }
    for (auto b : {x, y, ref, ids, signs}) g.release(b);
  }
  printf("Hadamard transforms passed for 4 widths and 3 layouts\n");
}

int main(int argc, char** argv) try {
  if (argc != 2 && argc != 3) return 2;
  SafetensorsIndex idx(argv[1]);
  auto all = mistral5::routed_projections(idx);
  printf("Validated %zu routed projections\n", all.size());
  if (argc == 3 && std::string(argv[2]) != "--short") return std::string(argv[2]) == "--inspect" ? 0 : 2;
  bench::GpuLock lock;
  if (!bench::GpuLock::held_by_caller() && !lock.acquire()) throw std::runtime_error("cannot acquire GPU lock");
  compile_mistral5_kernels();
  transform_check();
  for (int bits : {5, 6})
    for (int k : {768, 4096}) {
      auto it = std::find_if(all.begin(), all.end(), [&](auto& d) { return d.bits2 == bits && d.k == k; });
      if (it == all.end()) throw std::runtime_error("Missing expert fixture");
      expert_check(idx, *it);
    }
  dense_check(idx);
  return 0;
} catch (const std::exception& e) {
  fprintf(stderr, "%s\n", e.what());
  return 1;
}
