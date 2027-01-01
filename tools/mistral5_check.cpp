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

// Exact, non-constant binary fractions keep the two accumulation orders comparable.
static void dense_check(const SafetensorsIndex& idx) {
  auto& g = Gpu::get();
  for (auto& [key, w] : idx.all()) {
    if (!key.ends_with("wqkv_gate.tq_words") || w.shape.size() != 2) continue;
    constexpr int n = 128, k = 3072, m = 64;
    auto packed = g.alloc(n * k * 3 / 4), unpacked = g.alloc(n * k), x = g.alloc(m * k * 4), xt = g.alloc(m * k * 2);
    auto ref = g.alloc(n * m * 4), y = g.alloc(n * m * 4);
    idx.read(w, 0, packed.ptr(), packed.size);
    std::mt19937 rng(37);
    for (int i = 0; i < m; i++)
      for (int j = 0; j < k; j++) {
        float v = (int(rng() % 17) - 8) / 64.f;
        x.as<float>()[i * k + j] = v;
        xt.as<_Float16>()[j * m + i] = v / 64.f;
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
    for (int mode = 0; mode < 6; mode++) {
      int rows = mode == 4 ? 41 : m;
      auto e = g.begin();
      e->use(g.pipeline(mode == 0 ? "m5_dense_vec" : mode == 3 ? "m5_mm64" : mode == 5 ? "m5_mm16k" : "m5_dense_mm"));
      e->buf(0, unpacked);
      e->buf(1, mode == 2 ? xt : x);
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
        e->dispatch(n / 32, 2, 1, 32);
      e->commit_and_wait();
      for (int i = 0; i < n * m; i++) {
        if (i < n * rows ? ref.as<float>()[i] != y.as<float>()[i] : !std::isnan(y.as<float>()[i]))
          throw std::runtime_error("T6 projection mismatch, mode " + std::to_string(mode));
      }
    }
    printf("T6 decode, MM32, transposed, MM64 and partial tile passed\n");
    for (auto b : {packed, unpacked, x, xt, ref, y}) g.release(b);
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
  dense_check(idx);
  return 0;
} catch (const std::exception& e) {
  fprintf(stderr, "%s\n", e.what());
  return 1;
}
