// CPU test of the streamed-expert cache (src/model/expert_store.h): no GPU, no model. A synthetic pack of stacked Q2_0
// planes is written to a temporary folder (every byte a function of layer, plane, expert and position; planes at page-
// aligned and at odd offsets, so both the direct and the widened 16 KiB reads run), an arena in plain memory (two
// chunks), and a thread plays the GPU: it posts a pass's handshakes, then for each one writes the routing, signals the
// ready value, waits for the go and checks that every routed expert's table word points at a slot holding exactly
// that expert's bytes; it checks the same slots again just before its next ready (read-ahead must not have overwritten
// an expert in use). Cases: decode rows with next-layer predictions (good and wrong ones), verify rows with repeats,

// prefill chunks (scan lookups, every next-layer expert read ahead), a chunk seam's whole-layer wrap (the next
// chunk's layer 0 read ahead during the last layer's turn), a hot set that must survive a prompt's sweep (ARC),
// direct and widened reads, an arena of every expert (no handshakes), the statistics' sums, the layer-major
// prefill group's two pure sides: the walk's shapes at the merge gate's frozen lengths (the engine's own chunker,
// no model) and the group slots' eligibility and two-pass store-sizing decision, and the NI_EXPERT_STORE pin end
// to end: the environment variable through the live load's one parse into planned_group_world, the prediction
// `kapitsa doctor` and every pre-load fit number ask (no model, no load). Last, the PLE n-gram table's reader
// (src/model/ngram.h): rows of a GGUF table (IQ4_NL, Q8_0) equal gguf::dequantize of their blocks, and the affine
// safetensors table (two shards in one file, mapped once) decodes as MLX's affine map.
//   fn_store_test [--keep DIR]
#include "engine/engine.h"
#include "gguf/gguf.h"
#include "gguf/quant.h"
#include "model/expert_store.h"
#include "model/ngram.h"
#include "util/bf16.h"
#include "model/expert_store_test.h"
#include "loader/load_stop.h"
#include "util/log.h"
#include <nlohmann/json.hpp>
#include <fstream>

#include <fcntl.h>
#include <libproc.h>
#include <mach-o/dyld.h>
#include <poll.h>
#include <spawn.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <sys/wait.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <cfenv>
#include <chrono>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <numeric>
#include <random>
#include <string>
#include <thread>
#include <vector>

extern char** environ;

using namespace ni;
using namespace ni::q20;

namespace {

constexpr char admission_setup[] = "ADMISSION_SETUP_COMPLETE\n";
constexpr char admission_worker[] = "ADMISSION_BEFORE_WORKER_START\n";
constexpr char admission_read[] = "ADMISSION_BEFORE_READ\n";
constexpr char admission_returned[] = "ADMISSION_INVALID_CONSTRUCTOR_RETURNED\n";
constexpr char admission_constructed[] = "ADMISSION_CONSTRUCTED\n";
constexpr char admission_cold[] = "ADMISSION_COLD_WORKERS_2_READS_0\n";
constexpr char admission_bytes[] = "ADMISSION_ROUTED_BYTES_OK\n";
std::atomic<bool> admission_observing{false};
std::atomic<int> fail_stage{0}, fail_read{0}, reads_done{0};
std::atomic<const char*> truncate_before_read{nullptr};
std::atomic<int> admission_workers{0}, admission_reads{0};

template <size_t N>
void admission_mark(const char (&marker)[N]) {
  size_t done = 0;
  while (done < N - 1) {
    const ssize_t n = write(STDERR_FILENO, marker + done, N - 1 - done);
    if (n < 0 && errno == EINTR) continue;
    if (n <= 0) std::_Exit(92);
    done += size_t(n);
  }
}

struct ShutdownProbe;
std::atomic<ShutdownProbe*> shutdown_probe{nullptr};
struct ShutdownProbe {
  explicit ShutdownProbe(bool block = false) : block_first(block) { shutdown_probe = this; }
  ~ShutdownProbe() { shutdown_probe = nullptr; }
  const bool block_first;
  std::atomic<bool> first_read{false}, release_read{false}, closed{false}, returned{false}, joined{false}, pending_zero{false};
  std::atomic<int> started{0}, completed{0};
};

}

namespace ni::q20 {
void ExpertCacheTestAccess::observe(const ExpertCache& cache, Point point) {
  if (point == Point::BeforeWorkerStart && fail_stage && --fail_stage == 0) fatal("injected staging allocation failure");
  if (point == Point::BeforeRead) {
    if (const char* path = truncate_before_read.exchange(nullptr)) {
      if (truncate(path, 0)) fatal("test truncate failed");
    }
    if (fail_read && --fail_read == 0) fatal("injected initial fill failure");
  }
  if (admission_observing.load()) {
    if (point == Point::BeforeWorkerStart) {
      ++admission_workers;
      admission_mark(admission_worker);
    } else if (point == Point::BeforeRead) {
      ++admission_reads;
      admission_mark(admission_read);
    }
  }
  if (point == Point::ReadDone) ++reads_done;
  ShutdownProbe* p = shutdown_probe.load();
  if (!p) return;
  if (p->returned) fatal("shutdown test: reader callback after destruction returned");
  switch (point) {
    case Point::BeforeWorkerStart: break;
    case Point::BeforeRead:
      if (p->started.fetch_add(1) == 0 && p->block_first) {
        p->first_read = true;
        while (!p->release_read) std::this_thread::yield();
      }
      break;
    case Point::ReadDone: ++p->completed; break;
    case Point::ReadersClosed: p->closed = true; break;
    case Point::ReadersJoined:
      p->pending_zero = all_read(cache);
      p->joined = true;
      break;
  }
}
}

namespace {

int g_fail = 0;
#define CHECK(c, ...)                                   \
  do {                                                  \
    if (!(c)) {                                         \
      ++g_fail;                                         \
      fprintf(stderr, "FAIL %s:%d: ", __FILE__, __LINE__); \
      fprintf(stderr, __VA_ARGS__);                     \
      fprintf(stderr, "\n");                            \
    }                                                   \
  } while (0)

// D 512, I 256: code planes of 32 KiB per expert (two pages: read straight into the slot from page-aligned planes,
// widened to three pages from odd offsets), d planes of 4 KiB (read as they are); a slot is 7 pages
constexpr uint32_t D = 512, I = 256;

uint8_t byte_of(uint32_t l, uint32_t plane, uint32_t e, uint32_t i) {
  uint32_t h = l * 0x9E3779B1u ^ (plane + 1) * 0x85EBCA77u ^ (e + 1) * 0xC2B2AE3Du ^ i * 0x27D4EB2Fu;
  h ^= h >> 15;
  h *= 0x2C1B3C6Du;
  h ^= h >> 12;
  return uint8_t(h);
}

struct Pack {
  std::vector<std::string> files;
  std::vector<LayerSrc> layers;
  SlotLayout lay;     // Q2_0's (the six-plane packs)
  SlotPlanes planes;  // what the cache reads: lay's planes, or nine_planes()
  uint32_t E = 0;
};

// MLX affine 4-bit experts' nine planes (src/model/moe_a4.h) at D = I = 256: (w, scales, biases) of gate, up and down
// in that order; the three code planes of 32 KiB first, on pages 0, 2 and 4, then the six scale / bias planes of 2 KiB
// back to back; a slot of 7 pages
SlotPlanes nine_planes() {
  SlotPlanes q;
  q.n = 9;
  const uint32_t cb = 256 * 256 / 2, sb = 256 * 256 / 32;
  for (uint32_t m = 0; m < 3; ++m) {
    q.at[3 * m] = m * cb, q.len[3 * m] = cb;
    for (uint32_t j = 1; j < 3; ++j) q.at[3 * m + j] = 3 * cb + (2 * m + j - 1) * sb, q.len[3 * m + j] = sb;
  }
  q.bytes = (3 * cb + 6 * sb + 16383) / 16384 * 16384;
  return q;
}

// MLX affine experts' nine planes at D = I = 256 in moe_a4's slot layout for gate / up of (bg, gg) and down of (bd, gd):
// the three code planes each from a page boundary, then the six scale / bias planes back to back. bytes: at least the
// layout's (a slot sized for the largest layer of a mixed pack)
SlotPlanes affine_planes(uint32_t bg, uint32_t gg, uint32_t bd, uint32_t gd, uint32_t bytes = 0) {
  SlotPlanes q;
  q.n = 9;
  uint32_t at = 0;
  for (uint32_t m = 0; m < 3; ++m) {
    q.at[3 * m] = at, q.len[3 * m] = 256 * 256 / 8 * (m == 2 ? bd : bg);
    at += (q.len[3 * m] + 16383) / 16384 * 16384;
  }
  for (uint32_t m = 0; m < 3; ++m)
    for (uint32_t j = 1; j < 3; ++j) {
      q.at[3 * m + j] = at, q.len[3 * m + j] = 256 * 256 / (m == 2 ? gd : gg) * 2;
      at += q.len[3 * m + j];
    }
  q.bytes = std::max(bytes, (at + 16383) / 16384 * 16384);
  return q;
}

// L layers in two files: in file 0 each plane starts on a page (aligned); in file 1 at an odd offset (widened reads).
// The six Q2_0 planes of slot_layout(D, I), or any other planes (names: the two files' base names). per_layer: layer l's
// own planes per_layer[l % size] (LayerSrc::planes; the same n and bytes as planes)
Pack make_pack(const std::string& dir, uint32_t L, uint32_t E, const SlotPlanes* planes = nullptr,
               const char* const* names = nullptr, const std::vector<SlotPlanes>* per_layer = nullptr) {
  Pack p;
  p.E = E;
  p.lay = slot_layout(D, I);
  p.planes = planes ? *planes : SlotPlanes(p.lay);
  const uint32_t n = p.planes.n;
  p.files = {dir + "/" + (names ? names[0] : "a.safetensors"), dir + "/" + (names ? names[1] : "b.safetensors")};
  uint64_t end[2] = {16384, 16384 + 777};
  std::vector<std::vector<uint8_t>> img(2);
  for (uint32_t l = 0; l < L; ++l) {
    LayerSrc s;
    if (per_layer) s.planes = (*per_layer)[l % per_layer->size()];
    const uint32_t* len = per_layer ? s.planes.len : p.planes.len;
    const int f = int(l % 2);
    for (uint32_t j = 0; j < n; ++j) {
      PlaneSrc& pl = s.p[j];
      pl.file = f;
      if (f == 0) end[0] = (end[0] + 16383) / 16384 * 16384;
      else end[1] += 13;  // keep it odd
      pl.off = end[f];
      pl.stride = len[j];
      pl.len = len[j];
      end[f] += uint64_t(len[j]) * E;
      std::vector<uint8_t>& b = img[size_t(f)];
      if (b.size() < end[f]) b.resize(end[f]);
      for (uint32_t e = 0; e < E; ++e)
        for (uint32_t i = 0; i < len[j]; ++i) b[pl.off + uint64_t(e) * len[j] + i] = byte_of(l, j, e, i);
    }
    p.layers.push_back(s);
  }
  for (int f = 0; f < 2; ++f) {
    FILE* fp = fopen(p.files[size_t(f)].c_str(), "wb");
    if (!fp || fwrite(img[size_t(f)].data(), 1, img[size_t(f)].size(), fp) != img[size_t(f)].size()) fatal("write failed");
    fclose(fp);
  }
  return p;
}

// the arena in plain memory, two chunks
struct Arena {
  std::vector<uint8_t*> mem;
  ExpertCache::Memory m;
  std::vector<uint32_t> table;
  Arena(const SlotPlanes& lay, uint32_t nslots, uint32_t L, uint32_t E) {
    const uint32_t per = (nslots + 1) / 2;
    for (int c = 0; c < 2; ++c) {
      void* p = nullptr;
      if (posix_memalign(&p, 16384, size_t(per) * lay.bytes)) fatal("out of memory");
      std::memset(p, 0xEE, size_t(per) * lay.bytes);
      mem.push_back(static_cast<uint8_t*>(p));
      m.chunk[c] = mem.back();
    }
    m.per_chunk = per;
    table.assign(size_t(L) * E, 0);
    m.table = table.data();
  }
  ~Arena() {
    for (uint8_t* p : mem) free(p);
  }
};

// the slot a table word names, as the kernels compute it
const uint8_t* slot_bytes(const Arena& a, const SlotLayout& lay, uint32_t w) {
  const uint32_t c = w >> 28, page = w & 0x0FFFFFFFu;
  return a.m.chunk[c] + size_t(page) * 16384;
}

bool expert_ok(const Arena& a, const SlotPlanes& lay, uint32_t l, uint32_t e, uint32_t E) {
  const uint32_t w = a.m.table[size_t(l) * E + e];
  const uint8_t* s = a.m.chunk[w >> 28] + size_t(w & 0x0FFFFFFFu) * 16384;
  if ((w & 0x0FFFFFFFu) % (lay.bytes / 16384)) return false;  // a slot starts on a slot boundary
  for (uint32_t j = 0; j < lay.n; ++j)
    for (uint32_t i = 0; i < lay.len[j]; i += 97)
      if (s[lay.at[j] + i] != byte_of(l, j, e, i)) return false;
  for (uint32_t j = 0; j < lay.n; ++j)  // the last byte of each plane too
    if (s[lay.at[j] + lay.len[j] - 1] != byte_of(l, j, e, lay.len[j] - 1)) return false;
  return true;
}

struct Event {
  std::atomic<uint64_t> v{0};
  ExpertCache::Sync sync() {
    return ExpertCache::Sync{[this] { return v.load(std::memory_order_acquire); },
                             [this](uint64_t x) { v.store(x, std::memory_order_release); }};
  }
};

// one handshake as the GPU sees it
struct Step {
  int layer = 0;
  std::vector<uint32_t> ids, pred;
  int pred_layer = -1;
  bool pred_all = false, scan = false;
  int pred_floor = -1;
};

// Posts the steps (as an encoder would, a pass at a time), then plays the GPU through them; returns the checks failed
int run_pass(ExpertCache& c, Event& ev, const Arena& a, const SlotPlanes& lay_all, uint64_t& value,
             const std::vector<Step>& steps, std::mt19937& rng, const std::vector<LayerSrc>* src = nullptr) {
  // layer l's planes: its own (LayerSrc::planes) when it has them
  const auto lay_of = [&](uint32_t l) -> const SlotPlanes& {
    return src && (*src)[l].planes.n ? (*src)[l].planes : lay_all;
  };
  int bad = 0;
  std::vector<ExpertCache::Req> rs(steps.size());
  for (size_t i = 0; i < steps.size(); ++i) {
    ExpertCache::Req& r = rs[i];
    r.layer = steps[i].layer;
    r.ids = steps[i].ids.data();
    r.n = uint32_t(steps[i].ids.size());
    r.pred = steps[i].pred.empty() ? nullptr : steps[i].pred.data();
    r.npred = uint32_t(steps[i].pred.size());
    r.pred_layer = steps[i].pred_layer;
    r.pred_all = steps[i].pred_all;
    r.scan = steps[i].scan;
    r.pred_floor = steps[i].pred_floor;
    r.ready = ++value;
    r.go = ++value;
    c.post(r);
  }
  std::vector<std::pair<int, uint32_t>> in_use;
  for (size_t i = 0; i < steps.size(); ++i) {
    // the experts of the previous handshake are still intact (no read-ahead overwrote them before this ready)
    for (auto [l, e] : in_use)
      if (!expert_ok(a, lay_of(uint32_t(l)), uint32_t(l), e, c.experts())) ++bad;
    in_use.clear();
    ev.v.store(rs[i].ready, std::memory_order_release);
    while (ev.v.load(std::memory_order_acquire) < rs[i].go) std::this_thread::yield();
    for (uint32_t e : steps[i].ids) {
      if (!expert_ok(a, lay_of(uint32_t(steps[i].layer)), uint32_t(steps[i].layer), e, c.experts())) ++bad;
      in_use.push_back({steps[i].layer, e});
    }
    if (rng() % 4 == 0) std::this_thread::sleep_for(std::chrono::microseconds(rng() % 300));  // let read-ahead land
  }
  for (auto [l, e] : in_use)
    if (!expert_ok(a, lay_of(uint32_t(l)), uint32_t(l), e, c.experts())) ++bad;
  return bad;
}

// Hard-sync of the turn thread (#512): serve() signals go before its read-ahead admit loop (expert_store.cpp), so
// run_pass can return while admits are still in flight, and a check that reads the replacement bookkeeping (slots,
// per-layer counts, residency) races the loop still writing it. An empty handshake drains it: the turn thread serves
// requests in order, so this go proves the previous request's serve() returned, admits included. Nothing moves
// between here and the next post, so a check after a quiesce reads one settled state on both of its sides.
void quiesce(ExpertCache& c, Event& ev, uint64_t& value) {
  ExpertCache::Req r;
  r.layer = 0;
  r.ready = ++value;
  r.go = ++value;
  c.post(r);
  ev.v.store(r.ready, std::memory_order_release);
  while (ev.v.load(std::memory_order_acquire) < r.go) std::this_thread::yield();
}

std::vector<uint32_t> topk(std::mt19937& rng, uint32_t E, uint32_t k, const std::vector<uint32_t>* hot = nullptr) {
  std::vector<uint32_t> v;
  while (v.size() < k) {
    const uint32_t e = hot && rng() % 8 ? (*hot)[rng() % hot->size()] : uint32_t(rng() % E);
    if (std::find(v.begin(), v.end(), e) == v.end()) v.push_back(e);
  }
  return v;
}

// cross_step: the window is one step of a pass whose read-ahead crosses the step boundary (the admit lands in the
// next step's window), so the routed-of-read-ahead invariant holds over the caller's whole accumulation, not here.
void check_sums(const StoreStats& s, const char* what, bool cross_step = false) {
  CHECK(s.hits + s.late + s.misses == s.lookups, "%s: hits %llu + late %llu + misses %llu != lookups %llu", what,
        (unsigned long long)s.hits, (unsigned long long)s.late, (unsigned long long)s.misses,
        (unsigned long long)s.lookups);
  if (!cross_step)
    CHECK(s.prefetch_used <= s.prefetches, "%s: %llu read-ahead experts routed of %llu read ahead", what,
          (unsigned long long)s.prefetch_used, (unsigned long long)s.prefetches);
}

// The settled available memory (q20::settle_available): a process that just exited frees its pages a while later
void case_settle() {
  const size_t GB = 1000000000ull, head = size_t(4) << 30, want = size_t(29.9 * GB), grow = size_t(500) << 20;
  int t = 0, calls = 0;
  auto run = [&](int wait, std::function<size_t(int)> f) {
    t = calls = 0;
    return settle_available(want, head, wait, 250, 3000, grow, [&](int ms) { t += ms, ++calls; return f(t); });
  };
  // freed all at once 2.5 s in (2 GB available before, 38 GB after): waits 2.5 s, then the whole budget, no more
  SettledAvail r = run(10000, [&](int at) { return at >= 2500 ? size_t(38 * GB) : size_t(2 * GB); });
  CHECK(r.first == size_t(2 * GB) && r.avail == size_t(38 * GB) && r.waited_ms == 2500 && calls == 11,
        "settle: freed %zu -> %zu after %d ms, %d samples", r.first, r.avail, r.waited_ms, calls);
  CHECK(auto_store_headroom(size_t(48) << 30) == head && auto_store_headroom(size_t(128) << 30) == (size_t(128) << 30) / 12,
        "settle: headroom");
  // freed a little at a time (1 GB a second up to 30 GB): follows it while it grows, then 3 s flat
  r = run(60000, [&](int at) { return std::min(size_t(30 * GB), size_t(2 * GB) + size_t(at / 1000) * GB); });
  CHECK(r.avail == size_t(30 * GB) && r.waited_ms == 28000 + 3000, "settle: gradual %zu after %d ms", r.avail, r.waited_ms);
  // ... but no longer than the whole wait
  r = run(10000, [&](int at) { return size_t(2 * GB) + size_t(at / 1000) * GB; });
  CHECK(r.avail == size_t(12 * GB) && r.waited_ms == 10000, "settle: capped %zu after %d ms", r.avail, r.waited_ms);
  // enough at once: one sample, no wait
  r = run(10000, [&](int) { return size_t(40 * GB); });
  CHECK(r.waited_ms == 0 && calls == 1 && r.avail == size_t(40 * GB), "settle: enough %d ms %d samples", r.waited_ms, calls);
  // another model resident (13 GB available, for good): 3 s flat, keeps 13 GB, so the guard still binds
  r = run(10000, [&](int) { return size_t(13 * GB); });
  CHECK(r.waited_ms == 3000 && calls == 13 && r.avail == size_t(13 * GB), "settle: resident %d ms %d samples", r.waited_ms,
        calls);
  // small wobbles (under 0.5 GB) do not restart the flat stretch; the largest sample is kept
  r = run(10000, [&](int at) { return size_t(13 * GB) + (at % 500 ? size_t(100) << 20 : 0); });
  CHECK(r.waited_ms == 3000 && r.avail == size_t(13 * GB) + (size_t(100) << 20), "settle: wobble %d ms %zu", r.waited_ms,
        r.avail);
  // unknown (0) or no wait allowed: one sample
  r = run(10000, [&](int) { return size_t(0); });
  CHECK(r.avail == 0 && r.waited_ms == 0 && calls == 1, "settle: unknown");
  r = run(0, [&](int) { return size_t(2 * GB); });
  CHECK(r.avail == size_t(2 * GB) && r.waited_ms == 0 && calls == 1, "settle: NI_EXPERT_SETTLE_MS=0");
}

// The automatic store size (q20::auto_store_size) with Flash-Next's numbers on a 48 GB Mac: 24576 experts of 1.39 MB
// (34.2 GB), the budget leaving 29.9 GB, 5.3 GB of GPU memory in use, a 1.5 GB reserve.
void case_auto_size() {
  const size_t GB = 1000000000ull, slot = 1392640, ram = size_t(48) << 30;
  AutoStoreIn in;
  in.all = 24576 * slot, in.least = 3 * 512 * slot, in.left = size_t(29.9 * GB), in.used = size_t(5.3 * GB);
  in.keep = size_t(1.5 * GB), in.ram = ram, in.avail = size_t(40 * GB), in.cap = 0;
  AutoStore r = auto_store_size(in);  // Apple10: no cap, nothing else resident -> what the budget leaves
  CHECK(r.why == AutoStoreWhy::Budget && r.bytes == in.left, "auto: M5 budget %zu why %d", r.bytes, int(r.why));
  CHECK(r.headroom == size_t(4) << 30, "auto: headroom %zu", r.headroom);
  in.cap = 0.40;  // before Apple10: 40% of 48 GiB = 20.6 GB less used and reserve -> 13.8 GB
  r = auto_store_size(in);
  CHECK(r.why == AutoStoreWhy::Cap && r.bytes == size_t(0.40 * double(ram)) - in.used - in.keep, "auto: cap %zu",
        r.bytes);
  in.cap = 0, in.avail = size_t(13 * GB);  // a 17.8 GB model resident: 13 GB available -> 8.7 GB
  r = auto_store_size(in);
  CHECK(r.why == AutoStoreWhy::Avail && r.bytes == in.avail - (size_t(4) << 30), "auto: avail %zu", r.bytes);
  in.avail = size_t(5 * GB);  // nearly nothing available: no less than three layers' experts
  r = auto_store_size(in);
  CHECK(r.why == AutoStoreWhy::Avail && r.bytes == in.least, "auto: least %zu", r.bytes);
  in.avail = 0;  // unknown: the guard is off
  r = auto_store_size(in);
  CHECK(r.why == AutoStoreWhy::Budget && r.bytes == in.left, "auto: avail unknown %zu", r.bytes);
  in.left = size_t(60 * GB), in.avail = size_t(70 * GB), in.cap = 0.40;  // a 96 GB-class budget: every expert,
  r = auto_store_size(in);                                               // the cap never applies to a full store
  CHECK(r.why == AutoStoreWhy::All && r.bytes == in.all, "auto: all %zu why %d", r.bytes, int(r.why));
  in.avail = size_t(30 * GB);  // ... unless memory is short: then the store streams, and the cap applies again
  r = auto_store_size(in);
  CHECK(r.bytes < in.all && r.why == AutoStoreWhy::Cap, "auto: all, short memory %zu why %d", r.bytes, int(r.why));
  in.ram = size_t(128) << 30, in.cap = 0.40;
  r = auto_store_size(in);
  CHECK(r.headroom == (size_t(128) << 30) / 12 && r.why == AutoStoreWhy::Avail, "auto: 128 GB headroom %zu why %d",
        r.headroom, int(r.why));
  // the KV reserve (STOREFIX): the avail guard also keeps room for the KV caches the conversations to come allocate
  // out of the same available memory — a 26-28 GB store beside 30-32 GB available aborted (max_pressure=4) once a
  // 32K window's KV and the tree's RSS grew into the 4 GB headroom
  in = AutoStoreIn{};
  in.all = 24576 * slot, in.least = 3 * 512 * slot, in.left = size_t(29.9 * GB), in.used = size_t(5.3 * GB);
  in.keep = size_t(1.5 * GB), in.ram = ram, in.cap = 0, in.avail = size_t(32 * GB);
  const size_t per = 65536;  // a KV position's bytes (Flash-Next's scale)
  in.kv = per * 4096;  // a 4K window
  r = auto_store_size(in);
  CHECK(r.why == AutoStoreWhy::Avail && r.bytes == in.avail - (size_t(4) << 30) - in.kv &&
            r.bytes <= in.avail - (size_t(4) << 30) - in.kv,
        "auto: kv w4k %zu", r.bytes);
  in.kv = per * 32768;  // a 32K window
  r = auto_store_size(in);
  CHECK(r.why == AutoStoreWhy::Avail && r.bytes == in.avail - (size_t(4) << 30) - in.kv &&
            r.bytes <= in.avail - (size_t(4) << 30) - in.kv,
        "auto: kv w32k %zu", r.bytes);
  in.kv = size_t(40 * GB);  // a reserve beyond the sample: no less than three layers' experts
  r = auto_store_size(in);
  CHECK(r.why == AutoStoreWhy::Avail && r.bytes == in.least, "auto: kv least %zu", r.bytes);
  // the reserve's positions: the plan's — min(planned context, the 32K keep window) times the slots — and, without a
  // plan, the default budget's keep window; NI_EXPERT_KV_POS overrides with an explicit total, 0 = the pre-fix size,
  // a bad value warned and ignored (the planned count kept)
  unsetenv("NI_EXPERT_KV_POS");
  CHECK(auto_store_kv(1000, 0, 0) == 1000 * 16384, "auto: kv positions no plan");
  CHECK(auto_store_kv(1000, 4096, 1) == 1000 * 4096, "auto: kv positions planned 4k");
  CHECK(auto_store_kv(1000, 32768, 2) == 1000 * 32768 * 2, "auto: kv positions planned 32k two slots");
  CHECK(auto_store_kv(1000, 131072, 1) == 1000 * 32768, "auto: kv positions planned past the window");
  setenv("NI_EXPERT_KV_POS", "32768", 1);
  CHECK(auto_store_kv(1000, 4096, 2) == 1000 * 32768, "auto: kv positions 32768 overrides the plan");
  setenv("NI_EXPERT_KV_POS", "0", 1);
  CHECK(auto_store_kv(1000, 32768, 2) == 0, "auto: kv positions 0");
  setenv("NI_EXPERT_KV_POS", "-3", 1);
  CHECK(auto_store_kv(1000, 4096, 1) == 1000 * 4096, "auto: kv positions negative ignored");
  unsetenv("NI_EXPERT_KV_POS");
  // the share path (src/cluster/stage.cpp load_share): a stage holds two 32K-token conversations and builds its
  // Qwen4Exp on that plan (planned context 32768, two slots), so on a Mac where the system's available memory binds
  // before the budget the guard reserves the KV term `keep` subtracts from the budget as well
  in.kv = auto_store_kv(per, 32768, 2);
  CHECK(in.kv == per * 65536, "auto: share kv %zu", in.kv);
  r = auto_store_size(in);
  CHECK(r.why == AutoStoreWhy::Avail && r.bytes == in.avail - (size_t(4) << 30) - in.kv, "auto: share avail %zu",
        r.bytes);
  // the reason line (the engine's log and kapitsa doctor print it) and its JSON name, one per reason
  in = AutoStoreIn{};
  in.all = 24576 * slot, in.least = 3 * 512 * slot, in.left = size_t(29.9 * GB), in.used = size_t(5.3 * GB);
  in.keep = size_t(1.5 * GB), in.ram = ram, in.avail = size_t(40 * GB), in.cap = 0;
  r = auto_store_size(in);
  std::string t = auto_store_reason(r, in);
  CHECK(t == "29.9 GB of the 34.2 GB of experts, what the budget leaves (no RAM-share cap on this chip; the process's "
             "GPU memory 68% of the RAM)",
        "auto: budget text '%s'", t.c_str());
  CHECK(!strcmp(auto_store_why_name(r.why), "budget"), "auto: budget name");
  in.cap = 0.40, r = auto_store_size(in), t = auto_store_reason(r, in);
  CHECK(t.rfind("13.8 GB rather than the 29.9 GB the budget leaves (the process's GPU memory within 40% of the RAM", 0) == 0 &&
            !strcmp(auto_store_why_name(r.why), "ram_share_cap"),
        "auto: cap text '%s'", t.c_str());
  in.cap = 0, in.avail = size_t(13 * GB), r = auto_store_size(in), t = auto_store_reason(r, in);
  CHECK(t == "8.7 GB rather than the 29.9 GB the budget leaves (the system's available memory 13.0 GB less 4.3 GB "
             "headroom: other processes hold the rest)" &&
            !strcmp(auto_store_why_name(r.why), "available_memory"),
        "auto: avail text '%s'", t.c_str());
  in.kv = size_t(2.1 * GB), r = auto_store_size(in), t = auto_store_reason(r, in);
  CHECK(t == "6.6 GB rather than the 29.9 GB the budget leaves (the system's available memory 13.0 GB less 4.3 GB "
             "headroom and 2.1 GB of KV caches to come: other processes hold the rest)",
        "auto: kv text '%s'", t.c_str());
  in.kv = 0;
  in.avail = 0, in.left = size_t(60 * GB), r = auto_store_size(in), t = auto_store_reason(r, in);
  CHECK(t == "all 34.2 GB of experts fit the 60.0 GB the budget leaves: resident, no SSD reads" &&
            !strcmp(auto_store_why_name(r.why), "all"),
        "auto: all text '%s'", t.c_str());
  // the short line (doctor's styled view, after "expert store: "): within 100 characters for every reason, even with
  // 999.9 GB figures and a 100% cap, so the row fits 120 columns unclipped
  t = auto_store_short(r, in);
  CHECK(t == "all 34.2 GB of experts resident, no SSD reads", "auto: all short '%s'", t.c_str());
  in.left = size_t(29.9 * GB), in.avail = size_t(13 * GB), r = auto_store_size(in), t = auto_store_short(r, in);
  CHECK(t == "8.7 GB, not the 29.9 GB the budget leaves: 13.0 GB available less 4.3 headroom", "auto: avail short '%s'",
        t.c_str());
  in.kv = size_t(2.1 * GB), r = auto_store_size(in), t = auto_store_short(r, in);
  CHECK(t == "6.6 GB, not the 29.9 GB the budget leaves: 13.0 GB available less 4.3 headroom and 2.1 KV",
        "auto: kv short '%s'", t.c_str());
  in.kv = 0;
  for (AutoStoreWhy w : {AutoStoreWhy::All, AutoStoreWhy::Budget, AutoStoreWhy::Avail, AutoStoreWhy::Cap,
                         AutoStoreWhy::Pinned}) {
    AutoStoreIn big;
    big.all = big.left = big.avail = big.ram = size_t(999.9 * GB), big.cap = 1.0;
    AutoStore b;
    b.bytes = b.headroom = size_t(999.9 * GB), b.why = w;
    const std::string sh = auto_store_short(b, big), lg = auto_store_reason(b, big);
    CHECK(sh.size() <= 100 && sh.size() < lg.size(), "auto: short %s %zu chars: '%s'", auto_store_why_name(w),
          sh.size(), sh.c_str());
  }
  printf("auto store size: ok\n");
}

void case_decode(const Pack& p, bool direct) {
  const uint32_t L = uint32_t(p.layers.size()), E = p.E, k = 8;
  const uint32_t nslots = 3 * E + 17;  // well below the L * E experts: evictions on most turns
  Arena a(p.lay, nslots, L, E);
  Event ev;
  ExpertCache::Options o;
  o.readers = 6;
  o.direct = direct;
  ExpertCache c(p.files, p.layers, E, p.lay, nslots, a.m, ev.sync(), o);
  CHECK(!c.complete(), "decode: complete");
  std::mt19937 rng(direct ? 7 : 3);
  uint64_t value = 0;
  int bad = 0;
  for (int pass = 0; pass < 60; ++pass) {
    // a pass: every layer's top-k, predicted from the layer before (6 of 8 right, or all wrong on odd passes)
    std::vector<Step> steps(L);
    std::vector<std::vector<uint32_t>> ids(L);
    for (uint32_t l = 0; l < L; ++l) ids[l] = topk(rng, E, k);
    for (uint32_t l = 0; l < L; ++l) {
      steps[l].layer = int(l);
      steps[l].ids = ids[l];
      if (l + 1 < L) {
        steps[l].pred_layer = int(l + 1);
        steps[l].pred = pass % 2 ? topk(rng, E, k) : ids[l + 1];
        if (pass % 2 == 0)
          for (int j = 0; j < 2; ++j) steps[l].pred[size_t(j)] = uint32_t(rng() % E);
      }
    }
    bad += run_pass(c, ev, a, p.lay, value, steps, rng);
  }
  const StoreStats s = c.stats();
  const char* mode = direct ? "all as they are" : "aligned direct, others widened";
  CHECK(bad == 0, "decode (%s reads): %d experts not in their slots", mode, bad);
  CHECK(s.handshakes == 60 * L, "decode: %llu handshakes", (unsigned long long)s.handshakes);
  CHECK(s.prefetches > 0 && s.prefetch_used > 0, "decode: no read-ahead used (%llu, %llu)",
        (unsigned long long)s.prefetches, (unsigned long long)s.prefetch_used);
  CHECK(s.evictions > 0, "decode: no evictions");
  check_sums(s, "decode");
  printf("decode, %s reads: %llu turns, %llu lookups: %llu hits, %llu read ahead (waited for), %llu misses; %llu read "
         "ahead, %llu of them routed; %llu evictions; %.1f MB read; stall %.3f ms a turn\n",
         mode, (unsigned long long)s.handshakes, (unsigned long long)s.lookups,
         (unsigned long long)s.hits, (unsigned long long)s.late, (unsigned long long)s.misses,
         (unsigned long long)s.prefetches, (unsigned long long)s.prefetch_used, (unsigned long long)s.evictions,
         s.bytes / 1e6, s.stall_ms / double(std::max<uint64_t>(1, s.handshakes)));
}

void case_verify_prefill(const Pack& p) {
  const uint32_t L = uint32_t(p.layers.size()), E = p.E, k = 8;
  const uint32_t nslots = 3 * E;  // the minimum: a prefill layer pins all E, its read-ahead takes E more
  Arena a(p.lay, nslots, L, E);
  Event ev;
  ExpertCache::Options o;
  o.readers = 4;
  ExpertCache c(p.files, p.layers, E, p.lay, nslots, a.m, ev.sync(), o);
  std::mt19937 rng(11);
  uint64_t value = 0;
  int bad = 0;
  for (int pass = 0; pass < 12; ++pass) {
    std::vector<Step> steps(L);
    for (uint32_t l = 0; l < L; ++l) {
      Step& s = steps[l];
      s.layer = int(l);
      if (pass % 3 == 2) {
        // a prefill chunk: 96 rows of top-k (most experts), every expert of the next layer read ahead
        for (int r = 0; r < 96; ++r)
          for (uint32_t e : topk(rng, E, k)) s.ids.push_back(e);
        s.scan = true;
        s.pred_all = l + 1 < L;
        s.pred_layer = l + 1 < L ? int(l + 1) : -1;
      } else {
        // a verify window of 4 rows sharing experts (repeats in the ids)
        const std::vector<uint32_t> pool = topk(rng, E, 12);
        for (int r = 0; r < 4; ++r)
          for (uint32_t e : topk(rng, E, k, &pool)) s.ids.push_back(e);
        if (l + 1 < L) {
          s.pred_layer = int(l + 1);
          for (int r = 0; r < 4; ++r)
            for (uint32_t e : topk(rng, E, k)) s.pred.push_back(e);
        }
      }
    }
    bad += run_pass(c, ev, a, p.lay, value, steps, rng);
  }
  const StoreStats s = c.stats();
  CHECK(bad == 0, "verify / prefill: %d experts not in their slots", bad);
  check_sums(s, "verify / prefill");
  printf("verify and prefill passes, %u slots: %llu turns, %llu lookups, %llu misses, %llu read ahead, %llu "
         "evictions\n",
         nslots, (unsigned long long)s.handshakes, (unsigned long long)s.lookups, (unsigned long long)s.misses,
         (unsigned long long)s.prefetches, (unsigned long long)s.evictions);
}

// Nine planes an expert (MLX affine 4-bit, src/model/moe_a4.h's slot layout at D = I = 256): decode passes of top-16
// with predictions, then prefill chunks (scan, every next-layer expert read ahead), in the minimum arena of 3 E slots;
// every routed expert's nine planes must be in its slot, at its offsets, and stay there while in use. With layers in
// their own layouts (a mixed 3- / 4-bit pack: LayerSrc::planes), each at its layer's offsets.
void case_nine(const Pack& p, const char* what = "nine planes") {
  const uint32_t L = uint32_t(p.layers.size()), E = p.E, k = 16;
  const uint32_t nslots = 3 * E;
  Arena a(p.planes, nslots, L, E);
  Event ev;
  ExpertCache::Options o;
  o.readers = 5;
  ExpertCache c(p.files, p.layers, E, p.planes, nslots, a.m, ev.sync(), o);
  CHECK(!c.complete(), "%s: complete", what);
  std::mt19937 rng(19);
  uint64_t value = 0;
  int bad = 0;
  for (int pass = 0; pass < 30; ++pass) {
    std::vector<Step> steps(L);
    std::vector<std::vector<uint32_t>> ids(L);
    for (uint32_t l = 0; l < L; ++l) ids[l] = topk(rng, E, k);
    for (uint32_t l = 0; l < L; ++l) {
      Step& s = steps[l];
      s.layer = int(l);
      if (pass % 5 == 4) {  // a prefill chunk of 64 rows
        for (int r = 0; r < 64; ++r)
          for (uint32_t e : topk(rng, E, k)) s.ids.push_back(e);
        s.scan = true;
        s.pred_all = l + 1 < L;
        s.pred_layer = l + 1 < L ? int(l + 1) : -1;
      } else {
        s.ids = ids[l];
        if (l + 1 < L) {
          s.pred_layer = int(l + 1);
          s.pred = ids[l + 1];
          for (int j = 0; j < 3; ++j) s.pred[size_t(j)] = uint32_t(rng() % E);
        }
      }
    }
    bad += run_pass(c, ev, a, p.planes, value, steps, rng, &p.layers);
  }
  const StoreStats s = c.stats();
  CHECK(bad == 0, "%s: %d experts not in their slots", what, bad);
  CHECK(s.evictions > 0 && s.misses > 0 && s.prefetch_used > 0, "%s: evictions %llu, misses %llu, read ahead "
        "and routed %llu", what, (unsigned long long)s.evictions, (unsigned long long)s.misses,
        (unsigned long long)s.prefetch_used);
  check_sums(s, what);
  printf("%s (slot of %u pages), %u slots: %llu turns, %llu lookups, %llu misses, %llu read ahead (%llu routed), "
         "%llu evictions, %.1f MB read\n",
         what, p.planes.bytes / 16384, nslots, (unsigned long long)s.handshakes, (unsigned long long)s.lookups,
         (unsigned long long)s.misses, (unsigned long long)s.prefetches, (unsigned long long)s.prefetch_used,
         (unsigned long long)s.evictions, s.bytes / 1e6);
}

// One layer's stacked view is shared by every turn. Include a hit after another layer overwrote the
// same indices and enough misses to cross the arena's buffer boundary and evict earlier slots.
void case_stacked(const Pack& p) {
  const uint32_t E = p.E, L = uint32_t(p.layers.size()), nslots = 3 * E;
  Arena a(p.planes, nslots, L, E);
  Event ev;
  std::vector<uint8_t> scratch(size_t(E) * p.planes.bytes, 0xA5), expected = scratch;
  ExpertCache::Options o;
  o.fill = false;
  o.stacked = scratch;
  ExpertCache c(p.files, p.layers, E, p.planes, nslots, a.m, ev.sync(), o);
  uint64_t value = 0;
  auto turn = [&](uint32_t l, const std::vector<uint32_t>& ids) {
    ExpertCache::Req r;
    r.layer = int(l);
    r.ids = ids.data();
    r.n = uint32_t(ids.size());
    r.ready = ++value;
    r.go = ++value;
    c.post(r);
    ev.v.store(r.ready, std::memory_order_release);
    while (ev.v.load(std::memory_order_acquire) < r.go) std::this_thread::yield();
    for (uint32_t e : ids)
      for (uint32_t j = 0; j < p.planes.n; ++j) {
        const size_t off = size_t(E) * p.planes.at[j] + size_t(e) * p.planes.len[j];
        for (uint32_t i = 0; i < p.planes.len[j]; ++i) expected[off + i] = byte_of(l, j, e, i);
      }
    CHECK(scratch == expected, "stacked layer %u: wrong bytes or a write outside the routed planes", l);
  };
  turn(0, {0, E - 1, 0});
  turn(1, {0, E - 1});
  turn(0, {0, 0});
  CHECK(c.stats().hits == 1 && c.stats().misses == 4, "stacked: duplicate ids or cache hit counted incorrectly");
  std::vector<uint32_t> all(E);
  std::iota(all.begin(), all.end(), 0u);
  for (uint32_t l = 0; l < L; ++l) turn(l, all);
  const auto s = c.stats();
  CHECK(s.evictions > 0, "stacked: no eviction");
  auto rejected = [&](uint32_t slots, std::span<uint8_t> bytes) {
    FatalRecovery recover;
    Arena b(p.planes, slots, L, E);
    Event e;
    ExpertCache::Options bad;
    bad.stacked = bytes;
    try {
      ExpertCache cache(p.files, p.layers, E, p.planes, slots, b.m, e.sync(), bad);
    } catch (const FatalError& ex) {
      return std::string(ex.what()).find("stacked") != std::string::npos;
    }
    return false;
  };
  CHECK(rejected(nslots, o.stacked.first(scratch.size() - 1)), "stacked: short span accepted");
  CHECK(rejected(L * E, scratch), "stacked: complete cache accepted span");
  printf("stacked planes: %llu hits, %llu misses, %llu evictions, two guard cases\n",
         (unsigned long long)s.hits, (unsigned long long)s.misses, (unsigned long long)s.evictions);
}

// Layouts the constructor refuses, each with its own message: planes that overlap in the slot (the store's or a
// layer's), a plane empty or past the slot, a store of 0 or more than kMaxPlanes planes, a layer whose plane count or
// slot size differs from the store's, and a layer whose sources do not match its planes. p: a pack of nine planes.
void case_layout_rejected(const Pack& p) {
  FatalRecovery recover;
  const uint32_t L = uint32_t(p.layers.size()), E = p.E;
  int cases = 0;
  const auto expect = [&](const char* what, const SlotPlanes& lay, const std::vector<LayerSrc>& layers,
                          const char* message) {
    ++cases;
    Arena a(p.planes, 3 * E, L, E);
    Event ev;
    std::string got = "(constructed)";
    try {
      ExpertCache c(p.files, layers, E, lay, 3 * E, a.m, ev.sync(), ExpertCache::Options{});
    } catch (const FatalError& e) {
      got = e.what();
    }
    CHECK(got.find(message) != std::string::npos, "%s: expected \"%s\", got \"%s\"", what, message, got.c_str());
  };
  const auto with_layer = [&](uint32_t l, const SlotPlanes& q) {
    std::vector<LayerSrc> v = p.layers;
    v[l].planes = q;
    return v;
  };
  SlotPlanes q = p.planes;
  q.at[8] = q.at[7] + q.len[7] - 1;  // the last plane's first byte is plane 7's last
  expect("store planes overlapping", q, p.layers, "planes 7 and 8 overlap in the slot");
  q = p.planes;
  q.at[1] = q.len[0] - 16384;  // a scale plane inside the gate codes' last page
  expect("layer planes overlapping", p.planes, with_layer(2, q), "a layer's planes 0 and 1 overlap in the slot");
  q = p.planes;
  q.len[4] = 0;
  expect("empty plane", q, p.layers, "plane 4 is outside the slot");
  q = p.planes;
  q.at[8] = q.bytes - q.len[8] + 1;
  expect("plane past the slot", q, p.layers, "plane 8 is outside the slot");
  q = p.planes;
  q.at[0] = q.bytes - q.len[0] + 16384;
  expect("layer plane past the slot", p.planes, with_layer(1, q), "a layer's plane 0 is outside the slot");
  q = p.planes;
  q.n = 0;
  expect("no planes", q, p.layers, "0 planes an expert");
  q = p.planes;
  q.n = uint32_t(kMaxPlanes) + 1;
  expect("too many planes", q, p.layers, "planes an expert");
  q = p.planes;
  q.n = 8;
  expect("layer of 8 planes", p.planes, with_layer(3, q), "a layer's slot layout differs in planes or size");
  q = p.planes;
  q.bytes += 16384;
  expect("layer of a larger slot", p.planes, with_layer(0, q), "a layer's slot layout differs in planes or size");
  std::vector<LayerSrc> v = p.layers;
  v[4].p[5].len -= 1;
  expect("layer source shorter than its plane", p.planes, v, "a layer's planes do not match the slot layout");
  v = p.layers;
  v[1].p[2].file = int(p.files.size());
  expect("layer source in no file", p.planes, v, "a layer's planes do not match the slot layout");
  printf("slot layouts refused: %d cases, each with its message\n", cases);
}

// The six Q2_0 planes through SlotPlanes are the slot layout's offsets, lengths and size as they were
void case_q20_planes() {
  for (auto [d, i] : {std::pair<uint32_t, uint32_t>{512, 256}, {2560, 640}, {256, 128}}) {
    const SlotLayout q = slot_layout(d, i);
    const SlotPlanes s(q);
    const uint32_t at[6] = {q.gc, q.gd, q.uc, q.ud, q.dc, q.dd};
    const uint32_t cb = i * d / 4, db = i * d / 32;
    bool ok = s.n == 6 && s.bytes == q.bytes && s.max_len() == std::max(cb, db);
    for (int j = 0; j < 6; ++j) ok &= s.at[j] == at[j] && s.len[j] == (j % 2 ? db : cb);
    CHECK(ok, "Q2_0 planes of D %u, I %u differ from slot_layout", d, i);
  }
  const SlotPlanes n = nine_planes();
  CHECK(n.bytes == 7 * 16384 && n.at[3] == 32768 && n.at[6] == 65536 && n.at[1] == 98304 && n.at[8] == 98304 + 5 * 2048,
        "nine planes: layout");
  printf("slot planes: Q2_0's six as slot_layout's, nine planes laid out\n");
}

// ARC: decoding's hot set (routed again and again) outlives a prompt's sweep of every expert
void case_scan(const Pack& p) {
  const uint32_t L = uint32_t(p.layers.size()), E = p.E, k = 8;
  const uint32_t nslots = L * E / 2;
  Arena a(p.lay, nslots, L, E);
  Event ev;
  ExpertCache::Options o;
  o.readers = 4;
  o.fill = false;
  ExpertCache c(p.files, p.layers, E, p.lay, nslots, a.m, ev.sync(), o);
  std::mt19937 rng(5);
  uint64_t value = 0;
  std::vector<std::vector<uint32_t>> hot(L);
  for (uint32_t l = 0; l < L; ++l) hot[l] = topk(rng, E, 12);
  auto decode = [&](int passes) {
    for (int pass = 0; pass < passes; ++pass) {
      std::vector<Step> steps(L);
      for (uint32_t l = 0; l < L; ++l) {
        steps[l].layer = int(l);
        steps[l].ids = topk(rng, E, k, &hot[l]);
      }
      CHECK(run_pass(c, ev, a, p.lay, value, steps, rng) == 0, "scan case: an expert not in its slot");
    }
  };
  decode(40);
  // the sweep: two prefill chunks routing every expert of every layer
  for (int chunk = 0; chunk < 2; ++chunk) {
    std::vector<Step> steps(L);
    for (uint32_t l = 0; l < L; ++l) {
      steps[l].layer = int(l);
      steps[l].ids.resize(E);
      std::iota(steps[l].ids.begin(), steps[l].ids.end(), 0u);
      steps[l].scan = true;
    }
    CHECK(run_pass(c, ev, a, p.lay, value, steps, rng) == 0, "scan case: an expert not in its slot (sweep)");
  }
  int kept = 0, total = 0;
  for (uint32_t l = 0; l < L; ++l)
    for (uint32_t e : hot[l]) {
      ++total;
      kept += c.slot_of(int(l), e) >= 0;
    }
  CHECK(kept * 10 >= total * 9, "scan case: only %d of the %d hot experts kept through the sweep", kept, total);
  c.reset_stats();
  decode(10);
  const StoreStats s = c.stats();
  check_sums(s, "scan");
  CHECK(s.hits * 10 >= s.lookups * 7, "scan case: hit rate after the sweep %llu / %llu", (unsigned long long)s.hits,
        (unsigned long long)s.lookups);
  printf("hot set through a sweep of every expert: %d of %d kept; after it %llu of %llu lookups hit\n", kept, total,
         (unsigned long long)s.hits, (unsigned long long)s.lookups);
}

// A scan sweep's victim (admit / scan_victim): a prefill chunk routes every expert of its layer and has the whole next
// layer read ahead, so a victim taken in global insertion order (FIFO) is a layer the sweep still needs. With three
// layers' slots the chunk's own layer and the next one fit, so the next layer must be resident when the chunk ends, and
// the sweep must not overwrite experts in use (run_pass checks every routed expert's bytes).
void case_scan_victim(const Pack& p) {
  const uint32_t L = uint32_t(p.layers.size()), E = p.E;
  const uint32_t nslots = 3 * E;  // the minimum: a chunk pins E, its read-ahead takes E more
  Arena a(p.lay, nslots, L, E);
  Event ev;
  ExpertCache::Options o;
  o.readers = 4;
  o.fill = false;
  ExpertCache c(p.files, p.layers, E, p.lay, nslots, a.m, ev.sync(), o);
  std::mt19937 rng(17);
  uint64_t value = 0;
  int bad = 0;
  for (int pass = 0; pass < 3; ++pass) {
    for (uint32_t l = 0; l < L; ++l) {
      std::vector<Step> steps(1);
      steps[0].layer = int(l);
      steps[0].ids.resize(E);
      std::iota(steps[0].ids.begin(), steps[0].ids.end(), 0u);
      steps[0].scan = true;
      steps[0].pred_all = l + 1 < L;
      steps[0].pred_layer = l + 1 < L ? int(l + 1) : -1;
      bad += run_pass(c, ev, a, p.lay, value, steps, rng);
      quiesce(c, ev, value);  // #512: settle the read-ahead admits before reading the bookkeeping
      // the floor scan_victim reads: the lowest layer any slot holds, recomputed from the slots themselves
      int floor = 0x7fffffff;
      for (uint32_t ll = 0; ll < L; ++ll)
        for (uint32_t e = 0; e < E; ++e)
          if (c.slot_of(int(ll), e) >= 0 && int(ll) < floor) floor = int(ll);
      CHECK(c.lowest_layer() == floor, "scan victim: pass %d, chunk %u floor %d, slots say %d", pass, l, c.lowest_layer(),
            floor);
      // the T1 floor and the per-layer T1 counts are what make scan_victim skip a lap; check them against the slots
      int t1_floor = 0x7fffffff;
      for (uint32_t ll = 0; ll < L; ++ll) {
        const int n = c.t1_slots_in_table(int(ll));
        CHECK(c.t1_slots(int(ll)) == n, "scan victim: pass %d, chunk %u layer %u T1 %d counted, %d in the slots", pass, l,
              ll, c.t1_slots(int(ll)), n);
        if (n > 0 && int(ll) < t1_floor) t1_floor = int(ll);
      }
      CHECK(c.lowest_t1_layer() == t1_floor, "scan victim: pass %d, chunk %u T1 floor %d, slots say %d", pass, l,
            c.lowest_t1_layer(), t1_floor);
      if (l + 1 < L) {
        int kept = 0;
        for (uint32_t e = 0; e < E; ++e) kept += c.slot_of(int(l + 1), e) >= 0;
        CHECK(kept == int(E), "scan victim: pass %d, chunk %u left %d of %u of the next layer resident", pass, l, kept, E);
      }
    }
  }
  const StoreStats s = c.stats();
  CHECK(bad == 0, "scan victim: %d experts not in their slots", bad);
  CHECK(s.evictions > 0, "scan victim: no evictions");
  // The policy's own count, not just its bookkeeping: with the rule on the read-ahead stays resident and its next
  // layer's chunk consumes it as a hit (832 here), and the off arm below measures the same sweep without it. A case
  // that passes with scan_victim() returning -1 always is no test, so the two arms are compared.
  check_sums(s, "scan victim");
  printf("scan sweep, %u slots: %llu prefill chunks, %llu misses, %llu read ahead, %llu evictions, %.1f MB read\n",
         nslots, (unsigned long long)s.handshakes, (unsigned long long)s.misses, (unsigned long long)s.prefetches,
         (unsigned long long)s.evictions, s.bytes / 1e6);

  // The A/B's off arm (NI_SCAN_VICTIM=0): the same sweep with ARC's rule alone re-reads the next layer every chunk.
  ExpertCache::Options off = o;
  off.scan_victim = false;
  Arena a2(p.lay, nslots, L, E);
  Event ev2;
  ExpertCache d(p.files, p.layers, E, p.lay, nslots, a2.m, ev2.sync(), off);
  std::mt19937 rng2(17);
  uint64_t value2 = 0;
  int bad2 = 0;
  for (int pass = 0; pass < 3; ++pass)
    for (uint32_t l = 0; l < L; ++l) {
      std::vector<Step> steps(1);
      steps[0].layer = int(l);
      steps[0].ids.resize(E);
      std::iota(steps[0].ids.begin(), steps[0].ids.end(), 0u);
      steps[0].scan = true;
      steps[0].pred_all = l + 1 < L;
      steps[0].pred_layer = l + 1 < L ? int(l + 1) : -1;
      bad2 += run_pass(d, ev2, a2, p.lay, value2, steps, rng2);
    }
  quiesce(d, ev2, value2);  // #512: the read-ahead count is published after the go; settle before comparing it
  const StoreStats t = d.stats();
  CHECK(bad2 == 0, "scan victim off: %d experts not in their slots", bad2);
  CHECK(t.prefetches > s.prefetches, "scan victim off: %llu read ahead, the rule's arm %llu: the switch does nothing",
        (unsigned long long)t.prefetches, (unsigned long long)s.prefetches);
  check_sums(t, "scan victim off");
  printf("scan sweep, %u slots, victim rule off: %llu read ahead, %.1f MB read\n", nslots,
         (unsigned long long)t.prefetches, t.bytes / 1e6);
}


// The chunk seam's wrap (q20_fetch: a chunk's last layer reads the store's layer 0 ahead unless the chunk is the
// prompt's last): a prediction never crosses a chunk boundary, the last layer
// passing pred_layer -1, and layer 0 is also the first victim of every sweep, so without the wrap each chunk's first
// turn re-reads its whole routed set with the GPU blocked. The wrap has the last layer read the store's whole layer 0
// ahead (pred_all, pred_layer 0), so the next chunk's turn 0 finds it resident. Both arms sweep the same pack over
// several chunks with the same seed and take pred_layer / pred_all from the engine's own decision - q20::seam_wraps
// and q20::seam_next_layer (expert_store.h), the pair encode_prefill and q20_fetch call - so an inverted rule fails
// here instead of only on a GPU: without the wrap every chunk misses its whole layer 0, with it only the first chunk
// (a cold store) does, and the wrap's extra read-ahead is exactly the seams it covers - every chunk but the prompt's
// last (the engine wraps on chunks - 1), a chunk's experts each.
void case_seam(const Pack& p) {
  const uint32_t L = uint32_t(p.layers.size()), E = p.E;
  const uint32_t nslots = 3 * E;  // case_scan_victim's minimum: a chunk pins E, its read-ahead takes E more
  const int chunks = 3;
  // the decision itself, pinned: the mid-pass successor ignores the wrap; a chunk but the prompt's last (its
  // `sample`) wraps to the store's layer 0; the prompt's last does not (decode follows it); a split model's later
  // stages never wrap (a Remote::Pass carries no chunk end) while its first Mac wraps like a whole model
  CHECK(q20::seam_next_layer(2, 0, int(L), true) == 3 && q20::seam_next_layer(2, 0, int(L), false) == 3,
        "seam rule: a mid-pass layer reads its successor ahead, wrapping or not");
  CHECK(q20::seam_wraps(false) && q20::seam_next_layer(int(L) - 1, 0, int(L), q20::seam_wraps(false)) == 0,
        "seam rule: a chunk but the prompt's last wraps to the store's layer 0");
  CHECK(!q20::seam_wraps(true) && q20::seam_next_layer(int(L) - 1, 0, int(L), q20::seam_wraps(true)) == -1,
        "seam rule: the prompt's last chunk does not wrap");
  CHECK(q20::seam_next_layer(int(L) - 1, int(L) - 2, int(L), false) == -1,
        "seam rule: a split model's later stage never wraps");
  CHECK(q20::seam_next_layer(3, 0, 4, true) == 0, "seam rule: a split model's head stage wraps like a whole model");
  auto arm = [&](bool wrap, const char* what) -> std::pair<uint64_t, uint64_t> {
    Arena a(p.lay, nslots, L, E);
    Event ev;
    ExpertCache::Options o;
    o.readers = 4;
    o.fill = false;
    ExpertCache c(p.files, p.layers, E, p.lay, nslots, a.m, ev.sync(), o);
    std::mt19937 rng(23);
    uint64_t value = 0, miss = 0, pf = 0, pu = 0;
    int bad = 0;
    for (int chunk = 0; chunk < chunks; ++chunk)
      for (uint32_t l = 0; l < L; ++l) {
        c.reset_stats();
        std::vector<Step> steps(1);
        steps[0].layer = int(l);
        steps[0].ids.resize(E);
        std::iota(steps[0].ids.begin(), steps[0].ids.end(), 0u);
        steps[0].scan = true;
        // the engine's own decision: this chunk wraps unless it is the prompt's last (the arm without the wrap
        // never does), and the store layer to read ahead is seam_next_layer's - not a schedule this test writes
        const bool wraps = wrap && q20::seam_wraps(chunk + 1 == chunks);
        const int nl = q20::seam_next_layer(int(l), 0, int(L), wraps);
        steps[0].pred_all = nl >= 0;
        steps[0].pred_layer = nl;
        bad += run_pass(c, ev, a, p.lay, value, steps, rng);
        quiesce(c, ev, value);  // #512: settle the read-ahead admits before reading the bookkeeping
        const StoreStats s = c.stats();
        check_sums(s, what, true);  // a step consumes the previous step's read-ahead: the invariant is the arm's
        if (l == 0)
          CHECK(s.misses == (wrap && chunk > 0 ? 0u : E), "%s: chunk %d's layer 0 missed %llu of %u experts", what,
                chunk, (unsigned long long)s.misses, E);
        miss += s.misses;
        pf += s.prefetches;
        pu += s.prefetch_used;
      }
    CHECK(pu <= pf, "%s: %llu read-ahead experts routed of %llu read ahead", what, (unsigned long long)pu,
          (unsigned long long)pf);
    CHECK(bad == 0, "%s: %d experts not in their slots", what, bad);
    return {miss, pf};
  };
  const auto plain = arm(false, "seam, no wrap");
  const auto wrapped = arm(true, "seam, wrap");
  CHECK(plain.first == uint64_t(chunks) * E, "seam, no wrap: %llu misses, %d chunks of %u expected",
        (unsigned long long)plain.first, chunks, E);
  CHECK(wrapped.first == E, "seam, wrap: %llu misses, the cold store's %u expected", (unsigned long long)wrapped.first,
        E);
  CHECK(wrapped.second == plain.second + uint64_t(chunks - 1) * E,
        "seam, wrap: %llu read ahead against %llu, %d seams of %u expected (the prompt's last chunk does not wrap)",
        (unsigned long long)wrapped.second, (unsigned long long)plain.second, chunks - 1, E);
  printf("chunk seam, %u slots: no wrap %llu misses / %llu read ahead; wrap %llu / %llu\n", nslots,
         (unsigned long long)plain.first, (unsigned long long)plain.second, (unsigned long long)wrapped.first,
         (unsigned long long)wrapped.second);
}

// The victim floor of a grouped visit (pred_floor, f75 #2): a layer-major prefill visit runs one layer over
// consecutive chunks, so turn (l, c0)'s sweep reads layer l+1 ahead while layer l's unrouted experts — the ones the
// visit's remaining turns still route — sit unpinned in T1. Without a floor they are ordinary victims: the rotating
// cursor eats them when it reaches their slots, and the ARC fallback (oldest first) can pick them too. With
// pred_floor = l the sweep's victims are the T1 keys of layers below l only, and the visit's own layer survives its
// own read-ahead. Two engineered schedules pin the difference down deterministically. "visit" (sweeping up): the
// visited layer's slots sit ahead of the cursor and below the layers the sweep may take, so the unfloored sweep eats
// them. "wrap" (sweeping layer 0 ahead with the visited layer as the floor — the admitted layer is below the floor):
// scan_victim's lap cannot run (its T1 floor is above the admitted layer), so the unfloored arm falls to ARC, whose
// oldest-first rule eats the visited layer's unpinned keys because priming made them the oldest T1. Every arm is the
// same schedule but for pred_floor; the unfloored arm must re-read or the floor is proven to do nothing. The default
// (-1, every other case's calls) leaves the shipped behaviour byte-identical.
void case_floor(const Pack& p) {
  const uint32_t L = uint32_t(p.layers.size()), E = p.E;
  const uint32_t nslots = 3 * E;  // the minimum: a turn pins E, its read-ahead takes E more
  const uint32_t half = E / 2;
  // One arm: turn A primes layer 2 whole (its misses take slots 0..E-1 in admit order); turn B primes layer b_layer
  // and sweeps layer b_sweep in, filling the store — every admit takes a free slot, so scan_victim never runs and the
  // cursor stays at 0. Turn C revisits layer 2's first half (pinning slots 0..half-1) and sweeps the target layer
  // with the arm's floor; turn D routes layer 2's second half, which the floored sweep kept resident and the
  // unfloored one evicted. Returns the C+D window's stats; kept_c / tgt_kept are the resident slots of layer 2 / the
  // target after C's quiesce.
  auto run_arm = [&](int b_layer, int b_sweep, int target, int floor, int& bad, uint32_t& kept_c, uint32_t& tgt_kept) {
    Arena a(p.lay, nslots, L, E);
    Event ev;
    ExpertCache::Options o;
    o.readers = 4;
    o.fill = false;
    ExpertCache c(p.files, p.layers, E, p.lay, nslots, a.m, ev.sync(), o);
    std::mt19937 rng(29);
    uint64_t value = 0;
    std::vector<uint32_t> all(E);
    std::iota(all.begin(), all.end(), 0u);
    auto turn = [&](int layer, std::vector<uint32_t> ids, int pred_layer, bool pred_all, int pf) {
      std::vector<Step> steps(1);
      steps[0].layer = layer;
      steps[0].ids = std::move(ids);
      steps[0].scan = true;
      steps[0].pred_layer = pred_layer;
      steps[0].pred_all = pred_all;
      steps[0].pred_floor = pf;
      bad += run_pass(c, ev, a, p.lay, value, steps, rng);
      quiesce(c, ev, value);  // #512: settle the sweep's admits before reading the bookkeeping
    };
    turn(2, all, -1, false, -1);            // A: layer 2 into slots 0..E-1
    turn(b_layer, all, b_sweep, true, -1);  // B: layer b_layer, then its sweep: the store is full
    c.reset_stats();                        // the arms are compared on the C+D window alone
    turn(2, std::vector<uint32_t>(all.begin(), all.begin() + half), target, true, floor);  // C: revisit, sweep
    kept_c = tgt_kept = 0;
    for (uint32_t e = 0; e < E; ++e) {
      kept_c += c.slot_of(2, e) >= 0;
      tgt_kept += c.slot_of(target, e) >= 0;
    }
    turn(2, std::vector<uint32_t>(all.begin() + half, all.end()), -1, false, -1);  // D: the second half
    return c.stats();
  };
  int bad = 0;
  uint32_t kept_on = 0, kept_off = 0, tgt_on = 0, tgt_off = 0;
  const StoreStats on = run_arm(0, 1, 3, 2, bad, kept_on, tgt_on);  // visit: floor = the visited layer
  const StoreStats off = run_arm(0, 1, 3, -1, bad, kept_off, tgt_off);
  CHECK(bad == 0, "pred floor: %d experts not in their slots", bad);
  CHECK(kept_on == E && kept_off == half, "pred floor: visit kept %u of %u of the visited layer, unfloored %u of %u",
        kept_on, E, kept_off, E);
  CHECK(tgt_on == E && tgt_off == E, "pred floor: visit left %u / %u of the target layer resident, unfloored %u",
        tgt_on, tgt_off, E);
  CHECK(on.misses == 0 && off.misses == half,
        "pred floor: visit re-read %llu experts, unfloored %llu: the floor must save the second half",
        (unsigned long long)on.misses, (unsigned long long)off.misses);
  CHECK(on.prefetches == E && off.prefetches == E, "pred floor: visit read ahead %llu, unfloored %llu, want %u each",
        (unsigned long long)on.prefetches, (unsigned long long)off.prefetches, E);
  check_sums(on, "pred floor");
  check_sums(off, "pred floor off");
  uint32_t wkept_on = 0, wkept_off = 0, wtgt_on = 0, wtgt_off = 0;
  const StoreStats won = run_arm(1, 4, 0, 2, bad, wkept_on, wtgt_on);  // wrap: admit layer 0 under floor 2
  const StoreStats woff = run_arm(1, 4, 0, -1, bad, wkept_off, wtgt_off);
  CHECK(bad == 0, "pred floor wrap: %d experts not in their slots", bad);
  CHECK(wkept_on == E && wkept_off == half, "pred floor wrap: kept %u of %u of the visited layer, unfloored %u of %u",
        wkept_on, E, wkept_off, E);
  CHECK(wtgt_on == E && wtgt_off == E, "pred floor wrap: left %u / %u of layer 0 resident, unfloored %u", wtgt_on,
        wtgt_off, E);
  CHECK(won.misses == 0 && woff.misses == half,
        "pred floor wrap: re-read %llu experts, unfloored %llu: ARC's oldest-first rule must eat the visited layer",
        (unsigned long long)won.misses, (unsigned long long)woff.misses);
  check_sums(won, "pred floor wrap");
  check_sums(woff, "pred floor wrap off");
  // nothing below the floor (floor 0: no layer is below it, so no T1 key ever qualifies): the ARC rule decides,
  // oldest T1 first, and the visit's own unpinned second half is eaten — the floor protects a visit only while a
  // lower layer's T1 key remains resident, as the header says
  uint32_t nkept = 0, ntgt = 0;
  const StoreStats none = run_arm(1, 4, 5, 0, bad, nkept, ntgt);
  CHECK(bad == 0, "pred floor none below: %d experts not in their slots", bad);
  CHECK(nkept == half && ntgt == E, "pred floor none below: kept %u of %u of the visited layer, target %u of %u",
        nkept, E, ntgt, E);
  CHECK(none.misses == half && none.prefetches == E,
        "pred floor none below: re-read %llu experts, read ahead %llu: ARC's rule must eat the visited layer",
        (unsigned long long)none.misses, (unsigned long long)none.prefetches);
  check_sums(none, "pred floor none below");
  printf("pred floor, %u slots: visit kept %u/%u (unfloored %u), wrap kept %u/%u (unfloored %u), none below kept "
         "%u/%u, unfloored re-reads %llu + %llu experts\n",
         nslots, kept_on, E, kept_off, wkept_on, E, wkept_off, nkept, E, (unsigned long long)off.misses,
         (unsigned long long)woff.misses);
}

void case_complete(const Pack& p) {
  const uint32_t L = uint32_t(p.layers.size()), E = p.E;
  Arena a(p.lay, L * E, L, E);
  Event ev;
  ExpertCache::Options o;
  ExpertCache c(p.files, p.layers, E, p.lay, L * E + 100, a.m, ev.sync(), o);
  CHECK(c.complete(), "complete: not complete");
  int bad = 0;
  for (uint32_t l = 0; l < L; ++l)
    for (uint32_t e = 0; e < E; ++e) bad += !expert_ok(a, p.lay, l, e, E);
  CHECK(bad == 0, "complete: %d experts wrong", bad);
  // nothing is served: post is a no-op
  ExpertCache::Req r;
  c.post(r);
  CHECK(c.stats().handshakes == 0, "complete: a handshake was served");
  printf("an arena of all %u experts: filled at start, every table word right, no handshakes\n", L * E);
}

// ---- the layer-major group walk's shapes at the merge gate's frozen lengths (PR #628) --------------------
// The leg table must be computable, not hand-written: the engine's own chunker decides a pass's chunk rows
// (prefill_chunk_rows, even-balanced - the legs pin --prefill-chunk 2048 and prefill_even_chunks on both arms),
// and engine.cpp's walk collects the next G chunks into a layer-major group while every one is plain: it breaks
// on the pass's last chunk (pos + Tc == n - that one samples and runs alone), on a split row count and on a save
// point inside or at a chunk's end, and under two plain chunks it yields nothing (nc < 2 -> 0) and the chunk
// path runs one chunk, the next pass retrying the walk from its end. The legs' cells are plain text with no
// split, no save point and no image or grammar rows, so those are the pinned conditions that make the other
// break rules inert; this replica keeps the two rules that can fire and calls the real chunker for every row
// count. A shape here that disagrees with the engine's log ("prefill group of ... rows" against the chunker's
// "prefill chunk of ...") means the pin or this replica is wrong.
void case_group_shape() {
  const int C = 2048;  // --prefill-chunk 2048, pinned on both gate arms
  struct Shape {
    std::vector<std::vector<int>> groups;  // the layer-major groups' chunk rows, in pass order
    std::vector<int> alone;                // the chunks that ran alone (the chunk path), in pass order
  };
  auto walk = [&](int64_t n, int g) {
    Shape sh;
    int64_t pos = 0;
    while (pos < n) {
      int Ts[8], nc = 0;
      int64_t q = pos;  // the walk's look-ahead cursor; it commits only when a group forms
      while (nc < g && q < n) {
        const int Tc = prefill_chunk_rows(C, q, n, true);
        if (q + Tc == n) break;  // the pass's last chunk: it samples and runs alone
        Ts[nc++] = Tc;
        q += Tc;
      }
      if (nc < 2) nc = 0;
      if (nc >= 2) {
        sh.groups.emplace_back(Ts, Ts + nc);
        pos = q;
      } else {
        const int T = prefill_chunk_rows(C, pos, n, true);
        sh.alone.push_back(T);
        pos += T;
      }
    }
    return sh;
  };
  auto show = [](const Shape& s) {
    std::string o;
    for (const std::vector<int>& gr : s.groups) {
      if (!o.empty()) o += " ";
      o += "group[";
      for (size_t i = 0; i < gr.size(); ++i) o += (i ? "," : "") + std::to_string(gr[i]);
      o += "]";
    }
    if (!s.alone.empty()) {
      if (!o.empty()) o += " ";
      o += "alone[";
      for (size_t i = 0; i < s.alone.size(); ++i) o += (i ? "," : "") + std::to_string(s.alone[i]);
      o += "]";
    }
    return o;
  };
  struct Cell {
    const char* name;
    int64_t n;
    int g;
    std::vector<std::vector<int>> groups;
    std::vector<int> alone;
  };
  // The gate's frozen lengths. The bench cells are not round numbers: pf16_seed33 is 16287 tokens, the frozen 4K
  // cell is 4132 - an nc=2 group, not the fall-through a 4096-token cell would be - and c64k / c128k are 65535
  // and 131071. EXACT4096 / EXACT6144 are exact-length prefix slices of pf16_seed33, pinned in the gate package.
  const std::vector<Cell> cells = {
      {"EXACT4096 fall-through (nc=1 -> 0)", 4096, 4, {}, {2048, 2048}},
      {"EXACT6144 smallest real group", 6144, 4, {{2048, 2048}}, {2048}},
      {"EXACT6144 G=2 diagnostic (1 group, 1 alone)", 6144, 2, {{2048, 2048}}, {2048}},
      {"pf16_seed33 (h16k)", 16287, 4, {{2036, 2036, 2036, 2036}, {2036, 2036, 2036}}, {2035}},
      {"c64k (h64k)", 65535, 4,
       {{2048, 2048, 2048, 2048}, {2048, 2048, 2048, 2048}, {2048, 2048, 2048, 2048}, {2048, 2048, 2048, 2048},
        {2048, 2048, 2048, 2048}, {2048, 2048, 2048, 2048}, {2048, 2048, 2048, 2048}, {2048, 2048, 2048}},
       {2047}},
      {"c128k (h128k)", 131071, 4,
       {{2048, 2048, 2048, 2048}, {2048, 2048, 2048, 2048}, {2048, 2048, 2048, 2048}, {2048, 2048, 2048, 2048},
        {2048, 2048, 2048, 2048}, {2048, 2048, 2048, 2048}, {2048, 2048, 2048, 2048}, {2048, 2048, 2048, 2048},
        {2048, 2048, 2048, 2048}, {2048, 2048, 2048, 2048}, {2048, 2048, 2048, 2048}, {2048, 2048, 2048, 2048},
        {2048, 2048, 2048, 2048}, {2048, 2048, 2048, 2048}, {2048, 2048, 2048, 2048}, {2048, 2048, 2048}},
       {2047}},
      {"frozen 4K cell 4132 (nc=2, not the fall-through)", 4132, 4, {{1378, 1377}}, {1377}},
      {"6155 roundoff (the warning cell: nc=3)", 6155, 4, {{1539, 1539, 1539}}, {1538}},
  };
  for (const Cell& c : cells) {
    const Shape sh = walk(c.n, c.g);
    printf("group-shape %-48s n=%lld G=%d: %s\n", c.name, (long long)c.n, c.g, show(sh).c_str());
    CHECK(sh.groups == c.groups && sh.alone == c.alone, "group-shape %s: got %s", c.name, show(sh).c_str());
  }
}

// ---- the group's eligibility and its one accounting (the resident-store invariant, PR #628) --------------
// Runtime eligibility (q20::group_chunks) gates the three sides that must agree: the engine's walk,
// alloc4_group's allocation and the memory plan's MemPlan::group_slots. The slot term stays OUT of
// MemPlan::activations: whether it is charged at all is the store-world choice - q20::group_world, the one
// function Qwen4Exp::init_store runs live and ni::planned_group_world predicts before a load (the engine's fit
// checks, doctor.cpp). The store is sized WITHOUT the charge first; complete already, the group never forms,
// the bytes are never allocated and no fit number may carry them - that is what keeps a full default-context
// ladder from shrinking under a reservation no load pays. Incomplete, the slots pay for themselves and the
// chosen world carries the charge. The decision is monotone (more charge shrinks the store, it never completes
// it more), so the one correction is a fixed point - no oscillation, no circularity.
void case_group_plan() {
  CHECK(group_chunks(4, false, false, false) == 4, "group_chunks: an incomplete streamed store groups");
  CHECK(group_chunks(4, false, false, true) == 1, "group_chunks: an all-resident expert set never groups");
  CHECK(group_chunks(4, true, false, false) == 1, "group_chunks: a split model never groups");
  CHECK(group_chunks(4, false, true, false) == 1, "group_chunks: a layer-debugging model never groups");
  CHECK(group_chunks(1, false, false, false) == 1, "group_chunks: G=1 stays the chunk path");
  CHECK(group_chunks(8, false, false, false) == 8, "group_chunks: G=8 (the env's top) groups");
  // one formula for the plan, the allocation and the sizing charge: 0 below G=2, linear in G above; the terms are
  // alloc4_group's buffers per chunk - xg_ T*(hc*D) fp32, yg_ T*D fp32, injAg_ + injM_ 2*T*hc fp32, and the two
  // alternating sets of n-gram staging (ple_pfg_, 2G of them) T*D fp16
  const size_t T = 2048, D = 2048, hc = 4;
  CHECK(group_slot_bytes(0, T, D, hc) == 0 && group_slot_bytes(1, T, D, hc) == 0, "group_slot_bytes: 0 below G=2");
  CHECK(group_slot_bytes(2, T, D, hc) == 2 * (T * hc * D * 4 + T * D * 4 + 2 * T * hc * 4 + 2 * T * D * 2),
        "group_slot_bytes: alloc4_group's buffers, expanded");
  CHECK(group_slot_bytes(4, T, D, hc) == 2 * group_slot_bytes(2, T, D, hc), "group_slot_bytes: linear in G");
  // the store-world choice on the pure auto_store_size both the live (init_store) and the predicted
  // (planned_group_world) sides use
  const size_t gsb = group_slot_bytes(4, T, D, hc);
  const size_t G1 = size_t(1) << 30, G20 = size_t(20) << 30, G30 = size_t(30) << 30;
  const size_t G40 = size_t(40) << 30, G41 = size_t(41) << 30, G44 = size_t(44) << 30, G48 = size_t(48) << 30;
  // world A: the budget leaves the store short of all the experts -> the charge applies and the store stays
  // incomplete, so alloc4_group runs and prefill_group() answers G - the same predicate on every side
  AutoStoreIn a;
  a.all = G40, a.least = G1, a.left = G30, a.used = G20, a.ram = G48, a.avail = size_t(100) << 30;
  const GroupWorld A = group_world(gsb, a);
  CHECK(A.charge == gsb && A.st.bytes == G30 - gsb && A.st.bytes < G40,
        "group_world A: charged to %zu, still incomplete", A.st.bytes);
  CHECK(A.in.left == G30 - gsb && A.in.used == G20 + gsb && A.in.avail == (size_t(100) << 30) - gsb,
        "group_world A: the chosen inputs are the charged ones");
  // world B: every expert fits without the charge -> no charge, no slots, the bare world stands, and the chunk
  // path keeps its precomb fold. Every fit number that asks this world gets the bare sizing back - an unpaid
  // reservation must not shrink a default-context ladder. The order is the invariant: sizing WITH the charge
  // first would clamp this store below all on the avail guard and allocate slots that then make it incomplete -
  // a world that never settles.
  AutoStoreIn b = a;
  b.left = G41;
  b.avail = G44 + gsb / 2;
  const GroupWorld B = group_world(gsb, b);
  CHECK(B.charge == 0 && B.st.bytes == G40 && B.in.left == G41 && B.in.used == G20,
        "group_world B: complete without the charge, bare world, charge %zu", B.charge);
  AutoStoreIn bc = group_charged_in(b, gsb);
  CHECK(auto_store_size(bc).bytes < G40, "group_world B: charging first would have clamped it below all");
  // no term (G=1, or the split/all-resident worlds): the bare sizing, untouched
  const GroupWorld Z = group_world(0, a);
  CHECK(Z.charge == 0 && Z.st.bytes == auto_store_size(a).bytes && Z.in.left == a.left,
        "group_world: a zero term leaves the sizing alone");
  // the NI_EXPERT_STORE pin's world (A2): one parse (q20::store_pin_bytes) feeds group_world's pin branch, and
  // a pin decides its own world in the live load (init_store) and in every pre-load prediction
  // (planned_group_world) alike - chunk-invariant, only the charge's magnitude scales with the plan's rows
  // pinned-short: the store IS the pin's bytes (the parser clamped to all), the world stays incomplete so the
  // slots are charged, and the sizing inputs stay the bare ones - the pin overrides budget/avail/cap
  const size_t pin = G20;
  const GroupWorld P = group_world(gsb, a, &pin);
  CHECK(P.charge == gsb && P.st.bytes == pin && P.st.why == AutoStoreWhy::Pinned && P.in.left == a.left,
        "group_world pin: a short pin %zu charges %zu, why %d, sizing inputs stay bare", P.st.bytes, P.charge,
        int(P.st.why));
  // pinned-complete: a pin holding every expert is complete - never groups, never pays
  const size_t pin_all = a.all;
  const GroupWorld Q = group_world(gsb, a, &pin_all);
  CHECK(Q.charge == 0 && Q.st.bytes == a.all && Q.st.why == AutoStoreWhy::Pinned,
        "group_world pin: a full pin never charges, charge %zu", Q.charge);
  // the pin overrides the automatic world (the A2 mandatory fix): world B's automatic store is complete, yet a
  // short pin still reserves the slots - what keeps the pin and every fit number on one decision
  const GroupWorld R = group_world(gsb, b, &pin);
  CHECK(auto_store_size(b).bytes >= b.all && R.charge == gsb && R.st.bytes == pin,
        "group_world pin: a short pin reserves where the automatic store would be complete");
  printf("group plan: eligibility pinned, slot bytes one formula (%zu B at G=4, T=2048), store-world choice settled\n",
         gsb);
}

// The NI_EXPERT_STORE pin end to end, the seam the pure sides above stop short of: the environment variable
// through the one parse the live load shares (q20::store_pin_bytes) into the one prediction every pre-load fit
// number and `kapitsa doctor` ask (ni::planned_group_world; doctor.cpp publishes its st/in as the expert_store
// JSON: bytes, reason, group_slot_bytes, budget_leaves_bytes). No model, no load: header-only MemPlans of a
// streamed Q2_0 pack, the fields plan() fills. Qwen4Exp::init_store runs the identical expression live
// (qwen4_exp.cpp: getenv -> store_pin_bytes -> q20::group_world); that call site needs a model loaded on the
// GPU, so the CPU side pins the parser's own cases first, then the env-driven prediction through it.
void case_group_pin() {
  // the pin is process-wide: save whatever the case finds, restore it at the end
  const char* prior = getenv("NI_EXPERT_STORE");
  const std::string saved = prior ? prior : "";
  const auto set_es = [](const char* v) {
    if (v) setenv("NI_EXPERT_STORE", v, 1);
    else unsetenv("NI_EXPERT_STORE");
  };
  const size_t GB = size_t(1e9);  // the parser's GB: atof(es) * 1e9, exact at these values
  const size_t gsb = group_slot_bytes(4, 2048, 2048, 4);  // case_group_plan's G=4 shape
  const size_t budget = 20 * GB;
  const int slots = 2, ctx = 8192;

  // the parser alone, every case a parse regression could hide in: no pin, a pin, an exact size, a clamp, 0,
  // the values below zero and the infinities (the double->size_t conversion is undefined for all of them:
  // every clamp happens before it, not after)
  size_t pb = ~size_t(0);
  CHECK(!store_pin_bytes(nullptr, 4 * GB, pb) && !store_pin_bytes("", 4 * GB, pb) && !store_pin_bytes("auto", 4 * GB, pb),
        "store_pin_bytes: unset, the empty string and \"auto\" are no pin");
  CHECK(store_pin_bytes("all", 4 * GB, pb) && pb == 4 * GB, "store_pin_bytes: \"all\" pins the whole store (%zu)", pb);
  CHECK(store_pin_bytes("0.5", 4 * GB, pb) && pb == 5 * GB / 10, "store_pin_bytes: \"0.5\" is exact (%zu)", pb);
  CHECK(store_pin_bytes("1e6", 4 * GB, pb) && pb == 4 * GB, "store_pin_bytes: \"1e6\" clamps to all (%zu)", pb);
  CHECK(store_pin_bytes("abc", 4 * GB, pb) && pb == 0, "store_pin_bytes: garbage reads 0, pinned (%zu)", pb);
  CHECK(store_pin_bytes("-1", 4 * GB, pb) && pb == 0, "store_pin_bytes: a negative pin clamps to 0 (%zu)", pb);
  CHECK(store_pin_bytes("-0.5", 4 * GB, pb) && pb == 0, "store_pin_bytes: a negative fraction clamps to 0 (%zu)", pb);
  CHECK(store_pin_bytes("nan", 4 * GB, pb) && pb == 0, "store_pin_bytes: NaN clamps to 0 (%zu)", pb);
  CHECK(store_pin_bytes("inf", 4 * GB, pb) && pb == 4 * GB, "store_pin_bytes: \"inf\" clamps to all, never an undefined conversion (%zu)", pb);
  CHECK(store_pin_bytes("1e999", 4 * GB, pb) && pb == 4 * GB, "store_pin_bytes: \"1e999\" (atof overflows to inf) clamps to all (%zu)", pb);

  // fixture C: a 3-layer pack - the smallest store (3 layers') IS the whole store, so no live sample of the
  // available memory, no RAM-share cap and no budget can cut the automatic world below all: it is complete on
  // any machine, and a short pin must reserve the slots anyway (the A2 invariant, through the env seam)
  MemPlan c;
  c.store_all = 3 * GB, c.store_least = 3 * GB;
  c.streamed = c.store_all;
  c.weights = GB + c.store_least;  // the trunk (1 GB) plus the smallest store, as plan() accounts it
  c.mtp = 200000000, c.activations = 100000000;
  c.group_slots = gsb;
  c.slot_state = 50000000, c.kv_per_pos = 10000;
  set_es(nullptr);
  const GroupWorld U = planned_group_world(c, slots, ctx, budget);
  CHECK(U.st.bytes == c.store_all && U.st.why == AutoStoreWhy::All && U.charge == 0 && U.in.left > U.in.all,
        "group pin env: unset, the automatic world is complete and pays nothing (bytes %zu, why %d, charge %zu)",
        U.st.bytes, int(U.st.why), U.charge);
  set_es("2");  // a short pin: 2 GB of the 3 GB store
  const GroupWorld P = planned_group_world(c, slots, ctx, budget);
  CHECK(P.st.bytes == 2 * GB && P.st.why == AutoStoreWhy::Pinned && P.charge == gsb && P.in.left == U.in.left,
        "group pin env: a short pin reserves where the automatic store was complete (pin bytes %zu, charge %zu)",
        P.st.bytes, P.charge);
  CHECK(std::string(auto_store_why_name(P.st.why)) == "NI_EXPERT_STORE" &&
            auto_store_reason(P.st, P.in).find("NI_EXPERT_STORE pin") != std::string::npos,
        "group pin env: doctor's reason value and sentence name the pin");

  // fixture P: realistic proportions - a 4-layer pack, the smallest store 3 layers'; the pin branch ignores
  // budget/avail/cap, so every pin assertion is exact on any machine; only the "auto" row is an invariant (a
  // live avail sample moves by definition)
  MemPlan p = c;
  p.store_all = 4 * GB, p.store_least = 3 * GB;
  p.streamed = p.store_all;
  set_es("3.5");  // between the least and all: a realistic short pin
  const GroupWorld Pp = planned_group_world(p, slots, ctx, budget);
  CHECK(Pp.st.bytes == 35 * GB / 10 && Pp.st.why == AutoStoreWhy::Pinned && Pp.charge == gsb,
        "group pin env: the pin's bytes are exact at the parser's scale (bytes %zu, charge %zu)", Pp.st.bytes,
        Pp.charge);
  set_es("all");
  const GroupWorld A = planned_group_world(p, slots, ctx, budget);
  CHECK(A.st.bytes == p.store_all && A.st.why == AutoStoreWhy::Pinned && A.charge == 0 &&
            auto_store_reason(A.st, A.in).find("pin: resident") != std::string::npos,
        "group pin env: a full pin is resident and never pays (charge %zu)", A.charge);
  set_es("9");  // above the whole store: the parser clamps to all
  const GroupWorld O = planned_group_world(p, slots, ctx, budget);
  CHECK(O.st.bytes == p.store_all && O.st.why == AutoStoreWhy::Pinned && O.charge == 0,
        "group pin env: an over pin clamps to all (bytes %zu)", O.st.bytes);
  set_es("xyz");  // garbage reads as 0: fail-safe to the incomplete side, reservation charged
  const GroupWorld G = planned_group_world(p, slots, ctx, budget);
  CHECK(G.st.bytes == 0 && G.st.why == AutoStoreWhy::Pinned && G.charge == gsb,
        "group pin env: garbage pins 0 bytes and still reserves (charge %zu)", G.charge);
  set_es("-1");  // negative: the conversion below zero is undefined and platform-split (arm64 saturates to 0,
                 // x86-64 reads an indefinite huge value as a full pin); the parser's clamp makes it the
                 // garbage fail-safe everywhere: pins 0, still reserves
  const GroupWorld N = planned_group_world(p, slots, ctx, budget);
  CHECK(N.st.bytes == 0 && N.st.why == AutoStoreWhy::Pinned && N.charge == gsb,
        "group pin env: a negative pin clamps to 0 and still reserves (charge %zu)", N.charge);
  set_es("auto");  // the parser's explicit off-pin: the automatic world, never Pinned
  const GroupWorld V = planned_group_world(p, slots, ctx, budget);
  CHECK(V.st.why != AutoStoreWhy::Pinned && V.st.bytes >= p.store_least && V.st.bytes <= p.store_all &&
            V.charge == (V.st.bytes < p.store_all ? gsb : 0),
        "group pin env: \"auto\" is the automatic world (bytes %zu, why %d, charge %zu)", V.st.bytes, int(V.st.why),
        V.charge);
  set_es("3.5");
  // context: the pin's world is chunk-invariant - the store's bytes and charge identical at 4K and at 128K -
  // while the world's budget_leaves tracks the context exactly: flash_next_model_budget holds
  // slots*slot_state + kv_per_pos*min(ctx, 32768), so the 128K world leaves less by the KV term between 4K
  // and the 32K clamp, and one slot less leaves one slot_state more
  const GroupWorld W4 = planned_group_world(p, slots, 4096, budget);
  const GroupWorld W13 = planned_group_world(p, slots, 131072, budget);
  CHECK(W4.st.bytes == Pp.st.bytes && W4.st.bytes == W13.st.bytes && W4.charge == W13.charge && W4.charge == gsb,
        "group pin env: the pin is the same world at 4K, 8K and 128K (charge %zu vs %zu)", W4.charge, W13.charge);
  CHECK(W4.in.left - W13.in.left == p.kv_per_pos * (32768 - 4096),
        "group pin env: the budget's leaves track the context's KV reserve exactly (%zu vs %zu)", W4.in.left,
        W13.in.left);
  const GroupWorld S1 = planned_group_world(p, 1, ctx, budget);
  CHECK(S1.in.left - Pp.in.left == p.slot_state && S1.charge == gsb,
        "group pin env: one slot fewer: one slot_state more left, same charge (leaves %zu vs %zu, charge %zu vs %zu)",
        S1.in.left, Pp.in.left, S1.charge, Pp.charge);
  // restore the environment: the pin is process-wide and the other cases must see what this one found
  if (prior) setenv("NI_EXPERT_STORE", saved.c_str(), 1);
  else unsetenv("NI_EXPERT_STORE");
  printf("group pin: env -> one parse -> one world: bytes exact, a short pin reserves %zu B, the context moves "
         "the budget's leaves, never the pin\n",
         gsb);
}

}  // namespace

// a GGUF v3 file of one tensor, name [rows, dim] (ne {dim, rows}) of `type`, from its raw blocks
void write_gguf_table(const std::string& path, const std::string& name, uint32_t type, uint64_t dim, uint64_t rows,
                      const std::vector<uint8_t>& data) {
  std::vector<uint8_t> h;
  auto put = [&](const void* p, size_t n) { h.insert(h.end(), static_cast<const uint8_t*>(p), static_cast<const uint8_t*>(p) + n); };
  auto u32 = [&](uint32_t v) { put(&v, 4); };
  auto u64 = [&](uint64_t v) { put(&v, 8); };
  auto str = [&](const std::string& v) { u64(v.size()), put(v.data(), v.size()); };
  put("GGUF", 4), u32(3), u64(1), u64(1);
  str("general.architecture"), u32(8), str("qwen4exp");
  str(name), u32(2), u64(dim), u64(rows), u32(type), u64(0);
  h.resize((h.size() + 31) / 32 * 32, 0);
  h.insert(h.end(), data.begin(), data.end());
  FILE* f = fopen(path.c_str(), "wb");
  fwrite(h.data(), 1, h.size(), f);
  fclose(f);
}

void case_ngram_table(const std::string& dir, std::vector<std::string>& files) {
  constexpr int dim = 160;
  constexpr int64_t rows = 37;
  const int f0 = g_fail;
  std::mt19937 rng(11);
  std::vector<int64_t> ids;
  for (int64_t r = 0; r < rows; ++r) ids.push_back((r * 7) % rows);
  for (const auto& [type, name] : {std::pair<uint32_t, const char*>{gguf::kIQ4_NL, "IQ4_NL"}, {gguf::kQ8_0, "Q8_0"}}) {
    uint32_t be = 0, bb = 0;
    gguf::type_block(type, &be, &bb);
    const size_t rb = dim / be * bb;
    std::vector<uint8_t> data(rb * rows);
    for (auto& b : data) b = uint8_t(rng());
    for (size_t o = 0; o < data.size(); o += bb) {  // a finite fp16 d per block, 2^-10 .. 2^-3
      const _Float16 d = _Float16(std::ldexp(1.0 + double(rng() % 1024) / 1024, -int(3 + rng() % 8)));
      memcpy(&data[o], &d, 2);
    }
    const std::string path = dir + "/ple_" + name + ".gguf";
    write_gguf_table(path, "per_layer_token_embd.weight", type, dim, rows, data);
    files.push_back(path);
    NgramTable t;
    t.open_gguf(path, "per_layer_token_embd.weight", dim);
    CHECK(t.rows() == rows && t.dim() == dim, "GGUF %s table: %lld x %d", name, (long long)t.rows(), t.dim());
    CHECK(t.describe().find(name) != std::string::npos, "GGUF %s table: described as %s", name, t.describe().c_str());
    std::vector<float> got(dim), want(dim), all(size_t(rows) * dim);
    int bad = 0;
    for (int64_t r = 0; r < rows; ++r) {
      t.row(r, got.data());
      gguf::dequantize(type, &data[size_t(r) * rb], want.data(), dim);
      bad += memcmp(got.data(), want.data(), dim * 4) != 0;
    }
    CHECK(!bad, "GGUF %s table: %d of %lld rows differ from gguf::dequantize", name, bad, (long long)rows);
    t.gather(ids.data(), int(rows), 1, all.data());
    for (int64_t i = 0; i < rows; ++i) {
      gguf::dequantize(type, &data[size_t(ids[size_t(i)]) * rb], want.data(), dim);
      bad += memcmp(&all[size_t(i) * dim], want.data(), dim * 4) != 0;
    }
    CHECK(!bad, "GGUF %s table: %d gathered rows differ", name, bad);
  }
  // the affine table: 4-bit codes, bf16 scale and bias per 32, two shards of one safetensors file
  const int64_t sr[2] = {20, 17};
  std::string hdr = "{";
  std::vector<uint8_t> body;
  std::vector<std::vector<uint8_t>> parts;
  for (int k = 0; k < 2; ++k)
    for (const auto& [suf, width] : {std::pair<const char*, int>{"weight", 80}, {"scales", 10}, {"biases", 10}}) {
      std::vector<uint8_t> v(size_t(sr[k]) * width);
      for (size_t i = 0; i < v.size(); ++i) v[i] = uint8_t(rng());
      if (suf[0] != 'w')
        for (size_t i = 0; i < v.size(); i += 2) {  // finite bf16 values, |x| in 2^-8 .. 2^-1
          const uint16_t b = uint16_t(0x3B80 + rng() % 0x380) | uint16_t(rng() % 2 << 15);
          memcpy(&v[i], &b, 2);
        }
      char e[256];
      snprintf(e, sizeof e, "%s\"s.%d.%s\":{\"dtype\":\"%s\",\"shape\":[%lld,%d],\"data_offsets\":[%zu,%zu]}",
               hdr.size() > 1 ? "," : "", k, suf, suf[0] == 'w' ? "U32" : "BF16", (long long)sr[k],
               suf[0] == 'w' ? width / 4 : width / 2, body.size(), body.size() + v.size());
      hdr += e;
      body.insert(body.end(), v.begin(), v.end());
      parts.push_back(v);
    }
  hdr += "}";
  hdr.resize((hdr.size() + 7) / 8 * 8, ' ');
  const std::string path = dir + "/ple.safetensors";
  {
    FILE* f = fopen(path.c_str(), "wb");
    const uint64_t n = hdr.size();
    fwrite(&n, 8, 1, f);
    fwrite(hdr.data(), 1, hdr.size(), f);
    fwrite(body.data(), 1, body.size(), f);
    fclose(f);
  }
  files.push_back(path);
  NgramTable t;
  t.open({{path, "s.0.weight", "s.0.scales", "s.0.biases"}, {path, "s.1.weight", "s.1.scales", "s.1.biases"}},
         NgramTable::Fmt::Affine, dim);
  CHECK(t.rows() == sr[0] + sr[1] && t.file_bytes() == 8 + hdr.size() + body.size(),
        "affine table: %lld rows, %zu bytes mapped (the file once)", (long long)t.rows(), t.file_bytes());
  int bad = 0;
  std::vector<float> got(dim);
  for (int64_t r = 0; r < t.rows(); ++r) {
    const int k = r < sr[0] ? 0 : 1;
    const size_t j = size_t(r - (k ? sr[0] : 0));
    const uint8_t* w = &parts[size_t(3 * k)][j * 80];
    const uint16_t* sc = reinterpret_cast<const uint16_t*>(&parts[size_t(3 * k + 1)][j * 10]);
    const uint16_t* bi = reinterpret_cast<const uint16_t*>(&parts[size_t(3 * k + 2)][j * 10]);
    t.row(r, got.data());
    for (int i = 0; i < dim; ++i) {
      const int c = (w[i / 2] >> (4 * (i % 2))) & 15;
      bad += got[size_t(i)] != bf16_to_f32(sc[i / 32]) * float(c) + bf16_to_f32(bi[i / 32]);
    }
  }
  CHECK(!bad, "affine table: %d values differ from MLX's affine map", bad);
  printf("n-gram table: GGUF IQ4_NL and Q8_0 rows, affine shards: %s\n", g_fail > f0 ? "FAILED" : "ok");
}


// A split tensor's offset belongs to its containing part, whichever part opened the model.
void case_ngram_split_gguf(const std::string& dir, std::vector<std::string>& files) {
  constexpr int dim = 160, rows = 7;
  const int f0 = g_fail;
  const std::string name = "per_layer_token_embd.weight";
  std::mt19937 rng(29);
  FatalRecovery recover;
  size_t cases = 0;
  for (uint32_t type : {gguf::kIQ4_NL, gguf::kQ8_0}) {
    uint32_t be = 0, bb = 0;
    gguf::type_block(type, &be, &bb);
    const size_t rb = dim / be * bb;
    std::vector<uint8_t> data(rb * rows);
    for (auto& b : data) b = uint8_t(rng());
    for (size_t o = 0; o < data.size(); o += bb) {
      const _Float16 d = _Float16(0.125);
      memcpy(&data[o], &d, 2);
    }
    std::vector<float> oracle(dim);
    gguf::dequantize(type, data.data(), oracle.data(), dim);
    CHECK(std::any_of(oracle.begin(), oracle.end(), [](float v) { return v != 0.0f; }),
          "split GGUF %s: fixture differs from zero-filled other part", gguf::type_name(type).c_str());
    for (int target_part : {0, 1})
      for (bool shorter : {false, true}) {
        std::vector<uint8_t> image[2];
        std::string paths[2];
        for (int part = 0; part < 2; ++part) {
          const bool target = part == target_part;
          auto& h = image[part];
          auto put = [&](const void* p, size_t n) {
            h.insert(h.end(), static_cast<const uint8_t*>(p), static_cast<const uint8_t*>(p) + n);
          };
          auto u32 = [&](uint32_t v) { put(&v, 4); };
          auto u64 = [&](uint64_t v) { put(&v, 8); };
          auto str = [&](const std::string& v) { u64(v.size()), put(v.data(), v.size()); };
          put("GGUF", 4), u32(3), u64(target ? 2 : 1), u64(5);
          str("general.architecture"), u32(8), str("qwen4exp");
          str("general.alignment"), u32(4), u32(target ? 64 : 32);
          str("split.count"), u32(4), u32(2);
          str("split.no"), u32(4), u32(uint32_t(part));
          str("split.tensors.count"), u32(10), u64(3);
          str("padding." + std::to_string(part)), u32(1), u64(16), u32(gguf::kF32), u64(0);
          if (target) str(name), u32(2), u64(dim), u64(rows), u32(type), u64(128);
          const size_t alignment = target ? 64 : 32;
          h.resize((h.size() + alignment - 1) / alignment * alignment, 0);
          h.resize(h.size() + (target ? 128 : 64), 0);
          if (target) h.insert(h.end(), data.begin(), data.end());
          char suffix[96];
          snprintf(suffix, sizeof suffix, "/ple_split_%u_%d_%d-%05d-of-00002.gguf", type, target_part,
                   int(shorter), part + 1);
          paths[part] = dir + suffix;
          files.push_back(paths[part]);
        }
        // The long other part contains valid but wrong zero blocks at the target's absolute offset.
        // The short other part is also valid: it ends after its own unrelated tensor.
        if (!shorter) image[1 - target_part].resize(image[target_part].size(), 0);
        for (int part = 0; part < 2; ++part) {
          std::ofstream f(paths[part], std::ios::binary);
          f.write(reinterpret_cast<const char*>(image[part].data()), image[part].size());
        }
        for (int entry_part : {0, 1}) {
          ++cases;
          gguf::File g(paths[entry_part]);
          const gguf::Tensor* tensor = g.find(name);
          const gguf::Tensor* padding = g.find("padding." + std::to_string(1 - target_part));
          CHECK(tensor && padding && tensor->part == target_part && tensor->offset != padding->offset &&
                    (shorter ? image[1 - target_part].size() < tensor->offset + data.size()
                             : image[1 - target_part].size() == image[target_part].size()),
                "split GGUF fixture %zu: distinct offsets and %s other part", cases, shorter ? "short" : "same-size");
          if (!tensor) continue;
          std::vector<uint8_t> raw(data.size());
          g.read(*tensor, 0, raw.data(), raw.size());
          CHECK(raw == data, "split GGUF fixture %zu: part-aware GGUF reader matches raw blocks", cases);
          NgramTable t;
          try {
            t.open_gguf(paths[entry_part], name, dim);
          } catch (const FatalError& e) {
            CHECK(false, "split GGUF %s target part %d opened via %d (%s other): %s", gguf::type_name(type).c_str(),
                  target_part, entry_part, shorter ? "short" : "same-size", e.what());
            continue;
          }
          CHECK(t.rows() == rows && t.dim() == dim && t.file_bytes() == image[target_part].size(),
                "split GGUF fixture %zu: shape and containing-part mapping size", cases);
          std::vector<float> got(dim), want(dim), all(size_t(rows + 2) * dim);
          int bad = 0;
          for (int r = 0; r < rows; ++r) {
            t.row(r, got.data());
            gguf::dequantize(type, data.data() + size_t(r) * rb, want.data(), dim);
            bad += memcmp(got.data(), want.data(), dim * sizeof(float)) != 0;
          }
          const int64_t ids[rows + 2] = {6, 0, 3, 3, 1, 5, 2, 6, 4};
          t.gather(ids, rows + 2, 1, all.data());
          for (int i = 0; i < rows + 2; ++i) {
            gguf::dequantize(type, data.data() + size_t(ids[i]) * rb, want.data(), dim);
            bad += memcmp(all.data() + size_t(i) * dim, want.data(), dim * sizeof(float)) != 0;
          }
          CHECK(!bad, "split GGUF %s target part %d opened via %d (%s other): %d row/gather mismatches",
                gguf::type_name(type).c_str(), target_part, entry_part, shorter ? "short" : "same-size", bad);
        }
      }
  }
  printf("n-gram split GGUF: %zu format/part/entry/size cases: %s\n", cases, g_fail > f0 ? "FAILED" : "ok");
}


// A truncated PLE table must fail admission, before a mapped row is accessed.
void case_ngram_bounds(const std::string& dir, std::vector<std::string>& files) {
  using nlohmann::json;
  const std::string path = dir + "/ngram_table.bin";
  files.push_back(path);
  FatalRecovery recover;
  size_t cases = 0;
  auto write = [&](const json& h, size_t bytes) {
    const std::string text = h.dump();
    const uint64_t len = text.size();
    std::ofstream f(path, std::ios::binary);
    f.write(reinterpret_cast<const char*>(&len), 8);
    f.write(text.data(), text.size());
    const std::vector<char> body(bytes, 0);
    f.write(body.data(), body.size());
  };
  auto reject = [&](NgramTable::Fmt fmt, int dim = 64) {
    bool caught = false;
    try {
      NgramTable t;
      t.open({{path, "weight", "scales", "biases"}}, fmt, dim);
    } catch (const FatalError& e) { caught = std::string(e.what()).find("n-gram table:") != std::string::npos; }
    CHECK(caught, "n-gram table rejects malformed fixture %zu", cases);
    ++cases;
  };
  const json dense = {{"weight", {{"dtype", "BF16"}, {"shape", {2, 64}}, {"data_offsets", {0, 256}}}}};
  write(dense, 0); reject(NgramTable::Fmt::BF16);  // first: safe baseline failure, no row access
  for (const json& offsets : {json::array({0, 254}), json::array({8, 256}), json::array({256, 0}),
                              json::array({-1, 255}), json::array({0, UINT64_MAX}), json::array({0})}) {
    json h = dense; h["weight"]["data_offsets"] = offsets; write(h, 256); reject(NgramTable::Fmt::BF16);
  }
  for (const json& shape : {json::array({-1, 64}), json::array({2, 32}), json::array({UINT64_MAX, 64}),
                            json::array({INT64_MAX, 64}), json::array({2}), json::array({2, 64, 1})}) {
    json h = dense; h["weight"]["shape"] = shape; write(h, 256); reject(NgramTable::Fmt::BF16);
  }
  { json h = dense; h["weight"]["dtype"] = "F16"; write(h, 256); reject(NgramTable::Fmt::BF16); }
  { json h = dense; h["weight"].erase("shape"); h["z"] = dense["weight"]; write(h, 256); reject(NgramTable::Fmt::BF16); }
  for (uint64_t declared : {uint64_t(1), UINT64_MAX, uint64_t(1024)}) {
    { std::ofstream f(path, std::ios::binary); f.write(reinterpret_cast<const char*>(&declared), 8); f << "{}"; }
    reject(NgramTable::Fmt::BF16);
  }
  { std::ofstream f(path, std::ios::binary); f << "short"; }
  reject(NgramTable::Fmt::BF16);
  { std::ofstream f(path, std::ios::binary); uint64_t n = 2; f.write(reinterpret_cast<const char*>(&n), 8); f << "xx"; }
  reject(NgramTable::Fmt::BF16);
  const json affine = {
      {"weight", {{"dtype", "U32"}, {"shape", {2, 8}}, {"data_offsets", {0, 64}}}},
      {"scales", {{"dtype", "BF16"}, {"shape", {2, 1}}, {"data_offsets", {64, 68}}}},
      {"biases", {{"dtype", "BF16"}, {"shape", {2, 1}}, {"data_offsets", {68, 72}}}}};
  for (const char* name : {"scales", "biases"}) {
    json h = affine; h[name]["shape"] = {1, 2}; write(h, 72); reject(NgramTable::Fmt::Affine);
    h = affine; h[name]["dtype"] = "F16"; write(h, 72); reject(NgramTable::Fmt::Affine);
  }
  write(affine, 70); reject(NgramTable::Fmt::Affine);
  write(dense, 256); reject(NgramTable::Fmt::BF16, 0);
  // Complete valid BF16, FP8 and affine mappings still read exact zeros. Affine row/gather arithmetic is
  // independently checked with nonzero weights and two uneven shards in case_ngram_table above.
  for (NgramTable::Fmt fmt : {NgramTable::Fmt::BF16, NgramTable::Fmt::F8E4M3, NgramTable::Fmt::Affine}) {
    json h = fmt == NgramTable::Fmt::Affine ? affine : dense;
    size_t bytes = fmt == NgramTable::Fmt::Affine ? 72 : 256;
    if (fmt == NgramTable::Fmt::F8E4M3) { h["weight"]["dtype"] = "F8_E4M3"; h["weight"]["data_offsets"] = {0, 128}; bytes = 128; }
    write(h, bytes);
    NgramTable t; t.open({{path, "weight", "scales", "biases"}}, fmt, 64);
    std::vector<float> out(66, 123.0f); t.row(1, out.data() + 1);
    CHECK(t.rows() == 2 && out.front() == 123.0f && out.back() == 123.0f &&
              std::all_of(out.begin() + 1, out.end() - 1, [](float v) { return v == 0.0f; }),
          "valid n-gram mapping and guarded row survive header validation");
  }
  printf("n-gram bounds: %zu rejected fixtures, 3 valid formats\n", cases);
}

// Compare the mapped row path against a bit-at-a-time code reader. Cover vector groups,
// generic widths/group boundaries, all code values, and BF16 exceptional coefficients.
void case_ngram_affine_rows(const std::string& dir, std::vector<std::string>& files) {
  const int f0 = g_fail, saved_rounding = std::fegetround();
  const uint16_t edge[] = {0, 0x8000, 1, 0x8001, 0x007f, 0x0080, 0x3b80, 0x3f80, 0xbf80,
                           0x7f7f, 0xff7f, 0x7f80, 0xff80, 0x7fc1, 0x7f81, 0xffc1};
  struct Shape { int dim, gs, bits; };
  size_t values = 0;
  for (auto [dim, gs, bits] : {Shape{160, 32, 4}, {192, 64, 4}, {256, 128, 4}, {40, 5, 4},
                              {96, 3, 4}, {160, 32, 8}, {160, 32, 6}, {192, 32, 3}, {160, 32, 2}}) {
    constexpr int rows = 256;
    const int groups = dim / gs, rb = dim * bits / 8, mask = (1 << bits) - 1;
    std::vector<uint8_t> w(size_t(rows) * rb);
    std::vector<uint16_t> scales(size_t(rows) * groups), biases(scales.size());
    for (int r = 0; r < rows; ++r) {
      for (int i = 0; i < dim; ++i) {
        const int code = (r + i * 13) & mask;
        for (int b = 0; b < bits; ++b)
          w[size_t(r) * rb + (i * bits + b) / 8] |= uint8_t(((code >> b) & 1) << ((i * bits + b) % 8));
      }
      for (int g = 0; g < groups; ++g) {
        scales[size_t(r) * groups + g] = edge[(r / 16 + g) % 16];
        biases[size_t(r) * groups + g] = edge[(r + g) % 16];
      }
    }
    const size_t ws = w.size(), ss = scales.size() * 2;
    char hdr[600];
    snprintf(hdr, sizeof hdr,
             "{\"w\":{\"dtype\":\"U32\",\"shape\":[%d,%d],\"data_offsets\":[0,%zu]},"
             "\"s\":{\"dtype\":\"BF16\",\"shape\":[%d,%d],\"data_offsets\":[%zu,%zu]},"
             "\"b\":{\"dtype\":\"BF16\",\"shape\":[%d,%d],\"data_offsets\":[%zu,%zu]}}",
             rows, rb / 4, ws, rows, groups, ws, ws + ss, rows, groups, ws + ss, ws + 2 * ss);
    std::string h = hdr;
    h.resize((h.size() + 7) / 8 * 8, ' ');
    const std::string path = dir + "/affine_" + std::to_string(dim) + "_" + std::to_string(gs) + "_" +
                             std::to_string(bits) + ".safetensors";
    FILE* f = fopen(path.c_str(), "wb");
    if (!f) fatal("cannot create n-gram row fixture");
    const uint64_t n = h.size();
    fwrite(&n, 8, 1, f); fwrite(h.data(), 1, h.size(), f); fwrite(w.data(), 1, ws, f);
    fwrite(scales.data(), 1, ss, f); fwrite(biases.data(), 1, ss, f); fclose(f);
    files.push_back(path);
    NgramTable table;
    table.open({{path, "w", "s", "b"}}, NgramTable::Fmt::Affine, dim, bits, gs);
    std::vector<float> got(size_t(dim) + 2, 123456.25f);
    for (int rounding : {FE_TONEAREST, FE_UPWARD, FE_DOWNWARD, FE_TOWARDZERO}) {
      std::fesetround(rounding);
      int bad = 0;
      for (int r = 0; r < rows; ++r) {
        table.row(r, got.data() + 1);
        bad += got.front() != 123456.25f || got.back() != 123456.25f;
        for (int i = 0; i < dim; ++i) {
          unsigned code = 0;
          for (int b = 0; b < bits; ++b)
            code |= unsigned((w[size_t(r) * rb + (i * bits + b) / 8] >> ((i * bits + b) % 8)) & 1) << b;
          const float want = bf16_to_f32(scales[size_t(r) * groups + i / gs]) * float(code) +
                             bf16_to_f32(biases[size_t(r) * groups + i / gs]);
          bad += memcmp(&want, &got[size_t(i) + 1], sizeof(float)) != 0;
          ++values;
        }
      }
      CHECK(!bad, "n-gram affine rows: dim=%d group=%d bits=%d rounding=%d: %d mismatches", dim, gs, bits, rounding, bad);
    }
  }
  std::fesetround(saved_rounding);
  printf("n-gram affine rows: %zu bitwise values and output guards: %s\n", values, g_fail > f0 ? "FAILED" : "ok");
}

template <typename F>
void await_test(F done, const char* why) {
  const auto end = std::chrono::steady_clock::now() + std::chrono::seconds(5);
  while (!done()) {
    if (std::chrono::steady_clock::now() >= end) fatal("shutdown test: timed out waiting for %s", why);
    std::this_thread::yield();
  }
}

bool expert_exact(const Arena& a, const SlotLayout& lay, uint32_t l, uint32_t e, uint32_t E) {
  const uint8_t* s = slot_bytes(a, lay, a.table[size_t(l) * E + e]);
  const uint32_t at[6] = {lay.gc, lay.gd, lay.uc, lay.ud, lay.dc, lay.dd};
  for (uint32_t j = 0; j < 6; ++j) {
    const uint32_t len = j % 2 ? lay.ud - lay.gd : lay.uc;
    for (uint32_t i = 0; i < len; ++i)
      if (s[at[j] + i] != byte_of(l, j, e, i)) return false;
  }
  return true;
}

enum class AdmissionCase {
  LateShort, Empty, PastEof, PastOffMax, OffsetWrap, ProductWrap, AdditionWrap,
  NegativeFile, LargeFile, BadLength, Directory, Device, Fifo, FifoLink, Missing,
  Regular, RegularLink, ZeroStride, OverlapStride, OneExpert, EofStaged, EofDirect, RuntimeShort
};

struct AdmissionSpec {
  const char* name;
  AdmissionCase kind;
  const char* diagnostic;
};

constexpr AdmissionSpec admission_cases[] = {
    {"late-short", AdmissionCase::LateShort, "expert store: invalid extent"},
    {"empty", AdmissionCase::Empty, "expert store: invalid extent"},
    {"past-eof", AdmissionCase::PastEof, "expert store: invalid extent"},
    {"past-off-max", AdmissionCase::PastOffMax, "expert store: invalid extent"},
    {"offset-wrap", AdmissionCase::OffsetWrap, "expert store: invalid extent"},
    {"product-wrap", AdmissionCase::ProductWrap, "expert store: invalid extent"},
    {"addition-wrap", AdmissionCase::AdditionWrap, "expert store: invalid extent"},
    {"negative-file", AdmissionCase::NegativeFile, "expert store: a layer's planes do not match the slot layout"},
    {"large-file", AdmissionCase::LargeFile, "expert store: a layer's planes do not match the slot layout"},
    {"bad-length", AdmissionCase::BadLength, "expert store: a layer's planes do not match the slot layout"},
    {"directory", AdmissionCase::Directory, "expert store: not a regular file"},
    {"device", AdmissionCase::Device, "expert store: not a regular file"},
    {"fifo", AdmissionCase::Fifo, "expert store: not a regular file"},
    {"fifo-link", AdmissionCase::FifoLink, "expert store: not a regular file"},
    {"missing", AdmissionCase::Missing, "expert store: cannot open"},
    {"regular", AdmissionCase::Regular, nullptr},
    {"regular-link", AdmissionCase::RegularLink, nullptr},
    {"zero-stride", AdmissionCase::ZeroStride, nullptr},
    {"overlap-stride", AdmissionCase::OverlapStride, nullptr},
    {"one-expert", AdmissionCase::OneExpert, nullptr},
    {"eof-staged", AdmissionCase::EofStaged, nullptr},
    {"eof-direct", AdmissionCase::EofDirect, nullptr},
    {"runtime-short", AdmissionCase::RuntimeShort, "expert store: short read"},
};

uint64_t admission_file_size(const std::string& path) {
  struct stat st;
  if (stat(path.c_str(), &st) || st.st_size < 0) fatal("admission test: cannot stat fixture");
  return uint64_t(st.st_size);
}

void admission_truncate(const std::string& path, uint64_t bytes) {
  if (truncate(path.c_str(), off_t(bytes))) fatal("admission test: cannot truncate fixture");
}

void admission_relocate_code(Pack& p) {
  PlaneSrc& pl = p.layers.back().p[4];
  if (pl.len != 32768) fatal("admission test: EOF fixture must use a 32 KiB code plane");
  pl.off = admission_file_size(p.files[size_t(pl.file)]) | uint64_t(1);
  std::vector<uint8_t> bytes(size_t(pl.len) * p.E);
  for (uint32_t e = 0; e < p.E; ++e)
    for (uint32_t i = 0; i < pl.len; ++i) bytes[size_t(e) * pl.len + i] = byte_of(3, 4, e, i);
  const int fd = open(p.files[size_t(pl.file)].c_str(), O_WRONLY);
  if (fd < 0) fatal("admission test: cannot open EOF fixture");
  size_t done = 0;
  while (done < bytes.size()) {
    const ssize_t n = pwrite(fd, bytes.data() + done, bytes.size() - done, off_t(pl.off + done));
    if (n < 0 && errno == EINTR) continue;
    if (n <= 0) fatal("admission test: cannot write EOF fixture");
    done += size_t(n);
  }
  if (close(fd)) fatal("admission test: cannot close EOF fixture");
  if (admission_file_size(p.files[size_t(pl.file)]) != pl.off + uint64_t(p.E) * pl.len || !(pl.off % 16384))
    fatal("admission test: code plane is not unaligned at exact EOF");
}

bool admission_expert_exact(const Arena& a, const Pack& p, AdmissionCase kind, uint32_t l, uint32_t e) {
  if (kind != AdmissionCase::ZeroStride && kind != AdmissionCase::OverlapStride)
    return expert_exact(a, p.lay, l, e, p.E);
  const uint8_t* s = slot_bytes(a, p.lay, a.table[size_t(l) * p.E + e]);
  const uint32_t at[6] = {p.lay.gc, p.lay.gd, p.lay.uc, p.lay.ud, p.lay.dc, p.lay.dd};
  for (uint32_t j = 0; j < 6; ++j) {
    const PlaneSrc& pl = p.layers[l].p[j];
    for (uint32_t i = 0; i < pl.len; ++i) {
      const uint64_t pos = l == 3 && j == 4 ? uint64_t(e) * pl.stride + i : uint64_t(e) * pl.len + i;
      if (s[at[j] + i] != byte_of(l, j, uint32_t(pos / pl.len), uint32_t(pos % pl.len))) return false;
    }
  }
  return true;
}

int admission_probe(const AdmissionSpec& spec, const std::string& dir) {
  if (std::signal(SIGALRM, [](int) {
        constexpr char msg[] = "ADMISSION_WATCHDOG_EXPIRED\n";
        (void)write(STDERR_FILENO, msg, sizeof(msg) - 1);
        std::_Exit(124);
      }) == SIG_ERR) fatal("admission test: cannot install watchdog");
  sigset_t alarm_signal;
  sigemptyset(&alarm_signal);
  sigaddset(&alarm_signal, SIGALRM);
  if (sigprocmask(SIG_UNBLOCK, &alarm_signal, nullptr)) fatal("admission test: cannot unblock watchdog");
  alarm(15);
  Pack p = make_pack(dir, 4, spec.kind == AdmissionCase::OneExpert ? 1 : 4);
  PlaneSrc& late = p.layers.back().p[5];
  PlaneSrc& code = p.layers.back().p[4];
  const uint64_t max = std::numeric_limits<uint64_t>::max();
  switch (spec.kind) {
    case AdmissionCase::LateShort:
      admission_truncate(p.files[1], late.off + uint64_t(p.E - 1) * late.stride + late.len - 1);
      break;
    case AdmissionCase::Empty: admission_truncate(p.files[0], 0); break;
    case AdmissionCase::PastEof: late.off = admission_file_size(p.files[1]) + 1; break;
    case AdmissionCase::PastOffMax: late.off = uint64_t(std::numeric_limits<off_t>::max()) + 1; break;
    case AdmissionCase::OffsetWrap: late.off = max - late.len / 2; break;
    case AdmissionCase::ProductWrap: late.stride = max / 3 + 1; break;
    case AdmissionCase::AdditionWrap: late.stride = max / 3; break;
    case AdmissionCase::NegativeFile: late.file = -1; break;
    case AdmissionCase::LargeFile: late.file = int(p.files.size()); break;
    case AdmissionCase::BadLength: --late.len; break;
    case AdmissionCase::Directory:
      if (mkdir((dir + "/source-dir").c_str(), 0700)) fatal("admission test: cannot create directory fixture");
      p.files[1] = dir + "/source-dir";
      break;
    case AdmissionCase::Device: p.files[1] = "/dev/null"; break;
    case AdmissionCase::Fifo:
    case AdmissionCase::FifoLink:
      if (mkfifo((dir + "/source-fifo").c_str(), 0600)) fatal("admission test: cannot create FIFO fixture");
      p.files[1] = dir + "/source-fifo";
      if (spec.kind == AdmissionCase::FifoLink) {
        if (symlink("source-fifo", (dir + "/fifo-link").c_str())) fatal("admission test: cannot symlink FIFO");
        p.files[1] = dir + "/fifo-link";
      }
      break;
    case AdmissionCase::Missing: p.files[1] = dir + "/missing"; break;
    case AdmissionCase::RegularLink:
      if (symlink("b.safetensors", (dir + "/regular-link").c_str())) fatal("admission test: cannot symlink fixture");
      p.files[1] = dir + "/regular-link";
      break;
    case AdmissionCase::ZeroStride: code.stride = 0; break;
    case AdmissionCase::OverlapStride: code.stride = code.len / 2; break;
    case AdmissionCase::OneExpert: code.stride = max; break;
    case AdmissionCase::EofStaged:
    case AdmissionCase::EofDirect: admission_relocate_code(p); break;
    case AdmissionCase::Regular:
    case AdmissionCase::RuntimeShort: break;
  }
  Arena a(p.lay, 3 * p.E, 4, p.E);
  Event ev;
  ExpertCache::Options o;
  o.fill = false;
  o.readers = 1;
  o.direct = spec.kind == AdmissionCase::EofDirect;
  admission_observing = true;
  admission_mark(admission_setup);
  {
    ExpertCache c(p.files, p.layers, p.E, p.lay, 3 * p.E, a.m, ev.sync(), o);
    if (spec.diagnostic && spec.kind != AdmissionCase::RuntimeShort) {
      admission_mark(admission_returned);
      std::_Exit(90);
    }
    admission_mark(admission_constructed);
    if (c.complete() || admission_workers != 2 || admission_reads != 0)
      fatal("admission test: expected incomplete cache, two worker starts and zero construction reads");
    admission_mark(admission_cold);
    if (spec.kind == AdmissionCase::RuntimeShort)
      admission_truncate(p.files[1], late.off + uint64_t(p.E - 1) * late.stride + late.len - 1);
    uint64_t value = 0;
    for (uint32_t l = 0; l < 4; ++l)
      for (uint32_t e = 0; e < p.E; ++e) {
        if (spec.kind == AdmissionCase::RuntimeShort && (l != 3 || e != p.E - 1)) continue;
        ExpertCache::Req r;
        r.layer = int(l);
        r.ids = &e;
        r.n = 1;
        r.ready = ++value;
        r.go = ++value;
        c.post(r);
        ev.v.store(r.ready, std::memory_order_release);
        while (ev.v.load(std::memory_order_acquire) < r.go) std::this_thread::yield();
        if (!admission_expert_exact(a, p, spec.kind, l, e)) fatal("admission test: routed bytes differ");
      }
    admission_mark(admission_bytes);
  }
  admission_observing = false;
  alarm(0);
  return 0;
}

struct AdmissionResult {
  std::string output;
  int status = 0, error = 0;
  bool spawned = false, timed_out = false, reaped = false, eof = false, overflow = false;
};

AdmissionResult supervise_admission(const std::string& executable, const AdmissionSpec& spec, const std::string& dir) {
  AdmissionResult r;
  int pipefd[2];
  if (pipe(pipefd)) { r.error = errno; return r; }
  for (int& fd : pipefd) {
    const int copy = fcntl(fd, F_DUPFD_CLOEXEC, 3);
    const int saved = errno;
    close(fd);
    fd = copy;
    if (copy < 0) { r.error = saved; break; }
  }
  if (!r.error && fcntl(pipefd[0], F_SETFL, O_NONBLOCK) < 0) r.error = errno;
  posix_spawn_file_actions_t actions;
  posix_spawnattr_t attr;
  bool actions_ready = false, attr_ready = false;
  pid_t pid = -1;
  const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(10);
  if (!r.error) {
    r.error = posix_spawn_file_actions_init(&actions);
    actions_ready = !r.error;
  }
  if (!r.error) {
    r.error = posix_spawnattr_init(&attr);
    attr_ready = !r.error;
  }
  if (!r.error) r.error = posix_spawn_file_actions_adddup2(&actions, pipefd[1], STDOUT_FILENO);
  if (!r.error) r.error = posix_spawn_file_actions_adddup2(&actions, pipefd[1], STDERR_FILENO);
  if (!r.error) r.error = posix_spawn_file_actions_addclose(&actions, pipefd[0]);
  if (!r.error) r.error = posix_spawn_file_actions_addclose(&actions, pipefd[1]);
  if (!r.error) r.error = posix_spawnattr_setpgroup(&attr, 0);
  if (!r.error) r.error = posix_spawnattr_setflags(&attr, POSIX_SPAWN_SETPGROUP);
  if (!r.error) {
    char* args[] = {const_cast<char*>(executable.c_str()), const_cast<char*>("--admission-probe"),
                    const_cast<char*>(spec.name), const_cast<char*>(dir.c_str()), nullptr};
    r.error = posix_spawn(&pid, executable.c_str(), &actions, &attr, args, environ);
    r.spawned = !r.error;
  }
  if (attr_ready) posix_spawnattr_destroy(&attr);
  if (actions_ready) posix_spawn_file_actions_destroy(&actions);
  if (pipefd[1] >= 0) close(pipefd[1]);
  if (r.error) {
    if (pipefd[0] >= 0) close(pipefd[0]);
    return r;
  }
  auto drain = [&] {
    char buf[4096];
    for (int i = 0; i < 16 && !r.eof; ++i) {
      const ssize_t n = read(pipefd[0], buf, sizeof(buf));
      if (n > 0) {
        if (r.output.size() + size_t(n) <= 65536) r.output.append(buf, size_t(n));
        else r.overflow = true;
      } else if (n == 0) r.eof = true;
      else if (errno != EINTR && errno != EAGAIN && errno != EWOULDBLOCK) { r.error = errno; break; }
      else if (errno != EINTR) break;
    }
  };
  auto pause = [&] {
    struct pollfd fd = {r.eof ? -1 : pipefd[0], POLLIN, 0};
    if (poll(&fd, 1, 10) < 0 && errno != EINTR) r.error = errno;
  };
  for (;;) {
    drain();
    if (std::chrono::steady_clock::now() >= deadline) { r.timed_out = true; break; }
    siginfo_t info{};
    const int seen = waitid(P_PID, id_t(pid), &info, WEXITED | WNOHANG | WNOWAIT);
    if (seen == 0 && info.si_pid == pid) break;
    if (seen < 0 && errno != EINTR) { r.error = errno; break; }
    if (r.error) break;
    pause();
  }
  if (kill(-pid, SIGKILL) < 0 && errno != ESRCH) {
    const int signal_error = errno;
    bool no_live_members = false;
    if (signal_error == EPERM) {
      siginfo_t info{};
      if (waitid(P_PID, id_t(pid), &info, WEXITED | WNOHANG | WNOWAIT) == 0 && info.si_pid == pid) {
        pid_t members[2]{};
        errno = 0;
        const int bytes = proc_listpids(PROC_PGRP_ONLY, uint32_t(pid), members, sizeof(members));
        no_live_members = errno == 0 && (bytes == 0 || (bytes == int(sizeof(pid_t)) && members[0] == pid));
      }
    }
    if (!no_live_members) r.error = signal_error;
  }
  const auto cleanup_end = std::chrono::steady_clock::now() + std::chrono::seconds(2);
  while (std::chrono::steady_clock::now() < cleanup_end) {
    drain();
    const pid_t got = waitpid(pid, &r.status, WNOHANG);
    if (got == pid) { r.reaped = true; break; }
    if (got < 0 && errno != EINTR) { r.error = errno; break; }
    pause();
  }
  const auto drain_end = std::min(cleanup_end, std::chrono::steady_clock::now() + std::chrono::milliseconds(250));
  while (!r.eof && std::chrono::steady_clock::now() < drain_end) { drain(); if (!r.eof) pause(); }
  close(pipefd[0]);
  return r;
}

size_t admission_count(const std::string& output, const char* marker) {
  size_t count = 0, at = 0;
  while ((at = output.find(marker, at)) != std::string::npos) { ++count; at += strlen(marker); }
  return count;
}

void case_admission() {
  uint32_t size = 1024;
  std::vector<char> executable(size);
  if (_NSGetExecutablePath(executable.data(), &size)) {
    executable.resize(size);
    if (_NSGetExecutablePath(executable.data(), &size)) fatal("admission test: cannot resolve self executable");
  }
  for (const AdmissionSpec& spec : admission_cases) {
    const char* tmp = getenv("TMPDIR");
    const std::string pattern = std::string(tmp && *tmp ? tmp : "/tmp") + "/fn_store_admission.XXXXXX";
    std::vector<char> name(pattern.begin(), pattern.end());
    name.push_back('\0');
    if (!mkdtemp(name.data())) fatal("admission test: mkdtemp failed");
    const std::string dir = name.data();
    const AdmissionResult r = supervise_admission(executable.data(), spec, dir);
    const bool normal = !r.error && !r.timed_out && r.reaped && r.eof && !r.overflow && WIFEXITED(r.status);
    const bool runtime = spec.kind == AdmissionCase::RuntimeShort;
    const size_t setup = admission_count(r.output, admission_setup), workers = admission_count(r.output, admission_worker);
    const size_t reads = admission_count(r.output, admission_read), constructed = admission_count(r.output, admission_constructed);
    const size_t setup_at = r.output.find(admission_setup);
    const size_t diagnostic_at = spec.diagnostic ? r.output.find(spec.diagnostic) : std::string::npos;
    bool ok = normal && setup == 1 && admission_count(r.output, admission_returned) == 0;
    if (spec.diagnostic && !runtime) {
      ok = ok && WEXITSTATUS(r.status) == 1 && diagnostic_at != std::string::npos && setup_at < diagnostic_at &&
           workers == 0 && reads == 0 && constructed == 0;
    } else {
      const size_t constructed_at = r.output.find(admission_constructed), cold_at = r.output.find(admission_cold);
      const size_t read_at = r.output.find(admission_read);
      ok = ok && workers == 2 && constructed == 1 && admission_count(r.output, admission_cold) == 1 &&
           setup_at < constructed_at && constructed_at < cold_at && cold_at < read_at && read_at != std::string::npos;
      if (runtime)
        ok = ok && WEXITSTATUS(r.status) == 1 && diagnostic_at != std::string::npos && read_at < diagnostic_at &&
             admission_count(r.output, admission_bytes) == 0;
      else
        ok = ok && WEXITSTATUS(r.status) == 0 && admission_count(r.output, admission_bytes) == 1 &&
             read_at < r.output.find(admission_bytes);
    }
    CHECK(ok, "admission %s: status=%d error=%d timeout=%d reaped=%d eof=%d overflow=%d setup=%zu workers=%zu reads=%zu\n%s",
          spec.name, r.status, r.error, r.timed_out, r.reaped, r.eof, r.overflow, setup, workers, reads, r.output.c_str());
    printf("admission %s: %s\n", spec.name, ok ? "ok" : "FAILED");
    if (!r.spawned || r.reaped) {
      for (const char* file : {"a.safetensors", "b.safetensors", "regular-link", "source-fifo", "fifo-link"})
        if (unlink((dir + "/" + file).c_str()) && errno != ENOENT) CHECK(false, "admission: cannot unlink owned %s", file);
      if (rmdir((dir + "/source-dir").c_str()) && errno != ENOENT) CHECK(false, "admission: cannot remove owned source-dir");
      CHECK(rmdir(dir.c_str()) == 0, "admission: cannot remove owned fixture directory %s", dir.c_str());
    } else {
      CHECK(false, "admission: cleanup deadline expired; retained owned fixture directory %s", dir.c_str());
    }
  }
}

void check_drained_arena(const Arena& a, const Pack& p, uint32_t layer, uint32_t expert) {
  const size_t bytes = size_t(a.m.per_chunk) * p.lay.bytes;
  for (uint8_t* m : a.mem)
    if (mprotect(m, bytes, PROT_READ)) fatal("shutdown test: mprotect read-only failed");
  CHECK(expert_exact(a, p.lay, layer, expert, p.E), "shutdown: expert bytes incomplete after destruction");
  const uint8_t* used = slot_bytes(a, p.lay, a.m.table[size_t(layer) * p.E + expert]);
  bool unused_intact = true;
  for (uint8_t* m : a.mem)
    for (uint32_t s = 0; s < a.m.per_chunk; ++s) {
      const uint8_t* slot = m + size_t(s) * p.lay.bytes;
      if (slot == used) continue;
      for (uint32_t i = 0; i < p.lay.bytes; ++i) unused_intact &= slot[i] == 0xEE;
    }
  CHECK(unused_intact, "shutdown: a read wrote outside its admitted slot");
  for (uint8_t* m : a.mem)
    if (mprotect(m, bytes, PROT_READ | PROT_WRITE)) fatal("shutdown test: mprotect restore failed");
}

void check_shutdown_probe(ShutdownProbe& p) {
  p.returned = true;
  CHECK(p.joined && p.pending_zero, "shutdown: pending reads remain after reader joins");
  CHECK(p.started == 6 && p.completed == 6, "shutdown: read %d, completed %d of six planes", int(p.started),
        int(p.completed));
}

void case_shutdown_demand(const Pack& p, bool before_enqueue) {
  alarm(10);
  Arena a(p.lay, 3 * p.E, uint32_t(p.layers.size()), p.E);
  ShutdownProbe probe(!before_enqueue);
  ExpertCache::Options o;
  o.fill = false;
  o.readers = 1;
  ExpertCache* raw = nullptr;
  bool valid_go = false;
  ExpertCache::Sync sync{[] { return uint64_t(1); }, [&](uint64_t v) {
    valid_go = v == 2 && ExpertCacheTestAccess::pending(*raw, 0) == 0 && expert_exact(a, p.lay, 0, 0, p.E);
  }};
  auto c = std::make_unique<ExpertCache>(p.files, p.layers, p.E, p.lay, 3 * p.E, a.m, sync, o);
  raw = c.get();
  std::unique_lock<std::mutex> io;
  if (before_enqueue) io = ExpertCacheTestAccess::hold_io(*c);
  const uint32_t expert = 0;
  ExpertCache::Req r;
  r.layer = 0;
  r.ids = &expert;
  r.n = 1;
  r.ready = 1;
  r.go = 2;
  c->post(r);
  if (before_enqueue) {
    await_test([&] { return ExpertCacheTestAccess::pending(*raw, 0) == 6; }, "demand before enqueue");
  } else {
    await_test([&] { return probe.first_read.load(); }, "first dequeued demand read");
    CHECK(ExpertCacheTestAccess::pending(*raw, 0) == 6, "shutdown demand: reads escaped first-reader gate");
  }
  std::thread destroy([owned = std::move(c)]() mutable { owned.reset(); });
  await_test([&] { return ExpertCacheTestAccess::stopping(*raw); }, "turn stop");
  if (before_enqueue) io.unlock();
  else probe.release_read = true;
  destroy.join();
  check_shutdown_probe(probe);
  CHECK(valid_go, "shutdown demand: no completed, pending-zero go");
  check_drained_arena(a, p, 0, 0);
  alarm(0);
  printf("shutdown demand: %s, six planes drained before go and destruction\n",
         before_enqueue ? "enqueue after stop" : "first reader held with five jobs queued");
}

void case_shutdown_prefetch(const Pack& p) {
  alarm(10);
  Arena a(p.lay, 3 * p.E, uint32_t(p.layers.size()), p.E);
  ShutdownProbe probe(true);
  ExpertCache::Options o;
  o.fill = false;
  o.readers = 1;
  std::atomic<bool> at_warm{false}, release_warm{false};
  ExpertCache::Sync sync{[] { return uint64_t(1); }, [](uint64_t v) {
    if (v != 2) fatal("shutdown prefetch: unexpected go");
  }, [&] {
    at_warm = true;
    await_test([&] { return release_warm.load(); }, "release of post-go producer");
  }};
  auto c = std::make_unique<ExpertCache>(p.files, p.layers, p.E, p.lay, 3 * p.E, a.m, sync, o);
  ExpertCache* raw = c.get();
  const uint32_t expert = 0;
  ExpertCache::Req r;
  r.layer = 0;
  r.ready = 1;
  r.go = 2;
  r.pred_layer = 1;
  r.pred = &expert;
  r.npred = 1;
  r.warm = true;
  c->post(r);
  await_test([&] { return at_warm.load(); }, "post-go producer gate");
  std::thread destroy([owned = std::move(c)]() mutable { owned.reset(); });
  await_test([&] { return ExpertCacheTestAccess::stopping(*raw); }, "turn stop before prefetch enqueue");
  release_warm = true;
  await_test([&] { return probe.first_read.load() && probe.closed.load(); }, "reader queue closed with reads held");
  probe.release_read = true;
  destroy.join();
  check_shutdown_probe(probe);
  check_drained_arena(a, p, 1, 0);
  alarm(0);
  printf("shutdown prefetch: post-go producer finished and normal reads drained\n");
}

void case_shutdown_waiting(const Pack& p) {
  alarm(10);
  Arena a(p.lay, 3 * p.E, uint32_t(p.layers.size()), p.E);
  ExpertCache::Options o;
  o.fill = false;
  o.readers = 1;
  std::atomic<bool> polled{false};
  int go_count = 0;
  ExpertCache::Sync sync{[&] { polled = true; return uint64_t(0); }, [&](uint64_t) { ++go_count; }};
  {
    ExpertCache c(p.files, p.layers, p.E, p.lay, 3 * p.E, a.m, sync, o);
    ExpertCache::Req r;
    r.layer = 0;
    r.ready = 1;
    r.go = 2;
    c.post(r);
    await_test([&] { return polled.load(); }, "not-ready request");
  }
  CHECK(go_count == 0, "shutdown waiting: fabricated go for an unserved request");
  for (int i = 0; i < 32; ++i) {
    ExpertCache c(p.files, p.layers, p.E, p.lay, 3 * p.E, a.m, sync, o);
  }
  alarm(0);
  printf("shutdown waiting/idle: joined without a synthetic go\n");
}

// A stop asked during the first load (src/loader/load_stop.h) ends the fill from a reader before any expert is read;
// with none asked the fill reads everything. Each in a child: the action ends the process.
void case_load_stop(const std::string& dir) {
  char executable[4096]; uint32_t size = sizeof executable;
  CHECK(_NSGetExecutablePath(executable, &size) == 0, "resolve executable");
  for (const char* c : {"ask", "no-ask"}) {
    const std::string out = dir + "/load-stop.out", sub = dir + "/load-stop-" + c;
    mkdir(sub.c_str(), 0755);
    posix_spawn_file_actions_t actions;
    CHECK(posix_spawn_file_actions_init(&actions) == 0, "spawn actions");
    CHECK(posix_spawn_file_actions_addopen(&actions, STDOUT_FILENO, out.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0600) == 0,
          "redirect stop output");
    char* args[] = {executable, const_cast<char*>("--load-stop"), const_cast<char*>(sub.c_str()), const_cast<char*>(c),
                    nullptr};
    pid_t child = -1;
    const int spawned = posix_spawn(&child, executable, &actions, nullptr, args, environ);
    posix_spawn_file_actions_destroy(&actions);
    CHECK(spawned == 0, "spawn load stop child");
    if (spawned != 0) continue;
    int status = 0;
    CHECK(waitpid(child, &status, 0) == child, "wait load stop child");
    char buf[8] = {};
    if (FILE* f = fopen(out.c_str(), "r")) { (void)fread(buf, 1, sizeof(buf) - 1, f); fclose(f); }
    const bool ask = !strcmp(c, "ask");
    CHECK(WIFEXITED(status) && WEXITSTATUS(status) == (ask ? 42 : 0) && !strcmp(buf, ask ? "S" : "R"),
          "load stop, %s: status %d, output '%s' (want %s)", c, status, buf, ask ? "exit 42, 'S': stopped before any read"
                                                                             : "exit 0, 'R': the fill read everything");
    unlink(out.c_str());
    for (const char* f : {"/a.safetensors", "/b.safetensors"}) unlink((sub + f).c_str());
    rmdir(sub.c_str());
  }
  printf("a stop asked during the first load ends the expert fill before any read; none asked reads it all\n");
}

void case_load_recovery(const std::string& dir) {
  alarm(20);
  auto fds = [] {
    int n = 0;
    for (int fd = 0; fd < 1024; ++fd) n += fcntl(fd, F_GETFD) != -1;
    return n;
  };
  const int before = fds();
  FatalRecovery recovery;
  // Repeated failures after one reader has started and during initial fill;
  // teardown must not wait on pending counts whose worker failed.
  for (int mode = 0; mode < 3; ++mode) {
    for (int run = 0; run < 4; ++run) {
      Pack p = make_pack(dir, 4, 2);
      Arena a(p.lay, 3 * p.E, 4, p.E);
      Event ev;
      ExpertCache::Options o;
      o.readers = 2;
      o.fill = mode != 0;
      if (mode == 0) fail_stage = 2;
      if (mode == 1) fail_read = 2;
      if (mode == 2) truncate_before_read = p.files[0].c_str();
      bool caught = false;
      try { ExpertCache c(p.files, p.layers, p.E, p.lay, 3 * p.E, a.m, ev.sync(), o); }
      catch (const FatalError& e) {
        const std::string message = e.what();
        caught = message.find(mode == 0 ? "staging" : mode == 1 ? "initial fill" : "short read") != std::string::npos;
      }
      CHECK(caught, "initial expert loading failure %d did not reach constructing thread", mode);
      fail_stage = 0; fail_read = 0; truncate_before_read = nullptr;
    }
  }
  // A fresh fill after failure still reads every byte, with both direct and widened reads.
  Pack p = make_pack(dir, 4, 2);
  case_complete(p);
  CHECK(fds() == before, "failed initial fills leaked file descriptors");
  // The same reader failure without the SDK opt-in must still exit 1.
  char executable[4096]; uint32_t size = sizeof executable;
  CHECK(_NSGetExecutablePath(executable, &size) == 0, "resolve executable");
  const std::string output = dir + "/fatal-read.log";
  posix_spawn_file_actions_t actions;
  CHECK(posix_spawn_file_actions_init(&actions) == 0, "spawn actions");
  CHECK(posix_spawn_file_actions_addopen(&actions, STDERR_FILENO, output.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0600) == 0,
        "redirect reader diagnostic");
  char* args[] = {executable, const_cast<char*>("--initial-fatal"), const_cast<char*>(dir.c_str()), nullptr};
  pid_t child = -1;
  const int spawned = posix_spawn(&child, executable, &actions, nullptr, args, environ);
  posix_spawn_file_actions_destroy(&actions);
  CHECK(spawned == 0, "spawn unscoped reader");
  if (spawned == 0) {
    int status = 0;
    CHECK(waitpid(child, &status, 0) == child && WIFEXITED(status) && WEXITSTATUS(status) == 1, "reader exit 1");
    FILE* f = fopen(output.c_str(), "r");
    char buf[256] = {};
    if (f) { (void)fread(buf, 1, sizeof(buf) - 1, f); fclose(f); }
    CHECK(strstr(buf, "[kapitsa] fatal: injected initial fill failure"), "reader fatal diagnostic");
  }
  unlink(output.c_str());
  alarm(0);
  printf("load recovery: staging/initial fill/real truncated reads returned; reload passed\n");
}

int main(int argc, char** argv) {
  if (setenv("NI_ABORT", "0", 1)) {
    fprintf(stderr, "fn_store_test: cannot normalize NI_ABORT\n");
    return 91;
  }
  if (argc == 3 && !strcmp(argv[1], "--initial-fatal")) {
    Pack p = make_pack(argv[2], 4, 2);
    Arena a(p.lay, 3 * p.E, 4, p.E);
    Event ev;
    fail_read = 1;
    ExpertCache c(p.files, p.layers, p.E, p.lay, 3 * p.E, a.m, ev.sync(), {});
    return 93;
  }
  if (argc == 4 && !strcmp(argv[1], "--load-stop")) {  // case_load_stop's child: a filling cache, a stop asked or not
    set_load_stop_action([] { (void)!write(STDOUT_FILENO, reads_done ? "X" : "S", 1); _exit(42); });
    if (!strcmp(argv[3], "ask")) ask_load_stop();
    Pack p = make_pack(argv[2], 4, 2);
    Arena a(p.lay, 3 * p.E, 4, p.E);
    Event ev;
    ExpertCache::Options o;
    o.readers = 2;
    ExpertCache c(p.files, p.layers, p.E, p.lay, 3 * p.E, a.m, ev.sync(), o);
    (void)!write(STDOUT_FILENO, reads_done ? "R" : "0", 1);
    _exit(0);
  }
  if (argc > 1 && !strcmp(argv[1], "--admission-probe")) {
    if (argc != 4) fatal("usage: fn_store_test --admission-probe CASE DIR");
    for (const AdmissionSpec& spec : admission_cases)
      if (!strcmp(argv[2], spec.name)) return admission_probe(spec, argv[3]);
    fatal("admission test: unknown probe case %s", argv[2]);
  }
  std::string keep;
  bool shutdown_only = false, admission_only = false;
  for (int i = 1; i < argc; ++i) {
    if (!strcmp(argv[i], "--keep") && i + 1 < argc) keep = argv[++i];
    else if (!strcmp(argv[i], "--shutdown-only")) shutdown_only = true;
    else if (!strcmp(argv[i], "--admission-only")) admission_only = true;
    else fatal("usage: fn_store_test [--shutdown-only | --admission-only] [--keep DIR]");
  }
  if (shutdown_only && admission_only) fatal("fn_store_test: suite selectors are mutually exclusive");
  if (std::signal(SIGALRM, [](int) {
        constexpr char msg[] = "fn_store_test: shutdown watchdog expired (blocked teardown)\n";
        (void)write(STDERR_FILENO, msg, sizeof(msg) - 1);
        _exit(124);
      }) == SIG_ERR) fatal("shutdown test: cannot install watchdog");
  sigset_t alarm_signal;
  sigemptyset(&alarm_signal);
  sigaddset(&alarm_signal, SIGALRM);
  if (sigprocmask(SIG_UNBLOCK, &alarm_signal, nullptr)) fatal("shutdown test: cannot unblock watchdog");
  if (!shutdown_only) {
    if (std::signal(SIGCHLD, SIG_DFL) == SIG_ERR) fatal("admission test: cannot retain child exit status");
    case_admission();
  }
  if (!admission_only) {
    std::string dir = keep;
    if (dir.empty()) {
      const char* t = getenv("TMPDIR");
      std::string tmpl = std::string(t && *t ? t : "/tmp") + "/fn_store_test.XXXXXX";
      std::vector<char> b(tmpl.begin(), tmpl.end());
      b.push_back('\0');
      if (!mkdtemp(b.data())) fatal("mkdtemp failed");
      dir = b.data();
    } else {
      mkdir(dir.c_str(), 0755);
    }
    case_load_recovery(dir);
    case_load_stop(dir);
    Pack p = make_pack(dir, shutdown_only ? 4 : 6, shutdown_only ? 2 : 64);
    case_shutdown_demand(p, false);
    case_shutdown_demand(p, true);
    case_shutdown_prefetch(p);
    case_shutdown_waiting(p);
    if (!shutdown_only) {
      case_q20_planes();
      {
        const SlotPlanes nine = nine_planes();
        const char* const names[2] = {"c.safetensors", "d.safetensors"};
        const Pack p9 = make_pack(dir, 5, 64, &nine, names);
        case_nine(p9);
        case_stacked(p9);
        case_layout_rejected(p9);
        for (const std::string& f : p9.files) unlink(f.c_str());
        // a mixed pack: 4-bit group 64, 3-bit group 64, 3-bit group 128 with a 4-bit group 32 down, 3-bit group 32
        // with a 3-bit group 128 down, each layer at its own offsets in slots of the largest layout's size
        std::vector<SlotPlanes> mix = {affine_planes(4, 64, 4, 64), affine_planes(3, 64, 3, 64),
                                       affine_planes(3, 128, 4, 32), affine_planes(3, 32, 3, 128)};
        uint32_t most = 0;
        for (const SlotPlanes& q : mix) most = std::max(most, q.bytes);
        for (SlotPlanes& q : mix) q.bytes = most;
        CHECK(most == 8 * 16384 && affine_planes(4, 64, 4, 64).bytes == nine.bytes && mix[0].at[8] == nine.at[8] && mix[1].len[0] == 24576 &&
                  mix[2].len[7] == 4096 && mix[2].len[1] == 1024,
              "mixed planes: layout");
        const char* const mnames[2] = {"e.safetensors", "f.safetensors"};
        const Pack pm = make_pack(dir, 5, 64, &mix[0], mnames, &mix);
        case_nine(pm, "mixed 3-/4-bit planes");
        for (const std::string& f : pm.files) unlink(f.c_str());
      }
      case_decode(p, false);
      case_decode(p, true);
      case_verify_prefill(p);
      case_scan(p);
      case_scan_victim(p);
      case_seam(p);
      case_floor(p);
      case_complete(p);
      case_settle();
      case_auto_size();
      case_group_shape();
      case_group_plan();
      case_group_pin();
      case_ngram_table(dir, p.files);
      case_ngram_split_gguf(dir, p.files);
      case_ngram_bounds(dir, p.files);
      case_ngram_affine_rows(dir, p.files);
    }
    if (keep.empty()) {
      for (const std::string& f : p.files) unlink(f.c_str());
      rmdir(dir.c_str());
    }
  }
  if (g_fail) {
    fprintf(stderr, "fn_store_test: %d checks failed\n", g_fail);
    return 1;
  }
  printf("fn_store_test: all checks passed\n");
  return 0;
}
