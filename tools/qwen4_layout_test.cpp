// Where a Qwen 4 folder keeps its n-gram table and MTP head (src/model/qwen4_layout.h), and the bf16 copy of an affine
// hyper-connection injection (affine_to_bf16, src/model/affine_pack.h), on synthetic folders in a temporary directory:
// no model, no GPU. Checks
//   - a community mixed-precision layout (a 4-bit pack with 8-bit attention and injections): the n-gram row shards
//     in the model's own shards, two shards' codes in one file and their biases (one also its scales) in the next;
//     the MTP head (mtp.*) in the shards; an 8-bit group-64 block_inject_weight [4, 8192]. The table's parts come
//     from the shards in shard order, with the split shards' coefficient files; NgramTable reads every row back as
//     s * q + b; the tensors the trunk load reads hold the head and neither the table nor the vision tower, and the
//     head is found (not with NI_NO_MTP's no_mtp); the injection dequantizes to bf16 exactly where s * q + b is a
//     bf16 number and within half a bf16 step of it elsewhere;
//   - Kapitsa's own layout (ple.safetensors, mtp.safetensors, a bf16 injection): the parts come from ple.safetensors
//     even when a shard also names a table tensor, the head from mtp.safetensors, and the bf16 injection is left as is;
//   - a folder with neither: no parts, and no head with its reason; an EXL3 pack's language_model.mtp.* head (its
//     experts a trellis) and a head whose experts are not stacked as the trunk's.
// Usage: qwen4_layout_test
#include "loader/safetensors.h"
#include "loader/weight_files.h"
#include "model/affine_pack.h"
#include "model/ngram.h"
#include "model/qwen4_layout.h"
#include "util/bf16.h"

#include <nlohmann/json.hpp>

#include <unistd.h>

#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <set>
#include <string>
#include <vector>

using namespace ni;
using json = nlohmann::json;

namespace {

int g_fail = 0;
void check(bool ok, const std::string& what) {
  std::printf("%-100s %s\n", what.c_str(), ok ? "ok" : "FAIL");
  if (!ok) ++g_fail;
}

struct St {
  std::string name, dtype;
  std::vector<int64_t> shape;
  std::vector<uint8_t> bytes;
};

void write_safetensors(const std::string& path, const std::vector<St>& ts) {
  json h = json::object();
  size_t off = 0;
  for (const St& t : ts) {
    h[t.name] = {{"dtype", t.dtype}, {"shape", t.shape}, {"data_offsets", {off, off + t.bytes.size()}}};
    off += t.bytes.size();
  }
  std::string hs = h.dump();
  hs.resize((hs.size() + 7) / 8 * 8, ' ');
  std::ofstream f(path, std::ios::binary);
  const uint64_t n = hs.size();
  f.write(reinterpret_cast<const char*>(&n), 8);
  f.write(hs.data(), std::streamsize(hs.size()));
  for (const St& t : ts) f.write(reinterpret_cast<const char*>(t.bytes.data()), std::streamsize(t.bytes.size()));
}

template <class V>
std::vector<uint8_t> raw(const std::vector<V>& v) {
  std::vector<uint8_t> b(v.size() * sizeof(V));
  memcpy(b.data(), v.data(), b.size());
  return b;
}

// An MLX affine matrix [rows, K] at `bits` / group gs: codes q(r, i), scale and bias per group, packed least
// significant bits first as MLX packs them
struct Affine {
  int bits, gs;
  size_t rows, K;
  std::vector<uint32_t> q;          // codes, rows * K
  std::vector<uint32_t> w;          // packed words
  std::vector<uint16_t> s, b;       // bf16, rows * K / gs
  float value(size_t r, size_t i) const {  // s * q + b in double, as float
    const size_t g = r * (K / size_t(gs)) + i / size_t(gs);
    return float(double(bf16_to_f32(s[g])) * double(q[r * K + i]) + double(bf16_to_f32(b[g])));
  }
};

Affine make_affine(int bits, int gs, size_t rows, size_t K, uint32_t seed, bool exact) {
  Affine a{bits, gs, rows, K, {}, {}, {}, {}};
  const uint32_t mask = (1u << bits) - 1;
  uint32_t x = seed;
  auto next = [&] { return x = x * 1664525u + 1013904223u; };
  a.q.resize(rows * K);
  for (uint32_t& c : a.q) c = (next() >> 9) & mask;
  a.w.assign(rows * K * size_t(bits) / 32, 0);
  for (size_t r = 0; r < rows; ++r)
    for (size_t i = 0; i < K; ++i) {
      const size_t bit = r * K * size_t(bits) + i * size_t(bits);
      const uint64_t v = uint64_t(a.q[r * K + i]) << (bit % 32);
      a.w[bit / 32] |= uint32_t(v);
      if (bit % 32 + size_t(bits) > 32) a.w[bit / 32 + 1] |= uint32_t(v >> 32);
    }
  const size_t groups = rows * K / size_t(gs);
  for (size_t g = 0; g < groups; ++g) {
    if (exact) {
      // a power-of-two scale and a bias on its grid: s * q + b is a bf16 number for every code
      const int e = -int((next() >> 20) % 8) - 6;
      a.s.push_back(f32_to_bf16(std::ldexp(1.0f, e)));
      a.b.push_back(f32_to_bf16(std::ldexp(-float(1 << (bits - 1)), e)));
    } else {
      a.s.push_back(f32_to_bf16(0.0007f + float((next() >> 12) % 1000) * 1.3e-6f));
      a.b.push_back(f32_to_bf16(-0.09f + float((next() >> 12) % 1000) * 1.7e-5f));
    }
  }
  return a;
}

// which: of the codes (w), scales (s) and biases (b), the ones this file holds
void add_affine(std::vector<St>& ts, const std::string& name, const Affine& a, const char* which = "wsb") {
  const int64_t R = int64_t(a.rows), words = int64_t(a.K) * a.bits / 32, groups = int64_t(a.K) / a.gs;
  if (strchr(which, 'w')) ts.push_back({name + ".weight", "U32", {R, words}, raw(a.w)});
  if (strchr(which, 's')) ts.push_back({name + ".scales", "BF16", {R, groups}, raw(a.s)});
  if (strchr(which, 'b')) ts.push_back({name + ".biases", "BF16", {R, groups}, raw(a.b)});
}

St bf16_tensor(const std::string& name, std::vector<int64_t> shape, float v) {
  size_t n = 1;
  for (int64_t d : shape) n *= size_t(d);
  return {name, "BF16", shape, raw(std::vector<uint16_t>(n, f32_to_bf16(v)))};
}

// What the trunk load reads (WeightStore::open_dir's filters in Qwen4Exp::load, before a split's share)
std::set<std::string> read_by_load(const std::string& dir, bool no_mtp) {
  const SafetensorsIndex idx(dir, [&](const std::string& n) { return !qwen4_reads_tensor(n, no_mtp); },
                             [&](const std::string& f) { return qwen4_reads_file(f, no_mtp); });
  std::set<std::string> out;
  for (const auto& [name, e] : idx.all()) {
    const std::string& p = idx.path(e);
    if (qwen4_shard_accepts(p.substr(p.find_last_of('/') + 1), name)) out.insert(name);
  }
  return out;
}

bool any_with(const std::set<std::string>& s, const char* part) {
  for (const std::string& n : s)
    if (n.find(part) != std::string::npos) return true;
  return false;
}

// The table's rows through NgramTable against s * q + b of the parts' matrices, in order
bool table_reads(const std::vector<NgramTable::Part>& parts, const std::vector<const Affine*>& shards, int dim) {
  NgramTable t;
  t.open(parts, NgramTable::Fmt::Affine, dim);
  int64_t rows = 0;
  for (const Affine* a : shards) rows += int64_t(a->rows);
  if (t.rows() != rows || t.dim() != dim) return false;
  std::vector<float> out(static_cast<size_t>(dim));
  int64_t r = 0;
  for (const Affine* a : shards)
    for (size_t lr = 0; lr < a->rows; ++lr, ++r) {
      t.row(r, out.data());
      for (int i = 0; i < dim; ++i)
        if (std::fabs(out[size_t(i)] - a->value(lr, size_t(i))) > 1e-6f * (1 + std::fabs(a->value(lr, size_t(i)))))
          return false;
    }
  return true;
}

}  // namespace

int main() {
  char tmpl[] = "/tmp/qwen4_layout_test.XXXXXX";
  if (!mkdtemp(tmpl)) {
    std::perror("mkdtemp");
    return 1;
  }
  const std::string root = tmpl;
  const std::string tp = "language_model.model.layers.1.ple.ple_embedding.";
  const std::string shard = tp + "ngram_embedding.shards.";
  constexpr int kDim = 128;                   // hidden 2048 over 16 hash heads
  constexpr uint32_t kHc = 4, kSD = 4 * 2048;  // Qwen4-35B-A3B's injection: [hc, hc * hidden]
  const std::string inj = "language_model.model.layers.0.attn_hyper_connection.block_inject_weight";
  const Affine t0 = make_affine(4, 32, 3, kDim, 1, true), t1 = make_affine(4, 32, 2, kDim, 2, false),
               t2 = make_affine(4, 32, 4, kDim, 3, true);

  // ---- a community mixed-precision layout: everything in the model's own shards ----
  {
    const std::string dir = root + "/community";
    std::filesystem::create_directories(dir);
    const Affine inj8 = make_affine(8, 64, kHc, kSD, 4, true), inj8r = make_affine(8, 64, kHc, kSD, 5, false);
    const Affine experts = make_affine(4, 64, 8, 256, 6, false);
    std::vector<St> a, b;
    add_affine(a, shard + "0", t0, "ws");  // shard 0's biases in the next file
    add_affine(a, shard + "1", t1);
    add_affine(a, shard + "2", t2, "w");  // shard 2's codes here, its scales and biases in the next file
    a.push_back(bf16_tensor("vision_tower.blocks.0.attn.qkv.weight", {64, 64}, 0.5f));
    a.push_back({tp + "layer_multipliers", "I64", {3}, raw(std::vector<int64_t>{1, 3, 5})});
    add_affine(b, shard + "0", t0, "b");
    add_affine(b, shard + "2", t2, "sb");
    add_affine(b, inj, inj8);
    add_affine(b, "language_model.model.layers.0.mlp_hyper_connection.block_inject_weight", inj8r);
    b.push_back(bf16_tensor("mtp.fc_embedding.weight", {64, 64}, 0.25f));
    add_affine(b, "mtp.layers.0.mlp.switch_mlp.gate_proj", experts);
    write_safetensors(dir + "/model-00001-of-00002.safetensors", a);
    write_safetensors(dir + "/model-00002-of-00002.safetensors", b);

    const std::vector<NgramTable::Part> parts = qwen4_table_parts(dir, tp);
    const std::string f1 = dir + "/model-00001-of-00002.safetensors", f2 = dir + "/model-00002-of-00002.safetensors";
    check(parts.size() == 3, "community: three n-gram row shards found in the model's shards");
    check(parts.size() == 3 && parts[0].file == f1 && parts[0].s_file.empty() && parts[0].b_file == f2,
          "community: shard 0's codes and scales in one file, its biases in the next");
    check(parts.size() == 3 && parts[1].file == f1 && parts[1].s_file.empty() && parts[1].b_file.empty(),
          "community: shard 1 whole in one file");
    check(parts.size() == 3 && parts[2].file == f1 && parts[2].s_file == f2 && parts[2].b_file == f2 &&
              parts[2].w == shard + "2.weight",
          "community: shard 2's codes in one file, its scales and biases in the next");
    check(parts.size() == 3 && table_reads(parts, {&t0, &t1, &t2}, kDim),
          "community: NgramTable reads every row as s * q + b, 4-bit group 32, across the split shard");

    const std::set<std::string> read = read_by_load(dir, false);
    check(!any_with(read, ".ngram_embedding.") && !any_with(read, "vision_tower"),
          "community: the trunk load reads neither the n-gram table nor the vision tower");
    check(read.count(inj + ".weight") && read.count("mtp.fc_embedding.weight"),
          "community: it reads the quantized injection and the MTP head from the shards");
    std::string why;
    check(qwen4_mtp_prefix([&](const std::string& n) { return read.count(n) > 0; }, why) == "mtp.",
          "community: the MTP head is found in the model's shards (mtp.)");
    const std::set<std::string> no_head = read_by_load(dir, true);
    why.clear();
    check(!any_with(no_head, "mtp.") &&
              qwen4_mtp_prefix([&](const std::string& n) { return no_head.count(n) > 0; }, why).empty() &&
              !why.empty(),
          "community: NI_NO_MTP's no_mtp leaves the head out");

    // the injection as load_gr reads it: the tensors from the file, dequantized to the bf16 [hc, S*D]
    for (const Affine* m : {&inj8, &inj8r}) {
      const bool exact = m == &inj8;
      const std::string n = exact ? inj : "language_model.model.layers.0.mlp_hyper_connection.block_inject_weight";
      const SafetensorsIndex idx(dir);
      const auto &we = idx.get(n + ".weight"), &se = idx.get(n + ".scales"), &be = idx.get(n + ".biases");
      check(we.dtype == DType::U32 && we.shape == std::vector<int64_t>{kHc, kSD / 4} &&
                se.shape == std::vector<int64_t>{kHc, kSD / 64},
            "community: block_inject_weight is 8-bit group 64 [4, 2048] words / [4, 128] scales");
      std::vector<uint32_t> w(size_t(we.len) / 4);
      std::vector<uint16_t> s(size_t(se.len) / 2), bi(size_t(be.len) / 2), out(size_t(kHc) * kSD);
      idx.read(we, 0, w.data(), we.len);
      idx.read(se, 0, s.data(), se.len);
      idx.read(be, 0, bi.data(), be.len);
      const bool ok = affine_to_bf16(w.data(), s.data(), bi.data(), 8, 64, kHc, kSD, out.data());
      size_t bad = 0;
      for (size_t r = 0; r < kHc; ++r)
        for (size_t i = 0; i < kSD; ++i) {
          const double want = m->value(r, i), got = bf16_to_f32(out[r * kSD + i]);
          // exact: s * q + b is a bf16 number; else within half a bf16 step (8 significant bits) of it
          const double tol = exact ? 0.0 : std::ldexp(std::fabs(want), -8) * (1 + 0x1p-10);
          if (std::fabs(got - want) > tol) ++bad;
        }
      check(ok && bad == 0, exact ? "community: the 8-bit injection dequantizes to the exact bf16 values"
                                  : "community: an injection with inexact s * q + b is within half a bf16 step");
    }
  }

  // ---- Kapitsa's own layout: ple.safetensors, mtp.safetensors, a bf16 injection ----
  {
    const std::string dir = root + "/kapitsa";
    std::filesystem::create_directories(dir);
    std::vector<St> ple, model, mtp;
    add_affine(ple, shard + "0", t0);
    add_affine(ple, shard + "1", t1);
    model.push_back(bf16_tensor(inj + ".weight", {kHc, kSD}, 0.125f));
    model.push_back(bf16_tensor("language_model.model.embed_tokens.weight", {64, 64}, 1.0f));
    add_affine(model, shard + "0", t2);  // a table tensor in a shard too: ple.safetensors still decides
    mtp.push_back(bf16_tensor("mtp.fc_embedding.weight", {64, 64}, 0.25f));
    add_affine(mtp, "mtp.layers.0.mlp.switch_mlp.gate_proj", make_affine(4, 64, 8, 256, 7, false));
    write_safetensors(dir + "/ple.safetensors", ple);
    write_safetensors(dir + "/model-00001-of-00001.safetensors", model);
    write_safetensors(dir + "/mtp.safetensors", mtp);

    const std::vector<NgramTable::Part> parts = qwen4_table_parts(dir, tp);
    bool from_ple = parts.size() == 2;
    for (const NgramTable::Part& p : parts)
      from_ple = from_ple && p.file == dir + "/ple.safetensors" && p.s_file.empty() && p.b_file.empty();
    check(from_ple, "kapitsa: the parts come from ple.safetensors (its two shards), as before");
    check(from_ple && table_reads(parts, {&t0, &t1}, kDim), "kapitsa: NgramTable reads ple.safetensors' rows");
    const std::set<std::string> read = read_by_load(dir, false);
    check(!any_with(read, ".ngram_embedding.") && read.count("mtp.fc_embedding.weight") && read.count(inj + ".weight"),
          "kapitsa: the load reads the head from mtp.safetensors and the bf16 injection, not the table");
    std::string why;
    check(qwen4_mtp_prefix([&](const std::string& n) { return read.count(n) > 0; }, why) == "mtp.",
          "kapitsa: the MTP head is found (mtp.)");
    const SafetensorsIndex idx(dir, nullptr, is_qwen4_trunk_shard);
    check(idx.get(inj + ".weight").dtype == DType::BF16 && !idx.find(inj + ".scales"),
          "kapitsa: the bf16 injection has no scales (load_gr's dense path, unchanged)");
  }

  // ---- neither, and the other heads ----
  {
    const std::string dir = root + "/bare";
    std::filesystem::create_directories(dir);
    write_safetensors(dir + "/model.safetensors", {bf16_tensor("language_model.model.embed_tokens.weight", {64, 64}, 1)});
    check(qwen4_table_parts(dir, tp).empty(), "bare: no n-gram table parts");
    const std::set<std::string> read = read_by_load(dir, false);
    std::string why;
    check(qwen4_mtp_prefix([&](const std::string& n) { return read.count(n) > 0; }, why).empty() &&
              why.find("no MTP head") != std::string::npos,
          "bare: no MTP head, and the reason");
    const std::set<std::string> exl3 = {"language_model.mtp.fc_embedding.weight",
                                        "language_model.mtp.layers.0.mlp.switch_mlp.gate_proj.trellis"};
    check(qwen4_mtp_prefix([&](const std::string& n) { return exl3.count(n) > 0; }, why) == "language_model.mtp.",
          "an EXL3 pack's head (language_model.mtp., trellis experts)");
    const std::set<std::string> fused = {"mtp.fc_embedding.weight", "mtp.layers.0.mlp.experts.0.gate_proj.weight"};
    why.clear();
    check(qwen4_mtp_prefix([&](const std::string& n) { return fused.count(n) > 0; }, why).empty() &&
              why.find("not stacked") != std::string::npos,
          "a head whose experts are not stacked as the trunk's is left out, with the reason");
  }

  // ---- affine_to_bf16's refusals ----
  {
    uint32_t w[8] = {};
    uint16_t s[4] = {}, b[4] = {}, out[64];
    check(!affine_to_bf16(w, s, b, 9, 64, 1, 64, out) && !affine_to_bf16(w, s, b, 8, 48, 1, 64, out) &&
              !affine_to_bf16(w, s, b, 3, 16, 1, 16, out),
          "affine_to_bf16 refuses 9 bits, K not a whole number of groups, rows not whole words");
  }

  std::filesystem::remove_all(root);
  std::printf("%s: %d failure(s)\n", g_fail ? "FAIL" : "PASS", g_fail);
  return g_fail ? 1 : 0;
}
