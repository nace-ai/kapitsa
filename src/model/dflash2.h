// DFlash2 block drafter: loads a DFlash2DraftModel
// checkpoint (bf16 safetensors), quantizes its projections to MLX affine 4-bit (or 8-bit) g64 at
// load, keeps the per-sequence context K/V ring fed from the target's captured hidden states, and
// encodes one drafting pass (anchor + 7 mask rows -> 7 proposals) into a command buffer.
// Opt-in: nothing here is constructed unless a drafter directory is given.
#pragma once
#include "model/kflash_budget.h"
#include "util/log.h"
#include "model/qwen35.h"

#include <algorithm>
#include <deque>
#include <map>
#include <memory>
#include <string>
#include <vector>

namespace ni {

struct DFlash2Config {
  int H = 0, NL = 0, I = 0, vocab = 0, mask_id = 0;
  int nq = 32, nkv = 8, hd = 128, block = 8, conv_gs = 16, rank = 256, topk = 16;
  float eps = 1e-6f, theta = 1e7f;
  std::vector<int> target_layers;  // target layer ids whose outputs feed fc, in slot order
  // the target's layer outputs reach the draft as their hyper-connection streams' mean (target_hidden_reduction
  // stream_mean: Qwen3.8-Flash-Next), else as they are
  bool stream_mean = false;
  // the target's next layer's attention-side mix of its streams instead (next_layer_mix: Qwen4-35B-A3B)
  bool next_mix = false;
  // block rows see only the block rows up to their own (is_causal true: RadixArk's Qwen4-35B-A3B draft)
  bool causal = false;
  // DFlash (v1) drafter (DFlashDraftModel, e.g. z-lab/Qwen3.5-4B-DFlash): the same context path and block layout
  // without the block convolutions and the candidate selector; it runs with the 8-row block and the 2048-position
  // context ring here (trained with 16-row blocks and a 4096-position window: the block size is a runtime choice,
  // the shorter window only matters past 2047 tokens of context)
  bool v1 = false;
  int trained_block = 0, trained_window = 0;
};

// Per-sequence drafter state: the context K/V ring of every draft layer.
struct DFlashSeq {
  Buffer ring_k, ring_v;  // bf16 [NL][8 kv heads][2048 slots][128]; slot = position mod 2048
  int ctx = 0;            // committed context positions 0 .. ctx-1 (the ring holds the last 2048)
  int valid_lo = 0;       // lowest position whose ring entry is valid (> 0 after a rewind past the window)
  // Batched decode (DFlash2::stage_init): the target captures of rows not yet in the ring, positions ctx ..
  // ctx + staged - 1, bf16 [8][n_slots * H]; the hook a batched verify writes them with (by row)
  Buffer stage;
  int staged = 0;
  CaptureHook stage_hook;
  // sampled requests in a batch: the walk of its last draft (candidate ids [7][16], q [7][16], choices [8]) and its
  // acceptance's result {a, token}, kept per sequence (bytes 0, 448, 896, 928; 944: a drafter state it may write);
  // every member under the batch budget (KfBatch): the walk's scores [7][16] (byte 960, encode_save_scores)
  Buffer walk;
  int accepted() const { return walk.as<int>()[232]; }
  const float* scores() const { return walk.as<float>() + 240; }
};

// 8-row affine-quantized GEMM (dfl_qmm8): Y_i[8, N_i] = oscale_i * X[8, K] . W_i^T for up to 4
// matrices sharing the X8 table (xh half [8][x_ld], xs float [K/64][8]). ks = 0 picks the K split;
// rf = 2 gives each simdgroup 16 weight rows (0: NI_KFLASH_RF, default 1).
struct DflSeg8 {
  const QLinear* L;
  Buffer y;
  uint32_t y_ld;
  float oscale;
};
void dfl_enc_qmm8(Encoder& e, const std::vector<DflSeg8>& segs, const Buffer& xh, const Buffer& xs, uint32_t K,
                  uint32_t x_ld, int ks = 0, int rf = 0);
// Gate/up + SwiGLU (dfl_qmm8_gu): hh half [8][N] = silu(X Wg^T) * (X Wu^T), hs float [N/64][8].
void dfl_enc_qmm8_gu(Encoder& e, const QLinear& g, const QLinear& u, const Buffer& xh, const Buffer& xs,
                     const Buffer& hh, const Buffer& hs, int ks = 0);

// MLX affine quantization (mx.quantize, group 64) of bf16 rows on the CPU: W uint32 [N][K*bits/32],
// S/B bf16 [N][K/64]. even=false reproduces MLX's Metal kernel (IEEE fp32, round half away from
// zero), even=true MLX's CPU backend (round half to even).
void dfl_quantize_cpu(const std::vector<const uint16_t*>& rows, uint32_t K, int bits, bool even, uint32_t* W,
                      uint16_t* S, uint16_t* B);
// One row of a linear in any format (bf16, or affine bits / group gs) as bf16 values (CPU).
void dfl_row_bf16(const QLinear& H, uint32_t row, uint16_t* out);

// Draft attention split plan for anchor position P: context [lo, P) cut into nsplit chunks of
// `chunk` positions (multiple of 32), at least min_chunk each (0: NI_KFLASH_ATTN_CHUNK, default 256),
// at most max_splits.
void dfl_attn_plan(int P, uint32_t max_splits, uint32_t min_chunk, uint32_t* lo, uint32_t* chunk, uint32_t* nsplit,
                   int valid_lo = 0);

class DFlash2 {
 public:
  // kWin is the context ring's slots, a compile-time size in the Metal kernels (kDflRing: slot = position mod
  // kWin): a drafter trained with a longer window (jzinno's Ornith draft, 4096) drafts over these slots and its
  // context past kCtxKeep tokens sees kCtxKeep positions, recorded in DFlash2Config::trained_window
  static constexpr int kB = 8, kWin = 2048, kTopK = 16, kRank = 256, kCtxKeep = 2047;
  // The drafting block's rows: kB (8, the tile), or 16 (the anchor + 15 mask rows, two 8-row tiles; KFlash tree cycles
  // only). NI_KFLASH_BLOCK picks it (8, 16, or `auto` for the default); where that says nothing it is 8, and Engine asks
  // for 16 on a single-slot engine that takes the 16-row paths (the ctor's rows16). Fixed while the drafter loads, since
  // alloc_buffers() and the reduced head size the rows from it; per drafter, so a process that switches models
  // (ModelManager::switch_to) picks its block again.
  int block() const { return block_; }
  // A drafter loaded with a 16-row block drafts 8-row blocks too, request by request (set_block): its buffers are the
  // 16-row block's, and the 8-row block keeps the budget, rows and depth a drafter loaded with NI_KFLASH_BLOCK=8 has
  // (one 8-row tile, the 8-row budget file). narrow_ok(): this drafter can (a 16-row block with trees, by default on
  // the wide class, the 40-core M5 Max; NI_KFLASH_NARROW=1 elsewhere, 0 keeps it at 16 rows).
  bool narrow_ok() const { return kf_budget_alt_ != nullptr; }
  // the block of the cycles to come (8, or the block it loaded with), between requests: nothing of a cycle in flight
  void set_block(int rows);
  static constexpr uint32_t kGpuChunk = 256;  // context positions per attention split, GPU-driven passes
  // default reduced draft head rows: from a ranked id list (NI_KFLASH_HEAD_IDS), and in id order (the default)
  static constexpr int kHeadRows = 65536, kHeadRowsIdOrder = 98304;
  // bits: 4 or 8 (0: NI_KFLASH_BITS, default 4). rows16: draft a 16-row block where this target, the drafter's
  // projections and the knobs allow it and NI_KFLASH_BLOCK says nothing (Engine passes slots == 1: a 16-row block has
  // no batched cycle to lose, Engine::batch_rows).
  DFlash2(Qwen35& target, const std::string& dir, int bits = 0, bool rows16 = false);
  const DFlash2Config& config() const { return cfg_; }
  int bits() const { return bits_; }
  size_t resident_bytes() const { return resident_; }

  // A DFlash2 drafter directory for this target, or "" (no match): <model_dir>/dflash2 or /drafter,
  // then `*-DFlash2` directories next to the model, in <parent>/drafters and in
  // ~/.cache/nace-infer-models/drafters, and the newest snapshot of a models--*-DFlash2 repo in the Hugging Face cache,
  // whose name (minus -DFlash2, case-insensitive; with or without its <owner>-- prefix on both sides) is a prefix of
  // the model directory's name up to a '-', and whose config.json is a DFlash2DraftModel with the
  // target's hidden size, vocabulary and layer count that passes the load-time checks (SPEC §1).
  // The longest name match wins.
  static std::string find(const std::string& model_dir, const Qwen35Config& target);
  // Memory a drafter takes, from its config.json and safetensors headers only (the engine's fit check): what the
  // constructor allocates (projections quantized to NI_KFLASH_BITS, default 4; norms, codebooks and conv kernels
  // as stored; buffers; the reduced draft head, rows of the target's LM head of head_row_bytes each), the target's
  // 8-row verify scratch and the prompt-capture buffers of the first prefill (*at_prefill, included); *per_slot:
  // one context ring (a slot holds three: the live state and its two checkpoints' snapshots).
  // The drafting block the engine will load for `target` with `slots` slots: NI_KFLASH_BLOCK if it names 8 or 16, else
  // 16 on a one-slot engine (or any slot count with multi16) whose target has a wide tree verify, else 8 (the load-time
  // checks repeat this in full).
  // block_env: NI_KFLASH_BLOCK's value to decide from (nullptr: the environment; "" or "auto": the default), so the
  // decision can be asked several times in one process (a --allow-switch server decides each model at its load).
  // tw_ok: whether this Mac has the matrix-unit drafting pass (dfl_tw_supported(): M5-class GPU, macOS 26): the
  // caller asks the GPU, so that the decision stays a pure function a CPU test can drive both ways.
  // multi16: a server of more than one slot drafts 16 rows too (the device profile's kflash_block16 row, which the
  // caller reads: default_on(Knob::kKflashBlock16)); false keeps such a server at 8.
  static int plan_block_rows(const Qwen35Config& target, int slots, const char* block_env, bool tw_ok,
                             bool multi16 = false);
  // The device profile's answer for multi16 on this Mac (kflash_block16: the matrix class).
  static bool multi_slot16_default();
  // Whether this Mac and these knobs run the drafting pass on the matrix units (dfl_tw_supported() and V8Knobs):
  // plan_block_rows takes the answer as an argument so that the decision itself is left with the environment alone.
  static bool tensor_path_ok();
  // block_rows: the drafting block the engine will load (plan_block_rows), whose rows the target's verify buffers and
  // every slot's verify tape are sized from.
  // lanes: the model's default turns the online selector update on (lanes_default), whose fp32 masters of the two
  // codebooks (2 x V x kRank x 4 B, about 0.5 GB) the plan then counts; NI_KFLASH_SELUPD overrides it either way.
  static size_t plan_bytes(const std::string& dir, const Qwen35Config& target, size_t head_row_bytes,
                           size_t* per_slot, size_t* at_prefill = nullptr, int block_rows = kB, bool lanes = false);
  // The default of the history lane and the selector update (#944): the Qwen3.6 35B-A3B on an M5-class Mac, not Clover (nothing has been run on Clover with it).
  static bool lanes_default(const std::string& model_dir, const Qwen35Config& target);
  // The target's tensors the drafter borrows have a supported format (4-bit embedding, 4/8-bit g64 LM head).
  static bool supports(const Qwen35& target);
  // The reduction a draft for this target reads its layer outputs with: "stream_mean" for a hyper-connected target
  // (Qwen3.8-Flash-Next's 4 streams), else "none" (dflash_config.target_hidden_reduction; a config without it takes it)
  static std::string target_reduction(const Qwen35Config& target);
  // A drafter config.json's text against a target: the failed checks (the load-time ones; empty: it loads)
  static std::vector<std::string> config_check(const std::string& config_json, const Qwen35Config& target);
  // Creates the drafter's and the 8-row verify's pipelines up front (in parallel, as Qwen35 does for its
  // prefill), so the first request does not create them inside its prompt commit and first cycles.
  // NI_PREWARM=0 skips it.
  static void prewarm_pipelines();

  std::unique_ptr<DFlashSeq> new_seq();
  // Prefix reuse: entries at positions >= pos no longer belong to the sequence (the target state was
  // restored to pos); afterwards d.ctx = pos. reset() empties the ring.
  static void rewind(DFlashSeq& d, int pos);
  static void reset(DFlashSeq& d) { d.ctx = d.valid_lo = 0; }
  // Ring snapshot (the engine keeps one per recurrent-state checkpoint): copies src's ring into dst on the GPU,
  // in order with the work in `e`, and its ctx / valid_lo. Restoring a checkpoint with its snapshot (then
  // rewind() to the checkpoint) gives the drafter the context it had there, however much was committed since.
  void encode_ring_copy(Encoder& e, const DFlashSeq& src, DFlashSeq& dst);

  // ---- context path (SPEC §6) ----
  // Prefill of prompt rows [start, n) (start > 0: a reused prefix, d.ctx == start): begin_prefill
  // arms the target capture of the rows that can still be visible, [max(start, n - 2047), n); run
  // the target's prefill chunks; encode_prefill_commit() projects them into the ring (d.ctx = n);
  // end_prefill() disarms the hook.
  void begin_prefill(int n, int start = 0);
  void encode_prefill_commit(Encoder& e, DFlashSeq& d);
  void end_prefill();
  // Host-side stand-in for the target captures of the prompt (tests): rows [0, rows) = positions
  // n - rows .. n - 1, bf16 [rows][n_slots * H]. Call after begin_prefill(n).
  void set_prompt_captures(const uint16_t* bf16_rows, int rows);
  // Decode: arm_verify(P) before the target's encode_verify at P captures its rows into capt();
  // encode_commit(e, d, m) adds verify rows 0..m-1 at positions d.ctx .. d.ctx + m - 1.
  void arm_verify(int P, int rows = kB);  // rows: the verify's (a wide tree verify: its capacity)
  void disarm();
  void encode_commit(Encoder& e, DFlashSeq& d, int m);
  // Batched decode: d's staging buffer and its capture hook (once; allocated on first use), and the commit of its
  // staged rows into the ring (d.ctx += d.staged, d.staged = 0)
  void stage_init(DFlashSeq& d);
  void encode_commit_staged(Encoder& e, DFlashSeq& d);
  // Batched decode at T > 0: d keeps the walk of its draft (encode_save_walk right after its encode_draft); after the
  // batched pass, the exact acceptance of its rows [r0, r0 + K + 1) (stage-1 candidates n per row), as encode_accept
  // does for a single verify: tokens[P + 1 + a] = the next token, d.accepted() = a once the command buffer completed
  void encode_save_walk(Encoder& e, DFlashSeq& d);
  void encode_accept_rows(Encoder& e, Seq& s, DFlashSeq& d, int P, int K, const SamplingParams& sp, int r0, uint32_t n);
  // Batched decode under the batch budget: d keeps the walk's scores of its draft (d.scores(), the budget's input; right
  // after its encode_draft)
  void encode_save_scores(Encoder& e, DFlashSeq& d);
  Buffer capt() const { return capt_; }  // bf16 [32][n_slots * H] (rows of the last verify)

  // ---- drafting pass (SPEC §4, §5, §7) ----
  // Block [tokens[P], M x 7] at positions P..P+7 (requires d.ctx == P); writes the proposals to
  // tokens[P+1..P+7]; candidates, walk and q stay in the buffers below. With
  // sp.temperature > 0 the walk samples (uniforms keyed by sp.seed and the position).
  void encode_draft(Encoder& e, Seq& s, DFlashSeq& d, int P, const SamplingParams& sp);

  // ---- decode cycle (SPEC §3, §8, §9) ----
  // Acceptance after the target's verify of [anchor, d_0 .. d_{K-1}] at P (K = proposals verified,
  // 1..7): greedy (T = 0: longest prefix equal to the verify argmax) or exact speculative sampling
  // with the walk's q (T > 0) on the GPU; writes the bonus / correction token to tokens[P+1+a].
  // accepted() = a once the command buffer has completed.
  void encode_accept(Encoder& e, Seq& s, int P, int K, const SamplingParams& sp);
  // The target's sampler distribution of verify rows 0..R-1 (dist_ids() / dist_probs()), T > 0.
  void encode_dist(Encoder& e, int R, const SamplingParams& sp);
  const int* dist_ids() const { return dist_id_.as<int>(); }       // [8][kTopkMax], -1 past the kept prefix
  const float* dist_probs() const { return dist_p_.as<float>(); }  // [8][kTopkMax]
  // One whole cycle into `e`, no host round trip inside: ring commit of the previous cycle's m_prev
  // kept rows, the drafting pass from the anchor tokens[P], the target's verify of the first K
  // proposals with captures, the acceptance. Afterwards tokens[P+1 .. P+1+accepted()] are the next
  // tokens; the caller emits m <= accepted() + 1 of them, calls target.commit_rows(s, m) and passes
  // m as the next cycle's m_prev (P advances by m).
  void encode_cycle(Encoder& e, Seq& s, DFlashSeq& d, int P, int m_prev, int K, const SamplingParams& sp);
  // The same cycle as two command buffers committed back to back (no host round trip between them):
  // the small first one (ring commit + drafting pass, ~85 dispatches) starts on the GPU while the host
  // encodes the second (verify + acceptance, ~600 dispatches), which hides most of the encoding time.
  void encode_cycle_draft(Encoder& e, Seq& s, DFlashSeq& d, int P, int m_prev, const SamplingParams& sp);
  void encode_cycle_verify(Encoder& e, Seq& s, int P, int K, const SamplingParams& sp);
  // Double-buffered loop: the drafting half of the NEXT cycle reads its anchor position and the rows to
  // commit from a GPU-side state that the current cycle's acceptance writes, so it can be committed right
  // behind the current verify, before the host has read the result (the GPU then never waits for the
  // host between cycles). gpu_state_reset(P) sets "anchor P, nothing to commit" (host write: only while
  // the GPU is idle, e.g. after the prefill). P_max bounds the anchor (capacity check). The caller keeps
  // d.ctx = the anchor position after each cycle (the GPU committed the accepted rows).
  void gpu_state_reset(int P);
  void encode_cycle_draft_gpu(Encoder& e, Seq& s, DFlashSeq& d, int P_max, const SamplingParams& sp);
  int accepted() const { return acc_.as<int>()[0]; }
  // proposals the last completed cycle verified (K, or the dynamic depth's choice; a tree: its live nodes, as its
  // acceptance recorded them: kN may already be the next cycle's)
  int verified(int K) const {
    const int* t = tree_buf_.as<int>();
    return tree_ ? (t[kf::kObs] > 0 ? t[kf::kObs] : t[kf::kN]) - 1
                 : dyn_tau_ > 0 ? std::min(K, int(kdyn_.as<uint32_t>()[0])) : K;
  }
  // KFlash on every target (NI_KFLASH=0 or NI_KFLASH_TREE=0 keeps the chain; a genuine NI_KFLASH_CAP=<n> below the
  // full depth, the F74 depth cap, keeps chains too and caps the depth -- a cap at or above the full depth is a
  // no-op; kf_tree_default() in dflash2.cpp): the single-stream cycles (encode_cycle*)
  // verify a best-first tree over the lattice (the shared builder kf_build on this drafter's children tables,
  // dfl_kf_table) instead of the walk's chain, under the shared budget (KfBudget: the lattice's probabilities
  // calibrated against the verify's own acceptances, a cycle's GPU time per row count measured on this Mac), and
  // accept it with the shared kf_accept: greedy and sampled alike the emitted tokens are plain decoding's (at T > 0 its
  // sampler's draws with each position's uniform). The verify's rows: whole 8-row tiles on dense targets (8, 16 or 32
  // per cycle by the size rule where the target runs wide tree verifies, Qwen35::verify_wide_ok; NI_KFLASH_ROWS
  // restricts them; else 8), 1 .. 8 live rows on MoE targets (the experts route the live rows alone). encode_draft (the
  // batched path) keeps the walk: there the batch budget (batch_budget(), KfBatch) chooses each member's rows from its
  // chain under the same calibration and a cost measured the same way.
  bool tree() const { return tree_; }
  int tree_rows() const { return tree_rows_; }  // the widest tree verify (8, 16 or 32)
  void set_tree(bool on);
  const int* tree_desc() const { return tree_buf_.as<int>(); }  // the tree descriptor (kflash.h) of the last cycle
  KfBudget* budget() const { return kf_budget_.get(); }
  KfBatch* batch_budget() const { return kf_batch_.get(); }
  // after each tree cycle completed: the cycle's GPU ms for the budget, its drafting half's command buffer and its
  // verify's (the loop calls it after its wait)
  void observe(double ms);
  // proposals verified per cycle: NI_KFLASH_VERIFY (1..block - 1), or NI_KFLASH_CAP=<n> (the F74 depth cap, which
  // also keeps the chain; only a genuine cap below the full depth engages), default block() - 1
  int verify_depth() const { return vdepth_; }
  // dynamic verify depth threshold (dfl_depth; MoE targets only): 0.5 by default, NI_KFLASH_DYN=tau, 0 = off
  float dyn_tau() const { return dyn_tau_; }
  // sampled cycles verify with row-independent MoE numerics (Qwen35::set_verify_moe_exact)
  bool exact_moe() const { return exact_moe_; }
  // The downward depth gate (M3; NI_KFLASH_GATE=<p>[:<win>], off by default): a rolling per-position acceptance
  // window over the completed cycles. Each observed cycle shifts in two bits per proposal position: tau kept
  // it (i < kdyn, dfl_depth's choice), and it was accepted. Greedy acceptance is a prefix, so i < a is an
  // acceptance and i >= a is not -- positions past the rejection were never tested, but the statistic this
  // gate needs does NOT condition on reaching them: m_i / n_i is the MARGINAL acceptance of position i among
  // the cycles where tau kept it, P(accepted through i | tau kept i), the same quantity the break-even p was
  // fitted from (the marginals p1..p7). A reached-conditional hazard would sit near 1 at depth and never cap.
  // kmax() is the smallest position i >= 1 whose marginal acceptance m_i / n_i fell below the break-even p
  // with at least kMinN observations behind it, else K: from that proposal on the cycle pays more per
  // verified row than the position's acceptances buy. Pure host arithmetic, downward only (never above the
  // static depth), warmup = the first win cycles keep K. The window is a per-request statistic: the engine
  // calls gate_reset() when a request starts; a park keeps it (with --slots above 1, a request starting while
  // another is parked clears the parked one's window too -- it re-warms; the gate only moves kmax down, so
  // that costs warmup cycles, never correctness).
  struct DepthGate {
    static constexpr int kPos = kB - 1;  // proposal positions 0..6
    static constexpr int kWin = 64;      // the rolling window, cycles (one bit per cycle per position)
    static constexpr int kMinN = 4;      // a position caps only with at least this many kept observations
    uint64_t keep[kPos] = {}, acc[kPos] = {};
    uint32_t cycles = 0;  // observed cycles
    void observe(int kdyn, int a) {
      for (int i = 0; i < kPos; ++i) {
        keep[i] = (keep[i] << 1) | uint64_t(i < kdyn);
        acc[i] = (acc[i] << 1) | uint64_t(i < a && i < kdyn);
      }
      ++cycles;
    }
    void reset() { *this = DepthGate{}; }  // a request starts: warmup begins again (see gate_reset)
    // The chain's best depth (NI_KFLASH_CHAIN): the K in 1..Kmax with the most expected tokens per ms of cycle,
    // 1 + sum_{i < K} m_i over cost[K], m_i the marginal acceptance of position i in the window. A position with fewer
    // than kMinN kept observations (never verified yet, or not lately: the window forgets) is taken at the last
    // known position's rate, so a depth the window no longer covers is tried again. cost[k]: ms of a k-proposal cycle.
    int kbest(int Kmax, int win, const double* cost) const {
      if (Kmax < 2 || cycles < uint32_t(kMinN)) return Kmax;
      const uint64_t m = win >= kWin ? ~uint64_t(0) : (uint64_t(1) << win) - 1;
      double e = 1.0, best = 0.0, last = 1.0;
      int kb = Kmax;
      for (int k = 1; k <= Kmax && k <= kPos; ++k) {
        const int n = __builtin_popcountll(keep[k - 1] & m);
        const double mi = n >= kMinN ? double(__builtin_popcountll(acc[k - 1] & m)) / double(n) : last;
        last = mi;
        e += mi;
        const double v = e / cost[k];
        if (v > best) best = v, kb = k;
      }
      return kb;
    }
    int kmax(int K, float p, int win) const {
      if (K < 2 || cycles < uint32_t(win)) return K;  // warmup: the first win cycles keep the static depth
      const uint64_t m = win >= kWin ? ~uint64_t(0) : (uint64_t(1) << win) - 1;
      for (int i = 1; i < K && i < kPos; ++i) {
        const int n = __builtin_popcountll(keep[i] & m);
        if (n < kMinN) continue;  // not enough evidence at this position yet
        if (float(__builtin_popcountll(acc[i] & m)) / float(n) < p) return i;
      }
      return K;
    }
  };
  // the gate's break-even marginal acceptance (0 = off) and its window; the cap it applies is per-cycle,
  // downward only
  float gate_p() const { return gate_p_; }
  // a request starts: both windows clear and warm up again (a per-request statistic; a park keeps them).
  // The engine calls this where the request's speculative loop begins -- not gpu_state_reset, which every
  // park also hits.
  void gate_reset();

  // results of the last pass (host-visible after the command buffer completed)
  const int* cand_ids() const { return cand_i_.as<int>(); }       // [7][16]
  const float* cand_vals() const { return cand_v_.as<float>(); }  // [7][16]
  const float* qprob() const { return qprob_.as<float>(); }       // [7][16] (sampled walk)
  const int* walk_k() const { return walk_k_.as<int>(); }         // [7]
  const float* walk_scores() const { return walk_s_.as<float>(); }// [7][16]
  const float* edges() const { return edges_.as<float>(); }       // [7][16][16]
  const float* logits() const { return logits_.as<float>(); }     // [8][Vd] (row 0 unused; Vd = head_rows())
  uint32_t head_rows() const { return draft_vocab(); }             // draft logit columns (vocab or the reduced head)
  const uint32_t* head_ids() const { return head_n_ ? head_ids_.as<uint32_t>() : nullptr; }  // column -> token id
  const float* sel_hidden() const { return sel_.as<float>(); }    // [8][256]
  const float* final_hidden() const { return n_.as<float>(); }    // [8][H] after the last layer

  // ---- debugging / tests ----
  // h0 override: when set, the pass starts from these 8 fp32 rows instead of the embedding.
  void set_h0(const float* rows8xH);
  void clear_h0() { h0_set_ = false; }
  // Per-stage copies (cycle-0 style intermediates) into named buffers; see dflash2.cpp.
  void set_debug(bool on);
  // draft attention kernel: 0 = default (simdgroup-matrix; NI_KFLASH_ATTN=scalar), 1 = scalar, 2 = mma
  void set_attn_variant(int v) { attn_variant_ = v; }
  // prompt context commit: rows <= threshold go through 8-row chunks (-1: NI_KFLASH_PF8, default 256)
  void set_pf8(int rows) { pf8_ = rows; }
  const std::map<std::string, Buffer>& debug_bufs() const { return dbg_; }
  // fp32 c(j) = RMSNorm(x_ctx W_fc^T; hidden_norm) of the last commit: prefill rows [0, rows) or
  // decode rows [0, m) (tests)
  Buffer ctx_c() const { return cdbg_; }
  // the prompt capture rows written by the target hook (bf16 [rows][n_slots * H])
  Buffer prompt_captures() const { return pcap_; }

 private:
  struct DLayer {
    const Tensor *in_w = nullptr, *post_w = nullptr, *qn = nullptr, *kn = nullptr;
    const Tensor *ac_base = nullptr, *mc_base = nullptr;
    QLinear ac, q, kv, o, mc, gate, up, down;  // kv: row view of kv_all_
    Qwen35::PackedCoeffBuffers gate_packed, up_packed, down_packed, q_packed, kv_packed, o_packed;
  };

  void load_config(const std::string& dir);
  const Tensor* own(const Tensor& t, const char* label, bool tracked = false);
  QLinear quantize(const std::vector<const Tensor*>& parts, const char* label, const std::vector<uint32_t>& perm = {});
  QLinear row_view(const QLinear& src, uint32_t r0, uint32_t n);
  void alloc_buffers();
  void load_v8_packed_coeff();
  // a 16-row block's drafting pass on the tensor path: not the v1 drafter, the matrix units on, 4-bit group-64
  // projections, the fused attention (the load-time gate below refuses NI_KFLASH_BLOCK=16 without it)
  bool rows16_tensor_ok() const;
  // and whether this target and these knobs allow the block at all: trees on, a depth-15 walk (NI_KFLASH_VERIFY >= 15),
  // the target's wide tree verify, and rows16_tensor_ok
  bool rows16_auto_ok() const;

  // dfl_qmm8, or the target's tensor-op GEMM qmm8t (src/kernels/tensor/verify8t.metal) on the X8 table's T table
  // when the target has it on (Qwen35::v8_tw) and every segment is 4-bit group 64 with oscale 1
  // tiles > 1 (16-row blocks): the same GEMM on each following 8-row tile of the X8 table (xh + t * 16 K halfs,
  // xs + t * K / 8 floats) into y + t * 8 y_ld floats (tensor path only)
  void enc_qmm8(Encoder& e, const std::vector<DflSeg8>& segs, const Buffer& xh, const Buffer& xs, uint32_t K,
                uint32_t x_ld, int tiles = 1);
  bool tw_for(const std::vector<DflSeg8>& segs, uint32_t K) const;
  void enc_qmm8_gu(Encoder& e, const QLinear& g, const QLinear& u, const Buffer& xh, const Buffer& xs) {
    dfl_enc_qmm8_gu(e, g, u, xh, xs, hh_, hs_);
  }
  void enc_qmm_rows(Encoder& e, const QLinear& L, const Buffer& xh, const Buffer& y, int M);  // prefill GEMM
  void enc_commit_kv(Encoder& e, DFlashSeq& d, const Buffer& kv, int rows, int pos0);
  // encode_commit's projections of m rows of `src` (bf16 [8][n_slots * H]; the verify captures capt_ by default);
  // gather: rows gst[4 + r] of src (a tree cycle's accepted path)
  void enc_commit_from(Encoder& e, DFlashSeq& d, int m, const Buffer& src, bool gather = false);
  void encode_draft_impl(Encoder& e, Seq& s, DFlashSeq& d, int P, const SamplingParams& sp, bool gpu,
                         bool tree = false);
  void dbg(Encoder& e, const std::string& name, const Buffer& src, size_t bytes);

  Qwen35& tg_;
  std::string dir_;
  DFlash2Config cfg_;
  int bits_ = 4;
  int block_ = kB;         // kB, or 16 (the ctor picks it before anything is sized)
  int vdepth_ = kB - 1;    // proposals verified per cycle: verify_depth() (the ctor re-reads the env)
  size_t resident_ = 0;
  std::vector<DLayer> layers_;
  QLinear fc_, sel_w_, kv_all_;
  const Tensor *hnorm_ = nullptr, *norm_ = nullptr, *cbA_ = nullptr, *cbB_ = nullptr, *kn_all_ = nullptr;
  std::deque<Tensor> owned_;
  std::vector<Buffer> owned_bufs_;
  // #316 idea 3 (NI_KFLASH_SELUPD=<lr>, unset or 0: off): fp32 master copies of the selector's codebooks, updated on the
  // GPU after each tree verify (dfl_sel_update); the bf16 codebooks the lattice reads are then tracked buffers
  Buffer selupd_A_, selupd_B_;
  float selupd_lr_ = 0.0f, selupd_tau_ = 1.3f;
  Buffer inv_freq_;

  CaptureHook hook_pf_, hook_vf_;
  int pf_n_ = 0, pf_rows_ = 0;

  // pass buffers (8 rows)
  Buffer h_, n_, xh_, xs_, xh2_, xs2_, hh_, hs_, gu_g_, gu_u_, dyn_, q_, kv_, Q_, Kb_, Vb_, part_o_, part_ml_, u_;
  Buffer logits_, sel_, tk_v_, tk_i_, cand_v_, cand_i_, edges_, walk_s_, qprob_, walk_k_, rope_cs_;
  // acceptance: target distributions of the verify rows, result {a, token}
  Buffer dist_id_, dist_p_, dist_keep_, acc_, kdyn_, gst_;
  float dyn_tau_ = 0.0f;    // T = 0 (0: dynamic depth off)
  float dyn_tau_t_ = 0.0f;  // T > 0
  uint32_t dyn_rule_ = 0;   // dfl_depth rule (NI_KFLASH_DYN_RULE)
  bool exact_moe_ = true;  // MoE targets: row-independent expert numerics, tree verifies at every T and the chain's at T > 0 (NI_KFLASH_EXACT_MOE=0 off)
  // the downward depth gate (gate_p()): one window per sampling mode (0 = greedy, 1 = sampled: tau differs,
  // the acceptance statistics must not mix), and the previous chain cycle's bookkeeping -- its (kdyn, accepted) pair is
  // read when the next chain cycle encodes (the loop waits every verify first, and a drafting half in
  // flight writes neither acc_ nor kdyn_)
  float gate_p_ = 0.0f;
  int gate_win_ = DepthGate::kWin;
  bool gate_trace_ = false;  // NI_KFLASH_GATE_TRACE=1: one line per cycle with the pair and the cap
  DepthGate gate_[2];
  bool gate_prev_ = false;        // acc_/kdyn_ hold a completed chain cycle of this run (gpu_state_reset clears)
  bool gate_prev_masked_ = false; // that cycle ran under grammar masks: its acceptance is distorted, not observed
  int gate_prev_mode_ = 0;        // that cycle's mode (gate_ index)
  bool chain_best_ = false;       // NI_KFLASH_CHAIN: the chain's depth by expected tokens per ms (DepthGate::kbest)
  double chain_cost_[kB] = {};    // ms of a cycle verifying k proposals (EMA; 0 until measured)
  int gate_prev_k_ = 0;           // that cycle's verified proposals when no dynamic depth runs (the host chose them)
  // KFlash (see tree()): the tree descriptor (int32 [kf::kWords]), the lattice's children tables (clq float
  // [7][16][16], ctok int, the constant successors), the builder's live-row word, the budget
  bool tree_ = false;
  bool hist_ = false;  // the history lane (dfl_hist): default on for the 35B-A3B on an M5-class Mac, NI_KFLASH_HIST=<nmin>,<nmax>,<cap> or 0
  int hist_nmin_ = 3, hist_nmax_ = 8, hist_cap_ = 4;
  bool gst_tree_ = false;  // the drafter state's rows are a tree acceptance's path (gst[4 ..]): commits gather them
  int tree_rows_ = kB;     // the widest allowed verify (the budget's max rows)
  int tree_cap_ = kB;      // the verify capacity of the cycle being drafted (tree_rows_ unless the context is short)
  static std::string r_list(uint32_t allowed);
  Buffer tree_buf_, kf_clq_, kf_tok_, kf_next_, kf_live_;
  std::unique_ptr<KfBudget> kf_budget_;
  // the other block's state while set_block holds one (narrow_ok): budget, rows of the widest verify, depth, rows
  std::unique_ptr<KfBudget> kf_budget_alt_;
  int tree_rows_alt_ = kB, vdepth_alt_ = kB - 1, block_alt_ = kB;
  std::unique_ptr<KfBatch> kf_batch_;  // batched decode's rows (the same key + "-batch")
  // T > 0: the walk samples its chain at T_q = walk_tf_ * T (NI_KFLASH_QT; 0 = argmax chain with one-hot q)
  float walk_tf_ = 1.0f;
  // MLP and LM head on the target's 8-row verify GEMMs (Qwen35::enc_gu8 / enc_qmm8 with the verify's V8Knobs;
  // NI_KFLASH_V8, default on for hidden >= 2560 (default_v8), 6-16% faster than dfl_qmm8 on the drafters measured): inputs permuted
  // into their table
  bool v8_ = false;
  Buffer v8t_, v8h_, v8hs_;
  Qwen35::PackedCoeffBuffers kv_all_packed_, fc_packed_;  // the ring commit's K|V projection (NI_V8_PACKED_COEFF_NF1)
  // Reduced draft head (NI_KFLASH_HEAD=n rows, 0 = the full vocabulary): the target lm_head rows of the n
  // highest-ranked token ids (a ranked id list from NI_KFLASH_HEAD_IDS, kHeadRows by default; else id order =
  // the tokenizer's BPE merge order, kHeadRowsIdOrder) plus every id >= the first end-of-sequence id
  // (added/special tokens), ascending; the drafter's top-16 then picks among those ids only (the verify always
  // uses the full head, so outputs are unchanged).
  QLinear head_sub_;
  Qwen35::PackedCoeffBuffers head_packed_;
  // The low-rank shortlist head (build_lowrank; NI_KFLASH_LOWRANK): logits ~ (x A) B^T pick each chunk's top 16,
  // the head's rows rescore them (dfl_lr_rescore)
  QLinear lrA_, lrB_;
  Qwen35::PackedCoeffBuffers lrA_packed_;
  uint32_t lr_r_ = 0;
  Buffer lr_y_, lr_xh_, lr_xs_, lr_perm_;
  void build_lowrank(uint32_t r);
  Buffer head_ids_;
  uint32_t head_n_ = 0;  // 0: full head
  void build_head(int n, bool explicit_n);
  const QLinear& draft_head() const { return head_n_ ? head_sub_ : tg_.lm_head(); }
  uint32_t draft_vocab() const { return head_n_ ? head_n_ : uint32_t(cfg_.vocab); }
  void enc_to_v8(Encoder& e, const Buffer& xh, uint32_t K, const Buffer& table);
  void enc_qmm8_cp(Encoder& e, const QLinear& L, const Tensor* base, const Buffer& xh, const Buffer& xs);
  // context commit
  Buffer capt_, y8_, c8_, kv8_, cdbg_;
  Buffer pcap_, xph_, yph_, cph_, kvph_;
  int max_splits_ = 32;  // partial buffers (attention splits)
  // context splits of the draft attention (NI_KFLASH_ATTN_SPLITS, <= max_splits_)
  int attn_splits_ = std::clamp(kenv("ATTN_SPLITS") ? atoi(kenv("ATTN_SPLITS")) : 16, 1, 32);
  bool h0_set_ = false, debug_ = false;
  int attn_variant_ = 0, pf8_ = -1;
  std::map<std::string, Buffer> dbg_;
};

} // namespace ni
