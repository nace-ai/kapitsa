// What the chat engine needs from a model, whatever its architecture: per-conversation state with growing KV
// caches and recurrent-state checkpoints, the prefill and decode passes. Qwen35 (the Qwen3.5 family: Gated
// DeltaNet + attention, MLX safetensors) and NemotronH (Mamba-2 + attention + LatentMoE, NVIDIA safetensors) implement it;
// their speculative decoding paths (MTP / DFlash2, LiLiCorr) are driven by the engine through the classes.
#pragma once
#include "metal/gpu.h"
#include "vision/embed.h"

#include <algorithm>
#include <memory>
#include <string>
#include <vector>

namespace ni {

struct TokenSuppression {
  Buffer mask;
  int words = 0;
};

// One conversation's state: token buffer, recurrent states, attention KV cache.
struct Seq {
  std::shared_ptr<const TokenSuppression> suppression;
  // Positions the attention caches hold now, which is also their row stride (every kernel takes it as
  // max_seq). It grows on demand up to `limit` (Model::reserve); encoding past it is a fatal "context full".
  int cap = 0;
  int limit = 0;                   // the conversation's context: max positions
  int loops = 0;                   // looped models (Dory): the recurrent block's loop count (0: the model's default)
  Buffer tok;                      // int32 [limit + 8]
  std::vector<Buffer> conv, rec;   // per layer (recurrent layers only: GDN / Mamba-2)
  std::vector<Buffer> kc, vc;      // per layer (attention layers only), half [Hkv, cap, D]
  // speculative decoding: rows accepted by the last verify, not yet folded into conv/rec
  std::vector<Buffer> pend_qkv, pend_k, pend_g, pend_d;  // per recurrent layer
  int n_pend = 0;
  // KFlash tree verifies: the pending rows are the verify rows pend_path[0 .. n_pend) (int32, the accepted path the
  // tree acceptance writes), not rows 0 .. n_pend
  Buffer pend_path;
  bool pend_tree = false;
  // Qwen3.5 lazy GDN fold (Qwen35::encode_verify8): accepted rows of an earlier verify not yet stored into rec (per
  // recurrent layer: k / g / d rows, n_back of them); every pass but the next tree verify folds them first
  std::vector<Buffer> back_k, back_g, back_d;
  int n_back = 0;
  int pend_pos = 0;                // position of the first pending row (Nemotron-H)
  int pend_half = 0;               // which half of pend_qkv holds the pending rows (Nemotron-H: 2 x 8 rows)
  Buffer mtp_kc, mtp_vc;           // MTP head's attention cache (positions = trunk positions)
  // Qwen3.8-Flash-Next: per attention layer (and the MTP head's) the sparse-attention indexer's raw index keys
  // (half [cap, 128]) and block keys (bf16 [cap / 4, 128]), grown with the KV cache; the n-gram embedding's conv
  // window (fp32 [32, 4 x hidden], position mod 32)
  std::vector<Buffer> ixk, ixb;
  Buffer mtp_ixk, mtp_ixb;
  Buffer pconv;
  std::shared_ptr<void> draft_vocab;  // Qwen35: the MTP draft head's rows for this conversation's tokens
  int* tokens() { return tok.as<int>(); }
  // Images (src/vision): prompt rows these runs cover take image embeddings in the prefill (the engine sets it around
  // a prompt's prefill; null: text only). Positions (Model::set_rope_positions): rows [0, rope_n) rotate by the
  // (t, h, w) M-RoPE positions in rope_pos (int32 x 3 per row), later rows by row + rope_delta; rope_n == 0 and
  // rope_delta == 0: position = row, the text-only path.
  const std::vector<vision::EmbedRun>* embeds = nullptr;
  Buffer rope_pos;
  int rope_n = 0, rope_delta = 0;
  // Structured output (src/engine/grammar.h): token masks for the rows this sequence samples in its next pass (uint32
  // words, mask_words per row; bit t set: token t allowed), applied to its logits before its sampler (enc_logit_mask),
  // so that the sample and any speculative acceptance read the masked distribution. mask_rows 0: none, and no pass
  // changes. mask_event: the GPU waits for the host to signal mask_value before applying them (the host computes them
  // while the pass's layers run); null: they are in place when the pass is committed.
  Buffer mask;
  int mask_rows = 0, mask_words = 0;
  void* mask_event = nullptr;
  uint64_t mask_value = 0;
  int rid = -1;  // a model split across Macs (src/cluster/pipe.h): this sequence's id on the other Macs
  int rcap = 0;  // ... and the positions their caches hold (they round growth by their own rule: not always cap)
};

// Structured output: logits rows [0, rows) of `logits` (ld floats apart, vocab of them tokens) take s's mask rows
// [mask_row0, mask_row0 + rows), after a GPU wait for the host's signal when s.mask_event is set. Nothing is encoded for
// a sequence without masks (s.mask_rows 0).
void enc_logit_mask(Encoder& e, Seq& s, const Buffer& logits, int rows, int vocab, int ld, int mask_row0 = 0);
void enc_token_suppression(Encoder& e, const Seq& s, const Buffer& logits, int rows, int vocab, int ld);

// Snapshot of a Seq's recurrent state at a position (attention KV needs no copy: entries
// before `pos` stay valid as long as the token prefix matches).
struct Checkpoint {
  int pos = -1;
  std::vector<Buffer> conv, rec;
  Buffer pconv;  // Qwen3.8-Flash-Next: the n-gram embedding's conv window
  int rid = -1;  // a model split across Macs: this checkpoint's id on the other Macs
};

// An attention cache as the SSD prefix cache keeps it (src/engine/prefix_cache.h): [heads][s.cap][row_bytes], of which a
// state at pos keeps positions [0, pos)
struct KvRows {
  Buffer buf;
  int heads = 0;
  size_t row_bytes = 0;
  uint32_t pos_div = 1;  // >1 for position-compressed caches (1 row per pos_div positions, cap = cap / pos_div + 1)
};

struct SamplingParams {
  float temperature = 0.0f;
  float top_p = 1.0f;
  int top_k = 20;
  uint32_t seed = 0;
};

// What a model needs, from its headers only (no weights read): for fit checks before loading and `kapitsa
// doctor`. Bytes.
struct MemPlan {
  size_t weights = 0;      // trunk (vision tower and MTP excluded), as loaded
  // Qwen4Exp routed experts streamed from files. `weights` includes the minimum or pinned store in their place.
  size_t streamed = 0;
  size_t store_all = 0, store_least = 0;  // the store's bytes for every expert / its startup reservation
  size_t store_keep = 0;  // budget held aside beside an automatic affine store, outside its arena
  // An unsplit affine pack can keep its original stacked weights or stream. Cache the header facts,
  // never the budget-dependent choice (Qwen4Exp::expert_plan).
  struct {
    size_t weights = 0, slot = 0, experts = 0, min_activations = 0, checkpoint = 0;
  } affine;
  size_t mtp = 0;          // MTP head as loaded (bf16 linears become 4-bit), 0 without one (sidecar or shards)
  size_t activations = 0;  // prefill-chunk buffers (scale with the chunk)
  // the NI_PREFILL_GROUP per-chunk slot term (q20::group_slot_bytes; a streamed Qwen4Exp pack only), kept OUT of
  // `activations`: whether a load allocates it at all is the store-world choice (q20::group_world) - the store is
  // sized without it first and the slots pay only while it stays incomplete, so an all-resident model never groups
  // and never pays. A pre-load fit number that must carry the reservation adds the predicted charge
  // (ni::planned_group_world); Qwen4Exp::init_store decides live.
  size_t group_slots = 0;
  size_t slot_state = 0;   // per slot: recurrent state, checkpoints and the verify tape
  size_t kv_per_pos = 0;   // per slot and position
  size_t decode_bytes = 0; // weights one plain decode step reads (MoE: the routed share of the experts)
  size_t head_row_bytes = 0;  // one vocabulary row of the draft head (the output layer's, or its 8-bit copy)
  size_t decode_params = 0;   // weights one plain decode step multiplies (MoE: the routed experts only)
  int hidden = 0, layers = 0, ffn = 0;  // ffn: the dense FFN's intermediate size (0 for MoE)
  bool dense = false;
  bool ffn_ane = true;        // dense FFN weights in a format the Neural Engine split stages (any Kapitsa reads)
  bool ffn_mma = false;       // the M5 default share: the split's GPU share on the matrix units (Qwen35: NI_QMT,
                              // 4-bit g64, a model with an M5 share)
  std::string formats;        // "bf16", "4-bit group 64 + 80 modules 8-bit group 64", ...
  size_t ane = 0;             // a GPU + Neural Engine prefill split the model runs by default (Nemotron-H)
  size_t fixed(int slots) const { return weights + mtp + activations + size_t(slots) * slot_state + store_keep; }
};

// Neural Engine split statistics (dense Qwen3.5 prefill)
struct AneStats {
  int chunks = 0, evals = 0, reruns = 0;  // evals: ANE evaluations of chunks that held
  double ane_ms = 0;
};

class Model {
 public:
  virtual ~Model() = default;
  virtual int vocab() const = 0;
  virtual const std::vector<int>& eos_ids() const = 0;  // the config's end-of-sequence ids

  // ---- memory ----
  virtual void set_mem_budget(size_t bytes) = 0;
  virtual std::unique_ptr<Seq> new_seq(int limit, int initial = -1) = 0;
  virtual bool reserve(Seq& s, int need) = 0;
  virtual void drop_kv(Seq& s) = 0;
  virtual size_t kv_bytes_per_pos() const = 0;
  // What growing s's attention caches holds beside their new size while it copies the old rows (bytes): a reserve()
  // needs room for both. Default: a 256 MB batch, or the whole old cache when smaller.
  virtual size_t kv_grow_held(const Seq& s) const { return std::min(size_t(256) << 20, size_t(s.cap) * kv_bytes_per_pos()); }
  virtual void reset(Seq& s) = 0;
  virtual Checkpoint new_checkpoint() = 0;
  virtual void save(Encoder& e, const Seq& s, Checkpoint& c, int pos) = 0;
  virtual void restore(Encoder& e, Seq& s, const Checkpoint& c) = 0;
  // Copies the attention cache of positions [0, n) of `src` into `dst` (encoded into e; both caches hold at least n
  // positions): with a recurrent-state checkpoint at n, another conversation's state at that row. False: the model
  // cannot (nothing encoded).
  virtual bool copy_prefix(Encoder& e, const Seq& src, Seq& dst, int n) {
    (void)e, (void)src, (void)dst, (void)n;
    return false;
  }

  // ---- passes ----
  virtual void encode_step(Encoder& e, Seq& s, int pos, const SamplingParams& sp, uint32_t step, bool sample = true) = 0;
  virtual void encode_prefill(Encoder& e, Seq& s, int pos0, int T, const SamplingParams& sp, uint32_t step,
                              bool sample, Checkpoint* snap = nullptr, int snap_row = 0) = 0;
  virtual int prefill_chunk() const = 0;
  virtual bool can_snapshot() const = 0;
  // ---- layer-major prefill groups (NI_PREFILL_GROUP; Qwen4Exp with a streamed-expert store) ----
  // How many prefill chunks may run as one group: every layer visits every chunk of the group before the next layer
  // runs, so a streamed layer's experts are read once per group instead of once per chunk. 1 (every model but
  // Qwen4Exp, and Qwen4Exp by default): chunks run one at a time, as before.
  virtual int prefill_group() const { return 1; }
  // Encodes one group: the chunks Ts[0..nc) at pos0 into e (the caller commits and advances). Called only when
  // prefill_group() >= 2 and every chunk is plain - no checkpoint inside one, no split rerun, no image rows or
  // grammar mask, and none of them the pass's last chunk (that one samples) - so there is no SamplingParams and no
  // snapshot here; tokens[pos0 .. pos0 + sum(Ts)) are known. Base: the chunks one at a time.
  virtual void encode_prefill_group(Encoder& e, Seq& s, int pos0, const int* Ts, int nc) {
    int pos = pos0;
    for (int c = 0; c < nc; ++c) {
      encode_prefill(e, s, pos, Ts[c], SamplingParams{}, 0, /*sample=*/false);
      pos += Ts[c];
    }
  }
  // A model split across Macs (src/cluster/pipe.h): why its other Macs no longer answer ("" while they do). Once it is
  // set, passes still complete but their outputs are garbage: the engine ends the request with it.
  virtual std::string lost() const { return ""; }

  // ---- GPU + Neural Engine split of the dense prefill FFN (Qwen35); none elsewhere ----
  virtual bool ane_splits(int) const { return false; }
  // Chunks of this model's prefill go to a GPU + Neural Engine split, which runs chunks of at most FfnSplit::kMaxRows
  // rows and is calibrated per chunk: its chunking is left as it was (no tail room, no even split)
  virtual bool ane_split_on() const { return false; }
  virtual bool ane_finish_chunk() { return true; }
  // Gives up on the split of a chunk still running (a Neural Engine job that never reports): releases the GPU's
  // waits; ane_finish_chunk() then fails and the chunk reruns on the GPU alone
  virtual void ane_abort(const std::string& why) { (void)why; }
  // Decode and verify passes encoded into Gpu::begin_grouped() encoders (independent dispatches overlap)
  virtual bool grouped_passes() const { return false; }
  virtual void ane_poll() {}
  virtual bool ane_release() { return false; }
  virtual const AneStats& ane_stats() const {
    static const AneStats none;
    return none;
  }

  // ---- SSD prefix cache (src/engine/engine_disk.cpp) ----
  // What this model's states are (layers, heads, formats), for the cache's namespace; "" when its states are not cached
  // on the SSD
  virtual std::string disk_format() const { return ""; }
  // s's attention caches in a fixed order (mtp: the MTP head's too)
  virtual void disk_rows(const Seq& s, bool mtp, std::vector<KvRows>& out) const { (void)s, (void)mtp, (void)out; }
  // The state saved whole (recurrent state; Dory: its sliding-window caches), of s itself (c null: its live state) or
  // of checkpoint c of s: the same order and sizes for both
  virtual void disk_state(const Seq& s, const Checkpoint* c, std::vector<Buffer>& out) const {
    (void)s, (void)c, (void)out;
  }
  // Called after disk_restore populates s: drop host-side bookkeeping from s's prior conversation
  virtual void disk_restored(Seq& s) { (void)s; }

  // ---- images ----
  // The positions of a prompt of n rows whose images sit at `spans`, kept in s for every pass that follows (prefill,
  // decode, verify, drafts). Qwen35: interleaved M-RoPE. Default: nothing (attention without positions, as
  // Nemotron-H's). Call between requests (nothing in flight may read s).
  virtual void set_rope_positions(Seq& s, int n, const std::vector<vision::ImageSpan>& spans) {
    (void)s, (void)n, (void)spans;
  }
};

}  // namespace ni
