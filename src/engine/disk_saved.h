#pragma once
#include "engine/prefix_cache.h"

#include <cstddef>
#include <cstdint>
#include <vector>

constexpr uint8_t kProdUnset = 0, kProdGpu = 1, kProdMixed = 255;

// Combines a slot's accumulated producer tag `cur` with a prefill chunk (`split_ok`: executed via ANE split;
// `ane_tag`: active producer tag 1=GPU or >=2 ANE precision mode; `split_failed`: attempted split reran on GPU).
inline uint8_t merge_producer_tag(uint8_t cur, bool split_ok, uint8_t ane_tag, bool split_failed = false) {
  if (cur == kProdMixed) return kProdMixed;
  if (split_ok) {
    const uint8_t step = ane_tag >= 2 ? ane_tag : 2;
    return !cur || cur == step ? step : kProdMixed;
  }
  if (!split_failed && cur >= 2 && ane_tag == cur) return cur;
  return !cur || cur == kProdGpu ? kProdGpu : kProdMixed;
}

struct DiskRestoreOutcome {
  bool restored = false, failed = false;
};

// Re-selects against `tag_now()` when producer mode changed before commit and retries once on a post-read mismatch.
template <class TagFn, class LookupFn, class RestoreFn>
DiskRestoreOutcome disk_resolve_restore(ni::pcache::Hit hit, bool check_resv, uint32_t init_tag, int post_ram,
                                        TagFn&& tag_now, LookupFn&& lookup, RestoreFn&& restore) {
  auto lookup_cur = [&](int ram) -> ni::pcache::Hit {
    for (int i = 0; i < 2; ++i) {
      const uint32_t t = tag_now();
      ni::pcache::Hit h = lookup(ram, t);
      if (!h || tag_now() == t) return h;
    }
    return {};
  };
  if (check_resv && tag_now() != init_tag) hit = lookup_cur(post_ram);
  for (int i = 0; i < 2 && hit; ++i) {
    bool mismatch = false;
    if (restore(hit, &mismatch)) return {true, false};
    if (!mismatch) return {false, true};
    hit = lookup_cur(0);
  }
  return {false, false};
}

// What a save attempt did, and what that means for Slot::disk_version. A slot's version is the one the SSD holds only
// when the write of it landed, or when the SSD takes nothing from it; a save refused for lack of room, or one that
// failed while writing, leaves the slot's version unsaved (#467: such a failure used to be recorded as a save, so
// disk_safe_to_replace let another conversation replace a slot whose state was never written, and that conversation's
// next request read its prompt again).
enum class SaveOutcome : uint8_t {
  kNoRoom,         // the cache is at its limit (or the volume has none): nothing was written
  kWriteFailed,    // a piece could not be written: the limit was reached mid-save, or the write failed
  kEntryFailed,    // the pieces were written but the conversation's entry could not be
  kNothingToTake,  // the SSD takes nothing from this slot (empty, or no conversation worth storing)
  kLanded,         // written and recorded: the slot's version is on the SSD
};

// Whether this outcome makes the slot's current version the one the SSD holds.
inline bool save_landed(SaveOutcome o) {
  return o == SaveOutcome::kLanded || o == SaveOutcome::kNothingToTake;
}

// What an outcome means to the code that asked: the slot's version becomes the saved one, and the next attempt waits
// (a save that could not be written is not worth copying again straight away). A cache with no room at all is a reason
// for every slot to wait; a write that failed is a reason for that slot alone, whose copy may be too large for the room.
struct SaveVerdict {
  bool save;        // the slot's version counts as on the SSD
  bool pace_retry;  // wait before the next attempt
  bool cache_full;  // the wait is not about this slot: no room for any
};
inline SaveVerdict save_verdict(SaveOutcome o) {
  return {save_landed(o), !save_landed(o), o == SaveOutcome::kNoRoom};
}

// Whether to leave a slot alone for now: waiting out a refused save on this slot, or waiting out a cache that had no room.
inline bool skip_retry(bool waiting, bool cache_full, bool same_version) {
  return waiting && (cache_full || same_version);
}

// Whether a save that landed ends the wait: only the cache-wide one (the room that came free may be this slot's too). A
// wait on one slot's own version ends when the slot changes or the clock runs out: another slot's save says nothing
// about the room this slot's pieces need.
inline bool clear_retry_on_save(bool cache_full) { return cache_full; }

// #467: the version of each slot whose save was refused (0: none), which skip_retry compares with the slot's version: a
// slot whose own save was refused waits, and the write-behind's pick leaves it alone while it does. The store is built
// with one entry per slot when it starts, so the size is a constructor argument rather than a later call: entries that
// were never sized remember nothing, every slot then looks unwaiting, and a slot whose save keeps failing is copied
// again at every quiet spell (~10 s) instead of once per retry_ms, while the slots behind it starve. The caller holds the
// store's mutex.
class RefusedVersions {
 public:
  explicit RefusedVersions(size_t slots) : v_(slots, 0) {}
  size_t size() const { return v_.size(); }
  uint64_t get(int i) const { return i >= 0 && size_t(i) < v_.size() ? v_[size_t(i)] : 0; }
  void set(int i, uint64_t version) {
    if (i >= 0 && size_t(i) < v_.size()) v_[size_t(i)] = version;
  }

 private:
  std::vector<uint64_t> v_;
};

// A slot as the write-behind sees it. The pick takes the one used longest ago among those that can be written: not busy,
// not on the SSD, not waiting out a refused save (one slot whose conversation never fits must not block the others).
struct WriteCandidate {
  bool busy = false, saved = false, waiting = false;
  double last_used = 0;
};
inline int pick_write(const std::vector<WriteCandidate>& v) {
  int best = -1;
  for (size_t i = 0; i < v.size(); ++i) {
    const WriteCandidate& s = v[i];
    if (s.busy || s.saved || s.waiting) continue;
    if (best < 0 || v[size_t(best)].last_used < s.last_used) best = int(i);
  }
  return best;
}

// Whether the conversation a slot holds may be replaced: it is on the SSD, there is no SSD, or it is shorter than the
// cache stores (quick to read back, not worth keeping).
inline bool safe_to_replace(bool have_disk, uint64_t version, uint64_t disk_version, size_t tokens, int min_pos) {
  if (!have_disk || version == disk_version) return true;
  return int(tokens) < min_pos;
}
