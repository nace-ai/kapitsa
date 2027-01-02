#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <vector>

// The ids a conversation's MTP drafts score beside the draft head's static rows (the lowest ids and the special
// tokens): the ones its tokens used, in order of appearance, up to a cap. Ids only: Qwen35::DraftVocab holds their rows.
//
// With pages, a script outside the static rows (Chinese: ids 95K-131K of Qwen's vocabulary) is taken in whole pages: a
// page with kPageHits of the last few hundred tokens comes in at once, next to the ids seen one by one. Only while
// 1 / kPageShare of those tokens are outside the static rows: English and code (3-7%) would fill the set with pages
// that hardly help, and leave no room when the conversation turns to another script.
namespace ni {

struct DraftIds {
  static constexpr int kPage = 4096, kPageHits = 8, kPageHalf = 256, kPageShare = 5;

  int lo, hi;  // the ids [lo, hi) are outside the static rows
  size_t cap;
  bool pages;
  std::vector<uint8_t> in;    // per vocabulary id: in the set
  std::vector<uint32_t> ids;  // in order of appearance
  int scanned = 0;            // tokens [0, scanned) of the conversation have been looked at
  // pages: of the last n tokens, those outside the static rows, in all and per page (all halved at 2 kPageHalf tokens),
  // and the ids of each page that are in the set
  std::vector<uint16_t> hits, got;
  int n = 0, outside = 0;
  bool stale = false;  // pages: ids of text that is gone are still in the set (see rewind)

  DraftIds(int vocab, int lo_, int hi_, size_t cap_, bool pages_)
      : lo(lo_), hi(hi_), cap(cap_), pages(pages_), in(size_t(vocab), 0) {
    if (pages) hits.assign(size_t(vocab) / kPage + 1, 0), got.assign(hits.size(), 0);
  }

  bool add(int id) {  // false: the set is full
    if (ids.size() >= cap) return false;
    in[size_t(id)] = 1;
    ids.push_back(uint32_t(id));
    if (pages) ++got[size_t(id) / kPage];
    return true;
  }

  void clear() {
    for (uint32_t id : ids) in[id] = 0;
    ids.clear();
    std::fill(got.begin(), got.end(), uint16_t(0));
    restart();
  }

  void restart() {  // the next scan looks at every token again; the ids stay
    std::fill(hits.begin(), hits.end(), uint16_t(0));
    scanned = n = outside = 0;
    stale = !ids.empty();
  }

  // The tokens from pos0 on may be replaced: the next scan starts there (pos0 == 0: a new conversation, the set starts
  // over). With pages the next scan looks at every token again, and the ids of the text that is gone stay as long as
  // there is room: the new text often uses some of them. Then the set starts over, so it always holds every id a new
  // conversation with the same tokens would have.
  void rewind(int pos0) {
    if (pages) {
      if (pos0 < scanned) restart();
    } else if (pos0 <= 0) {
      clear();
    } else {
      scanned = std::min(scanned, pos0);
    }
  }

  // Looks at the tokens [scanned, upto) of t. Returns the first index of ids that is new: the rows from there on are to
  // be gathered (0 when the set started over).
  size_t scan(const int* t, int upto) {
    if (upto < scanned) {  // rewound below what was scanned: look again
      if (pages) restart();
      scanned = 0;
    }
    size_t first = ids.size();
    for (int i = scanned; i < upto; ++i) {
      const int id = t[i];
      const bool out = id >= lo && id < hi;
      bool room = !pages || count(id, out);
      if (out && !in[size_t(id)] && !add(id)) room = false;
      if (room) continue;
      if (stale) {  // without the ids of the text that is gone, from the first token on
        clear();
        first = 0;
        i = -1;
      } else if (ids.size() >= cap) {
        break;  // full: nothing comes in until it starts over
      }
    }
    scanned = std::max(scanned, upto);
    return first;
  }

 private:
  bool count(int id, bool out) {  // false: a page is to come in and has no room
    if (++n >= 2 * kPageHalf) {
      n /= 2;
      outside /= 2;
      for (uint16_t& h : hits) h /= 2;
    }
    if (!out) return true;
    ++outside;
    const int pg = id / kPage, a = std::max(pg * kPage, lo), b = std::min((pg + 1) * kPage, hi);
    const size_t missing = size_t(b - a) - got[size_t(pg)];
    if (++hits[size_t(pg)] < kPageHits || outside * kPageShare < n || !missing) return true;
    if (ids.size() + missing > cap) return false;
    for (int k = a; k < b; ++k)
      if (!in[size_t(k)]) add(k);
    return true;
  }
};

}  // namespace ni
