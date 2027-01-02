// Which ids a conversation's MTP drafts score beside the static rows (src/model/draft_ids.h). CPU only.
//
// The sizes are Qwen4-35B-A3B's: 248,320 ids, static rows below 32,768 and from 248,044 on, at most 28,672 ids. Chinese
// ids are about 95,000 to 131,000, Korean and Arabic above that.
#include "model/draft_ids.h"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <set>

#define CHECK(condition) do { if (!(condition)) { \
  std::fprintf(stderr, "CHECK failed at %s:%d: %s\n", __FILE__, __LINE__, #condition); std::abort(); \
} } while (false)

using ni::DraftIds;
using Text = std::vector<int>;

static constexpr int kVocab = 248320, kLo = 32768, kHi = 248044, kCap = 28672, kPage = DraftIds::kPage;

static DraftIds make(bool pages = true, size_t cap = kCap) { return DraftIds(kVocab, kLo, kHi, cap, pages); }
static size_t scan(DraftIds& d, const Text& t) { return d.scan(t.data(), int(t.size())); }

static Text text(int seed, int n, int a, int b, double share) {  // share of the n tokens in [a, b), the rest static
  std::mt19937 rng{unsigned(seed)};
  Text t;
  for (int i = 0; i < n; ++i)
    t.push_back(int(rng() % 1000) < int(share * 1000) ? a + int(rng() % unsigned(b - a)) : 100 + int(rng() % 30000));
  return t;
}
static Text chinese(int seed, int n) { return text(seed, n, 95000, 128000, 0.6); }
static Text korean(int seed, int n) { return text(seed, n, 131072, 155648, 0.6); }
static Text operator+(Text a, const Text& b) {
  a.insert(a.end(), b.begin(), b.end());
  return a;
}

// No id twice, none of the static ones, no more than the cap, and the marks and page counts agree with the list
static void sound(const DraftIds& d) {
  CHECK(d.ids.size() <= d.cap);
  CHECK(std::set<uint32_t>(d.ids.begin(), d.ids.end()).size() == d.ids.size());
  size_t marked = 0;
  for (uint8_t m : d.in) marked += m;
  CHECK(marked == d.ids.size());
  std::vector<int> got(size_t(kVocab) / kPage + 1, 0);
  for (uint32_t id : d.ids) {
    CHECK(int(id) >= d.lo && int(id) < d.hi && d.in[id]);
    ++got[id / kPage];
  }
  for (size_t p = 0; p < d.got.size(); ++p) CHECK(d.got[p] == got[p]);
}

// The set holds what a new conversation with the same tokens gets, in the same order
static void as_new(const DraftIds& d, const Text& t) {
  DraftIds f = make(d.pages, d.cap);
  scan(f, t);
  sound(d);
  CHECK(d.ids == f.ids && d.scanned == f.scanned);
  if (d.ids.size() < d.cap) CHECK(d.hits == f.hits && d.n == f.n && d.outside == f.outside);
}

static void one_by_one() {
  DraftIds d = make(false);
  CHECK(scan(d, {5, 100000, kLo - 1, kLo, 100000, kHi - 1, kHi, kVocab - 1}) == 0);
  CHECK((d.ids == std::vector<uint32_t>{100000, uint32_t(kLo), uint32_t(kHi - 1)}));
  CHECK(scan(d, {5, 100000, kLo - 1, kLo, 100000, kHi - 1, kHi, kVocab - 1, 40000}) == 3 && d.ids.size() == 4);
  sound(d);
  DraftIds full = make(false, 64);  // a full set takes nothing more, and goes on
  scan(full, chinese(1, 2000));
  CHECK(full.ids.size() == 64 && full.scanned == 2000);
}

// The eighth token of a page brings the whole page, in a script outside the static rows only
static void whole_pages() {
  Text t;
  for (int k = 0; k < 7; ++k) t.push_back(25 * kPage + 11 * k);
  DraftIds d = make();
  scan(d, t);
  CHECK(d.ids.size() == 7);
  t.push_back(25 * kPage + 500);
  CHECK(scan(d, t) == 7 && d.ids.size() == size_t(kPage));
  sound(d);
  // the first and the last page are cut by the static rows
  Text e(8, kLo + 3), f(8, kHi - 3);
  DraftIds last = make();
  scan(last, e + f);
  CHECK(last.ids.size() == size_t(kPage + kHi % kPage));
  sound(last);
  // English and code: 5% outside, no page however long the text, though one page alone has more than 8 of them;
  // Chinese after it finds its room
  const Text en = text(2, 18000, 9 * kPage, 10 * kPage, 0.05);
  DraftIds c = make();
  scan(c, en);
  CHECK(c.hits[9] > DraftIds::kPageHits && c.ids.size() < 1000);
  scan(c, en + chinese(3, 1200));
  CHECK(std::count(c.got.begin(), c.got.end(), kPage) == 6);
  sound(c);
}

// Only the ids a page still misses count against the cap: seven pages fill 28,672 rows, with some of their ids seen
// before. One id of another page leaves no room for the seventh; its tokens still come in one by one.
static void capacity() {
  Text t;
  for (int p = 24; p < 33; ++p)
    for (int k = 0; k < 10; ++k) t.push_back(p * kPage + 7 * k);
  DraftIds d = make();
  scan(d, t);
  CHECK(d.ids.size() == size_t(kCap));
  sound(d);
  DraftIds other = make();
  scan(other, Text{200000} + t);
  CHECK(other.ids.size() == size_t(1 + 6 * kPage + 3 * 10));
  sound(other);
  DraftIds page = make(true, kPage);  // one id again and again: its page fits a cap of one page
  scan(page, Text(100, 100000));
  CHECK(page.ids.size() == size_t(kPage));
}

// A slot is used again: nothing of the text that is gone stays, or its pages would leave no room for the new text's
static void used_again() {
  const Text system = text(4, 600, 33000, 90000, 0.01), ko = system + korean(5, 1500), zh = system + chinese(6, 1500);
  DraftIds d = make();
  scan(d, ko);
  d.rewind(0);  // a new conversation
  CHECK(d.ids.empty() && d.scanned == 0);
  CHECK(scan(d, zh) == 0);
  as_new(d, zh);
  d.rewind(600);  // the same system prompt, another conversation (or an edited turn)
  scan(d, ko);
  as_new(d, ko);
  CHECK(scan(d, Text(zh.begin(), zh.begin() + 900)) == 0);  // a scan below the last one, without a rewind
  as_new(d, Text(zh.begin(), zh.begin() + 900));
  // the next turn of a conversation: the rows stay, only new ones are gathered
  const Text next = ko + chinese(7, 400);
  DraftIds turn = make();
  scan(turn, ko);
  const size_t had = turn.ids.size();
  turn.rewind(int(ko.size()));
  CHECK(turn.ids.size() == had && scan(turn, next) == had);
  as_new(turn, next);
}

// The set depends on the tokens alone, not on how many a scan takes
static void any_steps() {
  const Text t = text(8, 700, 33000, 90000, 0.05) + korean(9, 900) + chinese(10, 900);
  for (bool pages : {false, true}) {
    DraftIds d = make(pages);
    std::mt19937 rng(11);
    for (int p = 0; p < int(t.size());) {
      p = std::min(int(t.size()), p + 1 + int(rng() % 3));
      const size_t had = d.ids.size();
      CHECK(d.scan(t.data(), p) == had);
    }
    as_new(d, t);
  }
}

// Without pages (the Qwen 3.5 models) a rewind inside the conversation keeps the ids, as rows are added one by one
static void without_pages() {
  const Text a = chinese(12, 500), b = Text(a.begin(), a.begin() + 200) + korean(13, 300);
  DraftIds d = make(false);
  scan(d, a);
  const std::vector<uint32_t> had = d.ids;
  d.rewind(200);
  CHECK(d.ids == had && d.scanned == 200);
  CHECK(scan(d, b) == had.size() && std::equal(had.begin(), had.end(), d.ids.begin()));
  CHECK(d.scan(a.data(), 100) == d.ids.size() && d.scanned == 100);
  d.rewind(0);
  CHECK(d.ids.empty());
  sound(d);
}

int main() {
  one_by_one();
  whole_pages();
  capacity();
  used_again();
  any_steps();
  without_pages();
  std::printf("draft_ids_test: ok\n");
  return 0;
}
