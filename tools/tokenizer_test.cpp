// Tokenizer check, CPU only, no model folder: Flint's pre-tokenizer split (pretokenize_flint in
// src/tokenizer/tokenizer.cpp) against the pieces Hugging Face tokenizers 0.23.3 makes of the same texts with Flint's
// tokenizer.json (its added tokens split off first, then its pre_tokenizer). The test loads a tokenizer.json with
// Flint's pre_tokenizer, the 256 byte tokens and every run of adjacent pieces as a token, and ignore_merges: with the
// right split each piece is one token, and a piece cut in two or two pieces taken as one give other ids (HF gives one
// token per piece on the same tokenizer.json). load() must take the split only for exactly Flint's Sequence.
//   tokenizer_test   exit status 1 if any check fails
#include "tokenizer/tokenizer.h"

#include <nlohmann/json.hpp>

#include <unistd.h>

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <random>
#include <string>
#include <vector>

using nlohmann::json;

namespace {

int fails = 0, passes = 0;

void check(bool ok, const std::string& name, const std::string& detail = "") {
  printf("%s %s%s\n", ok ? "PASS" : "FAIL", name.c_str(), ok || detail.empty() ? "" : ("\n     " + detail).c_str());
  ok ? ++passes : ++fails;
}

struct Case {
  const char* what;
  const char* text;
  std::vector<std::string> pieces;  // as HF splits the text; an added token is a piece of its own
};

const Case kCases[] = {
    {"words, a contraction, punctuation", "Hello world, it's a test.",
     {"Hello", " world", ",", " it's", " a", " test", "."}},
    {"contractions in any case, after the letters (U+017F folds to s)",
     "it's IT'S It'S they'RE we've YOU'LL I'm she'd don't x'\u017F",
     {"it's", " IT'S", " It'S", " they'RE", " we've", " YOU'LL", " I'm", " she'd", " don't", " x'\u017F"}},
    {"no contraction: U+2019, a quote before letters, after spaces or digits",
     "IT\u2019S o'clock rock'n'roll 'tis ''s ABC's 123's",
     {"IT", "\u2019S", " o", "'clock", " rock", "'n", "'roll", " '", "tis", " ''", "s", " ABC's", " ", "123", "'s"}},
    {"digits in threes; a piece's trailing spaces stay whole", "a1b22c333d4444e55555f 1234567 x  123",
     {"a", "1", "b", "22", "c", "333", "d", "444", "4", "e", "555", "55", "f", " ", "123", "456", "7", " x", "  ",
      "123"}},
    {"numbers other than ASCII digits (No, Nd, Nl)", "\u00BD\u00BD\u00BD\u00BD \u0661\u0662\u0663\u0664 \u216B",
     {"\u00BD\u00BD\u00BD", "\u00BD", " ", "\u0661\u0662\u0663", "\u0664", " ", "\u216B"}},
    {"CJK and kana runs, split again by the word split",
     "\u6771\u4EAC\u30BF\u30EF\u30FC\u306F333\u30E1\u30FC\u30C8\u30EB\u3002\u30AB\u30BF\u30AB\u30CA\u30FB\u30C6"
     "\u30B9\u30C8 \u65E5\u672C\u8A9E\u306Etest \u4E2D\u6587English",
     {"\u6771\u4EAC\u30BF\u30EF\u30FC\u306F", "333", "\u30E1\u30FC\u30C8\u30EB", "\u3002", "\u30AB\u30BF\u30AB\u30CA",
      "\u30FB\u30C6\u30B9\u30C8", " ", "\u65E5\u672C\u8A9E\u306E", "test", " ", "\u4E2D\u6587", "English"}},
    {"the ends of the CJK and kana ranges", "\u9FA5\u9FA6\u3400 \u30A0\u309B\u3099\u30FF\u3040x",
     {"\u9FA5", "\u9FA6\u3400", " ", "\u30A0\u309B", "\u3099\u30FF", "\u3040", "x"}},
    {"emoji: a ZWJ is a piece of its own; a variation selector joins a symbol that starts a piece",
     "\U0001F468\u200D\U0001F469\u200D\U0001F467 \u2705\uFE0F ok\u2705\uFE0F \U0001F44D\U0001F3FD!",
     {"\U0001F468", "\u200D", "\U0001F469", "\u200D", "\U0001F467", " \u2705", "\uFE0F", " ok", "\u2705\uFE0F",
      " \U0001F44D\U0001F3FD!"}},
    {"accents, combining marks, title case, case changes",
     "caf\u00E9 cafe\u0301 \u0301abc \u01C5emal HTTPServer getHTTPResponse McDONALD's",
     {"caf\u00E9", " cafe\u0301", " \u0301abc", " \u01C5emal", " HTTPServer", " get", "HTTPResponse", " Mc",
      "DONALD's"}},
    {"whitespace other than spaces, control and format characters",
     "a\u3000\u3000b a\302\205b x\u00A0\u00A0y \034 \001\002abc a\u200Bb \u2028z",
     {"a", "\u3000", "\u3000b", " a", "\302\205b", " x", "\u00A0", "\u00A0y", " ", "\034", " ", "\001", "\002abc",
      " a", "\u200Bb", " ", "\u2028z"}},
    {"CR LF, tabs, spaces at the end", "line1\r\nline2\r\n\r\n  x\ttab\t\tend   ",
     {"line", "1", "\r\n", "line", "2", "\r\n\r\n", " ", " x", "\ttab", "\t", "\tend", "   "}},
    {"code", "def f(x):\n    return x**2  # comment\n\n\n\tpass\n",
     {"def", " f", "(x", "):\n", "   ", " return", " x", "**", "2", " ", " #", " comment", "\n\n\n", "\tpass", "\n"}},
    {"punctuation and symbol runs",
     "!!! ... ?!?! ---> (((a))) \"q\" #include <vector> \u00A9 50\u00B0C \u20AC100 a/b",
     {"!!!", " ...", " ?!?!", " --->", " (((", "a", ")))", " \"", "q", "\"", " #", "include", " <", "vector", ">",
      " \u00A9", " ", "50", "\u00B0C", " \u20AC", "100", " a", "/b"}},
    {"added tokens", "<think>\nhi\n</think>\n\n<tool_call>{\"a\": 1}</tool_call><|user|> x",
     {"<think>", "\n", "hi", "\n", "</think>", "\n\n", "<tool_call>", "{\"", "a", "\":", " ", "1", "}",
      "</tool_call>", "<|user|>", " x"}},
    {"only spaces", "   ",
     {"   "}},
    {"only newlines and a space", "\n \n",
     {"\n \n"}},
    {"a lone quote", "'",
     {"'"}},
};

const std::vector<std::string> kAdded = {"<think>", "</think>", "<tool_call>", "</tool_call>", "<|user|>"};

bool is_added(const std::string& p) { return std::find(kAdded.begin(), kAdded.end(), p) != kAdded.end(); }

// A token as tokenizer.json writes it: its bytes through GPT-2's byte-to-unicode mapping
std::string byte_level(const std::string& s) {
  static const std::vector<uint32_t> map = [] {
    std::vector<uint32_t> m(256);
    for (int b = 0, n = 0; b < 256; ++b) {
      const bool keep = (b >= '!' && b <= '~') || (b >= 0xA1 && b <= 0xAC) || (b >= 0xAE && b <= 0xFF);
      m[b] = keep ? uint32_t(b) : uint32_t(256 + n++);
    }
    return m;
  }();
  std::string out;
  for (unsigned char b : s) {
    const uint32_t c = map[b];  // < 0x800
    if (c < 0x80) out += char(c);
    else out += {char(0xC0 | (c >> 6)), char(0x80 | (c & 0x3F))};
  }
  return out;
}

json flint_pre_tokenizer() {
  auto split = [](const char* re) {
    return json{{"type", "Split"}, {"pattern", {{"Regex", re}}}, {"behavior", "Isolated"}, {"invert", false}};
  };
  const char* words =
      R"([^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?|)"
      R"([^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?|)"
      R"( ?[\p{P}\p{S}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+)";
  const char* cjk = "[\u4e00-\u9fa5\u3040-\u309f\u30a0-\u30ff]+";  // CJK ideographs, hiragana, katakana
  const json bytes = {
      {"type", "ByteLevel"}, {"add_prefix_space", false}, {"trim_offsets", true}, {"use_regex", false}};
  return {{"type", "Sequence"},
          {"pretokenizers", json::array({split(R"(\p{N}{1,3})"), split(cjk), split(words), bytes})}};
}

// `j` loaded as a tokenizer.json (from a temporary file)
void load(ni::Tokenizer& tok, const json& j) {
  const char* tmp = getenv("TMPDIR");
  std::string path = std::string(tmp && *tmp ? tmp : "/tmp") + "/kapitsa_tokenizer_test_XXXXXX";
  const int fd = mkstemp(path.data());
  if (fd < 0) {
    perror("mkstemp");
    exit(1);
  }
  close(fd);
  std::ofstream(path) << j.dump();
  tok.load(path);
  unlink(path.c_str());
}

std::string ids_str(const std::vector<int>& ids) {
  std::string s;
  for (int id : ids) s += (s.empty() ? "" : ",") + std::to_string(id);
  return s;
}

// Independent array-based reference: choose a pair, then replace all its
// nonoverlapping occurrences before consulting the ranks again.
std::vector<int> reference_bpe(std::string_view text, const json& vocab, const json& merges) {
  std::unordered_map<uint64_t, std::pair<int, int>> ranks;
  for (int rank = 0; rank < int(merges.size()); ++rank) {
    const std::string a = merges[rank][0], b = merges[rank][1];
    const int ai = vocab[a], bi = vocab[b], id = vocab[a + b];
    ranks[(uint64_t(uint32_t(ai)) << 32) | uint32_t(bi)] = {rank, id};
  }
  std::vector<int> ids;
  for (char c : text) ids.push_back(vocab[std::string(1, c)]);
  for (;;) {
    int best = INT32_MAX, left = -1, right = -1, merged = -1;
    for (size_t i = 1; i < ids.size(); ++i) {
      auto it = ranks.find((uint64_t(uint32_t(ids[i - 1])) << 32) | uint32_t(ids[i]));
      if (it != ranks.end() && it->second.first < best) {
        best = it->second.first;
        left = ids[i - 1]; right = ids[i]; merged = it->second.second;
      }
    }
    if (left < 0) return ids;
    std::vector<int> next;
    for (size_t i = 0; i < ids.size(); ++i) {
      if (i + 1 < ids.size() && ids[i] == left && ids[i + 1] == right) {
        next.push_back(merged);
        ++i;
      } else next.push_back(ids[i]);
    }
    ids.swap(next);
  }
}

void check_bpe_merges() {
  std::mt19937 rng(72519);
  json vocab = json::object(), merges = json::array();
  for (int b = 0; b < 256; ++b) vocab[byte_level(std::string(1, char(b)))] = b;
  std::vector<std::string> parts = {"a", "b", "c", "d"};
  for (int tries = 0; merges.size() < 240 && tries < 100000; ++tries) {
    std::string a = parts[rng() % parts.size()], b = parts[rng() % parts.size()];
    if (a.size() + b.size() > 12 || vocab.contains(a + b)) continue;
    vocab[a + b] = int(vocab.size());
    merges.push_back(json::array({a, b}));
    parts.push_back(a + b);
  }
  // Forward and reversed dependency ranks exercise newly created lower-ranked
  // edges, stale edges, overlapping pairs, and several equal-ranked occurrences.
  for (int order = 0; order < 3; ++order) {
    if (order == 1) std::reverse(merges.begin(), merges.end());
    if (order == 2)
      for (size_t i = merges.size(); i > 1; --i) std::swap(merges[i - 1], merges[rng() % i]);
    json j = {{"added_tokens", json::array()}, {"normalizer", nullptr}, {"pre_tokenizer", nullptr},
              {"model", {{"type", "BPE"}, {"vocab", vocab}, {"merges", merges}}}};
    ni::Tokenizer tok;
    load(tok, j);
    for (int n : {0, 1, 63, 64, 65, 127, 128, 256, 1024, 8192}) {
      for (int pattern = 0; pattern < 4; ++pattern) {
        std::string text;
        for (int i = 0; i < n; ++i)
          text += pattern == 0 ? 'a' : pattern == 1 ? "aab"[i % 3] : "abcd"[rng() % 4];
        auto want = reference_bpe(text, vocab, merges);
        const auto name = "BPE order " + std::to_string(order) + " size " + std::to_string(n) +
                          " pattern " + std::to_string(pattern);
        check(tok.encode(text) == want && tok.encode(text) == want, name);
      }
    }
  }
}

// The pre-tokenizer of two public 4-bit Qwen3.8-27B packs lost \p{M} from both letter classes
// (their tokenizer.json: `[^\r\n\p{L}\p{N}]?\p{L}+`, ` ?[^\s\p{L}\p{N}]+[\r\n]*`). Hugging Face tokenizers split Thai and
// Devanagari at every combining mark with it, and the original Qwen3.8-27B file does not (#443). Kapitsa gives a
// Sequence it does not know Qwen's own split, marks included, so loading the lmstudio file must give the original's ids.
// A vocabulary of the 256 bytes plus, for each piece Qwen's split makes, a chain of merges to the whole piece: one cut
// in the wrong place leaves two tokens.
void check_lmstudio_pretokenizer() {
  struct Text {
    const char* what;
    const char* text;
    std::vector<std::string> pieces;  // as Qwen/Qwen3.8-27B's tokenizer.json splits it
  };
  const Text texts[] = {
      {"Thai: vowel and tone marks stay in the word", "\u0E2A\u0E27\u0E31\u0E2A\u0E14\u0E35\u0E04\u0E23\u0E31\u0E1A \u0E20\u0E32\u0E29\u0E32\u0E44\u0E17\u0E22",
       {"\u0E2A\u0E27\u0E31\u0E2A\u0E14\u0E35\u0E04\u0E23\u0E31\u0E1A", " \u0E20\u0E32\u0E29\u0E32\u0E44\u0E17\u0E22"}},
      {"Devanagari: virama and vowel signs stay in the word", "\u0928\u092E\u0938\u094D\u0924\u0947 \u0926\u0941\u0928\u093F\u092F\u093E",
       {"\u0928\u092E\u0938\u094D\u0924\u0947", " \u0926\u0941\u0928\u093F\u092F\u093E"}},
      {"Latin: unchanged", "Hello world, it's 2026.", {"Hello", " world", ",", " it", "'s", " ", "2", "0", "2", "6", "."}},
  };
  const json lmstudio_pre = {
      {"type", "Sequence"},
      {"pretokenizers",
       json::array({{{"type", "Split"},
                     {"pattern", {{"Regex", R"((?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+)"}}},
                     {"behavior", "Isolated"},
                     {"invert", false}},
                    {{"type", "ByteLevel"}, {"add_prefix_space", false}, {"trim_offsets", true}, {"use_regex", false}}})}};
  json vocab = json::object(), merges = json::array();
  for (int b = 0; b < 256; ++b) vocab[byte_level(std::string(1, char(b)))] = b;
  // merge `parts` (strings of raw bytes) one after the other, from the left: (p0 p1), (p0p1 p2), ...
  auto chain = [&](const std::vector<std::string>& parts) {
    std::string head = parts[0];
    for (size_t i = 1; i < parts.size(); ++i) {
      const std::string left = byte_level(head), right = byte_level(parts[i]);
      head += parts[i];
      if (vocab.contains(byte_level(head))) continue;
      vocab[byte_level(head)] = int(vocab.size());
      merges.push_back(json::array({left, right}));
    }
  };
  auto characters = [](const std::string& s) {  // UTF-8 characters
    std::vector<std::string> out;
    for (size_t i = 0; i < s.size();) {
      const unsigned char c = s[i];
      const size_t n = c < 0x80 ? 1 : c < 0xE0 ? 2 : c < 0xF0 ? 3 : 4;
      out.push_back(s.substr(i, n));
      i += n;
    }
    return out;
  };
  for (const Text& t : texts)  // every character first (lower ranks), then each piece from its characters
    for (const std::string& piece : t.pieces)
      for (const std::string& ch : characters(piece)) {
        std::vector<std::string> bytes;
        for (char c : ch) bytes.push_back(std::string(1, c));
        chain(bytes);
      }
  for (const Text& t : texts)
    for (const std::string& piece : t.pieces) chain(characters(piece));
  json j = {{"added_tokens", json::array()}, {"normalizer", {{"type", "NFC"}}}, {"pre_tokenizer", lmstudio_pre},
            {"model", {{"type", "BPE"}, {"vocab", vocab}, {"merges", merges}}}};
  ni::Tokenizer tok;
  load(tok, j);
  for (const Text& t : texts) {
    std::vector<int> want;
    for (const std::string& piece : t.pieces) want.push_back(tok.find(byte_level(piece)));
    const std::vector<int> got = tok.encode(t.text);
    check(got == want, std::string("lmstudio's Qwen3.8-27B pre-tokenizer gives the original's ids: ") + t.what,
          "ids " + ids_str(got) + ", want " + ids_str(want));
  }
}

void check_o200k_pretokenizer() {
  const std::vector<Case> cases = {
      {"contractions mixed case and U+017F fold",
       "it's IT'S It'S they'RE we've YOU'LL I'm she'd don't x'\u017F it'\u017F",
       {"it's", " IT'S", " It'S", " they'RE", " we've", " YOU'LL", " I'm", " she'd", " don't", " x'\u017F",
        " it'\u017F"}},
      {"digits in threes and Unicode digits",
       "1 12 123 1234 1234567 a\u0661\u0662\u0663\u0664",
       {"1", " ", "12", " ", "123", " ", "123", "4", " ", "123", "456", "7", " a", "\u0661\u0662\u0663", "\u0664"}},
      {"non-contractions and punctuation slashes",
       "IT\u2019S 123's 'tis a/b foo///\n",
       {"IT", "\u2019S", " ", "123", "'s", " '", "tis", " a", "/b", " foo", "///\n"}},
  };
  json vocab = json::object();
  auto add = [&](const std::string& s) {
    const std::string t = byte_level(s);
    if (!vocab.contains(t)) vocab[t] = int(vocab.size());
  };
  for (int b = 0; b < 256; ++b) add(std::string(1, char(b)));
  add("it");
  for (const Case& c : cases)
    for (size_t i = 0; i < c.pieces.size(); ++i) {
      std::string run;
      for (size_t k = i; k < c.pieces.size(); ++k) add(run += c.pieces[k]);
    }
  auto make_pt = [](const std::string& re) {
    return json{
        {"type", "Sequence"},
        {"pretokenizers",
         json::array({{{"type", "Split"}, {"pattern", {{"Regex", re}}}, {"behavior", "Isolated"}, {"invert", false}},
                      {{"type", "ByteLevel"},
                       {"add_prefix_space", false},
                       {"trim_offsets", true},
                       {"use_regex", false}}})}};
  };
  const std::string kO200kExact =
      "[^\\r\\n\\p{L}\\p{N}]?[\\p{Lu}\\p{Lt}\\p{Lm}\\p{Lo}\\p{M}]*[\\p{Ll}\\p{Lm}\\p{Lo}\\p{M}]+"
      "(?i:'s|'t|'re|'ve|'m|'ll|'d)?|"
      "[^\\r\\n\\p{L}\\p{N}]?[\\p{Lu}\\p{Lt}\\p{Lm}\\p{Lo}\\p{M}]+[\\p{Ll}\\p{Lm}\\p{Lo}\\p{M}]*"
      "(?i:'s|'t|'re|'ve|'m|'ll|'d)?|"
      "\\p{N}{1,3}| ?[^\\s\\p{L}\\p{N}]+[\\r\\n/]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+";
  const std::string kTekkenExact =
      "[^\\r\\n\\p{L}\\p{N}]?[\\p{Lu}\\p{Lt}\\p{Lm}\\p{Lo}\\p{M}]*[\\p{Ll}\\p{Lm}\\p{Lo}\\p{M}]+|"
      "[^\\r\\n\\p{L}\\p{N}]?[\\p{Lu}\\p{Lt}\\p{Lm}\\p{Lo}\\p{M}]+[\\p{Ll}\\p{Lm}\\p{Lo}\\p{M}]*|"
      "\\p{N}| ?[^\\s\\p{L}\\p{N}]+[\\r\\n/]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+";

  {
    json j = {{"added_tokens", json::array()},
              {"normalizer", nullptr},
              {"pre_tokenizer", make_pt(kO200kExact)},
              {"model", {{"type", "BPE"}, {"vocab", vocab}, {"merges", json::array()}, {"ignore_merges", true}}}};
    ni::Tokenizer tok;
    load(tok, j);
    for (const Case& c : cases) {
      std::vector<int> want;
      for (const std::string& p : c.pieces) want.push_back(tok.find(byte_level(p)));
      const std::vector<int> got = tok.encode(c.text);
      check(got == want, std::string("exact O200k split: ") + c.what, "ids " + ids_str(got) + ", want " + ids_str(want));
    }
  }

  // Regexes carrying the distinguishing substrings without matching kO200k exactly must keep default split (single digits).
  for (const auto& [label, bad_re] : std::vector<std::pair<std::string, std::string>>{
           {"truncated O200k missing tail alternatives",
            "[\\p{Lu}\\p{Lt}\\p{Lm}\\p{Lo}\\p{M}][\\p{Ll}\\p{Lm}\\p{Lo}\\p{M}](?i:'s|'t|'re|'ve|'m|'ll|'d)|\\p{N}{1,3}"},
           {"O200k with extra alternative", kO200kExact + "|extra"}}) {
    json bj = {{"added_tokens", json::array()},
               {"normalizer", nullptr},
               {"pre_tokenizer", make_pt(bad_re)},
               {"model", {{"type", "BPE"}, {"vocab", vocab}, {"merges", json::array()}, {"ignore_merges", true}}}};
    ni::Tokenizer btok;
    load(btok, bj);
    const std::vector<int> bgot = btok.encode("1234");
    const std::vector<int> bwant = {btok.find(byte_level("1")), btok.find(byte_level("2")),
                                    btok.find(byte_level("3")), btok.find(byte_level("4"))};
    check(bgot == bwant, label + " does not select O200k", "ids " + ids_str(bgot));
  }

  // Tekken split remains distinct (no contractions, digits 1-by-1)
  json tj = {{"added_tokens", json::array()},
             {"normalizer", nullptr},
             {"pre_tokenizer", make_pt(kTekkenExact)},
             {"model", {{"type", "BPE"}, {"vocab", vocab}, {"merges", json::array()}, {"ignore_merges", true}}}};
  ni::Tokenizer ttok;
  load(ttok, tj);
  const std::vector<int> tgot = ttok.encode("it's 1234");
  const std::vector<int> twant = {ttok.find(byte_level("it")), ttok.find(byte_level("'s")), ttok.find(byte_level(" ")),
                                  ttok.find(byte_level("1")),  ttok.find(byte_level("2")),  ttok.find(byte_level("3")),
                                  ttok.find(byte_level("4"))};
  check(tgot == twant, "Tekken split keeps single digits and separates contractions", "ids " + ids_str(tgot));

  // Nano groups digits from the right. Include longer spans in the vocabulary
  // so a wrong boundary cannot pass by falling back to individual bytes.
  const std::string nano =
      "[^\\r\\n\\p{L}\\p{N}]?[\\p{Lu}\\p{Lt}\\p{Lm}\\p{Lo}\\p{M}]*[\\p{Ll}\\p{Lm}\\p{Lo}\\p{M}]+|"
      "[^\\r\\n\\p{L}\\p{N}]?[\\p{Lu}\\p{Lt}\\p{Lm}\\p{Lo}\\p{M}]+[\\p{Ll}\\p{Lm}\\p{Lo}\\p{M}]*|"
      "\\p{N}{1,3}(?=(?:\\p{N}{3})*(?!\\p{N}))|\\p{N}{1,2}| ?[^\\s\\p{L}\\p{N}]+[\\r\\n/]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+";
  for (const auto* piece : {"234", "345", "234567", "567", "12345", "123456", "4567", "00", "000", "0000123",
                            "\u0661", "\u0662\u0663\u0664", "\u0661\u0662\u0663\u0664"}) add(piece);
  tj["model"]["vocab"] = vocab;
  tj["pre_tokenizer"] = make_pt(nano);
  ni::Tokenizer mtok;
  load(mtok, tj);
  auto digits = [&](const std::string& text, std::vector<std::string> pieces) {
    std::vector<int> want;
    for (const auto& piece : pieces) want.push_back(mtok.find(byte_level(piece)));
    auto got = mtok.encode(text);
    check(got == want, "Nano digit split " + text, "ids " + ids_str(got) + ", want " + ids_str(want));
  };
  digits("1", {"1"});
  digits("12", {"12"});
  digits("123", {"123"});
  digits("0000123", {"0", "000", "123"});
  digits("1234", {"1", "234"});
  digits("12345", {"12", "345"});
  digits("123456", {"123", "456"});
  digits("1234567", {"1", "234", "567"});
  digits("\u0661\u0662\u0663\u0664", {"\u0661", "\u0662\u0663\u0664"});
  digits("1234.12345", {"1", "234", ".", "12", "345"});

  // A single changed bound must not activate Nano's right-grouping rule.
  std::string near = nano;
  near.replace(near.find("{1,2}"), 5, "{1,3}");
  tj["pre_tokenizer"] = make_pt(near);
  ni::Tokenizer other;
  load(other, tj);
  const auto got = other.encode("1234");
  const std::vector<int> want = {other.find(byte_level("1")), other.find(byte_level("2")),
                                 other.find(byte_level("3")), other.find(byte_level("4"))};
  check(got == want, "near-match regex does not select Nano", "ids " + ids_str(got));
}

}  // namespace

int main() {
  // the vocabulary: the 256 bytes, then every run of adjacent pieces (between added tokens) of every case
  json vocab = json::object();
  auto add = [&](const std::string& s) {
    const std::string t = byte_level(s);
    if (!vocab.contains(t)) vocab[t] = int(vocab.size());
  };
  for (int b = 0; b < 256; ++b) add(std::string(1, char(b)));
  for (const Case& c : kCases)
    for (size_t i = 0; i < c.pieces.size(); ++i) {
      std::string run;
      for (size_t k = i; k < c.pieces.size() && !is_added(c.pieces[k]); ++k) add(run += c.pieces[k]);
    }
  json added = json::array();
  for (const auto& a : kAdded)
    added.push_back({{"id", int(vocab.size() + added.size())}, {"content", a}, {"special", false}});
  json j = {{"added_tokens", added}, {"normalizer", nullptr}, {"pre_tokenizer", flint_pre_tokenizer()},
            {"model", {{"type", "BPE"}, {"vocab", vocab}, {"merges", json::array()}, {"ignore_merges", true}}}};
  ni::Tokenizer tok;
  load(tok, j);
  auto want = [&](const Case& c) {
    std::vector<int> ids;
    for (const auto& p : c.pieces) ids.push_back(tok.find(is_added(p) ? p : byte_level(p)));
    return ids;
  };
  for (const Case& c : kCases) {
    const std::vector<int> got = tok.encode(c.text), w = want(c);
    check(got == w, std::string("Flint split: ") + c.what, "ids " + ids_str(got) + ", want " + ids_str(w));
  }

  // one step different (ByteLevel with its regex): not Flint's split, the default one (digits one by one)
  j["pre_tokenizer"]["pretokenizers"][3]["use_regex"] = true;
  ni::Tokenizer other;
  load(other, j);
  const Case& digits = kCases[3];  // digits in threes
  check(other.encode(digits.text) != want(digits), "a Sequence other than Flint's keeps the default split");

  check_bpe_merges();
  check_lmstudio_pretokenizer();
  check_o200k_pretokenizer();

  // Duplicate merge line (later rank wins, matching HF tokenizers), string-form merges ("a b"),
  // and non-byte codepoints in vocab (mapped to '?' in id_to_bytes_).
  {
    json dv = json::object();
    dv["a"] = 0;
    dv["b"] = 1;
    dv["c"] = 2;
    dv["ab"] = 3;
    dv["bc"] = 4;
    dv["a\xe2\x98\x83z"] = 5;  // U+2603 SNOWMAN is outside the 256 GPT-2 byte-unicode codepoints [0, 323]
    // "a b" appears at rank 0 and again at rank 2 (after ["b", "c"] at rank 1): last wins -> "bc" (4) merges before "ab"
    json dj = {{"added_tokens", json::array()},
               {"normalizer", nullptr},
               {"pre_tokenizer", nullptr},
               {"model",
                {{"type", "BPE"},
                 {"vocab", dv},
                 {"merges", json::array({"a b", json::array({"b", "c"}), "a b"})}}}};
    ni::Tokenizer dtok;
    load(dtok, dj);
    const std::vector<int> got = dtok.encode("abc");
    const std::vector<int> want_ids = {0, 4};  // "a" (0) + "bc" (4), not "ab" (3) + "c" (2)
    check(got == want_ids, "duplicate merge line keeps the later rank (HF order) and string-form merges parse",
          "ids " + ids_str(got));
    check(dtok.token_bytes(5) == "a?z", "non-byte codepoint in vocab maps to '?' in token_bytes", dtok.token_bytes(5));
  }

  // added_tokens whose content does not start with '<' or '[' (e.g. "@@TOOL@@") are matched whole and set split_index,
  // and an empty content entry in added_tokens is skipped without looping forever.
  {
    json av = json::object();
    av["a"] = 0;
    av["b"] = 1;
    json aj = {{"added_tokens", json::array({{{"id", 2}, {"content", "@@TOOL@@"}, {"special", true}},
                                             {{"id", 3}, {"content", "<|im_end|>"}, {"special", true}},
                                             {{"id", 4}, {"content", ""}, {"special", true}}})},
               {"normalizer", nullptr},
               {"pre_tokenizer", nullptr},
               {"model", {{"type", "BPE"}, {"vocab", av}, {"merges", json::array()}}}};
    ni::Tokenizer atok;
    load(atok, aj);
    int split_idx = -1;
    const std::vector<int> got = atok.encode("ab@@TOOL@@a<|im_end|>", 2, &split_idx);
    const std::vector<int> want_ids = {0, 1, 2, 0, 3};
    check(got == want_ids && split_idx == 2,
          "added_tokens not starting with '<' or '[' are recognized whole, set split_index, and skip empty content",
          "ids " + ids_str(got) + ", split_index " + std::to_string(split_idx));
  }

  printf("%d passed, %d failed\n", passes, fails);
  return fails ? 1 : 0;
}
