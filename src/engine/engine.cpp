#include "engine/history_gate.h"
#include "model/sampler.h"
#include "engine/engine.h"
#include "engine/slot_policy.h"
#include "engine/device_profile.h"
#include "engine/output_parser.h"
#include "engine/stop_filter.h"
#include "engine/reasoning_memory.h"
#include "engine/think_control.h"
#include "engine/tool_args.h"
#include "model/flint_kv.h"
#include "model/hy4_flash.h"
#include "model/inkling2.h"
#include "model/kv_grow.h"
#include "model/qwen4_config.h"
#include "model/token_suppression.h"
#include "splash/runtime.h"
#include "util/json_file.h"
#include "util/log.h"

#include <minja/chat-template.hpp>
#include <minja/minja.hpp>

#include <sys/stat.h>
#include <sys/sysctl.h>

#include <algorithm>
#include <cctype>
#include <chrono>
#include <climits>
#include <cstring>
#include <deque>
#include <map>
#include <mutex>
#include <regex>
#include <fstream>
#include <random>
#include <sstream>
#include <stdexcept>
#include <thread>
#include <tuple>
#include <typeinfo>
#include <vector>

namespace ni {

static std::string read_file(const std::string& p) {
  std::ifstream f(p);
  if (!f) return "";
  std::stringstream ss;
  ss << f.rdbuf();
  return ss.str();
}

// A message's role, or "" (a field of another type included)
static std::string role_of(const ojson& m) {
  if (!m.is_object()) return "";
  auto it = m.find("role");
  return it != m.end() && it->is_string() ? it->get<std::string>() : "";
}

// Whether the conversation ends with a user query, by the Qwen3.5+ template's own test: a user message
// whose trimmed text is not wrapped in <tool_response> ... </tool_response>. Tool results (role "tool",
// rendered inside a user turn, or such a wrapped user message) are not queries. System messages after it
// (an agent's context, rendered as system turns in place) do not change that.
static bool ends_with_query(const ojson& messages) {
  if (!messages.is_array() || messages.empty()) return false;
  size_t last = messages.size() - 1;
  while (last > 0 && role_of(messages[last]) == "system") --last;
  const ojson& m = messages[last];
  if (role_of(m) != "user") return false;
  std::string text;
  if (m.contains("content") && m["content"].is_string()) {
    text = m["content"].get<std::string>();
  } else if (m.contains("content") && m["content"].is_array()) {
    for (auto& part : m["content"]) {
      if (!part.is_object() || !part.contains("text") || !part["text"].is_string()) return true;  // image, video
      text += part["text"].get<std::string>();
    }
  }
  const size_t a = text.find_first_not_of(" \n\r\t"), b = text.find_last_not_of(" \n\r\t");
  if (a == std::string::npos) return true;
  static const std::string open = "<tool_response>", close = "</tool_response>";
  const bool wrapped = b + 1 - a >= open.size() + close.size() && text.compare(a, open.size(), open) == 0 &&
                       text.compare(b + 1 - close.size(), close.size(), close) == 0;
  return !wrapped;
}

// The checkpoint a turn boundary overwrites (Engine::chat, Engine::draft): an invalid one, else one saved at a tool
// response, else the oldest; with NI_QUERY_CKPT=0 the oldest of all, as before query checkpoints were kept
static bool keep_query_ckpts() {
  static const bool on = [] {
    const char* v = getenv("NI_QUERY_CKPT");
    return !(v && v[0] == '0' && v[1] == 0);
  }();
  return on;
}

// Prompt lookup (n-gram drafts): the tokens that followed the latest earlier occurrence of the last n tokens of
// tokens[0, P] (n from `nmax` down to `nmin`), up to `k` of them, into out (empty: no match). The search looks back
// at most `window` positions.
static void ngram_drafts(const int* tok, int P, int k, std::vector<int>& out, int nmax = 4, int nmin = 2,
                         int window = 16384) {
  out.clear();
  for (int n = nmax; n >= nmin; --n) {
    if (P + 1 < n + 1) continue;
    const int* key = tok + P + 1 - n;  // the last n tokens, ending at P
    const int lo = std::max(0, P + 1 - window);
    for (int i = P - n; i >= lo; --i) {  // an earlier occurrence starting at i (ending before P)
      if (tok[i] != key[0] || !std::equal(key, key + n, tok + i)) continue;
      const int from = i + n;            // what followed it
      for (int j = 0; j < k && from + j <= P; ++j) out.push_back(tok[from + j]);
      if (!out.empty()) return;
    }
  }
}

// Dory's speculative drafts (per-loop KV): NI_DORY_SPEC = both (the default: prompt lookup, else self-speculation),
// ngram (prompt lookup only) or self
// Streamed Qwen4Exp experts (src/model/expert_store.h): the store's work since the last call,
// for a request's log line ("" when the model streams nothing); `tokens` > 0 adds the bytes read per token
static std::string store_note(Model* m, const char* what, int tokens) {
  auto* q4 = dynamic_cast<Qwen4Exp*>(m);
  q20::ExpertStore* st = q4 ? q4->expert_store() : nullptr;
  if (!st || st->complete()) return "";
  const q20::StoreStats s = st->stats();
  st->reset_stats();
  const double n = std::max<double>(1, double(s.lookups));
  char b[320];
  snprintf(b, sizeof b, "%s: %llu experts looked up in %llu turns, %.1f%% in memory, %.1f%% read ahead and waited for, "
           "%.1f%% read at the turn, %.2f GB read", what, (unsigned long long)s.lookups,
           (unsigned long long)s.handshakes, 100.0 * double(s.hits) / n, 100.0 * double(s.late) / n,
           100.0 * double(s.misses) / n, double(s.bytes) / 1e9);
  std::string out = b;
  if (tokens > 0) {
    snprintf(b, sizeof b, " (%.1f MB a token)", double(s.bytes) / 1e6 / tokens);
    out += b;
  }
  return out;
}

static std::string dory_spec_kind() {
  static const std::string k = [] {
    const char* v = getenv("NI_DORY_SPEC");
    const std::string s = v && *v ? v : "both";
    return s == "ngram" || s == "self" ? s : std::string("both");
  }();
  return k;
}

// ---- the GPU turn ----

void TurnLock::lock() {
  std::unique_lock<std::mutex> lk(m_);
  const uint64_t t = next_++;
  if (t != serving_) {
    waiting_.fetch_add(1, std::memory_order_relaxed);
    cv_.wait(lk, [&] { return serving_ == t; });
    waiting_.fetch_sub(1, std::memory_order_relaxed);
  }
  since_.store(now_ms(), std::memory_order_relaxed);
}

double TurnLock::held_ms() const { return now_ms() - since_.load(std::memory_order_relaxed); }

void TurnLock::unlock() {
  {
    std::lock_guard<std::mutex> lk(m_);
    ++serving_;
  }
  cv_.notify_all();
}

bool TurnLock::try_lock() {
  std::lock_guard<std::mutex> lk(m_);
  if (next_ != serving_) return false;  // held, or waited for
  ++next_;
  since_.store(now_ms(), std::memory_order_relaxed);
  return true;
}

uint64_t TurnLock::events() const {
  std::lock_guard<std::mutex> lk(m_);
  return events_;
}

void TurnLock::notify() {
  {
    std::lock_guard<std::mutex> lk(m_);
    ++events_;
  }
  ev_cv_.notify_all();
}

bool TurnLock::wait_event(uint64_t seen, const std::function<bool()>& stop) {
  unlock();
  bool ev = false;
  {
    std::unique_lock<std::mutex> lk(m_);
    auto changed = [&] { return events_ != seen; };
    if (!stop) {
      ev_cv_.wait(lk, changed);
      ev = true;
    } else {
      while (!(ev = ev_cv_.wait_for(lk, std::chrono::seconds(1), changed))) {
        lk.unlock();
        const bool s = stop();
        lk.lock();
        if (s) break;
      }
    }
  }
  lock();
  return ev;
}

bool Engine::contended(bool quantum_too) const {
  static const bool test = [] {
    const char* v = getenv("NI_PARK_TEST");
    return v && atoi(v) > 0;
  }();
  static const double quantum = [] {
    const char* v = getenv("NI_TURN_MS");
    return v && *v ? std::max(0.0, atof(v)) : 30.0;
  }();
  return test || (turn_.waiting() > 0 && (!quantum_too || turn_.held_ms() >= quantum));
}

void Engine::yield_turn(ChatResult& res) {
  ++res.yields;
  turn_.unlock();
  turn_.lock();
  check_healthy();
}

void Engine::check_healthy() const {
  if (failed_) throw FatalError("engine is unusable after a Metal pipeline failure; destroy all handles and load again");
}

void Engine::abandon_batch() {
  // Never commit staged rows on this path. Every job still belongs to a waiting
  // request; wake it before its stack can disappear.
  std::lock_guard<std::mutex> lk(bmu_);
  for (BatchJob* j : batch_) j->state = BatchJob::State::returned;
  batch_.clear();
  batch_runner_ = false;
  bcv_.notify_all();
}

void Engine::fail_generation() noexcept {
  if (failed_) return;
  failed_ = true;
  abandon_batch();
  turn_.notify();
  // Encoders have discarded their uncommitted tails. Resolve host-fed waits in
  // already submitted work, then drain it before another request can take the
  // turn or any model buffers can be destroyed. No outputs/state are reusable.
  model_->ane_abort("pipeline error");
  if (mask_event_) Gpu::signal_event_cpu(mask_event_, mask_value_);
  Gpu::get().drain();
}

// Whether a chat template renders an assistant turn's reasoning with a newline of its own before </think> (Nemotron
// Nano 4B's: "<think>\n" + reasoning + "\n</think>\n"): the model's own newline there then belongs to the markup, not
// the reasoning, for the turn to render as it was generated (and the next request to reuse the cache through it)
static bool newline_before_think_close(const minja::chat_template& tmpl) {
  static const std::string needle = "\x01kapitsa-reasoning\x01";
  try {
    minja::chat_template_inputs in;
    in.messages = ojson::array({{{"role", "user"}, {"content", "u"}},
                                {{"role", "assistant"}, {"content", "c"}, {"reasoning_content", needle}}});
    in.add_generation_prompt = false;
    in.extra_context = {{"truncate_history_thinking", false}};
    minja::chat_template_options opt;
    const std::string out = tmpl.apply(in, opt);
    const size_t at = out.find(needle);
    return at != std::string::npos && out.compare(at + needle.size(), 9, "\n</think>") == 0;
  } catch (...) {
    return false;
  }
}

std::string validate_token_suppression(const std::string& model_dir, const std::string& suppress_tokens) {
  std::string path = suppress_tokens;
  if (path.empty()) {
    const char* env_path = getenv("NI_SUPPRESS_TOKENS");
    if (env_path && *env_path) path = env_path;
  }
  if (path.empty()) return "";
  try {
    if (Hy4Flash::is_model(model_dir) || Dory::is_model(model_dir) ||
        NemotronH::is_model(model_dir) || Flint::is_model(model_dir) || Clover::is_model(model_dir))
      return "token suppression: --suppress-tokens currently supports the Qwen35, Qwen4Exp and Inkling2 backends only";
    const std::string content = read_token_suppression_file(path);
    int vocab_size = 0;
    std::vector<int> protected_ids;
    std::string default_end = "<|im_end|>";
    if (Inkling2::is_model(model_dir)) {
      const Ink2Config cfg = Inkling2::read_config(model_dir);
      vocab_size = cfg.vocab;
      protected_ids = cfg.eos;
      default_end = "<|content_model_end_sampling|>";
    } else {
      const Qwen35Config cfg = Qwen35::read_config(model_dir);
      vocab_size = cfg.vocab;
      protected_ids = cfg.eos;
    }
    Tokenizer tok;
    tok.load(model_dir + "/tokenizer.json");
    {
      auto tc = nlohmann::json::parse(read_file(model_dir + "/tokenizer_config.json"), nullptr, false);
      std::string end = default_end;
      if (!tc.is_discarded() && tc.contains("eos_token")) {
        const auto& e = tc["eos_token"];
        if (e.is_string()) end = e.get<std::string>();
        else if (e.is_object()) end = e.value("content", end);
      }
      const int id = tok.find(end);
      if (id >= 0 && std::find(protected_ids.begin(), protected_ids.end(), id) == protected_ids.end())
        protected_ids.push_back(id);
    }
    for (int t = 0; t < tok.vocab_size(); ++t)
      if (tok.is_special(t)) protected_ids.push_back(t);
    (void)token_suppression_mask(content, vocab_size, protected_ids);
    return "";
  } catch (const std::exception& e) {
    return e.what();
  }
}

static bool prefix_checkpoint_enabled() {
  const char* v = getenv("NI_PREFIX_CKPT");
  return !v || strcmp(v, "0");
}

Engine::Engine(const EngineOptions& o) : opts_(o) {
  std::string suppression_path = opts_.suppress_tokens;
  if (suppression_path.empty()) {
    const char* env_path = getenv("NI_SUPPRESS_TOKENS");
    if (env_path && *env_path) suppression_path = env_path;
  }
  const bool suppress = !suppression_path.empty();
  if (suppress && opts_.splash_model)
    throw std::runtime_error("token suppression: Splash does not implement --suppress-tokens");
  if (opts_.splash_model) {  // Splash runs the model: nothing below (plans, weights, slots) applies
    init_splash();
    return;
  }
  // thrown, not fatal(): ModelManager::switch_to and reload (src/server/model_manager.h) build an Engine to switch to
  // and catch a std::exception so that a refused switch leaves the server serving, with the old model back (shown as
  // the switch's error); the callers that start a server let it out, so `kapitsa serve` exits on it as it did on the
  // message before. The same text, thrown, is what model_plan does for the folders it refuses.
  if (const std::string why = unsupported_model(opts_.model_dir); !why.empty()) throw std::runtime_error(why);
  if (opts_.model_id.empty()) {
    std::string d = opts_.model_dir;
    while (!d.empty() && d.back() == '/') d.pop_back();
    opts_.model_id = d.substr(d.find_last_of('/') + 1);
  }
  // Memory: fail before reading any weights when the model, its buffers and the slots' state with a minimal
  // KV cache cannot fit the budget; the KV caches then grow as conversations fill (Qwen35::reserve).
  budget_ = opts_.mem_budget_gb > 0 ? size_t(opts_.mem_budget_gb * 1e9) : default_mem_budget();
  // the context, slots, drafter and prefill chunk (start_plan: `kapitsa doctor` plans the same)
  const StartPlan sp = start_plan(opts_.model_dir, opts_, budget_);
  opts_.context = sp.context;
  if (opts_.slots <= 0) {
    opts_.slots = sp.slots;
    logi("slots: %d (%s; --slots sets how many requests run at once)", opts_.slots,
         opts_.slots == kAutoSlots ? "the default where memory allows"
                                   : "as many as this budget holds with one full conversation, the same drafter and prefill chunk");
  }
  // Hy4-flash runs one request at a time: its streamed experts' store and its passes are single-stream
  if (opts_.slots > 1 && Hy4Flash::is_model(opts_.model_dir))
    throw std::runtime_error("Hy4-flash runs one request at a time: --slots " + std::to_string(opts_.slots) +
                             " is not supported (leave --slots out, or give 1)");
  // DFlash2 block drafter (src/model/dflash2.h), default "auto": a drafter matching the model
  // (DFlash2::find: next to it or in ~/.cache/nace-infer-models/drafters) replaces MTP; without one MTP stays.
  // --dflash none / NI_DFLASH=0 keeps MTP, --dflash <dir> names the drafter, --spec 0 turns both off. Found before
  // the model loads, so its memory counts in the fit check; auto leaves it out where it would cost context.
  const LoadPlan& lp = sp.load;
  if (!lp.dflash_left_out.empty())
    logi("DFlash2: %s left out: its %.2f GB would keep a %d-token conversation from fitting the %.1f GB budget",
         lp.dflash_left_out.c_str(), lp.dflash_found_bytes / 1e9, opts_.context, budget_ / 1e9);
  {
    const int slots = std::max(1, opts_.slots);
    if (opts_.prefill_chunk <= 0) {
      opts_.prefill_chunk = sp.prefill_chunk;
      narrow_chunk_ = lp.prefill_narrow;
      const int base = opts_.prefill_chunk > 2048 && opts_.prefill_chunk <= prefill_chunk_room(2048)
                           ? 2048  // only its tail room: the 2048-row chunk still fits
                           : opts_.prefill_chunk;
      if (base < 2048)
        logi("memory: %d-row prefill chunks (2048 would leave less than one %d-token conversation in the %.1f GB budget)",
             base, opts_.context, budget_ / 1e9);
      else if (base > 2048)  // the single-slot 35B's wide chunk (auto_prefill_chunk): chosen for speed, memory permitting
        logi("prefill: %d-row chunks (fewer expert-weight reads; the memory plan fits them)%s", base,
             narrow_chunk_ ? ", for a prefill of at least two of them" : "");
    }
    const StartNeed need =
        start_need(opts_.model_dir, lp, opts_.prefill_chunk, opts_.context, slots,
                   budget_ ? budget_ : default_mem_budget());  // the budget its group-world charge is planned at
    const size_t rws = Gpu::get().recommended_working_set();
    if (need.weights > budget_)  // nothing but a smaller variant helps: say so before the itemized message
      fatal("%s does not fit this Mac: its weights alone (%.1f GB, %s) exceed the GPU memory Kapitsa may use here "
            "(%.1f GB of Metal's %.1f GB working set). Use a quantized variant of the model (`kapitsa list` shows each "
            "model's variants; 8-bit and 6-bit weights are about 1/2 and 2/5 of bf16) or a Mac with more memory.",
            opts_.model_dir.c_str(), need.weights / 1e9, need.formats.c_str(), budget_ / 1e9, rws / 1e9);
    if (need.bytes > budget_)
      fatal("insufficient memory: %s needs %.1f GB of GPU memory with %s; this Mac's budget is %.1f GB (Metal's "
            "recommended working set %.1f GB). Fewer --slots, --prefill-chunk 1024, no drafter, a smaller model or "
            "--mem-budget can help.",
            opts_.model_dir.c_str(), need.bytes / 1e9, need.parts.c_str(), budget_ / 1e9, rws / 1e9);
  }
  // the publisher's sampling settings (generation_config.json; Nemotron 3.5 and Dory: temperature 1.0, top-p 0.95, no
  // top-k). A request that leaves top_k out gets omitted_top_k() (sampler.h): the publisher's within 1..64, else 32, as
  // before kapitsa#1286, so those defaults keep their speculative loops; a request that asks for top_k 0 gets every token.
  auto publisher_sampling = [&] {
    auto gc = nlohmann::json::parse(read_file(opts_.model_dir + "/generation_config.json"), nullptr, false);
    if (!gc.is_discarded() && gc.is_object()) {
      if (gc.contains("temperature") && gc["temperature"].is_number()) defaults_.temperature = gc["temperature"];
      if (gc.contains("top_p") && gc["top_p"].is_number()) defaults_.top_p = gc["top_p"];
      defaults_.top_k = omitted_top_k(gc.contains("top_k") && gc["top_k"].is_number() ? gc["top_k"].get<int>() : 0);
    }
  };
  if (Hy4Flash::is_model(opts_.model_dir)) {
    auto m = std::make_unique<Hy4Flash>(opts_.model_dir, opts_.prefill_chunk, budget_);
    q35_ = m.get();
    hy4_ = m.get();
    model_ = std::move(m);
  } else if (Qwen4Exp::is_model(opts_.model_dir)) {
    // The store gets the model budget after conversation state and KV. Pass the chosen placement
    // through to the loader before it allocates any weights.
    const MemPlan mp = model_plan(opts_.model_dir, opts_.prefill_chunk, budget_, opts_.context, opts_.slots);
    auto m = std::make_unique<Qwen4Exp>(opts_.model_dir, opts_.prefill_chunk,
                                        flash_next_model_budget(mp, opts_.slots, opts_.context, budget_), nullptr,
                                        opts_.context, opts_.slots, mp.affine.slot && mp.streamed);
    q35_ = m.get();
    model_ = std::move(m);
  } else if (Dory::is_model(opts_.model_dir)) {
    LoopKv kv = LoopKv::last_loop;
    if (!opts_.loop_kv.empty() && !parse_loop_kv(opts_.loop_kv, &kv))
      fatal("--loop-kv: last-loop or per-loop, not \"%s\"", opts_.loop_kv.c_str());
    if (opts_.loops < 0 || opts_.loops > Dory::kMaxLoops) fatal("--loops: 1 to %d", Dory::kMaxLoops);
    auto m = std::make_unique<Dory>(opts_.model_dir, opts_.prefill_chunk, opts_.loops, kv);
    dory_ = m.get();
    model_ = std::move(m);
    publisher_sampling();
  } else if (NemotronH::is_model(opts_.model_dir)) {
    auto m = std::make_unique<NemotronH>(opts_.model_dir, opts_.prefill_chunk);
    nh_ = m.get();
    model_ = std::move(m);
    publisher_sampling();
  } else if (Flint::is_model(opts_.model_dir)) {
    auto m = std::make_unique<Flint>(opts_.model_dir, opts_.prefill_chunk);
    flint_ = m.get();
    model_ = std::move(m);
    publisher_sampling();
  } else if (Clover::is_model(opts_.model_dir)) {
    auto m = std::make_unique<Clover>(opts_.model_dir, opts_.prefill_chunk);
    q35_ = clover_ = m.get();
    model_ = std::move(m);
    // its generation_config.json decodes greedily (do_sample false; its temperature 1.0 is then not used)
    auto gc = nlohmann::json::parse(read_file(opts_.model_dir + "/generation_config.json"), nullptr, false);
    const bool sample = !gc.is_discarded() && gc.is_object() && gc.value("do_sample", false);
    if (sample) publisher_sampling();
    else defaults_.temperature = 0.0f, defaults_.top_p = 1.0f, defaults_.top_k = kTopkOmitted;  // (a client's temperature alone: 32, as before #1286)
  } else if (Inkling2::is_model(opts_.model_dir)) {
    auto m = std::make_unique<Inkling2>(opts_.model_dir, opts_.prefill_chunk);
    ink2_ = m.get();
    model_ = std::move(m);
    publisher_sampling();
  } else {
    trimmed_turn_cache_ = true;
    auto m = std::make_unique<Qwen35>(opts_.model_dir, opts_.prefill_chunk);
    q35_ = m.get();
    model_ = std::move(m);
  }
  tok_.load(opts_.model_dir + "/tokenizer.json");
  model_->set_mem_budget(budget_);
  std::string src;
  if (ink2_) {
    preserve_thinking_default_ = true;
    reasoning_effort_template_ = true;
    think_open_ = tok_.find("<|content_thinking|>");
    think_close_ = tok_.find("<|end_message|>");
    tc_open_ = tok_.find("<|content_invoke_tool_json|>");
    tc_close_ = tok_.find("<|end_message|>");
    think_ws_ = true;
  } else {
    src = chat_template_source(opts_.model_dir);
    if (src.empty()) fatal("no chat template in %s", opts_.model_dir.c_str());
    if (dynamic_cast<Qwen4Exp*>(model_.get()) != nullptr) {
      if (const std::string bad = chat_template_sort_left(src); !bad.empty())
        fatal("%s: the chat template uses minja's missing `sort` filter in a form Kapitsa cannot rewrite (only `{%% set NS.V = NS.V | sort(attribute='position') %%}` is): %s",
              opts_.model_dir.c_str(), bad.c_str());
    }
    if (flint_) src = flint_template(src);
    tmpl_ = std::make_unique<minja::chat_template>(src, flint_ ? "<|begin_of_text|>" : "",
                                                   flint_ ? "<|end_of_text|>" : "<|im_end|>");
    preserve_thinking_default_ = !flint_ && !nh_ && !dory_ && preserve_thinking_template(src);
    reasoning_effort_template_ = !flint_ && !nh_ && !dory_ && src.find("reasoning_effort") != std::string::npos;
    xhigh_high_effort_ = reasoning_effort_template_ && xhigh_high_effort_template(src);
    think_open_ = tok_.find("<think>");
    think_close_ = tok_.find("</think>");
    if (think_open_ < 0 && think_close_ < 0) {  // Hy4-flash: its tags carry the template's HYTK suffix
      think_open_ = tok_.find("<think:opensource>");
      think_close_ = tok_.find("</think:opensource>");
    }
    tc_open_ = tok_.find("<tool_call>");
    tc_close_ = tok_.find("</tool_call>");
    if (tc_open_ < 0 && tc_close_ < 0) {  // Hy4-flash's, as its think tags (CallFormat::Hy4)
      tc_open_ = tok_.find("<tool_call:opensource>");
      tc_close_ = tok_.find("</tool_call:opensource>");
    }
  }
  think_space_.assign(size_t(tok_.vocab_size()), 0);
  for (int id = 0; id < tok_.vocab_size(); ++id) {
    const std::string& b = tok_.token_bytes(id);
    think_space_[size_t(id)] =
        !b.empty() && !tok_.is_special(id) && b.find_first_not_of(" \t\r\n") == std::string::npos;
  }
  if (ink2_) {
    // Inkling-2 replies open with <|message_model|> before <|content_thinking|> (or <|content_text|>);
    // keep ThinkControl waiting in kPre across that role token so thinking_control / budget_tokens applies.
    const int model_tok = tok_.find("<|message_model|>");
    if (model_tok >= 0 && size_t(model_tok) < think_space_.size()) think_space_[size_t(model_tok)] = 1;
  }
  if (nh_) {
    // Nemotron Nano 9B v2: its tokenizer has no <think> or tool-call tokens (the tags are text; its calls
    // <TOOLCALL>[{"name": ..., "arguments": ...}]</TOOLCALL>), and its template switches thinking with "/think" /
    // "/no_think" in a message instead of enable_thinking: the parser matches the tags in the text, render() turns
    // enable_thinking into the flag
    text_tags_ = text_tags_for(tok_, src);
    think_flags_ = think_flag_template(src);
    // the whitespace before </think> stays in the reasoning (OutputParser's think_ws) unless the template writes a
    // newline of its own there (Nemotron Nano 4B: "<think>\n" + reasoning + "\n</think>\n"), checked for the dense
    // models (the Nemotron 3.5 MoE models keep it as before)
    const auto& kind = nh_->config().kind;
    if (std::find(kind.begin(), kind.end(), 'E') == kind.end() && newline_before_think_close(*tmpl_)) think_ws_ = false;
  }
  // A reply ends at the config's eos ids or at the tokenizer's eos token: the small Qwen3.5 checkpoints
  // (Qwen/Qwen3.5-4B and its MLX conversions) list only <|endoftext|> in config.json and keep the chat
  // turn's end, <|im_end|>, in tokenizer_config.json, so their replies never stopped.
  stop_ids_ = model_->eos_ids();
  {
    auto tc = nlohmann::json::parse(read_file(opts_.model_dir + "/tokenizer_config.json"), nullptr, false);
    std::string end = "<|im_end|>";
    if (!tc.is_discarded() && tc.contains("eos_token")) {
      const auto& e = tc["eos_token"];
      if (e.is_string()) end = e.get<std::string>();
      else if (e.is_object()) end = e.value("content", end);
    }
    const int id = tok_.find(end);
    if (id >= 0 && std::find(stop_ids_.begin(), stop_ids_.end(), id) == stop_ids_.end()) stop_ids_.push_back(id);
  }
  // Dory: speculative decoding, exact only with per-loop KV (with last-loop KV the rows of a verify pass would see
  // each other's same-loop keys, where decoding them one by one sees final-loop ones): prompt lookup, else drafts by
  // the model itself run with one loop (NI_DORY_SPEC). --spec N drafts per cycle (0 = plain decoding); by default 2
  // for a request of 2 loops and 3 for 3-4 (M4 Pro, 128-token greedy replies, against plain per-loop decoding:
  // 2 loops +17% on a short prompt, -2% after 2.9K tokens (3 drafts: +22% / -8%); 4 loops 3 drafts +57% / +19%)
  if (dory_ && dory_->kv_mode() == LoopKv::per_loop) {
    dory_spec_ = opts_.spec_depth < 0 ? 3 : std::min(opts_.spec_depth, Dory::kMaxRows - 1);
    dory_spec_auto_ = opts_.spec_depth < 0;
  }
  const int spec_asked = opts_.spec_depth;  // (-1: the model's default)
  if (opts_.spec_depth < 0) opts_.spec_depth = q35_ ? q35_->default_spec_depth() : 0;
  spec_ = q35_ && opts_.spec_depth > 0 && q35_->has_mtp();
  if (opts_.spec_depth > Qwen35::kMaxMtpRows - 1) opts_.spec_depth = Qwen35::kMaxMtpRows - 1;
  std::string dflash_unsupported;  // a drafter auto found that this model's format does not fit
  if (q35_ && q35_->block_drafter_ok() && !lp.dflash_off && lp.dflash_left_out.empty()) {
    const std::string& dir = lp.dflash;
    if (dir.empty()) {
      logi("DFlash2: no drafter found for %s (looked next to the model and in ~/.cache/nace-infer-models/drafters)",
           opts_.model_dir.c_str());
    } else if (lp.dflash_auto && !DFlash2::supports(*q35_)) {
      logi("DFlash2: %s does not fit this model's embedding / LM head format; not used", dir.c_str());
      dflash_unsupported = dir;
    } else {
      const size_t a0 = Gpu::get().allocated_bytes();
      // one slot: nothing decodes alongside a request, so a 16-row block's deeper lattice is free to take; with more
      // slots a 16-row block has no batched cycle at all (Engine::batch_rows) and requests take turns instead, which the
      // matrix class takes too (the device profile's kflash_block16 row)
      const int block_rows = DFlash2::plan_block_rows(q35_->config(), opts_.slots, nullptr, DFlash2::tensor_path_ok(),
                                                      DFlash2::multi_slot16_default());
      const bool rows16 = block_rows > DFlash2::kB;
      dfl_ = std::make_unique<DFlash2>(*q35_, dir, 0, rows16);
      dfl_dir_ = dir;
      DFlash2::prewarm_pipelines();
      spec_ = false;
      // the plan against what loading took (rings and the first prefill's buffers come later)
      size_t per_slot = 0, at_prefill = 0;
      const size_t planned =
          DFlash2::plan_bytes(dir, q35_->config(), Qwen35::plan(opts_.model_dir, 1024, rows16).head_row_bytes,
                              &per_slot, &at_prefill, block_rows, DFlash2::lanes_default(opts_.model_dir, q35_->config()));
      logi("DFlash2: %.3f GB allocated at load (planned %.3f GB); %.3f GB more for %d slots' rings and %.3f GB at the "
           "first prefill", (Gpu::get().allocated_bytes() - a0) / 1e9, (planned - at_prefill - (size_t(4) << 20)) / 1e9,
           3.0 * per_slot * std::max(1, opts_.slots) / 1e9, std::max(1, opts_.slots), at_prefill / 1e9);
    }
  }

  if (nh_ && !lp.dflash_off && lp.dflash_left_out.empty()) {
    if (lp.dflash.empty()) {
      logi("Nemotron-H: no block drafter found next to %s", opts_.model_dir.c_str());
    } else {
      lili_ = NhDrafter::open(*nh_, lp.dflash);
      // KFlash's one rule, as on the Qwen draft models: trees on every target (the budget picks 1 .. 8 live rows per
      // cycle; the verify runs those alone); NI_KFLASH=0 keeps the drafter's chains
      const char* kfv = getenv("NI_KFLASH");
      if (!(kfv && *kfv) || atoi(kfv) != 0) {
        // the budget's cache: this model, drafter and chip
        std::string key = opts_.model_dir.substr(opts_.model_dir.find_last_of('/') + 1) + "-" + lili_->name() + "-" +
                          Gpu::get().name();
        for (char& c : key)
          if (!isalnum(static_cast<unsigned char>(c)) && c != '-' && c != '.') c = '_';
        kf_budget_ = std::make_unique<KfBudget>(key);
        kf_params_ = Gpu::get().alloc(sizeof(KfParams), "kf_params");
        logi("KFlash: tree drafting on %s (budget cache %s)", lili_->name(), key.c_str());
      }
    }
  }
  // A dense Nemotron-H model (Nemotron Nano) has no block drafter: prompt lookup drafts up to K tokens per cycle
  // (--spec K, else NI_NH_NGRAM=K), verified in one pass; the reply is the one plain decoding writes. By default 4
  // where the MLP layers are BF16 or FP8 (the Nano 4B: a verify pass's 2-8 rows read each weight once, as one row
  // does; on an M1 Pro decoding 4-8% faster in BF16; in FP8 with its 8-bit head 1% on the benchmark's code (4% with
  // the BF16 head), 1.4-2.3x on replies that repeat their prompt, 4-5% slower on free prose that drafts rarely match)
  // and off for NVFP4 (the Nano 9B v2: within 2% either way there, the M1's NVFP4 products of several rows being
  // bound by their arithmetic, not by the weights' bytes).
  if (nh_ && !lili_ && spec_asked != 0) {
    const auto& kind = nh_->config().kind;
    if (std::find(kind.begin(), kind.end(), 'E') == kind.end()) {
      bool fp4 = false;
      for (const NhLayer& L : nh_->layers()) fp4 = fp4 || (L.kind == 'D' && L.up_s.fmt == NhFmt::FP4);
      const char* v = getenv("NI_NH_NGRAM");
      const int k = spec_asked > 0 ? spec_asked : v && *v ? atoi(v) : fp4 ? 0 : 4;
      if (k > 0) nh_ngram_ = std::min(k, NemotronH::kMaxRows - 1);
    }
  }

  // Flint has no drafter: prompt lookup drafts up to K tokens per cycle when asked (--spec K, else NI_FLINT_NGRAM=K),
  // verified in one pass; the reply is the one plain decoding writes up to near-ties (a pass of 2+ rows sums in another
  // order) and to the rare row where a router score sits on bf16's rounding boundary: the router rounds its scores
  // before its top-6, so such a pass can pick another expert there than a decode step (docs/usage.md). Off by default: on an M4 Pro a pass of 2 / 4 rows costs 1.6 / 2.8 decode steps (each row brings its own 6
  // of 256 experts), and on the benchmark's coding reply a draft exists for 1 token in 4 (replayed: 4-16% slower than
  // plain decoding; it pays only on replies that copy their prompt).
  if (flint_ && spec_asked != 0) {
    const char* v = getenv("NI_FLINT_NGRAM");
    const int k = spec_asked > 0 ? spec_asked : v && *v ? atoi(v) : 0;
    if (k > 0) flint_ngram_ = std::min(k, Flint::kMaxRows - 1);
  }
  // Flint drafting itself at long contexts (MagicDec, arXiv 2408.11049: the model as its own draft, reading a short
  // window of its KV): from a prompt of flint_self_min_ tokens, a cycle drafts flint_self_ tokens with the full-attention
  // layers over the last flint_self_win_ positions (Flint::encode_draft, each sampled with the draw its verify row
  // makes) and verifies them with the pending token in one pass over the whole cache. On by default where that verify's
  // attention runs on the matrix units (Flint::tensor_verify: an M5-class GPU, macOS 26) and --spec is not given: 2
  // drafts, a 4096-position window, prompts of 180000 tokens. Interleaved on the M5 Max, decode 10% / 28% faster at 187K
  // / 236K tokens at temperature 0 and 8% / 8% at the model's sampling; at 123K it was slower (92.3 -> 88.5 tok/s). The
  // reply is plain decoding's up to the verify's near-ties, as prompt lookup's.
  // NI_FLINT_SELF=K (0: off), NI_FLINT_SELF_WIN, NI_FLINT_SELF_MIN; --spec 0 turns it off.
  if (flint_ && spec_asked != 0) {
    const char* v = getenv("NI_FLINT_SELF");
    const int k = v && *v ? atoi(v) : spec_asked < 0 && flint_->tensor_verify() ? 2 : 0;
    if (k > 0) flint_self_ = std::min(k, Flint::kMaxRows - 1);
    if ((v = getenv("NI_FLINT_SELF_WIN")) && *v) flint_self_win_ = std::max(64, atoi(v));
    if ((v = getenv("NI_FLINT_SELF_MIN")) && *v) flint_self_min_ = std::max(0, atoi(v));
  }

  // NI_PREFIX_CKPT=0: no prefix checkpoint.
  {
    prefix_ckpt_ = prefix_checkpoint_enabled();
    { const char* c = getenv("NI_PREFIX_COPY"); prefix_copy_ = !(c && c[0] == '0' && c[1] == 0); }
  }
  std::shared_ptr<const TokenSuppression> suppression;
  if (suppress) {
    const Model* backend = model_.get();
    if (typeid(*backend) != typeid(Qwen35) && typeid(*backend) != typeid(Qwen4Exp) && typeid(*backend) != typeid(Inkling2))
      throw std::runtime_error("token suppression: --suppress-tokens currently supports the Qwen35, Qwen4Exp and Inkling2 backends only");
    std::vector<int> protected_ids = stop_ids_;
    for (int t = 0; t < tok_.vocab_size(); ++t)
      if (tok_.is_special(t)) protected_ids.push_back(t);
    const TokenSuppressionMask parsed =
        token_suppression_mask(read_token_suppression_file(suppression_path), model_->vocab(), protected_ids);
    auto m = std::make_shared<TokenSuppression>();
    m->words = int(parsed.words.size());
    const size_t bytes = parsed.words.size() * sizeof(uint32_t);
    m->mask = Gpu::get().alloc(size_t(kf::kMaxRows) * bytes, "token_suppression");
    for (int r = 0; r < kf::kMaxRows; ++r)
      memcpy(m->mask.as<uint8_t>() + size_t(r) * bytes, parsed.words.data(), bytes);
    suppression = std::move(m);
    logi("token suppression: %zu token IDs suppressed (%s)", parsed.count, suppression_path.c_str());
  }
  auto add_slot = [&](int limit) {
    Slot s;
    s.seq = model_->new_seq(limit, 0);  // KV cache on first use, growing with the conversation
    s.seq->suppression = suppression;
    if (dfl_) s.dseq = dfl_->new_seq();
    if (lili_) s.lseq = lili_->new_seq();
    s.ckpts.push_back({model_->new_checkpoint()});
    s.ckpts.push_back({model_->new_checkpoint()});
    if (prefix_ckpt_) s.ckpts.push_back({model_->new_checkpoint(), false, true});
    for (size_t i = 0; i < s.ckpts.size(); ++i) {  // (the prefix checkpoint has no drafter snapshot: null)
      if (dfl_) s.dckpts.push_back(s.ckpts[i].prefix ? nullptr : dfl_->new_seq());
      if (lili_) s.lckpts.push_back(s.ckpts[i].prefix ? nullptr : lili_->new_seq());
    }
    slots_.push_back(std::move(s));
  };
  weights_bytes_ = Gpu::get().allocated_bytes();
  for (int i = 0; i < std::max(1, opts_.slots); ++i) add_slot(opts_.context);
  slot_pos_ = std::make_unique<std::atomic<int>[]>(slots_.size());
  slot_cap_ = std::make_unique<std::atomic<int>[]>(slots_.size());
  for (const Slot& s : slots_) note_kv(s);
  for (const TurnCheckpoint& c : slots_[0].ckpts) {
    for (const Buffer& b : c.conv) ckpt_bytes_ += b.size;
    for (const Buffer& b : c.rec) ckpt_bytes_ += b.size;
    ckpt_bytes_ += c.pconv.size;
  }
  Gpu& g = Gpu::get();
  const size_t used = g.allocated_bytes(), per = model_->kv_bytes_per_pos();
  const size_t room = budget_ > used ? budget_ - used : 0;
  context_fit_ = int(std::min<size_t>(size_t(opts_.context), room / per));
  fixed_bytes_ = used;
  logi("GPU: %s, %d cores%s", g.name().c_str(), g.core_count(), g.core_count_measured() ? "" : " (not measured: NI_GPU_CORES or the tier's smallest)");
  logi("memory: %.2f GB allocated (model, buffers, %d %s state), budget %.1f GB (recommended working set %.1f GB): "
       "KV room %.2f GB = %zu tokens (%.0f KB per token), one conversation up to %d of %d tokens",
       used / 1e9, std::max(1, opts_.slots), opts_.slots > 1 ? "slots'" : "slot's", budget_ / 1e9,
       g.recommended_working_set() / 1e9, room / 1e9, room / per, per / 1024.0, context_fit_, opts_.context);
  // images: the model's vision tower, loaded on the first image that needs encoding (skipped on Inkling-2 Stage 1)
  if (!ink2_)
    if (auto enc = vision::open_encoder(opts_.model_dir, opts_.image_max_pixels)) {
    const std::string m0 = enc->image_start(), m1 = enc->image_end();
    const int i0 = m0.empty() ? -2 : tok_.find(m0), i1 = m1.empty() ? -2 : tok_.find(m1);
    if (i0 >= 0) img_pre_ = {i0};
    if (i1 >= 0) img_post_ = {i1};
    if (i0 == -1 || i1 == -1) {
      logi("images: off (the tokenizer lacks the image marks %s %s)", enc->image_start().c_str(), enc->image_end().c_str());
    } else {
      logi("images: %s, %.2f GB loaded on the first image", enc->describe().c_str(), enc->weight_bytes() / 1e9);
      vision_ = std::make_unique<vision::Vision>(std::move(enc));
    }
  }
  // batched decode for DFlash2 drafters (Qwen3.6 35B-A3B, Qwen3.8 27B) and LiLiCorr on Bolt's 24 GB checkpoint; the
  // 4B's DFlash (v1) drafter, Super-VL's LiLiCorr and Lightning's DSpark take turns today, a narrower gate than the
  // class (NI_BATCH=1 batches them too)
  batch_measured_ = (dfl_ && !dfl_->config().v1) ||
                    (lili_ && std::string(lili_->name()) == "LiLiCorr" && nh_->iq2_experts());
  if (kflash_budget_on() && (nh_ngram_ > 0 || flint_ngram_ > 0)) {
    // what an extra row of a pass costs in decode steps (NI_KFLASH_ROW_COST overrides): Flint 0.6 (an M4 Pro: 2 / 4 / 8
    // rows = 1.6 / 2.8 / 5.2 steps); Nemotron 0.25 is NOT measured here: calibrate it from the request log's "row x
    // steps" line before relying on it
    const char* v = getenv("NI_KFLASH_ROW_COST");
    kf_row_cost_ = v && *v && atof(v) > 0 ? atof(v) : flint_ngram_ > 0 ? 0.6 : 0.25;
    kf_lookup_k_ = std::max(nh_ngram_, flint_ngram_);
    logi("KFlash: prompt-lookup budget on (extra row %.2f steps)", kf_row_cost_);
  }
  const std::string mode = lili_ ? std::string(lili_->name()) + " speculative decoding (7-token blocks)"
                         : flint_ngram_ > 0 ? "prompt-lookup speculative decoding (up to " + std::to_string(flint_ngram_) +
                                                  " drafts per cycle" +
                                                  (flint_self_ > 0 ? ", else " + std::to_string(flint_self_) +
                                                                         " self-drafts from " + std::to_string(flint_self_min_) +
                                                                         "-token prompts)"
                                                                   : std::string(")"))
                         : flint_self_ > 0 ? "plain decoding, self-speculative from " + std::to_string(flint_self_min_) +
                                                 "-token prompts (" + std::to_string(flint_self_) +
                                                 " drafts per cycle, their full attention over the last " +
                                                 std::to_string(flint_self_win_) + " positions)"
                         : nh_ngram_ > 0 ? "prompt-lookup speculative decoding (up to " + std::to_string(nh_ngram_) +
                                               " drafts per cycle)"
                         : dfl_ && dfl_->tree() ? std::string("KFlash speculative decoding (DFlash2 lattice, tree verify)")
                         : dfl_ ? "DFlash2 speculative decoding (verify " + std::to_string(dfl_->verify_depth()) + " of 7)"
                         : spec_ ? "MTP speculative decoding depth " + std::to_string(opts_.spec_depth)
                         : dory_spec_ > 0 ? "speculative decoding (" +
                                                    (dory_spec_kind() == "ngram"  ? std::string("prompt lookup")
                                                     : dory_spec_kind() == "self" ? std::string("1-loop drafts")
                                                                                  : std::string("prompt lookup, else 1-loop drafts")) +
                                                    ", " + (dory_spec_auto_ ? std::string("2-3") : std::to_string(dory_spec_)) +
                                                    " per cycle)"
                                 : std::string("plain decoding");
  {  // the drafter it decodes with, or why none: one line `kapitsa bench` records, and a warning for one found unused
    DrafterFacts f;
    f.model_dir = opts_.model_dir;
    f.block_path = (q35_ && q35_->block_drafter_ok()) || nh_;
    f.named = lp.dflash_named;
    f.off = lp.dflash_off;
    f.spec_off = spec_asked == 0;
    if (dfl_) f.loaded = dfl_dir_, f.loaded_kind = dfl_->config().v1 ? "DFlash" : "DFlash2";
    else if (lili_) f.loaded = lp.dflash, f.loaded_kind = lili_->name();
    f.left_out = lp.dflash_left_out;
    f.unsupported = dflash_unsupported;
    f.unbound = lp.dflash_unbound;
    f.unbound_missing = lp.dflash_unbound_missing;
    f.mtp_depth = spec_ ? opts_.spec_depth : 0;
    f.self_drafts = flint_ngram_ > 0 && flint_self_ > 0                ? "prompt lookup and Flint self-drafts"
                    : flint_self_ > 0                                 ? "Flint self-drafts at long prompts"
                    : flint_ngram_ > 0 || nh_ngram_ > 0               ? "prompt lookup"
                    : dory_spec_ > 0 && dory_spec_kind() == "ngram" ? "prompt lookup"
                    : dory_spec_ > 0 && dory_spec_kind() == "self"  ? "Dory 1-loop drafts"
                    : dory_spec_ > 0                                 ? "prompt lookup and Dory 1-loop drafts"
                                                                     : "";
    const DrafterUse u = drafter_use(f);
    if (!u.unused.empty()) logi("warning: drafter %s was found but is not used: %s", u.unused.c_str(), u.reason.c_str());
    logi("%s", drafter_line(u).c_str());
  }
  // KFlash wraps every decode (src/model/kflash_wrap.h): the source it takes proposals from is named in the line
  const std::string kf_src = kflash_source();
  const std::string looped = dory_ ? ", " + std::to_string(dory_->default_loops()) + " loops by default (requests take 1-" +
                                         std::to_string(Dory::kMaxLoops) + "), " + loop_kv_name(dory_->kv_mode()) +
                                         " KV"
                                   : std::string();
  logi("engine ready: %s, context %d, %d slots, %s%s%s%s", opts_.model_id.c_str(), opts_.context, std::max(1, opts_.slots),
       mode.c_str(), looped.c_str(), kf_src.empty() ? "" : (", KFlash (" + kf_src + ")").c_str(), vision_ ? ", images on" : "");
  if (ink2_ && Inkling2::fast_profile_available())
    logi("profile precise: --profile fast turns on faster Inkling-2-Mini kernels (outputs can move slightly; docs/profiles.md)");
  disk_start();  // the SSD prefix cache (engine_disk.cpp): its files open in the background
}

Engine::~Engine() { save_disk_cache(); }

// The proposal source KFlash takes rows from: a drafter model, the MTP head, prompt lookup, Dory's drafts, or none (a
// cycle of 1 row: plain decoding). Empty with the wrapper off (NI_KFLASH=0 / NI_KFLASH_WRAP=0).
std::string Engine::kflash_source() const {
  if (!kflash_wrap_on()) return "";
  if (lili_) return lili_->name();
  if (dfl_) return "DFlash2";
  if (flint_ngram_ > 0 || nh_ngram_ > 0) return "prompt lookup";
  if (spec_) return "MTP";
  if (dory_spec_ > 0)
    return dory_spec_kind() == "ngram" ? "prompt lookup" : dory_spec_kind() == "self" ? "1-loop drafts" : "prompt lookup, 1-loop drafts";
  return "none";
}

std::string Engine::lost() const { return model_ ? model_->lost() : std::string(); }

bool Engine::streams_experts() const {
  if (!model_) return false;
  auto* q4 = dynamic_cast<Qwen4Exp*>(model_.get());
  const q20::ExpertStore* st = q4 ? q4->expert_store() : nullptr;
  return st && !st->complete();
}

bool Engine::disk_cache_supported() const { return model_ && !model_->disk_format().empty(); }

void Engine::save_kflash() {
  if (kf_budget_) kf_budget_->save();
  if (dfl_ && dfl_->budget()) dfl_->budget()->save();
  if (dfl_ && dfl_->batch_budget()) dfl_->batch_budget()->save();
}

std::shared_ptr<const TokenTable> Engine::token_table() {
  std::lock_guard<std::mutex> lk(table_mu_);
  if (!table_) {
    // Splash mode has no model here: the tokenizer's ids are the vocabulary, and a mask row is padded to the engine's width
    auto t = std::make_shared<TokenTable>(tok_, model_ ? model_->vocab() : tok_.vocab_size(), stop_ids_, tc_open_, tc_close_);
    t->warm();
    table_ = t;
  }
  return table_;
}

size_t default_mem_budget() {
  if (const char* v = getenv("NI_MEM_BUDGET"); v && *v) return size_t(atof(v) * 1e9);
  const size_t rws = Gpu::get().recommended_working_set();
  return rws - std::max<size_t>(size_t(512) << 20, rws / 25);
}

size_t flash_next_model_budget(const MemPlan& mp, int slots, int context, size_t budget) {
  if (mp.affine.slot && mp.streamed) {
    // Leave room for the conversation the planner chose. An explicit long context grows lazily,
    // so its reserve stops at the point where the minimum store would no longer fit.
    const size_t fixed = mp.fixed(std::max(1, slots));
    const size_t kv = std::min(mp.kv_per_pos * size_t(std::max(context, 0)), budget > fixed ? budget - fixed : 0);
    const size_t keep = size_t(std::max(1, slots)) * mp.slot_state + kv;
    return budget > keep ? budget - keep : 1;
  }
  const size_t keep =
      size_t(std::max(1, slots)) * mp.slot_state + mp.kv_per_pos * size_t(std::min(context, q20::kAutoKvCtxCap));
  return budget > keep ? budget - keep : 1;
}

static size_t engine_ram_bytes() {
  int64_t m = 0;
  size_t n = sizeof m;
  sysctlbyname("hw.memsize", &m, &n, nullptr, 0);
  return size_t(m);
}

q20::GroupWorld planned_group_world(const MemPlan& m, int slots, int ctx, size_t budget) {
  // The automatic expert store `kapitsa serve` will pick for a streaming pack (Qwen4Exp::init_store with
  // NI_EXPERT_STORE unset), before any load - the model's budget (flash_next_model_budget) less its GPU memory
  // before the store (the plan's weights without the smallest store, MTP head and prefill buffers) and
  // init_store's 0.5 GB, through the store-world choice (q20::group_world): the store sized WITHOUT the
  // group-slot charge first (the plan's activations carry none of it; nothing has allocated slots yet).
  // Complete without it, the world never groups and never pays (.charge 0 - every fit number stays bare,
  // which is what keeps a full default-context ladder); incomplete, .charge is MemPlan::group_slots and the
  // sizing is the charged world's. The load decides live (init_store); this is the pre-load prediction every
  // fit site shares (the engine's fit checks, start_need, doctor.cpp). An NI_EXPERT_STORE pin decides its own
  // world exactly as the load does (q20::store_pin_bytes, one parser both sides share): a short pin reserves
  // the slots even where the automatic store would come out complete, and a pin holding every expert never
  // groups and never pays.
  q20::AutoStoreIn in;
  const size_t mb = flash_next_model_budget(m, slots, ctx, budget);
  in.all = m.store_all, in.least = m.store_least;
  in.used = m.weights - std::min(m.weights, m.store_least) + m.mtp + m.activations;
  in.keep = q20::kStoreKeep;
  in.left = mb > in.used + in.keep ? mb - in.used - in.keep : 0;
  in.ram = engine_ram_bytes(), in.avail = q20::available_memory();
  // The guard also reserves the KV caches this process's conversations allocate out of the same available
  // memory: min(ctx, q20::kAutoKvCtxCap) positions per slot (NI_EXPERT_KV_POS overrides the total, 0 = none),
  // exactly as the live load in Qwen4Exp::init_store does.
  in.kv = q20::auto_store_kv(m.kv_per_pos, ctx, slots);
  in.cap = q20::auto_store_cap(matrix_units());
  size_t pin = 0;
  if (q20::store_pin_bytes(getenv("NI_EXPERT_STORE"), m.store_all, pin)) {
    if (m.affine.slot) pin = m.store_least;  // the pin rounded down to whole slots
    return q20::group_world(m.group_slots, in, &pin);
  }
  if (m.affine.slot && m.streamed) {
    in.left = std::clamp(in.left, in.least, in.all - m.affine.slot);
    auto gw = q20::group_world(0, in);
    gw.st.bytes -= gw.st.bytes % m.affine.slot;
    return gw;
  }
  return q20::group_world(m.group_slots, in);
}

// The group-slot reservation a pre-load fit number carries (#628): the predicted store-world's charge. 0 for
// every model but a streamed Q2_0 trunk pack (the only plan() that sets group_slots), and 0 for one whose
// predicted store is complete - a reservation no load allocates must not shrink a fit. Fits fold it in as a
// reservation: start_need adds it to n.bytes; the `<= budget` checks add it to the need side.
static size_t group_world_charge(const MemPlan& m, int slots, int ctx, size_t budget) {
  return m.group_slots ? planned_group_world(m, slots, ctx, budget).charge : 0;
}

std::string unsupported_model(const std::string& model_dir) {
  // (a missing config.json is refused where the folder is resolved)
  if (!std::ifstream(model_dir + "/config.json")) return "";
  const auto jp = json_file(model_dir + "/config.json");
  const nlohmann::json& j = *jp;
  if (!j.is_object()) return model_dir + ": its config.json is not valid JSON.";
  // Qwen 4 (qwen4*): what the Qwen3.8-Flash-Next path does not run, or "" (model/qwen4_config.h)
  // (its weights are read with Qwen35's qlin, so a pack in a quantization format with no kernels is refused here too, before
  // 20 GB are read: a 4-bit group-128 expert module of a qwen4_moe pack died in qlin after all of them)
  if (qwen4_family(j)) {
    if (std::string why = qwen4_refusal(j, model_dir); !why.empty()) return why;
    const std::string bad = unsupported_quantization(model_dir);
    return bad.empty() ? bad : model_dir + ": " + bad;
  }
  // (Flint with NI_KV_I8: refused here, not by the constructor's fatal, which exits a running server on a model switch;
  // #1257)
  if (Flint::is_model(model_dir)) {
    const char* why = flint_kv_i8_requested_refusal();
    return why ? why : "";
  }
  if (Qwen4Exp::is_model(model_dir) || Dory::is_model(model_dir) || NemotronH::is_model(model_dir) ||
      Clover::is_model(model_dir) || Hy4Flash::is_model(model_dir) || Inkling2::is_model(model_dir))
    return "";
  // the Qwen3.5 family by its model_type (Hugging Face's, and what the GGUF import writes); a config that names none,
  // by the hybrid's shape, as the Hub check reads it (src/hub/fetch.cpp, check_supported)
  auto type = [](const nlohmann::json& c) {
    return c.is_object() && c.contains("model_type") && c["model_type"].is_string() ? c["model_type"].get<std::string>()
                                                                                    : std::string();
  };
  const nlohmann::json t = j.contains("text_config") && j["text_config"].is_object() ? j["text_config"] : j;
  const std::string mt = type(j), tt = type(t);
  // (a pack in a quantization format with no kernels is refused here too: before its weights are read, not after)
  // (and a noncausal pack, which only kapitsa-systemone scores: thrown here, so a model switch is refused and the old
  // model stays up, and the memory plan is not read first)
  auto family = [&] {
    if (!t.value("causal", true)) return Qwen35::noncausal_refusal(model_dir);
    const std::string why = unsupported_quantization(model_dir);
    return why.empty() ? why : model_dir + ": " + why;
  };
  if (qwen_layout(j) == QwenLayout::qwen35) return family();
  if (mt.empty() && tt.empty() && t.contains("linear_num_value_heads") && t.contains("num_hidden_layers"))
    return family();
  const std::string runs = " Kapitsa runs the Qwen3.5 family (Qwen3.5, 3.6 and 3.8: qwen3_5, qwen3_5_moe), "
                           "Qwen3.8-Flash-Next (qwen4_exp), NVIDIA's Nemotron-H (nemotron_h: Nemotron Nano, Nemotron 3.5), "
                           "Nemotron Labs Dory (dory), Recursive's Flint (flint), DiffuSpace's Clover (clover_moe) and "
                           "Thinking Machines' Inkling-2 (inkling2_loop).";
  const std::string what = !mt.empty() ? mt : tt;
  if (what.empty()) return model_dir + " is not a model Kapitsa runs: its config.json names no model_type." + runs;
  return model_dir + " is a " + what + " model (its config.json's model_type), an architecture Kapitsa does not run." +
         runs;
}

// Whether a rendered prompt ends inside the reasoning, so the reply starts as reasoning: Qwen3.x end it with "<think>\n";
// Hy4-flash and Qwen 4 with "<think>" and no newline. Qwen 4's effort "off" renders "<think></think>", which ends otherwise.
// (Gnana Sreekar Reddybathuni's #1489 has the same line.)
bool prompt_opens_thinking(const std::string& text) {
  const auto ends_with = [&](const char* t) {
    const size_t k = strlen(t);
    return text.size() >= k && text.compare(text.size() - k, k, t) == 0;
  };
  return ends_with("<think>\n") || ends_with("<think:opensource>") || ends_with("<think>");
}

static MemPlan header_plan(const std::string& model_dir, int prefill_chunk) {
  // kept per process: a model's headers do not change while it is planned, and the largest take most of a second to
  // read (Super-VL's), which the picker, `kapitsa doctor` and default_context would otherwise pay on every plan.
  // The plan is the 8-row one: the key has no slot count, so a 16-row block's rows (a drafter's verify buffers, ~30 MB
  // on the 27B) are not in it. The picker is 0.07% of a 38 GB budget optimistic there; the engine's own load plans the
  // block it will really use (DFlash2::plan_block_rows) and logs that against what loading takes.
  static std::mutex mu;
  static std::map<std::string, MemPlan> plans;
  const auto& split = Qwen4Exp::split();
  const std::string key = model_dir + "\n" + std::to_string(split.lo) + ":" + std::to_string(split.hi) +
                          (split.remote ? "r" : "") + "\n" + std::to_string(prefill_chunk) + "\n" +
                          std::to_string(Dory::serving_loops()) + loop_kv_name(Dory::serving_kv());
  {
    std::lock_guard<std::mutex> lk(mu);
    if (const auto it = plans.find(key); it != plans.end()) return it->second;
  }
  if (const std::string why = unsupported_model(model_dir); !why.empty()) throw std::runtime_error(why);
  const MemPlan p = Inkling2::is_model(model_dir) ? Inkling2::plan(model_dir, prefill_chunk)
                    : Hy4Flash::is_model(model_dir) ? Hy4Flash::plan(model_dir, prefill_chunk)
                    : Dory::is_model(model_dir)     ? Dory::plan(model_dir, prefill_chunk)
                    : Flint::is_model(model_dir)    ? Flint::plan(model_dir, prefill_chunk)
                    : Qwen4Exp::is_model(model_dir) ? Qwen4Exp::plan(model_dir, prefill_chunk)
                    : NemotronH::is_model(model_dir) ? NemotronH::plan(model_dir, prefill_chunk)
                                                     : Qwen35::plan(model_dir, prefill_chunk);
  std::lock_guard<std::mutex> lk(mu);
  plans.emplace(key, p);
  return p;
}

MemPlan model_plan(const std::string& model_dir, int prefill_chunk, size_t budget, int context, int slots) {
  auto m = Qwen4Exp::expert_plan(header_plan(model_dir, prefill_chunk), budget, context, slots);
  // Size the store beside everything add_slot allocates before the first request. The header
  // plan already counted the live state, the two ordinary checkpoints and the verify tape.
  if (m.streamed && m.affine.slot) {
    if (prefix_checkpoint_enabled()) m.slot_state += m.affine.checkpoint;
    if (context > 0) m.slot_state += Qwen35::token_bytes(context);
  }
  return m;
}

static size_t model_ane_bytes(const std::string& model_dir, const MemPlan& p) {
  if (Dory::is_model(model_dir) || Flint::is_model(model_dir) || Hy4Flash::is_model(model_dir) ||
      Inkling2::is_model(model_dir))
    return 0;
  return NemotronH::is_model(model_dir) ? p.ane : Qwen35::ane_plan(model_dir, p).bytes;
}

// The small start: `slots` slots with 256-row prefill buffers and one conversation of `context` tokens. A model that
// holds a conversation of its default context only that way (Flint 40B-A2.5B with 2-bit experts on a 16 GB Mac: 11.73
// GB of weights in a 12.2 GB budget) runs with one slot (auto_slots), the largest prefill chunk that leaves that
// conversation room (auto_prefill_chunk: 448 rows there) and the largest default context that fits, in 1K steps below
// 8K (default_context: 8K there). Prefill on the M1 Pro, 4,352 tokens: 11.7 s at 256 rows, 9.5 at 512, 8.0 at 2048.
static bool fits_small(const std::string& model_dir, int context, int slots, size_t budget) {
  const MemPlan p = model_plan(model_dir, 256, budget, context);
  // + the group-slot reservation the load's store world pays (#628; 0 off a streamed Q2_0 pack, and 0 for one
  // whose predicted store is complete)
  return p.fixed(slots) + model_ane_bytes(model_dir, p) + p.kv_per_pos * size_t(context) +
             group_world_charge(p, slots, context, budget) <=
         budget;
}

// Tail room: a prompt a few rows past a chunk multiple should not pay a whole extra chunk of weight streaming for
// those rows (4K on the 35B: 2048+2048+34 -> 2065+2065). The buffers get 1/32 more rows and the chunk loop splits the
// prompt evenly, which only ever removes chunks. Off with NI_BAL=0 (the chunking before it).
bool prefill_even_chunks() {
  static const bool on = [] {
    const char* v = getenv("NI_BAL");
    return !(v && v[0] == '0' && v[1] == 0);
  }();
  return on;
}
int prefill_chunk_room(int c) { return c + std::max(8, c / 32); }
int prefill_chunk_rows(int chunk, int64_t p, int64_t n, bool even) {
  const int64_t left = n - p;
  int rows;
  if (!even || left <= chunk) {
    rows = int(std::min<int64_t>(chunk, left));
  } else {
    const int64_t k = (left + chunk - 1) / chunk;  // the chunks min(chunk, left) would take, without one more
    rows = int((left + k - 1) / k);
  }
  logd("prefill chunk of %d rows: %lld of %lld left, chunk %d%s", rows, (long long)left, (long long)n, chunk,
       even ? " even" : "");
  return rows;
}

static int auto_chunk(const std::string& model_dir, int context, int slots, size_t budget, bool q20_wide) {
  // 1024-row buffers need ~45% less than 2048-row ones (35B: 0.75 -> 0.38 GB, 27B: 0.94 -> 0.52) for a few % of
  // prefill speed
  if (NemotronH::is_model(model_dir))
    if (const int w = NemotronH::wide_chunk(model_dir)) {
      const MemPlan pw = model_plan(model_dir, w);
      if (pw.fixed(std::max(1, slots)) + model_ane_bytes(model_dir, pw) + pw.kv_per_pos * size_t(context) <= budget) return w;
    }
  const MemPlan p = model_plan(model_dir, 2048, budget, context);
  const size_t ane = model_ane_bytes(model_dir, p);
  // Tail room is for MoE prefill, which streams the expert weights once per chunk: a dense model's prefill is compute
  // bound, so a sliver of rows costs little, and a model whose prefill splits on the Neural Engine keeps the plain
  // chunk (the split runs chunks of at most 2048 rows, so room would push every chunk off it).
  const bool room = prefill_even_chunks() && !p.dense && ane == 0;
  // Single-stream 35B-A3B 4-bit on the 32-core M1 Max and on the M5 (Apple10): larger prompt chunks
  // reduce expert-tile padding and weight rereads. Keep the existing chunk for
  // concurrent slots, other formats/devices, or when the extra buffers do not fit.
  // M5 Pro, ni_run cold prefill, 2112 -> 4224 rows: 4K 2,637 -> 2,808 tok/s, 16K 2,095 -> 2,192 (logits bitwise the
  // same in dumps of at most 3,200 tokens, i.e. one chunk; a 16K prompt split over chunks was not dumped); the plan counts 0.75 GB more buffers, the measured peak footprint grows by 0.58 GB.
  // With its GPU wavefront (NI_PF_WAVE, on the M5 class) the same model takes 8192-row chunks, so each half has the rows
  // a 4096-row chunk had: ni_run, 16,288 ids, M5 Max 2,777 -> 2,620 ms, M5 Pro 5,874 -> 5,618 (Clover 5,699 -> 5,526).
  if (slots == 1 && !p.dense && p.hidden == 2048 && p.layers == 40 && p.formats.rfind("4-bit group 64", 0) == 0 &&
      Qwen35::gpu_wave_default(p.hidden, p.layers, true)) {
    const MemPlan wide = model_plan(model_dir, room ? prefill_chunk_room(8192) : 8192, budget, context);
    if (wide.fixed(1) + model_ane_bytes(model_dir, wide) + wide.kv_per_pos * size_t(context) <= budget)
      return room ? prefill_chunk_room(8192) : 8192;
  }
  if (slots == 1 && !p.dense && p.hidden == 2048 && p.layers == 40 &&
      p.formats.rfind("4-bit group 64", 0) == 0 &&
      (m1_max_32() || matrix_units())) {  // guard: measured on M1 Max 32
    const MemPlan wide = model_plan(model_dir, room ? prefill_chunk_room(4096) : 4096, budget, context);
    if (wide.fixed(1) + model_ane_bytes(model_dir, wide) + wide.kv_per_pos * size_t(context) <= budget)
      return room ? prefill_chunk_room(4096) : 4096;
  }
  // Single-stream Qwen3.8 27B with its Neural Engine split on the 40-core M5 Max: 4096-row chunks, so the two-half
  // wavefront hands the Neural Engine 2048-row halves (FfnSplit::splits), which it runs ~10% faster per row than
  // 1024-row ones (its time per evaluation 12.4 -> 22.6 ms for twice the rows). ni_run, M5 Max: a cold 4K prefill
  // 3,088 -> 2,962 ms (-4.1%), 8K 6,216 -> 5,935 ms (-4.5%), a warm 8K level; the share stays 14 of 34 units.
  // The plain split (NI_ANE_WAVE=0) keeps 2048.
  if (slots == 1 && p.dense && p.hidden == 5120 && p.layers == 64 && ane > 0 && wide_cores() &&
      !(getenv("NI_ANE_WAVE") && !strcmp(getenv("NI_ANE_WAVE"), "0"))) {
    const MemPlan wide = model_plan(model_dir, 4096);
    if (wide.fixed(1) + model_ane_bytes(model_dir, wide) + wide.kv_per_pos * size_t(context) <= budget) return 4096;
  }
  // Flash-Next's Q2_0 pack (Qwen4Exp) single stream on the M5, with NI_QSA_TATTN=1: 4096-row chunks (the fast profile's
  // TATTN keeps 2048: Qwen4Exp::tattn_chunks). 32K Q2 prefill,
  // M5 Pro, 25 Oct, full-table pack, chunk 2048 vs 4096 (#571): TATTN on +0.7% to +13.7%, TATTN off -1.2% to -7.9%, so
  // without TATTN (the default since #585) the pack keeps 2048. Wider chunks halve the expert reads but the per-chunk
  // compute grows faster. The hidden size is 640, so the extra buffers are small.
  if (q20_wide && slots == 1 && Qwen4Exp::q20_pack(model_dir) && matrix_units() && Qwen4Exp::tattn_chunks(model_dir)) {
    const MemPlan wide = model_plan(model_dir, 4096);
    if (wide.fixed(1) + model_ane_bytes(model_dir, wide) + wide.kv_per_pos * size_t(context) +
            group_world_charge(wide, 1, context, budget) <= budget)
      return 4096;
  }
  if (p.fixed(std::max(1, slots)) + ane + p.kv_per_pos * size_t(context) +
          group_world_charge(p, std::max(1, slots), context, budget) >
      budget) {
    // 1024-row buffers, or the largest multiple of 64 rows down to 256 that leaves the tokens the engine starts with
    // (the context, up to 8K; fits_small)
    for (int c = 1024; c > 256; c -= 64) {
      const MemPlan pc = model_plan(model_dir, c, budget, context);
      if (pc.fixed(std::max(1, slots)) + model_ane_bytes(model_dir, pc) +
              pc.kv_per_pos * size_t(std::min(context, 8192)) +
              group_world_charge(pc, std::max(1, slots), context, budget) <= budget)
        return c;
    }
    return 256;
  }
  if (room) {
    const MemPlan r = model_plan(model_dir, prefill_chunk_room(2048), budget, context);
    if (r.fixed(std::max(1, slots)) + model_ane_bytes(model_dir, r) + r.kv_per_pos * size_t(context) +
            group_world_charge(r, std::max(1, slots), context, budget) <= budget)
      return prefill_chunk_room(2048);
  }
  return 2048;
}
int auto_prefill_chunk(const std::string& model_dir, int context, int slots, size_t budget) {
  return auto_chunk(model_dir, context, slots, budget, true);
}
int prefill_narrow_chunk(const std::string& model_dir, int context, int slots, size_t budget) {
  const int wide = auto_chunk(model_dir, context, slots, budget, true);
  const int narrow = auto_chunk(model_dir, context, slots, budget, false);
  return narrow < wide && Qwen4Exp::q20_pack(model_dir) ? narrow : 0;
}

LoadPlan plan_load(const std::string& model_dir, const std::string& dflash, bool spec_off, int context, int slots,
                   size_t budget, int prefill_chunk, int prefill_chunk_cap) {
  LoadPlan lp;
  std::string want = dflash;
  if (want.empty()) want = getenv("NI_DFLASH") && *getenv("NI_DFLASH") ? getenv("NI_DFLASH") : "auto";
  if (want == "1" || want == "on") want = "auto";
  lp.dflash_auto = want == "auto";
  lp.dflash_off = want == "none" || want == "0" || want == "off" || (lp.dflash_auto && spec_off);
  lp.dflash_named = !lp.dflash_auto && !lp.dflash_off;
  slots = std::max(1, slots);
  // Clover: the 35B-A3B's DFlash2 drafter for its causal pathway (Clover::find_drafter), unless NI_CLOVER_DECODE keeps
  // its own decoding (self-speculative or block diffusion)
  const bool clover = Clover::is_model(model_dir);
  if (clover && Clover::decode_mode() != "auto" && Clover::decode_mode() != "dflash") lp.dflash_off = true;
  if (Dory::is_model(model_dir) || Flint::is_model(model_dir) || Hy4Flash::is_model(model_dir) ||
      Inkling2::is_model(model_dir)) {
    lp.dflash_off = true;  // no block drafter for Dory, Flint, Hy4-flash or Inkling-2
  } else if (NemotronH::is_model(model_dir)) {
    // the block drafter (LiLiCorr, DSpark) in the model's dflash/ folder (auto), or the one named
    if (!lp.dflash_off) {
      lp.dflash = lp.dflash_auto ? NhDrafter::find(model_dir) : want;
      if (!lp.dflash.empty()) {
        size_t per_slot = 0;
        lp.dflash_bytes = lp.dflash_found_bytes = NhDrafter::plan_bytes(lp.dflash, &per_slot) + 3 * per_slot * size_t(slots);
        if (lp.dflash_auto &&
            !conversation_fits(model_dir, context, slots, budget > lp.dflash_bytes ? budget - lp.dflash_bytes : 0)) {
          lp.dflash_left_out = lp.dflash;
          lp.dflash.clear();
          lp.dflash_bytes = 0;
        }
      }
    }
  } else if (!lp.dflash_off && Qwen4Exp::is_model(model_dir)) {
    // no block drafter binds to Qwen3.8-Flash-Next: one found (or named) is only reported, with a warning for one
    // that is on disk. A name that is not a folder is reported as a name, not as a find: a typo is the one input a
    // person types here, and "found" would be the opposite of true
    if (lp.dflash_auto) {
      lp.dflash_unbound = DFlash2::find(model_dir, Qwen35::read_config(model_dir));
    } else {
      struct stat st;
      lp.dflash_unbound = want;
      lp.dflash_unbound_missing = stat(want.c_str(), &st) != 0;
    }
  } else if (!lp.dflash_off) {
    lp.dflash = !lp.dflash_auto ? want
                : clover         ? Clover::find_drafter(model_dir)
                                 : DFlash2::find(model_dir, Qwen35::read_config(model_dir));
    if (!lp.dflash.empty()) {
      // auto: a drafter that would keep one conversation from its full context is left out (MTP or plain decoding
      // instead); the model with 1024-row prefill buffers, the slots' state, the Neural Engine split and one full
      // conversation come first
      const Qwen35Config dc = Qwen35::read_config(model_dir);
      const int block_rows =
          DFlash2::plan_block_rows(dc, slots, nullptr, DFlash2::tensor_path_ok(), DFlash2::multi_slot16_default());
      const Qwen35::MemPlan p = Qwen35::plan(model_dir, 1024, block_rows > DFlash2::kB);
      size_t per_slot = 0;  // the ring of the live state and of each of the slot's two checkpoints
      lp.dflash_bytes = lp.dflash_found_bytes =
          DFlash2::plan_bytes(lp.dflash, dc, p.head_row_bytes, &per_slot, nullptr, block_rows,
                              DFlash2::lanes_default(model_dir, dc)) +
          3 * per_slot * size_t(slots);
      if (lp.dflash_auto &&
          !conversation_fits(model_dir, context, slots, budget > lp.dflash_bytes ? budget - lp.dflash_bytes : 0)) {
        lp.dflash_left_out = lp.dflash;
        lp.dflash.clear();
        lp.dflash_bytes = 0;
      }
    }
  }
  const size_t left = budget > lp.dflash_bytes ? budget - lp.dflash_bytes : 0;
  lp.prefill_chunk = prefill_chunk > 0 ? prefill_chunk : auto_prefill_chunk(model_dir, context, slots, left);
  // A head whose peers take fewer rows a pass (`--split`, pair) plans no wider than they hold: a pass wider than a
  // stage's own chunk breaks the link (src/cluster/stage.cpp). The plan is kept whenever the peers hold it, so a default
  // stage changes nothing about a default plan; a wide default they cannot hold (the 4096-row ones, against a default
  // stage's 2112) falls back to this model's without-the-wide-default chunk, the same rows its shorter prefills run.
  if (prefill_chunk <= 0 && prefill_chunk_cap > 0 && lp.prefill_chunk > prefill_chunk_cap) {
    const int plain = std::min(auto_chunk(model_dir, context, slots, left, false), prefill_chunk_cap);
    logd("prefill chunk %d planned, the peers take %d a pass: %d rows", lp.prefill_chunk, prefill_chunk_cap, plain);
    lp.prefill_chunk = plain;
  }
  if (prefill_chunk <= 0) lp.prefill_narrow = prefill_narrow_chunk(model_dir, context, slots, left);
  return lp;
}

namespace {
std::string trim_slash(std::string p) {
  while (p.size() > 1 && p.back() == '/') p.pop_back();
  return p;
}
std::string base_name(const std::string& p) {
  const std::string t = trim_slash(p);
  return t.substr(t.find_last_of('/') + 1);
}
std::string parent_dir(const std::string& p) {
  const std::string t = trim_slash(p);
  const size_t k = t.find_last_of('/');
  return k == std::string::npos ? "" : t.substr(0, k);
}
}  // namespace

DrafterUse drafter_use(const DrafterFacts& f) {
  DrafterUse u;
  if (!f.loaded.empty()) {
    u.kind = f.loaded_kind;
    u.source = base_name(f.loaded);
    const std::string up = parent_dir(f.loaded), model = trim_slash(f.model_dir);
    u.reason = f.named                                                ? "named with --dflash"
               : up == model                                          ? "found in the model's folder"
               : up == parent_dir(model) || up == parent_dir(model) + "/drafters" ? "found beside the model"
                                                                      : "found in the drafters cache";
    return u;
  }
  // no block drafter decodes: the first reason that applies
  bool said = false;  // a named drafter's own wording, which already says it is not used
  if (!f.block_path && !f.unbound.empty()) {
    const std::string name = base_name(f.unbound);
    if (f.unbound_missing) {
      // only a named path is stat()ed, so this is a name and not a find: nothing is reported as found, and nothing is
      // warned about, because there is no drafter to warn about
      u.reason = name + " named with --dflash, but no such folder";
      said = true;
    } else if (f.named) {
      u.reason = name + " named with --dflash, but this model takes no block drafter";
      u.unused = name;  // on disk and ignored: the warning is the only line that says so
      said = true;
    } else {
      u.reason = name + " found, but this model takes no block drafter";
      u.unused = name;
    }
  } else if (!f.block_path) u.reason = "this model takes no block drafter";
  else if (f.off) u.reason = f.spec_off ? "--spec 0 turns drafting off" : "turned off with --dflash none or NI_DFLASH";
  // a drafter left out, or one whose format does not fit, already logs its own line with its size and tokens (the
  // engine's constructor): the warning is for a drafter nothing else mentions
  else if (!f.left_out.empty())
    u.reason = base_name(f.left_out) + " left out: it would keep a full-context conversation from fitting memory";
  else if (!f.unsupported.empty())
    u.reason = base_name(f.unsupported) + " does not fit this model's embedding and output layer format";
  else u.reason = "no matching drafter found";
  if (!f.block_path && f.named && !said) u.reason += ", --dflash ignored";
  if (f.mtp_depth > 0) {
    u.kind = "MTP";
    u.reason += ", MTP head drafts depth " + std::to_string(f.mtp_depth);
  } else {
    u.kind = "none";
    if (!f.self_drafts.empty()) u.reason += ", " + f.self_drafts + " only";
  }
  for (char& c : u.reason)  // a folder's name in it: the line's parser takes the last parenthesis as the reason's
    if (c == '(' || c == ')') c = c == '(' ? '[' : ']';
  return u;
}

std::string drafter_line(const DrafterUse& u) {
  return "drafter: " + u.kind + (u.source.empty() ? "" : " " + u.source) + " (" + u.reason + ")";
}

StartNeed start_need(const std::string& model_dir, const LoadPlan& lp, int prefill_chunk, int context, int slots,
                     size_t budget) {
  slots = std::max(1, slots);
  const int min_ctx = std::min(context, 8192);
  const MemPlan mp = model_plan(model_dir, prefill_chunk, budget, context, slots);
  // the group-slot reservation the store world pays (#628): a streamed Q2_0 pack whose predicted store stays
  // incomplete allocates it (init_store), so the start gate carries it; a complete store never groups and
  // never pays - 0 here, and the default-context ladder keeps its full rungs. 0 for every other model.
  const size_t gcharge = group_world_charge(mp, slots, context, budget);
  StartNeed n;
  n.bytes = mp.fixed(slots) + gcharge + lp.dflash_bytes + mp.kv_per_pos * size_t(min_ctx);
  n.weights = mp.weights;
  n.formats = mp.formats;
  char b[400];
  snprintf(b, sizeof b,
           "%d slot%s (weights %.1f GB, MTP head %.1f, DFlash2 drafter %.1f, buffers for %d-token prefill chunks %.1f, "
           "conversation state %.1f, KV cache for %d tokens %.1f)",
           slots, slots > 1 ? "s" : "", mp.weights / 1e9, mp.mtp / 1e9, lp.dflash_bytes / 1e9, prefill_chunk,
           (mp.activations + gcharge) / 1e9, slots * mp.slot_state / 1e9, min_ctx, mp.kv_per_pos * min_ctx / 1e9);
  n.parts = b;
  if (mp.store_keep) n.parts += ", plus " + std::to_string(mp.store_keep >> 20) + " MiB reserved by the expert store";
  return n;
}

StartPlan start_plan(const std::string& model_dir, const EngineOptions& opt, size_t budget) {
  StartPlan sp;
  sp.context = opt.context > 0 ? opt.context : default_context(model_dir, opt, budget);
  EngineOptions at = opt;
  at.context = sp.context;
  sp.slots = opt.slots > 0 ? opt.slots : auto_slots(model_dir, at, budget);
  sp.load = plan_load(model_dir, opt.dflash, opt.spec_depth == 0, sp.context, sp.slots, budget, opt.prefill_chunk,
                       opt.prefill_chunk_cap);
  sp.prefill_chunk = opt.prefill_chunk > 0 ? opt.prefill_chunk : sp.load.prefill_chunk;
  return sp;
}

int auto_slots(const std::string& model_dir, const EngineOptions& opt, size_t budget) {
  // Hy4-flash: one request at a time (its streamed experts' store is single-stream)
  if (Hy4Flash::is_model(model_dir)) return 1;
  try {
    // two slots that cannot even start where one can (fits_small): one
    const int start = std::min(opt.context, 8192);
    if (!fits_small(model_dir, start, 2, budget) && fits_small(model_dir, start, 1, budget)) return 1;
    const bool spec_off = opt.spec_depth == 0;
    const LoadPlan two = plan_load(model_dir, opt.dflash, spec_off, opt.context, 2, budget, opt.prefill_chunk);
    // the most slots up to kAutoSlots that cost nothing two slots have: the same decoding (a drafter two slots keep is
    // kept), the same prefill chunk, and one full --ctx conversation beside them
    for (int n = kAutoSlots; n > 2; --n) {
      const LoadPlan more = plan_load(model_dir, opt.dflash, spec_off, opt.context, n, budget, opt.prefill_chunk);
      if (more.dflash == two.dflash && more.prefill_chunk == two.prefill_chunk &&
          conversation_fits(model_dir, opt.context, n, budget > more.dflash_bytes ? budget - more.dflash_bytes : 0))
        return n;
    }
  } catch (const std::exception&) {  // headers that cannot be planned: the engine reports it when it loads them
  }
  return 2;
}

bool conversation_fits(const std::string& model_dir, int context, int slots, size_t budget) {
  const MemPlan p = model_plan(model_dir, 1024, budget, context);
  // + the group-slot reservation the load's store world pays (#628) - at this probe's 1024-row plan; the
  // engine's real gate (start_need) carries the started chunk's. 0 off a streamed Q2_0 pack, and 0 for one
  // whose predicted store is complete: an unpaid reservation must not shrink the default-context ladder.
  // Probing at 1024 does not under-reserve the budget. The live chunk is auto_prefill_chunk's bare return
  // (opts_.prefill_chunk -> Qwen4Exp tmax_), and alloc4_group/init_store charge group_slot_bytes(G, tmax_,
  // D, hc) there. Every auto_chunk return a streamed Q2_0 pack can reach gates that chunk's
  // group_world_charge inside budget - 2048 and room(2048)=2112 at the full context, the tattn Q2_0-wide
  // 4096, the fallback bare c <= 1024 at min(context, 8192) - and the two returns that omit the term
  // (NemotronH wide, 35B-A3B 4-bit wide) are non-streamed models whose group_world_charge is identically 0.
  // The probe draws its charge from the same planned_group_world the load's init_store uses, so it honors
  // the same NI_EXPERT_STORE pin and complete/incomplete world. So charge(tmax_) can exceed this probe's
  // charge(1024) only when tmax_ > 1024, by group_slot_bytes(G, tmax_ - 1024, D, hc) (linear in tmax_) - at
  // most 267,526,144 B (~0.2675 GB at G=4/D=2560/hc=4) on the default 2112 path, more on the non-default
  // tattn 4096 path - and only on a return that already verified fixed + ane + kv*context + charge(tmax_) <=
  // budget, so the budget holds; the fallback's bare c <= 1024 keeps charge(tmax_) <= charge(1024).
  // start_need is the hard startup gate (charge(tmax_) with min(context, 8192) KV); the full context's KV
  // grows lazily into the store's headroom, never stolen from the group slots (flash_next_model_budget
  // funds KV first).
  return p.fixed(std::max(1, slots)) + model_ane_bytes(model_dir, p) + p.kv_per_pos * size_t(context) +
             group_world_charge(p, std::max(1, slots), context, budget) <=
         budget;
}

bool small_start_fits(const std::string& model_dir, int context, int slots, size_t budget) {
  if (slots > 1) return false;
  const MemPlan p = model_plan(model_dir, auto_prefill_chunk(model_dir, context, 1, budget), budget, context);
  return p.fixed(1) + model_ane_bytes(model_dir, p) + p.kv_per_pos * size_t(context) +
             group_world_charge(p, 1, context, budget) <=
         budget;
}

int parse_context(const std::string& s, std::string* why) {
  std::string v;
  for (const char c : s) v += char(tolower(static_cast<unsigned char>(c)));
  if (v == "max") return kContextMax;
  size_t i = 0;
  long long n = 0, unit = 1;
  while (i < v.size() && isdigit(static_cast<unsigned char>(v[i])) && n <= INT_MAX) n = n * 10 + (v[i++] - '0');
  if (i > 0 && i + 1 == v.size() && (v[i] == 'k' || v[i] == 'm')) unit = v[i++] == 'k' ? 1024 : 1048576;
  if (i == 0 || i != v.size() || n < 1 || n * unit > INT_MAX) {
    if (why) *why = "--context takes tokens (131072), k or m of them (128k, 1m) or max, not \"" + s + "\"";
    return 0;
  }
  return int(n * unit);
}

int model_context_limit(const std::string& model_dir) {
  const auto jp = json_file(model_dir + "/config.json");
  const nlohmann::json& j = *jp;
  if (!j.is_object()) return 0;
  // the language model's config where it has one of its own (the Qwen3.5 family: text_config; Bolt: llm_config)
  static const nlohmann::json none;
  for (const char* field : {"max_position_embeddings", "model_max_length"}) {
    for (const char* k : {"text_config", "llm_config", ""}) {
      const nlohmann::json& c = !*k ? j : j.contains(k) ? j[k] : none;
      if (c.is_object() && c.contains(field) && c[field].is_number_integer()) {
        const long long n = c[field].get<long long>();
        return n > 0 ? int(std::min<long long>(n, INT_MAX)) : 0;
      }
    }
  }
  return 0;
}

int context_within_limit(const std::string& model_dir, int context) {
  const int limit = model_context_limit(model_dir);
  return limit > 0 ? std::min(context, limit) : context;
}

// The largest default context up to `top` that memory holds (see default_context); `want_slots` above 2: also one at
// which auto_slots still gives that many slots. `ref_ctx` above 0 (the context the old default took): a longer one
// also keeps the prefill chunk the plan has there (a smaller chunk is slower prefill, MoE most).
static int default_context_up_to(const std::string& model_dir, const EngineOptions& opt, size_t budget, int top,
                                 int want_slots, int ref_ctx, bool top_is_limit, ContextWhy* why) {
  const int floor = std::min(kMinDefaultContext, top);
  ContextWhy w = top_is_limit ? ContextWhy::kModelLimit : ContextWhy::kDefault;
  int c = top;
  try {
    const int slots = fit_slots(opt.slots);
    const bool spec_off = opt.spec_depth == 0;
    // the drafter the model has at 32K: a longer context by default never costs it
    const std::string keep = plan_load(model_dir, opt.dflash, spec_off, floor, slots, budget, opt.prefill_chunk).dflash;
    const int ref_chunk =
        ref_ctx > 0 && opt.prefill_chunk == 0
            ? plan_load(model_dir, opt.dflash, spec_off, ref_ctx, slots, budget, opt.prefill_chunk).prefill_chunk
            : 0;
    auto keeps = [&](int ctx) {
      const LoadPlan lp = plan_load(model_dir, opt.dflash, spec_off, ctx, slots, budget, opt.prefill_chunk);
      if (ctx > ref_ctx && lp.prefill_chunk < ref_chunk) return false;
      if (lp.dflash != keep ||
          !conversation_fits(model_dir, ctx, slots, budget > lp.dflash_bytes ? budget - lp.dflash_bytes : 0))
        return false;
      if (want_slots <= slots) return true;
      EngineOptions at = opt;  // the slots the engine will start with at this context
      at.context = ctx;
      return auto_slots(model_dir, at, budget) >= want_slots;
    };
    if (!keeps(top)) {
      // the largest 8K step between that does (a longer context only takes more): found by halving, a few plans
      int lo = floor / 8192, hi = (top - 1) / 8192;
      while (lo < hi) {
        const int mid = (lo + hi + 1) / 2;
        if (keeps(mid * 8192)) lo = mid;
        else hi = mid - 1;
      }
      c = std::max(floor, lo * 8192);
      w = keep.empty() ? ContextWhy::kMemory : ContextWhy::kMemoryWithDrafter;
      // a model one slot cannot hold even the floor's conversation in (fits_small): the largest it holds, in 8K steps
      // from 8K, in 1K steps below 8K (down to 4K)
      if (!fits_small(model_dir, floor, 1, budget)) {
        c = 8192;
        while (c + 8192 < floor && fits_small(model_dir, c + 8192, 1, budget)) c += 8192;
        while (c > 4096 && !fits_small(model_dir, c, 1, budget)) c -= 1024;
      }
    }
  } catch (const std::exception&) {  // headers that cannot be planned: the engine reports it when it loads them
    c = floor;
    w = ContextWhy::kMemory;  // (not "all the model takes": nothing was planned)
  }
  if (why) *why = w;
  return c;
}

int default_context(const std::string& model_dir, const EngineOptions& opt, size_t budget, ContextWhy* why) {
  const int limit = model_context_limit(model_dir);
  // the model's own limit where it states one (256K, 1M), else kDefaultContext: memory then takes it down
  const int top = limit > 0 ? limit : kDefaultContext;
  int want = fit_slots(opt.slots);  // (explicit --slots: nothing to keep, the check is skipped)
  int old_c = 0;
  if (top > kDefaultContext) {
    // A context past 128K must not cost what the 128K default had: the slots (auto_slots gives 3 or 4 only where a full
    // conversation also fits beside them; without --slots) and the prefill chunk (without --prefill-chunk). Both are
    // kept, and so is that context itself as the least.
    old_c = default_context_up_to(model_dir, opt, budget, kDefaultContext, want, 0, false, nullptr);
    if (opt.slots == 0) {
      EngineOptions at = opt;
      at.context = old_c;
      want = auto_slots(model_dir, at, budget);
    }
  }
  ContextWhy w;
  int c = default_context_up_to(model_dir, opt, budget, top, want, old_c, limit > 0, &w);
  if (c < old_c) c = old_c, w = ContextWhy::kMemory;  // never less than the default before
  if (why) *why = w;
  return c;
}

int variant_fits(const hub::ModelRef& ref, const EngineOptions& opt, size_t budget) {
  try {
    FatalRecovery recover;  // a pin too small for this variant must not end a scan of the catalog
    const std::string dir = hub::plan_dir(ref);
    if (dir.empty()) return -1;
    // a context past the model's own limit is planned at the limit, as the server would run it
    const int ctx = context_within_limit(dir, opt.context);
    // An implicit catalog choice should still prefer its resident fallback to downloading a larger
    // affine pack to stream. A named variant, repo or directory uses the full placement policy.
    if (!ref.variant_given && ref.model && !ref.model->fallbacks.empty() && Qwen4Exp::is_model(dir)) {
      const auto m = header_plan(dir, opt.slots > 1 ? 1024 : 256);
      if (m.affine.slot && m.fixed(std::max(1, opt.slots)) + m.kv_per_pos * size_t(ctx) > budget) return 0;
    }
    // as the engine starts it: with one slot and smaller prefill chunks where nothing else holds the conversation
    const bool small = !conversation_fits(dir, ctx, fit_slots(opt.slots), budget);
    if (small && !small_start_fits(dir, ctx, opt.slots, budget)) return 0;
    const LoadPlan lp = plan_load(dir, opt.dflash, opt.spec_depth == 0, ctx, small ? 1 : fit_slots(opt.slots), budget,
                                  opt.prefill_chunk);
    return lp.dflash_left_out.empty() ? 1 : 0;
  } catch (const std::exception&) {  // headers that cannot be planned (a damaged download): unknown
    return -1;
  }
}

hub::ModelRef pick_variant(const hub::CatalogModel& m, const EngineOptions& opt, size_t budget, bool* fits) {
  std::vector<std::string> order{m.default_variant};
  order.insert(order.end(), m.fallbacks.begin(), m.fallbacks.end());
  hub::ModelRef smallest, downloaded, present;
  bool planned = false;
  for (const std::string& v : order) {
    hub::ModelRef r = hub::resolve(m.name + ":" + v);
    r.variant_given = false;
    const int f = variant_fits(r, opt, budget);
    if (f == 1) {
      if (fits) *fits = true;
      return r;
    }
    if (f == 0) smallest = r, planned = true;
    if (downloaded.dir.empty() && hub::is_current(r)) downloaded = r;
    struct stat st;
    if (present.dir.empty() && stat(r.dir.c_str(), &st) == 0) present = r;  // a download to finish
  }
  if (fits) *fits = false;
  if (planned) return smallest;
  if (!downloaded.dir.empty()) return downloaded;
  if (!present.dir.empty()) return present;
  return hub::resolve(m.name);
}

// Commits a chunk that runs a GPU + Neural Engine split and waits for it. A split job that never reports would keep
// the GPU waiting on its event (each job has a 2 s watchdog; this bounds the whole chunk as a last resort): the split
// is given up, the GPU's waits are released, and ane_finish_chunk() then reruns the chunk on the GPU alone.
// `NI_ANE_SPLIT_WAIT_MS` (default 60000) is that bound: a test shortens it (NI_ANE_FAULT, tests/test_ane_split_abort.py)
// rather than wait out a real wedge.
void Engine::wait_split(Encoder& e) {
  e.commit();
  const char* v = getenv("NI_ANE_SPLIT_WAIT_MS");
  const int wait_ms = v && atoi(v) > 0 ? atoi(v) : 60000;
  if (!e.wait_for(wait_ms)) {
    // the shipped 60000 keeps the log line it has always had: "in 60 s"
    const std::string bound = wait_ms % 1000 == 0 ? std::to_string(wait_ms / 1000) + " s"
                                                  : std::to_string(wait_ms) + " ms";
    logi("NI_ANE: a split prefill chunk has not finished in %s; giving up the Neural Engine split", bound.c_str());
    model_->ane_abort("a split chunk did not finish within " + bound);
  }
  e.wait();
}

void Engine::drop_slot(Slot& slot) {
  model_->drop_kv(*slot.seq);
  note_kv(slot);
  slot_pos_[&slot - slots_.data()].store(0, std::memory_order_relaxed);  // (its tokens are cleared below)
  model_->reset(*slot.seq);  // nothing in flight uses it: other slots are idle, this one's request has not started
  slot.tokens.clear();
  slot.img_spans.clear();
  slot.img_digests.clear();
  slot.turns = 0;
  slot.done_at = 0;
  slot.key.clear();
  for (auto& c : slot.ckpts) {
    c.pos = -1;
    c.query = false;
  }
  ++slot.gen;  // an idle history prefill for it gives up
  slot.fills.clear();
  slot.live_ok = false;
  slot.disk_read_bytes = 0;
  slot.disk_version = ++slot.version;  // (nothing left to save)
}

bool Engine::reserve_kv(Slot& slot, int need, bool started) {
  struct Note {  // (every return: the capacity it left, for view())
    Engine& en;
    const Slot& s;
    ~Note() { en.note_kv(s); }
  } note{*this, slot};
  Seq& s = *slot.seq;
  if (model_->reserve(s, need)) return true;
  if (vision_ && vision_->release(false) && model_->reserve(s, need)) return true;  // earlier requests' image embeddings
  // other slots' caches: idle ones (least recently used first), then those of requests waiting for memory before
  // their prefill, the newest first (a busy slot's cache is otherwise its request's)
  std::vector<Slot*> idle, waiting;
  for (auto& o : slots_) {
    if (&o == &slot || o.seq->cap == 0) continue;
    if (!o.busy) idle.push_back(&o);
    else if (o.mem_wait == Slot::MemWait::before_prefill && (started || o.arrival > slot.arrival)) waiting.push_back(&o);
  }
  std::sort(idle.begin(), idle.end(), [](const Slot* a, const Slot* b) { return a->last_used < b->last_used; });
  std::sort(waiting.begin(), waiting.end(), [](const Slot* a, const Slot* b) { return a->arrival > b->arrival; });
  for (Slot* o : idle) {
    logi("memory: dropping the KV cache of slot %d (%d tokens cached) for a %d-token context in slot %d",
         int(o - slots_.data()), int(o->tokens.size()), need, int(&slot - slots_.data()));
    if (!started) disk_leaving(*o, 0);  // to the SSD first (not between decode cycles: the write-behind has it there)
    drop_slot(*o);
    if (model_->reserve(s, need)) return true;
  }
  for (Slot* o : waiting) {
    logi("memory: dropping the KV cache of slot %d (%d tokens cached; its request waits for memory and will read its "
         "prompt from the start) for a %d-token context in slot %d", int(o - slots_.data()), int(o->tokens.size()), need,
         int(&slot - slots_.data()));
    drop_slot(*o);
    if (model_->reserve(s, need)) return true;
  }
  // last: the Neural Engine split's surfaces and its rerun checkpoint (the prefill then runs on the GPU alone)
  if (model_->ane_release()) {
    if (ane_ck_) {
      for (auto* v : {&ane_ck_->conv, &ane_ck_->rec})
        for (auto& b : *v) Gpu::get().release(b);
      ane_ck_.reset();
    }
    if (model_->reserve(s, need)) return true;
  }
  if (vision_ && vision_->release(true) && model_->reserve(s, need)) return true;  // the image encoder's weights
  return false;
}

bool Engine::reserve_kv_wait(Slot& slot, int need, const std::function<bool()>& cancelled, bool started) {
  if (reserve_kv(slot, need, started)) return true;
  // The memory is the other requests' (their KV caches). Wait while one of them runs (it ends, or takes the caches
  // of requests waiting before their prefill and goes on); before the prefill also while a started request waits
  // (one of those gives up when nothing runs) or an earlier one does (it comes first and may take this cache). So
  // something always runs or gives up, and a request before its prefill gives up only when its prompt does not fit
  // even alone: every other request in flight is a later one waiting, whose cache it took.
  bool logged = false;
  for (;;) {
    int running = 0, started_waiting = 0, earlier_waiting = 0;
    for (const Slot& o : slots_) {
      if (&o == &slot || !o.busy) continue;
      if (o.mem_wait == Slot::MemWait::none) ++running;
      else if (o.mem_wait == Slot::MemWait::growth) ++started_waiting;
      else if (o.arrival < slot.arrival) ++earlier_waiting;
    }
    if (!(running > 0 || (!started && (started_waiting > 0 || earlier_waiting > 0)))) return false;
    if (!logged)
      logi("memory: slot %d waits for a %d-token KV cache%s until other requests in flight end (%d running, %d waiting "
           "for memory)", int(&slot - slots_.data()), need, started ? " to go on" : " before its prefill", running,
           active_ - 1 - running);
    logged = true;
    if (cancelled && cancelled()) return false;
    slot.mem_wait = started ? Slot::MemWait::growth : Slot::MemWait::before_prefill;
    // nothing runs now: the waiting requests decide again (a started one takes this cache or gives up, an earlier
    // one takes it or finds its prompt too long), else none of them would see an event
    if (running == 0) turn_.notify();
    turn_.wait_event(turn_.events(), cancelled);
    check_healthy();
    slot.mem_wait = Slot::MemWait::none;
    if (reserve_kv(slot, need, started)) return true;
  }
}

void Engine::verify_masks(const GrammarMatcher& gm, const GrammarState& at, Seq& s, int P, int rows, const int* parent,
                          int live) {
  uint32_t* const mw = s.mask.as<uint32_t>();
  const size_t W = size_t(s.mask_words);
  thread_local std::vector<GrammarState> st;
  thread_local std::vector<char> ok;
  st.resize(size_t(rows));
  ok.assign(size_t(rows), 0);
  st[0] = at;
  ok[0] = 1;
  gm.fill_mask(at, mw);
  const int* tk = s.tokens();
  for (int r = 1; r < rows; ++r) {
    const int par = parent ? parent[r] : r - 1;
    if (r < live && par >= 0 && par < r && ok[size_t(par)]) {
      st[size_t(r)] = st[size_t(par)];
      ok[size_t(r)] = gm.advance(st[size_t(r)], tk[P + r]);
    }
    if (ok[size_t(r)]) gm.fill_mask(st[size_t(r)], mw + size_t(r) * W);
    else memset(mw + size_t(r) * W, 0xff, W * 4);
  }
}

void Engine::member_masks(const BatchJob& j, int P, int rows) {
  Seq& s = *j.slot->seq;
  think_member_masks(
      j.gm && *j.g_on, [&] { verify_masks(*j.gm, *j.gst, s, P, rows, nullptr, rows); }, j.tc, s.mask.as<uint32_t>(),
      size_t(s.mask_words), s.tokens(), P, rows);
}

// ---- batched decode ----

int Engine::batch_rows(int n) const {
  // NI_BATCH: 0 = requests take turns, 1 = batched with every drafter; unset: batched for the drafters listed at batch_measured_
  static const int mode = [] {
    const char* v = getenv("NI_BATCH");
    return v && *v ? atoi(v) : -1;
  }();
  if (mode == 0 || n < 2 || n > 8 || (!dfl_ && !lili_) || (mode < 0 && !batch_measured_)) return 0;
  // a 16-row drafting block has no batched cycle: it drafts a depth-15 lattice with the pair kernel, and the batch loop
  // drafts 7-token chains (encode_draft with tree = false), so the requests take turns instead
  // (a drafter loaded with 16 rows that a long prompt narrowed to 8, set_block, keeps that: its other requests draft 16)
  if (dfl_ && (dfl_->block() > DFlash2::kB || dfl_->narrow_ok())) return 0;
  // NI_BATCH_ROWS="n:rows,...": rows per member for n members (0: take turns)
  static const std::vector<int> env = [] {
    std::vector<int> t(9, -1);
    const char* v = getenv("NI_BATCH_ROWS");
    for (const char* p = v; p && *p;) {
      char* end = nullptr;
      const long k = strtol(p, &end, 10);
      if (end == p || *end != ':') break;
      const long r = strtol(end + 1, &end, 10);
      if (k >= 2 && k <= 8 && r >= 0 && r <= 8) t[size_t(k)] = int(r);
      p = *end == ',' ? end + 1 : end;
    }
    return t;
  }();
  int rows = env[size_t(n)];
  // KFlash's batch budget (DFlash2 drafters, 2 .. 4 members; NI_BATCH_KF=0 keeps the table below): each cycle, the rows
  // of one verify pass in all and which member gets them, from the members' calibrated drafts and this Mac's measured
  // cost of a batched cycle (KfBatch). Against the table on the M4 Pro (same streams, interleaved): 3 at once 35B
  // +16-20%, 27B +14-22% (it batched them instead of taking turns: 8 rows in all instead of 2 each); 2 and 4 at once
  // within -2 .. +4%
  static const bool kf = [] {
    const char* v = getenv("NI_BATCH_KF");
    return !(v && *v) || atoi(v) != 0;
  }();
  if (rows < 0 && kf && dfl_ && dfl_->batch_budget() && n <= KfBatch::kMembers) return kBatchBudget;
  if (rows < 0) {
    // As measured on the M4 Pro (MacBook Pro, 48 GB), 512-token greedy replies to code prompts, tok/s in all against
    // the requests taking turns (bench/batch/concurrency.py streams):
    // - Qwen3.6 35B-A3B 4-bit (DFlash2, MoE): 2 at once 4 rows each (the anchor + 3 drafts) 197 against 155 (2 rows
    //   each 153, plain 130); 3 at once 2 rows each 184 against 149 (plain 166); 4 at once 2 rows each 202 against 158
    //   (plain 199)
    // - Qwen3.8 27B 4-bit (DFlash2, dense): 2 at once 4 rows each 61-65 against 57-59 (2 rows each 41, plain 28); 3 at
    //   once 2 rows each 52-54 against 56: the requests take turns; 4 at once 2 rows each 63-65 against 55-56 (plain 51)
    // - Nemotron 3.5 Bolt, NVIDIA 24 GB (LiLiCorr): 2 at once 4 rows each 76.6 against 62.6 (2 rows each 55.5, plain
    //   47.2); 3 at once 2 rows each 64.4 against 62.8 (plain 62.5); 4 at once plain 74.6 against 61.7 (2 rows each 70.0)
    // More members (--slots above 4, not measured): plain rows.
    static constexpr int moe[5] = {0, 0, 4, 2, 2}, dense[5] = {0, 0, 4, 0, 2}, lili[5] = {0, 0, 4, 2, 1};
    const int* t = dfl_ ? (q35_->config().moe ? moe : dense) : lili;
    rows = n <= 4 ? t[n] : 1;
  }
  if (rows > 0 && n * rows > 8) rows = 8 / n;
  return rows;
}

bool Engine::batch_wanted() const {
  if (!dfl_ && !lili_) return false;
  int n = 0;  // requests decoding (not waiting for memory)
  for (const Slot& o : slots_) n += o.busy && o.decoding && o.mem_wait == Slot::MemWait::none;
  // join the running batch: it is to take every decoding request (its runner waits for them when fewer rows do not
  // pay, as 2 of 3 requests might not)
  if (batch_runner_) return batch_rows(std::min(std::max(n, int(batch_.size()) + 1), 8)) > 0;
  if (now_ms() < batch_backoff_) return false;
  return n >= 2 && batch_rows(std::min(n, 8)) > 0;
}

#ifdef NI_PIPELINE_TEST
void pipeline_test_leave();
#endif
void Engine::batch_leave(BatchJob& j, BatchJob::State st) {
  // its staged rows into its drafter's ring: the ring holds every row before j.P again, as its own loop expects
  const bool staged = dfl_ ? j.slot->dseq->staged > 0 : lili_ && j.slot->lseq->staged > 0;
  if (staged) {
#ifdef NI_PIPELINE_TEST
    pipeline_test_leave();
#endif
    auto e = Gpu::get().begin();
    if (dfl_) dfl_->encode_commit_staged(*e, *j.slot->dseq);
    else lili_->encode_commit_staged(*e, *j.slot->lseq);
    e->commit_and_wait();
  }
  // Keep the job visible to error cleanup until its staged rows have committed.
  batch_.erase(std::remove(batch_.begin(), batch_.end(), &j), batch_.end());
  if (st == BatchJob::State::done) j.slot->decoding = false;  // (no batch waits for it any more)
  {
    std::lock_guard<std::mutex> lk(bmu_);
    j.state = st;
  }
  bcv_.notify_all();
}

bool Engine::join_batch(BatchJob& job) try {
  batch_.push_back(&job);
  turn_.notify();  // a runner waiting for its members
  if (!batch_runner_) {
    batch_runner_ = true;
    job.runner = true;
  }
  for (;;) {
    if (job.runner && job.state == BatchJob::State::active) run_batch(job);
    if (job.state != BatchJob::State::active) break;
    // a member: its cycles run in the runner's passes; it waits, without the turn, until it is done, returned or runs
    // the batch itself
    turn_.unlock();
    {
      std::unique_lock<std::mutex> lk(bmu_);
      bcv_.wait(lk, [&] { return job.state != BatchJob::State::active || job.runner; });
    }
    turn_.lock();
    check_healthy();
  }
  return job.state == BatchJob::State::done;
} catch (...) {
  // In particular, the runner's stack job must leave batch_ before unwinding
  // to chat(), whose recovery guard drains submitted work under the turn.
  if (auto* s = Gpu::PipelineRecovery::current(); s && s->failed) abandon_batch();
  throw;
}

void Engine::run_batch(BatchJob& me) {
  double t_wait = -1;  // waiting for the members to come since
  while (me.state == BatchJob::State::active) {
    const int n = int(batch_.size());
    const int rows = n >= 2 ? batch_rows(n) : 0;
    if (rows == 0) {
      // the other decoding requests join at their next cycle boundary: wait for them (without the turn), up to a second
      int dec = 0;
      for (const Slot& o : slots_) dec += o.busy && o.decoding && o.mem_wait == Slot::MemWait::none;
      if (dec > n && batch_rows(std::min(dec, 8)) > 0 && (t_wait < 0 || now_ms() - t_wait < 1000)) {
        if (t_wait < 0) t_wait = now_ms();
        const double t0 = t_wait;
        turn_.wait_event(turn_.events(), [t0] { return now_ms() - t0 >= 1000; });
        check_healthy();
        continue;
      }
      if (t_wait >= 0 && now_ms() - t_wait >= 1000) batch_backoff_ = now_ms() + 2000;  // they did not come
      for (BatchJob* j : std::vector<BatchJob*>(batch_)) batch_leave(*j, BatchJob::State::returned);
      break;
    }
    t_wait = -1;
    // KV room for the cycle, as each member's own loop grows it; a member that cannot have it goes back to its loop
    // (which waits for the memory, or ends at the context's limit)
    for (BatchJob* j : std::vector<BatchJob*>(batch_)) {
      Seq& s = *j->slot->seq;
      const int need = std::min(s.limit, j->P + 8 + 8 + 8 + 3);
      if (j->P + 8 + 8 + 2 >= s.limit || (need > s.cap && !reserve_kv(*j->slot, need, true)))
        batch_leave(*j, BatchJob::State::returned);
    }
    if (me.state != BatchJob::State::active) break;
    const int m = int(batch_.size());
    if (m < 2 || batch_rows(m) == 0) continue;
    // plain rows run pipelined (NI_BATCH_PIPE=0: one pass at a time; also with NI_TRACE_TOKENS, which reads the
    // logits of each pass after it)
    static const bool pipe = [] {
      const char* v = getenv("NI_BATCH_PIPE");
      return !(v && v[0] == '0') && !(getenv("NI_TRACE_TOKENS") && *getenv("NI_TRACE_TOKENS"));
    }();
    if (batch_rows(m) == 1 && pipe) batch_plain_run();
    else batch_cycle(batch_rows(m));
    for (BatchJob* j : std::vector<BatchJob*>(batch_))
      if (j->stopped) batch_leave(*j, BatchJob::State::done);
    if (me.state != BatchJob::State::active) break;
    if (contended()) {  // between cycles: other requests' turns (prefill chunks, a member's end, a request joining)
      turn_.unlock();
      turn_.lock();
      check_healthy();
    }
  }
  // this member left: another one runs the batch, or the last one goes back to its own loop
  if (batch_.size() < 2) {
    batch_stats();
    if (dfl_ && dfl_->batch_budget() && dfl_->batch_budget()->cycles() > 0) {
      logi("%s", dfl_->batch_budget()->summary().c_str());
      dfl_->batch_budget()->save(KfBatch::kSaveEvery);
    }
  }
  batch_runner_ = false;
  if (batch_.size() >= 2) {
    BatchJob* next = batch_.front();
    {
      std::lock_guard<std::mutex> lk(bmu_);
      next->runner = true;
    }
    batch_runner_ = true;
    bcv_.notify_all();
  } else if (batch_.size() == 1) {
    batch_leave(*batch_.front(), BatchJob::State::returned);
  }
}

#ifdef NI_PIPELINE_TEST
void pipeline_test_batch();
#endif
void Engine::batch_cycle(int rows) {
  Gpu& g = Gpu::get();
  const double t_cycle = now_ms();
  // KFlash's batch budget (DFlash2): every member drafts its chain, then the budget chooses the rows each verifies
  const bool kfb = rows == kBatchBudget && dfl_ && dfl_->batch_budget();
  if (rows == kBatchBudget && !kfb) rows = std::max(1, 8 / int(batch_.size()));  // (not reached: the budget is DFlash2's)
  const int k = kfb ? DFlash2::kB - 1 : rows - 1;  // drafted tokens per member
  const std::vector<BatchJob*> jobs = batch_;
  const size_t nj = jobs.size();
  std::vector<int> kv(nj, k);  // drafts each member verifies (its rows: kv + 1)
  // Two command buffers, as a single request's cycle: the first (each member's staged rows into its drafter's ring
  // before its draft or when its stage is full, then its draft) starts on the GPU while the host encodes the second,
  // one pass over every row (under the budget the second is encoded once the first is done: its rows follow the drafts)
  const SamplingParams greedy;
  auto e1 = g.begin();
  bool e1_work = false;
  // grouped: the members' per-sequence dispatches of a stage run side by side (encode_verify_multi groups them)
  auto e2 = g.begin_grouped();
  // DFlash2, sampled requests (T > 0): the walk samples their drafts and the exact speculative acceptance (as a single
  // request's cycle) keeps them; greedy requests keep a draft while it equals the verify's argmax
  const bool exact = [] {
    const char* v = getenv("NI_BATCH_EXACT");
    return !(v && v[0] == '0');
  }();
  std::vector<KfBatch::Member> mem(kfb ? nj : 0);
  // structured output: a masked member's rows (its own, kv[i] + 1) wait for their masks, which the host computes from
  // its drafts once the drafting command buffer is done, while the verify's layers run; one signal for all of them.
  // Flags as the verify was encoded (a member's </think> in this cycle turns its grammar on for the next).
  uint64_t pending = 0;
  std::vector<char> gmask(nj, 0);
  if (dfl_) {
    for (BatchJob* j : jobs) {
      Slot& sl = *j->slot;
      DFlashSeq& d = *sl.dseq;
      dfl_->stage_init(d);
      if (d.staged > 0 && (k > 0 || d.staged == dfl_->block())) dfl_->encode_commit_staged(*e1, d), e1_work = true;
      if (k > 0) {
        const bool sampled = exact && j->sp.temperature > 0;
        dfl_->encode_draft(*e1, *sl.seq, d, j->P, sampled ? j->sp : greedy);
        if (sampled) dfl_->encode_save_walk(*e1, d);
        if (kfb) dfl_->encode_save_scores(*e1, d);
        e1_work = true;
      }
    }
    if (kfb) {
      // the budget's input, once the drafting passes are done: per member and draft position the largest of the 16
      // candidates' probabilities under the walk's scores (a greedy walk's own draft; a sampled member's does not move
      // it), and which calibration it takes (exact speculative sampling: the budget's own)
      e1->commit();
      e1->wait();
      for (size_t i = 0; i < nj; ++i) {
        const float* S = jobs[i]->slot->dseq->scores();
        for (int p = 0; p < KfBatch::kDrafts; ++p) {
          float mx = -INFINITY;
          for (int c = 0; c < DFlash2::kTopK; ++c) mx = std::max(mx, S[p * DFlash2::kTopK + c]);
          double z = 0;
          for (int c = 0; c < DFlash2::kTopK; ++c) z += std::exp(double(S[p * DFlash2::kTopK + c] - mx));
          mem[i].lc[p] = std::isfinite(mx) && z >= 1.0 ? float(-std::log(z)) : -30.0f;
        }
        mem[i].sampled = exact && jobs[i]->sp.temperature > 0;
        mem[i].masked = jobs[i]->masked();
      }
      dfl_->batch_budget()->plan(mem.data(), int(nj), dfl_->budget(), kv.data());
    } else if (e1_work) {
      e1->commit();
    }
    std::vector<Qwen35::VerifyGroup> groups;
    for (size_t i = 0; i < nj; ++i) {
      Slot& sl = *jobs[i]->slot;
      groups.push_back(Qwen35::VerifyGroup{sl.seq.get(), jobs[i]->P, kv[i] + 1, jobs[i]->sp, &sl.dseq->stage_hook,
                                           k > 0 ? 0 : sl.dseq->staged});
      // a masked member's masks: its anchor row's (alone when the budget gave it no draft) and its drafts' rows
      if (jobs[i]->masked()) {
        gmask[i] = 1;
        if (!pending) {
          if (!mask_event_) mask_event_ = g.new_shared_event();
          pending = ++mask_value_;
        }
        sl.seq->mask_rows = kv[i] + 1;
        sl.seq->mask_event = mask_event_;
        sl.seq->mask_value = pending;
      }
    }
    // (under the budget the GPU is idle until the pass's first layer is committed: it goes at once)
    q35_->encode_verify_multi(*e2, groups, kfb ? 1 : 0);
    for (BatchJob* j : jobs) j->slot->seq->mask_rows = 0, j->slot->seq->mask_event = nullptr;
    if (k > 0 && exact) {  // the sampled members' acceptance (stage-1 candidates per row: as the pass made them)
      uint32_t Kmax = 1;
      for (const auto& gr : groups)
        Kmax = std::max(Kmax, topk_k(gr.sp));
      const uint32_t n = topk_lists(uint32_t(model_->vocab()), Kmax) * Kmax;
      int r0 = 0;
      for (size_t i = 0; i < nj; ++i) {
        BatchJob* j = jobs[i];
        if (j->sp.temperature > 0 && kv[i] > 0)
          dfl_->encode_accept_rows(*e2, *j->slot->seq, *j->slot->dseq, j->P, kv[i], j->sp, r0, n);
        r0 += kv[i] + 1;
      }
    }
  } else {
    std::vector<NemotronH::VerifyGroup> groups;
    for (BatchJob* j : jobs) {
      Slot& sl = *j->slot;
      LiliSeq& l = *sl.lseq;
      lili_->stage_init(l);
      if (l.staged > 0 && (k > 0 || l.staged == NhDrafter::kB)) lili_->encode_commit_staged(*e1, l), e1_work = true;
      if (k > 0) lili_->encode_draft(*e1, *sl.seq, l, j->P), e1_work = true;
      groups.push_back(NemotronH::VerifyGroup{sl.seq.get(), j->P, rows, j->sp, &l.stage_hook, k > 0 ? 0 : l.staged});
    }
    if (e1_work) e1->commit();
    nh_->encode_verify_multi(*e2, groups);  // (no member is masked: a Nemotron-H reply under a grammar is not batched)
  }
#ifdef NI_PIPELINE_TEST
  pipeline_test_batch();  // e1 may already be submitted; e2 is still uncommitted
#endif
  e2->commit();
  if (pending) {
    if (e1_work && !kfb) e1->wait();  // (under the budget it was waited for before the plan)
    for (size_t i = 0; i < nj; ++i)
      if (gmask[i]) member_masks(*jobs[i], jobs[i]->P, kv[i] + 1);
    Gpu::signal_event_cpu(mask_event_, pending);
  }
  e2->wait();
  bstat_gpu_ += e2->gpu_ms() + (e1_work ? e1->gpu_ms() : 0.0);
  if (e1_work && k > 0) {  // the GPU's idle time between the drafting passes and the verify
    bstat_gap_ += std::max(0.0, e2->gpu_start_host_ms() - e1->gpu_end_host_ms());
    ++bstat_drafted_;
  }
  const int* samp = dfl_ ? q35_->samples() : nh_->samples();
  std::vector<int> acc(nj, 0);
  int r0 = 0;
  for (size_t i = 0; i < nj; ++i) {
    BatchJob* j = jobs[i];
    Seq& s = *j->slot->seq;
    int* tk = s.tokens();
    const int kj = kv[i];
    int a = 0;  // drafts kept: while each equals the sample of the row before it
    if (dfl_ && kj > 0 && exact && j->sp.temperature > 0) {
      a = j->slot->dseq->accepted();  // (the acceptance wrote the token after them)
    } else {
      while (a < kj && samp[r0 + a] == tk[j->P + 1 + a]) ++a;
      tk[j->P + 1 + a] = samp[r0 + a];  // the sample after them
    }
    acc[i] = a;
    int m = 0;  // rows fed: the anchor and the kept drafts, up to where the request stops
    bool go = true;
    while (m < a + 1) {
      ++m;
      if (!(*j->handle)(tk[j->P + m])) {
        go = false;
        break;
      }
    }
    if (dfl_) {
      q35_->commit_rows(s, m);
      DFlashSeq& d = *j->slot->dseq;
      d.staged = k > 0 ? m : d.staged + 1;  // their captures: positions P .. P + m - 1
    } else {
      nh_->commit_rows(s, m);
      LiliSeq& l = *j->slot->lseq;
      l.staged = k > 0 ? m : l.staged + 1;
    }
    j->P += m;
    ++j->cycles;
    j->tokens += m;
    if (k > 0) {
      ++spec_cycles_;
      spec_accepted_ += m;
    }
    (*j->cycle_done)(m);
    if (j->trace) {
      const float* lg = dfl_ ? q35_->logits() : nh_->logits();
      (*j->trace)(lg + size_t(r0) * size_t(model_->vocab()), m, tk + j->P - m + 1);
    }
    if (!go) j->stopped = true;
    r0 += kj + 1;
    bstat_rows_ += kj + 1;
  }
  // the budget reads the cycle's outcome (each member's verified and accepted drafts) and its GPU time: the drafting
  // passes' command buffer and the verify's, as a single request's KFlash cycle is measured
  if (kfb) dfl_->batch_budget()->observe(mem.data(), int(nj), kv.data(), acc.data(), e1->gpu_ms() + e2->gpu_ms(),
                                         dfl_->budget());
  ++bstat_cycles_;
  bstat_wall_ += now_ms() - t_cycle;
  if (bstat_cycles_ >= 200) batch_stats();
}

// Each row is its member's anchor, kept whatever its sample (commit_rows(s, 1) as each pass is encoded); the pass after
// a member's last token was planned before the host read that token: its row is dropped (commit_rows(s, 0)), as the
// staging of its capture. Returns after 8 passes (a drafter's stage holds 8 rows), a member's stop, or when another
// request waits for the GPU; nothing is in flight then.
void Engine::batch_plain_run() {
  Gpu& g = Gpu::get();
  const double t_run = now_ms();
  const std::vector<BatchJob*> jobs = batch_;
  const size_t n = jobs.size();
  {  // the stages take up to 8 rows: earlier rows into the rings first
    auto e1 = g.begin();
    bool any = false;
    for (BatchJob* j : jobs) {
      if (dfl_) {
        DFlashSeq& d = *j->slot->dseq;
        dfl_->stage_init(d);
        if (d.staged > 0) dfl_->encode_commit_staged(*e1, d), any = true;
      } else {
        LiliSeq& l = *j->slot->lseq;
        lili_->stage_init(l);
        if (l.staged > 0) lili_->encode_commit_staged(*e1, l), any = true;
      }
    }
    if (any) e1->commit();
  }
  std::vector<int> base(n), stop_at(n, -1);
  for (size_t i = 0; i < n; ++i) base[i] = jobs[i]->P;
  // structured output: a pass's masked rows wait for their masks, which the host computes once the pass before it has
  // given each masked member's token (its state after it), one signal per pass
  // (mk: the members a pass was encoded masked, as masked() said then: a thinking budget may end before its masks)
  uint64_t pv[8] = {};
  std::vector<uint8_t> mk(8 * n, 0);
  auto masks = [&](int c) {
    if (!pv[c]) return;
    for (size_t i = 0; i < n; ++i) {
      if (!mk[size_t(c) * n + i]) continue;
      Seq& sq = *jobs[i]->slot->seq;
      if (stop_at[i] < 0) member_masks(*jobs[i], base[i] + c, 1);
      else memset(sq.mask.ptr(), 0xff, size_t(sq.mask_words) * 4);  // (a stopped member's row: not used)
    }
    Gpu::signal_event_cpu(mask_event_, pv[c]);
  };
  auto encode = [&](int c) {  // pass c: row base + c of every member, its capture to stage row c
    for (size_t i = 0; i < n; ++i)
      if (jobs[i]->masked()) {
        mk[size_t(c) * n + i] = 1;
        if (!pv[c]) {
          if (!mask_event_) mask_event_ = g.new_shared_event();
          pv[c] = ++mask_value_;
        }
        Seq& sq = *jobs[i]->slot->seq;
        sq.mask_rows = 1;
        sq.mask_event = mask_event_;
        sq.mask_value = pv[c];
      }
    auto e = g.begin_grouped();
    if (dfl_) {
      std::vector<Qwen35::VerifyGroup> gr;
      for (size_t i = 0; i < n; ++i) {
        Slot& sl = *jobs[i]->slot;
        Qwen35::VerifyGroup v{sl.seq.get(), base[i] + c, 1, jobs[i]->sp, &sl.dseq->stage_hook, c};
        v.tok_out = true;
        gr.push_back(v);
      }
      q35_->encode_verify_multi(*e, gr);
      for (BatchJob* j : jobs) q35_->commit_rows(*j->slot->seq, 1);
    } else {
      std::vector<NemotronH::VerifyGroup> gr;
      for (size_t i = 0; i < n; ++i) {
        Slot& sl = *jobs[i]->slot;
        NemotronH::VerifyGroup v{sl.seq.get(), base[i] + c, 1, jobs[i]->sp, &sl.lseq->stage_hook, c};
        v.tok_out = true;
        gr.push_back(v);
      }
      nh_->encode_verify_multi(*e, gr);
      for (BatchJob* j : jobs) nh_->commit_rows(*j->slot->seq, 1);
    }
    for (BatchJob* j : jobs) j->slot->seq->mask_rows = 0, j->slot->seq->mask_event = nullptr;
    e->commit();
    return e;
  };
  std::unique_ptr<Encoder> cur = encode(0);
  masks(0);
  int encoded = 1, c = 0;
  bool stop = false;
  for (;;) {
    std::unique_ptr<Encoder> next;
    if (!stop && encoded < 8 && !contended()) next = encode(encoded++);
    cur->wait();
    bstat_gpu_ += cur->gpu_ms();
    for (size_t i = 0; i < n; ++i) {  // pass c's samples: each member's token after row base + c
      if (stop_at[i] >= 0) continue;
      BatchJob* j = jobs[i];
      const int P = base[i] + c;
      j->P = P + 1;
      ++j->cycles;
      ++j->tokens;
      if (dfl_) j->slot->dseq->staged = c + 1;
      else j->slot->lseq->staged = c + 1;
      (*j->cycle_done)(1);
      if (!(*j->handle)(j->slot->seq->tokens()[P + 1])) {
        j->stopped = true;
        stop_at[i] = c;
        stop = true;
      }
    }
    ++c;
    ++bstat_cycles_;
    bstat_rows_ += long(n);
    if (next) masks(c);  // pass c's (queued): the members' states after the tokens pass c - 1 gave
    cur = std::move(next);
    if (!cur) break;
  }
  for (size_t i = 0; i < n; ++i)  // a stopped member's row in the pass after its stop: not wanted
    if (stop_at[i] >= 0 && stop_at[i] < encoded - 1) {
      if (dfl_) q35_->commit_rows(*jobs[i]->slot->seq, 0);
      else nh_->commit_rows(*jobs[i]->slot->seq, 0);
    }
  bstat_wall_ += now_ms() - t_run;
  if (bstat_cycles_ >= 200) batch_stats();
}

void Engine::batch_stats() {  // (debug log) how the batch's time splits
  if (bstat_cycles_ <= 0) return;
  logd("batch: %ld cycles, %.1f rows each, %.2f ms per cycle (GPU %.2f; idle before the verify %.3f)", bstat_cycles_,
       double(bstat_rows_) / double(bstat_cycles_), bstat_wall_ / double(bstat_cycles_), bstat_gpu_ / double(bstat_cycles_),
       bstat_drafted_ ? bstat_gap_ / double(bstat_drafted_) : 0.0);
  bstat_cycles_ = bstat_rows_ = bstat_drafted_ = 0;
  bstat_wall_ = bstat_gpu_ = bstat_gap_ = 0;
}

bool Engine::make_room(Slot& keep, size_t bytes) {
  Gpu& g = Gpu::get();
  auto fits = [&] { return g.allocated_bytes() + bytes <= budget_; };
  if (fits()) return true;
  std::vector<Slot*> others;  // idle slots
  for (auto& o : slots_)
    if (&o != &keep && !o.busy && o.seq->cap > 0) others.push_back(&o);
  std::sort(others.begin(), others.end(), [](const Slot* a, const Slot* b) { return a->last_used < b->last_used; });
  for (Slot* o : others) {
    logi("memory: dropping the KV cache of slot %d (%d tokens cached) for an image", int(o - slots_.data()),
         int(o->tokens.size()));
    disk_leaving(*o, 0);
    drop_slot(*o);
    if (fits()) return true;
  }
  if (model_->ane_release()) {
    if (ane_ck_) {
      for (auto* v : {&ane_ck_->conv, &ane_ck_->rec})
        for (auto& b : *v) Gpu::get().release(b);
      ane_ck_.reset();
    }
    if (fits()) return true;
  }
  return false;
}

size_t Engine::common_rows(const Slot& slot, const std::vector<int>& keys, const vision::Prompt* mm) {
  if (mm) return vision::common_prefix(slot.tokens, slot.img_spans, slot.img_digests, *mm);
  const size_t n = std::min(slot.tokens.size(), keys.size());
  size_t i = 0;
  while (i < n && slot.tokens[i] == keys[i]) ++i;
  return i;
}

ChatRequest with_answer(const ChatRequest& r, const std::string& content, const std::string& reasoning,
                        const std::function<void(ChatRequest&)>& restore) {
  ChatRequest r2 = r;
  r2.messages.push_back({{"role", "assistant"}, {"content", content}});
  if (restore) restore(r2);
  // with its reasoning when the client sends reasoning back (it asks to keep every turn's thinking, or an earlier
  // assistant turn came back with it): templates that render past reasoning (Qwen3.8; preserve_thinking) then render
  // this turn as the live state holds it, and there is nothing to prefill
  const auto pt = r2.template_kwargs.find("preserve_thinking");  // (after `restore`, which may default it)
  bool returns_reasoning = pt != r2.template_kwargs.end() && pt->is_boolean() && pt->get<bool>();
  for (const auto& m : r2.messages)
    returns_reasoning = returns_reasoning || (role_of(m) == "assistant" && m.contains("reasoning_content") &&
                                              m["reasoning_content"].is_string() &&
                                              !m["reasoning_content"].get<std::string>().empty());
  if (returns_reasoning) r2.messages.back()["reasoning_content"] = reasoning;
  return r2;
}

std::string draft_readable(const std::string& text) {
  static const char* ws = " \t\n\r\f\v";
  const size_t last = text.find_last_of(ws);
  if (last == std::string::npos) return "";
  const size_t keep = text.find_last_not_of(ws, last);
  return keep == std::string::npos ? "" : text.substr(0, keep + 1);
}

DraftPrompt draft_prompt(const ChatRequest& answered, const std::string& draft,
                         const std::function<std::string(const ChatRequest&)>& render) {
  // the user turn holds the readable draft and a marker the template copies as it is; the text is cut at the marker
  static const std::string marker = "\x01nace-draft-marker\x01", turn = "<|im_start|>";
  DraftPrompt out;
  const std::string readable = draft_readable(draft);
  if (readable.find(turn) != std::string::npos) return out;  // (the user turn's start would be ambiguous)
  ChatRequest q = answered;
  q.messages.push_back({{"role", "user"}, {"content", readable + marker}});
  std::string text = render(q);
  const size_t mpos = text.rfind(marker);
  const size_t at = mpos == std::string::npos ? std::string::npos : text.rfind(turn, mpos);
  if (at == std::string::npos) return out;
  text.resize(mpos);
  out.text = std::move(text);
  out.user_at = at;
  return out;
}

// Image and video parts become a short note (a model without an image encoder, or render_chat's callers that do not
// handle images).
static ojson without_images(const ojson& messages, int* dropped) {
  ojson out = messages;
  for (auto& m : out) {
    if (!m.is_object() || !m.contains("content") || !m["content"].is_array()) continue;
    for (auto& p : m["content"]) {
      if (!p.is_object() || (p.contains("text") && p["text"].is_string())) continue;
      const std::string t = p.contains("type") && p["type"].is_string() ? p["type"].get<std::string>() : "";
      if (t.find("image") != std::string::npos || t.find("video") != std::string::npos || p.contains("image") ||
          p.contains("image_url") || p.contains("video")) {
        p = {{"type", "text"}, {"text", "\n[image omitted: this model can't read images]\n"}};
        ++*dropped;
      }
    }
  }
  return out;
}

// The text of a message's content (a string, or the text of its parts), trimmed as the templates trim it.
static std::string content_text(const ojson& c) {
  std::string s;
  if (c.is_string()) s = c.get<std::string>();
  else if (c.is_array())
    for (auto& p : c)
      if (p.is_object() && p.contains("text") && p["text"].is_string()) s += p["text"].get<std::string>();
  const size_t a = s.find_first_not_of(" \n\r\t"), b = s.find_last_not_of(" \n\r\t");
  return a == std::string::npos ? "" : s.substr(a, b + 1 - a);
}

void Engine::remember_reasoning(const ChatRequest& r, const ChatResult& res) {
  if (res.finish_reason != "stop" && res.finish_reason != "tool_calls") return;
  std::vector<std::pair<std::string, std::string>> calls;
  for (auto& tc : res.tool_calls) calls.emplace_back(tc.name, tc.arguments);
  reasoning_.remember(r.messages, res.content, calls, res.reasoning);
}

int Engine::restore_reasoning(ChatRequest& r) { return reasoning_.restore(r.messages); }

// A template that renders earlier turns' reasoning only on preserve_thinking (Qwen3.6) drops it from every turn before
// the newest user query, so when a new query arrives the prompt stops matching what was generated (and cached) right
// after the previous query and everything since is read again. Keeping the reasoning is the default (as omlx does);
// a request that sets preserve_thinking itself (chat_template_kwargs, false included) keeps its choice.
bool preserve_thinking_template(const std::string& template_source) {
  return template_source.find("preserve_thinking") != std::string::npos;
}

void default_preserve_thinking(ChatRequest& r, bool enabled) {
  if (enabled && !r.template_kwargs.contains("preserve_thinking")) r.template_kwargs["preserve_thinking"] = true;
}

void Engine::default_template_kwargs(ChatRequest& r) const { default_preserve_thinking(r, preserve_thinking_default_); }

// minja has no `sort` filter, and Qwen4's template orders a run of tool results with one: `{%- set order.pending =
// order.pending | sort(attribute='position') -%}`, where `position` is an integer (the call's place in the assistant
// turn). Every chat request failed on it ("Value is not callable"). That one form, `{% set NS.V = NS.V |
// sort(attribute='position') %}` as a real tag, becomes a stable insertion sort in the same tags: each item goes before
// the first kept item with a larger position, so ties keep their input order, as Jinja's do. Nothing else is rewritten
// and no other `sort` is supported: a string key would need Jinja's case folding, so chat_template_sort_left finds any
// other `| sort` in a real tag and the engine refuses Qwen4 models with one at load — unless the template defines its
// own `sort` macro or callable variable, which minja already resolves natively. The text is read as Jinja reads it: a
// {# comment #}, a {% raw %} body and a string literal are text, never a tag.
struct TemplateTag {
  size_t begin, end;  // src[begin, end) from "{{" or "{%" through its closing "}}" or "%}"
};

static std::vector<TemplateTag> chat_template_tags(const std::string& src) {
  static const std::regex endraw(R"(\{%-?\s*endraw\s*-?%\})");
  static const std::regex raw(R"(\{%-?\s*raw\s*-?%\})");
  std::vector<TemplateTag> tags;
  const size_t n = src.size();
  for (size_t i = 0; i < n;) {
    if (src.compare(i, 2, "{#") == 0) {
      const size_t e = src.find("#}", i + 2);
      i = e == std::string::npos ? n : e + 2;
    } else if (src.compare(i, 2, "{{") == 0 || src.compare(i, 2, "{%") == 0) {
      const char close = src[i + 1] == '{' ? '}' : '%';
      size_t k = i + 2;
      int depth = 0;  // dictionary braces: a "}}" inside {{ }} closes the tag only outside them
      while (k < n && !(src[k] == close && k + 1 < n && src[k + 1] == '}' && (close == '%' || depth == 0))) {
        if (src[k] == '\'' || src[k] == '"') {  // a string literal: skip it whole
          const char q = src[k++];
          while (k < n && src[k] != q) k += src[k] == '\\' ? 2 : 1;
        } else if (src[k] == '{') {
          ++depth;
        } else if (src[k] == '}' && depth > 0) {
          --depth;
        }
        ++k;
      }
      const size_t end = std::min(n, k + 2);
      if (close == '%' && std::regex_match(src.begin() + long(i), src.begin() + long(end), raw)) {
        std::smatch m;  // the body is text up to {% endraw %}
        const auto from = src.begin() + long(end);
        i = std::regex_search(from, src.end(), m, endraw) ? size_t(m.position(0) + m.length(0) + (from - src.begin())) : n;
        continue;
      }
      tags.push_back({i, end});
      i = end;
    } else {
      ++i;
    }
  }
  return tags;
}

static bool chat_template_defines_sort(const std::string& src) {
  static const std::regex def(R"RX(^\{%-?\s*(?:macro\s+sort\s*\(|set\s+sort\s*=(?!=)))RX");
  for (const TemplateTag& t : chat_template_tags(src)) {
    if (src[t.begin + 1] == '%' &&
        std::regex_search(src.begin() + long(t.begin), src.begin() + long(t.end), def))
      return true;
  }
  return false;
}

std::string chat_template_sort_rewritten(const std::string& src_in) {
  if (chat_template_defines_sort(src_in)) return src_in;
  static const std::regex srt(
      R"RX(\{%(-?)\s*set\s+(\w+)\.(\w+)\s*=\s*\2\.\3\s*\|\s*sort\(\s*attribute\s*=\s*(?:'position'|"position")\s*\)\s*(-?)%\})RX");
  std::string out;
  size_t last = 0;
  for (const TemplateTag& t : chat_template_tags(src_in)) {
    const auto b = src_in.begin() + long(t.begin), e = src_in.begin() + long(t.end);
    std::smatch m;
    if (src_in[t.begin + 1] != '%' || !std::regex_match(b, e, m, srt)) continue;
    const std::string a = m[2].str() + "." + m[3].str();
    // the helper names are ones the template does not contain (a template's own variable is never overwritten), and
    // differ per sort: a name is grown by "_" until it occurs in neither the template nor the text built so far
    const auto fresh = [&](std::string name) {
      while (src_in.find(name) != std::string::npos || out.find(name) != std::string::npos) name += "_";
      return name;
    };
    const std::string tail = "_" + m[2].str() + "_" + m[3].str();
    const std::string srt_ns = fresh("srt" + tail), ins_ns = fresh("ins" + tail), item = fresh("srt_item" + tail),
                      kept = fresh("srt_kept" + tail);
    const std::string loop =
        "{%" + m[1].str() + " set " + srt_ns + " = namespace(out=[]) -%}"
        "{%- for " + item + " in " + a + " -%}"
        "{%- set " + ins_ns + " = namespace(done=false, res=[]) -%}"
        "{%- for " + kept + " in " + srt_ns + ".out -%}"
        "{%- if not " + ins_ns + ".done and " + item + "['position'] < " + kept + "['position'] -%}"
        "{%- set " + ins_ns + ".res = " + ins_ns + ".res + [" + item + "] -%}{%- set " + ins_ns + ".done = true -%}"
        "{%- endif -%}"
        "{%- set " + ins_ns + ".res = " + ins_ns + ".res + [" + kept + "] -%}"
        "{%- endfor -%}"
        "{%- if not " + ins_ns + ".done -%}{%- set " + ins_ns + ".res = " + ins_ns + ".res + [" + item + "] -%}{%- endif -%}"
        "{%- set " + srt_ns + ".out = " + ins_ns + ".res -%}"
        "{%- endfor -%}"
        "{%- set " + a + " = " + srt_ns + ".out " + m[4].str() + "%}";
    out.append(src_in, last, t.begin - last);
    out += loop;
    last = t.end;
  }
  if (last == 0) return src_in;
  out.append(src_in, last, std::string::npos);
  return out;
}

// The first line of a template with a `| sort` filter in a real tag outside its string literals (minja cannot run it,
// and a request would fail on it every time); "" when there is none or the template defines its own `sort` macro/callable.
std::string chat_template_sort_left(const std::string& src) {
  if (chat_template_defines_sort(src)) return "";
  for (const TemplateTag& t : chat_template_tags(src)) {
    for (size_t k = t.begin; k < t.end; ++k) {
      if (src[k] == '\'' || src[k] == '"') {
        const char q = src[k++];
        while (k < t.end && src[k] != q) k += src[k] == '\\' ? 2 : 1;
      } else if (src[k] == '|') {
        size_t w = k + 1;
        while (w < t.end && std::isspace(static_cast<unsigned char>(src[w]))) ++w;
        if (src.compare(w, 4, "sort") == 0 &&
            (w + 4 >= src.size() || !(std::isalnum(static_cast<unsigned char>(src[w + 4])) || src[w + 4] == '_'))) {
          const size_t b = src.rfind('\n', k), e = src.find('\n', k), from = b == std::string::npos ? 0 : b + 1;
          std::string line = src.substr(from, e == std::string::npos ? std::string::npos : e - from);
          const size_t f = line.find_first_not_of(" \t");
          return f == std::string::npos ? line : line.substr(f);
        }
      }
    }
  }
  return "";
}

std::string chat_template_source(const std::string& model_dir) {
  std::string src = read_file(model_dir + "/chat_template.jinja");
  if (src.empty()) {
    auto cfg = nlohmann::json::parse(read_file(model_dir + "/tokenizer_config.json"), nullptr, false);
    if (cfg.is_object() && cfg.contains("chat_template") && cfg["chat_template"].is_string()) src = cfg["chat_template"];
  }
  // Python's str.format, which minja does not have, in its one-placeholder form: 'a{}b'.format(X) -> ('a' ~ X ~ 'b')
  // (Hy4-flash's template builds its special tokens so)
  if (src.find("'.format(") != std::string::npos) {
    static const std::regex fmt(R"('([^'{}\n]*)\{\}([^'{}\n]*)'\.format\(([A-Za-z_][A-Za-z_0-9]*)\))");
    src = std::regex_replace(src, fmt, "('$1' ~ $3 ~ '$2')");
  }
  // minja's tojson takes no ensure_ascii keyword and keeps non-ASCII text as ensure_ascii=False does (Hy4-flash's
  // template renders its tools so; flint_template drops it too)
  static const std::string ea = "tojson(ensure_ascii=False)";
  for (size_t at = 0; (at = src.find(ea, at)) != std::string::npos; at += 6) src.replace(at, ea.size(), "tojson");
  src = chat_template_sort_rewritten(src);
  return src;
}

// (the template's own enable_thinking, ns.enable_thinking or namespace(enable_thinking=...), is not the kwarg)
bool think_flag_template(const std::string& src) {
  if (src.find("/no_think") == std::string::npos) return false;
  for (size_t at = src.find("enable_thinking"); at != std::string::npos; at = src.find("enable_thinking", at + 1))
    if (at == 0 || (src[at - 1] != '.' && src[at - 1] != '(')) return false;  // reads the kwarg
  return true;
}

bool xhigh_high_effort_template(const std::string& src) {
  const auto names = [&](const char* e) {
    return src.find(std::string("'") + e + "'") != std::string::npos ||
           src.find(std::string("\"") + e + "\"") != std::string::npos;
  };
  return src.find("reasoning_effort") != std::string::npos && names("xhigh") && names("high") && !names("medium");
}

std::string xhigh_high_effort(const ChatRequest& r) {
  const auto& k = r.template_kwargs;
  const auto et = k.find("enable_thinking");
  if (et != k.end() && et->is_boolean() && !et->get<bool>()) return "";  // off: the template's own
  // a chat_template_kwargs reasoning_effort goes ahead of the request's, as chat_request keeps it
  const auto re = k.find("reasoning_effort");
  const bool set = re != k.end() && re->is_string();
  const std::string asked = set ? re->get<std::string>() : r.effort;
  const std::string want = asked == "medium" ? "high" : asked == "xhigh" || asked == "max" ? "xhigh" : "";
  return set && asked == want ? "" : want;
}

std::string xhigh_high_thinking_level(const std::string& level, const ChatRequest& r) {
  if (level != "low" && level != "medium" && level != "xhigh") return level;  // off, none, minimal, a budget, on
  const auto& k = r.template_kwargs;
  const auto re = k.find("reasoning_effort");
  const std::string asked = re != k.end() && re->is_string() ? re->get<std::string>() : r.effort;
  if (asked == "low") return "low";
  return asked == "xhigh" || asked == "max" ? "xhigh" : "high";  // medium, high and the default render as high
}

// Thinking is on unless a system or user message says "/no_think" (the last flag wins), and the template strips the
// flags from the text it renders: enable_thinking becomes the flag after the last user message's text
ChatRequest think_flag_request(const ChatRequest& r) {
  const auto it = r.template_kwargs.find("enable_thinking");
  if (it == r.template_kwargs.end() || !it->is_boolean()) return r;
  ChatRequest q = r;
  const std::string flag = it->get<bool>() ? "/think" : "/no_think";
  ojson* target = nullptr;
  for (auto& m : q.messages)
    if (role_of(m) == "user") target = &m;
  if (!target && !q.messages.empty() && role_of(q.messages[0]) == "system") target = &q.messages[0];
  if (target) {
    ojson& c = (*target)["content"];
    if (c.is_array()) c.push_back({{"type", "text"}, {"text", flag}});
    else c = (c.is_string() ? c.get<std::string>() : content_text(c)) + "\n" + flag;
  }
  return q;
}

TextTags text_tags_for(const Tokenizer& tok, const std::string& src) {
  TextTags t;
  if (tok.find("<think>") < 0 && tok.find("</think>") < 0 && src.find("<think>") != std::string::npos) t.think = true;
  if (tok.find("<tool_call>") < 0 && src.find("<TOOLCALL>") != std::string::npos) {
    t.tc_open = "<TOOLCALL>";
    t.tc_close = "</TOOLCALL>";
    t.json_calls = true;
  }
  return t;
}

namespace {

struct Ink2Effort {
  std::string level;
  std::string value;
};

Ink2Effort resolve_inkling2_effort(const ChatRequest& r) {
  static const std::unordered_map<std::string, std::string> effort_map = {
      {"none", "0"},     {"minimal", "0.1"}, {"low", "0.2"},  {"medium", "0.7"},
      {"high", "0.9"},   {"xhigh", "0.99"},  {"max", "0.99"},
  };
  auto trim_ws = [](std::string s) {
    const size_t a = s.find_first_not_of(" \n\r\t");
    if (a == std::string::npos) return std::string();
    return s.substr(a, s.find_last_not_of(" \n\r\t") - a + 1);
  };
  auto apply_num = [&](double num) -> Ink2Effort {
    if (num < 0.0 || num > 0.99) throw std::runtime_error("reasoning_effort must be in [0.0, 0.99]");
    const std::string val = (num == 0.0) ? "0" : nlohmann::json(num).dump();
    return {val, val};
  };
  auto apply_str = [&](const std::string& raw) -> Ink2Effort {
    const std::string key = trim_ws(raw);
    auto it = effort_map.find(key);
    if (it == effort_map.end()) throw std::runtime_error("Unknown reasoning_effort: " + raw);
    return {key, it->second};
  };
  // Explicit thinking_control.hard_cap == 0 outranks an explicit reasoning_effort, while thinking_budget == 0 still ranks below it.
  if (r.think_cap == 0) return {"none", "0"};
  if (r.template_kwargs.contains("reasoning_effort") && !r.template_kwargs["reasoning_effort"].is_null()) {
    const ojson& re = r.template_kwargs["reasoning_effort"];
    if (re.is_string()) return apply_str(re.get<std::string>());
    if (re.is_number()) return apply_num(re.get<double>());
    throw std::runtime_error("reasoning_effort must be a string or number");
  }
  if (!r.effort.empty()) return apply_str(r.effort);
  if (r.thinking_budget == 0) return {"none", "0"};
  if (r.template_kwargs.contains("enable_thinking") && r.template_kwargs["enable_thinking"].is_boolean() &&
      !r.template_kwargs["enable_thinking"].get<bool>())
    return {"none", "0"};
  return {"high", "0.9"};
}

}  // namespace

std::string inkling2_thinking_level(const ChatRequest& r) { return resolve_inkling2_effort(r).level; }

std::string render_inkling2_chat(const ChatRequest& r, bool images) {
  static const std::unordered_map<std::string, std::string> role_tok = {
      {"user", "<|message_user|>"},
      {"assistant", "<|message_model|>"},
      {"system", "<|message_system|>"},
      {"tool", "<|message_tool|>"},
  };
  auto emit_effort = [&]() -> std::string {
    return "<|message_system|><|content_text|>Thinking effort level: " + resolve_inkling2_effort(r).value +
           "<|end_message|>";
  };

  std::string out;
  if (r.tools.is_array() && !r.tools.empty()) {
    nlohmann::json specs = nlohmann::json::array();
    for (const ojson& tool : r.tools) {
      const ojson& fn = tool.contains("function") && tool["function"].is_object() ? tool["function"] : tool;
      nlohmann::json spec = nlohmann::json::object();
      spec["description"] = (fn.contains("description") && fn["description"].is_string())
                                ? fn["description"].get<std::string>()
                                : "";
      if (!fn.contains("name") || !fn["name"].is_string())
        throw std::runtime_error("tool function name must be a string");
      spec["name"] = fn["name"].get<std::string>();
      spec["parameters"] = (fn.contains("parameters") && !fn["parameters"].is_null())
                               ? nlohmann::json::parse(fn["parameters"].dump())
                               : nlohmann::json::object();
      spec["type"] = (tool.contains("type") && tool["type"].is_string() && !tool["type"].get<std::string>().empty())
                         ? tool["type"].get<std::string>()
                         : "function";
      specs.push_back(std::move(spec));
    }
    out += "<|message_system|>tool_declare<|content_xml|>";
    out += specs.dump();
    out += "<|end_message|>";
  }

  int dropped = 0;
  const ojson msgs = images ? vision::without_image_data(r.messages) : without_images(r.messages, &dropped);
  if (dropped) logi("chat: %d image(s) left out: this model can't read images", dropped);
  bool effort_emitted = false;
  for (const ojson& msg : msgs) {
    const std::string role = role_of(msg);
    auto rit = role_tok.find(role);
    if (rit == role_tok.end()) throw std::runtime_error("Unknown message role: " + role);
    if (!effort_emitted && role != "system") {
      out += emit_effort();
      effort_emitted = true;
    }
    std::string rtok = rit->second;
    const std::string mname =
        (msg.contains("name") && msg["name"].is_string()) ? msg["name"].get<std::string>() : std::string();
    if (role == "tool") {
      if (!mname.empty()) {
        rtok += mname;
      } else if (msg.contains("tool_call_id") && msg["tool_call_id"].is_string() &&
                 !msg["tool_call_id"].get<std::string>().empty()) {
        const std::string tcid = msg["tool_call_id"].get<std::string>();
        for (const ojson& prev : msgs) {
          if (role_of(prev) != "assistant" || !prev.contains("tool_calls") || !prev["tool_calls"].is_array()) continue;
          for (const ojson& tc : prev["tool_calls"]) {
            if (tc.contains("id") && tc["id"].is_string() && tc["id"].get<std::string>() == tcid &&
                tc.contains("function") && tc["function"].contains("name") && tc["function"]["name"].is_string()) {
              rtok += tc["function"]["name"].get<std::string>();
            }
          }
        }
      }
    } else if (role == "assistant" && !mname.empty()) {
      rtok += mname;
    }

    const std::string rc = (role == "assistant" && msg.contains("reasoning_content") && msg["reasoning_content"].is_string())
                               ? msg["reasoning_content"].get<std::string>()
                               : std::string();
    const bool has_tc = role == "assistant" && msg.contains("tool_calls") && msg["tool_calls"].is_array() &&
                        !msg["tool_calls"].empty();
    if (!rc.empty()) {
      out += rtok + "<|content_thinking|>" + rc + "<|end_message|>";
    }
    if (msg.contains("content") && msg["content"].is_string()) {
      const std::string c = msg["content"].get<std::string>();
      if (!c.empty() || !(role == "assistant" && (has_tc || !rc.empty())))
        out += rtok + "<|content_text|>" + c + "<|end_message|>";
    } else if (msg.contains("content") && msg["content"].is_array() && !msg["content"].empty()) {
      for (const ojson& part : msg["content"]) {
        if (part.is_string()) {
          out += rtok + "<|content_text|>" + part.get<std::string>() + "<|end_message|>";
        } else if (!part.contains("type") || part["type"] == "text" || part["type"] == "input_text") {
          const std::string tp =
              (part.contains("text") && part["text"].is_string()) ? part["text"].get<std::string>() : std::string();
          out += rtok + "<|content_text|>" + tp + "<|end_message|>";
        } else if (part["type"] == "image" || part["type"] == "input_image" || part["type"] == "image_url") {
          if (role != "user" && role != "tool")
            throw std::runtime_error("Image content is only supported for user and tool messages");
          out += rtok + "<|content_image|><|unused_200054|><|end_message|>";
        } else {
          throw std::runtime_error("Unsupported content part type: " + part["type"].dump());
        }
      }
    }
    if (has_tc) {
      for (const ojson& tc : msg["tool_calls"]) {
        const ojson& fn = tc.at("function");
        if (!fn.contains("name") || !fn["name"].is_string())
          throw std::runtime_error("tool call function name must be a string");
        const std::string fname = fn["name"].get<std::string>();
        if (!mname.empty() && mname != fname)
          throw std::runtime_error("assistant name " + mname + " does not match its tool call " + fname);
        ojson args = ojson::object();
        if (fn.contains("arguments") && !fn["arguments"].is_null()) {
          if (fn["arguments"].is_string()) {
            const std::string raw_s = fn["arguments"].get<std::string>();
            if (!raw_s.empty()) {
              args = ojson::parse(raw_s, nullptr, false);
              if (args.is_discarded() || !args.is_object())
                throw std::runtime_error("tool call arguments string is not a JSON object");
            }
          } else if (fn["arguments"].is_object()) {
            args = fn["arguments"];
          } else {
            throw std::runtime_error("tool call arguments must be an object");
          }
        }
        std::vector<std::pair<std::string, const ojson*>> sorted_args;
        sorted_args.reserve(args.size());
        for (auto it = args.begin(); it != args.end(); ++it) sorted_args.emplace_back(it.key(), &it.value());
        std::sort(sorted_args.begin(), sorted_args.end(),
                  [](const auto& a, const auto& b) { return a.first < b.first; });
        out += "<|message_model|>" + fname + "<|content_invoke_tool_json|>{\"name\":";
        out += ojson(fname).dump();
        out += ",\"args\":{";
        for (size_t i = 0; i < sorted_args.size(); ++i) {
          if (i) out += ',';
          out += ojson(sorted_args[i].first).dump();
          out += ':';
          out += sorted_args[i].second->dump();
        }
        out += "}}<|end_message|>";
      }
    }
    if (role == "assistant") out += "<|content_model_end_sampling|>";
  }
  if (!effort_emitted) out += emit_effort();
  return out;
}

std::string Engine::render(const ChatRequest& r, bool add_generation_prompt) const {
  const bool images = vision_ != nullptr;  // image parts render as the model's placeholder, else as a note
  if (ink2_) return render_inkling2_chat(r, images);
  // Nemotron Nano 9B v2's template: the request's enable_thinking (every API's switch) as its "/think" / "/no_think"
  if (think_flags_ && r.template_kwargs.contains("enable_thinking"))
    return render_chat(*tmpl_, think_flag_request(r), add_generation_prompt, images);
  if (nh_ || dory_) {
    // Nemotron 3.5's (and Dory's) template names two switches its own way: medium_effort (shorter reasoning) for the low and medium
    // reasoning efforts, and truncate_history_thinking = false for preserve_thinking (every turn's reasoning kept, as
    // the Anthropic API's keep-all asks: the next request's prompt then continues what was generated)
    const auto& k = r.template_kwargs;
    const bool effort = k.contains("reasoning_effort") && k["reasoning_effort"].is_string() &&
                        (k["reasoning_effort"] == "low" || k["reasoning_effort"] == "medium") && !k.contains("medium_effort");
    const bool keep = k.contains("preserve_thinking") && k["preserve_thinking"] == true &&
                      !k.contains("truncate_history_thinking");
    if (effort || keep) {
      ChatRequest q = r;
      if (effort) q.template_kwargs["medium_effort"] = true;
      if (keep) q.template_kwargs["truncate_history_thinking"] = false;
      return render_chat(*tmpl_, q, add_generation_prompt, images);
    }
  }
  if (hy4_) {
    // Hy4-flash's template reads only reasoning_effort, one of no_think, high (its default) and max, and raises on
    // anything else: enable_thinking = false (every API's off switch) becomes no_think, which closes the think tag in
    // the prompt, and low or medium (apply_effort's rungs) become high, its least thinking
    const auto& k = r.template_kwargs;
    const auto et = k.find("enable_thinking");
    const auto re = k.find("reasoning_effort");
    std::string want;
    if (et != k.end() && et->is_boolean() && !et->get<bool>()) want = "no_think";
    else if (re != k.end() && re->is_string() && (*re == "low" || *re == "medium")) want = "high";
    if (!want.empty() && !(re != k.end() && re->is_string() && *re == want)) {
      ChatRequest q = r;
      q.template_kwargs["reasoning_effort"] = want;
      return render_chat(*tmpl_, q, add_generation_prompt, images);
    }
  }
  if (xhigh_high_effort_) {
    // apply_effort's rungs are Qwen3.8's (low and medium, xhigh as the default); Qwen 4's template raises on medium,
    // and its default is high, not xhigh
    const std::string want = xhigh_high_effort(r);
    if (!want.empty()) {
      ChatRequest q = r;
      q.template_kwargs["reasoning_effort"] = want;
      return render_chat(*tmpl_, q, add_generation_prompt, images);
    }
  }
  return render_chat(*tmpl_, r, add_generation_prompt, images, flint_ != nullptr);
}

// Flint's chat template is written for Jinja2, and minja (third_party, not edited) differs from it in three places the
// template uses: no replace filter (strings have the replace method), "\x00" read as the text "x00" (the template's
// removal of NUL characters would delete that text from every message instead; dropped), and no ensure_ascii keyword
// on tojson (whose output keeps non-ASCII text as ensure_ascii=False does). The source rewritten for minja.
std::string flint_template(std::string src) {
  auto replace_all = [&](const std::string& a, const std::string& b) {
    for (size_t at = 0; (at = src.find(a, at)) != std::string::npos; at += b.size()) src.replace(at, a.size(), b);
  };
  replace_all("tojson(ensure_ascii=False)", "tojson");
  replace_all(" | replace(\"\\x00\", \"\")", "");
  replace_all(" | replace(", ".replace(");
  return src;
}

// Whether a chat template reads message content as a string only (Dory's: a content array would render as its repr;
// Nemotron Nano 9B v2's calls string methods on it, which fail on an array): a user message of one text part, rendered,
// must show the text and nothing of the part's markup. Cached per template.
static bool string_content_template(const minja::chat_template& tmpl) {
  static std::mutex mu;
  using Key = std::tuple<std::string, std::string, std::string>;
  static std::map<Key, bool> known;
  const Key key{tmpl.source(), tmpl.bos_token(), tmpl.eos_token()};
  std::lock_guard<std::mutex> lk(mu);
  // A replacement template can occupy the same address after a model is unloaded.
  if (auto it = known.find(key); it != known.end()) return it->second;
  static const std::string needle = "\x01kapitsa-typed-content\x01";
  bool str_only = false;
  try {
    minja::chat_template_inputs in;
    in.messages = ojson::array({{{"role", "user"}, {"content", ojson::array({{{"type", "text"}, {"text", needle}}})}}});
    in.add_generation_prompt = false;
    minja::chat_template_options opt;
    opt.apply_polyfills = false;
    const std::string out = tmpl.apply(in, opt);
    str_only = out.find(needle) == std::string::npos || out.find("'type'") != std::string::npos ||
               out.find("\"type\"") != std::string::npos;
  } catch (...) {
    str_only = true;  // (a template that cannot render a content array at all)
  }
  known[key] = str_only;
  return str_only;
}

// A content array as one string: its text parts joined by newlines (vLLM's "string" content format)
static ojson flatten_content(const ojson& messages) {
  ojson out = messages;
  for (auto& m : out) {
    if (!m.is_object() || !m.contains("content") || !m["content"].is_array()) continue;
    std::string s;
    bool first = true;
    for (const auto& p : m["content"])
      if (p.is_object() && p.contains("text") && p["text"].is_string()) {
        if (!first) s += "\n";
        s += p["text"].get<std::string>();
        first = false;
      }
    m["content"] = s;
  }
  return out;
}

std::string render_chat(const minja::chat_template& tmpl, const ChatRequest& r, bool add_generation_prompt,
                        bool images, bool native) {
  minja::chat_template_inputs in;
  int dropped = 0;
  in.messages = images ? vision::without_image_data(r.messages) : without_images(r.messages, &dropped);
  if (!images && string_content_template(tmpl)) in.messages = flatten_content(in.messages);
  if (dropped && add_generation_prompt) logi("chat: %d image(s) left out: this model can't read images", dropped);
  // A system message after the first message (an agent's hook output, a mode change) is a system turn where it
  // stands: the Qwen3.5+ templates raise on it. It goes through the template as a marker tool response (not a user
  // query, so which assistant turns keep their reasoning does not change), and the marker's turn is then replaced.
  std::vector<std::string> later;
  static const std::string mark = "\x02kapitsa-system-turn-";
  for (size_t i = 1; i < in.messages.size() && !native; ++i) {
    ojson& m = in.messages[i];
    if (role_of(m) != "system") continue;
    later.push_back(content_text(m.contains("content") ? m["content"] : ojson()));
    m = {{"role", "user"}, {"content", "<tool_response>" + mark + std::to_string(later.size() - 1) + "\x02</tool_response>"}};
  }
  // minja's `| string` writes a float as std::to_string does (1.5 as 1.500000) and a boolean as Python does (true as True),
  // where the model wrote 1.5 and true; the Qwen3.5 and Nemotron templates run a scalar argument through it (a list or an
  // object through `| tojson`, which spaces `[1,2]` as `[1, 2]`; Qwen3.6's only a string as it is). So an argument that is not a string goes in as its text:
  // as the model wrote it when the call carries that ("arguments_raw", src/engine/tool_args.h: an arguments string the
  // client sent back), else as JSON (lists and objects stay the template's). The next prompt then keeps the text of the
  // reply that was generated.
  const std::string& tsrc = tmpl.source();
  std::string squeezed;  // the source without whitespace: `else args_value|string -%}` and a line break match too
  for (char ch : tsrc)
    if (ch != ' ' && ch != '\n' && ch != '\t' && ch != '\r') squeezed += ch;
  // (the Qwen3.6 form, `args_value | string if args_value is string else args_value | tojson | safe`, writes a string as it is)
  const bool spell = squeezed.find("elseargs_value|string") != std::string::npos ||
                     squeezed.find("args_value|stringifargs_valueisstringelseargs_value|tojson") != std::string::npos;
  for (ojson& m : in.messages)
    if (m.is_object() && m.contains("tool_calls") && m["tool_calls"].is_array())
      for (ojson& tc : m["tool_calls"]) {
        if (!tc.is_object() || !tc.contains("function") || !tc["function"].is_object()) continue;
        ojson& fn = tc["function"];
        const ojson raw = fn.contains("arguments_raw") && fn["arguments_raw"].is_object() ? fn["arguments_raw"] : ojson::object();
        fn.erase("arguments_raw");  // not for the template to see
        if (!spell || !fn.contains("arguments") || !fn["arguments"].is_object()) continue;
        for (auto& kv : fn["arguments"].items()) {
          ojson& v = kv.value();
          if (v.is_string()) continue;
          const auto r = raw.find(kv.key());
          if (r != raw.end() && r->is_string() && ojson::parse(r->get<std::string>(), nullptr, false) == v) v = r->get<std::string>();
          else if (v.is_number_float() || v.is_boolean() || v.is_null()) v = v.dump();
        }
      }
  in.tools = r.tools.empty() ? ojson() : r.tools;
  in.add_generation_prompt = add_generation_prompt;
  in.extra_context = r.template_kwargs;
  minja::chat_template_options opt;
  opt.apply_polyfills = !native;
  std::string text = tmpl.apply(in, opt);
  for (size_t k = 0; k < later.size(); ++k) {
    const std::string inner = "<tool_response>" + mark + std::to_string(k) + "\x02</tool_response>";
    const std::string turn = "<|im_start|>user\n" + inner + "<|im_end|>\n";
    if (size_t at = text.find(turn); at != std::string::npos)
      text.replace(at, turn.size(), "<|im_start|>system\n" + later[k] + "<|im_end|>\n");
    else if (size_t at2 = text.find(inner); at2 != std::string::npos)  // another template's markup: its text in place
      text.replace(at2, inner.size(), later[k]);
  }
  return text;
}

// The request's images, prepared (fetched, decoded, resized; data: URLs remembered by content), for a model with an
// image encoder (without one, render() turns image parts into a note). Throws vision::Error (video parts too).
static std::vector<vision::Prepared> request_images(vision::Vision* vis, std::vector<vision::Source>* src,
                                                   const ojson& messages) {
  if (!vis) return {};
  *src = vision::image_sources(messages);
  return src->empty() ? std::vector<vision::Prepared>() : vis->prepare(*src);
}

vision::Prompt Engine::expand_images(const std::vector<int>& ids, const std::vector<vision::Prepared>& images,
                                     int* index) const {
  return vision::expand(ids, vision_->encoder().placeholder(), images, index, img_pre_, img_post_);
}

int Engine::count_tokens(const ChatRequest& r_in) const {
  ChatRequest r = r_in;
  default_template_kwargs(r);
  std::vector<vision::Source> src;
  const std::vector<vision::Prepared> images = request_images(vision_.get(), &src, r.messages);
  const std::vector<int> ids = tok_.encode(render(r, true));
  if (images.empty()) return int(ids.size());
  return int(expand_images(ids, images).ids.size());  // the images' rows
}

int pick_new_conversation_slot(const std::vector<NewConversationSlot>& v, const std::string& key, bool* by_key) {
  auto keyed = [&](const NewConversationSlot& a) { return !key.empty() && a.key == key; };
  auto before = [&](const NewConversationSlot& a, const NewConversationSlot& b) {
    if (a.rank != b.rank) return a.rank < b.rank;
    if (keyed(a) != keyed(b)) return keyed(a);
    if (a.prefix != b.prefix) return a.prefix;
    return a.last_used < b.last_used;
  };
  int pick = -1;
  for (size_t i = 0; i < v.size(); ++i)
    if (v[i].usable && (pick < 0 || before(v[i], v[size_t(pick)]))) pick = int(i);
  if (by_key) {
    *by_key = false;
    if (pick >= 0 && keyed(v[size_t(pick)]))
      for (const NewConversationSlot& o : v)
        *by_key = *by_key || (o.usable && o.rank == v[size_t(pick)].rank && !keyed(o));
  }
  return pick;
}

int evicted_prefix_slot(const std::vector<KvCacheSlot>& v, int pick, long free, int need) {
  if (pick < 0 || pick >= int(v.size()) || v[size_t(pick)].prefix > 0) return -1;
  // the pick's own cache goes first (the prompt reuses none of it), then the idle slots', least recently used first
  long have = free + v[size_t(pick)].cap;
  std::vector<int> idle;
  for (int i = 0; i < int(v.size()); ++i)
    if (i != pick && v[size_t(i)].idle && v[size_t(i)].cap > 0) idle.push_back(i);
  std::sort(idle.begin(), idle.end(),
            [&](int a, int b) { return v[size_t(a)].last_used < v[size_t(b)].last_used; });
  int best = -1;
  for (int i : idle) {
    if (have >= need) break;
    const KvCacheSlot& o = v[size_t(i)];
    have += o.cap;
    if (o.prefix > 0 && need <= o.cap && (best < 0 || o.prefix > v[size_t(best)].prefix)) best = i;
  }
  return best;
}

Engine::Slot* Engine::pick_slot(const std::vector<int>& prompt, uint64_t arrival, const vision::Prompt* mm, int loops,
                                const std::string& key, bool* by_key) {
  if (by_key) *by_key = false;
  // (a looped model's cached state is only valid for the loop count that computed it)
  auto lcp = [&](const Slot& s) { return dory_ && s.loops != loops ? size_t(0) : common_rows(s, prompt, mm); };
  // What a slot can actually reuse: its live state if the prompt extends it, else its newest
  // checkpoint inside the common prefix. A shared prefix without a usable state is worthless
  // and choosing that slot would only destroy its conversation.
  auto usable = [&](const Slot& s) -> int {
    size_t l = lcp(s);
    if (l == s.tokens.size() && l < prompt.size()) return int(l);
    int u = 0;
    for (auto& c : s.ckpts)
      if (!c.prefix && c.pos > u && c.pos <= int(l) && c.pos < int(prompt.size())) u = c.pos;
    return u;
  };
  // A shared system prompt's checkpoint is no reason to take a slot from its conversation (the main agent's, while a
  // subagent starts): it only breaks ties among the slots a new conversation may take anyway.
  auto prefix_pos = [&](const Slot& s) {
    size_t l = lcp(s);
    for (auto& c : s.ckpts)
      if (c.prefix && c.pos >= 64 && c.pos <= int(l) && c.pos < int(prompt.size())) return c.pos;
    return 0;
  };
  auto has_prefix = [&](const Slot& s) { return prefix_pos(s) > 0; };
  Slot* best = nullptr;
  int best_lcp = 0;
  for (auto& s : slots_) {
    if (s.busy || int(prompt.size()) + 64 > s.seq->limit) continue;
    int u = usable(s);
    if (!best || u > best_lcp) {
      best = &s;
      best_lcp = u;
    }
  }
  if (!best) {  // a prompt within 64 tokens of the context: the first free slot
    for (auto& s : slots_)
      if (!s.busy) return &s;
    return nullptr;
  }
  // Keep a slot when the request extends all of its live rows, even when that exact prefix is shorter than 64 rows.
  if (should_allocate_new_conversation(size_t(best_lcp), best->tokens.size(), prompt.size())) {
    // Nothing worth reusing: a new conversation. It takes an empty slot, else one holding a one-off
    // (a conversation never continued, like an agent's title or commit-message request), and only
    // then a continued conversation; least recently used first within each. So one-offs never evict
    // the conversation in progress, however long an older one-off was, and a new conversation
    // replaces the conversation idle longest. A conversation whose request was still running when this
    // one arrived counts as continued: an agent sends its title request beside its first request
    // (opencode does), and that first conversation goes on with the tools' results. A one-off is also a short
    // conversation: one longer than 1024 tokens and four times this prompt is a main conversation's first turn that
    // a short side request (a title, a summary) came after, and is not given up for it.
    // Within a rank, the slot whose conversation was sent with this request's prompt_cache_key goes first (the request
    // continues no slot, so that conversation is over), then has_prefix, then the least recently used
    // (pick_new_conversation_slot).
    const size_t cheap = std::max<size_t>(1024, 4 * prompt.size());
    auto rank = [&](const Slot& s) {
      return s.tokens.empty() ? 0 : s.turns <= 1 && arrival > s.done_at && s.tokens.size() <= cheap ? 1 : 2;
    };
    std::vector<NewConversationSlot> view;
    for (const Slot& s : slots_) {
      const bool ok = !s.busy && int(prompt.size()) + 64 <= s.seq->limit;
      view.push_back({ok, ok ? rank(s) : 0, s.key, ok && has_prefix(s), s.last_used});
    }
    if (int i = pick_new_conversation_slot(view, key, by_key); i >= 0) {
      // The prompt does not fit beside the other conversations' caches (a Mac whose budget holds one long conversation
      // and little more): chat() would drop them for it (reserve_kv), and with them the prefix checkpoint the prompt
      // shares, so a conversation an agent compacted, or started again, under the same system prompt and tools read
      // that block again from row 0. It takes the slot that holds the checkpoint instead: that slot's conversation is
      // the one the memory rule gives up either way, and it goes to the SSD as a replaced slot's does (disk_leaving).
      // Mac mini M6 (32 GB), the 27B, 2 slots, interleaved base / new x 2: a 28,141-token prompt sharing 12,970 tokens
      // with the 30,636-token conversation whose cache it does not fit beside, 74.1 / 71.5 -> 42.4 / 42.4 s, the same
      // reply. (Hermes on that Mac: a 34,296-token prompt after a compaction shared 13,148 tokens with the
      // 56,718-token conversation it replaced and was read from 0 in 129 s.)
      if (budget_ > 0) {
        const size_t per = model_->kv_bytes_per_pos(), used = Gpu::get().allocated_bytes();
        const int need = std::min(slots_[size_t(i)].seq->limit, int(prompt.size()) + 32);
        std::vector<KvCacheSlot> kv;
        for (const Slot& s : slots_)
          kv.push_back({!s.busy, s.seq->cap, !s.busy && int(prompt.size()) + 64 <= s.seq->limit ? prefix_pos(s) : 0,
                        s.last_used});
        // (reserve() grows a cache in 256-row steps at least)
        if (const int x = evicted_prefix_slot(kv, i, budget_ > used ? long((budget_ - used) / per) : 0,
                                              (need + 255) / 256 * 256);
            x >= 0) {
          logi("memory: the %d-token prompt does not fit beside slot %d's cache (%d tokens) and shares its prefix "
               "checkpoint at %d: it takes that slot, not slot %d", int(prompt.size()), x,
               int(slots_[size_t(x)].tokens.size()), kv[size_t(x)].prefix, i);
          i = x;
          if (by_key) *by_key = false;
        }
      }
      Slot* pick = &slots_[size_t(i)];
      pick->turns = 1;
      return pick;
    }
  }
  ++best->turns;
  return best;
}

#ifdef NI_PIPELINE_TEST
void pipeline_test_queued();
#endif
Engine::View Engine::view() const {
  View v;
  v.budget = budget_;
  v.allocated = Gpu::get().allocated_bytes();
  v.weights = std::min(weights_bytes_, v.allocated);
  const size_t per = model_ ? model_->kv_bytes_per_pos() : 0;
  if (slot_pos_)
    for (size_t i = 0; i < slots_.size(); ++i) {
      v.slot_tokens.push_back(slot_pos_[i].load(std::memory_order_relaxed));
      const size_t cap = size_t(std::max(slot_cap_[i].load(std::memory_order_relaxed), 0));
      v.kv += cap * per;
      if (v.slot_tokens.back() > 0) ++v.ram.entries, v.ram.bytes += cap * per + ckpt_bytes_;
    }
  v.kv = std::min(v.kv, v.allocated - v.weights);
  v.ram.hits = ram_hits_.load(std::memory_order_relaxed);
  v.ram.hit_tokens = ram_hit_tokens_.load(std::memory_order_relaxed);
  disk_view(v);
  v.drafts = spec_ || dfl_ || lili_;
  return v;
}

ChatResult Engine::chat(const ChatRequest& r_in, const std::function<bool(const ChatDelta&)>& on_delta,
                        const std::function<void(const ChatResult&)>& on_prompt,
                        const std::function<bool()>& cancelled,
                        const std::function<bool(const ChatResult&)>& on_accepted) {
  if (splash_)  // the native path never serves Splash's requests: the caller chose wrongly (chat_splash)
    throw std::logic_error("Engine::chat: this engine runs Splash; use chat_splash()");
  const uint64_t arrival = ++requests_;
  // a model split across Macs whose other Macs stopped answering runs nothing more (the server needs a restart)
  if (std::string why = model_->lost(); !why.empty()) {
    ChatResult res;
    res.finish_reason = "error";
    res.error = "the model is split across Macs and " + why + "; restart the server once they are back";
    return res;
  }
  // assistant turns the client sent back without their reasoning get it again (see restore_reasoning)
  ChatRequest r_restored = r_in;
  default_template_kwargs(r_restored);
  // a thinking budget of 0 is thinking turned off (src/engine/think_control.h): the prompt renders as thinking off, so
  // the reply carries no empty <think></think> block
  if (think_cap_of(r_restored.think_cap, r_restored.thinking_budget) == 0)
    r_restored.template_kwargs["enable_thinking"] = false;
  const int restored = restore_reasoning(r_restored);
  if (restored > 0) logd("chat: reasoning or argument spelling put back into %d assistant turn(s) the client sent without it", restored);
  const ChatRequest& r = r_restored;
  // images: fetched, decoded and resized before the GPU turn (a slow download holds up no other request)
  std::vector<vision::Source> img_src;
  std::vector<vision::Prepared> images;
  const double t_img = now_ms();
  try {
    images = request_images(vision_.get(), &img_src, r.messages);
  } catch (const std::exception& ex) {  // vision::Error: the client's to fix; anything else: say what it was
    ChatResult res;
    res.finish_reason = "error";
    res.invalid_request = dynamic_cast<const vision::Error*>(&ex) != nullptr;
    res.error = res.invalid_request ? ex.what() : std::string("images: ") + ex.what();
    return res;
  }
  const double img_prep_ms = now_ms() - t_img;
  // the prompt: rendered and tokenized before the GPU turn too (CPU only: a request in flight decodes meanwhile)
  const double t_req = now_ms();
  ChatResult res;
  Gpu& g = Gpu::get();
  std::string text, base;
  try {
    text = render(r, true);
    base = render(r, false);
  } catch (const std::exception& ex) {
    res.finish_reason = "error";
    res.error = std::string("chat template: ") + ex.what();
    return res;
  }
  // Checkpoint at the end of the conversation so far (before the assistant header): the next
  // turn re-renders this turn's answer without its reasoning, so it diverges right after it.
  // The generation prompt starts with an added token (<|im_start|>), so the boundary falls out of
  // the one encode; otherwise the conversation is encoded separately and compared.
  int boundary = -1;
  const bool prefix_ok = text.compare(0, base.size(), base) == 0;
  std::vector<int> prompt = tok_.encode(text, prefix_ok ? base.size() : std::string::npos, &boundary);
  if (boundary < 0 && prefix_ok) {
    std::vector<int> bt = tok_.encode(base);
    if (bt.size() < prompt.size() && std::equal(bt.begin(), bt.end(), prompt.begin())) boundary = int(bt.size());
  }
  if (boundary >= int(prompt.size())) boundary = -1;
  // images: each placeholder becomes the image's rows; prefix reuse compares keys that tell images apart by content
  vision::Prompt mm;
  const vision::Prompt* mmp = nullptr;
  if (!images.empty()) {
    try {
      mm = expand_images(prompt, images, &boundary);
    } catch (const vision::Error& ex) {
      res.finish_reason = "error";
      res.invalid_request = true;
      res.error = ex.what();
      return res;
    }
    prompt = mm.ids;
    mmp = &mm;
  }
  const std::vector<int>& keys = mmp ? mm.keys : prompt;
  const int n = int(prompt.size());
  res.prompt_tokens = n;
  // The prefix checkpoint's row: the end of the system block (where the first user turn starts) when it is at least 64
  // rows in and a strict prefix of the prompt. A new question after the same system prompt and tools (a subagent's
  // task, an agent's next conversation) then reuses the block however early it diverges.
  int pbound = -1;
  if (prefix_ckpt_ && images.empty()) {
    size_t off = text.find(ink2_ ? "<|message_user|>" : flint_ ? "<|user|>" : "<|im_start|>user");
    if (off == std::string::npos && nh_) off = text.find("<SPECIAL_11>User");
    if (off != std::string::npos && off > 0) {
      const std::vector<int> pt = tok_.encode(text.substr(0, off));
      if (pt.size() >= 64 && int(pt.size()) < n && (boundary < 0 || int(pt.size()) < boundary) &&
          std::equal(pt.begin(), pt.end(), prompt.begin()))
        pbound = int(pt.size());
    }
  }
  const int loops = request_loops(r);  // looped models (0 otherwise)
  res.loops = loops;
  if (n + 1 >= opts_.context) {  // every slot holds opts_.context positions
    res.finish_reason = "error";
    res.error = "prompt (" + std::to_string(n) + " tokens) exceeds the context window (" + std::to_string(opts_.context) + ")";
    res.prompt_limit = opts_.context - 2;
    logi("chat: refused a %d-token prompt: the context window is %d", n, opts_.context);
    return res;
  }
  // the reply starts inside the reasoning (the prompt ends with the think tag)
  const bool think = prompt_opens_thinking(text);
  res.thinking_level = request_thinking_level(r, think);
  // Structured output: the grammar's matcher on this model's vocabulary (the vocabulary's trie is built by the first
  // such request, here, before the GPU turn). The grammar holds the reply from its first token, or after </think>.
  std::unique_ptr<GrammarMatcher> gm;
  if (r.grammar) {
    std::string why;
    if (grammar_calls(*r.grammar) && (tc_open_ < 0 || tc_close_ < 0))
      why = "this model has no <tool_call> / </tool_call> tokens: its replies cannot be held to tool calls";
    else if (grammar_calls(*r.grammar) && ink2_)
      why = "Inkling-2 writes its tool calls in its own JSON markup, which the tool-call grammar does not hold yet: "
            "send tool_choice \"auto\" and non-strict tools";
    else if (grammar_calls(*r.grammar) && (flint_ || hy4_))
      why = std::string(flint_ ? "Flint" : "Hy4-flash") +
            " writes its tool calls in GLM's markup, which the tool-call grammar does not hold yet: send "
            "tool_choice \"auto\" and non-strict tools";
    else if (think && think_close_ < 0)
      why = "this model writes its reasoning's end as text: structured output needs reasoning off with it";
    if (!why.empty()) {
      res.finish_reason = "error";
      res.invalid_request = true;
      res.error = why;
      return res;
    }
    gm = std::make_unique<GrammarMatcher>(r.grammar, token_table());
  }
  const double tok_wall = now_ms() - t_req;  // template + tokenizer
  if (on_accepted && !on_accepted(res)) {  // e.g. a stream whose client is gone before its first event
    res.finish_reason = "cancelled";
    return res;
  }

  // ---- the GPU turn, then a free slot (first come first served when every slot is busy) ----
  std::unique_lock<TurnLock> turn(turn_);
  check_healthy();
  struct PipelineUnwind {
    Engine& engine;
    int exceptions = std::uncaught_exceptions();
    ~PipelineUnwind() {
      if (auto* s = Gpu::PipelineRecovery::current(); s && s->failed && std::uncaught_exceptions() > exceptions)
        engine.fail_generation();
    }
  } pipeline_unwind{*this};
  // the image embeddings this request holds (Vision::embeddings): given back once it is done
  struct EndImages {
    vision::Vision* v;
    std::vector<vision::Digest> used;
    ~EndImages() {
      if (v && !used.empty()) v->end_request(used);
    }
  } end_images{vision_.get(), {}};
  // NI_ANE_ASYNC: switch the prefill FFN split on once its program is compiled (with the turn: it runs a startup check
  // through the model's buffers, and no request in flight keeps anything there between its steps)
  model_->ane_poll();
  const double t_slot = now_ms();
  Slot* picked = nullptr;
  bool queued = false, by_key = false;
  for (;;) {
    if (cancelled && cancelled()) {  // before a slot is picked: a client gone while its request waited takes none
      if (queued) {
        slot_queue_.erase(std::find(slot_queue_.begin(), slot_queue_.end(), arrival));
        turn_.notify();
      }
      res.finish_reason = "cancelled";
      return res;
    }
    if (slot_queue_.empty() || slot_queue_.front() == arrival)
      picked = pick_slot(keys, arrival, mmp, loops, r.cache_key, &by_key);
    if (picked) break;
    if (!queued) {
      slot_queue_.push_back(arrival);
#ifdef NI_PIPELINE_TEST
      pipeline_test_queued();
#endif
      queued = true;
      logi("chat: all %d slots are busy: a request waits for one (%zu waiting; --slots sets how many requests run "
           "at once)", int(slots_.size()), slot_queue_.size());
    }
    turn_.wait_event(turn_.events(), cancelled);  // a request ending frees its slot
    check_healthy();
  }
  if (queued) {
    slot_queue_.erase(std::find(slot_queue_.begin(), slot_queue_.end(), arrival));
    turn_.notify();  // the next one in line may find another slot free
    res.queue_ms = now_ms() - t_slot;
  }
  Slot& slot = *picked;
  // the slot is this request's until it returns: no other request picks it, and its KV cache goes to another request
  // only while this one waits for memory before its prefill (reserve_kv)
  struct SlotUse {
    Engine& en;
    Slot& s;
    ~SlotUse() {
      en.slot_pos_[&s - en.slots_.data()].store(int(s.tokens.size()), std::memory_order_relaxed);
      en.note_kv(s);
      s.busy = false;
      s.mem_wait = Slot::MemWait::none;
      --en.active_;
      en.turn_.notify();
    }
  };
  slot.busy = true;
  slot.arrival = arrival;
  ++active_;
  SlotUse slot_use{*this, slot};
  if (r.live) r.live->slot.store(int(&slot - slots_.data()), std::memory_order_relaxed);
  const double t_turn = now_ms();
  Seq& s = *slot.seq;
  slot.last_used = ++clock_;
  ++slot.gen;

  // ---- prefix reuse ----
  // (a looped model's KV holds the loop count that computed it: another count reads the prompt from the start)
  size_t common = dory_ && slot.loops != loops ? 0 : common_rows(slot, keys, mmp);
  if (dory_ && slot.loops != loops && !slot.tokens.empty())
    logi("chat: %d loops on slot %d, whose cache holds %d-loop KV: the prompt is read from the start", loops,
         int(&slot - slots_.data()), slot.loops);
  // SSD prefix cache (engine_disk.cpp): a stored state deeper than the slot's own is read into it once its KV cache is
  // reserved (below); the conversation the slot held goes to the SSD first, if the SSD lacks it and this request
  // leaves it behind (another conversation; with the loop count it was computed with), under the slot's key as it was.
  // A new conversation that took the slot for its prompt_cache_key and resumes nothing from the SSD either retires that
  // key's conversation: what the SSD has of the key goes first when room is needed (disk_replaced)
  pcache::Hit disk_hit;
  if (disk_) {
    const int ram = reuse_start(slot, common, n);
    disk_hit = disk_lookup(keys, n, ram, dory_ ? uint32_t(loops) : 0, mmp);
    const bool replaced = by_key && !disk_hit;
    if (replaced) disk_replaced(slot);
    disk_leaving(slot, disk_hit ? 0 : ram, false, replaced);
    if (disk_hit) {  // the slot's own state is not reused
      common = 0;
      slot.tokens.clear();
      slot.fills.clear();
      for (auto& c : slot.ckpts) c.pos = -1;
    }
  }
  slot.key = r.cache_key;
  ++slot.version;
  if (dory_) slot.loops = s.loops = loops;

  // ---- images: the embeddings of those in the rows to prefill (from the live state's end or the newest usable
  // checkpoint, as below), before any state changes, so a failure leaves the slot as it was ----
  std::vector<vision::EmbedRun> runs;
  int img_encoded = 0, img_reused = 0;  // images encoded now, from the embeddings of earlier requests
  double img_ms = 0;
  auto image_runs = [&](int from) {
    const double t0 = now_ms();
    for (size_t k = 0; k < mm.spans.size(); ++k) {
      const vision::ImageSpan& sp = mm.spans[k];
      if (sp.pos + sp.n <= from) continue;
      bool have = false;
      for (const vision::EmbedRun& run : runs) have = have || run.pos == sp.pos;
      if (have) continue;
      bool encoded = false;
      const Buffer emb =
          vision_->embeddings(images[k], img_src[k], [&](size_t b) { return make_room(slot, b); }, &encoded);
      end_images.used.push_back(images[k].digest);
      runs.push_back(vision::EmbedRun{sp.pos, sp.n, emb, 0, vision_->encoder().out_dim()});
      ++(encoded ? img_encoded : img_reused);
    }
    img_ms += now_ms() - t0;
    // what one conversation can hold now that the encoder's weights take their share of the budget (/v1/models)
    const size_t fixed = fixed_bytes_ + (vision_->encoder().loaded() ? vision_->encoder().weight_bytes() : 0);
    context_fit_ = int(std::min<size_t>(size_t(opts_.context), (budget_ > fixed ? budget_ - fixed : 0) /
                                                                   model_->kv_bytes_per_pos()));
  };
  if (mmp) {
    int from = 0;
    if (disk_hit) from = disk_hit.pos;  // (the images before it come with the state read from the SSD)
    else if (common == slot.tokens.size() && int(common) < n) from = int(common);
    else
      for (auto& c : slot.ckpts)
        if (c.pos > 0 && c.pos <= int(common) && c.pos < n) from = std::max(from, c.pos);
    try {
      image_runs(from);
    } catch (const vision::Error& ex) {
      res.finish_reason = "error";
      res.error = ex.what();
      return res;
    }
  }

  // ---- KV cache for the prompt and the first part of the answer (it grows further while decoding) ----
  // other slots' caches are given up only when the prompt itself does not fit: before them this slot's own, when
  // the prompt reuses none of it (no live state to continue, no checkpoint inside the common prefix: the prefill
  // starts at 0), so the new cache starts empty: nothing to copy, no transient second copy. Requests in flight keep
  // theirs: this one waits for them to end when only their memory would make room (while it waits, a request that
  // has started, or an earlier one, may take this slot's cache: the prefill then starts at 0, as below).
  const int kv_min = std::min(s.limit, n + 32), kv_want = std::min(s.limit, n + std::clamp(r.max_tokens, 0, 1024) + 32);
  auto fit_kv = [&] { return model_->reserve(s, kv_want) || model_->reserve(s, kv_min); };
  bool kv_ok = fit_kv();
  bool reuses = common > 0 && common == slot.tokens.size() && int(common) < n;
  for (auto& c : slot.ckpts) reuses = reuses || (c.pos > 0 && c.pos <= int(common) && c.pos < n);
  if (!kv_ok && !reuses && s.cap > 0) {
    drop_slot(slot);
    kv_ok = fit_kv();
  }
  note_kv(slot);  // (fit_kv reserves directly)
  if (!kv_ok && !reserve_kv_wait(slot, kv_min, cancelled, /*started=*/false)) {
    if (cancelled && cancelled()) {
      res.finish_reason = "cancelled";
      return res;
    }
    // what this conversation's cache can grow to now: the room left, less what a grow holds while it copies the old
    // rows (kv_grow.h), in reserve()'s 256-position steps, less the 32 the prompt reserves beyond itself
    const size_t per = model_->kv_bytes_per_pos(), used = g.allocated_bytes();
    const int fit = kvgrow::fit(s.cap, per, model_->kv_grow_held(s), budget_ > used ? budget_ - used : 0);
    res.finish_reason = "error";
    res.error = "insufficient memory: a " + std::to_string(n) + "-token prompt needs more KV cache than this Mac's "
                "memory budget for Kapitsa holds for this conversation now (" + std::to_string(fit) + " tokens)";
    res.prompt_limit = std::max(0, std::min(s.limit, fit / 256 * 256) - 32);
    res.memory_limit = true;
    logi("chat: refused a %d-token prompt on slot %d: its KV cache holds %d positions and can grow to %d in the "
         "memory budget (%.2f of %.2f GB in use), so at most %d prompt tokens", n, int(&slot - slots_.data()), s.cap,
         fit, used / 1e9, budget_ / 1e9, res.prompt_limit);
    return res;
  }
  double disk_ms = 0;  // (the SSD read: its own log line, not the template's time)
  bool from_disk = false;
  if (disk_hit) {
    const double t_disk = now_ms();
    if (disk_restore(slot, disk_hit)) common = slot.tokens.size(), from_disk = true;  // it is the live state now
    else model_->reset(s);                                                           // (no tokens: the prefill starts at 0)
    disk_ms = now_ms() - t_disk;
  }
  int start = 0;
  auto e = g.begin();
  if (common > 0 && common == slot.tokens.size() && int(common) < n) {
    start = int(common);  // live state continues (an empty slot has none: it may copy a prefix checkpoint below)
    if (prefix_ckpt_ && start == pbound)
      for (auto& c : slot.ckpts)
        if (c.prefix && c.pos != pbound) model_->save(*e, s, c, pbound);
  } else {
    const TurnCheckpoint* best = nullptr;
    for (auto& c : slot.ckpts)
      if (c.pos > 0 && c.pos <= int(common) && c.pos < n && (!best || c.pos > best->pos)) best = &c;
    // A prefix checkpoint another idle slot holds beyond what this slot can restore: its attention cache rows
    // [0, pos) are copied here and its recurrent state restored, then saved as this slot's own prefix checkpoint
    // (a new conversation takes an empty slot, but the shared system prompt need not be read again).
    TurnCheckpoint* donor_ck = nullptr;
    Slot* donor = nullptr;
    if (prefix_ckpt_ && prefix_copy_ && !mmp)
      for (auto& o : slots_) {
        if (&o == &slot || o.busy || o.seq->cap == 0) continue;
        const size_t l = common_rows(o, keys, nullptr);
        for (auto& c : o.ckpts)
          if (c.prefix && c.pos >= 64 && c.pos <= int(l) && c.pos < n && c.pos <= o.seq->cap && c.pos <= s.cap &&
              c.pos > (best ? best->pos : 0) && (!donor_ck || c.pos > donor_ck->pos))
            donor_ck = &c, donor = &o;
      }
    if (donor_ck && model_->copy_prefix(*e, *donor->seq, s, donor_ck->pos)) {
      model_->restore(*e, s, *donor_ck);
      for (auto& c : slot.ckpts) {
        c.pos = -1;
        c.query = false;
      }
      for (auto& c : slot.ckpts)
        if (c.prefix) model_->save(*e, s, c, donor_ck->pos);
      start = donor_ck->pos;
      if (dfl_) DFlash2::reset(*slot.dseq);
      if (lili_) NhDrafter::reset(*slot.lseq);
      logd("checkpoints: copied the prefix checkpoint at %d from slot %d to slot %d", start,
           int(donor - slots_.data()), int(&slot - slots_.data()));
    } else if (best) {
      model_->restore(*e, s, *best);
      start = best->pos;
      // the drafter ring as it was at that checkpoint (the live ring may have overwritten its window since); the
      // prefix checkpoint has none: the ring starts empty (rewind below marks [0, start) unusable)
      if (dfl_ && best->prefix) DFlash2::reset(*slot.dseq);
      else if (dfl_) dfl_->encode_ring_copy(*e, *slot.dckpts[size_t(best - slot.ckpts.data())], *slot.dseq);
      if (lili_ && best->prefix) NhDrafter::reset(*slot.lseq);
      else if (lili_) lili_->encode_copy(*e, *slot.lckpts[size_t(best - slot.ckpts.data())], *slot.lseq);
    } else {
      model_->reset(s);
    }
    logd("checkpoints: prompt diverges at %zu of %d, %s", common, n,
         start > 0 && (!best || start != best->pos) ? "copied from another slot"
         : best ? (std::string("restored ") + (best->prefix ? "prefix" : best->query ? "query" : "tool") + " checkpoint at " +
                 std::to_string(best->pos)).c_str()
              : "none usable, prefill from 0");
  }
  if (dfl_) {
    // the drafter ring keeps the entries of the reused prefix [0, start) that are still in its window
    if (start == 0) DFlash2::reset(*slot.dseq);
    else DFlash2::rewind(*slot.dseq, start);
  }
  if (lili_) {
    if (start == 0) NhDrafter::reset(*slot.lseq);
    else NhDrafter::rewind(*slot.lseq, start);
  }
  for (auto& c : slot.ckpts)
    if (c.pos > start) c.pos = -1;
  res.cached_tokens = start;
  res.cached_from_disk = from_disk && start > 0;
  res.cached_disk_bytes = res.cached_from_disk ? slot.disk_read_bytes : 0;
  if (start > 0) {  // (view(): which cache the reused positions came from)
    (from_disk ? ssd_hits_ : ram_hits_).fetch_add(1, std::memory_order_relaxed);
    (from_disk ? ssd_hit_tokens_ : ram_hit_tokens_).fetch_add(uint64_t(start), std::memory_order_relaxed);
  }
  LiveDecode* const live = r.live.get();  // progress for a display: relaxed stores, between cycles only
  if (live) live->prompt.store(n, std::memory_order_relaxed), live->cached.store(start, std::memory_order_relaxed),
      live->read.store(start, std::memory_order_relaxed), live->phase.store(1, std::memory_order_relaxed);
  if (on_prompt) on_prompt(res);
  std::copy(prompt.begin(), prompt.end(), s.tokens());
  // images: their positions (M-RoPE; none: the text-only path) and the rows that take their embeddings
  model_->set_rope_positions(s, n, mm.spans);
  if (mmp) {
    try {
      image_runs(start);  // normally nothing left: the rows were known before
    } catch (const vision::Error& ex) {
      drop_slot(slot);  // the state is no longer what slot.tokens says
      res.finish_reason = "error";
      res.error = ex.what();
      return res;
    }
  }
  s.embeds = runs.empty() ? nullptr : &runs;

  // ---- prefill ----
  // Clover decodes with its own loops below when no drafter loaded (else the DFlash2 loop runs its causal pathway); its
  // block diffusion samples nothing after the prompt (there a row's logits predict the row itself)
  Clover* const clover_own = dfl_ ? nullptr : clover_;
  const bool clover_diffusion = clover_own && !clover_own->self_spec();
  // template + tokenizer (before the turn) + slot pick (image encoding and an SSD read: logged apart)
  const double tok_ms = tok_wall + (now_ms() - t_turn) - img_ms - disk_ms;
  const AneStats ane0 = model_->ane_stats();  // the Neural Engine's busy time during this prefill (log)
  SamplingParams sp;
  sp.temperature = r.temperature;
  sp.top_p = r.top_p;
  sp.top_k = r.top_k;
  sp.seed = r.seed ? r.seed : uint32_t(std::random_device{}());
  // kapitsa#1286: a top_k the two-pass sampler cannot hold (<= 0: no truncation; above its 64) is sampled over the whole
  // vocabulary (sampler.h). Nemotron-H's KFlash tree loop (LiLiCorr, DSpark: full_tree) samples its verify's rows that
  // way (encode_accept_tree: each row at the RNG step its position's plain step takes; the acceptance keeps the longest
  // path whose drafts equal those samples, so every token is the target's own draw), so its drafter stays on, outside
  // batches. The other speculative loops' verifies and acceptances keep 64 candidates per row: plain steps there.
  // (Clover's own loops draw from the whole vocabulary already, its pick kernel applying no top-k: they are kept.)
  const bool full_tree = full_vocab(sp) && lili_ && kf_budget_;
  const bool full_steps = full_vocab(sp) && !clover_own && !full_tree;
  if (full_steps)
    logi("chat: top_k %d at temperature %.2f: sampled over the whole vocabulary, plain steps (kapitsa#1286)", sp.top_k,
         sp.temperature);
  else if (full_tree)
    logi("chat: top_k %d at temperature %.2f: sampled over the whole vocabulary, in KFlash's tree verify (kapitsa#1286)",
         sp.top_k, sp.temperature);
  // Structured output: the matcher's state. A reply held from its first token samples that token (in the prompt's last
  // chunk) under the grammar's first mask; with reasoning on the grammar starts after </think>.
  GrammarState gst;
  bool g_on = false;
  if (gm) {
    gst = gm->start();
    g_on = !think;
    if (!s.mask) {
      s.mask_words = gm->table()->words();
      s.mask = g.alloc(size_t(kf::kMaxRows) * size_t(s.mask_words) * 4, "grammar_mask");
    }
    if (g_on) {
      gm->fill_mask(gst, s.mask.as<uint32_t>());
      s.mask_rows = 1;
      s.mask_event = nullptr;
    }
  }
  struct MaskOff {  // no later pass of the slot reads a mask of this request's
    Seq& s;
    ~MaskOff() {
      s.mask_rows = 0;
      s.mask_event = nullptr;
    }
  } mask_off{s};
  // Thinking budget (src/engine/think_control.h): a hard cap on the first reasoning block, forced through the same row
  // masks as structured output (whose masks begin at </think>, so the two never mask the same row). Clover's own
  // decoding modes (no drafter) apply their generation_config controls instead.
  ThinkControl tc;
  bool think_off_enforced = false;  // Inkling-2 with thinking off: the cap of 0 below, not one the request set
  {
    int cap = think_cap_of(r.think_cap, r.thinking_budget);
    // Inkling-2 reads "Thinking effort level: 0" as a hint and reasons anyway in most replies (a few hundred characters
    // before the answer: every thinking-off run of `kapitsa bench` on Inkling-2-Mini ended in `length` with its 512
    // tokens spent on reasoning), so thinking off (effort none, enable_thinking false, a numeric effort of 0) is
    // enforced as a cap of 0 there, as thinking_control.hard_cap 0 does: <|content_thinking|> is forbidden where the
    // reply starts. A cap the request set stays as it is.
    if (ink2_ && cap < 0) {
      const std::string level = inkling2_thinking_level(r);
      if (level == "none" || level == "0") cap = 0, think_off_enforced = true;
    }
    // (thinking turned off: no reasoning to cap, and a control waiting for a <think> would keep the request out of
    // batches for its whole reply. A template that opens the reasoning all the same, thinking off or not, still gets
    // it capped: for a cap of 0, the close is then its first token.)
    const ojson& kw = r.template_kwargs;
    const bool think_off =
        kw.contains("enable_thinking") && kw["enable_thinking"].is_boolean() && !kw["enable_thinking"].get<bool>();
    // Inkling-2's "Thinking effort level: 0" is a prompt hint rather than a closed think tag, so a requested cap
    // still arms in kPre there (disarming at <|content_text|> if the model skips thinking, or enforcing the cap if
    // it still opens <|content_thinking|>).
    if (cap >= 0 && think_close_ >= 0 && !clover_own && (!think_off || think || ink2_)) {
      std::vector<int> forced = r.think_close_text.empty() ? std::vector<int>() : tok_.encode(r.think_close_text);
      forced.push_back(think_close_);  // (ThinkControl::start shortens it to fit the cap, think_close_for)
      const bool on_call =
          r.think_end_on_tool_call >= 0 ? r.think_end_on_tool_call > 0 : !(r.tools.empty() && r.deferred_tools.empty());
      tc.start(cap, std::move(forced), think_open_, think_close_, on_call ? tc_open_ : -1, think, &think_space_);
      if (!s.mask) {  // (the grammar's width, TokenTable::words(): a later structured-output request reuses the buffer)
        s.mask_words = (std::max(model_->vocab(), tok_.vocab_size()) + 31) / 32;
        s.mask = g.alloc(size_t(kf::kMaxRows) * size_t(s.mask_words) * 4, "grammar_mask");
      }
      // a cap of 0: on any model whose template leaves `<think>` to the model, the prompt's last chunk masks token 0
      // (`</think>` when already in_think, or forbidding `open` in kPre so the model cannot open reasoning on token 0),
      // unless a row-0 structured-output grammar already owns `s.mask` (`gm && g_on`)
      if (!(gm && g_on) && tc.near(1) &&
          tc.fill(s.mask.as<uint32_t>(), size_t(s.mask_words), s.tokens(), 0, 1, nullptr, 1) > 0) {
        s.mask_rows = 1;
        s.mask_event = nullptr;
      }
      res.think_cap = cap;
    } else if (r.think_cap == 0 && think_off) {  // (a cap of 0, from either field, turned thinking off: reported)
      res.think_cap = 0;
    } else if (cap > 0 && clover_own) {
      logi("chat: the thinking budget (%d tokens) is not enforced in Clover's own decoding (its generation_config "
           "controls apply)", cap);
    }
  }
  double t0 = now_ms();
  const int C = prefill_chunk_for(n - start);
  int p = start;
  int last_chunk_row = 0;
  int saved_ckpt = -1;  // the checkpoint this prefill saves (DFlash2: its ring snapshot follows the prompt commit)
  // The checkpoint this request's turn boundary overwrites: an invalid one, else one saved at a tool
  // response, else the oldest (NI_QUERY_CKPT=0: the oldest of all, as before). The template renders the
  // assistant turns after the last user query with their reasoning and those before it without, so when
  // the next query arrives, the prompt diverges from the live state right after the previous query: only
  // that query's checkpoint can be restored. Every request of a tool loop saves a checkpoint at its tool
  // response, and with "oldest first" two tool calls evicted the query's, so the next query re-prefilled
  // the whole conversation. Kept this way: the newest query checkpoint and the newest one (the tool
  // response a tool loop's next request restores when it diverges).
  const bool keep_query = keep_query_ckpts();
  const bool query = ends_with_query(r.messages);
  // the prefix checkpoint, saved while this prompt is read through pbound (not when the prefill starts at or past
  // it: the checkpoint then holds it already, or the state at pbound is gone)
  auto prefix_slot = [&]() {
    TurnCheckpoint* c = nullptr;
    for (auto& k : slot.ckpts)
      if (k.prefix) c = &k;
    logd("checkpoints: prefix boundary at %d", pbound);
    return c;
  };
  auto victim = [&]() {
    auto rank = [&](const TurnCheckpoint& k) { return k.pos < 0 ? 0 : keep_query && k.query ? 2 : 1; };
    TurnCheckpoint* c = nullptr;
    for (auto& k : slot.ckpts)
      if (!k.prefix && (!c || rank(k) < rank(*c) || (rank(k) == rank(*c) && k.pos < c->pos))) c = &k;
    logd("checkpoints: %s boundary at %d overwrites %s", query ? "query" : "tool", boundary,
         c->pos < 0 ? "an empty one" : (std::string(c->query ? "query" : "tool") + " at " + std::to_string(c->pos)).c_str());
    c->temporary = false;
    c->query = query;
    saved_ckpt = int(c - slot.ckpts.data());
    return c;
  };
  // NI_SHORTPF: a checkpoint inside a chunk is captured by the pass itself (one weight pass for
  // the whole new suffix); otherwise the chunk is split so the checkpoint lands exactly.
  const bool in_pass = model_->can_snapshot();
  // NI_MTP_DEFER (default on): the last chunk's MTP history rows go into their own command buffer behind
  // the trunk's, so the first token (sampled by the trunk pass) is out before they run; the first
  // speculative cycle is queued after them. 0 keeps them in the trunk's command buffer. With DFlash2 the
  // same switch defers the drafter's context commit of the prompt rows (the first drafting pass reads it).
  static const bool mtp_defer = [] {
    const char* v = getenv("NI_MTP_DEFER");
    return !(v && !strcmp(v, "0"));
  }();
  std::unique_ptr<Encoder> mtp_e;
  // DFlash2: every prefill pass below (each schedule, in-pass checkpoints, a chunk rerun after a failed
  // Neural Engine split) captures the target layers' outputs of the prompt rows the drafter can still see,
  // [max(start, n - 2047), n); the drafter projects them into its context ring after the last chunk.
  if (dfl_) dfl_->begin_prefill(n, start);
  if (lili_) lili_->begin_prefill(n, start);
  // Other requests take their turns between chunks up to the first row the drafter captures (its capture buffer is
  // shared); from there the prefill runs to its end (at most two chunks).
  const int capture_from = dfl_ ? std::max(start, n - DFlash2::kCtxKeep)
                         : lili_ ? std::max(start, n - lili_->window())
                                 : n;
  double t_enc = 0, h_commit = 0;  // the last chunk's commit: ms since t0, host clock
  // NI_VPF: a short cached suffix (an agent turn adds a few rows to a prefix of thousands) runs as decode-side
  // verify passes instead of the small-prefill path. A pass streams the model's weights once whatever its row
  // count, and the decode kernels stream them at ~2x the rate of the small-prefill GEMMs (measured on this M5 Pro:
  // 210 vs 53-115 GB/s): a 16-row pass costs ~90 ms at a 16K prefix, where the prefill path costs ~120 ms plus
  // ~7.6 ms a row. The rows are a chain, which is exactly what a verify pass verifies (row t at position pos + t,
  // its state its predecessors' fold), so a cached turn's suffix is the work of a draft cycle's verify.
  // NI_VPF=0 turns it off; NI_VPF_MAX (default 64) bounds the suffix's rows. Gated on a request that is nothing
  // but such a suffix: one chunk, no prefix checkpoint inside it, no grammar mask, no image rows. A turn boundary
  // inside the suffix needs the state folded up to that row for its checkpoint (the plain path takes the same
  // checkpoint from its chunk's snapshot, for free), so the fold is a pass the passes mode pays and the short ones
  // cannot afford: NI_VPF_SPLIT_MIN (default 25) hands a suffix that holds a boundary and is shorter than that
  // back to the plain path.
  static const bool vpf_on = [] {
    const char* v = getenv("NI_VPF");
    return !(v && v[0] == '0' && v[1] == 0);
  }();
  // NI_VPF=1 forces it on a target the default leaves out (a MoE one): a verify reads the union of its rows'
  // routed experts, so "one weight pass whatever the rows" does not hold there and only the dense case
  // keeps it on by default today
  static const bool vpf_forced = [] {
    const char* v = getenv("NI_VPF");
    return v && v[0] == '1' && v[1] == 0;
  }();
  // DFlash2's prompt-capture hook covers the last 2047 rows of the prompt (kCtxKeep), and a wide pass whose first
  // row lies below it is a fatal: a longer suffix must not enter this path. The cap is where the prefill path stops
  // being the slower one: it used to be 128 rows on the measurement "116 rows at a 16K prefix costs 757 ms as verify
  // passes against 994 ms on the prefill path (64 rows 491 against 527)", but that prefill number was the
  // short-prefill families', and a 64..128-row chunk takes the tensor-op GEMM now (Qwen35::sp_qmt_pref): at a 16K
  // prefix a 73-row suffix costs 434/433 ms as passes against 373/379 ms on the prefill path, a 124-row one 665/673
  // against 442/452. Below the boundary it is the other way round, and 47 and 55 rows still take the staged GEMMs
  // (447 and 484 ms on the prefill path against 399 and 378 as passes), so the cap is 64, the short-prefill boundary
  static const int vpf_max = [] {
    const char* v = getenv("NI_VPF_MAX");
    return std::min(2047, v ? std::max(0, atoi(v)) : 64);
  }();
  // A turn boundary inside the suffix costs a fold (encode_flush) up to that row so the checkpoint's state is
  // material, and the plain path gets the same checkpoint for free from its chunk's snapshot hook. The fold is a
  // whole weights pass (~70 ms at a 16K prefix), so on a suffix short enough that the passes' saving does not cover
  // it the plain
  // path is faster, and the plain path's own cost steps up as its small-T passes gain a pass. Measured on this M5
  // Pro at a 16K cached prefix, two interleaved legs a setting, the boundary inside the suffix: 21 rows 209/209 ms on
  // the prefill path against 169/169 as passes, 24 rows 214/214 against 237/236, 25 rows 266/266 against 237/235, 26
  // rows 266/268 against 237/238, 30 rows 269/269 against 280/280, 38 rows 339/339 against 290/290. The crossover
  // is between 24 and 25 rows, so NI_VPF_SPLIT_MIN is 25: a shorter suffix holding a boundary takes the plain path,
  // a longer one the passes. The fallback is the path the request took before the passes existed, so it cannot be
  // slower than it; a suffix without a boundary inside is unaffected at any length. Rows alone do not decide it - the
  // fold splits the suffix into two pass-quantised pieces, so where the boundary sits matters too, and the one size
  // measured above the crossover where the passes lose is 30 rows (280/280 against 269/269 on the plain path, the
  // tail after its fold just passing a pass boundary), which a row threshold cannot express.
  static const int vpf_split_min = [] {
    const char* v = getenv("NI_VPF_SPLIT_MIN");
    return v ? std::max(0, atoi(v)) : 25;
  }();
  // one pass: the widest whole-tile count the target's verify holds (Qwen35::vpf_pass_rows: 32 on a dense target at
  // the NI_VPF weight floor, else 8/16), as much of the suffix as fits in one weights read (~90 ms at 16K whether the
  // pass is 16 or 32 rows); a pass of 8 where the target does not verify wide, which encode_verify8 always runs.
  // NI_VPF_WIDE=0 keeps a wide target at 8 rows. The target's tables are sized at load from the same call, not here.
  static const bool vpf_wide = [] {
    const char* v = getenv("NI_VPF_WIDE");
    return !(v && v[0] == '0' && v[1] == 0);
  }();
  // the pass width comes from Qwen35::pass_rows (Qwen35::vpf_pass_rows at load), not from the verify buffers' capacity:
  // the drafter raises that capacity to its own drafting width, which is not what NI_VPF_ROWS asks for
  const int vpf_cap = q35_ ? q35_->pass_rows() : 8;
  const int vpf_pass = !vpf_wide || vpf_cap <= 8 ? 8 : vpf_cap;
  int vpf_samp = -1;  // the row of samples() that holds such a suffix's first token
  // The last two chunks' command buffers (committed): at most two chunks run ahead of the host, so a request that
  // arrives during a long prefill is seen within a chunk (encoding is far faster than the GPU: a 20K prompt's chunks
  // would all be queued in milliseconds). The GPU still always has the next chunk queued.
  // NI_PREFILL_GROUP: how many plain chunks the model runs as one layer-major group (1: the chunks one at a time,
  // which is every model but Qwen4Exp's; Qwen4Exp ships 4 only while its streamed expert store is incomplete, and
  // gives 1 with every expert resident, for a split's share, for layer debugging and for NI_PREFILL_GROUP=1
  // (q20::group_chunks); the engine's own cap keeps Ts[] below in bounds)
  const int pgroup = std::min(model_->prefill_group(), 8);
  std::unique_ptr<Encoder> last, last2;
  while (p < n) {
    if (last2) {
      last2->wait();
      last2.reset();
    }
    if (cancelled && cancelled()) {
      if (last) last->wait();
      e.reset();
      if (dfl_) dfl_->end_prefill();
      if (lili_) lili_->end_prefill();
      // Keep only checkpoints from the reused prefix. A checkpoint saved by this unfinished prefill may not
      // have its matching drafter ring yet: that snapshot is committed when the whole prompt has been read.
      const TurnCheckpoint* keep = nullptr;
      const int before = std::min(start, int(common));
      for (auto& c : slot.ckpts) {
        if (c.pos > before) c.pos = -1;
        if (c.pos > 0 && (!keep || c.pos > keep->pos)) keep = &c;
      }
      if (keep) {
        auto rewind = g.begin();
        model_->restore(*rewind, s, *keep);
        if (dfl_) {
          if (keep->prefix) DFlash2::reset(*slot.dseq);
          else dfl_->encode_ring_copy(*rewind, *slot.dckpts[size_t(keep - slot.ckpts.data())], *slot.dseq);
          DFlash2::rewind(*slot.dseq, keep->pos);
        }
        if (lili_) {
          if (keep->prefix) NhDrafter::reset(*slot.lseq);
          else lili_->encode_copy(*rewind, *slot.lckpts[size_t(keep - slot.ckpts.data())], *slot.lseq);
          NhDrafter::rewind(*slot.lseq, keep->pos);
        }
        rewind->commit_and_wait();
        slot.tokens.assign(keys.begin(), keys.begin() + keep->pos);
        slot.img_spans.clear();
        slot.img_digests.clear();
        for (size_t i = 0; i < mm.spans.size(); ++i)
          if (mm.spans[i].pos + mm.spans[i].n <= keep->pos) {
            slot.img_spans.push_back(mm.spans[i]);
            slot.img_digests.push_back(mm.digests[i]);
          }
        s.embeds = nullptr;
        disk_filled(slot, keep->pos, keep->pos);  // trim the discarded suffix without assigning new KV provenance
        slot.live_ok = false;
        ++slot.gen;
        ++slot.version;
        logd("checkpoints: cancelled prefill kept the completed checkpoint at %d", keep->pos);
      } else {
        drop_slot(slot);
      }
      res.prefill_ms = now_ms() - t0;
      res.finish_reason = "cancelled";
      if (live) live->phase.store(3, std::memory_order_relaxed);
      logi("chat: cancelled during prefill at %d of %d tokens after %.0f ms", p, n, res.prefill_ms);
      return res;
    }
    // a chunk is long: the turn goes to a waiting request at once (no NI_TURN_MS)
    if (p > start && p <= capture_from && contended(false)) {
      if (last) last->wait();  // the chunks so far (e holds nothing yet)
      if (dfl_) dfl_->end_prefill();
      if (lili_) lili_->end_prefill();
      yield_turn(res);
      if (dfl_) dfl_->begin_prefill(n, start);
      if (lili_) lili_->begin_prefill(n, start);
    }
    int T = prefill_chunk_rows(C, p, n, prefill_even_chunks() && !model_->ane_split_on());
    // NI_VPF: a request whose whole new suffix is a few rows over a long cached prefix (an agent turn) runs the
    // suffix as verify passes: one pass per up to 32 rows (16 or 8 where the target verifies narrow, NI_VPF_ROWS), the sampler of the
    // last row giving the reply's first token. Its rows are chain rows, exactly what the verify pass verifies, and
    // its GDN recurrent state is left pending (commit_rows) exactly as a decode cycle leaves the rows it accepted:
    // the first decoding pass folds them. The drafter's prefill capture hook is armed above and encodes these rows
    // too, so its ring stays in step (the suffix ends the prompt). The turn boundary's checkpoint is saved between
    // two passes; a prefix checkpoint inside the suffix or a grammar mask keeps the old path.
    // A pass costs the same whatever the prefix (the weights are the traffic), so a prefix this short is a case the
    // prefill path already runs cheaply: 1K cached rows is the floor measured to win at 4K and 16K.
    // The default covers a dense target big enough that a narrow prefill pays for a
    // whole weight pass. On the 27B a 39-58-row suffix prefills in 250-490 ms while a verify pass costs ~95 ms
    // whatever the target, so the pass wins there; on the 4B the same suffix prefills in ~53 ms and the pass costs
    // it ~30-40 ms (39/40/45 rows, 4K and 16K prefixes, replies identical either way), so it loses. The weight
    // scale hidden*intermediate*layers separates the two cases (27B 5.7e9, 4B 7.5e8). The floor is placed at
    // 3e9, above the middle (a 9B-class target lands around 2e9), so a target between the two ends keeps
    // the prefill path today, which is the older behaviour.
    // MoE targets (whose verify reads the union of its rows' experts) and targets whose tables hold 8 rows need
    // NI_VPF=1 too.
    long long vpf_scale = 0;
    if (q35_) {
      const Qwen35Config& vcfg = q35_->config();
      vpf_scale = (long long)vcfg.hidden * vcfg.dense_I * vcfg.layers;
    }
    // the default case: a dense target at the weight floor whose drafter drafts a 16-row block (DFlash2). A dense
    // target whose drafter drafts 8 rows keeps the prefill path, whatever capacity the pass sized for itself.
    // and a suffix the prefill path would read on the staged short-prefill GEMMs, not on the 64-row tensor tile
    // (Qwen35::tile_pass: from NI_QMT_MIN rows, 17 on the matrix class, and only for a
    // pack whose dense projections are all 4-bit group 64, the tile's format): the passes won
    // against the staged GEMMs (above), and the tile wins against the passes. Mac mini M6 (12 cores), the 27B with a
    // 16-row block and the tile from 17 rows, a cached turn's prefill as passes against the prefill path, two
    // interleaved rounds: 25 rows 377 / 382 -> 223 / 224 ms, 32 rows 419 / 422 -> 227 / 228, 45 rows 431 / 434 ->
    // 241 / 240, 56-58 rows 558-567 -> 249-257; 23 rows (never passes: the boundary) and 69-92 rows the same.
    const bool vpf_default =
        q35_ && !q35_->config().moe && vpf_scale >= 3000000000LL && q35_->drafter_wide() && q35_->verify_wide_ok() &&
        !q35_->tile_pass(n - p);
    // a boundary inside the suffix makes the passes fold at it for the checkpoint; under vpf_split_min rows that
    // fold costs more than the passes save, so the plain path (which snapshots the checkpoint mid-chunk) keeps it
    const bool vpf_split = boundary > p && boundary < n && n - p < vpf_split_min;
    // (a full-vocabulary request's first token is sampled by the prefill's own step, sample_full: the verify chain's
    // sampler holds kTopkMax candidates, kapitsa#1286)
    const bool vpf = vpf_on && q35_ && dfl_ && !lili_ && !spec_ && verify_pass_ok(sp) && (vpf_forced || vpf_default) &&
                     p == start && p >= 1024 && T == n - p && n - p <= vpf_max && pbound <= p && !s.embeds &&
                     s.mask_rows == 0 && !vpf_split;
    if (!vpf && q35_ && dfl_ && p >= 1024 && n - p <= vpf_max)  // (why a cached short suffix took the prefill path)
      logd("prefill: %d suffix rows after %d cached, not as verify passes:%s%s%s%s%s%s%s%s", n - p, p, vpf_on ? "" : " NI_VPF=0",
           full_vocab(sp) ? " whole vocabulary" : "", vpf_forced || vpf_default ? "" : " not the default (MoE, size, drafter, tile)",
           p == start ? "" : " not the cache's end", T == n - p ? "" : " more than one chunk", pbound <= p ? "" : " a boundary before",
           s.embeds || s.mask_rows ? " images or a mask" : "", vpf_split ? " split (a boundary, under NI_VPF_SPLIT_MIN)" : "");
    Checkpoint* snap = nullptr;
    int snap_at = boundary;
    if (pbound > p && pbound < p + T) {
      // the prefix checkpoint comes first; a chunk that holds the turn boundary too is cut at it (one snapshot per pass)
      if (in_pass && !model_->ane_splits(T) && !(boundary > p && boundary < p + T)) {
        snap = prefix_slot();
        snap_at = pbound;
      } else {
        T = pbound - p;
      }
    } else if (!vpf && boundary > p && boundary < p + T) {
      // NI_SHORTPF captures the checkpoint inside the pass; a chunk the NI_ANE split would run is cut at
      // the boundary instead (the split's two-half wavefront does not capture mid-chunk state).
      if (in_pass && !model_->ane_splits(T)) snap = victim();
      else T = boundary - p;
    }
    // NI_ANE=1: a chunk that runs the GPU + Neural Engine FFN split saves the recurrent state and
    // is waited for, so that it can run again on the GPU alone if the split fails.
    const bool split = !vpf && !snap && model_->ane_splits(T);
    if (split) {
      if (!ane_ck_) ane_ck_ = std::make_unique<Checkpoint>(model_->new_checkpoint());
      model_->save(*e, s, *ane_ck_, p);
    }
    // NI_PREFILL_GROUP: the next pgroup chunks as one layer-major group, when every one of them is plain - no
    // checkpoint or split inside one, no image rows or grammar mask (the group path has no snapshot and no
    // sample), and none of them the pass's last chunk (that one samples and runs alone). A save point
    // (pbound / boundary) inside a chunk cuts it and ends the walk; one at a chunk's end is fine as the
    // group's end - the saves below run after the group, whose state is the state after its last chunk - so
    // the walk stops there rather than make it an inner end, where the post-group save would capture the
    // wrong GDN/KV state. Under two plain chunks the walk yields nothing and the chunk path runs. A group
    // runs as one iteration, so the chunk-start contention check above happens once per group: the yield's
    // granularity becomes the group, bounded at pgroup chunks (<= 8) rather than one.
    int Ts[8];
    int nc = 0;
    if (pgroup >= 2 && !s.embeds && s.mask_rows == 0) {
      const bool even = prefill_even_chunks() && !model_->ane_split_on();
      int pos = p;
      while (nc < pgroup && pos < n) {
        const int Tc = prefill_chunk_rows(C, pos, n, even);
        if (pos + Tc == n) break;  // the pass's last chunk: it samples and runs alone
        if (model_->ane_splits(Tc)) break;
        if ((pbound > pos && pbound < pos + Tc) || (boundary > pos && boundary < pos + Tc)) break;
        Ts[nc++] = Tc;
        pos += Tc;
        if (pbound == pos || boundary == pos) break;  // a save at this end: the group's, never an inner one
      }
      if (nc < 2) nc = 0;
    }
    if (nc >= 2) {
      model_->encode_prefill_group(*e, s, p, Ts, nc);
      // the MTP history: every group row's next token is known (the group is never the pass's last chunk)
      if (spec_) q35_->encode_mtp_prefill_group(*e, s, p, Ts, nc);
      T = 0;
      for (int c = 0; c < nc; ++c) T += Ts[c];  // the common tail below: p += T, the saves, the commit
    } else if (vpf) {
      logd("prefill: %d suffix rows after %d cached as verify passes (NI_VPF)", n - p, p);
      int q = p;
      // the suffix's rows [q, upto) as verify passes: as many rows a pass as NI_VPF_ROWS gave the target's verify (32, 24
      // or 16), and 8 for what is left under 16
      auto vpf_rows = [&](int upto) {
        while (q < upto) {
          const int left = upto - q;
          // the widest tile that fits (32, 24, 16: the ceiling of 32/24 and of 16/8), else the rows left when they are
          // under 8: those run the tree-less 8-row verify, so a suffix never needs a partial tile
          const int R = (vpf_pass >= 32 && left >= 32) ? 32
                        : (vpf_pass >= 24 && left >= 24) ? 24
                        : (vpf_pass >= 16 && left >= 16) ? 16
                                                         : std::min(8, left);
          q35_->encode_verify_chain(*e, s, q, R, sp);
          q35_->commit_rows(s, R);
          vpf_samp = R - 1;  // the last pass's last row: the token after the prompt's last row
          q += R;
        }
      };
      // the turn boundary inside the suffix: its checkpoint is the state after the rows before it, so fold those
      // (a pass leaves them pending) and save it, exactly as the plain path does when its chunk reaches p == boundary
      if (boundary > p && boundary < n) {
        vpf_rows(boundary);
        q35_->encode_flush(*e, s);
        model_->save(*e, s, *victim(), boundary);
      }
      vpf_rows(n);
    } else {
      model_->encode_prefill(*e, s, p, T, sp, 0, p + T == n && !clover_diffusion, snap, snap ? snap_at - p : 0);
    }
    // MTP history: pairs (hidden_i, token_{i+1}) for prompt rows whose next token is known
    const bool defer = !vpf && spec_ && mtp_defer && !split && p + T == n;
    if (nc < 2 && !vpf && spec_ && !defer) q35_->encode_mtp_prefill(*e, s, p, std::min(p + T, n - 1) - p, 0);
    if (defer) {
      mtp_e = g.begin();
      q35_->encode_mtp_prefill(*mtp_e, s, p, std::min(p + T, n - 1) - p, 0);
    }
    if (split) {
      wait_split(*e);
      if (!model_->ane_finish_chunk()) {
        // rerun on the GPU alone; it captures the chunk's rows for the drafter again (the hook is armed)
        e = g.begin();
        model_->restore(*e, s, *ane_ck_);
        model_->encode_prefill(*e, s, p, T, sp, 0, p + T == n && !clover_diffusion);
        if (spec_) q35_->encode_mtp_prefill(*e, s, p, std::min(p + T, n - 1) - p, 0);
        e->commit_and_wait();
      }
      e = g.begin();
    }
    last_chunk_row = n - 1 - p;
    p += T;
    // A client may trim the last message before it sends the next turn. Keep an already computed
    // chunk boundary in a spare checkpoint, leaving the other one for the exact turn boundary.
    if (trimmed_turn_cache_ && !dfl_ && !lili_ && !mmp && start == 0 && p >= C && p > pbound && boundary - p >= 64 &&
        boundary - p < C + 64 && slot.ckpts[0].pos < 0 && slot.ckpts[1].pos < 0) {
      slot.ckpts[0].temporary = true;
      slot.ckpts[0].query = false;
      model_->save(*e, s, slot.ckpts[0], p);
    }
    if (p == pbound) model_->save(*e, s, *prefix_slot(), pbound);
    if (p == boundary) model_->save(*e, s, *victim(), boundary);
    // DFlash2: once every prompt row is captured (a rerun included), disarm the hook and project the rows into
    // the drafter's ring: behind the trunk's command buffer, encoded while the GPU runs it (the first token
    // does not wait for it; the first drafting pass is queued after it), or in it with NI_MTP_DEFER=0
    // The ring snapshot of the checkpoint saved by this prefill (at the turn boundary, near n) is taken right after
    // the commit: it then holds the window before the checkpoint for a later restore.
    const bool dfl_commit = dfl_ && p == n;
    auto commit_ring = [&](Encoder& en) {
      dfl_->encode_prefill_commit(en, *slot.dseq);
      if (saved_ckpt >= 0) dfl_->encode_ring_copy(en, *slot.dseq, *slot.dckpts[size_t(saved_ckpt)]);
    };
    if (dfl_commit) dfl_->end_prefill();
    if (dfl_commit && !mtp_defer) commit_ring(*e);
    // LiLiCorr: the drafter's context, the captured prompt rows projected into its ring, and the snapshot of the
    // checkpoint this prefill saved: behind the trunk's command buffer as for DFlash2 (the first token does not
    // wait for it; the first drafting pass is queued after it), or in it with NI_MTP_DEFER=0
    const bool lili_commit = lili_ && p == n;
    auto commit_lili = [&](Encoder& en) {
      lili_->encode_prefill_commit(en, *slot.lseq);
      if (saved_ckpt >= 0) lili_->encode_copy(en, *slot.lseq, *slot.lckpts[size_t(saved_ckpt)]);
    };
    if (lili_commit) lili_->end_prefill();
    if (lili_commit && !mtp_defer) commit_lili(*e);
    if (live) e->on_completed([lv = r.live, done = p] { lv->read.store(done, std::memory_order_relaxed); });
    e->commit();
    if (p == n) {
      t_enc = now_ms() - t0;  // until the last chunk's commit
      h_commit = Encoder::host_ms();
    }
    if (dfl_commit && mtp_defer) {
      mtp_e = g.begin();
      commit_ring(*mtp_e);
    }
    if (lili_commit && mtp_defer) {
      mtp_e = g.begin();
      commit_lili(*mtp_e);
    }
    if (mtp_e) mtp_e->commit();  // queued behind the trunk; waited for by the first spec cycle's buffer
    if (p < n) {
      last2 = std::move(last);
      last = std::move(e);
      e = g.begin();
    }
  }
  e->wait();
  // NI_VPF: the short suffix's rows ran as verify passes, whose sampler wrote one token per row; the last row's is
  // the reply's first token (the small-prefill path samples it in its last chunk's pass instead)
  if (vpf_samp >= 0) s.tokens()[n] = q35_->samples()[vpf_samp];
  s.embeds = nullptr;
  s.mask_rows = 0;  // (the first token's mask, if any, was the last chunk's)
  const double h_woke = Encoder::host_ms();
  res.prefill_ms = now_ms() - t0;
  res.prefill_exact = images.empty() && res.yields == 0;
  if (res.prefill_exact) disk_note_prefill(n - start, res.prefill_ms);
  const std::string store_prompt = store_note(model_.get(), "prompt", n - start);
  // Neural Engine split: how busy the ANE was over the prefill. Near 100% it, not the GPU, is the bottleneck (a
  // smaller share would be faster: ane_calib --wave --write); the share is set for the GPU to be the bottleneck.
  if (const AneStats& a1 = model_->ane_stats(); a1.chunks > ane0.chunks)
    logi("prefill: Neural Engine busy %.0f%% of %.0f ms over %d split chunks (%d evaluations)",
         100 * (a1.ane_ms - ane0.ane_ms) / std::max(res.prefill_ms, 1.0), res.prefill_ms, a1.chunks - ane0.chunks,
         a1.evals - ane0.evals);
  const double gpu_last = e->gpu_ms();
  // last chunk: commit -> GPU start, GPU end -> this thread awake (host clock)
  const double lat_start = e->gpu_start_host_ms() - h_commit, lat_wake = h_woke - e->gpu_end_host_ms();
  slot.tokens = keys;
  slot.img_spans = mm.spans;
  slot.img_digests = mm.digests;
  const int yields_prefill = res.yields;

  // ---- decode ----
  // Between two cycles (steps) the request gives its turn to the requests waiting for one (contended()): it parks
  // first, so that nothing of its own is in flight and nothing it needs next is left in the model's or drafter's
  // shared buffers (another request's passes reuse them): DFlash2 and LiLiCorr commit the rows the cycle kept to the
  // drafter's ring (the next drafting half would have), MTP keeps the hidden rows its next pass reads in the slot.
  // A request alone never parks: its cycles are exactly those of a single request.
  // A tool call written inside the reasoning, with nothing after it but the end of the turn, is returned as a
  // tool call (Qwen3.6 sometimes stops without closing its think block); see OutputParser. NI_THINK_TOOLCALLS=0
  // leaves it in the reasoning, as before.
  static const bool think_tools = [] {
    const char* v = getenv("NI_THINK_TOOLCALLS");
    return !(v && v[0] == '0' && v[1] == 0);
  }();
  // The tools a call may name: the deferred ones too, which the model calls from their definitions in the conversation
  const ojson call_tools = r.call_tools();
  // (Nemotron-H, Dory and Flint: the whitespace before </think> stays in the reasoning, as their templates render
  // returned turns, unless the template writes a newline of its own there: think_ws_; the Nano 9B v2's tags as text;
  // Flint's calls in GLM's markup)
  OutputParser parser(tok_, think_open_, think_close_, tc_open_, tc_close_, think, !call_tools.empty(), call_tools,
                      ink2_ ? false : think_tools,
                      ((nh_ != nullptr || dory_ != nullptr || flint_ != nullptr) && think_ws_) || ink2_ != nullptr,
                      text_tags_,
                      ink2_ ? CallFormat::Inkling2 : flint_ ? CallFormat::Glm : hy4_ ? CallFormat::Hy4 : CallFormat::QwenXml);
  const auto& eos = stop_ids_;
  double t1 = now_ms();
  int gen = 0;
  StopFilter stop_filter(r.stop);
  std::string finish;
  // structured output: </think> ends a speculative loop running the reasoning (g_in_spec), whose drafts and verify
  // know no grammar; the constrained loop below takes the reply from there (g_break)
  bool g_in_spec = false, g_break = false;
  // thinking budget: a loop that cannot mask its rows (tc_rows: the most tokens it samples unmasked after a handled one)
  // gives the reply to the constrained loop before a sample can reach the cap (tc_break); the plain loop's step in
  // flight then has sampled a token not handled yet (tc_unhandled)
  int tc_rows = 0;
  bool tc_break = false, tc_unhandled = false;
  // NI_TRACE_TOKENS=<file> (tests: batched against single-stream outputs): each speculative cycle's tokens and the
  // margin between the two largest logits of the row that chose each, one JSON line per request at its end
  static const char* trace_path = getenv("NI_TRACE_TOKENS") && *getenv("NI_TRACE_TOKENS") ? getenv("NI_TRACE_TOKENS")
                                                                                         : nullptr;
  std::vector<int> tr_ids;  // every handled token, in order (the trace's "ids")
  // Handles one generated token; returns false when generation must stop (finish is set), or when a speculative loop
  // gives the reply to the constrained loop (g_break).
  auto handle = [&](int t) -> bool {
    if (cancelled && cancelled()) {
      finish = "cancelled";
      return false;
    }
    // a model split across Macs whose other Macs stopped answering: this token's pass did not run there
    if (std::string why = model_->lost(); !why.empty()) {
      finish = "error";
      res.error = "the model is split across Macs and " + why;
      return false;
    }
    ++gen;
    if (trace_path) tr_ids.push_back(t);
    if (live) live->tokens.store(gen, std::memory_order_relaxed);
    if (std::find(eos.begin(), eos.end(), t) != eos.end()) {
      finish = "stop";
      return false;
    }
    if (gm) {
      if (g_on) {
        if (!gm->advance(gst, t)) {  // (the masks allow only what the grammar does: a bug if it happens)
          finish = "error";
          res.error = "structured output: a token outside the grammar was sampled";
          logi("chat: %s (token %d)", res.error.c_str(), t);
          return false;
        }
      } else if (t == think_close_) {
        g_on = true;
        g_break = g_in_spec;
      }
    }
    if (parser.in_think()) ++res.reasoning_tokens;
    tc.push(t);
    if (tc_rows > 0 && tc.near(tc_rows)) tc_break = true;
    ChatDelta d = parser.push(t);
    stop_filter.filter(d.content);
    if (!stop_filter.matched().empty()) {
      finish = "stop";
      res.stop_sequence = stop_filter.matched();
    }
    res.reasoning += d.reasoning;
    res.content += d.content;
    for (auto& tc : d.tool_calls) res.tool_calls.push_back(tc);
    if (!d.reasoning.empty() || !d.content.empty() || !d.tool_calls.empty())
      if (!on_delta(d)) finish = "cancelled";
    if (finish.empty() && gen >= r.max_tokens) finish = "length";
    return finish.empty() && !g_break && !tc_break;
  };
  // KV room for `want` positions between two cycles, with nothing of this request in flight: as reserve_kv, but
  // when other requests' caches hold the memory, park and wait for them to end (park() makes the request's state its
  // slot's alone)
  auto grow_kv = [&](int want, const std::function<void()>& park) {
    if (reserve_kv(slot, want, true)) return true;
    if (active_ <= 1) return false;
    park();
    return reserve_kv_wait(slot, want, cancelled, true);
  };
  int fed_until = n;  // exclusive: tokens whose effect is in the live state
  int req_cycles = 0;  // DFlash2 cycles of this request
  const int depth = spec_ ? opts_.spec_depth : 0;
  KfWrap kfw;  // this request's KFlash: its decode loop asks it for the rows of a cycle and tells it what the cycle wrote
  kfw.source = kflash_source();
  if (kf_lookup_k_ > 0) kfw.lookup.emplace(kf_lookup_k_, kf_row_cost_);  // (per request: the rows are a function of its own tokens)
  int kf_rows = 1;  // rows of the cycle in flight (cycle_done's report)
  auto cycle_done = [live, &kfw, &kf_rows](int m) {  // a decode cycle wrote m tokens (for a display)
    kfw.cycle(m, kf_rows);
    kf_rows = 1;
    if (!live) return;
    live->last.store(m, std::memory_order_relaxed);
    live->cycles.fetch_add(1, std::memory_order_relaxed);
  };
  std::vector<int> tr_tok;
  std::vector<float> tr_margin;
  const std::function<void(const float*, int, const int*)> trace_fn = [&](const float* rows, int m, const int* toks) {
    const int V = model_->vocab();
    for (int j = 0; j < m; ++j) {
      const float* l = rows + size_t(j) * size_t(V);
      float a = -INFINITY, b = -INFINITY;
      for (int v = 0; v < V; ++v)
        if (l[v] > a) b = a, a = l[v];
        else if (l[v] > b) b = l[v];
      tr_tok.push_back(toks[j]);
      tr_margin.push_back(a - b);
    }
  };
  if (live) live->spec.store(full_steps ? 0 : lili_ ? 3 : dfl_ ? 2 : depth > 0 ? 1 : 0, std::memory_order_relaxed),
      live->phase.store(2, std::memory_order_relaxed);
  // batched decode: this request decodes (other requests' batch_wanted() counts it) until its loop ends
  struct Decoding {
    Slot& s;
    explicit Decoding(Slot& sl) : s(sl) { s.decoding = true; }
    ~Decoding() { s.decoding = false; }
  } decoding{slot};
  const std::function<bool(int)> handle_fn = handle;
  const std::function<void(int)> cycle_fn = cycle_done;
  // joins the batch at a cycle boundary (parked) and returns there once the request stopped (true) or is back in its
  // own loop at P (false)
  auto batch = [&](int& P) {
    BatchJob job;
    job.slot = &slot;
    job.sp = sp;
    job.P = P;
    job.handle = &handle_fn;
    job.cycle_done = &cycle_fn;
    job.trace = trace_path ? &trace_fn : nullptr;
    if (gm) job.gm = gm.get(), job.gst = &gst, job.g_on = &g_on;
    if (tc.on()) job.tc = &tc;
    const bool done = join_batch(job);
    P = job.P;
    req_cycles += job.cycles;
    res.batched += job.cycles;
    return done;
  };
  // Structured output. DFlash2 (NI_GRAMMAR_SPEC, default on) verifies its cycles under the grammar's masks (below).
  // Other speculative loops run the reasoning alone and give the reply to the constrained loop (plain steps) at
  // </think>; a reply held from its first token, or a model without a speculative loop, takes that loop alone.
  static const bool grammar_spec = [] {
    const char* v = getenv("NI_GRAMMAR_SPEC");
    return !(v && v[0] == '0');
  }();
  const bool flint_self = flint_self_ > 0 && n >= flint_self_min_;  // Flint drafts itself this request
  const bool spec_loop =
      !full_steps && (lili_ || dfl_ || dory_spec_ > 0 || nh_ngram_ > 0 || flint_ngram_ > 0 || flint_self || depth > 0);
  const bool g_dfl = gm && dfl_ && grammar_spec && !full_steps;
  const bool g_direct = gm && !g_dfl && (g_on || !spec_loop);
  g_in_spec = gm && !g_direct && !g_on;
  double mask_ms = 0;  // the masks this request computed (host ms) and how many (the log line at its end)
  long mask_n = 0;
  // A DFlash2 cycle's masks (a tree's row r: tokens[P + r] under its parent; a chain's: tokens[P + 1 .. P + r])
  auto spec_masks = [&](int P, int rows, bool tree) {
    const int* t = tree ? dfl_->tree_desc() : nullptr;
    verify_masks(*gm, gst, s, P, rows, t ? t + kf::kPar : nullptr, t ? std::clamp(t[kf::kN], 1, rows) : rows);
  };
  // ... and its thinking budget's, the same rows: those past the cap force the close
  auto tc_masks = [&](int P, int rows, bool tree) {
    return tc.fill_cycle(s.mask.as<uint32_t>(), size_t(s.mask_words), s.tokens(), P, rows,
                         tree ? dfl_->tree_desc() : nullptr);
  };
  // Thinking budget: DFlash2 cycles (KFlash trees and chains) and the constrained loop mask their rows near the cap.
  // The MTP loop feeds the forced tokens itself and keeps its drafts for the reply (NI_TC_INLINE, below). The other loops
  // (LiLiCorr, Dory, n-gram, plain steps, MTP with NI_TC_INLINE=0) hand over to the constrained loop in time: the rest
  // of the reply is plain steps there, slower but exact.
  const bool dfl_loop = !clover_own && !g_direct && !lili_ && dfl_ && !full_steps;
  if (tc.on() && !g_direct && !dfl_loop) tc_rows = think_handover_rows(spec_loop);
  // (a cap that close: the constrained loop from the first token, as the hand-over could come too late)
  const bool tc_direct = tc_rows > 0 && tc.near(tc_rows);  // (near: from the first forced position, think_close_for)
  if (tc_direct) tc_rows = 0;
  // plain steps: each step samples the token after the one it feeds (no drafter)
  auto plain_steps = [&] {
    std::unique_ptr<Encoder> next;  // step feeding the newest sampled token
    int pos = n;                    // position of the newest sampled token
    auto encode_at = [&](int q) {
      auto x = model_->grouped_passes() ? g.begin_grouped() : g.begin();
      model_->encode_step(*x, s, q, sp, uint32_t(q), true);
      x->commit();
      return x;
    };
    // parked: the step in flight completes (it writes only the slot's state and its next token)
    auto park = [&] {
      if (next) next->wait();
    };
    if (r.max_tokens > 1) next = encode_at(pos);
    while (true) {
      bool go = handle(s.tokens()[pos]);  // available: produced by the previous command buffer
      if (go && pos + 2 >= s.cap) {
        // the KV cache grows between steps: the step in flight writes it, so it completes first
        if (next) next->wait();
        if (pos + 2 >= s.limit || !grow_kv(std::min(s.limit, pos + 3), park)) {
          finish = "length";
          res.context_full = true;
          go = false;
        }
      }
      if (!go) break;
      if (contended()) {
        park();
        yield_turn(res);
      }
      kf_rows = kfw.plan(0);  // KFlash's budget with no proposals: the pending token's row alone, this step (so plain decoding is as before)
      // the step feeding token `pos` is in flight; queue the one after it, then wait
      auto cur = std::move(next);
      next = encode_at(pos + 1);
      cur->wait();
      ++pos;
      cycle_done(1);
    }
    // Drain: the step feeding the last token (if encoded) completes, so the live state covers
    // tokens [0, pos] when it ran, else [0, pos).
    fed_until = pos;
    if (next) {
      next->wait();
      fed_until = pos + 1;
      tc_unhandled = tc_break;  // (handed over: that step's sample, tokens[pos + 1], is the constrained loop's to handle)
    }
  };
  int clover_blocks = 0;  // Clover's block diffusion: blocks written (req_cycles: its denoising passes)
  if (clover_own && gm) {
    finish = "error";
    res.error = "structured output is not supported with Clover";
  } else if (full_steps && !g_direct && !tc_direct) {
    // not batched: other requests' batches do not wait for it (as the constrained loop's)
    slot.decoding = false;
    plain_steps();
  } else if (clover_own && clover_own->self_spec()) {
    // Clover, self-speculative (src/model/clover.h): tokens[P] is the pending token (the prompt's prefill sampled the
    // first); a cycle drafts the W - 1 after it with one denoising pass and verifies them with one causal pass, then
    // keeps the drafts the verify accepts and the verify's token after the last of them. The rows the cycle kept go
    // into the state at the next cycle's start (commit_rows, folded first), as the MTP loop's do.
    const int W = clover_own->draft_rows();
    CloverReply reply;
    reply.counts.assign(size_t(model_->vocab()), 0);
    int P = n;
    bool go = handle(s.tokens()[n]);
    reply.commit(s.tokens() + n, 1);
    while (go) {
      if (P + W + 2 >= s.cap) {
        // nothing of this request is in flight between cycles (the kept rows wait on the slot's own tape)
        if (P + W + 2 >= s.limit || !grow_kv(std::min(s.limit, P + W + 3), [] {})) {
          finish = "length";
          res.context_full = true;
          break;
        }
      }
      auto e2 = g.begin();
      clover_own->encode_cycle(*e2, s, P, W, reply, eos, sp, uint32_t(P));
      e2->commit_and_wait();
      const CloverRow* rw = clover_own->rows();
      int* tk = s.tokens();
      int a = 0;
      while (a < W - 1 && clover_own->accept(rw[a], tk[P + 1 + a])) ++a;
      tk[P + a + 1] = sp.temperature > 0.0f ? rw[a].smp : rw[a].tok;
      int m = 0;  // tokens handled: the accepted drafts and the token after them, up to a stop
      while (m < a + 1) {
        ++m;
        if (!handle(tk[P + m])) {
          go = false;
          break;
        }
      }
      reply.commit(tk + P + 1, m);
      ++spec_cycles_;
      ++req_cycles;
      spec_accepted_ += a;
      cycle_done(m);
      q35_->commit_rows(s, m);  // rows P .. P + m - 1 are fed; tokens[P + m] is the new pending token
      P += m;
      if (go && contended()) yield_turn(res);
    }
    auto e3 = g.begin();
    q35_->encode_flush(*e3, s);
    e3->commit_and_wait();
    fed_until = P;
  } else if (clover_own) {
    // Clover, block diffusion (NI_CLOVER_DECODE=diffusion): a block of B rows at P starts as mask tokens; each
    // denoising pass gives every row a token and its probability, the rows still masked take theirs above the
    // threshold (the most confident one when none is), until every row has one. The block's tokens are then the
    // reply's, in order, up to an end-of-reply token, and a block the reply goes on after is committed by a causal
    // pass (the prompt's prefill), so the live state covers it. The prompt's prefill sampled nothing (here a row's
    // logits predict the row itself).
    const int B = clover_own->block_size();
    const float thr = clover_own->threshold();
    const bool smp = sp.temperature > 0.0f;
    CloverReply reply;
    reply.counts.assign(size_t(model_->vocab()), 0);
    int P = n;
    bool go = true;
    std::vector<char> pending(static_cast<size_t>(B), 0);
    std::vector<int> take;
    while (go) {
      if (P + B + 1 >= s.cap) {
        // nothing of this request is in flight between blocks
        if (P + B + 1 >= s.limit || !grow_kv(std::min(s.limit, P + B + 2), [] {})) {
          finish = "length";
          res.context_full = true;
          break;
        }
      }
      int* tk = s.tokens();
      for (int j = 0; j < B; ++j) tk[P + j] = clover_own->mask_id(), pending[size_t(j)] = 1;
      for (int left = B, it = 0; left > 0; ++it) {
        if (it >= B) fatal("Clover: a block still masked after %d denoising passes", B);
        if (cancelled && cancelled()) {  // (a block takes up to B passes: not only between blocks)
          finish = "cancelled";
          break;
        }
        auto e2 = g.begin();
        clover_own->encode_preview(*e2, s, P, B, reply, eos, sp, uint32_t(P) * 32u + uint32_t(it));
        e2->commit_and_wait();
        ++req_cycles;
        const CloverRow* rw = clover_own->rows();
        auto conf = [&](int j) { return smp ? rw[j].conf_smp : rw[j].conf; };
        take.clear();
        int best = -1;
        for (int j = 0; j < B; ++j) {
          if (!pending[size_t(j)]) continue;
          if (conf(j) > thr) take.push_back(j);
          if (best < 0 || conf(j) > conf(best)) best = j;
        }
        if (take.empty()) take.push_back(best);
        for (int j : take) tk[P + j] = smp ? rw[j].smp : rw[j].tok, pending[size_t(j)] = 0, --left;
      }
      if (!finish.empty()) break;
      ++clover_blocks;
      int m = 0;
      while (m < B && go) go = handle(tk[P + m++]);
      reply.commit(tk + P, m);
      cycle_done(m);
      if (!go) break;
      auto e2 = g.begin();
      model_->encode_prefill(*e2, s, P, B, sp, 0, false);
      e2->commit_and_wait();
      P += B;
      if (contended()) yield_turn(res);
    }
    fed_until = P;  // (the last block, not committed, is not in the live state)
  } else if (g_direct || tc_direct) {
    // (the constrained loop below)
  } else if (lili_) {
    // LiLiCorr / DSpark: per cycle the drafter's context commit of the previous cycle's kept rows and the drafting pass
    // (7 proposals after the anchor tokens[P]), then the target's verify of the 8 rows (capturing the drafter's
    // features), per-row sampling and the acceptance on the GPU; the host reads the accepted count.
    // A drafter that chains() (DSpark) is double-buffered as DFlash2 below: the next cycle's drafting half (the commit
    // of the rows the acceptance keeps, the drafting pass from the anchor it wrote; both read the acceptance on the
    // GPU) is committed right behind each verify, so the GPU does not wait for the host between cycles (Lightning,
    // M5 Max, nh_eval: 14.4-14.5 -> 14.1-14.2 ms per cycle, the wall time down to the GPU time). It is left out when
    // the request parks after the verify (another request waits for the GPU, or the batch wants it) or the KV cache
    // must grow first: the next cycle then drafts from the host's P as without chaining (LiLiCorr always does).
    LiliSeq& d = *slot.lseq;
    constexpr int B = NhDrafter::kB;
    const bool chain = lili_->chains();
    int P = n, m_prev = 0;
    req_cycles = 0;
    // KFlash: the drafting pass builds a tree under the budget, the verify checks it as a tree and the acceptance keeps
    // the longest root path agreeing with the rows' own samples; the kept rows are that path's (Seq::pend_path)
    const bool kft = kf_budget_ != nullptr;
    auto commit_kept = [&](Encoder& e) {
      if (m_prev <= 0) return;
      if (kft) lili_->encode_commit_path(e, d, m_prev, s.pend_path);
      else lili_->encode_commit(e, d, m_prev);
    };
    std::unique_ptr<Encoder> next;  // the coming cycle's committed drafting half
    // parked: the rows the last cycle kept go into the ring now (the verify's captured features are shared)
    auto park = [&] {
      if (m_prev > 0) {
        auto ep = g.begin();
        commit_kept(*ep);
        ep->commit_and_wait();
        m_prev = 0;
      }
    };
    if (full_tree) slot.decoding = false;  // (decodes alone: a batch forming does not wait for it)
    bool go = handle(s.tokens()[n]);
    while (go) {
      if (!next) {  // the drafting half from the host's P (nothing of this request in flight)
        if (P + 2 * B + 2 > s.cap && s.cap < s.limit) {
          if (mtp_e) mtp_e->wait();
          grow_kv(std::min(s.limit, P + 2 * B + 2), park);
        }
        if (P + B + 1 >= s.cap) {
          finish = "length";
          break;
        }
        next = g.begin();
        commit_kept(*next);
        m_prev = 0;
        if (kft) {
          kf_budget_->write(*kf_params_.as<KfParams>());  // (the GPU is done with it: the last cycle completed)
          lili_->encode_draft_tree(*next, s, d, P, kf_params_);
        } else {
          lili_->encode_draft(*next, s, d, P);
        }
        next->commit();
      }
      // the drafting half starts on the GPU while the host encodes the verify half (a KFlash cycle's: no chaining, so
      // the budget reads its GPU time with the verify's)
      const auto draft = std::move(next);
      auto e2 = nh_->grouped_passes() ? g.begin_grouped() : g.begin();
      lili_->arm_verify(P);
      nh_->set_dynamic_rows(true);  // the drafter's pass chose how many of the block's rows to verify
      nh_->set_tree(kft);
      nh_->encode_verify(*e2, s, P, B);
      lili_->disarm();
      if (kft) nh_->encode_accept_tree(*e2, s, P, sp);
      else nh_->encode_accept(*e2, s, P, B, B - 1, sp);
      nh_->set_tree(false);
      nh_->set_dynamic_rows(false);
      e2->commit();
      // parks after this verify (no chained drafting half): another request waits for the GPU or the batch wants this
      // one; the next anchor is at most P + 8, whose cycle must fit without growing the KV cache. (KFlash trees: the
      // drafting pass builds the next cycle's tree from the host's accepted path, so they never chain.)
      // (Nemotron-H's batched passes take no masks, as for a reply under a grammar: a request whose reasoning is still
      // capped decodes alone, handing over to plain steps near the cap, until its control ends; then it may join)
      // (a full-vocabulary request decodes alone: the batched passes sample two-pass)
      slot.decoding = !tc.armed() && !full_tree;  // (not counted by batch_wanted() while it cannot join, or a batch waits for it)
      const bool join = !tc.armed() && !full_tree && batch_wanted(), turn = !join && contended();
      if (chain && !kft && !join && !turn && P + 8 + 2 * B + 2 <= s.cap) {
        next = g.begin();
        lili_->encode_draft_chained(*next, s, d, P);
        next->commit();
      }
      e2->wait();
      // KFlash: the budget reads the cycle's outcome and its GPU time, the drafting half's and the verify's (as every
      // backend and tool measures it)
      if (kft) kf_budget_->observe(nh_->tree_buf().as<int32_t>(), draft->gpu_ms() + e2->gpu_ms());
      const int a = nh_->accepted();
      const int* tk = s.tokens();
      int m = 0;
      while (m < a + 1) {
        ++m;
        if (!handle(tk[P + m])) {
          go = false;
          break;
        }
      }
      ++spec_cycles_;
      ++req_cycles;
      spec_accepted_ += m;
      cycle_done(m);
      if (trace_path && kft) {  // (a tree's rows: the accepted path's, in order)
        const int V = nh_->vocab();
        const int32_t* t = nh_->tree_buf().as<int32_t>();
        std::vector<float> rows(size_t(m) * size_t(V));
        for (int j = 0; j < m; ++j)
          memcpy(rows.data() + size_t(j) * V, nh_->logits() + size_t(t[kf::kPath + j]) * V, size_t(V) * 4);
        trace_fn(rows.data(), m, tk + P + 1);
      } else if (trace_path) {
        trace_fn(nh_->logits(), m, tk + P + 1);
      }
      if (kft) nh_->commit_rows_tree(s, m);  // the accepted path's first m rows are fed
      else nh_->commit_rows(s, m);  // rows P .. P+m-1 are fed; tk[P+m] is the new anchor
      if (next) {  // the chained half commits all a + 1 rows to the ring (m < a + 1: a stop inside them, the end)
        d.ctx = P + m;
        d.hi = std::max(d.hi, P + a + 1);
      } else {
        m_prev = m;
      }
      P += m;
      if (go && !next && (join || turn)) {
        park();
        if (!join) yield_turn(res);
        else if (batch(P)) go = false;
      }
    }
    auto e3 = g.begin();  // (behind a chained drafting half the loop ended with, if any)
    commit_kept(*e3);
    nh_->encode_flush(*e3, s);
    e3->commit_and_wait();
    fed_until = P;
    if (kft && req_cycles > 0) {
      logi("%s", kf_budget_->summary().c_str());
      kf_budget_->save(KfBudget::kSaveEvery);
    }
  } else if (dfl_) {
    // DFlash2, double-buffered: each cycle's verify (8-row target forward with captures + on-GPU
    // acceptance) is committed, then right behind it the NEXT cycle's drafting half (ring commit of the
    // rows this acceptance keeps + drafting pass from the anchor it picks; both read the GPU-side state
    // the acceptance writes), and only then does the host wait and read the accepted count. The GPU never
    // waits for the host between cycles; the host encodes each verify while the drafting half runs.
    // With other requests waiting for the GPU a cycle commits no drafting half behind its verify: the request parks
    // (the ring commit of the kept rows alone) and starts the next cycle from the anchor once its turn comes back.
    // Structured output: once the reasoning is over (g_on) each verify runs under the grammar's masks. The host computes
    // every verify row's mask from the drafts (the drafting half has run by then) while the verify's layers run, and
    // signals the verify's sampler; the acceptance then reads the masked samples and distributions, so the reply is
    // masked plain decoding's. Reasoning first runs unmasked and ends its pass at </think> (that cycle's later tokens
    // were verified unmasked); a second pass goes on from it, masked. In a batch (batch_cycle, batch_plain_run) the
    // runner computes the masked members' masks the same way, from their chains' drafts.
    DFlashSeq& d = *slot.dseq;
    const int K = dfl_->verify_depth();
    int P = n;
    req_cycles = 0;
    dfl_->gate_reset();  // the gate's window is a per-request statistic (a park keeps it; this clears it -- with
    // --slots above 1 a request starting while another is parked clears the parked one's window too, which then
    // re-warms; the gate only ever moves kmax down, so that costs warmup cycles, never correctness)
    bool go = handle(s.tokens()[n]);
    // the KV room a cycle wants: the next anchor (at most P + 8) and its verify's rows (KFlash trees: up to 32; with
    // less room the drafting pass verifies fewer, DFlash2::tree_cap_)
    // A drafter loaded with a 16-row block (one slot's default) drafts 8-row blocks from a prompt of
    // NI_KFLASH_NARROW_MIN tokens (default 16384; DFlash2::set_block, on the wide class by default, NI_KFLASH_NARROW): at
    // long contexts the history attention, which grows with a verify's rows, outweighs the deeper lattice. ni_run on
    // the 27B (M5 Max, the 8-row verify on its tree path): 84.0 / 63.5 / 58.4 / 49.3 tok/s with 16 rows at 8K / 32K /
    // 64K / 131K tokens against 85.0 / 69.5 / 64.9 / 62.2 with 8, where at ~1K the 16-row block keeps 90.6 against 69.3
    static const int narrow_min = [] {
      const char* v = kenv("NARROW_MIN");
      return v && *v ? atoi(v) : 16384;
    }();
    if (dfl_->narrow_ok()) dfl_->set_block(n >= narrow_min ? DFlash2::kB : 16);
    const int Bk = dfl_->block();  // the drafting block (8, or 16 rows: NI_KFLASH_BLOCK, or one slot's default)
    const int vrows = dfl_->tree() ? std::max(Bk, dfl_->tree_rows()) : Bk;
    for (;;) {
      int m = 0, a_last = 0;
      const bool masked = gm && g_on;
      const int mrows = dfl_->tree() ? vrows : K + 1;  // (a wide tree verify's rows; the mask buffer holds kMaxRows)
      if (masked && !mask_event_) mask_event_ = g.new_shared_event();
      std::unique_ptr<Encoder> next_draft;  // committed drafting half of the coming cycle
      // The drafting half from the anchor P with nothing in flight (after the prefill, and when the request's turn
      // comes back after parking), with KV cache room for the first cycles (it grows between cycles below): nothing may
      // use the old buffers, so the deferred prompt work completes first
      auto start_cycles = [&] {
        if (P + Bk + Bk + vrows + 3 > s.cap && s.cap < s.limit) {
          if (mtp_e) mtp_e->wait();
          grow_kv(std::min(s.limit, P + Bk + Bk + vrows + 3), [] {});
        }
        if (P + Bk + Bk + 2 < s.cap) {
          // host write of the drafter state: nothing in flight reads it (the prefill is done; its deferred
          // prompt commit, if still running, is host-driven; a request taking its turn has nothing in flight)
          dfl_->gpu_state_reset(P);
          next_draft = g.begin();
          dfl_->encode_cycle_draft_gpu(*next_draft, s, d, P, sp);
          next_draft->commit();
        }
      };
      if (go) start_cycles();
      bool parked = false;     // the request parked after the last cycle (no drafting half committed)
      bool park_last = false;  // the last cycle committed no drafting half though there was room: it meant to park
      while (go) {
        if (parked) {
          parked = false;
          // a request that started while this one waited its turn may have narrowed the drafter (set_block,
          // NI_KFLASH_NARROW; a multi-slot engine drafts 16 rows on the matrix class): back to this request's block,
          // with nothing in flight
          if (dfl_->narrow_ok()) dfl_->set_block(Bk);
          start_cycles();
        }
        if (!next_draft) {  // no room for another drafting pass
          finish = "length";
          res.context_full = true;
          break;
        }
        const auto draft = std::move(next_draft);  // this cycle's drafting half (the budget reads its GPU time)
        auto e2 = g.begin();
        // thinking budget: a cycle whose rows can reach the cap verifies under its masks (the reasoning before it, and
        // the reply after </think>, as before)
        const bool tc_cycle = tc.near(mrows);
        const bool cyc_masked = masked || tc_cycle;
        if (tc_cycle && !mask_event_) mask_event_ = g.new_shared_event();
        uint64_t pending = 0;  // masked: the value the verify's sampler waits for
        if (cyc_masked) {
          s.mask_rows = mrows;
          s.mask_event = mask_event_;
          s.mask_value = pending = ++mask_value_;
        }
        dfl_->encode_cycle_verify(*e2, s, P, K, sp);
        s.mask_rows = 0;
        s.mask_event = nullptr;
        e2->commit();
        if (cyc_masked) {  // this cycle's masks, from its drafts, while the verify's layers run
          draft->wait();
          const double tm = now_ms();
          if (masked) spec_masks(P, mrows, dfl_->tree());
          else tc_masks(P, mrows, dfl_->tree());
          mask_ms += now_ms() - tm;
          mask_n += mrows;
          Gpu::signal_event_cpu(mask_event_, pending);
        }
        bool kv_wait = false;  // no KV room for the next cycle while other requests' caches hold the memory
        if (P + Bk + Bk + vrows + 3 > s.cap && s.cap < s.limit) {
          // the KV cache grows here: the verify in flight (and the drafting half before it) complete first, so
          // this cycle's drafting half is not overlapped with it
          e2->wait();
          kv_wait = !reserve_kv(slot, std::min(s.limit, P + Bk + Bk + vrows + 3), true) && active_ > 1;
        }
        // another request waits for the GPU, this one for memory (start_cycles waits for it), or it joins the batch:
        // no drafting half behind this verify, park after it
        const bool turn = contended();
        // (a request waiting for memory would leave the batch at once; a capped one joins: the batch masks its rows
        // near the cap, BatchJob::tc)
        const bool join = !kv_wait && batch_wanted();
        const bool park = turn || kv_wait || join;
        const bool room = P + Bk + Bk + Bk + 2 < s.cap;  // the next anchor is at most P + Bk
        park_last = park && room;
        if (!park && room) {
          next_draft = g.begin();
          dfl_->encode_cycle_draft_gpu(*next_draft, s, d, P + Bk, sp);
          next_draft->commit();
        }
        e2->wait();
        // KFlash: the budget reads the cycle's outcome and its GPU time, the drafting half's (done before the verify
        // started) and the verify's, as ni_run measures it. Not a masked cycle's: the grammar rejects drafts the drafter
        // was right to propose, which would teach the calibration (saved, shared) a lower acceptance than free replies
        // see, and change their trees. Nor a thinking budget's (its forced tokens reject every other draft).
        if (!cyc_masked) dfl_->observe(draft->gpu_ms() + e2->gpu_ms());
        const int a = dfl_->accepted();
        a_last = a;
        const int* tk = s.tokens();
        m = 0;  // tokens consumed before stopping = rows committed
        while (m < a + 1) {
          ++m;
          if (!handle(tk[P + m])) {
            go = false;
            break;
          }
        }
        ++spec_cycles_;
        ++req_cycles;
        spec_accepted_ += m;
        cycle_done(m);
        if (trace_path && dfl_->tree()) {  // the accepted path's verify rows (tree slots), in order
          const size_t V = size_t(model_->vocab());
          std::vector<float> rows(size_t(m) * V);
          for (int j = 0; j < m; ++j)
            memcpy(rows.data() + size_t(j) * V, q35_->logits() + size_t(s.pend_path.as<int>()[j]) * V, V * 4);
          trace_fn(rows.data(), m, tk + P + 1);
        } else if (trace_path) {
          trace_fn(q35_->logits(), m, tk + P + 1);
        }
        q35_->commit_rows(s, m);  // rows P .. P+m-1 are fed; tk[P+m] is the new anchor
        P += m;
        d.ctx = P;  // the committed drafting half (if any) puts these rows into the ring
        if (go && park) {
          // park: the rows this cycle kept go into the ring as the drafting half would have put them (from the GPU
          // state the acceptance wrote, reading the verify's captures before any other request's passes)
          auto ep = g.begin();
          dfl_->encode_commit(*ep, d, -1);
          ep->commit_and_wait();
          m = 0;
          park_last = false;
          if (join) {
            if (batch(P)) go = false;
            d.ctx = P;  // (the batch committed every row before P to the ring)
          } else if (turn) {
            yield_turn(res);
          }
          parked = true;
        }
      }
      // finish: the ring rows of the last cycle (unless the committed drafting half already wrote them),
      // then fold the tape into the recurrent state
      auto e3 = g.begin();
      if (!next_draft && m > 0) {
        if (park_last) {
          // the drafting half this cycle left out to park would have committed the acceptance's rows: so does this
          dfl_->encode_commit(*e3, d, -1);
          if (m < a_last + 1) d.valid_lo = std::max(d.valid_lo, P - m + a_last + 1 - DFlash2::kWin);
        } else {
          d.ctx = P - m;
          dfl_->encode_commit(*e3, d, m);
        }
      }
      // The committed drafting half wrote all a_last + 1 rows of the last acceptance (positions P - m ..
      // P - m + a_last) to the ring. When the host kept fewer (a stop token or the budget inside the
      // accepted chain), the rows past d.ctx overwrote the slots of the window's oldest positions, which a
      // later rewind (prefix reuse) would otherwise still treat as valid context.
      if (next_draft && m < a_last + 1) d.valid_lo = std::max(d.valid_lo, P - m + a_last + 1 - DFlash2::kWin);
      q35_->encode_flush(*e3, s);
      e3->commit_and_wait();
      fed_until = P;
      if (dfl_->tree() && dfl_->budget() && req_cycles > 0) {
        logi("%s", dfl_->budget()->summary().c_str());
        dfl_->budget()->save(KfBudget::kSaveEvery);
      }
      // the reasoning ended (</think>, tokens[P], handled): the reply goes on from it, masked
      if (!(g_break && finish.empty())) break;
      g_break = g_in_spec = false;
      go = true;
    }
  } else if (dory_spec_ > 0) {
    // Dory speculative decoding (per-loop KV). Prompt lookup: when the last tokens occurred earlier in the
    // conversation, the tokens that followed them are the drafts, and one pass of the full loop count verifies them
    // with the pending token. Self-speculation (on by default; NI_DORY_SPEC=ngram turns it off; requests of 2+
    // loops): otherwise the model with one loop drafts K tokens (its input layers and loop 0 are the full model's own: their KV is kept), and the
    // verify runs loops 1.., the output layers and the head of the K + 1 rows. The samples taken at each row's position
    // accept the drafts that agree with them, so the reply is the one plain decoding writes (up to near-ties: the verify
    // pass's products read half rows).
    const std::string spec_kind = dory_spec_kind();
    const bool use_ngram = spec_kind != "self", use_self = spec_kind != "ngram" && loops > 1;
    const int K = dory_spec_auto_ ? (loops >= 3 ? 3 : 2) : dory_spec_;
    int P = n;
    req_cycles = 0;
    bool go = handle(s.tokens()[n]);
    std::vector<int> nd;
    while (go) {
      if (P + K + 2 >= s.cap) {
        if (mtp_e) mtp_e->wait();
        if (P + K + 2 >= s.limit || !grow_kv(std::min(s.limit, P + K + 3), [] {})) {
          finish = "length";
          res.context_full = true;
          break;
        }
      }
      if (mtp_e) mtp_e->wait();  // (nothing reads the token buffer before the drafts are written)
      nd.clear();
      if (use_ngram) ngram_drafts(s.tokens(), P, K, nd);
      auto e2 = g.begin();
      if (!nd.empty()) {
        int* tw = s.tokens();
        for (size_t j = 0; j < nd.size(); ++j) tw[P + 1 + int(j)] = nd[j];
        dory_->encode_verify(*e2, s, P, int(nd.size()) + 1);
        dory_->encode_accept(*e2, s, P, int(nd.size()) + 1, int(nd.size()), sp);
      } else if (use_self) {
        for (int j = 0; j < K; ++j) dory_->encode_draft(*e2, s, P + j, j);
        dory_->encode_verify_drafted(*e2, s, P, K + 1);
        dory_->encode_accept(*e2, s, P, K + 1, K, sp);
      } else {
        dory_->encode_verify(*e2, s, P, 1);
        dory_->encode_accept(*e2, s, P, 1, 0, sp);
      }
      e2->commit_and_wait();
      const int a = dory_->accepted();
      const int* tk = s.tokens();
      int m = 0;
      while (m < a + 1) {
        ++m;
        if (!handle(tk[P + m])) {
          go = false;
          break;
        }
      }
      ++spec_cycles_;
      ++req_cycles;
      spec_accepted_ += m;
      cycle_done(m);
      P += m;
      if (go && contended()) yield_turn(res);
    }
    fed_until = P;
  } else if (nh_ngram_ > 0) {
    // Nemotron-H without a block drafter (NI_NH_NGRAM): prompt lookup. When the last tokens occurred earlier in the
    // conversation, the tokens that followed them (up to nh_ngram_) are drafts, verified with the pending token in one
    // pass; otherwise the pass is the pending token's row alone. The samples taken at each row's position accept the
    // drafts that agree with them, so the reply is the one plain decoding writes (up to near-ties: a pass of 2+ rows
    // reads half rows). The accepted rows stay pending in the sequence until the next pass (or the flush) commits them.
    int P = n;
    req_cycles = 0;
    bool go = handle(s.tokens()[n]);
    std::vector<int> nd;
    while (go) {
      constexpr int B = NemotronH::kMaxRows;
      if (P + 2 * B + 2 > s.cap && s.cap < s.limit) {
        if (mtp_e) mtp_e->wait();
        grow_kv(std::min(s.limit, P + 2 * B + 2), [] {});
      }
      if (P + B + 1 >= s.cap) {
        finish = "length";
        res.context_full = true;
        break;
      }
      if (mtp_e) mtp_e->wait();  // (nothing reads the token buffer before the drafts are written)
      ngram_drafts(s.tokens(), P, nh_ngram_, nd);
      kf_rows = kfw.plan(int(nd.size()));  // KFlash's budget: the pending token's row and the drafts worth theirs
      nd.resize(size_t(kf_rows - 1));
      const double kf_t0 = now_ms();
      int* tw = s.tokens();
      for (size_t j = 0; j < nd.size(); ++j) tw[P + 1 + int(j)] = nd[j];
      const int R = int(nd.size()) + 1;
      auto e2 = nh_->grouped_passes() ? g.begin_grouped() : g.begin();
      nh_->encode_verify(*e2, s, P, R);
      nh_->encode_accept(*e2, s, P, R, R - 1, sp);
      e2->commit_and_wait();
      const int a = nh_->accepted();
      kfw.observe(int(nd.size()), a, now_ms() - kf_t0);
      const int* tk = s.tokens();
      int m = 0;
      while (m < a + 1) {
        ++m;
        if (!handle(tk[P + m])) {
          go = false;
          break;
        }
      }
      ++spec_cycles_;
      ++req_cycles;
      spec_accepted_ += m;
      cycle_done(m);
      nh_->commit_rows(s, m);  // rows P .. P+m-1 are fed; tk[P+m] is the new pending token
      P += m;
      if (go && contended()) yield_turn(res);  // (the pending rows are the sequence's own)
    }
    auto e3 = g.begin();
    nh_->encode_flush(*e3, s);
    e3->commit_and_wait();
    fed_until = P;
  } else if (flint_ngram_ > 0 || flint_self) {
    // Flint: prompt lookup. When the last tokens occurred earlier in the conversation, the tokens that followed them (up
    // to flint_ngram_) are drafts, verified with the pending token in one pass; otherwise, from a long prompt
    // (flint_self), the model drafts flint_self_ tokens itself, else the pass is the pending token's row alone. Each row samples at its own position, accepting the drafts that agree. Rows past the accepted
    // ones leave keys at positions the next pass writes again before any row reads them (a ring's included: its 8
    // spare rows hold them), so nothing is committed or flushed.
    int P = n;
    req_cycles = 0;
    bool go = handle(s.tokens()[n]);
    std::vector<int> nd;
    while (go) {
      constexpr int B = Flint::kMaxRows;
      if (P + 2 * B + 2 > s.cap && s.cap < s.limit) {
        if (mtp_e) mtp_e->wait();
        grow_kv(std::min(s.limit, P + 2 * B + 2), [] {});
      }
      if (P + B + 1 >= s.cap) {
        finish = "length";
        res.context_full = true;
        break;
      }
      if (mtp_e) mtp_e->wait();  // (nothing reads the token buffer before the drafts are written)
      nd.clear();
      if (flint_ngram_ > 0) ngram_drafts(s.tokens(), P, flint_ngram_, nd);
      kf_rows = kfw.plan(int(nd.size()));  // KFlash's budget: the pending token's row and the drafts worth theirs
      nd.resize(size_t(kf_rows - 1));
      const bool self = nd.empty() && flint_self;  // no lookup draft: the model drafts flint_self_ tokens itself
      const double kf_t0 = now_ms();
      int* tw = s.tokens();
      for (size_t j = 0; j < nd.size(); ++j) tw[P + 1 + int(j)] = nd[j];
      const int R = self ? flint_self_ + 1 : int(nd.size()) + 1;
      auto e2 = g.begin();
      if (self)  // each draft committed as it is encoded, so the GPU runs it while the host encodes the rest
        for (int j = 0; j < flint_self_; ++j) {
          flint_->encode_draft(*e2, s, P + j, sp, flint_self_win_);
          e2->split();
        }
      flint_->encode_verify(*e2, s, P, R);
      flint_->encode_accept(*e2, s, P, R, R - 1, sp);
      e2->commit_and_wait();
      const int a = flint_->accepted();
      if (!self) kfw.observe(int(nd.size()), a, now_ms() - kf_t0);
      const int* tk = s.tokens();
      int m = 0;
      while (m < a + 1) {
        ++m;
        if (!handle(tk[P + m])) {
          go = false;
          break;
        }
      }
      ++spec_cycles_;
      ++req_cycles;
      spec_accepted_ += m;
      cycle_done(m);
      P += m;
      if (go && contended()) yield_turn(res);
    }
    fed_until = P;
  } else if (depth > 0) {
    // Speculative decoding: the MTP head drafts `depth` tokens, the trunk verifies them together
    // with the pending token, accepted rows are committed through the DeltaNet tape.
    int P = n, c = 1, h_row0 = last_chunk_row;
    // the trunk hidden rows the next MTP pass reads: the model's (the last pass's rows), or the slot's copy of them
    // while parked (other requests' passes reuse the model's)
    Buffer hsrc = q35_->hidden_rows();
    auto park = [&] {
      if (hsrc.mtl != q35_->hidden_rows().mtl) return;  // parked already
      const size_t row = q35_->hidden_row_bytes();
      if (!slot.park_h) slot.park_h = g.alloc(size_t(Qwen35::kMaxVerify) * row, "park_hidden");
      auto ep = g.begin();
      q35_->encode_copy(*ep, hsrc.view(size_t(h_row0) * row, size_t(c) * row), slot.park_h.view(0, size_t(c) * row));
      ep->commit_and_wait();
      hsrc = slot.park_h;
      h_row0 = 0;
    };
    // NI_TC_INLINE (default on; 0: the hand-over to masked plain steps): a thinking budget without a grammar stays in
    // this loop. A cycle near the cap keeps only the samples before the first forced position; at it, the forced tokens
    // (the closing text, </think>) are written by the host and fed as a verify's rows, whose last row samples the first
    // token of the reply. A masked row could only sample its forced token, so the reply is the one the hand-over
    // writes, and the rest of it keeps the MTP drafts.
    static const bool tc_inline_on = [] {
      const char* v = getenv("NI_TC_INLINE");
      return !(v && *v && atoi(v) == 0);
    }();
    const bool tc_inline = tc_rows > 0 && !gm && tc_inline_on;
    if (tc_inline) tc_rows = 0;
    constexpr int kForcedRows = 4;  // the most rows of a forced cycle (the small-batch verify of an MoE model)
    bool go = handle(s.tokens()[n]);
    while (go) {
      const int fr = tc_inline ? tc.free_rows() : 0x7fffffff;  // unmasked samples this cycle may keep
      const int nf = fr == 0 ? tc.forced_left() : 0;            // a forced cycle: the forced tokens still to write
      // Near the context's end a cycle takes fewer rows: its last row is at most limit - 3, the last position the plain
      // steps feed, so the reply ends at the same token with any depth (and with NI_TC_INLINE on or off).
      const int fit = s.limit - 3 - P;                          // the most rows after tokens[P] that fit
      if (fit < 0) {
        finish = "length";
        res.context_full = true;
        break;
      }
      const int R = std::min({nf + 1, kForcedRows, fit + 1});  // its rows: tokens[P] and R - 1 forced tokens
      const int d = std::min(depth, fit);                       // a drafting cycle's drafts
      const int rows = nf > 0 ? R - 1 : d;                      // the cycle's rows after tokens[P]
      if (P + rows + 2 >= s.cap) {
        // the KV cache grows between cycles; only the prompt's deferred MTP history can still be in flight
        if (mtp_e) mtp_e->wait();
        if (!grow_kv(std::min(s.limit, P + rows + 3), park)) {
          finish = "length";
          res.context_full = true;
          break;
        }
      }
      if (nf > 0) {
        if (mtp_e) mtp_e->wait();
        int* tw = s.tokens();
        for (int j = 1; j < R; ++j) tw[P + j] = tc.forced_ahead(j - 1);
        auto ef = g.begin();
        q35_->encode_mtp(*ef, s, P - c, c, P - c + 1, hsrc, h_row0, -1);
        q35_->encode_verify(*ef, s, P, R, sp, uint32_t(P));
        ef->commit_and_wait();
        // the token after the last row: the reply's first when every forced token was fed, else the next forced one
        tw = s.tokens();
        tw[P + R] = R - 1 == nf ? q35_->samples()[R - 1] : tc.forced_ahead(R - 1);
        int m = 0;
        while (m < R) {
          ++m;
          if (!handle(tw[P + m])) {
            go = false;
            break;
          }
        }
        ++spec_cycles_;
        cycle_done(m);
        q35_->commit_rows(s, m);
        c = m;
        h_row0 = 0;
        hsrc = q35_->hidden_rows();
        P += m;
        if (go && contended()) {
          park();
          yield_turn(res);
        }
        continue;
      }
      auto e2 = g.begin();
      q35_->encode_mtp(*e2, s, P - c, c, P - c + 1, hsrc, h_row0, d > 0 ? P + 1 : -1);
      for (int k = 2; k <= d; ++k)
        q35_->encode_mtp(*e2, s, P + k - 2, 1, P + k - 1, q35_->mtp_post(), k == 2 ? c - 1 : 0, P + k, false);
      q35_->encode_verify(*e2, s, P, d + 1, sp, uint32_t(P));
      e2->commit_and_wait();
      const int* y = q35_->samples();
      int* tk = s.tokens();
      int a = 0;
      while (a < d && tk[P + 1 + a] == y[a]) ++a;
      if (fr > 0 && a + 1 > fr) a = fr - 1;  // (NI_TC_INLINE: the samples from the first forced position on are not taken)
      tk[P + a + 1] = y[a];
      // emit up to a+1 tokens; m = how many were consumed before stopping
      int m = 0;
      while (m < a + 1) {
        ++m;
        if (!handle(tk[P + m])) {
          go = false;
          break;
        }
      }
      ++spec_cycles_;
      spec_accepted_ += a;
      cycle_done(m);
      q35_->commit_rows(s, m);  // rows P .. P+m-1 are fed; tk[P+m] is the new pending token
      c = m;
      h_row0 = 0;
      hsrc = q35_->hidden_rows();
      P += m;
      if (go && contended()) {
        park();
        yield_turn(res);
      }
    }
    // finish: history rows for the last committed rows, then fold the tape into the state
    auto e3 = g.begin();
    if (c > 0 && P - c >= 0) q35_->encode_mtp(*e3, s, P - c, c, P - c + 1, hsrc, h_row0, -1);
    q35_->encode_flush(*e3, s);
    e3->commit_and_wait();
    fed_until = P;
  } else {
    plain_steps();
  }
  // a speculative loop ended at </think> (structured output) or before the thinking budget's cap: tokens[fed_until] is
  // the newest token, handled (but for the plain loop's hand-over)
  const bool switched = g_break || tc_break;
  // (the hand-over is done: handle() must go on returning true in the constrained loop, which masks its own rows, so
  // neither flag nor tc_rows may stop it again; tc_handed keeps it for the log)
  const bool tc_handed = tc_break;
  g_break = g_in_spec = false;
  tc_break = false;
  tc_rows = 0;
  if (finish.empty() && ((gm && (g_direct || switched)) || tc_direct || tc_handed)) {
    // ---- structured output: plain steps, each token sampled under the grammar's mask ----
    // A step's layers run while the host computes the mask of its sample (the grammar's state after the token the step
    // feeds) and signals the event its sampler waits on (Seq::mask_event); the next step is queued before the host reads
    // this one's token (its embedding reads it on the GPU), as in the plain loop above, so the GPU waits for the host
    // only when a mask takes longer than a step's layers. Before </think> (reasoning on, no speculative loop) the masks
    // allow every token, but the thinking budget's past its cap. Not batched: other requests' batches do not wait for it
    // (slot.decoding off).
    slot.decoding = false;
    if (!mask_event_) mask_event_ = g.new_shared_event();
    s.mask_rows = 1;
    s.mask_event = mask_event_;
    uint32_t* const mw = s.mask.as<uint32_t>();
    const size_t mbytes = size_t(s.mask_words) * 4;
    int pos = switched ? fed_until : n;  // the newest sampled token (not fed yet)
    uint64_t pending = 0;               // the value the queued step's sampler waits for, until signalled
    auto signal = [&] {
      if (!pending) return;
      Gpu::signal_event_cpu(mask_event_, pending);
      pending = 0;
    };
    auto encode_at = [&](int q) {  // the step feeding tokens[q]; it samples tokens[q + 1] once its mask is signalled
      if (s.mask_rows > 0) {  // (unmasked steps, once a thinking budget's control ended, wait for nothing)
        s.mask_value = ++mask_value_;
        pending = s.mask_value;
      }
      auto x = model_->grouped_passes() ? g.begin_grouped() : g.begin();
      model_->encode_step(*x, s, q, sp, uint32_t(q), true);
      x->commit();
      return x;
    };
    // KV room for positions up to `need` (nothing of this request in flight)
    auto room = [&](int need) {
      if (need < s.cap) return true;
      if (mtp_e) mtp_e->wait();
      return need < s.limit && grow_kv(std::min(s.limit, need + 1), [] {}) && need < s.cap;
    };
    std::unique_ptr<Encoder> next;  // the step feeding tokens[pos]
    bool go = (switched && !tc_unhandled) || handle(s.tokens()[pos]);
    while (go) {
      if (!next) {
        if (!room(pos + 1)) {
          finish = "length";
          res.context_full = true;
          break;
        }
        next = encode_at(pos);
      }
      if (pending) {  // the step in flight waits for its mask
        const double tm = now_ms();
        if (g_on) gm->fill_mask(gst, mw);
        else if (tc.armed()) tc.fill(mw, size_t(s.mask_words), s.tokens(), pos, 1, nullptr, 1);
        else memset(mw, 0xff, mbytes);
        mask_ms += now_ms() - tm;
        ++mask_n;
        signal();
      }
      if (pos + 2 >= s.cap) {  // the cache grows between steps: the step in flight writes it, so it completes first
        next->wait();
        if (!room(pos + 2)) {
          finish = "length";
          res.context_full = true;
          break;
        }
      }
      if (contended()) {  // park: the step in flight completes (its mask is signalled)
        next->wait();
        yield_turn(res);
      }
      // A thinking budget's hand-over with no grammar: once the control ended (the close handled), the steps need no
      // masks, so they stop waiting for the host and run as the plain loop's. (The speculative loops are not resumed:
      // their drafters' state, MTP's hidden rows, DFlash2's target features, LiLiCorr's context, was not kept through
      // the plain steps, as for structured output's one-way hand-over at </think>.) A request with a grammar keeps its
      // masks: every token before </think>, the grammar's after it.
      if (!gm && !tc.armed()) s.mask_rows = 0;
      auto cur = std::move(next);
      next = encode_at(pos + 1);
      cur->wait();
      ++pos;
      cycle_done(1);
      go = handle(s.tokens()[pos]);
    }
    signal();  // a step still waiting for its mask: any lets it end (its sample is not used)
    fed_until = pos;
    if (next) {
      next->wait();
      fed_until = pos + 1;
    }
    s.mask_rows = 0;
    s.mask_event = nullptr;
  }
  if (gm && mask_n > 0)
    logi("chat: structured output (%s), %s: %ld masks (batched passes' not counted), %.1f us each",
         grammar_summary(*r.grammar).c_str(), g_dfl ? "DFlash2 cycles under masks" : "plain steps", mask_n,
         1000 * mask_ms / double(mask_n));
  if (tc.on()) {
    res.think_forced = tc.forced();
    res.think_tokens = tc.count();
    // (thinking off enforced on Inkling-2: logged only when the model opened its reasoning all the same)
    if (!think_off_enforced || tc.count() > 0)
      logi("chat: thinking budget %d: %d reasoning tokens%s%s", tc.cap(), tc.count(), tc.forced() ? ", close forced" : "",
           tc_direct || tc_handed ? " (plain steps from the hand-over)" : "");
    if (tc.unmasked() > 0)  // (the mask is sized from the vocabulary, so this is a bug if it happens)
      logi("warning: thinking budget: %d forced rows could not be masked (token id past the mask width)",
           tc.unmasked());
  }
  slot.decoding = false;  // (a batch forming no longer waits for this request)
  if (live) live->phase.store(3, std::memory_order_relaxed);
  res.slot = int(&slot - slots_.data());
  res.slot_gen = slot.gen;
  res.req_seq = requests_.load();
  slot.done_at = res.req_seq;
  if (!images.empty()) {  // for prefill_history: the images without their pixels
    for (vision::Prepared& p : images) vision::PixelBuffer().swap(p.pixels);
    res.images = std::make_shared<const std::vector<vision::Prepared>>(std::move(images));
  }
  ChatDelta tail = parser.finish(finish == "stop");
  stop_filter.filter(tail.content, true);
  if (!stop_filter.matched().empty() && finish != "cancelled" && finish != "error") {
    finish = "stop";
    res.stop_sequence = stop_filter.matched();
  }
  res.reasoning += tail.reasoning;
  res.content += tail.content;
  for (auto& tc : tail.tool_calls) res.tool_calls.push_back(tc);
  if (!tail.reasoning.empty() || !tail.content.empty() || !tail.tool_calls.empty()) on_delta(tail);
  // Dory (NVIDIA's nemotron_v3 reasoning parser): with force_nonempty_content, on by default here (the card asks
  // coding agents to set it), a reply that put everything in its reasoning and left the content empty returns that
  // text as its content too (a last delta), so agents that read the content alone get the answer
  if (dory_ && stop_filter.matched().empty() && res.tool_calls.empty() &&
      content_text(ojson(res.content)).empty() && !res.reasoning.empty()) {
    const auto f = r.template_kwargs.find("force_nonempty_content");
    const bool force = f == r.template_kwargs.end() || !f->is_boolean() || f->get<bool>();
    if (force) {
      ChatDelta d;
      d.content = res.reasoning;
      stop_filter.filter(d.content, true);
      if (!stop_filter.matched().empty() && finish != "cancelled" && finish != "error") {
        finish = "stop";
        res.stop_sequence = stop_filter.matched();
      }
      res.content = d.content;
      res.reasoning.clear();
      on_delta(d);
    }
  }
  if (parser.promoted() > 0)
    logi("chat: %d tool call(s) written inside the reasoning returned as tool calls", parser.promoted());
  slot.tokens.assign(s.tokens(), s.tokens() + fed_until);
  if (mmp) std::copy(keys.begin(), keys.end(), slot.tokens.begin());  // image rows: their keys
  res.completion_tokens = gen;
  res.kflash_source = kfw.source;
  res.kflash_cycles = int(kfw.cycles);
  if ((dfl_ || lili_) && spec_cycles_ > 0)
    logd("%s: %.2f tokens/cycle over %ld cycles", lili_ ? lili_->name() : "dflash", double(spec_accepted_) / spec_cycles_,
         spec_cycles_);
  else if (depth > 0 && spec_cycles_ > 0)
    logd("spec: %.2f accepted/drafted over %ld cycles", double(spec_accepted_) / (spec_cycles_ * depth), spec_cycles_);
  res.decode_ms = now_ms() - t1;
  if (trace_path) {  // one line: the prompt (FNV-1a of its ids), the first token, each cycle's tokens and margins, and
                     // every generated token (ids), whichever loop handled it
    uint64_t h = 1469598103934665603ull;
    for (int t : prompt) h = (h ^ uint64_t(uint32_t(t))) * 1099511628211ull;
    nlohmann::json j{{"prompt_hash", std::to_string(h)}, {"prompt_tokens", n}, {"temperature", r.temperature},
                     {"first", s.tokens()[n]}, {"tokens", tr_tok}, {"margins", tr_margin}, {"ids", tr_ids},
                     {"batched", res.batched}};
    static std::mutex mu;
    std::lock_guard<std::mutex> lk(mu);
    if (FILE* f = fopen(trace_path, "a")) {
      fprintf(f, "%s\n", j.dump().c_str());
      fclose(f);
    }
  }
  if (finish == "stop" && !res.tool_calls.empty()) finish = "tool_calls";
  res.finish_reason = finish;
  remember_reasoning(r, res);
  // rows [start, fed_until) are this request's; after tool calls the next request continues the live state as it is
  // (after a final answer the history prefill makes it so)
  disk_filled(slot, start, fed_until);
  slot.live_ok = finish == "tool_calls";
  ++slot.version;  // (a state the SSD prefix cache does not have yet)
  char cyc[192] = "";
  if ((dfl_ || lili_ || dory_spec_ || nh_ngram_ || flint_ngram_ || flint_self_) && req_cycles > 0)
    snprintf(cyc, sizeof cyc, ", %.2f tok/cycle", double(gen - 1) / req_cycles);
  if (clover_own && clover_own->self_spec() && req_cycles > 0)
    snprintf(cyc, sizeof cyc, ", %.2f tok/cycle (%d-row draft and verify)", double(gen - 1) / req_cycles,
             clover_own->draft_rows());
  else if (clover_own && req_cycles > 0)
    snprintf(cyc, sizeof cyc, ", %d blocks, %d denoising passes (%.2f tok/pass)", clover_blocks, req_cycles,
             double(gen) / req_cycles);
  if (kfw.cycles > 0 && !kfw.source.empty()) {  // (not with the wrapper off) KFlash's account of the request: rows verified, and the drafts among them that were accepted
    const size_t n0 = strlen(cyc);
    if (kfw.planned > 0)  // (rows only where KFlash's plan() chose them: a drafter's or MTP's cycle verifies several, counted elsewhere)
      snprintf(cyc + n0, sizeof cyc - n0, ", KFlash (%s): %ld cycles, %ld rows, %ld drafts accepted", kfw.source.c_str(), kfw.cycles,
               kfw.rows, kfw.tokens - kfw.cycles);
    else
      snprintf(cyc + n0, sizeof cyc - n0, ", KFlash (%s): %ld cycles", kfw.source.c_str(), kfw.cycles);
  }
  if (kfw.lookup && kfw.lookup->c1() > 0 && kfw.lookup->s() > 0) {  // the measured row cost, to calibrate NI_KFLASH_ROW_COST
    const size_t n0 = strlen(cyc);
    snprintf(cyc + n0, sizeof cyc - n0, ", row %.2f steps (budget %.2f)", kfw.lookup->s() / kfw.lookup->c1(), kfw.lookup->row_cost());
  }
  // requests in flight at once: the slot, the wait for it, the turns given to the others (prefill, decode)
  char conc[256] = "";
  if (res.yields > 0 || res.queue_ms > 0 || res.batched > 0)
    snprintf(conc, sizeof conc, "; slot %d, waited %.0f ms for it, turns given to other requests: %d in the prefill, %d "
             "while decoding; %d cycles batched with other requests", res.slot, res.queue_ms, yields_prefill,
             res.yields - yields_prefill, res.batched);
  if (mmp)
    logi("chat: %zu image(s), %d tokens: %d encoded in %.0f ms, %d from earlier embeddings, %d in the cached prefix "
         "(+%.0f ms decode/resize before the request)", mm.spans.size(),
         [&] { int t = 0; for (auto& sp : mm.spans) t += sp.n; return t; }(), img_encoded, img_ms, img_reused,
         int(mm.spans.size()) - img_encoded - img_reused, img_prep_ms);
  char th[64] = "";
  if (!res.thinking_level.empty()) snprintf(th, sizeof th, ", thinking: %s", res.thinking_level.c_str());
  char lp[32] = "";
  if (loops > 0) snprintf(lp, sizeof lp, ", %d loop%s", loops, loops > 1 ? "s" : "");
  logi("chat: prompt %d (cached %d) in %.0f ms (+%.1f ms template/tokenize; last chunk: encoded by %.1f ms, GPU start "
       "+%.1f ms, GPU %.1f ms, wake +%.1f ms), %d tokens in %.0f ms (%.1f tok/s), %s%s%s%s%s", n, start, res.prefill_ms,
       tok_ms, t_enc, lat_start, gpu_last, lat_wake, gen, res.decode_ms,
       gen > 1 ? (gen - 1) / (res.decode_ms / 1000) : 0.0, finish.c_str(), th, cyc, conc, lp);
  if (!store_prompt.empty()) logi("expert store: %s; %s", store_prompt.c_str(), store_note(model_.get(), "decode", gen).c_str());
  return res;
}

int Engine::request_loops(const ChatRequest& r) const {
  if (!dory_) return 0;
  int l = 0;
  if (r.loops > 0) {
    l = r.loops;
  } else if (!r.effort.empty()) {
    // OpenAI's reasoning effort: minimal / low 1 loop, medium 2, high / xhigh 4 ("none" only turns the visible
    // thinking off, as benchmarks and agents send it with any model: the server's default loops)
    const std::string& e = r.effort;
    if (e == "minimal" || e == "low") l = 1;
    else if (e == "medium") l = 2;
    else if (e == "high" || e == "xhigh" || e == "max") l = 4;
  } else if (r.thinking_budget >= 0) {
    // Anthropic's thinking: disabled 1 loop, a budget by its size (under 4096 tokens 1, under 16384 2, else 4)
    l = r.thinking_budget < 4096 ? 1 : r.thinking_budget < 16384 ? 2 : 4;
  }
  if (l <= 0) l = dory_->default_loops();
  return std::clamp(l, 1, Dory::kMaxLoops);
}

std::string Engine::thinking_level(const ChatRequest& r, bool think, bool reasoning_effort_template,
                                   bool has_thinking) {
  if (!has_thinking) return "";
  if (r.effort == "none" || r.effort == "minimal") return r.effort;
  if (!think) return "off";
  if (r.thinking_budget == 0) return "off";
  if (r.thinking_budget > 0) return "budget " + std::to_string(r.thinking_budget);
  if (reasoning_effort_template) {
    std::string eff = r.effort;
    if (eff.empty() && r.template_kwargs.contains("reasoning_effort") &&
        r.template_kwargs["reasoning_effort"].is_string()) {
      eff = r.template_kwargs["reasoning_effort"];
    }
    if (eff == "low" || eff == "medium") return eff;
    if (eff == "high" || eff == "xhigh" || eff == "max" || eff.empty()) return "xhigh";
    return "on";
  }
  return "on";
}

std::string Engine::request_thinking_level(const ChatRequest& r, bool think) const {
  if (ink2_) return inkling2_thinking_level(r);
  const std::string level = thinking_level(r, think, reasoning_effort_template_, think_open_ >= 0 || text_tags_.think);
  return xhigh_high_effort_ ? xhigh_high_thinking_level(level, r) : level;
}

void Engine::prefill_history(const ChatRequest& r, const ChatResult& res, const std::function<PrefillStop()>& cancelled) {
  static const bool on = [] {  // default on; NI_HISTORY_PREFILL=0 turns it off
    const char* v = getenv("NI_HISTORY_PREFILL");
    return !(v && !strcmp(v, "0"));
  }();
  static const int idle_ms = [] {
    const char* v = getenv("NI_HISTORY_IDLE_MS");
    return v && *v ? std::max(0, atoi(v)) : 250;
  }();
  // Only after a final answer ("stop"): the next message is then a user query, and the template renders
  // this turn (and any tool-call turns since the previous query) without the think block the live state
  // holds. After tool calls the next message is a tool response, which keeps the think block, so the
  // live state already matches it; a turn cut by max_tokens is rarely continued as it stands (benchmark
  // decode runs end this way).
  if (!on || res.slot < 0 || res.finish_reason != "stop") return;
  // only in an idle gap: a request that follows at once (a benchmark's next run, a fast tool) or another
  // conversation must not wait behind this work
  // NI_HISTORY_WAIT_MS (default 5000; 0: give up at the first busy moment, as before): another conversation's
  // request, started on another slot since this reply (or still running), no longer drops it. With two slots
  // and two interleaved conversations the first to finish had its history dropped by the second's next request,
  // and its next question re-prefilled everything after the first assistant turn. The work waits for a quiet
  // moment (no request started for idle_ms, none running, the turn free) up to that long, and gives up as soon as
  // another request used this slot (then the live state is not this conversation's).
  static const int wait_ms = [] {
    const char* v = getenv("NI_HISTORY_WAIT_MS");
    return v && *v ? std::max(0, atoi(v)) : 5000;
  }();
  const double t_reply = now_ms();
  std::this_thread::sleep_for(std::chrono::milliseconds(idle_ms));
  std::unique_lock<TurnLock> lk(turn_, std::defer_lock);
  if (wait_ms == 0) {
    if (requests_.load() != res.req_seq) return;
    lk.try_lock();  // nobody holds the GPU turn or waits for it
    if (!lk.owns_lock() || requests_.load() != res.req_seq || active_ > 0) return logd("history: given up, the server was busy");
  } else {
    const double deadline = now_ms() + wait_ms;
    QuietGate gate(idle_ms, requests_.load(), now_ms());
    for (;;) {
      if (cancelled) {
        switch (cancelled()) {
          case PrefillStop::kNone: break;
          case PrefillStop::kModelChanged: return logd("history: given up, the model changed");
          case PrefillStop::kSuperseded: return logd("history: given up, a newer request superseded it");
        }
      }
      // (no read of active_ here: it is the turn's; the test under the lock below is the one that counts)
      if (gate.ready(requests_.load(), 0, now_ms())) {
        if (lk.try_lock()) {
          if (active_ == 0 && requests_.load() == gate.seen) break;
          lk.unlock();
        }
      }
      if (now_ms() >= deadline) return logd("history: given up, no quiet moment in %d ms", wait_ms);
      std::this_thread::sleep_for(std::chrono::milliseconds(20));
    }
  }
  // NI_HISTORY_ANYSLOT (default on; 0: as before): the conversation's slot was used by another request since the reply
  // (--slots 1: the other conversation's), so its state is on the SSD, and the history is prefilled into the slot a new
  // conversation would take (an empty or one-off slot; with one slot, that one, its conversation going to the SSD first)
  // instead of being given up. The next question then reads this state back, not the rows after the first assistant turn.
  static const bool anyslot_on = [] {
    const char* v = getenv("NI_HISTORY_ANYSLOT");
    return !(v && *v && atoi(v) == 0);
  }();
  Slot* hp = &slots_[size_t(res.slot)];
  bool stolen = false;
  if (hp->gen != res.slot_gen) {
    if (!anyslot_on || !disk_ || lili_ || dory_ || (res.images && !res.images->empty()))
      return logd("history: given up, another request used slot %d (use %llu, was %llu; %.0f ms after the reply, %d active, %llu requests, %llu then)", res.slot, (unsigned long long)hp->gen, (unsigned long long)res.slot_gen, now_ms() - t_reply, active_, (unsigned long long)requests_.load(), (unsigned long long)res.req_seq);
    std::vector<HistorySlotView> view;
    for (const Slot& s : slots_)
      // as pick_slot ranks them for a conversation arriving now (requests_ + 1: nothing was sent beside a slot's request)
      view.push_back({!s.busy && s.seq, s.tokens.empty(),
                      s.turns <= 1 && requests_.load() + 1 > s.done_at && s.tokens.size() <= 1024, s.last_used});
    const int pick = pick_history_slot(view);
    if (pick < 0) return logd("history: given up, another request used slot %d and no other slot is free to take", res.slot);
    hp = &slots_[size_t(pick)];
    stolen = true;
    logd("history: slot %d was used by another request; prefilling into slot %d (%zu tokens there)", res.slot, pick, hp->tokens.size());
  }
  Slot& slot = *hp;
  struct Note {  // (every return: the slot's tokens and capacity as this left them, for view(); under the turn)
    Engine& en;
    const Slot& sl;
    ~Note() {
      en.slot_pos_[&sl - en.slots_.data()].store(int(sl.tokens.size()), std::memory_order_relaxed);
      en.note_kv(sl);
    }
  } note{*this, slot};
  const uint64_t want_gen = slot.gen;
  uint64_t seen_req = requests_.load();  // (a request that arrives after this ends the work at a chunk boundary; read again once the SSD read, which gives the turn up, is over)
  const double t0 = now_ms();
  // the answer as the client sends it back ("stop": no tool calls), then a placeholder user turn: the
  // template renders answers before the last user query without their think block, so render it that
  // way and keep the text up to the placeholder turn's start
  // (the reasoning memory puts back what chat() will: this answer's too, when the client sends it without)
  ChatRequest r2 = with_answer(r, res.content, res.reasoning, [this](ChatRequest& q) {
    restore_reasoning(q);
    default_template_kwargs(q);
  });
  static const std::string marker = "\x01nace-history-marker\x01";
  r2.messages.push_back({{"role", "user"}, {"content", marker}});
  std::vector<vision::Prepared> images;  // the request's, as chat() prepared them (no download again)
  if (res.images) images = *res.images;
  std::string text;
  try {
    if (vision_ && vision::image_sources(r2.messages).size() != images.size()) return;
    text = render(r2, false);
  } catch (...) {
    return;
  }
  const size_t mpos = text.rfind(marker);
  const size_t cut = mpos == std::string::npos
                         ? std::string::npos
                         : text.rfind(ink2_ ? "<|message_user|>" : flint_ ? "<|user|>" : "<|im_start|>", mpos);
  if (cut == std::string::npos) return logd("history: nothing, no marker in the rendered text");
  text.resize(cut);
  std::vector<int> t2 = tok_.encode(text);
  vision::Prompt mm;
  const vision::Prompt* mmp = nullptr;
  if (!images.empty()) {
    try {
      mm = expand_images(t2, images);
    } catch (...) {
      return;
    }
    t2 = mm.ids;
    mmp = &mm;
  }
  const std::vector<int>& k2 = mmp ? mm.keys : t2;
  // prefill all but the last token: the follow-up's own prefill then starts with it, so its MTP
  // history pass covers the pair (hidden, next token) of this turn's last row
  const int n = int(t2.size()) - 1;
  const size_t common = common_rows(slot, k2, mmp);
  // nothing to add, or the live state matches it as far as it goes (the follow-up continues it)
  if (!stolen && n > 0 && common == slot.tokens.size() && !slot.live_ok) {
    slot.live_ok = true;  // (the SSD prefix cache saves the live state too)
    ++slot.version;
  }
  if (n <= 0 || int(common) >= n || (!stolen && common == slot.tokens.size()))
    return logd("history: nothing to add (n %d, common %zu of the slot's %zu tokens)", n, common, slot.tokens.size());
  const TurnCheckpoint* best = nullptr;
  for (auto& c : slot.ckpts)
    if (!stolen && !c.prefix && c.pos > 0 && c.pos <= int(common) && c.pos < n && (!best || c.pos > best->pos)) best = &c;
  Seq& s = *slot.seq;
  if (n + 64 >= s.limit) return logd("history: no room (n %d, limit %d)", n, s.limit);
  // A slot that read its conversation back from the SSD (another request took it meanwhile: a title or summary request
  // beside the conversations) holds the live state only: the checkpoint at the user's first question is gone, and
  // the follow-up would read everything after it again. The SSD has the conversation's stored states: the newest at
  // or before the point where the rendered reply diverges is read into the slot (NI_HISTORY_DISK=0: not).
  static const bool from_disk_on = [] {
    const char* v = getenv("NI_HISTORY_DISK");
    return !(v && *v && atoi(v) == 0);
  }();
  bool from_disk = false;
  int start = 0;
  if (!best) {
    std::string have;
    for (auto& c : slot.ckpts) have += " " + std::to_string(c.pos) + (c.prefix ? "p" : c.query ? "q" : "");
    if (!from_disk_on || !disk_ || lili_ || dory_ || !images.empty())
      return logd("history: no restore point to start from (n %d, common %zu, slot %zu tokens; points:%s)", n, common,
                  slot.tokens.size(), have.c_str());
    if (!model_->reserve(s, n + 64)) return;
    // the slot is this work's while the SSD is read (the reads give the turn up)
    struct Hold {
      Engine& en;
      Slot& sl;
      ~Hold() {
        en.slot_pos_[&sl - en.slots_.data()].store(int(sl.tokens.size()), std::memory_order_relaxed);
        en.note_kv(sl);
        sl.busy = false;
        --en.active_;
        en.turn_.notify();
      }
    };
    slot.busy = true;
    ++active_;
    Hold hold{*this, slot};
    const pcache::Hit hit = disk_lookup(k2, n, 0, 0, nullptr);
    if (!hit || hit.pos < 64 || hit.pos >= n || slot.gen != want_gen)
      return logd("history: no restore point to start from (n %d, common %zu, slot %zu tokens; points:%s; SSD: %s)", n,
                  common, slot.tokens.size(), have.c_str(), hit ? "too early or the slot changed" : "none");
    // the live state goes to the SSD first unless it is there, written here when the slot is taken next (a copy queued in
    // the background could fail after the slot was cleared, and the conversation would be lost, #467)
    disk_leaving(slot, 0, true);
    // it is not always saved (no room, too large to copy and not worth a wait): the conversation another request left in a
    // slot taken here is never replaced unsaved, its next request would pay for it
    if (stolen && !disk_safe_to_replace(slot))
      return logd("history: given up, slot %zu's conversation (%zu tokens) is not on the SSD and would be lost", size_t(&slot - slots_.data()), slot.tokens.size());
    slot.tokens.clear();
    slot.fills.clear();
    for (auto& c : slot.ckpts) c.pos = -1;
    ++slot.version;
    if (!disk_restore(slot, hit)) {
      model_->reset(s);
      slot.tokens.clear();
      return logd("history: the stored conversation could not be read");
    }
    start = int(slot.tokens.size());
    from_disk = true;
    if (stolen) {  // the slot holds this conversation now: another request is a new use of it, and it is a continued one
      ++slot.gen;
      slot.turns = std::max(slot.turns, 2);
      slot.last_used = ++clock_;  // (the next new conversation must not take the slot just filled first)
      slot.key = r.cache_key;
    }
    seen_req = requests_.load();
    // (Hold ends here: the rest runs under the turn as before, with no wait for the SSD)
  } else {
    for (const vision::ImageSpan& sp : mm.spans)  // an image to encode: left to the next request
      if (sp.pos + sp.n > best->pos) return;
    if (!model_->reserve(s, n + 64)) return;
    start = best->pos;
  }
  Gpu& g = Gpu::get();
  auto e = g.begin();
  if (best) model_->restore(*e, s, *best);
  for (auto& c : slot.ckpts)
    if (c.pos > start) c.pos = -1;
  std::copy(t2.begin(), t2.end(), s.tokens());
  model_->set_rope_positions(s, n, mm.spans);
  // DFlash2: the drafter's context ring goes back to the checkpoint with the target state (the SSD's state brings its
  // own), and the rows prefilled here enter it like prompt rows (captured by every pass, projected after the last chunk)
  if (dfl_) {
    if (best) dfl_->encode_ring_copy(*e, *slot.dckpts[size_t(best - slot.ckpts.data())], *slot.dseq);
    DFlash2::rewind(*slot.dseq, start);
    dfl_->begin_prefill(n, start);
  }
  if (lili_) {
    lili_->encode_copy(*e, *slot.lckpts[size_t(best - slot.ckpts.data())], *slot.lseq);
    NhDrafter::rewind(*slot.lseq, start);
    lili_->begin_prefill(n, start);
  }
  SamplingParams sp;
  const int C = prefill_chunk_for(n - start);
  const bool even = prefill_even_chunks() && !model_->ane_split_on();
  // NI_HISTORY_YIELD=1 (default off): a request that arrives while the rows are prefilled waits for one chunk, not for the
  // whole history: the rows done stay, as a history that ends there. Measured on the 4B without its drafter (30 turns,
  // a fresh request 0.9 s after a final answer): that request's first token comes after 1.25 s instead of 2.7 s, but
  // the interrupted conversation's next question then reads only 5216 of 9206 rows from the cache (1.44 s instead of
  // 0.06 s), as the rest of its history is not resumed. Off, as that is the miss this fixes. With a DFlash2 or
  // LiLiCorr drafter it never yields (their state takes the last chunk's commit).
  static const bool yield_on = [] {
    const char* v = getenv("NI_HISTORY_YIELD");
    return v && *v && atoi(v) == 1;
  }();
  const bool can_yield = yield_on && !dfl_ && !lili_;
  int done_to = n;
  for (int p = start; p < n;) {
    const int T = prefill_chunk_rows(C, p, n, even);
    // as in chat(): a chunk the NI_ANE split runs is checkpointed and waited for, and rerun on the GPU
    // alone if the split failed (the rerun captures its rows for the drafter again)
    const bool split = model_->ane_splits(T);
    if (split) {
      if (!ane_ck_) ane_ck_ = std::make_unique<Checkpoint>(model_->new_checkpoint());
      model_->save(*e, s, *ane_ck_, p);
    }
    model_->encode_prefill(*e, s, p, T, sp, 0, false);
    if (spec_) q35_->encode_mtp_prefill(*e, s, p, T, 0);  // next tokens known up to t2[n]
    if (split) {
      wait_split(*e);
      if (!model_->ane_finish_chunk()) {
        e = g.begin();
        model_->restore(*e, s, *ane_ck_);
        model_->encode_prefill(*e, s, p, T, sp, 0, false);
        if (spec_) q35_->encode_mtp_prefill(*e, s, p, T, 0);
        e->commit_and_wait();
      }
      e = g.begin();
    }
    p += T;
    if (lili_ && p == n) {
      lili_->end_prefill();
      lili_->encode_prefill_commit(*e, *slot.lseq);
    }
    if (dfl_ && p == n) {
      dfl_->end_prefill();
      dfl_->encode_prefill_commit(*e, *slot.dseq);
    }
    e->commit();
    if (p < n && can_yield && history_should_yield(seen_req, requests_.load())) {
      done_to = p;
      break;
    }
    if (p < n) e = g.begin();
  }
  e->wait();
  slot.tokens.assign(k2.begin(), k2.begin() + done_to);
  slot.img_spans = mm.spans;
  slot.img_digests = mm.digests;
  disk_filled(slot, start, done_to);
  slot.live_ok = true;  // the follow-up continues this state
  ++slot.version;
  logi("history: prefilled %d tokens of the rendered reply (from %d%s%s) in %.0f ms", done_to - start, start,
       from_disk ? ", read from the SSD" : "",
       done_to < n ? (", stopped " + std::to_string(n - done_to) + " rows short: a request arrived").c_str() : "",
       now_ms() - t0);
}

void Engine::remember_reply(const ChatRequest& r, const ChatResult& res) {
  if (res.finish_reason != "stop" || res.slot < 0) return;
  std::lock_guard<std::mutex> lk(answered_mu_);
  if (!answered_.empty() && answered_.back()->slot == res.slot && answered_.back()->slot_gen == res.slot_gen) return;
  auto a = std::make_shared<Answered>();
  a->r = r;
  a->r.messages = vision::without_image_data(r.messages);  // (renders the same: the engine renders images this way)
  a->r.live = nullptr;
  a->r.grammar = nullptr;
  a->content = res.content;
  a->reasoning = res.reasoning;
  a->reply = content_text(ojson(res.content));
  a->slot = res.slot;
  a->slot_gen = res.slot_gen;
  a->images = res.images;
  answered_.push_back(std::move(a));
  while (answered_.size() > kAnswered) answered_.pop_front();
}

std::shared_ptr<const AnsweredReply> draft_conversation(const std::deque<std::shared_ptr<const AnsweredReply>>& answered,
                                                        const std::string& key, const std::string& after) {
  const std::string want = content_text(ojson(after));
  for (auto it = answered.rbegin(); it != answered.rend(); ++it)
    if ((key.empty() || (*it)->r.cache_key == key) && (*it)->reply == want) return *it;
  return nullptr;
}

DraftResult Engine::draft(const std::string& key, const std::string& after, const std::string& text) {
  const double t0 = now_ms();
  DraftResult out;
  auto done = [&](const char* status) {  // (nothing read)
    out.status = status;
    out.ms = now_ms() - t0;
    logd("draft: %s (prompt %d, cached %d) in %.1f ms", status, out.prompt_tokens, out.cached_tokens, out.ms);
    return out;
  };
  // The Qwen3.5 family (its checkpoints hold the drafter's ring; the MTP head's KV rows need none). Not Nemotron-H (its
  // drafters' contexts), Dory (loop counts), Flint or Inkling-2.
  if (!q35_ || nh_ || dory_ || flint_ || lili_ || ink2_) return done("unsupported");

  // ---- the conversation: the newest remembered reply whose text is `after` ----
  std::shared_ptr<const Answered> a;
  {
    std::lock_guard<std::mutex> lk(answered_mu_);
    a = draft_conversation(answered_, key, after);
  }
  if (!a) return done("no_conversation");

  // ---- the next request's prompt as far as the draft goes (CPU only, before the GPU turn) ----
  std::vector<vision::Prepared> images;  // the conversation's, as chat() prepared them
  if (a->images) images = *a->images;
  DraftPrompt dp;
  try {
    const ChatRequest answered =
        with_answer(a->r, a->content, a->reasoning, [this](ChatRequest& q) {
          restore_reasoning(q);
          default_template_kwargs(q);
        });
    dp = draft_prompt(answered, text, [&](const ChatRequest& q) {
      if (vision_ && vision::image_sources(q.messages).size() != images.size()) throw vision::Error("images");
      return render(q, false);
    });
  } catch (...) {
    return done("unsupported");
  }
  if (dp.user_at == std::string::npos) return done("unsupported");
  int user_at = -1;  // the user turn's first row: the end of the history
  std::vector<int> ids = tok_.encode(dp.text, dp.user_at, &user_at);
  vision::Prompt mm;
  const vision::Prompt* mmp = nullptr;
  if (!images.empty()) {
    try {
      mm = expand_images(ids, images, &user_at);
    } catch (...) {
      return done("unsupported");
    }
    ids = mm.ids;
    mmp = &mm;
  }
  const std::vector<int>& keys = mmp ? mm.keys : ids;
  const int n = int(ids.size());
  const int end = n - 1;  // rows read: the request reads the last token (its MTP pair; the next text may change it)
  out.prompt_tokens = n;
  if (user_at <= 1 || end <= user_at) return done("unsupported");

  // ---- the GPU turn, only while the server is idle ----
  std::unique_lock<TurnLock> lk(turn_, std::try_to_lock);
  if (!lk.owns_lock() || active_ > 0) return done("busy");
  const uint64_t seen = requests_.load();
  if (a->slot >= int(slots_.size())) return done("no_conversation");
  Slot& slot = slots_[size_t(a->slot)];
  Seq& s = *slot.seq;
  // another request on the slot since the reply (dropped for memory, another conversation, the next turn)
  if (slot.gen != a->slot_gen || slot.tokens.empty() || s.cap == 0) return done("no_conversation");
  struct Note {  // (every return from here: the slot's tokens and capacity as the draft left them, for view(); under the turn)
    Engine& en;
    const Slot& sl;
    ~Note() {
      en.slot_pos_[&sl - en.slots_.data()].store(int(sl.tokens.size()), std::memory_order_relaxed);
      en.note_kv(sl);
    }
  } note{*this, slot};
  if (end + 64 >= s.limit) return done("no_room");
  // The live state when the draft extends it, else the newest turn checkpoint inside the common prefix (the user
  // turn's for an edited draft, the reply's before the history prefill ran; not the prefix one: no drafter context)
  const size_t common = common_rows(slot, keys, mmp);
  const int live = int(slot.tokens.size());
  const TurnCheckpoint* best = nullptr;
  int start = live;
  if (int(common) == live) {
    if (live >= end) {
      out.cached_tokens = live;
      slot.last_used = ++clock_;
      return done("unchanged");
    }
  } else {
    for (auto& c : slot.ckpts)
      if (!c.prefix && c.pos > 0 && c.pos <= int(common) && c.pos < end && (!best || c.pos > best->pos)) best = &c;
    if (!best) return done("no_conversation");
    start = best->pos;
  }
  for (const vision::ImageSpan& sp : mm.spans)  // an image to encode: left to the request
    if (sp.pos + sp.n > start) return done("unsupported");
  const bool kv_ok = model_->reserve(s, end + 64);
  note_kv(slot);
  if (!kv_ok) return done("no_room");  // (the slot's own KV cache; no other slot's is dropped)
  // The user turn's checkpoint: the conversation as the history prefill leaves it (all but its last token), where a
  // request without drafts starts; a draft that restores it computes the rows of one draft of its text, in its passes
  const int turn_at = user_at - 1;
  const std::string from = !best ? "the live state" : best->pos == turn_at ? "the user turn's checkpoint"
                                                    : "the turn checkpoint at " + std::to_string(best->pos);

  Gpu& g = Gpu::get();
  std::unique_ptr<Encoder> e = g.begin();
  if (best) {
    model_->restore(*e, s, *best);
    if (dfl_) dfl_->encode_ring_copy(*e, *slot.dckpts[size_t(best - slot.ckpts.data())], *slot.dseq);
  }
  // the drafter's ring at `start` (behind it after a reply: nothing before it is then usable, as in chat())
  if (dfl_) DFlash2::rewind(*slot.dseq, start);
  for (auto& c : slot.ckpts)
    if (c.pos > start) c.pos = -1;
  slot.tokens.resize(size_t(start));
  ++slot.version;
  // It takes the checkpoint chat()'s rule gives a turn boundary (invalid, else a tool response's, else the oldest; not
  // the prefix one): the reply's own boundary stays until the request saves its own over the older of the two
  TurnCheckpoint* uck = nullptr;
  if (start <= turn_at) {
    bool have = false;
    for (auto& c : slot.ckpts) have = have || (!c.prefix && c.pos == turn_at);
    auto rank = [](const TurnCheckpoint& k) { return k.pos < 0 ? 0 : keep_query_ckpts() && k.query ? 2 : 1; };
    if (!have)
      for (auto& k : slot.ckpts)
        if (!k.prefix && (!uck || rank(k) < rank(*uck) || (rank(k) == rank(*uck) && k.pos < uck->pos))) uck = &k;
  }
  auto save_turn = [&](Encoder& en) {
    model_->save(en, s, *uck, turn_at);
    uck->temporary = false;
    uck->query = true;
    if (dfl_) dfl_->encode_ring_copy(en, *slot.dseq, *slot.dckpts[size_t(uck - slot.ckpts.data())]);
    uck = nullptr;
  };
  std::copy(ids.begin(), ids.end(), s.tokens());
  model_->set_rope_positions(s, end, mm.spans);
  if (uck && start == turn_at) save_turn(*e);
  SamplingParams sp;
  const int C = prefill_chunk_for(end - start);
  const bool even = prefill_even_chunks() && !model_->ane_split_on();
  int p = start;
  bool stopped = false;
  while (p < end) {
    // a request arrived, or waits for the GPU turn: it goes first, and the slot holds what was read
    if (p > start && (requests_.load() != seen || turn_.waiting() > 0)) {
      stopped = true;
      break;
    }
    if (!e) e = g.begin();
    // chunks as a prompt's, cut at the user turn's checkpoint; a DFlash drafter's ring takes each chunk's rows after it
    // (at most kCtxKeep, what the prompt capture holds), so it holds every row read whenever the reading stops
    int T = prefill_chunk_rows(C, p, p < turn_at ? turn_at : end, even);
    if (dfl_) T = std::min(T, DFlash2::kCtxKeep);
    // as in chat(): a chunk the NI_ANE split runs is checkpointed and waited for, and rerun on the GPU alone if the
    // split failed (the rerun captures its rows for the drafter again)
    const bool split = model_->ane_splits(T);
    if (split) {
      if (!ane_ck_) ane_ck_ = std::make_unique<Checkpoint>(model_->new_checkpoint());
      model_->save(*e, s, *ane_ck_, p);
    }
    if (dfl_) dfl_->begin_prefill(p + T, p);
    model_->encode_prefill(*e, s, p, T, sp, 0, false);
    if (spec_) q35_->encode_mtp_prefill(*e, s, p, T, 0);  // MTP history pairs: the next tokens are known up to ids[end]
    if (split) {
      wait_split(*e);
      if (!model_->ane_finish_chunk()) {
        e = g.begin();
        model_->restore(*e, s, *ane_ck_);
        model_->encode_prefill(*e, s, p, T, sp, 0, false);
        if (spec_) q35_->encode_mtp_prefill(*e, s, p, T, 0);
        e->commit_and_wait();
      }
      e = g.begin();
    }
    p += T;
    if (dfl_) {
      dfl_->end_prefill();
      dfl_->encode_prefill_commit(*e, *slot.dseq);
    }
    if (uck && p == turn_at) save_turn(*e);
    e->commit_and_wait();
    e.reset();
    slot.tokens.assign(keys.begin(), keys.begin() + p);
  }
  slot.img_spans = mm.spans;
  slot.img_digests = mm.digests;
  disk_filled(slot, start, p);
  slot.live_ok = false;  // (the SSD keeps the user turn's checkpoint, not a state the next draft replaces)
  slot.last_used = ++clock_;
  ++slot.version;
  out.cached_tokens = start;
  out.prefilled_tokens = p - start;
  out.status = stopped ? "interrupted" : "prefilled";
  out.ms = now_ms() - t0;
  logi("draft: read %d tokens ahead (prompt %d; from %d, %s) in %.0f ms%s", p - start, n, start, from.c_str(), out.ms,
       stopped ? "; stopped: a request arrived" : "");
  return out;
}

} // namespace ni
