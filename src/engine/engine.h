// Chat engine: prompt rendering (Jinja chat template), prefix reuse across turns, generation,
// and streaming output parsing (reasoning / content / tool calls) for Qwen3.5+ models (MLX safetensors, Qwen3.8-Flash-Next
// included), Nemotron-H models (NVIDIA's safetensors) and Recursive's Flint (MLX safetensors).
#pragma once
#include "engine/chat.h"
#include "engine/grammar.h"
#include "engine/prefix_cache.h"
#include "engine/reasoning_memory.h"
#include "engine/think_control.h"
#include "hub/hub.h"
#include "model/clover.h"
#include "model/dflash2.h"
#include "model/dory.h"
#include "model/flint.h"
#include "model/kflash_budget.h"
#include "model/kflash_wrap.h"
#include "model/lilicorr.h"
#include "model/nemotron_h.h"
#include "model/qwen35.h"
#include "model/qwen4_exp.h"
#include "tokenizer/tokenizer.h"
#include "vision/encoder.h"

#include <nlohmann/json.hpp>

#include <functional>
#include <memory>
#include <atomic>
#include <condition_variable>
#include <deque>
#include <mutex>
#include <optional>
#include <string>
#include <vector>

namespace ni {
class Hy4Flash;
class Inkling2;
}

namespace ni::splash {
class Runtime;
}

namespace minja {
class chat_template;
}

namespace ni {

using ojson = nlohmann::ordered_json;

struct EngineOptions {
  std::string model_dir;
  std::shared_ptr<const hub::OpenedModel> opened_model;  // the native model's lease, kept through idle reloads
  std::string model_id;        // id reported by /v1/models (default: directory name)
  int context = 32768;         // capacity of each slot (tokens)
  // requests that run at once, each on a slot with its own KV cache and state that keeps its conversation warm
  // (more wait for a free one); 0 = auto_slots()
  int slots = 0;
  int prefill_chunk = 0;       // rows per prefill pass; 0 = 2048, or 1024 when that leaves too little memory
  // The largest chunk the peers take a pass (a `--split` or pair head: each stage advertises its own room, and a
  // pass wider than a stage's chunk breaks the link); the plan stays the plan when it fits, and a wider one (the 4096-row
  // defaults) falls back to this model's own without-the-wide-default chunk. 0 = no cap (a single Mac).
  int prefill_chunk_cap = 0;
  int spec_depth = -1;         // MTP draft tokens per cycle (0 = no speculative decoding, -1 = model default)
  double mem_budget_gb = 0;    // GPU memory Kapitsa may hold (GB); 0 = default_mem_budget()
  // DFlash2 block drafter (replaces MTP when loaded): "auto" = DFlash2::find() next to the model / in
  // ~/.cache/nace-infer-models/drafters (MTP when none matches), "none" = MTP, or a drafter directory.
  // "" = NI_DFLASH if set (auto | none | 0 | <dir>), else auto. spec_depth 0 turns "auto" off too.
  std::string dflash;
  std::string suppress_tokens;
  // Images (models with a vision tower): at most this many pixels per image (fewer tokens, faster; resized as the
  // model's processor resizes); vision::kModelDefaultPixels = the encoder's default (1.2 million; Nemotron 3.5 Bolt
  // and Super-VL 1.4 million), 0 = the model's own limit (Qwen3.5-4B, Qwen3.6, Qwen3.8: 16.7 million, Bolt and
  // Super-VL: 13312 patches of 16x16).
  long image_max_pixels = vision::kModelDefaultPixels;
  // Looped models (Dory): the recurrent block's loop count when a request names none (0: the model's default, 2 for
  // Dory 1.0; requests choose 1-4 with "loops" or a reasoning effort), and the recurrent layers' KV ("": last-loop)
  int loops = 0;
  std::string loop_kv;
  // SSD prefix cache (src/engine/engine_disk.cpp): conversations' states kept on the SSD across restarts. "auto" (`kapitsa
  // serve`'s default: a quarter of the free space beyond 10 GiB, at most 32 GiB), "0" off, or a size ("16G"). "" =
  // NI_DISK_CACHE if set, else off (tools that construct an engine write nothing unless asked).
  std::string disk_cache;
  // With splash_model set, text generation runs in a Splash child process from splash_binary. The child and
  // this engine read the same resolved folder; this engine only reads its tokenizer, chat template and stop ids.
  // `context` is the child's context (tokens); splash_args follow the positional arguments of serve-native (e.g.
  // "--verify-rows", "2"). Requests that need what Splash's native protocol does not carry here (images, structured
  // output) are refused as invalid, never run elsewhere.
  std::shared_ptr<const hub::OpenedModel> splash_model;  // the resolved target and its lease, kept through child recovery
  std::string splash_binary;
  std::vector<std::string> splash_args;
  std::vector<std::string> splash_env;  // "NAME=value" for the child: KFlash's switches (splash::pick_engine), else none
  bool splash_conversation_salt = false;  // a cache_salt per conversation: requests share cached prompts only within one
  bool splash_persistent_cache = false;  // --persistent-cache on for the child (Splash's SSD cache across restarts)
};

// The model's memory plan from its headers (config.json and the safetensors headers): Qwen3.5 family, Qwen3.8-Flash-Next,
// Nemotron-H or Dory.
MemPlan model_plan(const std::string& model_dir, int prefill_chunk);

// Why a model folder is not one Kapitsa runs, from its config.json's model_type ("" when it is, or has no config.json):
// another architecture is refused with this message before any plan or load reads the Qwen3.5 family's fields from it.
// model_plan throws it (std::runtime_error) and the engine's load stops with it.
std::string unsupported_model(const std::string& model_dir);
bool prompt_opens_thinking(const std::string& text);  // a rendered prompt that ends inside the reasoning
std::string validate_token_suppression(const std::string& model_dir, const std::string& suppress_tokens);

// Slots when none are asked for (EngineOptions::slots 0): kAutoSlots, so that an agent's conversation and its parallel
// subagents or side requests each run on a warm slot of their own, or as many (down to 2, the old default) as the
// model's memory plan, the engine's own, holds without costing anything two slots have: one full --ctx conversation
// beside them, the same decoding (drafter) and the same prefill chunk; 1 where two slots cannot start (a conversation
// of the context, up to 8K tokens, with 256-row prefill buffers) and one can. From the safetensors headers alone (the engine,
// `kapitsa serve` and `kapitsa doctor` share it).
constexpr int kAutoSlots = 4;
int auto_slots(const std::string& model_dir, const EngineOptions& opt, size_t budget);
// The slots a fit check counts before the model is known: the ones asked for, else 2 (auto never takes fewer).
inline int fit_slots(int slots) { return slots > 0 ? slots : 2; }

// GPU memory Kapitsa holds at most by default: Metal's recommended working set for this GPU
// (recommendedMaxWorkingSetSize, which macOS sizes from the RAM) minus a margin (4%, at least 512 MB) for
// the Neural Engine service's buffers and other GPU users. NI_MEM_BUDGET=<GB> overrides it.
size_t default_mem_budget();
// Qwen3.8-Flash-Next: the memory budget the engine gives the model (Qwen4Exp's mem_budget), the slots' state and one
// conversation's KV cache (up to 32K tokens) set apart; a Q2_0 pack's expert store takes what that leaves after the
// weights (the engine and `kapitsa doctor` share it). At least 1 byte.
size_t flash_next_model_budget(const MemPlan& mp, int slots, int context, size_t budget);
// The group-slot store-world a pre-load fit check sees (PR #628): the automatic expert store the load will pick
// for a Q2_0 Flash-Next pack, planned as `kapitsa doctor` displays it, run through q20::group_world - the
// store-world choice, one decision in one place. A store complete without the charge never groups and never
// pays (.charge 0; every fit number stays the bare one, which is what keeps a full default-context ladder); an
// incomplete one allocates MemPlan::group_slots (Qwen4Exp::init_store decides live - the authority), and every
// pre-load fit number that must carry the reservation adds `.charge` (start_need, conversation_fits, the chunk
// picks). An NI_EXPERT_STORE pin decides its own world exactly as the load does (q20::store_pin_bytes, one
// shared parser), so a short pin reserves the slots even where the automatic store would come out complete,
// and a pin holding every expert never groups and never pays. group_slots is 0 for every model but a streamed
// Q2_0 trunk pack, so for everything else this is the plain planned sizing, uncharged.
q20::GroupWorld planned_group_world(const MemPlan& m, int slots, int ctx, size_t budget);
// The prefill chunk (rows) the engine picks when none is given: 2048, or 1024 when 2048-row buffers would leave
// less than one conversation of `context` tokens in the budget (activations scale with the chunk), less (a multiple of
// 64, at least 256) when 1024-row ones would leave less than the tokens the engine starts with (the context, up to 8K)
int auto_prefill_chunk(const std::string& model_dir, int context, int slots, size_t budget);
// Flash-Next's Q2_0 pack, where auto_prefill_chunk picks 4096 rows: the chunk it would pick without that (what a
// prefill of fewer than two 4096-row chunks runs), else 0
int prefill_narrow_chunk(const std::string& model_dir, int context, int slots, size_t budget);
// Rows of the next prefill chunk with `p` of `n` rows done: min(chunk, n - p), or with `even` those rows split evenly
// over the chunks that rule would take (a 4130-token prompt at a 2048 chunk is 2048+2048+34 plain, 2065+2065 even), so
// a prompt a few rows past a multiple of the chunk pays no extra pass. Never more than `chunk` rows, so the planned
// buffers still hold every chunk; `even` is off for a model whose prefill a Neural Engine split runs (it needs chunks
// of at most FfnSplit::kMaxRows rows), see Model::ane_split_on.
int prefill_chunk_rows(int chunk, int64_t p, int64_t n, bool even);
// Rows the prefill buffers plan for: `chunk` plus its tail room (2112 for 2048), so an even chunk still fits them
int prefill_chunk_room(int chunk);
// NI_BAL (default on; 0 = the chunking before tail room and even chunks), read once
bool prefill_even_chunks();

// What the engine settles before it loads a model, from the safetensors headers alone (its constructor and
// `kapitsa doctor` share it): the DFlash2 drafter and the prefill chunk.
struct LoadPlan {
  bool dflash_auto = false;       // the drafter is looked for (--dflash auto)
  bool dflash_off = false;        // --dflash none, or auto with --spec 0
  bool dflash_named = false;      // --dflash <dir> (a model without a block drafter ignores it)
  std::string dflash;             // the drafter to load ("" = none: MTP or plain decoding)
  std::string dflash_left_out;    // the drafter auto found and leaves out (it would cost context, below)
  std::string dflash_unbound;     // a drafter found (or named) for a model no block drafter binds to: Flash-Next
  bool dflash_unbound_missing = false;  // that one was named with --dflash and is not a folder on disk
  size_t dflash_bytes = 0;        // the loaded drafter's weights and rings (live + one per checkpoint, every slot)
  size_t dflash_found_bytes = 0;  // the same for the drafter found, loaded or left out
  int prefill_chunk = 2048;
  int prefill_narrow = 0;  // prefill_narrow_chunk (an auto prefill_chunk only): a prefill under 2 chunks runs these rows
};
// dflash: "auto", "none" / "0" / "off", a drafter directory, or "" (NI_DFLASH if set, else auto); spec_off: --spec 0.
// auto leaves a drafter out where one conversation of `context` tokens would not fit the budget beside it (context
// before speed); prefill_chunk 0 = auto_prefill_chunk with the drafter's memory set aside.
LoadPlan plan_load(const std::string& model_dir, const std::string& dflash, bool spec_off, int context, int slots,
                   size_t budget, int prefill_chunk, int prefill_chunk_cap = 0);

// Which drafter an engine decodes with, and why no block drafter does when none does. The engine logs it once before
// "engine ready" as "drafter: <kind>[ <source>] (<reason>)", the line `kapitsa bench` records (bench::parse_drafter).
struct DrafterFacts {
  std::string model_dir;
  bool block_path = false;  // the model takes a block drafter (Qwen3.5 family but Flash-Next; Nemotron-H)
  bool named = false;       // --dflash <dir> (else auto, or off)
  bool off = false;         // --dflash none / NI_DFLASH=0, or auto with --spec 0
  bool spec_off = false;    // --spec 0
  std::string loaded;       // the block drafter's folder ("" = none loaded)
  std::string loaded_kind;  // DFlash2, DFlash (v1), LiLiCorr or DSpark
  std::string left_out;     // a drafter found and left out for the context it would cost
  std::string unsupported;  // a drafter found whose format this model's embedding / output layer does not fit
  std::string unbound;      // a drafter found for a model that takes none (Flash-Next: LoadPlan::dflash_unbound)
  bool unbound_missing = false;  // the name given is not on disk: reported as a name, never as a find
  int mtp_depth = 0;        // MTP speculative decoding's depth (0: off)
  std::string self_drafts;  // drafting without a drafter model: "prompt lookup", Dory's "1-loop drafts", ...
};
struct DrafterUse {
  std::string kind;    // DFlash2, DFlash, LiLiCorr, DSpark, MTP or none
  std::string source;  // the block drafter's folder name, never a full path ("" for MTP and none)
  std::string reason;  // how it was picked, or why no block drafter decodes; never parentheses (the line's parser)
  std::string unused;  // a drafter found on disk that does not decode ("" = none): the engine warns about it
};
DrafterUse drafter_use(const DrafterFacts& f);
std::string drafter_line(const DrafterUse& u);  // "drafter: <kind>[ <source>] (<reason>)"
// What an engine starts a model with, as `kapitsa serve` resolves it before loading: the context (opt.context <= 0:
// default_context, serve's without --context; else as given, which serve has capped at the model's limit with
// context_within_limit), the slots (opt.slots 0: auto_slots at
// that context), the load plan and the prefill chunk (opt.prefill_chunk 0: the load plan's). Engine's constructor and
// `kapitsa doctor` (its expert store line) share it, so doctor plans what serve starts.
struct StartPlan {
  int context = 0, slots = 0, prefill_chunk = 0;
  LoadPlan load;
};
StartPlan start_plan(const std::string& model_dir, const EngineOptions& opt, size_t budget);
// What the engine needs to start a model (it refuses to load it past the budget): the weights, the MTP head, the
// drafter plan_load keeps, prefill buffers for `prefill_chunk` rows plus the group-slot charge the store-world
// choice predicts for `budget` (planned_group_world; 0 for every model but a streamed Q2_0 pack whose predicted
// store stays incomplete), the slots' state and an 8k-token conversation (min(context, 8192)). From config.json
// and the safetensors headers alone, so `kapitsa serve` can check a model before downloading it (hub::plan_dir).
struct StartNeed {
  size_t bytes = 0;
  std::string parts;  // what each part needs, for the "insufficient memory" message
  size_t weights = 0;   // the weights alone
  std::string formats;  // their formats ("bf16", "4-bit g64 + 8-bit g64" ...)
};
StartNeed start_need(const std::string& model_dir, const LoadPlan& lp, int prefill_chunk, int context, int slots,
                     size_t budget);
// One conversation of `context` tokens fits within `budget` beside the model (1024-row prefill buffers, the slots'
// state, the Neural Engine split): plan_load's test before it keeps a drafter, and the test `kapitsa serve` without
// --model applies to pick the best model for this Mac.
bool conversation_fits(const std::string& model_dir, int context, int slots, size_t budget);
// Where conversation_fits does not hold, whether the conversation fits the way the engine then starts the model with
// `slots` (0: the slots it picks; more than one: never): one slot (auto_slots) and the prefill chunk auto_prefill_chunk
// takes below 1024 rows. Flint's 16gb on a 16 GB Mac: 448 rows and an 8K conversation.
bool small_start_fits(const std::string& model_dir, int context, int slots, size_t budget);
// A catalog variant on this Mac, from the engine's plan of its headers (its folder when downloaded, else
// hub::plan_dir's): 1 when one conversation of opt.context tokens fits beside it within `budget` and its DFlash2
// drafter (if it has one) is kept, 0 when not, -1 when it cannot be planned (not downloaded and offline).
int variant_fits(const hub::ModelRef& ref, const EngineOptions& opt, size_t budget);
// The variant `--model <name>` takes on this Mac: the catalog's default where it fits, else the first of the model's
// fallbacks that fits, else the smallest that could be planned (the engine then says what it needs); offline with
// nothing planned, a downloaded one or the default. *fits: whether the returned variant fits.
hub::ModelRef pick_variant(const hub::CatalogModel& m, const EngineOptions& opt, size_t budget, bool* fits = nullptr);

// What `--context` takes: tokens ("131072"), k or m of them as model cards count them (1024 and 1,048,576 tokens:
// "128k", "1m"), or max (kContextMax): the model's own limit. 0, with *why, when it is none of those.
constexpr int kContextMax = -1;
int parse_context(const std::string& s, std::string* why);
// The longest context the model was trained for: max_position_embeddings or model_max_length in its config.json
// (262,144 tokens for the Qwen3.5 family, Dory and Bolt, 1,048,576 for Lightning, Super-VL and Inkling-2); 0 when it
// does not say.
int model_context_limit(const std::string& model_dir);
// `context` within the model's limit, if it states one
int context_within_limit(const std::string& model_dir, int context);
// The context `kapitsa serve` and `kapitsa claude|codex|opencode|pi` take when none is given: the model's limit
// (model_context_limit: 256K, 1M), or kDefaultContext (128K) for a model that does not state one, or less where this
// Mac's memory is tight: the largest, in 8K steps down to kMinDefaultContext (32K), that keeps the drafter the model
// has at 32K, with one full conversation beside it (below 32K, in 8K steps and 1K steps below 8K, only for a model one
// slot cannot hold 32K tokens in: Flint with 2-bit experts on 16 GB, 8K). The memory is the budget (default_mem_budget:
// the GPU's working set less a 4% margin, 512 MB at least, or --mem-budget). The model and its precision are picked at
// 32K, and a context costs no memory until a conversation fills it (the KV cache grows with it). *why, if given: why
// it is not the model's limit (kModelLimit: it is; kDefault: the model states none).
constexpr int kDefaultContext = 131072, kMinDefaultContext = 32768;
enum class ContextWhy { kDefault, kModelLimit, kMemory, kMemoryWithDrafter };
int default_context(const std::string& model_dir, const EngineOptions& opt, size_t budget, ContextWhy* why = nullptr);

struct ChatRequest;
// The model's chat template: <dir>/chat_template.jinja, else tokenizer_config.json's chat_template ("" if none)
std::string chat_template_source(const std::string& model_dir);
std::string chat_template_sort_rewritten(const std::string& src);  // Qwen4's `set NS.V = NS.V | sort(attribute='position')` tag as a stable loop
bool prompt_opens_thinking(const std::string& text);                  // a rendered prompt that ends inside the reasoning
std::string chat_template_sort_left(const std::string& src);        // the first line with a `| sort` in a real tag, or ""
// A request's prompt by a chat template (Engine::render; CPU only, no model needed: tools/api_test checks it).
// `images`: image parts render as images (their data left out; the engine puts the images' rows in place), else image
// and video parts become a short note. `native`: the template renders every role and tool call itself (Flint's), so
// no minja polyfills and system messages after the first stay where they are.
std::string render_chat(const minja::chat_template& tmpl, const ChatRequest& r, bool add_generation_prompt,
                        bool images = false, bool native = false);
// Inkling-2-Mini (chat_template.jinja): direct C++ renderer (minja lacks tojson/dictsort kwargs and float filter)
// and matching effort resolver shared with Engine::request_thinking_level.
std::string render_inkling2_chat(const ChatRequest& r, bool images = false);
std::string inkling2_thinking_level(const ChatRequest& r);
// Flint's chat template rewritten for minja (engine.cpp)
std::string flint_template(std::string src);
// A request followed by its answer as the client sends it back (content, and the reasoning when the client sends
// reasoning back: it asks to keep every turn's thinking, or an earlier assistant turn came back with it), as the next
// request starts: what Engine::prefill_history and Engine::draft render. `restore`, if given, runs on it first (the
// engine's reasoning memory, as chat() puts back reasoning a client leaves out).
ChatRequest with_answer(const ChatRequest& r, const std::string& content, const std::string& reasoning,
                        const std::function<void(ChatRequest&)>& restore = nullptr);
// What of a user's draft can be read ahead: the text before its last run of whitespace (the word after it may still
// grow, and a token can change with it), "" when it has no whitespace.
std::string draft_readable(const std::string& text);
// The next request's prompt as far as a draft goes (Engine::draft; CPU only, tools/api_test checks it): `answered` (a
// request with its answer: with_answer), then a user turn holding draft_readable(draft), rendered by `render` (without
// a generation prompt) and cut where the draft ends. user_at: the character offset of the user turn's start (where the history
// ends); npos when the template renders no such turn.
struct DraftPrompt {
  std::string text;
  size_t user_at = std::string::npos;
};
DraftPrompt draft_prompt(const ChatRequest& answered, const std::string& draft,
                         const std::function<std::string(const ChatRequest&)>& render);

// Nemotron Nano 9B v2's chat conventions (CPU only; tools/nh_chat_check checks them): a template that switches
// thinking with "/think" / "/no_think" in a message and reads no enable_thinking; the request with its enable_thinking
// as that flag at the end of the last user message (else the first system message), or as it is without one; the tags
// a tokenizer has no tokens for, found in the template (<think>, <TOOLCALL>), which the output parser then matches in
// the text.
bool think_flag_template(const std::string& template_source);
ChatRequest think_flag_request(const ChatRequest& r);
// Qwen 4's chat template reads reasoning_effort as one of xhigh, high (its default), low and off, and raises on any
// other: a template that names xhigh and high and no medium. The effort to render a request with there ("" when the
// request's own renders as asked): medium, OpenAI's default amount, as high, the template's; xhigh and max (which
// apply_effort leaves to the template's default) as xhigh. CPU only; tools/api_test checks them.
bool xhigh_high_effort_template(const std::string& template_source);
std::string xhigh_high_effort(const ChatRequest& r);
// The thinking level shown for such a template: thinking_level's Qwen3.8 rungs as xhigh_high_effort renders them
std::string xhigh_high_thinking_level(const std::string& level, const ChatRequest& r);
// A template with a preserve_thinking switch (Qwen3.6) and the default Engine::default_template_kwargs gives it: on, unless
// the request sets it itself (chat_template_kwargs, false included). CPU only; tools/api_test checks them.
bool preserve_thinking_template(const std::string& template_source);
void default_preserve_thinking(ChatRequest& r, bool enabled);
TextTags text_tags_for(const Tokenizer& tok, const std::string& template_source);

// A reply the server sent that ended with "stop" (Engine::remember_reply): a conversation a draft can read ahead in.
struct AnsweredReply {
  ChatRequest r;                 // the request (its image parts without their data; r.cache_key: the conversation's key)
  std::string content, reasoning;
  std::string reply;             // content, trimmed (what `after` is compared with)
  int slot = -1;
  uint64_t slot_gen = 0;         // the slot's use count at the reply: another request on it since changes it
  std::shared_ptr<const std::vector<vision::Prepared>> images;
};
// The conversation a draft reads ahead in (Engine::draft; CPU only: tools/api_test checks it): of `answered` (oldest
// first), the newest whose reply is `after` (both trimmed) and, if `key` is not empty, whose request's prompt_cache_key
// is `key` (two chats can end in the same text), or null.
std::shared_ptr<const AnsweredReply> draft_conversation(const std::deque<std::shared_ptr<const AnsweredReply>>& answered,
                                                        const std::string& key, const std::string& after);

// A slot a new conversation (a prompt no slot can reuse 64 tokens of) may take, as Engine::pick_slot sees it.
struct NewConversationSlot {
  bool usable = true;    // not busy, and the prompt fits it
  int rank = 0;          // 0: empty, 1: a one-off (a title, a summary), 2: a continued conversation
  std::string key;       // the prompt_cache_key its last request sent ("" if none)
  bool prefix = false;   // it holds a prefix checkpoint the new prompt shares (the system prompt and tools)
  uint64_t last_used = 0;
};
// The slot a new conversation sent with prompt_cache_key `key` takes (-1: none; CPU only: tools/api_test checks it):
// the lowest rank; within it the slot whose conversation has that key (the request continues no slot, so the
// conversation the key named is over: compacted, or started again on a changed system prompt), then one with the
// shared prefix, then the least recently used. A key never moves a conversation ahead of a slot of a lower rank, so no
// more is evicted than without it, and "" matches no slot. by_key: set when the key chose the slot (it holds the key
// and another slot of its rank does not), so its conversation, and the SSD's entries of that key, are taken as over;
// when every slot of the rank holds the key (a client that sends one key for everything), it tells nothing.
int pick_new_conversation_slot(const std::vector<NewConversationSlot>& v, const std::string& key,
                               bool* by_key = nullptr);

// A slot's KV cache as the memory rule sees it (Engine::reserve_kv drops idle slots' caches, least recently used
// first, until a prompt fits), for evicted_prefix_slot.
struct KvCacheSlot {
  bool idle = true;      // not busy: its cache may be dropped for another slot's prompt
  int cap = 0;           // the KV rows its cache holds
  int prefix = 0;        // the row of its prefix checkpoint the new prompt shares (0: none)
  uint64_t last_used = 0;
};
// A new conversation was given slot `pick`; its prompt needs `need` KV rows and the budget has `free` rows left beside
// the caches held now. When the prompt does not fit without dropping other slots' caches and one of the slots that
// would be dropped holds a prefix checkpoint the prompt shares, in a cache that holds the prompt: that slot (the
// deepest checkpoint), else -1. Its conversation is lost to the memory rule either way, and with its cache the shared
// system prompt, which the new conversation would then read again from row 0; taking the slot itself restores the
// checkpoint instead. -1 too when the pick shares a prefix checkpoint itself. CPU only: tools/api_test checks it.
int evicted_prefix_slot(const std::vector<KvCacheSlot>& v, int pick, long free, int need);

// What one read ahead of a user's draft did (Engine::draft, POST /v1/draft; docs/usage.md has the statuses).
struct DraftResult {
  std::string status;  // prefilled unchanged interrupted busy no_conversation unsupported no_room
  int prompt_tokens = 0;     // the prompt as far as the draft can be read; the slot holds all but its last token
  int cached_tokens = 0;     // of them, what the slot held before (its live state, or the checkpoint it restored)
  int prefilled_tokens = 0;  // read by this call
  double ms = 0;             // wall time in the engine
};

// The engine's GPU turn: one request at a time encodes and runs model work. FIFO (a ticket lock): a request that gives
// up its turn between two steps of its own (prefill chunks, decode cycles) goes behind every request waiting, so the
// requests in flight take turns step by step. Events (a slot or memory freed, a request ended) wake requests that wait
// for one without holding the turn.
class TurnLock {
 public:
  void lock();
  void unlock();
  bool try_lock();  // the turn now when nobody holds it or waits for it (idle-time work: history prefill)
  // requests waiting for the turn (read by its holder between steps)
  int waiting() const { return waiting_.load(std::memory_order_relaxed); }
  // how long the holder has held the turn (ms; read by the holder)
  double held_ms() const;
  // events: the count (read while holding the turn); notify() adds one (while holding it)
  uint64_t events() const;
  void notify();
  // Gives up the turn until events() != seen, or until `stop` (polled every second without the turn) says so, then
  // waits for it again (behind the requests already waiting). True if an event happened.
  bool wait_event(uint64_t seen, const std::function<bool()>& stop = nullptr);

 private:
  mutable std::mutex m_;
  std::condition_variable cv_, ev_cv_;
  uint64_t next_ = 0, serving_ = 0, events_ = 0;
  std::atomic<int> waiting_{0};
  std::atomic<double> since_{0};  // when the holder took the turn (host ms)
};

class Engine {
 public:
  explicit Engine(const EngineOptions& o);
  ~Engine();
  const std::string& model_id() const { return opts_.model_id; }
  int context_length() const { return opts_.context; }
  int slots() const { return splash_ ? splash_slots_ : int(slots_.size()); }  // requests that run at once
  // What `kapitsa serve`'s status and engine view show (docs/control-socket.md, "Status"), from any thread without
  // the turn: the memory budget and what the GPU holds; of it, what the engine held before its slots (the model, its
  // drafter and their buffers) and what it took since (the slots' KV caches as they grow); each slot's positions as
  // its last request left them; whether it decodes with drafts. Native engines only (Splash: nothing to read).
  struct View {
    size_t budget = 0, allocated = 0, weights = 0, kv = 0;
    std::vector<int> slot_tokens;
    bool drafts = false;
    // The prefix caches. ram: the conversations the slots keep for follow-ups (their KV rows and recurrent-state
    // checkpoints, in the GPU memory counted above): `entries` slots that hold one, its `bytes` (KV capacity of those
    // slots plus their checkpoints' buffers), and the requests since the load that continued from a slot's state or
    // a checkpoint (`hits`, `hit_tokens` positions they did not read again). ssd: --disk-cache's store, off (null
    // `ssd`) when the option is 0 or the model has none; its counters `hits`: requests that resumed from a stored
    // state.
    struct Ram {
      size_t entries = 0;
      uint64_t bytes = 0, hits = 0, hit_tokens = 0;
    } ram;
    struct Ssd {
      bool on = false;
      size_t entries = 0;
      uint64_t bytes = 0, limit = 0, read_bytes = 0, written_bytes = 0, hits = 0, hit_tokens = 0;
    } ssd;
  };
  View view() const;
  // Summary of the SSD prefix cache for `kapitsa serve`'s startup card (never blocks the accept path).
  struct DiskStartup {
    bool supported = false, enabled = false, ready = false, opening = false;
    std::string note;
    size_t entries = 0;
    uint64_t bytes = 0, limit = 0;
  };
  DiskStartup disk_startup() const;
  // Splash mode (EngineOptions::splash_model): generation runs in the Splash child; chat() refuses (it is the native
  // path), and the caller picks chat_splash(), which has chat()'s signature and results.
  bool splash_mode() const { return splash_ != nullptr; }
  ChatResult chat_splash(const ChatRequest& r, const std::function<bool(const ChatDelta&)>& on_delta,
                         const std::function<void(const ChatResult&)>& on_prompt = nullptr,
                         const std::function<bool()>& cancelled = nullptr,
                         const std::function<bool(const ChatResult&)>& on_accepted = nullptr);
  // Positions one conversation can hold in memory (the context, or less when the memory budget ends first)
  int context_fit() const { return context_fit_; }
  // The model reads routed experts from the SSD as it runs (a Qwen3.8-Flash-Next Q2_0 pack whose store holds only part
  // of them): it does not run whole in memory, as `kapitsa serve` tells the other Macs (src/cluster/)
  bool streams_experts() const;
  // The model's states can be kept on the SSD (--disk-cache): it has a disk_format() (src/engine/engine_disk.cpp)
  bool disk_cache_supported() const;
  // Why the Macs that hold the rest of a split model no longer answer ("" while they do, and for a model on one Mac)
  std::string lost() const;
  // The sampling settings a request gets when it names none: the model's (Nemotron-H: generation_config.json),
  // else Qwen's recommended 0.6 / 0.95 / 20.
  ChatRequest request_defaults() const { return defaults_; }
  // Renders the prompt for a request (for debugging / token counting). With an image encoder, image parts render as
  // the model's image placeholder (one token per image: chat() expands it to the image's rows); without one, image and
  // video parts become a short note. A system message after the first message becomes a system turn in place (the
  // Qwen3.5+ templates accept one only at the start).
  std::string render(const ChatRequest& r, bool add_generation_prompt = true) const;
  // The prompt's length in tokens, as chat() would prefill it (images: their rows; they are fetched and decoded for
  // their size, and a bad one throws vision::Error). Does not wait for a running request.
  int count_tokens(const ChatRequest& r) const;
  // Runs one request. `on_delta` returns false to cancel. Requests in flight at once each take a slot of their own and
  // take turns on the GPU between prefill chunks and decode cycles (one request alone runs as if it were the only
  // one); with every slot busy a request waits for one, first come first served. `on_prompt`, if given, is called once
  // the prompt is tokenized and matched against the slot's cache, before the prefill, with prompt_tokens and
  // cached_tokens set (not when the request fails before that). `cancelled`, if given, is polled while the request
  // waits for a slot or for memory (a client gone before its first token). `on_accepted`, if given, is called earlier,
  // once the prompt is rendered, tokenized and within the context (prompt_tokens set), before the request waits for the
  // GPU or a slot; returning false gives the request up ("cancelled").
  ChatResult chat(const ChatRequest& r, const std::function<bool(const ChatDelta&)>& on_delta,
                  const std::function<void(const ChatResult&)>& on_prompt = nullptr,
                  const std::function<bool()>& cancelled = nullptr,
                  const std::function<bool(const ChatResult&)>& on_accepted = nullptr);
  // Why a history prefill was told to stop before it ran, so that the log says which: the model was replaced (the
  // slot's state is another model's), or a newer request of the conversation superseded this reply's history (a
  // request that sends this conversation's messages back, or one of a stream of one-off requests over the pending cap),
  // which is the common case and not a model swap. Neither writes.
  enum class PrefillStop { kNone, kModelChanged, kSuperseded };
  // History prefill (NI_HISTORY_PREFILL): after a reply, prefills the conversation as the next request
  // will render it (the template drops this turn's think block, so the generated tokens in the live
  // state do not match it) from the turn-boundary checkpoint, so that a follow-up prefills only its
  // own new messages. Call it from its own thread once the reply has been sent: it first waits until
  // the server has been idle for NI_HISTORY_IDLE_MS (default 250 ms), waiting up to NI_HISTORY_WAIT_MS (default
  // 5000; 0: no waiting, give up if any request arrived meanwhile) for such a moment, and gives up once another
  // request used its slot. `cancelled`, if given, is polled while it waits. Only replies that end with "stop" (a user query follows; after tool calls the
  // template keeps the think block and the live state already matches the next request).
  // With DFlash2 the prefilled rows also enter the slot's drafter context ring, as prompt rows do.
  void prefill_history(const ChatRequest& r, const ChatResult& res, const std::function<PrefillStop()>& cancelled = nullptr);
  // The reasoning of a turn this engine wrote, put back into the same turn when a client sends it without (reasoning_memory.h)
  void remember_reasoning(const ChatRequest& r, const ChatResult& res);
  int restore_reasoning(ChatRequest& r);
  void default_template_kwargs(ChatRequest& r) const;  // preserve_thinking, when the template has it and the request leaves it out
  // A reply the server sent (before the reply ends, and again before prefill_history: kept once): the last kAnswered
  // that ended with "stop" are the conversations draft() can read ahead in.
  void remember_reply(const ChatRequest& r, const ChatResult& res);
  // Read ahead (POST /v1/draft): while the user types the next message of a conversation, its prompt is read as far
  // as the draft goes, so that the request, once sent, prefills only what was typed since. `key`: the conversation's
  // prompt_cache_key ("" if its requests send none); `after`: the text of its last assistant reply (draft_conversation);
  // `text`: the draft so far. The prompt is draft_prompt's, read less its last token (as after prefill_history, the
  // request's own prefill reads that one). A checkpoint where the user's turn starts (the conversation as the history
  // prefill leaves it: where a request without drafts starts; with the drafter's context) is kept first, so a draft
  // edited anywhere restores it and reads what the one draft of its text would; then the live state is extended with
  // the draft, continued by a later draft or by the request whose prompt extends it (chat()). Only while the server
  // is idle; a request that arrives stops it at the next chunk boundary. The Qwen3.5 family (DFlash2, DFlash, the MTP
  // head or none); other models answer "unsupported".
  DraftResult draft(const std::string& key, const std::string& after, const std::string& text);
  // KFlash: the budgets' cost tables and calibrations (KfBudget) to their cache files now. They are saved when the
  // engine ends and every KfBudget::kSaveEvery cycles between requests; a server stopped by a signal ends no
  // destructor, so it calls this. From any thread, with requests running.
  void save_kflash();
  // SSD prefix cache: the conversations of idle slots that are not on the SSD yet, written now (the newest first, for
  // at most budget_ms), as the server stops; the cache's files are then closed. From any thread; once.
  void save_disk_cache(double budget_ms = 8000);

 private:
  // Recurrent-state snapshot at a turn boundary. `query`: the request that saved it ended with a user
  // query (not a tool response); those are kept through tool loops (see Engine::chat).
  struct TurnCheckpoint : Checkpoint {
    bool query = false;
    // The slot's prefix checkpoint (the last one of ckpts): the state at the end of the system block, saved while a
    // prompt is read through it and never overwritten by a turn boundary, so a new question that shares the system
    // prompt and tools restores it however early it diverges. It has no drafter snapshot (the ring starts empty).
    bool prefix = false;
    bool temporary = false;  // an intermediate prefill checkpoint used only in this slot
  };
  struct Slot {
    std::unique_ptr<Seq> seq;
    std::unique_ptr<DFlashSeq> dseq;  // drafter context ring (DFlash2 only)
    std::unique_ptr<LiliSeq> lseq;    // drafter context (LiLiCorr only)
    std::vector<std::unique_ptr<LiliSeq>> lckpts;   // LiLiCorr: the drafter context as it was at ckpts[i]
    std::vector<int> tokens;             // tokens whose effect is in the live state (image rows: their keys)
    std::vector<vision::ImageSpan> img_spans;  // the images among them
    std::vector<vision::Digest> img_digests;
    std::vector<TurnCheckpoint> ckpts;   // recurrent-state snapshots
    std::vector<std::unique_ptr<DFlashSeq>> dckpts;  // DFlash2: the drafter ring as it was at ckpts[i]
    uint64_t last_used = 0;
    uint64_t gen = 0;                 // requests run on this slot
    // requests of the conversation it holds. 1: its first turn so far; a short one that a request arrived beside is a
    // one-off (a title, a summary), a longer one (over 1024 tokens and 4x that prompt) is a conversation (pick_slot)
    int turns = 0;
    uint64_t done_at = 0;             // requests_ when its last request ended: one that arrived by then was sent beside it
    int loops = 0;                    // looped models: the loop count its cached state (KV) was computed with
    std::string key;                  // its last request's prompt_cache_key ("" if none; pick_slot)
    bool busy = false;                // a request runs on it (its state and KV cache are that request's)
    uint64_t arrival = 0;             // that request's number (requests_ when it arrived)
    // that request waits for memory other requests' KV caches hold: before its prefill (nothing of it on the GPU
    // yet: a request that has started may take its cache, as may an earlier one; it then reads its prompt from the
    // start), or for its KV cache to grow while decoding (its cache stays)
    enum class MemWait : uint8_t { none, before_prefill, growth } mem_wait = MemWait::none;
    bool decoding = false;            // that request is in its decode loop
    Buffer park_h;                    // MTP decoding: the hidden rows the next cycle reads, while other requests run
    // SSD prefix cache (engine_disk.cpp). fills: which computation wrote the KV rows, rows [previous end, end) by the
    // request (or history prefill) `id`, so that what the SSD has of a conversation is found again by its key;
    // version: bumped by every change of the state; disk_version: the version the SSD has (or nothing worth saving);
    // live_ok: a follow-up continues the live state as it is (after tool calls, or once the history is prefilled)
    std::vector<std::pair<int32_t, uint64_t>> fills;
    uint64_t version = 0, disk_version = 0;
    bool live_ok = false;
    uint64_t disk_read_bytes = 0;
  };
  // A free slot for a request (nullptr: every slot is busy). `arrival`: the request's number (requests_ when it
  // arrived); mm: the prompt's images (null for text), when `prompt` holds its prefix-reuse keys; key: its
  // prompt_cache_key ("" if none); by_key: set when a new conversation took the slot because it held that key
  // (pick_new_conversation_slot)
  Slot* pick_slot(const std::vector<int>& prompt, uint64_t arrival, const vision::Prompt* mm = nullptr, int loops = 0,
                  const std::string& key = "", bool* by_key = nullptr);
  // Rows of `keys` (a prompt's prefix-reuse keys; mm: its images, null for text) that slot's tokens share as a
  // reusable prefix: the common prefix, cut before any image that is not the same image in both
  static size_t common_rows(const Slot& slot, const std::vector<int>& keys, const vision::Prompt* mm);
  // Frees memory until `bytes` more fit the budget: idle slots' KV caches (least recently used first), then the
  // Neural Engine split. False if that is not enough.
  bool make_room(Slot& keep, size_t bytes);
  // Grows slot's KV cache to `need` positions; when the memory budget is short, frees the caches of idle
  // slots (least recently used first: their conversations are prefilled again when they come back), then those of
  // requests waiting for memory before their prefill (the newest first): every such request's when `started` (this
  // slot's request is decoding: an answer in progress comes first, as when requests ran one at a time and the
  // others waited without a slot), later ones' otherwise. Nothing using those slots may be in flight. False if even
  // that leaves too little memory.
  bool reserve_kv(Slot& slot, int need, bool started);
  // reserve_kv, and while that fails, waits (without the turn) for memory that other requests in flight hold: a
  // request that has started (`started`; the caller has parked its work: nothing of its own in flight, nothing it
  // still needs in the model's shared buffers) while another one runs; one before its prefill also while a started or
  // an earlier request waits for memory. False when it cannot fit (for one before its prefill: not even alone, as the
  // others are later requests whose caches it took), or cancelled.
  bool reserve_kv_wait(Slot& slot, int need, const std::function<bool()>& cancelled, bool started);
  // Time to give the GPU turn away: another request waits for it and (`quantum`) this one has held it for NI_TURN_MS
  // (default 30: two of the 35B's ~19 ms decode cycles, one of the 27B's or Bolt's; each turn given away costs ~0.6 ms
  // of an idle GPU). NI_PARK_TEST=1: at every step, even alone (the parked path's exactness check).
  bool contended(bool quantum = true) const;
  // Gives the GPU turn to the requests waiting for it and waits for it again. The caller has drained its own GPU work
  // and keeps nothing it needs in the model's shared buffers (its state is in its slot).
  void yield_turn(ChatResult& res);
  // gives up a slot's conversation and its KV cache: the recurrent state back to zero (a later prompt on the slot
  // starts at position 0 from the live state), no tokens, no checkpoints
  void drop_slot(Slot& slot);

  // ---- SSD prefix cache (engine_disk.cpp) ----
  struct Disk;      // the store, its writer thread and what it was handed
  struct DiskPlan;  // what saving one slot writes
  struct DiskFree {
    void operator()(Disk* d) const;
  };
  std::unique_ptr<Disk, DiskFree> disk_;  // null: off (or the model's states are not cached on the SSD)
  void disk_start();
  // The rows [0, start) of slot's state a request reuses from the slot itself (live state or checkpoint), as chat()
  // decides it below the lookup
  static int reuse_start(const Slot& slot, size_t common, int n);
  // A request is about to replace the slot's state from row `start` (another conversation, or memory for another):
  // what it would lose and the SSD lacks is copied now and written in the background. wait_write: the caller replaces
  // the slot next and must know whether it landed (a history prefill taking it): the copy is written before returning,
  // with the GPU turn given up, and the slot is marked saved only if it did. replaced: a new conversation under the
  // slot's prompt_cache_key replaces it (disk_replaced): its entry is written as one that goes first
  void disk_leaving(Slot& slot, int start, bool wait_write = false, bool replaced = false);
  // A new conversation took slot for the prompt_cache_key it holds (pick_slot's by_key) and resumes nothing from the
  // SSD: the SSD's entries of that key go first when room is needed (pcache::Store::demote)
  void disk_replaced(const Slot& slot);
  // After disk_leaving(slot, 0): false when the slot holds a conversation worth saving that the SSD does not have
  bool disk_safe_to_replace(const Slot& slot);
  // The deepest stored state matching keys[0, pos), pos < n, deeper than `ram` (null hit: none); tag: what else the
  // state must match (Dory: the request's loop count); mm: the prompt's images (null for text), the same as stored
  pcache::Hit disk_lookup(const std::vector<int>& keys, int n, int ram, uint32_t tag, const vision::Prompt* mm);
  void disk_note_prefill(int rows, double ms);  // the prefill speed a request's wait for an SSD copy is weighed against
  // Reads a stored state into slot (KV rows, recurrent state, drafter ring) and makes it the slot's live state; false
  // (the slot then holds nothing) when it cannot. With the GPU turn held (given up while reading).
  bool disk_restore(Slot& slot, const pcache::Hit& hit);
  // rows [start, end) of slot were computed now (by a request or a history prefill, which is done)
  void disk_filled(Slot& slot, int start, int end);
  std::unique_ptr<DiskPlan> disk_plan(const Slot& slot) const;
  // Writes slot i's state if it changed since it was last saved. held: the caller holds the GPU turn throughout;
  // otherwise each chunk is copied under a turn taken while the engine is idle, and the save stops when a request
  // arrives (what it wrote stays for the next save to reuse). False: given up, or nothing could be written, in which case
  // the slot keeps its unsaved version (#467) and the write-behind waits NI_DISK_CACHE_RETRY_MS before the next try
  bool disk_save_slot(int i, bool held);
  // A copy of slot i's version written by the disk thread: marks the slot saved if it still holds that version (the copy
  // is on the SSD either way; this only lets a history prefill take the slot, #467)
  void disk_confirm(int i, uint64_t version);
  void disk_loop();

  // ---- batched decode: the decode cycles of several requests in one forward pass ----
  // A decoding request (DFlash2 or LiLiCorr) joins the batch at a cycle boundary, parked, when another request decodes
  // and batch_rows() says a pass over their rows pays; one member's thread (the runner, holding the GPU turn) runs the
  // batch's cycles for all of them: each member's staged ring rows committed, its drafting pass (rows > 1), then one
  // verify pass of every member's rows (Qwen35 / NemotronH::encode_verify_multi), the acceptance (greedy and LiLiCorr
  // members keep a draft row while it equals the target's sample at the row before it; sampled DFlash2 members use the
  // single-stream cycle's exact speculative acceptance) and each member's tokens through its own handle(). A
  // member that stops leaves (its thread runs its request's end); when one member is left it goes back to its own loop
  // (returned). With a single request decoding none of this runs: its path is the single-stream one.
  struct BatchJob {
    Slot* slot = nullptr;
    SamplingParams sp;
    int P = 0;  // anchor: tokens[P] is the next row to feed (the rows before it are in the state or pending)
    const std::function<bool(int)>* handle = nullptr;    // the request's handle(): false once it stops
    const std::function<void(int)>* cycle_done = nullptr;
    // NI_TRACE_TOKENS: the logit rows of the tokens a cycle wrote (rows, count, the tokens); null when off
    const std::function<void(const float*, int, const int*)>* trace = nullptr;
    enum class State : uint8_t { active, done, returned } state = State::active;
    bool runner = false;
    bool stopped = false;  // its handle() said stop in the last cycle (it leaves as done)
    int cycles = 0, tokens = 0;
    // structured output: the request's grammar and its state there (its chat()'s, advanced by its handle()); while
    // *g_on its rows sample under masks the runner computes (null: no grammar)
    const GrammarMatcher* gm = nullptr;
    GrammarState* gst = nullptr;
    const bool* g_on = nullptr;
    // thinking budget: the request's control (its chat()'s, advanced by its handle()); near the cap its rows sample
    // under the masks it fills (null: no budget; ThinkControl::kBatchNear)
    const ThinkControl* tc = nullptr;
    bool masked() const { return (gm && *g_on) || (tc && tc->near(ThinkControl::kBatchNear)); }
  };
  // Structured output: a verify's masks, Seq::mask rows 0 .. rows - 1, from the grammar's state after the anchor
  // tokens[P]: row r's is the state after row r's path (parent[r]: a tree's, null: a chain's, r - 1; rows from `live` on
  // are never accepted). A row whose path the grammar does not allow is never accepted either (its parent's masked
  // sample is not its token): any mask.
  static void verify_masks(const GrammarMatcher& gm, const GrammarState& at, Seq& s, int P, int rows, const int* parent,
                           int live);
  // A batch member's masks for rows P .. P + rows - 1 of a chain: its grammar's while the grammar applies, else its
  // thinking budget's (the two never mask the same row: the grammar starts after </think>); every token otherwise
  static void member_masks(const BatchJob& j, int P, int rows);
  // rows per member in a batch of n members (sum <= 8): 1 = plain rows, 1 + k = the anchor and k drafted tokens; 0:
  // n requests take turns instead (one pass over their rows does not pay, or the drafter is not one batch_rows batches by default);
  // kBatchBudget: KFlash's batch budget (KfBatch, DFlash2) chooses each member's rows every cycle from the members'
  // drafts. NI_BATCH=0 turns batching off, NI_BATCH=1 on with every drafter; NI_BATCH_ROWS="n:rows,..." overrides
  // the table and the budget; NI_BATCH_KF=0 keeps the table where the budget would choose.
  static constexpr int kBatchBudget = 9;
  int batch_rows(int n) const;
  // at a decode cycle boundary: join the batch (one is running, or another request decodes and batching pays)
  bool batch_wanted() const;
  // the caller holds the turn and has parked (nothing in flight, its drafter's ring holds the rows before job.P); returns
  // with the turn once the job is done (true: the request stopped) or returned (false: back to its own loop at job.P)
  bool join_batch(BatchJob& job);
  void run_batch(BatchJob& me);
  // one cycle of every member: rows per member, or kBatchBudget (each member drafts its chain, the budget then gives the
  // members their rows: the verify is encoded once the drafting passes are done)
  void batch_cycle(int rows);
  // plain rows, pipelined: up to 8 passes, each encoded and committed before the host reads the one before it
  void batch_plain_run();
  void batch_stats();
  // j leaves the batch: its staged rows into its drafter's ring, its state, its thread woken
  void batch_leave(BatchJob& j, BatchJob::State st);
  void wait_split(Encoder& e);

  EngineOptions opts_;
  void init_splash();  // the constructor in Splash mode (src/engine/engine_splash.cpp)
  std::unique_ptr<splash::Runtime> splash_;
  int splash_slots_ = 0;
  std::unique_ptr<Model> model_;
  Qwen35* q35_ = nullptr;    // model_ when it is a Qwen3.5-family model (MTP, DFlash2, Neural Engine split; Qwen4Exp too)
  NemotronH* nh_ = nullptr;  // model_ when it is a Nemotron-H model
  Dory* dory_ = nullptr;     // model_ when it is a Dory model
  Flint* flint_ = nullptr;   // model_ when it is a Flint model
  Hy4Flash* hy4_ = nullptr;  // model_ when it is Hy4-flash
  Clover* clover_ = nullptr;  // model_ when it is Clover (block diffusion; q35_ too)
  Inkling2* ink2_ = nullptr;  // model_ when it is Inkling-2-Mini (inkling2_loop)
  int flint_ngram_ = 0;      // Flint: prompt-lookup drafts per cycle (0: plain decoding)
  // Flint: self-drafts per cycle at long contexts (Flint::encode_draft; 0: none), their full-attention layers' window,
  // and the shortest prompt that takes them
  int flint_self_ = 0, flint_self_win_ = 4096, flint_self_min_ = 180000;
  int dory_spec_ = 0;        // Dory speculative decoding (per-loop KV): drafts per cycle (0: plain decoding)
  bool dory_spec_auto_ = false;  // drafts per cycle by the request's loops (no --spec)
  std::unique_ptr<Checkpoint> ane_ck_;  // NI_ANE: recurrent state before a split chunk (rerun on failure)
  std::unique_ptr<DFlash2> dfl_;
  std::string dfl_dir_;              // its folder
  std::unique_ptr<NhDrafter> lili_;  // Nemotron-H: the block drafter (LiLiCorr, DSpark)
  // KFlash on the Nemotron-H block drafters (on dense targets; MoE targets keep the chain unless NI_KFLASH=1; src/model/kflash_budget.h): best-first trees of the drafter's
  // lattice under a measured budget instead of its walk's chain
  std::unique_ptr<KfBudget> kf_budget_;
  Buffer kf_params_;  // KfParams the budget writes for the GPU tree builder
  std::unique_ptr<vision::Vision> vision_;  // the image encoder, for models that take images
  std::vector<int> img_pre_, img_post_;     // the tokens its processor puts around an image's rows (Nemotron: <img>)
  // `ids` with each image placeholder expanded to its image's rows (vision::expand with the encoder's marks)
  vision::Prompt expand_images(const std::vector<int>& ids, const std::vector<vision::Prepared>& images,
                               int* index = nullptr) const;
  Tokenizer tok_;
  std::unique_ptr<minja::chat_template> tmpl_;
  std::vector<Slot> slots_;
  TurnLock turn_;            // the GPU turn: engine state and the model are used by its holder only
  std::atomic<bool> failed_{false};  // failure is cross-thread; model/batch cleanup still requires the turn
  void check_healthy() const;
  void fail_generation() noexcept;
  void abandon_batch();
  int active_ = 0;           // requests holding a slot (under the turn)
  int decoding_ = 0;         // of those, requests in their decode loop (under the turn)
  std::vector<BatchJob*> batch_;  // the batch's members (under the turn)
  bool batch_runner_ = false;     // a member's thread runs the batch
  bool batch_measured_ = false;   // batched decode is on by default with this model's drafter (batch_rows' default)
  double batch_backoff_ = 0;      // now_ms() before which no batch forms (the last one's members did not all come)
  // batch statistics since the last log line: cycles, rows, wall and GPU ms of the cycles, the GPU's idle time between
  // the drafting passes and the verify (cycles with drafting passes)
  long bstat_cycles_ = 0, bstat_rows_ = 0, bstat_drafted_ = 0;
  double bstat_wall_ = 0, bstat_gpu_ = 0, bstat_gap_ = 0;
  std::mutex bmu_;                // a waiting member's job state / runner flag
  std::condition_variable bcv_;
  std::deque<uint64_t> slot_queue_;  // requests waiting for a free slot, first come first served (under the turn)
  // remember_reply: the recent replies that ended with "stop" (newest last), for draft()
  using Answered = AnsweredReply;
  static constexpr size_t kAnswered = 32;
  std::deque<std::shared_ptr<const Answered>> answered_;
  std::mutex answered_mu_;
  uint64_t clock_ = 0;
  std::atomic<uint64_t> requests_{0};  // requests started (prefill_history waits for an idle server)
  ReasoningMemory reasoning_;  // remember_reasoning / restore_reasoning
  bool preserve_thinking_default_ = false;  // the template has a preserve_thinking switch: on unless the request says
  bool reasoning_effort_template_ = false;  // chat_template has reasoning_effort parameter (e.g. Qwen3.8 default xhigh)
  bool xhigh_high_effort_ = false;          // its efforts are xhigh, high, low and off (Qwen 4): xhigh_high_effort
  int think_open_ = -1, think_close_ = -1, tc_open_ = -1, tc_close_ = -1;
  // per token id, 1 when its text is whitespace only: a thinking budget waits through these for a generated <think>
  std::vector<uint8_t> think_space_;
  TextTags text_tags_;        // the tags written as text (no such tokens; Nemotron Nano 9B v2)
  bool think_flags_ = false;  // the template switches thinking by "/think" / "/no_think" in a message (Nano 9B v2)
  bool think_ws_ = true;      // the whitespace before </think> stays in the reasoning (Nemotron-H, Dory)
  int nh_ngram_ = 0;          // a dense Nemotron-H model without a block drafter: prompt-lookup drafts per cycle
  // KFlash's budget of the prompt-lookup sources (nh_ngram_, flint_ngram_), when NI_KFLASH_BUDGET=1: a request's KfLookup
  // is built from these (max drafts, and the cost of an extra row in decode steps); 0 rows: no budget
  int kf_lookup_k_ = 0;
  double kf_row_cost_ = 0;
  // the proposal source KFlash wraps ("none": plain decoding; "" when the wrapper is off)
  std::string kflash_source() const;
  std::vector<int> stop_ids_;  // the config's eos ids plus the tokenizer's eos token (chat turn end)
  bool spec_ = false;
  size_t budget_ = 0;    // GPU memory budget (bytes)
  // LoadPlan::prefill_narrow: Flash-Next Q2_0's 4096-row chunks only for a prefill that fills two of them. 32K gains
  // (fewer expert reads); a 4K prompt measured no gain, so it keeps the chunk it ran before (0: always the model's)
  int narrow_chunk_ = 0;
  int prefill_chunk_for(int64_t rows) const {
    const int C = model_->prefill_chunk();
    return narrow_chunk_ > 0 && narrow_chunk_ < C && rows < 2 * int64_t(C) ? narrow_chunk_ : C;
  }
  int context_fit_ = 0;  // see context_fit()
  bool trimmed_turn_cache_ = false;  // plain Qwen35 recurrent state can resume from a completed chunk
  bool prefix_copy_ = true;   // a slot without the prefix checkpoint copies another's (NI_PREFIX_COPY=0: reads it)
  bool prefix_ckpt_ = false;  // slots keep a prefix checkpoint (TurnCheckpoint::prefix)
  size_t fixed_bytes_ = 0;  // allocated at start (model, buffers, slots' state): context_fit_'s base
  size_t weights_bytes_ = 0;  // allocated before the slots (model, drafter, buffers): view()
  size_t ckpt_bytes_ = 0;     // one slot's recurrent-state checkpoints' buffers: view()
  // requests that continued from the slot's own state or a checkpoint / resumed from a stored SSD state, and the
  // positions they did not read again: view()
  std::atomic<uint64_t> ram_hits_{0}, ram_hit_tokens_{0}, ssd_hits_{0}, ssd_hit_tokens_{0};
  void disk_view(View& v) const;  // engine_disk.cpp: View::ssd
  std::unique_ptr<std::atomic<int>[]> slot_pos_;  // each slot's tokens.size() as its last request left it: view()
  std::unique_ptr<std::atomic<int>[]> slot_cap_;  // each slot's KV capacity (Seq::cap) as its last reserve or drop left it
  // Records `s`'s Seq::cap for view(), from the thread that just changed it
  void note_kv(const Slot& s) { slot_cap_[&s - slots_.data()].store(s.seq->cap, std::memory_order_relaxed); }
  long spec_cycles_ = 0, spec_accepted_ = 0;
  // Written only in the constructor (and init_splash, which it calls): request_defaults() copies it from any thread, and
  // sdk/c/kapitsa.h promises concurrent kapitsa_request_create on that basis. Keep it that way, or add a lock.
  ChatRequest defaults_;
  // Structured output: the vocabulary as grammars read it (built by the first request with a grammar, before its GPU
  // turn), and the event a pass's sampler waits on until the host has written the pass's masks (one value per pass,
  // in the order the passes run; under the turn)
  std::shared_ptr<const TokenTable> token_table();
  std::shared_ptr<const TokenTable> table_;
  std::mutex table_mu_;
  void* mask_event_ = nullptr;
  uint64_t mask_value_ = 0;

 public:
  // Looped models: the loop count a request runs (its "loops", else its effort or thinking budget mapped, else the
  // server's default); 0 for other models
  int request_loops(const ChatRequest& r) const;
  // Resolved thinking level / effort ("low", "medium", "high", "xhigh", "on", "off", "budget N")
  static std::string thinking_level(const ChatRequest& r, bool think, bool reasoning_effort_template = false,
                                    bool has_thinking = true);
  std::string request_thinking_level(const ChatRequest& r, bool think) const;
  // The SSD store's per-slot refused-version bookkeeping, built with the slot count exactly as disk_start builds it:
  // refuse() must be read back by refused(), and a slot outside the store must read 0. A store is not built without a
  // model, so its wiring is checked here (api_test, no model loaded) rather than through the helpers alone (#467).
  static bool disk_wait_selftest(size_t slots);
  // One piece read by disk_restore(): its kind, content key, exact expected header metadata, payload size, and sink.
  struct DiskRestorePiece {
    pcache::Kind kind = pcache::kKv;
    pcache::Key key;
    std::string meta;
    uint64_t bytes = 0;
    std::function<void(uint64_t off, const uint8_t* src, size_t n)> in;
  };
  // Reads all pieces in parallel, writing the exact sum of bytes read by this restore into *read_bytes (0 on failure).
  static bool disk_read_pieces(pcache::Store& store, const std::vector<DiskRestorePiece>& pieces, uint64_t* read_bytes,
                               const std::function<void(size_t)>& after_piece = nullptr);
  // Holds a fake cache opener pending and verifies disk_startup reads `opening` without waiting before `on_ready`.
  static DiskStartup disk_startup_selftest(uint64_t quota, const std::function<void()>& fake_open,
                                           const std::function<void(const DiskStartup&)>& on_ready);
};

} // namespace ni
