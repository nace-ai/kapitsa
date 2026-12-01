#include "api/chat_completions.h"
#include "engine/tool_args.h"

#include <cmath>
#include <limits>

namespace ni::api {

namespace {

ojson normalize_chat_messages(const ojson& in) {
  ojson out = ojson::array();
  for (auto m : in) {
    if (!m.is_object())
      throw ApiError(400, "invalid_request_error", "messages: each message must be an object", "", "messages");
    if (m.contains("role") && m["role"].is_string() && m["role"] == "developer") m["role"] = "system";
    if (m.contains("tool_calls") && m["tool_calls"].is_array()) {
      for (auto& tc : m["tool_calls"]) {
        if (tc.is_object() && tc.contains("function") && tc["function"].is_object() &&
            tc["function"].contains("arguments") && tc["function"]["arguments"].is_string()) {
          const std::string text = tc["function"]["arguments"].get<std::string>();
          try {
            tc["function"]["arguments"] = ojson::parse(text);
            tool_args::note_raw(tc["function"], text);  // each value's spelling, for the template to write as it was generated
          } catch (...) {
          }
        }
      }
    }
    if (m.contains("content") && m["content"].is_null()) m["content"] = "";
    out.push_back(std::move(m));
  }
  return out;
}

}  // namespace

ojson chat_usage(const ChatResult& res) {
  ojson u{{"prompt_tokens", res.prompt_tokens},
          {"completion_tokens", res.completion_tokens},
          {"total_tokens", res.prompt_tokens + res.completion_tokens},
          {"prompt_tokens_details", {{"cached_tokens", res.cached_tokens}}}};
  if (res.reasoning_tokens > 0)
    u["completion_tokens_details"] = {{"reasoning_tokens", res.reasoning_tokens}};
  // looped models: the loop count the request ran; a thinking budget: its cap and whether the close was forced
  if (ojson k = kapitsa_usage(res); !k.is_null()) u["kapitsa"] = k;
  // the time the engine took to read the uncached part of the prompt (a client's prefill tok/s is
  // (prompt_tokens - cached_tokens) / prefill_ms; its own time to first token also holds the network and the queue).
  // Left out when the prompt had images (encoded before the clock starts) or the request gave up its turn to another
  // one while prefilling: the time is then not the time to read those tokens
  if (res.prefill_exact && res.prefill_ms > 0 && res.finish_reason != "cancelled" && res.finish_reason != "error")
    u["kapitsa"]["prefill_ms"] = std::round(res.prefill_ms * 10) / 10;
  // KFlash around the decode: the proposal source and the cycles the request ran
  if (!res.kflash_source.empty() && res.kflash_cycles > 0)
    u["kapitsa"]["kflash"] = {{"source", res.kflash_source}, {"cycles", res.kflash_cycles}};
  return u;
}

ojson chat_tool_calls(const std::vector<ToolCall>& tcs, size_t index0, bool with_index) {
  ojson a = ojson::array();
  for (size_t i = 0; i < tcs.size(); ++i) {
    ojson t{{"id", tcs[i].id}, {"type", "function"}, {"function", {{"name", tcs[i].name}, {"arguments", tcs[i].arguments}}}};
    if (with_index) t["index"] = index0 + i;
    a.push_back(t);
  }
  return a;
}

ojson chat_error(const std::string& message, const std::string& type, const std::string& code, const std::string& param) {
  return {{"error",
           {{"message", message}, {"type", type}, {"param", param.empty() ? ojson() : ojson(param)},
            {"code", code.empty() ? ojson() : ojson(code)}}}};
}

std::pair<int, ojson> chat_failure(const ChatResult& res) {
  if (res.busy) return {503, chat_error(res.error, "server_error")};
  if (res.engine_down) return {503, chat_error(res.error, "server_error", "engine_unavailable")};
  if (res.prompt_limit > 0)
    return {400, chat_error("This model's maximum context length is " + std::to_string(res.prompt_limit) +
                                (res.memory_limit ? " tokens for this conversation now, as much KV cache as this Mac's "
                                                    "memory budget holds (the context window itself is larger)"
                                                  : " tokens") +
                                ". However, your messages resulted in " + std::to_string(res.prompt_tokens) +
                                " tokens. Please reduce the length of the messages.",
                            "invalid_request_error", "context_length_exceeded", "messages")};
  return {400, chat_error(res.error.empty() ? "the request failed" : res.error)};
}

int chat_max_tokens(const ojson& body) {
  for (const char* k : {"max_completion_tokens", "max_tokens"}) {
    if (!body.contains(k) || body[k].is_null()) continue;
    const auto& value = body[k];
    const bool valid = value.is_number_unsigned()
        ? value.get<uint64_t>() >= 1 && value.get<uint64_t>() <= uint64_t(std::numeric_limits<int>::max())
        : value.is_number_integer() && value.get<int64_t>() >= 1 &&
              value.get<int64_t>() <= std::numeric_limits<int>::max();
    if (!valid)
      throw ApiError(400, "invalid_request_error",
                     std::string(k) + " must be an integer between 1 and " + std::to_string(std::numeric_limits<int>::max()),
                     "", k);
    return value.get<int>();
  }
  return 16384;
}

void chat_tools(const ojson& body, ChatRequest& r) {
  if (body.contains("tools") && body["tools"].is_array()) {
    r.tools = r.deferred_tools = ojson::array();
    for (ojson t : body["tools"]) (take_deferred(t) ? r.deferred_tools : r.tools).push_back(std::move(t));
  }
  if (body.contains("tool_choice") && body["tool_choice"].is_string() && body["tool_choice"] == "none")
    r.tools = r.deferred_tools = ojson::array();
}

std::shared_ptr<const Grammar> chat_grammar(const ojson& body, const ojson& tools) {
  auto bad = [](const std::string& m, const std::string& param) {
    throw ApiError(400, "invalid_request_error", m, "", param);
  };
  auto str = [](const ojson& j, const char* k) {
    return j.is_object() && j.contains(k) && j[k].is_string() ? j[k].get<std::string>() : std::string();
  };
  OutputSpec spec;
  if (body.contains("response_format") && !body["response_format"].is_null()) {
    const ojson& rf = body["response_format"];
    if (!rf.is_object()) bad("response_format must be an object", "response_format");
    const std::string type = str(rf, "type");
    if (type == "json_object") {
      spec.format = OutputSpec::Format::kJsonObject;
    } else if (type == "json_schema") {
      if (!rf.contains("json_schema") || !rf["json_schema"].is_object())
        bad("response_format.json_schema must be an object with the schema", "response_format.json_schema");
      schema_format(rf["json_schema"], spec, "response_format.json_schema");
    } else if (type != "text") {
      bad("response_format.type must be \"text\", \"json_object\" or \"json_schema\"", "response_format.type");
    }
  }
  if (body.contains("tool_choice") && !body["tool_choice"].is_null()) {
    const ojson& tc = body["tool_choice"];
    if (tc.is_string()) {
      const std::string v = tc.get<std::string>();
      if (v == "required") spec.tools = OutputSpec::Tools::kRequired;
      else if (v != "auto" && v != "none") bad("tool_choice must be \"none\", \"auto\", \"required\" or a function", "tool_choice");
    } else if (tc.is_object() && str(tc, "type") == "function" && tc.contains("function") &&
               !str(tc["function"], "name").empty()) {
      spec.tools = OutputSpec::Tools::kNamed;
      spec.tool = str(tc["function"], "name");
    } else {
      bad("tool_choice must be \"none\", \"auto\", \"required\" or {\"type\": \"function\", \"function\": {\"name\": ...}}",
          "tool_choice");
    }
  }
  if (body.contains("parallel_tool_calls") && body["parallel_tool_calls"].is_boolean())
    spec.parallel = body["parallel_tool_calls"].get<bool>();
  if (tools.is_array())
    for (const ojson& t : tools) {
      const ojson& f = t.is_object() && t.contains("function") ? t["function"] : t;
      if (f.is_object() && f.contains("strict") && f["strict"].is_boolean() && f["strict"].get<bool>() &&
          !str(f, "name").empty())
        spec.strict_tools.push_back(str(f, "name"));
    }
  return request_grammar(spec, tools);
}

ChatRequest chat_request(const ojson& b, const ChatRequest& defaults) {
  if (!b.is_object()) throw ApiError(400, "invalid_request_error", "the request body must be a JSON object");
  if (!b.contains("messages") || !b["messages"].is_array())
    throw ApiError(400, "invalid_request_error", "messages: Field required (an array of messages)", "", "messages");
  ChatRequest r = defaults;
  r.messages = normalize_chat_messages(b["messages"]);
  chat_tools(b, r);  // (the ones marked "defer_loading" in deferred_tools)
  r.max_tokens = chat_max_tokens(b);
  if (b.contains("temperature") && b["temperature"].is_number()) r.temperature = b["temperature"];
  if (b.contains("top_p") && b["top_p"].is_number()) r.top_p = b["top_p"];
  if (b.contains("top_k") && b["top_k"].is_number()) r.top_k = clamp_top_k(b["top_k"]);
  for (auto [name, field] : {std::pair<const char*, float*>{"presence_penalty", &r.presence_penalty},
                             {"frequency_penalty", &r.frequency_penalty},
                             {"repetition_penalty", &r.repetition_penalty},
                             {"min_p", &r.min_p}})
    if (b.contains(name) && b[name].is_number()) *field = b[name];
  if (b.contains("ignore_eos") && b["ignore_eos"].is_boolean()) r.ignore_eos = b["ignore_eos"];
  if (b.contains("cache_salt") && b["cache_salt"].is_string()) r.cache_salt = b["cache_salt"];
  if (b.contains("prompt_cache_key") && b["prompt_cache_key"].is_string()) r.cache_key = b["prompt_cache_key"];
  if (b.contains("seed") && b["seed"].is_number()) r.seed = extract_seed_u32(b["seed"]);
  // the Splash backend's seed, as Splash's frontend.py:1153-1162 reads it: absent, null or -1 random, another integer
  // in [-2^63, 2^64) its 64 bits, anything else refused. JSON integers outside that range parse here as floats, as do
  // 5.0 and 1e3.
  if (b.contains("seed") && !b["seed"].is_null()) {
    const ojson& s = b["seed"];
    if (s.is_number_unsigned()) r.splash_seed = s.get<uint64_t>();
    else if (s.is_number_integer() && s.get<int64_t>() != -1) r.splash_seed = uint64_t(s.get<int64_t>());
    else if (!s.is_number_integer()) r.splash_seed_invalid = true;
  }
  if (b.contains("stop")) {
    if (b["stop"].is_string()) {
      const std::string s = b["stop"].get<std::string>();
      if (!s.empty()) r.stop.push_back(s);
    } else if (b["stop"].is_array()) {
      for (const auto& s : b["stop"])
        if (s.is_string() && !s.get<std::string>().empty()) r.stop.push_back(s.get<std::string>());
    }
  }
  if (b.contains("chat_template_kwargs") && b["chat_template_kwargs"].is_object())
    r.template_kwargs = b["chat_template_kwargs"];
  if (b.contains("reasoning_effort") && b["reasoning_effort"].is_string()) {
    // none/minimal: thinking off; low/medium: the template's level; high/xhigh/max: its default (Qwen3.8's highest;
    // it raises on "high")
    const std::string e = b["reasoning_effort"];
    if (e == "none" || e == "minimal" || !r.template_kwargs.contains("reasoning_effort")) apply_effort(e, r.template_kwargs);
    r.effort = e;  // looped models: the loop count (Engine::request_loops)
  }
  r.loops = request_loops_field(b);
  request_think_field(b, r);
  // structured output: response_format, tool_choice required or named, strict tools
  r.grammar = chat_grammar(b, r.call_tools());
  return r;
}

std::string ChatCompletionsStream::chunk(const ojson& delta, const ojson& finish, const ojson* usage,
                                         const ojson* progress) const {
  ojson c{{"id", id_},
          {"object", "chat.completion.chunk"},
          {"created", created_},
          {"model", model_},
          {"choices", ojson::array({ojson{{"index", 0}, {"delta", delta}, {"finish_reason", finish}}})}};
  if (usage) c["usage"] = *usage;
  if (progress) c["prompt_progress"] = *progress;
  return "data: " + dump(c) + "\n\n";
}

std::string ChatCompletionsStream::begin(const ChatResult&) {
  return chunk(ojson{{"role", "assistant"}, {"content", ""}}, nullptr);
}

std::string ChatCompletionsStream::delta(const ChatDelta& d) {
  std::string s;
  if (!d.reasoning.empty()) s += chunk(ojson{{"reasoning_content", d.reasoning}}, nullptr);
  if (!d.content.empty()) s += chunk(ojson{{"content", d.content}}, nullptr);
  if (!d.tool_calls.empty()) {
    s += chunk(ojson{{"tool_calls", chat_tool_calls(d.tool_calls, tools_, true)}}, nullptr);
    tools_ += d.tool_calls.size();
  }
  return s;
}

std::string ChatCompletionsStream::keepalive() {
  // A chunk with an empty delta, not an SSE comment. The idle timers that drop a stream during a long prefill count
  // either the body's bytes (Node's fetch: undici's 300 s bodyTimeout, which Cline hit on local models; Bun's 300 s
  // socket timer; opencode's chunkTimeout: 300 s in 1.x, 900 s in 2.x's own OpenAI-compatible client) or its parsed
  // SSE events, which leave comments out (opencode 2's AI SDK path moves its deadline only on an event). A chunk
  // resets both kinds, a comment only the first, and parsers that read every line as "data: " JSON fail on a comment.
  // The delta carries nothing, not even empty content, so no client takes it for the start of text, wherever it lands
  // (a reply also goes quiet mid-reasoning while the parser holds back a tool call, or while it waits for memory).
  return chunk(ojson::object(), nullptr);
}

std::string ChatCompletionsStream::progress(const PromptProgress& p) {
  // llama.cpp's prompt_progress object beside the choices, on the keepalive's empty delta. llama.cpp's own chunk repeats
  // the assistant's role (null content) instead, which OpenAI's Python stream helper concatenates into the message's
  // role ("assistantassistant..."); an empty delta adds nothing, and the stream's one choice stays at [0].
  const ojson pp{{"total", p.total}, {"cache", p.cache}, {"processed", p.processed}, {"time_ms", p.time_ms}};
  return chunk(ojson::object(), nullptr, nullptr, &pp);
}

std::string ChatCompletionsStream::end(const ChatResult& res) {
  if (res.finish_reason == "error") return "data: " + dump(chat_failure(res).second) + "\n\ndata: [DONE]\n\n";
  const ojson u = chat_usage(res);
  return chunk(ojson::object(), res.finish_reason, &u) + "data: [DONE]\n\n";
}

}  // namespace ni::api
