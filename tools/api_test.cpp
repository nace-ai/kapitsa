// The Anthropic Messages and OpenAI Responses endpoints' translation (src/api/), CPU only, no model loaded:
//  - request mapping: multi-turn conversations with tools, thinking / reasoning round trips, system merging, images;
//  - the exact event sequences of streamed replies (text, reasoning + text, reasoning + 2 tool calls, a custom tool
//    call, a length cutoff, a stop sequence, errors) and the non-streamed responses; the Chat Completions stream's
//    bytes, its keepalive chunk and its prompt progress chunks;
//  - what `kapitsa claude|codex|opencode|pi` gives each client;
//  - with a model folder (its chat template and tokenizer): tool loops through the template, the generated turns parsed
//    as the engine parses them, streamed, read back as each client reads them and sent back: the next request's prompt
//    must continue the previous prompt and the generated tokens exactly (the engine then reuses its cache).
//  - with a model folder: what a draft read ahead (POST /v1/draft) reads, at every point of typing a message, is a
//    prefix of the request's prompt once the message is sent;
//   api_test [--dump DIR] [model_dir ...]   (default: the catalog's 35B and 27B folders in ~/.cache/kapitsa/models that
//   exist; --dump writes each scenario's replies for tests/sdk_check.py)
//   exit status 1 if any check fails
#include "api/anthropic.h"
#include "api/chat_completions.h"
#include "api/clients.h"
#include "api/ollama.h"
#include "api/responses.h"
#include "engine/output_parser.h"
#include "engine/stop_filter.h"
#include "engine/disk_wait.h"
#include "engine/disk_saved.h"
#include "engine/engine.h"
#include "model/qwen35.h"
#include "model/qwen4_exp.h"
#include "engine/history_gate.h"
#include "engine/think_control.h"
#include "engine/reasoning_memory.h"
#include "engine/tool_args.h"
#include "model/kflash_wrap.h"
#include "model/hy4_flash.h"
#include "model/moe_a4.h"
#include "model/inkling2.h"
#include "model/token_suppression.h"
#include "tokenizer/tokenizer.h"
#include "util/log.h"

#include <minja/chat-template.hpp>
#include <minja/minja.hpp>
#include <httplib/httplib.h>

#include <optional>

#include <stdlib.h>
#include <sys/stat.h>
#include <unistd.h>

#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <tuple>
#include <vector>

using namespace ni;
using namespace ni::api;

namespace {

int fails = 0, passes = 0;

void check(bool ok, const std::string& name, const std::string& detail = "") {
  printf("%s %s%s\n", ok ? "PASS" : "FAIL", name.c_str(), ok || detail.empty() ? "" : ("\n     " + detail).c_str());
  ok ? ++passes : ++fails;
}

ojson J(const char* s) { return ojson::parse(s); }

struct Event {
  std::string name;
  ojson data;
};

// SSE text as events (comments skipped)
std::vector<Event> parse_sse(const std::string& s) {
  std::vector<Event> out;
  size_t p = 0;
  while (p < s.size()) {
    size_t e = s.find("\n\n", p);
    if (e == std::string::npos) e = s.size();
    const std::string frame = s.substr(p, e - p);
    p = e + 2;
    Event ev;
    bool any = false;
    size_t q = 0;
    while (q < frame.size()) {
      size_t nl = frame.find('\n', q);
      if (nl == std::string::npos) nl = frame.size();
      const std::string line = frame.substr(q, nl - q);
      q = nl + 1;
      if (line.rfind("event: ", 0) == 0) ev.name = line.substr(7), any = true;
      else if (line.rfind("data: ", 0) == 0) ev.data = ojson::parse(line.substr(6)), any = true;
    }
    if (any) out.push_back(ev);
  }
  return out;
}

std::string names(const std::vector<Event>& v) {
  std::string s;
  for (auto& e : v) s += (s.empty() ? "" : " ") + e.name;
  return s;
}

ChatResult result(const std::string& finish, int prompt = 100, int cached = 60, int completion = 20) {
  ChatResult r;
  r.finish_reason = finish;
  r.prompt_tokens = prompt;
  r.cached_tokens = cached;
  r.completion_tokens = completion;
  return r;
}

ChatDelta reasoning(const std::string& s) {
  ChatDelta d;
  d.reasoning = s;
  return d;
}
ChatDelta content(const std::string& s) {
  ChatDelta d;
  d.content = s;
  return d;
}
ChatDelta call(const std::string& id, const std::string& name, const std::string& args) {
  ChatDelta d;
  d.tool_calls.push_back({id, name, args});
  return d;
}

// Runs a writer over deltas and returns its events
std::vector<Event> run(StreamWriter& w, const std::vector<ChatDelta>& ds, const ChatResult& res) {
  std::string s = w.begin(res);
  for (auto& d : ds) s += w.delta(d);
  s += w.end(res);
  return parse_sse(s);
}

void stop_filter_unit() {
  struct Case {
    std::vector<std::string> stops, chunks;
    std::string text, matched;
  };
  const std::vector<Case> cases = {
      {{"one,"}, {"one", ", two"}, "", "one,"},
      {{"hello"}, {"say h", "el", "lo there"}, "say ", "hello"},
      {{"hello"}, {"hel", "p me"}, "help me", ""},
      {{"hello"}, {"hel"}, "hel", ""},  // unmatched prefix survives EOS / max_tokens
      {{"hello"}, {"hel", "lo"}, "", "hello"},  // a match completed by the parser's final flush
      {{"world", "hello"}, {"hello world"}, "", "hello"},
      {{"ab", "a"}, {"ab"}, "", "ab"},  // list order breaks equal-position ties
      {{"aab"}, {"aa", "a", "b"}, "a", "aab"},
      {{"abc", "bcdef"}, {"x b", "c", "d", "ef tail"}, "x ", "bcdef"},
      {{"", "END"}, {"safe", " END", "ignored"}, "safe ", "END"},
      {{""}, {"unchanged", " text"}, "unchanged text", ""},
      {{}, {"unchanged", " text"}, "unchanged text", ""},
      {{"世界"}, {"Hello 世", "界!"}, "Hello ", "世界"},
      {{"👋!"}, {"Hi 👋", "?"}, "Hi 👋?", ""},
  };
  for (size_t i = 0; i < cases.size(); ++i) {
    const auto& c = cases[i];
    // The final parser flush can itself contain text or be empty.
    for (bool tail_has_text : {false, true}) {
      StopFilter f(c.stops);
      std::string out;
      for (size_t j = 0; j < c.chunks.size(); ++j) {
        std::string d = c.chunks[j];
        f.filter(d, tail_has_text && j + 1 == c.chunks.size());
        out += d;
      }
      std::string tail;
      f.filter(tail, true);
      out += tail;
      check(out == c.text && f.matched() == c.matched,
            "stop filter case " + std::to_string(i) + (tail_has_text ? " final text" : " empty final"), out);
    }
  }
  // Every partition of this stream must trim the same prefix, including a stop spanning three deltas.
  const std::string text = "x ababa!";
  const std::vector<std::string> stops = {"aba", "ba!"};
  for (size_t i = 0; i <= text.size(); ++i) {
    for (size_t j = i; j <= text.size(); ++j) {
      StopFilter f(stops);
      std::string out;
      for (std::string d : {text.substr(0, i), text.substr(i, j - i), text.substr(j)}) {
        f.filter(d);
        out += d;
      }
      std::string tail;
      f.filter(tail, true);
      check(out + tail == "x " && f.matched() == "aba", "stop filter split " + std::to_string(i) + ":" + std::to_string(j));
    }
  }
  const std::vector<std::string> stops_at_end = {"STOP"};
  StopFilter f(stops_at_end);
  std::string d = "visible S";
  f.filter(d);
  check(d == "visible ", "stop prefix is withheld before it matches");
  d = "T";
  f.filter(d);
  check(d.empty(), "stop prefix stays withheld across another delta");
  d = "OP";
  f.filter(d);
  check(d.empty() && f.matched() == "STOP", "matched prefix never reaches a delta");
}

// ---------------------------------------------------------------- request mapping

void anthropic_mapping() {
  const ojson body = J(R"({
    "model": "m", "max_tokens": 1000, "stream": true, "temperature": 0.2, "top_k": 10, "stop_sequences": ["STOP"],
    "metadata": {"user_id": "u"},
    "system": [{"type": "text", "text": "x-anthropic-billing-header: cc_version=2.1; cch=12ab;"},
               {"type": "text", "text": "You are helpful."},
               {"type": "text", "text": "\nBe brief.", "cache_control": {"type": "ephemeral"}}],
    "tools": [{"name": "Read", "description": "Read a file",
               "input_schema": {"type": "object", "properties": {"file_path": {"type": "string"}}}},
              {"type": "web_search_20250305", "name": "web_search", "max_uses": 5}],
    "thinking": {"type": "adaptive", "display": "omitted"}, "output_config": {"effort": "high"},
    "context_management": {"edits": [{"type": "clear_thinking_20251015", "keep": "all"}]},
    "messages": [
      {"role": "user", "content": [{"type": "text", "text": "<system-reminder>ctx</system-reminder>"},
                                   {"type": "text", "text": "Read /a", "cache_control": {"type": "ephemeral"}}]},
      {"role": "system", "content": [{"type": "text", "text": "SessionStart hook context"}]},
      {"role": "assistant", "content": [
        {"type": "thinking", "thinking": "", "signature": "SIG"},
        {"type": "text", "text": "Reading."},
        {"type": "tool_use", "id": "toolu_1", "name": "Read", "input": {"file_path": "/a"}}]},
      {"role": "user", "content": [
        {"type": "tool_result", "tool_use_id": "toolu_1", "content": [{"type": "text", "text": "42"}]},
        {"type": "text", "text": "<system-reminder>r</system-reminder>"}]},
      {"role": "assistant", "content": [
        {"type": "thinking", "thinking": "Done.", "signature": "a-foreign-signature"},
        {"type": "redacted_thinking", "data": "xx"},
        {"type": "text", "text": "It is 42."}]},
      {"role": "user", "content": [
        {"type": "tool_result", "tool_use_id": "toolu_2", "is_error": true, "content": "no such file"},
        {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": "AAAA"}},
        {"type": "text", "text": "What is this?"},
        {"type": "image", "source": {"type": "url", "url": "https://example.com/a.png"}},
        {"type": "document", "title": "spec", "source": {"type": "base64", "media_type": "application/pdf", "data": "JVBE"}},
        {"type": "document", "title": "notes", "source": {"type": "text", "media_type": "text/plain", "data": "plain notes"}}]}]})");
  ojson b = body;
  b["messages"][2]["content"][0]["signature"] = pack_reasoning("I should read it.");
  const MessagesRequest q = messages_request(b);
  const ojson want = J(R"([
    {"role": "system", "content": "You are helpful.\nBe brief."},
    {"role": "user", "content": "<system-reminder>ctx</system-reminder>\nRead /a"},
    {"role": "system", "content": "SessionStart hook context"},
    {"role": "assistant", "content": "Reading.", "reasoning_content": "I should read it.",
     "tool_calls": [{"id": "toolu_1", "type": "function", "function": {"name": "Read", "arguments": {"file_path": "/a"}}}]},
    {"role": "tool", "tool_call_id": "toolu_1", "content": "42"},
    {"role": "user", "content": "<system-reminder>r</system-reminder>"},
    {"role": "assistant", "content": "It is 42.", "reasoning_content": "Done."},
    {"role": "tool", "tool_call_id": "toolu_2", "content": "Error: no such file"},
    {"role": "user", "content": [
      {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}},
      {"type": "text", "text": "What is this?"},
      {"type": "image_url", "image_url": {"url": "https://example.com/a.png"}},
      {"type": "text", "text": "[document omitted: spec: this server can't read PDF documents yet]\nnotes\n\nplain notes"}]}])");
  check(q.chat.messages == want, "anthropic: multi-turn mapping (billing header dropped, system first, mid-conversation "
        "system in place, thinking from our signature, tool results before the turn's text, images as image_url parts)",
        q.chat.messages.dump(1));
  check(q.chat.tools == J(R"([{"type": "function", "function": {"name": "Read", "description": "Read a file",
        "parameters": {"type": "object", "properties": {"file_path": {"type": "string"}}}}}])"),
        "anthropic: tools as functions, the server tool left out", q.chat.tools.dump());
  check(q.chat.template_kwargs == J(R"({"enable_thinking": true, "preserve_thinking": true})"),
        "anthropic: adaptive thinking on, effort high asks for thinking, keep:all = preserve_thinking",
        q.chat.template_kwargs.dump());
  check(q.stream && !q.show_thinking && q.chat.max_tokens == 1000 && q.chat.stop == std::vector<std::string>{"STOP"} &&
            q.chat.temperature == 0.2f && q.chat.top_k == 10,
        "anthropic: stream, display omitted, max_tokens, stop_sequences, sampling");

  auto kw = [](const char* thinking) {
    ojson b = J(R"({"model": "m", "max_tokens": 10, "messages": [{"role": "user", "content": "hi"}]})");
    if (thinking) b["thinking"] = J(thinking);
    return messages_request(b).chat.template_kwargs;
  };
  check(kw(nullptr) == J(R"({"enable_thinking": false})"), "anthropic: no thinking parameter = thinking off", kw(nullptr).dump());
  check(kw(R"({"type": "disabled"})")["enable_thinking"] == false, "anthropic: thinking disabled");
  check(kw(R"({"type": "enabled", "budget_tokens": 2048})")["enable_thinking"] == true, "anthropic: thinking enabled");
  ojson lo = J(R"({"model": "m", "max_tokens": 10, "thinking": {"type": "enabled", "budget_tokens": 1024},
                  "output_config": {"effort": "low"}, "messages": [{"role": "user", "content": "hi"}]})");
  check(messages_request(lo).chat.template_kwargs == J(R"({"enable_thinking": true, "reasoning_effort": "low"})"),
        "anthropic: effort low passes to the template");
  ojson none = J(R"({"model": "m", "max_tokens": 10, "tool_choice": {"type": "none"},
                    "tools": [{"name": "t", "input_schema": {"type": "object"}}], "messages": [{"role": "user", "content": "hi"}]})");
  check(messages_request(none).chat.tools.empty(), "anthropic: tool_choice none = no tools");
  auto refused = [](const char* body, int status, const std::string& has) {
    try {
      messages_request(J(body));
    } catch (const ApiError& e) {
      return e.status == status && std::string(e.what()).find(has) != std::string::npos;
    }
    return false;
  };
  check(refused(R"({"model": "m", "max_tokens": 10, "messages": [{"role": "user", "content": "hi"},
                    {"role": "assistant", "content": "Sure,"}]})", 400, "prefill"),
        "anthropic: a final assistant message (prefill) is refused with 400");
  check(refused(R"({"model": "m", "max_tokens": 10})", 400, "messages"), "anthropic: no messages is a 400");
  check(refused(R"({"model": "m", "max_tokens": 0, "messages": [{"role": "user", "content": "hi"}]})", 400, "max_tokens"),
        "anthropic: max_tokens 0 is a 400");
  // count_tokens takes the prompt only (a final assistant message is fine there)
  const ChatRequest c = messages_prompt(J(R"({"model": "m", "system": "S", "messages": [{"role": "user", "content": "hi"},
                                              {"role": "assistant", "content": "ok"}]})"));
  check(c.messages.size() == 3 && c.messages[0]["content"] == "S", "anthropic: count_tokens prompt");
  // mid-conversation tool changes
  const ojson tc = J(R"({"model": "m", "max_tokens": 10, "tools": [{"name": "a", "input_schema": {"type": "object"}},
      {"name": "b", "input_schema": {"type": "object"}}],
    "messages": [{"role": "user", "content": "hi"},
      {"role": "system", "content": [{"type": "tool_removal", "tool": {"type": "tool_reference", "name": "a"}},
        {"type": "tool_addition", "tool": {"type": "tool_definition", "definition": {"name": "c", "input_schema": {"type": "object"}}}},
        {"type": "text", "text": "Tools changed."}]}]})");
  const MessagesRequest tq = messages_request(tc);
  check(tq.chat.tools.size() == 2 && tq.chat.tools[0]["function"]["name"] == "b" && tq.chat.tools[1]["function"]["name"] == "c" &&
            tq.chat.messages.back() == J(R"({"role": "system", "content": "Tools changed."})"),
        "anthropic: tool_addition / tool_removal blocks change the tool list", tq.chat.tools.dump());
}

void responses_mapping() {
  ResponseStore store;
  ojson body = J(R"({
    "model": "m", "instructions": "Base instructions.", "stream": true, "store": false,
    "reasoning": {"effort": "medium", "summary": "auto"}, "include": ["reasoning.encrypted_content"],
    "prompt_cache_key": "k", "parallel_tool_calls": true, "tool_choice": "auto",
    "tools": [
      {"type": "function", "name": "exec_command", "description": "Run", "strict": false,
       "parameters": {"type": "object", "properties": {"cmd": {"type": "string"}}}},
      {"type": "custom", "name": "apply_patch", "description": "Patch files",
       "format": {"type": "grammar", "syntax": "lark", "definition": "start: patch"}},
      {"type": "namespace", "name": "multi_agent_v1", "description": "Agents",
       "tools": [{"type": "function", "name": "spawn_agent", "parameters": {"type": "object", "properties": {}}}]},
      {"type": "web_search"}],
    "input": [
      {"type": "message", "role": "developer", "content": [{"type": "input_text", "text": "Dev rules."}]},
      {"type": "message", "role": "user", "content": [{"type": "input_text", "text": "<env/>"}]},
      {"type": "message", "role": "user", "content": [{"type": "input_text", "text": "Fix it"},
                                                       {"type": "input_image", "image_url": "https://x/y.png"},
                                                       {"type": "input_image", "file_id": "file_9"}]},
      {"type": "reasoning", "id": "rs_1", "summary": [], "content": [{"type": "reasoning_text", "text": "plan"}],
       "encrypted_content": "ENC"},
      {"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": "Looking."}]},
      {"type": "function_call", "call_id": "c1", "name": "exec_command", "arguments": "{\"cmd\":\"ls\"}"},
      {"type": "function_call_output", "call_id": "c1", "output": "a.txt"},
      {"type": "reasoning", "summary": [{"type": "summary_text", "text": "summary only"}]},
      {"type": "custom_tool_call", "call_id": "c2", "name": "apply_patch", "input": "*** Begin Patch\n*** End Patch"},
      {"type": "custom_tool_call_output", "call_id": "c2", "output": "Done"},
      {"type": "function_call", "call_id": "c3", "name": "spawn_agent", "namespace": "multi_agent_v1", "arguments": "{}"},
      {"type": "function_call_output", "call_id": "c3", "output": [{"type": "input_text", "text": "agent 7"}]},
      {"type": "message", "role": "developer", "content": "Mode changed."},
      {"role": "user", "content": "next"}]})");
  body["input"][3]["encrypted_content"] = pack_reasoning("plan, exactly");
  const ResponsesRequest q = responses_request(body, store);
  const ojson want = J(R"([
    {"role": "system", "content": "Base instructions.\n\nDev rules."},
    {"role": "user", "content": "<env/>"},
    {"role": "user", "content": [{"type": "text", "text": "Fix it"},
                                 {"type": "image_url", "image_url": {"url": "https://x/y.png"}},
                                 {"type": "image_url", "image_url": {"url": "file_id:file_9"}}]},
    {"role": "assistant", "content": "Looking.", "reasoning_content": "plan, exactly",
     "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "exec_command", "arguments": {"cmd": "ls"}}}]},
    {"role": "tool", "tool_call_id": "c1", "content": "a.txt"},
    {"role": "assistant", "content": "", "reasoning_content": "summary only",
     "tool_calls": [{"id": "c2", "type": "function", "function": {"name": "apply_patch",
                     "arguments": {"input": "*** Begin Patch\n*** End Patch"}}}]},
    {"role": "tool", "tool_call_id": "c2", "content": "Done"},
    {"role": "assistant", "content": "",
     "tool_calls": [{"id": "c3", "type": "function", "function": {"name": "multi_agent_v1__spawn_agent", "arguments": {}}}]},
    {"role": "tool", "tool_call_id": "c3", "content": "agent 7"},
    {"role": "system", "content": "Mode changed."},
    {"role": "user", "content": "next"}])");
  check(q.chat.messages == want, "responses: mapping (instructions + leading developer merged, reasoning from our "
        "encrypted_content else its summary, calls on the assistant turn, custom and namespaced calls, outputs as tool "
        "messages, a later developer message in place, images as image_url parts)", q.chat.messages.dump(1));
  std::string names_;
  for (auto& t : q.chat.tools) names_ += t["function"]["name"].get<std::string>() + " ";
  check(names_ == "exec_command apply_patch multi_agent_v1__spawn_agent ", "responses: function, custom and namespaced tools; built-in tools left out", names_);
  check(q.chat.tools[1]["function"]["parameters"]["properties"]["input"]["type"] == "string" &&
            q.chat.tools[1]["function"]["parameters"]["properties"]["input"]["description"].get<std::string>().find("start: patch") != std::string::npos,
        "responses: a custom tool is a function of one string, input, with its grammar", q.chat.tools[1].dump());
  check(q.custom.count("apply_patch") && q.namespaced.at("multi_agent_v1__spawn_agent") == std::make_pair(std::string("multi_agent_v1"), std::string("spawn_agent")),
        "responses: custom and namespaced tools remembered for the output");
  check(q.chat.template_kwargs == J(R"({"reasoning_effort": "medium", "enable_thinking": true})") && q.stream && !q.store &&
            q.chat.max_tokens == 32768,
        "responses: effort medium, stream, store false, default max_output_tokens", q.chat.template_kwargs.dump());
  auto effort = [&](const char* e) {
    ojson b = J(R"({"model": "m", "input": "hi"})");
    b["reasoning"] = {{"effort", e}};
    return responses_request(b, store).chat.template_kwargs;
  };
  check(effort("none") == J(R"({"enable_thinking": false})") && effort("minimal") == J(R"({"enable_thinking": false})") &&
            effort("high") == J(R"({"enable_thinking": true})") &&
            effort("low") == J(R"({"reasoning_effort": "low", "enable_thinking": true})") &&
            effort("medium") == J(R"({"reasoning_effort": "medium", "enable_thinking": true})"),
        "responses: effort none/minimal = thinking off, low/medium = thinking on with reasoning_effort, high = thinking on");
  ojson none = J(R"({"model": "m", "input": "hi", "tool_choice": "none", "tools": [{"type": "function", "name": "f"}]})");
  check(responses_request(none, store).chat.tools.empty(), "responses: tool_choice none = no tools");
  // previous_response_id: the stored conversation, then the new input (instructions are not inherited)
  store.put("resp_A", J(R"([{"type": "message", "role": "user", "content": "first"},
                              {"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": "one"}]}])"));
  const ResponsesRequest p = responses_request(J(R"({"model": "m", "previous_response_id": "resp_A", "input": "second"})"), store);
  check(p.chat.messages == J(R"([{"role": "user", "content": "first"}, {"role": "assistant", "content": "one"},
                                 {"role": "user", "content": "second"}])") && p.echo["previous_response_id"] == "resp_A",
        "responses: previous_response_id continues the stored conversation", p.chat.messages.dump());
  bool unknown = false;
  try {
    responses_request(J(R"({"model": "m", "previous_response_id": "resp_nope", "input": "x"})"), store);
  } catch (const ApiError& e) {
    unknown = e.status == 400 && e.code == "previous_response_not_found" && e.param == "previous_response_id";
  }
  check(unknown, "responses: an unknown previous_response_id is a 400");
  ResponseStore small(2);
  small.put("a", ojson::array());
  small.put("b", ojson::array());
  small.put("c", ojson::array());
  ojson tmp;
  check(!small.get("a", &tmp) && small.get("b", &tmp) && small.get("c", &tmp), "responses: the store keeps the newest");
}

// ---------------------------------------------------------------- stream events

void anthropic_events() {
  const std::string sig_text = "Think.";
  {
    MessagesStream w("msg_1", "m", true);
    auto ev = run(w, {content("Hel"), content("lo")}, result("stop"));
    check(names(ev) == "message_start ping content_block_start content_block_delta content_block_delta content_block_stop "
                       "message_delta message_stop",
          "anthropic stream: text only", names(ev));
    const ojson& st = ev[0].data["message"];
    check(st["id"] == "msg_1" && st["content"].empty() && st["stop_reason"].is_null() &&
              st["usage"] == J(R"({"input_tokens": 40, "cache_creation_input_tokens": 0, "cache_read_input_tokens": 60, "output_tokens": 0})"),
          "anthropic stream: message_start carries the prompt's input and cached tokens", st.dump());
    check(ev[2].data == J(R"({"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": ""}})") &&
              ev[3].data["delta"] == J(R"({"type": "text_delta", "text": "Hel"})"),
          "anthropic stream: text block", ev[2].data.dump());
    check(ev[6].data["delta"] == J(R"({"stop_reason": "end_turn", "stop_sequence": null})") &&
              ev[6].data["usage"]["output_tokens"] == 20 && ev[6].data["usage"]["cache_read_input_tokens"] == 60,
          "anthropic stream: message_delta end_turn with usage", ev[6].data.dump());
  }
  {
    MessagesStream w("msg_2", "m", true);
    auto ev = run(w, {reasoning("Th"), reasoning("ink."), content("Hi")}, result("stop"));
    check(names(ev) == "message_start ping content_block_start content_block_delta content_block_delta content_block_delta "
                       "content_block_stop content_block_start content_block_delta content_block_stop message_delta message_stop",
          "anthropic stream: reasoning + text", names(ev));
    std::string text;
    check(ev[2].data["content_block"] == J(R"({"type": "thinking", "thinking": "", "signature": ""})") &&
              ev[3].data["delta"] == J(R"({"type": "thinking_delta", "thinking": "Th"})") &&
              ev[5].data["delta"]["type"] == "signature_delta" &&
              unpack_reasoning(ev[5].data["delta"]["signature"], &text) && text == sig_text && ev[7].data["index"] == 1,
          "anthropic stream: thinking block ends with a signature_delta that carries its text", ev[5].data.dump());
  }
  {
    MessagesStream w("msg_3", "m", true);
    auto ev = run(w, {reasoning("Two reads."), call("call_A", "Read", R"({"file_path":"/a"})"), call("call_B", "Read", R"({"file_path":"/b"})")},
                  result("tool_calls"));
    check(names(ev) == "message_start ping content_block_start content_block_delta content_block_delta content_block_stop "
                       "content_block_start content_block_delta content_block_stop content_block_start content_block_delta "
                       "content_block_stop message_delta message_stop",
          "anthropic stream: reasoning + 2 tool calls", names(ev));
    check(ev[6].data["content_block"] == J(R"({"type": "tool_use", "id": "toolu_A", "name": "Read", "input": {}})") &&
              ev[7].data["delta"] == J(R"({"type": "input_json_delta", "partial_json": "{\"file_path\":\"/a\"}"})") &&
              ev[9].data["index"] == 2 && ev[12].data["delta"]["stop_reason"] == "tool_use",
          "anthropic stream: each call one block with one input_json_delta; stop_reason tool_use", ev[6].data.dump());
  }
  {
    MessagesStream w("msg_4", "m", false);  // display omitted
    auto ev = run(w, {reasoning("Hidden."), content("Hi")}, result("stop"));
    std::string text;
    check(names(ev) == "message_start ping content_block_start content_block_delta content_block_stop content_block_start "
                       "content_block_delta content_block_stop message_delta message_stop" &&
              unpack_reasoning(ev[3].data["delta"]["signature"], &text) && text == "Hidden.",
          "anthropic stream: display omitted sends the thinking block with its signature only", names(ev));
  }
  {
    ChatResult r = result("length");
    MessagesStream w("m5", "m", true);
    check(run(w, {content("abc")}, r)[5].data["delta"]["stop_reason"] == "max_tokens", "anthropic stream: length = max_tokens");
    r.context_full = true;
    MessagesStream w2("m6", "m", true);
    check(run(w2, {content("abc")}, r)[5].data["delta"]["stop_reason"] == "model_context_window_exceeded",
          "anthropic stream: the context running out = model_context_window_exceeded");
    ChatResult s = result("stop");
    s.stop_sequence = "STOP";
    MessagesStream w3("m7", "m", true);
    check(run(w3, {content("abc")}, s)[5].data["delta"] == J(R"({"stop_reason": "stop_sequence", "stop_sequence": "STOP"})"),
          "anthropic stream: stop sequence");
    ChatResult e = result("error");
    e.error = "boom";
    MessagesStream w4("m8", "m", true);
    auto ev = run(w4, {}, e);
    check(names(ev) == "message_start ping error" && ev[2].data == J(R"({"type": "error", "error": {"type": "api_error", "message": "boom"}})"),
          "anthropic stream: an error after the start is an error event", names(ev));
    MessagesStream w5("m9", "m", true);
    check(parse_sse(w5.keepalive())[0].name == "ping", "anthropic stream: keepalive is a ping");
  }
  {
    ChatResult r = result("error");
    r.prompt_tokens = 140000;
    r.prompt_limit = 131070;
    auto [st, body] = messages_failure(r);
    check(st == 400 && body == J(R"({"type": "error", "error": {"type": "invalid_request_error",
                                    "message": "prompt is too long: 140000 tokens > 131070 maximum"}})"),
          "anthropic: a prompt longer than the context is 400 \"prompt is too long: N tokens > M maximum\"", body.dump());
    ChatResult t = result("error");
    t.error = "chat template: No user query found in messages.";
    check(messages_failure(t).first == 400, "anthropic: a template error is a 400");
    ChatResult o = result("error");
    o.error = "something";
    check(messages_failure(o).first == 500 && messages_failure(o).second["error"]["type"] == "api_error", "anthropic: other errors are 500 api_error");
    ChatResult im = result("error");
    im.error = "image 1: could not decode it";
    im.invalid_request = true;
    check(messages_failure(im).first == 400 && messages_failure(im).second["error"]["type"] == "invalid_request_error",
          "anthropic: an image that cannot be read is a 400 invalid_request_error");
  }
  {
    ChatResult r = result("tool_calls");
    r.reasoning = "R.";
    r.content = "Let me look.";
    r.tool_calls = {{"call_X", "Read", R"({"file_path":"/x"})"}};
    const ojson m = messages_response("msg_9", "m", r, true);
    std::string text;
    check(m["type"] == "message" && m["role"] == "assistant" && m["stop_reason"] == "tool_use" && m["stop_sequence"].is_null() &&
              m["content"].size() == 3 && m["content"][0]["type"] == "thinking" && m["content"][0]["thinking"] == "R." &&
              unpack_reasoning(m["content"][0]["signature"], &text) && text == "R." &&
              m["content"][1] == J(R"({"type": "text", "text": "Let me look."})") &&
              m["content"][2] == J(R"({"type": "tool_use", "id": "toolu_X", "name": "Read", "input": {"file_path": "/x"}})") &&
              m["usage"]["input_tokens"] == 40 && m["usage"]["cache_read_input_tokens"] == 60,
          "anthropic: non-streamed response", m.dump());
    ChatResult only = result("stop");
    only.reasoning = "only thinking";
    const ojson m2 = messages_response("msg_10", "m", only, false);
    check(m2["content"].size() == 2 && m2["content"][0]["thinking"] == "" && m2["content"][1] == J(R"({"type": "text", "text": ""})"),
          "anthropic: a reply of thinking only gets an empty text block; display omitted empties the thinking text", m2.dump());
  }
}

void responses_events() {
  ResponseStore store;
  ResponsesRequest rq = responses_request(J(R"({"model": "m", "input": "hi", "instructions": "I",
      "tools": [{"type": "function", "name": "exec_command", "parameters": {"type": "object"}},
                {"type": "custom", "name": "apply_patch"},
                {"type": "namespace", "name": "ns", "tools": [{"type": "function", "name": "f"}]}]})"), store);
  {
    auto body = J(R"({"input":"hi","tools":[{"type":"custom","name":"edit"},
      {"type":"namespace","name":"docs","description":"Documents","tools":[{"type":"custom","name":"edit"}]}]})");
    auto req = responses_request(body, store);
    check(req.chat.tools.size() == 2 && req.chat.tools[1]["function"]["name"] == "docs__edit",
          "responses: namespaced custom tool has its own prompt name");
    ResponsesStream writer(req, "resp_nested", "m", 123);
    auto events = run(writer, {call("call_E", "docs__edit", R"({"input":"two lines\nhere"})")}, result("tool_calls"));
    const auto& item = events.back().data["response"]["output"][0];
    check(item.value("type", "") == "custom_tool_call" && item.value("namespace", "") == "docs" &&
              item.value("name", "") == "edit" && item.value("input", "") == "two lines\nhere" &&
              events[2].data["item"].value("namespace", "") == "docs",
          "responses: a custom call carries its namespace from the first event to the completed response");
    body["input"] = J(R"([{"type":"custom_tool_call","namespace":"docs","name":"edit","call_id":"call_E","input":"hello"},
                          {"type":"custom_tool_call_output","call_id":"call_E","output":"ok"}])");
    auto replay = responses_request(body, store);
    const auto& fn = replay.chat.messages[0]["tool_calls"][0]["function"];
    check(fn["name"] == "docs__edit" && fn["arguments"]["input"] == "hello" &&
              replay.chat.messages[1]["tool_call_id"] == "call_E",
          "responses: replay of a namespaced custom call and result");
  }
  auto seq_ok = [](const std::vector<Event>& ev) {
    for (size_t i = 0; i < ev.size(); ++i)
      if (ev[i].data.value("sequence_number", -1) != int(i) || ev[i].data.value("type", "") != ev[i].name) return false;
    return true;
  };
  {
    ResponsesStream w(rq, "resp_1", "m", 123);
    auto ev = run(w, {content("Hel"), content("lo")}, result("stop"));
    check(names(ev) == "response.created response.in_progress response.output_item.added response.content_part.added "
                       "response.output_text.delta response.output_text.delta response.output_text.done "
                       "response.content_part.done response.output_item.done response.completed",
          "responses stream: text only", names(ev));
    check(seq_ok(ev), "responses stream: sequence_number counts every event");
    const ojson& c = ev.back().data["response"];
    check(c["status"] == "completed" && c["output"].size() == 1 && c["output"][0]["content"][0]["text"] == "Hello" &&
              c["usage"] == J(R"({"input_tokens": 100, "input_tokens_details": {"cached_tokens": 60, "cache_write_tokens": 40},
                                  "output_tokens": 20, "output_tokens_details": {"reasoning_tokens": 0}, "total_tokens": 120})") &&
              c["instructions"] == "I" && c["id"] == "resp_1" && ev[0].data["response"]["status"] == "in_progress",
          "responses stream: response.completed with the output and usage (cached tokens)", c.dump());
  }
  {
    ResponsesStream w(rq, "resp_2", "m", 123);
    auto ev = run(w, {reasoning("Pl"), reasoning("an."), content("Done")}, result("stop"));
    check(names(ev) == "response.created response.in_progress response.output_item.added response.content_part.added "
                       "response.reasoning_text.delta response.reasoning_text.delta response.reasoning_text.done "
                       "response.content_part.done response.output_item.done response.output_item.added "
                       "response.content_part.added response.output_text.delta response.output_text.done "
                       "response.content_part.done response.output_item.done response.completed",
          "responses stream: reasoning + text", names(ev));
    const ojson& item = ev[8].data["item"];
    std::string text;
    check(item["type"] == "reasoning" && item["content"] == J(R"([{"type": "reasoning_text", "text": "Plan."}])") &&
              unpack_reasoning(item["encrypted_content"], &text) && text == "Plan." && ev[9].data["output_index"] == 1,
          "responses stream: the reasoning item has its text in content and encrypted_content", item.dump());
  }
  {
    ResponsesStream w(rq, "resp_3", "m", 123);
    auto ev = run(w, {reasoning("Two."), call("call_1", "exec_command", R"({"cmd":"ls"})"), call("call_2", "ns__f", "{}")},
                  result("tool_calls"));
    check(names(ev) == "response.created response.in_progress response.output_item.added response.content_part.added "
                       "response.reasoning_text.delta response.reasoning_text.done response.content_part.done "
                       "response.output_item.done response.output_item.added response.function_call_arguments.delta "
                       "response.function_call_arguments.done response.output_item.done response.output_item.added "
                       "response.function_call_arguments.delta response.function_call_arguments.done "
                       "response.output_item.done response.completed",
          "responses stream: reasoning + 2 tool calls", names(ev));
    const ojson& fc = ev[11].data["item"];
    const ojson& ns = ev[15].data["item"];
    check(fc["type"] == "function_call" && fc["call_id"] == "call_1" && fc["name"] == "exec_command" &&
              fc["arguments"] == R"({"cmd":"ls"})" && fc["status"] == "completed" && ev[8].data["item"]["arguments"] == "" &&
              ns["name"] == "f" && ns["namespace"] == "ns",
          "responses stream: function_call items (a namespaced one with its namespace)", fc.dump() + " " + ns.dump());
  }
  {
    ResponsesStream w(rq, "resp_4", "m", 123);
    auto ev = run(w, {call("call_P", "apply_patch", R"({"input":"*** Begin Patch\n*** End Patch"})")}, result("tool_calls"));
    check(names(ev) == "response.created response.in_progress response.output_item.added "
                       "response.custom_tool_call_input.delta response.custom_tool_call_input.done "
                       "response.output_item.done response.completed",
          "responses stream: custom tool call", names(ev));
    const ojson& it = ev[5].data["item"];
    check(it["type"] == "custom_tool_call" && it["call_id"] == "call_P" && it["name"] == "apply_patch" &&
              it["input"] == "*** Begin Patch\n*** End Patch" && ev[4].data["input"] == it["input"],
          "responses stream: the custom call's input is its one string argument", it.dump());
  }
  {
    ResponsesStream w(rq, "resp_5", "m", 123);
    auto ev = run(w, {reasoning("long"), content("cut")}, result("length"));
    const ojson& r = ev.back().data["response"];
    check(ev.back().name == "response.incomplete" && r["status"] == "incomplete" &&
              r["incomplete_details"] == J(R"({"reason": "max_output_tokens"})") && r["output"][1]["status"] == "incomplete" &&
              r["output"][0]["status"] == "completed",
          "responses stream: a length cut ends with response.incomplete (max_output_tokens), the cut item incomplete", r.dump());
  }
  {
    ResponsesStream w(rq, "resp_6", "m", 123);
    ChatResult e = result("error");
    e.error = "boom";
    auto ev = run(w, {}, e);
    check(names(ev) == "response.created response.in_progress response.failed" &&
              ev[2].data["response"]["status"] == "failed" && ev[2].data["response"]["error"]["message"] == "boom",
          "responses stream: an error after the start is response.failed", names(ev));
    ResponsesStream k(rq, "resp_7", "m", 123);
    k.begin(result("stop"));
    const std::string before = k.keepalive();
    k.delta(content("x"));
    const std::string after = k.keepalive();
    const auto ka = parse_sse(before), kb = parse_sse(after);
    check(ka.size() == 1 && kb.size() == 1 && ka[0].name == "response.in_progress" && kb[0].name == "response.in_progress" &&
              kb[0].data["sequence_number"].get<int>() > ka[0].data["sequence_number"].get<int>() + 1 &&
              kb[0].data["response"]["output"].empty(),
          "responses stream: keepalive is response.in_progress, before output and after it (an event Codex's idle timer "
          "counts), numbered in sequence", after);
  }
  {
    ChatResult r = result("error");
    r.prompt_tokens = 140000;
    r.prompt_limit = 131070;
    auto [st, body] = responses_failure(r);
    check(st == 400 && body["error"]["code"] == "context_length_exceeded" && body["error"]["type"] == "invalid_request_error" &&
              body["error"]["param"] == "input",
          "responses: a prompt longer than the context is 400 context_length_exceeded", body.dump());
    check(body["error"]["message"].get<std::string>().find("context window") != std::string::npos,
          "responses: the context window's limit says so", body.dump());
    r.memory_limit = true;
    const ojson mb = responses_failure(r).second;
    check(mb["error"]["code"] == "context_length_exceeded" &&
              mb["error"]["message"].get<std::string>().find("this Mac's memory holds") != std::string::npos,
          "responses: the memory's limit says it is the memory (kapitsa#1300)", mb.dump());
    ChatResult im = result("error");
    im.error = "video input is not supported";
    im.invalid_request = true;
    check(responses_failure(im).first == 400 && responses_failure(im).second["error"]["type"] == "invalid_request_error",
          "responses: a request the engine cannot take (a video) is a 400 invalid_request_error");
  }
  {
    ChatResult r = result("tool_calls");
    r.reasoning = "R";
    r.tool_calls = {{"call_9", "exec_command", R"({"cmd":"pwd"})"}};
    ojson out;
    const ojson resp = responses_response(rq, "resp_8", "m", 5, r, &out);
    check(resp["object"] == "response" && resp["status"] == "completed" && resp["output"] == out && out.size() == 2 &&
              out[0]["type"] == "reasoning" && out[1]["type"] == "function_call" && resp["created_at"] == 5,
          "responses: non-streamed response", resp.dump());
  }
}

// The Chat Completions stream: the bytes the server wrote before its chunks came from a StreamWriter, the keepalive, and
// the errors (a failure before the stream starts is chat_failure's HTTP error; after it, the same error as an event)
void chat_events() {
  auto chunk = [](const std::string& delta, const std::string& finish = "null", const std::string& usage = "") {
    return R"(data: {"id":"chatcmpl-1","object":"chat.completion.chunk","created":123,"model":"m","choices":[{"index":0,"delta":)" +
           delta + R"(,"finish_reason":)" + finish + "}]" + (usage.empty() ? "" : R"(,"usage":)" + usage) + "}\n\n";
  };
  const std::string role = chunk(R"({"role":"assistant","content":""})"), done = "data: [DONE]\n\n",
                    usage = R"({"prompt_tokens":100,"completion_tokens":20,"total_tokens":120,"prompt_tokens_details":{"cached_tokens":60}})";
  auto tool = [](const char* id, const char* path, int index) {
    return std::string(R"({"id":")") + id + R"(","type":"function","function":{"name":"Read","arguments":"{\"file_path\":\")" +
           path + R"(\"}"},"index":)" + std::to_string(index) + "}";
  };
  {
    ChatCompletionsStream w("chatcmpl-1", "m", 123);
    std::string s = w.begin(ChatResult{});
    for (const ChatDelta& d : {reasoning("Two reads."), content("Hi"), call("call_A", "Read", R"({"file_path":"/a"})"),
                               call("call_B", "Read", R"({"file_path":"/b"})")})
      s += w.delta(d);
    s += w.end(result("tool_calls"));
    const std::string want = role + chunk(R"({"reasoning_content":"Two reads."})") + chunk(R"({"content":"Hi"})") +
                             chunk(R"({"tool_calls":[)" + tool("call_A", "/a", 0) + "]}") +
                             chunk(R"({"tool_calls":[)" + tool("call_B", "/b", 1) + "]}") +
                             chunk("{}", R"("tool_calls")", usage) + done;
    check(s == want, "chat stream: role chunk, reasoning, text, tool calls indexed across deltas, finish with usage, [DONE]",
          s);
  }
  {
    ChatCompletionsStream w("chatcmpl-1", "m", 123);
    ChatDelta d = reasoning("r");
    d.content = "c";
    d.tool_calls = {{"call_A", "Read", R"({"file_path":"/a"})"}, {"call_B", "Read", R"({"file_path":"/b"})"}};
    std::string s = w.begin(ChatResult{});
    s += w.delta(d);
    s += w.delta(call("call_C", "Read", R"({"file_path":"/c"})"));
    const std::string want = role + chunk(R"({"reasoning_content":"r"})") + chunk(R"({"content":"c"})") +
                             chunk(R"({"tool_calls":[)" + tool("call_A", "/a", 0) + "," + tool("call_B", "/b", 1) + "]}") +
                             chunk(R"({"tool_calls":[)" + tool("call_C", "/c", 2) + "]}");
    check(s == want, "chat stream: a delta's reasoning, text and calls are a chunk each, in that order", s);
  }
  {
    ChatResult cut = result("length");
    cut.loops = 2;
    check(ChatCompletionsStream("chatcmpl-1", "m", 123).end(cut) ==
              chunk("{}", R"("length")", usage.substr(0, usage.size() - 1) + R"(,"kapitsa":{"loops":2}})") + done,
          "chat stream: a length cut, a looped model's loop count in usage");
  }
  {
    ChatResult r = result("stop");
    r.prefill_ms = 250.04;
    ChatResult inexact = r;  // images, or a turn given to another request: the time is not the read of those tokens
    r.prefill_exact = true;
    check(ChatCompletionsStream("chatcmpl-1", "m", 123).end(r) ==
              chunk("{}", R"("stop")", usage.substr(0, usage.size() - 1) + R"(,"kapitsa":{"prefill_ms":250.0}})") + done,
          "chat stream: the engine's prefill time in usage, for a client's prefill tok/s on the uncached tokens");
    check(ChatCompletionsStream("chatcmpl-1", "m", 123).end(inexact) == chunk("{}", R"("stop")", usage) + done,
          "chat stream: no prefill time in usage when it holds image encoding or turns given to other requests");
    ChatResult res_think = result("stop");
    res_think.reasoning_tokens = 15;
    const std::string usage_think = R"({"prompt_tokens":100,"completion_tokens":20,"total_tokens":120,"prompt_tokens_details":{"cached_tokens":60},"completion_tokens_details":{"reasoning_tokens":15}})";
    check(ChatCompletionsStream("chatcmpl-1", "m", 123).end(res_think) == chunk("{}", R"("stop")", usage_think) + done,
          "chat stream: reasoning_tokens in completion_tokens_details");
  }
  {
    // max_tokens: null is absent, so max_completion_tokens (or the default) applies (#546)
    auto mt = [](const char* body) { return chat_max_tokens(J(body)); };
    check(mt("{}") == 16384 && mt(R"({"max_tokens": null})") == 16384 && mt(R"({"max_tokens": 50})") == 50 &&
              mt(R"({"max_completion_tokens": 4096, "max_tokens": null})") == 4096 &&
              mt(R"({"max_completion_tokens": null, "max_tokens": 50})") == 50 &&
              mt(R"({"max_completion_tokens": 4096, "max_tokens": 50})") == 4096,
          "chat: max_completion_tokens, then max_tokens, then 16384; a null one is absent");
    bool threw = false;
    try {
      mt(R"({"max_tokens": "many"})");
    } catch (const std::exception&) {
      threw = true;
    }
    check(threw, "chat: a max_tokens that is not a number still throws (a 400)");
    for (const char* key : {"max_tokens", "max_completion_tokens"}) {
      for (const char* value : {"0", "-1", "-2147483649", "2147483648", "4294967297",
                                "9223372036854775807", "18446744073709551615", "1.5", "1.0", "1e100",
                                "true", "false", "\"5\"", "[]", "{}"}) {
        ojson body = J((std::string("{\"") + key + "\":" + value + "}").c_str());
        bool rejected = false;
        try {
          chat_max_tokens(body);
        } catch (const ApiError& e) {
          rejected = e.status == 400 && e.type == "invalid_request_error" && e.param == key;
        } catch (const std::exception&) {}
        check(rejected, std::string("chat: rejects ") + key + "=" + value + " with a field-specific 400");
      }
      check(chat_max_tokens(ojson{{key, 1}}) == 1 && chat_max_tokens(ojson{{key, 2147483647}}) == 2147483647,
            std::string("chat: preserves positive int boundaries for ") + key);
    }
    check(mt(R"({"max_completion_tokens": 7, "max_tokens": "ignored"})") == 7,
          "chat: a valid preferred limit still ignores the legacy field");
    bool preferred_rejected = false;
    try {
      mt(R"({"max_completion_tokens": 4294967297, "max_tokens": 7})");
    } catch (const ApiError& e) {
      preferred_rejected = e.status == 400 && e.param == "max_completion_tokens";
    }
    check(preferred_rejected, "chat: an invalid preferred limit does not fall back to the legacy field");
  }
  {
    ChatResult big = result("error");
    big.prompt_tokens = 140000, big.prompt_limit = 131070;
    big.error = "prompt (140000 tokens) exceeds the context window (131072)";
    auto [st, body] = chat_failure(big);
    check(st == 400 && body == J(R"({"error": {"message": "This model's maximum context length is 131070 tokens. However, your messages resulted in 140000 tokens. Please reduce the length of the messages.",
                                                "type": "invalid_request_error", "param": "messages", "code": "context_length_exceeded"}})"),
          "chat: a prompt the context cannot hold is a 400 context_length_exceeded, in OpenAI's words", body.dump());
    // kapitsa#1300: a prompt the memory cannot hold says it is the memory, with the limit the conversation has now
    ChatResult mem = result("error");
    mem.prompt_tokens = 10238, mem.prompt_limit = 10208, mem.memory_limit = true;
    auto [stm, bodym] = chat_failure(mem);
    check(stm == 400 && bodym["error"]["code"] == "context_length_exceeded" &&
              bodym["error"]["message"] == "This model's maximum context length is 10208 tokens for this conversation now, "
                                           "as much KV cache as this Mac's memory budget holds (the context window itself "
                                           "is larger). However, your messages resulted in 10238 tokens. Please reduce the "
                                           "length of the messages.",
          "chat: a prompt the memory cannot hold is context_length_exceeded that names the memory", bodym.dump());
    ChatResult bad = result("error");
    bad.error = "images: the image at https://x/a.png can't be read";
    bad.invalid_request = true;
    auto [st2, body2] = chat_failure(bad);
    check(st2 == 400 && body2 == J(R"({"error": {"message": "images: the image at https://x/a.png can't be read",
                                                  "type": "invalid_request_error", "param": null, "code": null}})"),
          "chat: another failure is a 400 with the engine's message", body2.dump());
    ChatCompletionsStream w("chatcmpl-1", "m", 123);
    std::string s = w.begin(ChatResult{});
    s += w.end(big);  // the memory for the KV cache ran out after the stream started: the same error, as an event
    check(s == role + "data: " + api::dump(body) + "\n\n" + done,
          "chat stream: a failure after the start is chat_failure's error as an event, then [DONE]", s);
  }
  {
    ChatCompletionsStream w("chatcmpl-1", "m", 123);
    const std::string k = w.keepalive();
    check(k == chunk("{}"), "chat stream: the keepalive is a chunk with an empty delta, finish_reason null", k);
    std::string s = w.begin(ChatResult{});
    s += w.keepalive();
    s += w.delta(content("Hi"));
    s += w.keepalive();
    s += w.end(result("stop"));
    std::string text;
    int chunks = 0;
    for (const auto& e : parse_sse(s.substr(0, s.size() - done.size()))) {
      ++chunks;
      text += e.data["choices"][0]["delta"].value("content", "");
    }
    check(chunks == 5 && text == "Hi", "chat stream: keepalives between chunks add no text", s);
    check(w.delta(content("caf\xc3")) == chunk("{\"content\":\"caf\xef\xbf\xbd\"}"),
          "chat stream: invalid UTF-8 at the end of a piece is replaced, not thrown");
  }
  {
    // "return_progress": llama.cpp's prompt_progress object, on a chunk with an empty delta
    ChatCompletionsStream w("chatcmpl-1", "m", 123);
    const std::string p = w.progress({27104, 24576, 25600, 3250});
    check(p == R"(data: {"id":"chatcmpl-1","object":"chat.completion.chunk","created":123,"model":"m","choices":[{"index":0,)"
               R"("delta":{},"finish_reason":null}],)"
               R"("prompt_progress":{"total":27104,"cache":24576,"processed":25600,"time_ms":3250}})" "\n\n",
          "chat stream: a progress chunk has an empty delta and prompt_progress {total, cache, processed, time_ms} "
          "beside the choices", p);
    std::string s = w.begin(ChatResult{}) + p + w.delta(content("Hi")) + w.end(result("stop"));
    std::string text;
    for (const auto& e : parse_sse(s.substr(0, s.size() - done.size()))) {
      const ojson& c = e.data["choices"][0]["delta"];
      if (c.contains("content") && c["content"].is_string()) text += c["content"].get<std::string>();
    }
    check(text == "Hi", "chat stream: progress chunks add no text", s);
  }
}

// ---------------------------------------------------------------- the launchers

void clients() {
  AgentServer s{"http://127.0.0.1:8000", "qwen3.6-35b-a3b", 131072, ""};
  std::map<std::string, std::string> env = {{"ANTHROPIC_API_KEY", "sk-real"}};
  AgentLaunch c = agent_launch("claude", "/bin/claude", s, {"-p", "hi", "--allowedTools", "Read"}, env, -1);
  auto has = [](const AgentLaunch& l, const std::string& k, const std::string& v) {
    for (auto& [a, b] : l.set)
      if (a == k) return b == v;
    return false;
  };
  check(has(c, "ANTHROPIC_BASE_URL", "http://127.0.0.1:8000") && has(c, "KAPITSA_API_KEY", "kapitsa") &&
            has(c, "ANTHROPIC_MODEL", "qwen3.6-35b-a3b") && has(c, "ANTHROPIC_DEFAULT_HAIKU_MODEL", "qwen3.6-35b-a3b") &&
            has(c, "ANTHROPIC_SMALL_FAST_MODEL", "qwen3.6-35b-a3b") && has(c, "CLAUDE_CODE_MAX_CONTEXT_TOKENS", "131072") &&
            has(c, "CLAUDE_CODE_AUTO_COMPACT_WINDOW", "131072") && has(c, "CLAUDE_CODE_USE_BEDROCK", "0") &&
            has(c, "CLAUDE_CODE_USE_VERTEX", "0") && has(c, "CLAUDE_CODE_USE_FOUNDRY", "0") &&
            c.unset == std::vector<std::string>{"ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN"},
        "claude: environment");
  check(c.argv == std::vector<std::string>{"/bin/claude", "--settings", R"({"apiKeyHelper":"printf '%s' \"$KAPITSA_API_KEY\""})",
                                           "--model", "qwen3.6-35b-a3b", "--disallowedTools", "WebSearch", "-p", "hi",
                                           "--allowedTools", "Read"},
        "claude: arguments (the server's key through an apiKeyHelper)", "");
  check(ojson::parse(c.argv[2])["apiKeyHelper"] == "printf '%s' \"$KAPITSA_API_KEY\"", "claude: the --settings value is JSON");
  AgentServer small{"http://127.0.0.1:8000", "m", 49152, "k"};
  AgentLaunch c2 = agent_launch("claude", "/bin/claude", small, {}, {}, -1);
  check(has(c2, "CLAUDE_CODE_MAX_OUTPUT_TOKENS", "12288") && has(c2, "KAPITSA_API_KEY", "k"),
        "claude: a smaller window caps its replies at a quarter of it; the server's key");

  AgentLaunch x = agent_launch("codex", "/bin/codex", s, {"exec", "-c", "model_verbosity=\"low\"", "--skip-git-repo-check", "fix it"}, {}, -1);
  std::string argv;
  for (auto& a : x.argv) argv += a + " | ";
  check(argv == "/bin/codex | -c | model=\"qwen3.6-35b-a3b\" | -c | model_provider=\"kapitsa\" | -c | "
                "model_providers.kapitsa={name=\"Kapitsa\",base_url=\"http://127.0.0.1:8000/v1\",env_key=\"KAPITSA_API_KEY\",wire_api=\"responses\"} | "
                "-c | model_context_window=131072 | -c | model_auto_compact_token_limit=117963 | -c | web_search=\"disabled\" | "
                "-c | show_raw_agent_reasoning=true | -c | model_verbosity=\"low\" | exec | --skip-git-repo-check | fix it | " &&
            has(x, "KAPITSA_API_KEY", "kapitsa"),
        "codex: provider settings, the user's -c moved before the subcommand", argv);

  std::map<std::string, std::string> oenv = {{"OPENCODE_CONFIG_CONTENT",
      R"({"provider": {"mine": {"npm": "x"}}, "agent": {"build": {"temperature": 0.1, "model": "other/x"}}, "theme": "dark"})"}};
  AgentLaunch o = agent_launch("opencode", "/bin/opencode", s, {"run", "hello", "--", "-x"}, oenv, 2);
  ojson cfg;
  for (auto& [k, v] : o.set)
    if (k == "OPENCODE_CONFIG_CONTENT") cfg = ojson::parse(v);
  check(cfg["model"] == "kapitsa/qwen3.6-35b-a3b" && cfg["small_model"] == "kapitsa/qwen3.6-35b-a3b" &&
            cfg["theme"] == "dark" && cfg["provider"].contains("mine") &&
            cfg["agent"]["build"] == J(R"({"temperature": 0.1, "model": "kapitsa/qwen3.6-35b-a3b"})") &&
            cfg["agent"]["title"]["model"] == "kapitsa/qwen3.6-35b-a3b" &&
            cfg["provider"]["kapitsa"]["npm"] == "@ai-sdk/openai-compatible" &&
            cfg["provider"]["kapitsa"]["options"]["baseURL"] == "http://127.0.0.1:8000/v1" &&
            cfg["provider"]["kapitsa"]["models"]["qwen3.6-35b-a3b"]["limit"] == J(R"({"context": 131072, "input": 98304, "output": 32768})") &&
            cfg["provider"]["kapitsa"]["models"]["qwen3.6-35b-a3b"]["reasoning"] == true,
        "opencode: provider, model and agents merged into the user's OPENCODE_CONFIG_CONTENT", cfg.dump());
  check(o.argv == std::vector<std::string>{"/bin/opencode", "run", "hello", "--standalone", "--", "-x"},
        "opencode 2: --standalone before --");
  check(agent_launch("opencode", "/bin/opencode", s, {"--server", "http://h"}, {}, 2).argv.size() == 3 &&
            agent_launch("opencode", "/bin/opencode", s, {}, {}, 1).argv.size() == 1,
        "opencode: no --standalone with --server, or before 2.0");
  bool refused = false;
  try {
    agent_launch("opencode", "/bin/opencode", s, {}, {{"OPENCODE_CONFIG_CONTENT", "[1]"}}, 2);
  } catch (const std::exception&) {
    refused = true;
  }
  check(refused, "opencode: an OPENCODE_CONFIG_CONTENT that is not an object is refused");

  AgentServer ks{"http://127.0.0.1:8000", "qwen3.6-35b-a3b:6bit", 131072, ""};
  AgentLaunch p = agent_launch("pi", "/bin/pi", ks, {"-p", "hi", "--thinking", "high"}, {}, -1, "/k/agents");
  check(p.argv == std::vector<std::string>{"/bin/pi", "-e", "/k/agents/pi-kapitsa.js", "--provider", "kapitsa", "--model",
                                           "qwen3.6-35b-a3b:6bit", "-p", "hi", "--thinking", "high"} &&
            has(p, "KAPITSA_PI_BASE_URL", "http://127.0.0.1:8000") && has(p, "KAPITSA_PI_MODEL", "qwen3.6-35b-a3b:6bit") &&
            has(p, "KAPITSA_PI_CONTEXT", "131072") && has(p, "KAPITSA_API_KEY", "kapitsa") && p.files.size() == 1 &&
            p.files[0].first == "/k/agents/pi-kapitsa.js" &&
            p.files[0].second.find("api: \"anthropic-messages\"") != std::string::npos &&
            p.files[0].second.find("export default function (pi)") != std::string::npos,
        "pi: its provider as an extension for the run (pi -e, nothing in ~/.pi), the server in its environment");
  check(has(p, "KAPITSA_PI_MODELS", R"([{"id":"qwen3.6-35b-a3b:6bit","context":131072}])") && p.notes.empty(),
        "pi: a server that does not switch models: its one model");
  AgentServer sw = ks;
  sw.switch_to = {{"flint:4bit", 65536}, {"qwen3.8-27b:4bit", 262144}};
  AgentLaunch q = agent_launch("pi", "/bin/pi", sw, {}, {}, -1, "/k/agents");
  check(has(q, "KAPITSA_PI_MODELS", R"([{"id":"qwen3.6-35b-a3b:6bit","context":131072},)"
                                    R"({"id":"flint:4bit","context":65536},{"id":"qwen3.8-27b:4bit","context":262144}])") &&
            has(q, "KAPITSA_PI_MODEL", "qwen3.6-35b-a3b:6bit") && q.argv.back() == "qwen3.6-35b-a3b:6bit" &&
            q.notes.size() == 1 && q.notes[0].find("other downloaded models") != std::string::npos &&
            q.files[0].second.find("KAPITSA_PI_MODELS") != std::string::npos,
        "pi: a server started with --allow-switch: Pi lists every downloaded model, the served one first");

  // hermes: OPENAI_BASE_URL and OPENAI_API_KEY for the openai-api provider, --provider and -m on the CLI
  AgentLaunch h = agent_launch("hermes", "/bin/hermes", s, {"--yolo"}, {}, -1);
  check(has(h, "OPENAI_API_KEY", "kapitsa") && has(h, "OPENAI_BASE_URL", "http://127.0.0.1:8000/v1"),
        "hermes: OPENAI_BASE_URL, OPENAI_API_KEY");
  check(h.argv == std::vector<std::string>{"/bin/hermes", "--provider", "openai-api", "-m", "qwen3.6-35b-a3b", "--yolo"},
        "hermes: --provider and -m before user args");
  AgentLaunch h2 = agent_launch("hermes", "/bin/hermes", {"http://127.0.0.1:9000", "m", 65536, "mykey"}, {}, {}, -1);
  check(has(h2, "OPENAI_API_KEY", "mykey") && has(h2, "OPENAI_BASE_URL", "http://127.0.0.1:9000/v1"),
        "hermes: a server with an API key and another context");
  AgentLaunch h3 = agent_launch("hermes", "/bin/hermes", s, {"--provider", "custom", "-m", "other"}, {}, -1);
  check(std::count(h3.argv.begin(), h3.argv.end(), "--provider") == 1 &&
            std::count(h3.argv.begin(), h3.argv.end(), "-m") == 1,
        "hermes: user's --provider and -m are not duplicated");

  AgentLaunch cp = agent_launch("copilot", "copilot", small, {"-p", "hi"},
                                {{"COPILOT_PROVIDERS_CONFIG", "other.json"}, {"COPILOT_PROVIDER_BEARER_TOKEN", "other"}}, -1);
  check(known_agent("copilot") && cp.argv == std::vector<std::string>{"copilot", "-p", "hi"} &&
            has(cp, "COPILOT_MODEL", "m") && has(cp, "COPILOT_PROVIDER_API_KEY", "k") &&
            has(cp, "COPILOT_PROVIDER_BASE_URL", small.base_url + "/v1") && has(cp, "COPILOT_OFFLINE", "true") &&
            has(cp, "COPILOT_PROVIDER_MAX_PROMPT_TOKENS", "36864") && has(cp, "COPILOT_PROVIDER_MAX_OUTPUT_TOKENS", "12288") &&
            cp.unset == std::vector<std::string>{"COPILOT_PROVIDERS_CONFIG", "COPILOT_PROVIDER_BEARER_TOKEN"},
        "copilot: local provider, credentials, context and arguments");

  // aider
  AgentLaunch a = agent_launch("aider", "/bin/aider", s, {"--no-git"}, {}, -1);
  check(has(a, "OPENAI_API_BASE", "http://127.0.0.1:8000/v1") && has(a, "OPENAI_API_KEY", "kapitsa"),
        "aider: OPENAI_API_BASE, OPENAI_API_KEY");
  check(a.argv == std::vector<std::string>{"/bin/aider", "--model", "openai/qwen3.6-35b-a3b", "--no-git"},
        "aider: --model openai/<name>, user args appended");
  AgentLaunch a2 = agent_launch("aider", "/bin/aider", s, {"--model", "openai/other"}, {}, -1);
  check(std::count(a2.argv.begin(), a2.argv.end(), "--model") == 1,
        "aider: user's --model is not duplicated");

  // goose: bare `kapitsa goose` inserts `session`; a subcommand stays as typed; session flags get session inserted
  AgentLaunch g = agent_launch("goose", "/bin/goose", s, {}, {}, -1);
  check(has(g, "OPENAI_API_KEY", "kapitsa") && has(g, "OPENAI_HOST", "http://127.0.0.1:8000") &&
            has(g, "GOOSE_PROVIDER", "openai") && has(g, "GOOSE_MODEL", "qwen3.6-35b-a3b") &&
            has(g, "GOOSE_CONTEXT_LIMIT", "131072"),
        "goose: OPENAI_HOST, OPENAI_API_KEY, GOOSE_PROVIDER, GOOSE_MODEL, context");
  check(g.argv == std::vector<std::string>{"/bin/goose", "session"},
        "goose: no args inserts session");
  // session flags (-n, --resume) get session inserted before them
  AgentLaunch gn = agent_launch("goose", "/bin/goose", s, {"-n", "test"}, {}, -1);
  check(gn.argv == std::vector<std::string>{"/bin/goose", "session", "-n", "test"},
        "goose: -n (session flag) gets session inserted");
  // subcommands stay as typed
  AgentLaunch g2 = agent_launch("goose", "/bin/goose", s, {"run", "--text", "hi"}, {}, -1);
  check(g2.argv == std::vector<std::string>{"/bin/goose", "run", "--text", "hi"},
        "goose: run stays as typed");
  AgentLaunch gr = agent_launch("goose", "/bin/goose", s, {"review"}, {}, -1);
  check(gr.argv == std::vector<std::string>{"/bin/goose", "review"},
        "goose: review stays as typed");
  AgentLaunch gl = agent_launch("goose", "/bin/goose", s, {"local-models"}, {}, -1);
  check(gl.argv == std::vector<std::string>{"/bin/goose", "local-models"},
        "goose: local-models stays as typed");
  AgentLaunch gc = agent_launch("goose", "/bin/goose", s, {"completion", "zsh"}, {}, -1);
  check(gc.argv == std::vector<std::string>{"/bin/goose", "completion", "zsh"},
        "goose: completion zsh stays as typed");
  // top-level flags stay as typed (no session inserted)
  AgentLaunch gh2 = agent_launch("goose", "/bin/goose", s, {"-h"}, {}, -1);
  check(gh2.argv == std::vector<std::string>{"/bin/goose", "-h"},
        "goose: -h unchanged (top-level help)");
  AgentLaunch gv = agent_launch("goose", "/bin/goose", s, {"--version"}, {}, -1);
  check(gv.argv == std::vector<std::string>{"/bin/goose", "--version"},
        "goose: --version unchanged");
}

// ---------------------------------------------------------------- round trips through a chat template

struct TmplModel {
  std::string dir;
  Tokenizer tok;
  std::unique_ptr<minja::chat_template> tmpl;
};

// The deltas the engine streams for a generated `text` (what the model writes after the generation prompt)
std::vector<ChatDelta> generate(const TmplModel& m, const std::string& text, bool in_think, const ojson& tools,
                                std::vector<int>* ids) {
  OutputParser p(m.tok, m.tok.find("<think>"), m.tok.find("</think>"), m.tok.find("<tool_call>"), m.tok.find("</tool_call>"),
                 in_think, !tools.empty(), tools, true);
  std::vector<ChatDelta> out;
  *ids = m.tok.encode(text);
  for (int id : *ids) {
    ChatDelta d = p.push(id);
    if (!d.reasoning.empty() || !d.content.empty() || !d.tool_calls.empty()) out.push_back(d);
  }
  ChatDelta t = p.finish(true);
  if (!t.reasoning.empty() || !t.content.empty() || !t.tool_calls.empty()) out.push_back(t);
  return out;
}

// A thinking budget of 0 against thinking off through the model's chat template: the same prompt (Engine::chat sets
// enable_thinking false for a cap of 0), not one ending inside an opened reasoning block, so the reply carries no empty
// <think></think>; and the prompt with a cap of 4096 is the thinking-on one (the cap changes no rendering).
void thinking_cap_zero_render(const TmplModel& m, const std::string& tag) {
  const char* base = R"({"model": "m", "max_tokens": 100, "messages": [{"role": "user", "content": "What is 2 + 2?"}]})";
  auto prompt = [&](const char* thinking, const char* control) {
    ojson b = J(base);
    if (thinking) b["thinking"] = J(thinking);
    if (control) b["thinking_control"] = J(control);
    ChatRequest r = messages_prompt(b, nullptr);
    if (think_cap_of(r.think_cap, r.thinking_budget) == 0) r.template_kwargs["enable_thinking"] = false;  // as Engine::chat
    return render_chat(*m.tmpl, r, true);
  };
  const std::string off = prompt(R"({"type": "disabled"})", nullptr);
  const std::string cap0 = prompt(R"({"type": "enabled"})", R"({"hard_cap": 0})");
  const std::string budget0 = prompt(R"({"type": "enabled", "budget_tokens": 0})", nullptr);
  const std::string on = prompt(R"({"type": "enabled"})", nullptr);
  const std::string capped = prompt(R"({"type": "enabled"})", R"({"hard_cap": 4096})");
  const bool open = cap0.size() >= 8 && cap0.compare(cap0.size() - 8, 8, "<think>\n") == 0;
  check(cap0 == off && budget0 == off && !open, tag + "thinking budget: a cap of 0 renders as thinking off",
        "tail: " + cap0.substr(cap0.size() > 60 ? cap0.size() - 60 : 0));
  check(capped == on && on != off, tag + "thinking budget: a cap above 0 leaves the thinking-on prompt as it is");
}

ChatResult finished(const std::vector<ChatDelta>& ds, int completion) {
  ChatResult r;
  for (auto& d : ds) {
    r.reasoning += d.reasoning;
    r.content += d.content;
    for (auto& c : d.tool_calls) r.tool_calls.push_back(c);
  }
  r.finish_reason = r.tool_calls.empty() ? "stop" : "tool_calls";
  r.prompt_tokens = 1000;
  r.completion_tokens = completion;
  return r;
}

// The assistant message an Anthropic client builds from the stream (as the SDK accumulates it)
ojson anthropic_reply(const std::vector<Event>& ev) {
  ojson blocks = ojson::array();
  std::map<int, std::string> json_in;
  for (auto& e : ev) {
    if (e.name == "content_block_start") blocks.push_back(e.data["content_block"]);
    else if (e.name == "content_block_delta") {
      ojson& b = blocks[e.data["index"].get<size_t>()];
      const ojson& d = e.data["delta"];
      if (d["type"] == "text_delta") b["text"] = b["text"].get<std::string>() + d["text"].get<std::string>();
      else if (d["type"] == "thinking_delta") b["thinking"] = b["thinking"].get<std::string>() + d["thinking"].get<std::string>();
      else if (d["type"] == "signature_delta") b["signature"] = d["signature"];
      else if (d["type"] == "input_json_delta") json_in[e.data["index"]] += d["partial_json"].get<std::string>();
    } else if (e.name == "content_block_stop") {
      const int i = e.data["index"];
      if (blocks[size_t(i)]["type"] == "tool_use") blocks[size_t(i)]["input"] = ojson::parse(json_in[i]);
    }
  }
  return {{"role", "assistant"}, {"content", blocks}};
}

// A call whose <tool_call> the model never wrote (35b:16gb, #1277) reaches the client as a call: chat reply, chat stream
// and finish reason; the same text with an undeclared tool, or with prose after it, stays the content.
void call_without_opener(const TmplModel& m, const std::string& tag) {
  const ojson tools = J(R"([{"type":"function","function":{"name":"bash","parameters":{
    "type":"object","properties":{"command":{"type":"string"}}}}}])");
  const std::string call = "<function=bash>\n<parameter=command>\nfind / -name \"main.py\" | head -20\n</parameter>\n</function>\n</tool_call>";
  struct C {
    const char* name;
    std::string text;
    bool is_call;
  };
  for (const C& c : {C{"bare call", call, true}, C{"after thinking", "Look first.\n</think>\n\n" + call, true},
                     C{"prose after", call + "\nDone.", false},
                     C{"undeclared", "<function=rm>\n<parameter=command>\nx\n</parameter>\n</function>\n</tool_call>", false}}) {
    const std::string label = tag + "call without its opener: " + c.name + " ";
    std::vector<int> ids;
    const auto ds = generate(m, c.text, c.text.find("</think>") != std::string::npos, tools, &ids);
    const auto res = finished(ds, int(ids.size()));
    const auto calls = chat_tool_calls(res.tool_calls, 0, false);
    check(c.is_call ? res.content.empty() && calls.size() == 1 && calls[0]["function"]["name"] == "bash" &&
                          calls[0]["function"]["arguments"] ==
                              R"({"command":"find / -name \"main.py\" | head -20"})" && res.finish_reason == "tool_calls"
                    : calls.empty() && res.content == c.text && res.finish_reason == "stop",
          label + "chat reply", res.content);
    ChatCompletionsStream cw("chat", "m", 1);
    std::string wire = cw.begin(res);
    for (const auto& d : ds) wire += cw.delta(d);
    wire += cw.end(res);
    const size_t done = wire.find("data: [DONE]");
    std::string text, reason;
    size_t streamed = 0;
    for (const auto& e : parse_sse(wire.substr(0, done == std::string::npos ? wire.size() : done))) {
      const auto& choice = e.data["choices"][0];
      if (choice["delta"].contains("content")) text += choice["delta"]["content"].get<std::string>();
      if (choice["delta"].contains("tool_calls")) streamed += choice["delta"]["tool_calls"].size();
      if (choice["finish_reason"].is_string()) reason = choice["finish_reason"];
    }
    check(done != std::string::npos && (c.is_call ? text.empty() && streamed == 1 && reason == "tool_calls"
                                                  : streamed == 0 && text == c.text && reason == "stop"),
          label + "chat stream", text);
  }
}

void nameless_tool_replies(const TmplModel& m, const std::string& tag) {
  const ojson tools = J(R"([{"type":"function","function":{"name":"read_file","parameters":{
    "type":"object","properties":{"path":{"type":"string"}}}}}])");
  const std::string valid = "<tool_call>\n<function=read_file>\n<parameter=path>\na.txt\n</parameter>\n</function>\n</tool_call>";
  for (const std::string& name : {std::string(""), std::string(" \t\r\n ")}) for (bool following : {false, true}) {
    const std::string bad = "<tool_call>\n<function=" + name + ">\n<parameter=path>\na.txt\n</parameter>\n</function>\n</tool_call>";
    const std::string label = tag + "nameless=" + ojson(name).dump() + " following=" + std::to_string(following);
    std::vector<int> ids;
    const auto ds = generate(m, bad + (following ? valid : ""), false, tools, &ids);
    const auto res = finished(ds, int(ids.size()));
    const size_t count = following ? 1 : 0;
    const std::string finish = following ? "tool_calls" : "stop";
    const auto calls = chat_tool_calls(res.tool_calls, 0, false);
    check(res.content == bad && calls.size() == count &&
              (!following || (calls[0]["function"]["name"] == "read_file" &&
                               calls[0]["function"]["arguments"] == R"({"path":"a.txt"})")), label + " chat reply");

    ChatCompletionsStream cw("chat", "m", 1);
    std::string wire = cw.begin(res);
    for (const auto& d : ds) wire += cw.delta(d);
    wire += cw.end(res);
    const size_t done = wire.find("data: [DONE]");
    check(done != std::string::npos, label + " chat stream ends");
    std::string text, reason;
    ojson streamed = ojson::array();
    for (const auto& e : parse_sse(wire.substr(0, done))) {
      const auto& choice = e.data["choices"][0];
      const auto& delta = choice["delta"];
      if (delta.contains("content")) text += delta["content"].get<std::string>();
      if (delta.contains("tool_calls")) for (auto c : delta["tool_calls"]) {
        c.erase("index");
        streamed.push_back(std::move(c));
      }
      if (choice["finish_reason"].is_string()) reason = choice["finish_reason"];
    }
    check(text == bad && streamed == calls && reason == finish, label + " chat stream");

    MessagesStream mw("msg", "m", true);
    const auto events = run(mw, ds, res);
    const auto blocks = anthropic_reply(events)["content"];
    const auto message = messages_response("msg", "m", res, true);
    const std::string stop = following ? "tool_use" : "end_turn";
    std::string stream_stop;
    for (const auto& e : events) if (e.name == "message_delta") stream_stop = e.data["delta"]["stop_reason"];
    check(blocks == message["content"] && blocks.size() == 1 + count && blocks[0]["type"] == "text" &&
              blocks[0]["text"] == bad &&
              (!following || (blocks[1]["type"] == "tool_use" && blocks[1]["name"] == "read_file" &&
                               blocks[1]["input"] == J(R"({"path":"a.txt"})"))) &&
              stream_stop == stop && message["stop_reason"] == stop, label + " messages stream and reply");

    ResponsesRequest rq;
    ResponsesStream rw(rq, "resp", "m", 1);
    const auto response = responses_response(rq, "resp", "m", 1, res);
    const auto output = run(rw, ds, res).back().data["response"]["output"];
    const auto expected = response["output"];
    auto correct = [&](const ojson& items) {
      return items.size() == 1 + count && items[0]["type"] == "message" &&
             items[0]["content"][0]["text"] == bad &&
             (!following || (items[1]["type"] == "function_call" && items[1]["name"] == "read_file" &&
                              items[1]["arguments"] == R"({"path":"a.txt"})"));
    };
    check(correct(output) && correct(expected), label + " responses stream and reply");
  }
}

// Whether `next`'s prompt continues `prev`'s prompt and the generated ids (+ the end of the turn) token for token
bool continues(const TmplModel& m, const std::string& prev, const std::vector<int>& gen, const std::string& next, std::string* why) {
  std::vector<int> want = m.tok.encode(prev);
  want.insert(want.end(), gen.begin(), gen.end());
  want.push_back(m.tok.find("<|im_end|>"));
  const std::vector<int> got = m.tok.encode(next);
  size_t i = 0;
  while (i < want.size() && i < got.size() && want[i] == got[i]) ++i;
  if (i == want.size()) return true;
  std::vector<int> a(want.begin() + long(i), want.begin() + long(std::min(want.size(), i + 12)));
  std::vector<int> b(got.begin() + long(i), got.begin() + long(std::min(got.size(), i + 12)));
  *why = "diverges at token " + std::to_string(i) + " of " + std::to_string(want.size()) + ": live " +
         ojson(m.tok.decode(a)).dump() + " vs next " + ojson(m.tok.decode(b)).dump();
  return false;
}

void anthropic_round_trip(const TmplModel& m, const std::string& tag) {
  // a Claude Code tool loop: the hook output as a mid-conversation system message, thinking with display omitted,
  // keep:all thinking, then the tool result with a reminder, then a final answer and a new question
  ojson body = J(R"({"model": "m", "max_tokens": 32000, "stream": true,
    "system": [{"type": "text", "text": "x-anthropic-billing-header: cc_version=2.1.284.dd4; cc_entrypoint=cli;"},
               {"type": "text", "text": "You are a coding agent."}],
    "tools": [{"name": "Read", "description": "Reads a file", "input_schema": {"type": "object",
               "properties": {"file_path": {"type": "string"}, "limit": {"type": "integer"}}, "required": ["file_path"]}}],
    "thinking": {"type": "adaptive", "display": "omitted"}, "output_config": {"effort": "high"},
    "context_management": {"edits": [{"type": "clear_thinking_20251015", "keep": "all"}]},
    "messages": [{"role": "user", "content": [{"type": "text", "text": "<system-reminder>\nToday is Monday.\n</system-reminder>\n"},
                                              {"type": "text", "text": "What is the value in /tmp/v.txt?"}]},
                 {"role": "system", "content": [{"type": "text", "text": "SessionStart hook additional context: none"}]}]})");
  const MessagesRequest q1 = messages_request(body);
  const std::string p1 = render_chat(*m.tmpl, q1.chat, true);
  std::vector<int> g1;
  const std::string gen1 = "The user wants the value. I'll read the file.\n</think>\n\nLet me read it.\n\n<tool_call>\n"
                           "<function=Read>\n<parameter=file_path>\n/tmp/v.txt\n</parameter>\n<parameter=limit>\n10\n"
                           "</parameter>\n</function>\n</tool_call>";
  auto d1 = generate(m, gen1, true, q1.chat.tools, &g1);
  MessagesStream w1("msg_a", "m", q1.show_thinking);
  auto ev1 = run(w1, d1, finished(d1, int(g1.size())));
  const ojson reply1 = anthropic_reply(ev1);
  check(reply1["content"].size() == 3 && reply1["content"][0]["thinking"] == "" && reply1["content"][2]["input"]["limit"] == 10,
        tag + "anthropic: the streamed reply as Claude Code assembles it (thinking omitted: signature only; integer argument)",
        reply1.dump());
  body["messages"].push_back(reply1);
  body["messages"].push_back(J(R"({"role": "user", "content": [
      {"type": "tool_result", "tool_use_id": "", "content": "1\tvalue: 42\n"},
      {"type": "text", "text": "<system-reminder>\nThe file is short.\n</system-reminder>"}]})"));
  body["messages"].back()["content"][0]["tool_use_id"] = reply1["content"][2]["id"];
  const MessagesRequest q2 = messages_request(body);
  const std::string p2 = render_chat(*m.tmpl, q2.chat, true);
  std::string why;
  check(continues(m, p1, g1, p2, &why), tag + "anthropic: the tool loop's next prompt continues the generated turn token for token", why);
  // the final answer, then a new question: with keep:all thinking (preserve_thinking) the next prompt still continues
  // the live state, reasoning included
  std::vector<int> g2;
  const std::string gen2 = "The file says 42.\n</think>\n\nThe value is 42.";
  auto d2 = generate(m, gen2, true, q2.chat.tools, &g2);
  MessagesStream w2("msg_b", "m", q2.show_thinking);
  body["messages"].push_back(anthropic_reply(run(w2, d2, finished(d2, int(g2.size())))));
  body["messages"].push_back(J(R"({"role": "user", "content": "And doubled?"})"));
  const std::string p3 = render_chat(*m.tmpl, messages_request(body).chat, true);
  check(continues(m, p2, g2, p3, &why), tag + "anthropic: after the final answer, the next question's prompt continues it too (keep:all)", why);
  check(p2.find("<|im_start|>system\nSessionStart hook additional context: none<|im_end|>\n<|im_start|>assistant") != std::string::npos &&
            p2.find("x-anthropic-billing-header") == std::string::npos,
        tag + "anthropic: the hook's system message is a system turn in place; no billing header in the prompt");
}

void responses_round_trip(const TmplModel& m, const std::string& tag, bool drop_content) {
  ResponseStore store;
  ojson input = J(R"([{"type": "message", "role": "developer", "content": [{"type": "input_text", "text": "Use tools."}]},
                      {"type": "message", "role": "user", "content": [{"type": "input_text", "text": "<environment_context>cwd</environment_context>"}]},
                      {"type": "message", "role": "user", "content": [{"type": "input_text", "text": "What is in v.txt?"}]}])");
  const ojson tools = J(R"([{"type": "function", "name": "exec_command", "description": "Runs a command", "strict": false,
                             "parameters": {"type": "object", "properties": {"cmd": {"type": "string"}}, "required": ["cmd"]}},
                            {"type": "custom", "name": "apply_patch", "description": "Edits files",
                             "format": {"type": "grammar", "syntax": "lark", "definition": "start: begin_patch"}}])");
  auto request = [&](const ojson& in) {
    ojson b = {{"model", "m"}, {"instructions", "You are Codex."}, {"stream", true}, {"store", false},
               {"reasoning", {{"summary", "auto"}}}, {"tools", tools}, {"input", in}};
    return responses_request(b, store);
  };
  const ResponsesRequest q1 = request(input);
  const std::string p1 = render_chat(*m.tmpl, q1.chat, true);
  std::vector<int> g1;
  const std::string gen1 = "I'll cat it, then patch.\n</think>\n\n<tool_call>\n<function=exec_command>\n<parameter=cmd>\n"
                           "cat v.txt\n</parameter>\n</function>\n</tool_call>\n<tool_call>\n<function=apply_patch>\n"
                           "<parameter=input>\n*** Begin Patch\n*** Update File: v.txt\n-1\n+2\n*** End Patch\n</parameter>\n"
                           "</function>\n</tool_call>";
  auto d1 = generate(m, gen1, true, q1.chat.tools, &g1);
  ResponsesStream w1(q1, "resp_a", "m", 1);
  auto ev = run(w1, d1, finished(d1, int(g1.size())));
  // Codex keeps the finished items (output_item.done) and sends them back, then the tools' outputs; OpenAI's examples
  // send each call followed by its output
  ojson items = ojson::array(), outputs = ojson::array();
  for (auto& e : ev)
    if (e.name == "response.output_item.done") {
      ojson it = e.data["item"];
      if (drop_content && it["type"] == "reasoning") it.erase("content");  // a client that sends encrypted_content only
      items.push_back(it);
      if (it["type"] == "function_call")
        outputs.push_back({{"type", "function_call_output"}, {"call_id", it["call_id"]}, {"output", "value: 1"}});
      else if (it["type"] == "custom_tool_call")
        outputs.push_back({{"type", "custom_tool_call_output"}, {"call_id", it["call_id"]}, {"output", "Success."}});
      else
        outputs.push_back(nullptr);
    }
  check(items.size() == 3 && items[2]["type"] == "custom_tool_call" &&
            items[2]["input"] == "*** Begin Patch\n*** Update File: v.txt\n-1\n+2\n*** End Patch",
        tag + "responses: the reply's items as Codex keeps them (reasoning, function_call, custom_tool_call)", items.dump());
  ojson codex = input, interleaved = input;
  for (auto& it : items) codex.push_back(it);
  for (auto& o : outputs)
    if (!o.is_null()) codex.push_back(o);
  for (size_t i = 0; i < items.size(); ++i) {
    interleaved.push_back(items[i]);
    if (!outputs[i].is_null()) interleaved.push_back(outputs[i]);
  }
  std::string why;
  for (const auto& [in, order] : {std::make_pair(codex, std::string("calls, then outputs")),
                                  std::make_pair(interleaved, std::string("each call, then its output"))}) {
    const std::string p2 = render_chat(*m.tmpl, request(in).chat, true);
    check(continues(m, p1, g1, p2, &why),
          tag + "responses: the tool loop's next prompt continues the generated turn token for token (" + order +
              (drop_content ? "; reasoning from encrypted_content only)" : ")"), why);
  }
}

// The reasoning memory without a model (this runs in CI): which turn gets which reasoning back, and what it never touches.
void reasoning_memory_unit() {
  using Calls = std::vector<std::pair<std::string, std::string>>;
  const Calls ls = {{"bash", R"({"command":"ls","cwd":"/a"})"}};
  auto turn = [](const char* content, const Calls& calls, const char* args_text = nullptr) {
    ojson tcs = ojson::array();
    for (auto& [name, args] : calls)
      tcs.push_back({{"id", "call_x"}, {"type", "function"},
                     {"function", {{"name", name}, {"arguments", args_text ? ojson(std::string(args_text)) : ojson::parse(args)}}}});
    ojson m = {{"role", "assistant"}, {"content", content}};
    if (!calls.empty()) m["tool_calls"] = tcs;
    return m;
  };
  const ojson sys = J(R"({"role": "system", "content": "S"})");
  const ojson ua = J(R"({"role": "user", "content": "task A"})"), ub = J(R"({"role": "user", "content": "task B"})");
  const ojson tool = J(R"({"role": "tool", "tool_call_id": "call_x", "content": "ok"})");
  auto msgs = [](std::initializer_list<ojson> l) { return ojson(std::vector<ojson>(l)); };
  ReasoningMemory mem;
  // two sessions end a step with the same call and no text: each gets its own reasoning back
  mem.remember(msgs({sys, ua}), "", ls, "thinking of A");
  mem.remember(msgs({sys, ub}), "", ls, "thinking of B");
  ojson a = msgs({sys, ua, turn("", ls), tool}), b = msgs({sys, ub, turn("", ls), tool});
  check(mem.restore(a) == 1 && mem.restore(b) == 1 && a[2]["reasoning_content"] == "thinking of A" &&
            b[2]["reasoning_content"] == "thinking of B",
        "reasoning memory: two conversations with the same turn text each get their own reasoning back");
  ojson c = msgs({sys, J(R"({"role": "user", "content": "task C"})"), turn("", ls), tool});
  check(mem.restore(c) == 0 && !c[2].contains("reasoning_content"), "reasoning memory: the same turn after another history gets nothing");
  // a turn's text with the separators a naive key would use cannot collide with a call
  mem.remember(msgs({sys, ua}), "Done.", {}, "answer reasoning");
  ojson d = msgs({sys, ua, turn("Done.", {})});
  ojson e = msgs({sys, ua, turn("Done.\x01x\x02y", {})});
  check(mem.restore(d) == 1 && mem.restore(e) == 0, "reasoning memory: a final answer is found by its text; other text is not");
  // the client's own reasoning stays; client ids and key order do not matter; arguments come back as written
  ojson f = msgs({sys, ua, turn("", ls), tool});
  f[2]["reasoning_content"] = "client's";
  check(mem.restore(f) == 0 && f[2]["reasoning_content"] == "client's", "reasoning memory: a client's own reasoning is never replaced");
  ojson g = msgs({sys, ua, turn("", ls, R"({"cwd":"/a","command":"ls"})"), tool});
  g[2]["tool_calls"][0]["id"] = "other";
  check(mem.restore(g) == 1 && g[2]["tool_calls"][0]["function"]["arguments"].get<std::string>() == R"({"command":"ls","cwd":"/a"})",
        "reasoning memory: another key order and tool-call id match; the arguments are put back in the model's order");
  ojson g2 = msgs({sys, ua, turn("", ls), tool});
  g2[2]["tool_calls"][0]["function"]["arguments"] = ojson::parse(R"({"cwd":"/a","command":"ls"})");
  check(mem.restore(g2) == 1 && g2[2]["tool_calls"][0]["function"]["arguments"].dump() == R"({"command":"ls","cwd":"/a"})",
        "reasoning memory: arguments sent as an object come back in the model's key order");
  // a client that rewrote an earlier message gets nothing (the old behaviour)
  ojson h = msgs({sys, J(R"j({"role": "user", "content": "task A (edited)"})j"), turn("", ls), tool});
  check(mem.restore(h) == 0, "reasoning memory: a changed earlier message means no match");
  // arguments nested far deeper than any call: no recursion over them, no match
  std::string deep(5000, '[');
  deep += std::string(5000, ']');
  const Calls dc = {{"f", "{\"x\":" + deep + "}"}};
  mem.remember(msgs({sys, ua}), "", dc, "never kept");
  ojson dd = msgs({sys, ua, turn("", dc), tool});
  check(mem.restore(dd) == 0, "reasoning memory: arguments nested too deep are never matched (and never recursed over)");
  // a size mismatch in tool_calls leaves the arguments alone
  ojson k = msgs({sys, ua, turn("", ls), tool});
  k[2]["tool_calls"].push_back(k[2]["tool_calls"][0]);
  check(mem.restore(k) == 0, "reasoning memory: a turn with other calls than the remembered one gets nothing");
  // bounded: the oldest turns go first
  ReasoningMemory small;
  for (size_t i = 0; i < ReasoningMemory::kMaxEntries + 40; ++i)
    small.remember(msgs({sys, J(R"({"role": "user", "content": "q"})"), turn(("t" + std::to_string(i)).c_str(), {})}), "x", {}, "r");
  check(small.size() == ReasoningMemory::kMaxEntries, "reasoning memory: at most 512 turns are kept");
  ReasoningMemory big;
  for (int i = 0; i < 40; ++i) big.remember(msgs({sys, ua}), "turn " + std::to_string(i), {}, std::string(1 << 20, 'r'));
  check(big.size() <= 16 && big.size() >= 14, "reasoning memory: at most 16 MB of reasoning are kept", std::to_string(big.size()));
  // off by the environment
  setenv("NI_REASONING_MEMORY", "0", 1);
  ojson o = msgs({sys, ua, turn("", ls), tool});
  check(mem.restore(o) == 0, "reasoning memory: NI_REASONING_MEMORY=0 puts nothing back");
  ReasoningMemory off;
  off.remember(msgs({sys, ua}), "", ls, "r");
  unsetenv("NI_REASONING_MEMORY");
  check(off.size() == 0, "reasoning memory: NI_REASONING_MEMORY=0 remembers nothing");
}

// A chat-completions client that drops reasoning_content (or names it otherwise) in a tool loop: the template renders
// an empty think block where the live state holds the reasoning, and the next prompt diverges at that turn. With the
// server's reasoning memory the same request renders as the client that echoes it (the prompt continues the generated
// turn token for token); a client's own reasoning is never replaced.
void reasoning_memory(const TmplModel& m, const std::string& tag) {
  const ojson tools = J(R"([{"type": "function", "function": {"name": "f", "description": "d", "parameters": {"type": "object",
    "properties": {"path": {"type": "string"}, "limit": {"type": "integer"}}}}}])");
  ChatRequest q1;
  q1.messages = J(R"([{"role": "system", "content": "S"}, {"role": "user", "content": "Q"}])");
  q1.tools = tools;
  const std::string p1 = render_chat(*m.tmpl, q1, true);
  std::vector<int> g1;
  const std::string gen1 = "I should read the file first, then answer.\n</think>\n\nReading it.\n\n<tool_call>\n<function=f>\n"
                           "<parameter=path>\nsrc/a.py\n</parameter>\n<parameter=limit>\n10\n</parameter>\n</function>\n</tool_call>";
  auto d1 = generate(m, gen1, true, tools, &g1);
  const ChatResult res = finished(d1, int(g1.size()));
  ReasoningMemory mem;
  std::vector<std::pair<std::string, std::string>> calls;
  for (auto& tc : res.tool_calls) calls.emplace_back(tc.name, tc.arguments);
  mem.remember(q1.messages, res.content, calls, res.reasoning);
  ojson tcs = ojson::array();
  for (auto& tc : res.tool_calls)
    tcs.push_back({{"id", tc.id}, {"type", "function"}, {"function", {{"name", tc.name}, {"arguments", tc.arguments}}}});
  const ojson tool = {{"role", "tool"}, {"tool_call_id", res.tool_calls.empty() ? "" : res.tool_calls[0].id}, {"content", "ok"}};
  auto next = [&](const ojson& assistant) {
    ChatRequest q2 = q1;
    q2.messages.push_back(assistant);
    q2.messages.push_back(tool);
    for (auto& mm : q2.messages)  // normalize_messages
      if (mm.contains("tool_calls"))
        for (auto& tc : mm["tool_calls"])
          if (tc["function"]["arguments"].is_string()) tc["function"]["arguments"] = ojson::parse(tc["function"]["arguments"].get<std::string>());
    return q2;
  };
  std::string why;
  ojson plain = {{"role", "assistant"}, {"content", res.content}, {"tool_calls", tcs}};  // no reasoning at all
  ChatRequest q2 = next(plain);
  check(!continues(m, p1, g1, render_chat(*m.tmpl, q2, true), &why),
        tag + "reasoning memory: a client that drops the reasoning diverges at that turn (without the memory)");
  check(res.reasoning.size() > 5 && mem.restore(q2.messages) == 1 && continues(m, p1, g1, render_chat(*m.tmpl, q2, true), &why),
        tag + "reasoning memory: the dropped reasoning is put back, the next prompt continues the generated turn token for token", why);
  // the client re-serialized the arguments (another key order, compact text): the same turn
  ojson reordered = tcs;
  reordered[0]["function"]["arguments"] = R"({"limit":10,"path":"src/a.py"})";
  q2 = next({{"role", "assistant"}, {"content", res.content}, {"tool_calls", reordered}});
  check(mem.restore(q2.messages) == 1 && continues(m, p1, g1, render_chat(*m.tmpl, q2, true), &why),
        tag + "reasoning memory: found again when the client wrote the arguments in another key order", why);
  // reasoning the client sent stays; a turn the server did not write (other content) gets nothing
  ojson own = plain;
  own["reasoning_content"] = "the client's own";
  q2 = next(own);
  check(mem.restore(q2.messages) == 0 && q2.messages[2]["reasoning_content"] == "the client's own",
        tag + "reasoning memory: a client's own reasoning is never replaced");
  ojson other = plain;
  other["content"] = "Something else.";
  q2 = next(other);
  check(mem.restore(q2.messages) == 0 && !q2.messages[2].contains("reasoning_content"),
        tag + "reasoning memory: a turn the server did not write gets no reasoning");
}

// KFlash around prompt lookup (src/model/kflash_wrap.h): the budget verifies the source's drafts until it has measured,
// then only as many as pay for their rows
void kflash_lookup_unit() {
  KfWrap w;
  w.cycle(1), w.cycle(3, 4);
  check(w.cycles == 2 && w.tokens == 4 && w.rows == 5 && w.tokens_per_cycle() == 2.0 && w.source == "none",
        "kflash wrap: counts cycles, tokens and rows");
  check(w.plan(0) == 1 && w.plan(3) == 4, "kflash wrap: with no budget a cycle verifies the source's proposals (none: 1 row, the plain step)");
  {  // through a lookup budget: unmeasured it takes the proposals, rejected ones stop being verified
    KfWrap x;
    x.lookup.emplace(4, 0.6);
    check(x.plan(0) == 1 && x.plan(3) == 4, "kflash wrap: a lookup budget unmeasured takes the proposals");
    for (int i = 0; i < 40; ++i) x.observe(4, 0, 16.0);
    int one = 0;
    for (int i = 0; i < 64; ++i) one += x.plan(4) == 1;
    check(one >= 58 && one < 64, "kflash wrap: rejected proposals are 1 row, bar the periodic probe", std::to_string(one));
  }
  {  // unmeasured: the source's own count, never more than it proposed
    KfLookup b(4, 0.6);
    check(b.pick(0) == 0 && b.pick(3) == 3 && b.pick(9) == 4, "kflash lookup: unmeasured, takes the source's count up to its maximum");
  }
  {  // drafts always accepted: most of them (an extra row at 0.6 steps still pays; the 1% margin keeps a shorter pass on a tie)
    KfLookup b(4, 0.6);
    for (int i = 0; i < 20; ++i) b.observe(4, 4, 11.0);
    int small = 0;
    for (int i = 0; i < 63; ++i) small += b.pick(4) < 3;
    check(small == 0, "kflash lookup: accepted drafts are verified");
  }
  {  // no clock in the choice: the same cycles give the same rows whatever the cycles took
    KfLookup a(4, 0.6), b(4, 0.6);
    bool same = true;
    for (int i = 0; i < 200; ++i) {
      const int da = a.pick(4), db = b.pick(4);
      same = same && da == db;
      const int acc = i % 3 == 0 ? da : 0;
      a.observe(da, acc, 10.0 + i % 7);
      b.observe(db, acc, 3.0 + 40.0 * (i % 5));
    }
    check(same, "kflash lookup: the rows of a cycle do not depend on the time the cycles took");
  }
  {  // drafts never accepted and rows costly: the pending token alone, except the periodic probe
    KfLookup b(4, 0.6);
    for (int i = 0; i < 20; ++i) b.observe(4, 0, 16.0);
    int zero = 0, full = 0;
    for (int i = 0; i < 128; ++i) (b.pick(4) == 0 ? zero : full)++;
    check(zero >= 116 && full >= 4 && full <= 12, "kflash lookup: rejected drafts are skipped, one cycle in 16 probes", std::to_string(full));
  }
  {  // two of four accepted: p(1) = p(2) = 0.97, p(3) = 0.03, so 3 rows (d = 2) win: 2.9 tokens for 2.2 steps, against 1.97 for
     // d = 1 and 3.0 for 3.4 steps at d = 4
    KfLookup b(4, 0.6);
    for (int i = 0; i < 40; ++i) b.observe(4, 2, 11.0);
    const int d = b.pick(4);
    check(d == 2, "kflash lookup: a partly accepted draft is budgeted at the count that pays", std::to_string(d));
  }
  {  // a request's budget starts fresh: the same cycles give the same rows after a request that left it skipping
    KfWrap first, second;
    first.lookup.emplace(4, 0.6);
    for (int i = 0; i < 80; ++i) first.observe(4, 0, 16.0), first.plan(4);
    second.lookup.emplace(4, 0.6);
    KfWrap third;
    third.lookup.emplace(4, 0.6);
    const bool starts_full = second.plan(4) == 5 && third.plan(4) == 5;  // (the source's own count: 4 drafts and the pending row)
    bool same = true;
    for (int i = 0; i < 100; ++i) {
      const int a = second.plan(4), c = third.plan(4);
      same = same && a == c;
      second.observe(a - 1, i % 2 ? a - 1 : 0, 11.0), third.observe(c - 1, i % 2 ? c - 1 : 0, 11.0);
    }
    check(same && starts_full, "kflash lookup: a request's budget is its own: it starts with the source's count");
  }
  {  // the regime changes (prose, then a copy): the budget skipped, then probed, accepted and re-enabled
    KfLookup b(4, 0.6);
    for (int i = 0; i < 40; ++i) b.observe(4, 0, 16.0);
    int back = -1, run = 0;
    for (int i = 0; i < 1000 && back < 0; ++i) {
      const int d = b.pick(4);
      if (d == 0) b.observe(0, 0, 10.0);
      else b.observe(d, d, 11.0);
      run = d >= 1 ? run + 1 : 0;
      if (run >= 4) back = i;
    }
    check(back >= 0 && back <= 400, "kflash lookup: accepted probes re-enable the drafts within 400 cycles", std::to_string(back));
  }
}

// Engine::prefill_history's wait for a quiet server (QuietGate): a request starting or running holds it back, and it
// opens once none started for idle_ms and none is running (two conversations on two slots: the first to finish was
// dropped by the second's next request before)
// #467: a save refused for lack of room, or one that failed while writing, used to be recorded as a save, so a slot whose
// conversation was never written looked saved and another conversation could replace it (its next request then read its
// prompt from the start). A slot counts as saved only when the write of it landed.
void disk_saved_unit() {
  check(!save_landed(SaveOutcome::kNoRoom), "save: no room at all writes nothing: the slot stays unsaved");
  check(!save_landed(SaveOutcome::kWriteFailed), "save: a piece that failed to write is not a save");
  check(!save_landed(SaveOutcome::kEntryFailed), "save: an entry that could not be written is not a save");
  check(save_landed(SaveOutcome::kLanded), "save: a write that landed is a save");
  check(save_landed(SaveOutcome::kNothingToTake), "save: a slot the SSD takes nothing from has nothing to lose");
  // what disk_save_slot and disk_leaving do with each outcome: mark the version saved, and whether to wait before the
  // next attempt (a save that could not be written is not copied again straight away)
  const SaveVerdict no_room = save_verdict(SaveOutcome::kNoRoom);
  check(!no_room.save && no_room.pace_retry, "save verdict: no room leaves the slot unsaved and waits before retrying");
  const SaveVerdict failed = save_verdict(SaveOutcome::kWriteFailed);
  check(!failed.save && failed.pace_retry, "save verdict: a failed write leaves the slot unsaved and waits");
  const SaveVerdict entry = save_verdict(SaveOutcome::kEntryFailed);
  check(!entry.save && entry.pace_retry, "save verdict: a failed entry leaves the slot unsaved and waits");
  const SaveVerdict landed = save_verdict(SaveOutcome::kLanded);
  check(landed.save && !landed.pace_retry, "save verdict: a landed write marks the slot saved");
  const SaveVerdict nothing = save_verdict(SaveOutcome::kNothingToTake);
  check(nothing.save && !nothing.pace_retry, "save verdict: nothing to take marks the slot saved and does not wait");
  check(!skip_retry(false, false, true), "retry: a slot is written when nothing is waiting");
  check(skip_retry(true, true, false), "retry: a cache with no room at all holds every slot back");
  check(skip_retry(true, false, true), "retry: a slot whose own save was refused waits");
  check(!skip_retry(true, false, false), "retry: another slot is written while that one waits");
  check(clear_retry_on_save(true), "retry: a save that landed ends a wait for room in the cache");
  check(!clear_retry_on_save(false), "retry: another slot's save does not end this slot's own wait");
  // the write-behind's pick: one slot whose conversation never fits must not block the others
  check(pick_write(std::vector<WriteCandidate>{{false, false, false, 5}, {false, false, true, 9}}) == 0,
        "write-behind: a slot waiting out a refused save is skipped, the other unsaved slot is written");
  check(pick_write(std::vector<WriteCandidate>{{false, false, false, 5}, {false, false, false, 9}}) == 1,
        "write-behind: the most recently used unsaved slot is written first");
  check(pick_write(std::vector<WriteCandidate>{{false, true, false, 9}, {true, false, false, 8}}) == -1,
        "write-behind: nothing to write when the slots are on the SSD or busy");
  check(safe_to_replace(true, 3, 3, 5000, 64), "guard: a slot already on the SSD is replaced");
  check(!safe_to_replace(true, 4, 3, 5000, 64), "guard: a slot whose save failed is not replaced");
  check(safe_to_replace(true, 4, 3, 50, 64), "guard: a slot shorter than the cache stores is replaced");
  check(safe_to_replace(false, 4, 3, 5000, 64), "guard: no SSD (or one that is off), nothing to lose");
  check(!safe_to_replace(true, 4, 3, 64, 64), "guard: a slot at the cache's minimum length is kept unless its save landed");
}

// #467: the wiring, which the helper tests above cannot see. The store's per-slot refused-version entries are sized when
// the store is built (disk_start passes the slot count); the write-behind's pass -- skip_retry, pick_write, save_verdict,
// as disk_loop applies them -- then tries a slot whose save keeps failing once per retry_ms instead of at every quiet
// spell (~10 s), and the slots behind it are written. A store whose entries were never sized (the shipped bug: no
// entries, every slot reads 0) re-picks the failing slot every spell and writes nothing else, and its retry wait is
// honoured nowhere.
void disk_retry_wiring_unit() {
  check(Engine::disk_wait_selftest(2), "retry wiring: a store built with two slots remembers a refused version per slot");
  check(Engine::disk_wait_selftest(1), "retry wiring: a store built with one slot (--slots 1) round-trips its entry");
  check(Engine::disk_wait_selftest(0), "retry wiring: a store built with no entry reads no refused version");
  // one write-behind pass every 5 s for a minute; slot 0 is the most recently used (so the pick takes it first) and its
  // conversation never fits: every attempt on it fails, the other slots' saves land
  const auto run = [](size_t entries) {
    RefusedVersions refused(entries);
    const double retry_ms = 20000;
    std::vector<uint64_t> version{1, 1, 1}, disk_version{0, 0, 0};
    std::vector<int> attempts{0, 0, 0};
    double refused_until = 0;
    bool refused_all = false;
    for (double t = 0; t <= 60000; t += 5000) {
      std::vector<WriteCandidate> cand(3);
      for (size_t i = 0; i < 3; ++i)
        cand[i] = {false, version[i] == disk_version[i],
                   skip_retry(t < refused_until, refused_all, refused.get(int(i)) == version[i]), 3 - double(i)};
      const int pick = pick_write(cand);
      if (pick < 0) continue;
      ++attempts[size_t(pick)];
      const SaveVerdict v = save_verdict(pick == 0 ? SaveOutcome::kWriteFailed : SaveOutcome::kLanded);
      if (v.save) {
        disk_version[size_t(pick)] = version[size_t(pick)];
        if (clear_retry_on_save(refused_all)) refused_until = 0, refused_all = false;
      } else {
        refused_until = t + retry_ms;
        refused_all = v.cache_full;
        if (!v.cache_full) refused.set(pick, version[size_t(pick)]);
      }
    }
    return attempts;
  };
  const std::vector<int> sized = run(3);
  check(sized[0] == 4, "retry wiring: the failing slot is tried once per retry_ms (4 times in 60 s at 20 s), not every spell");
  check(sized[1] == 1 && sized[2] == 1, "retry wiring: the slots behind a failing one are written while it waits");
  const std::vector<int> unsized = run(0);
  check(unsized[0] == 13, "retry wiring: without sized entries the failing slot is copied at every quiet spell (13 in 60 s)");
  check(unsized[1] == 0 && unsized[2] == 0, "retry wiring: without sized entries the failing slot starves the others");
}

void disk_restore_overlapping_reads_unit() {
  const char* base = getenv("TMPDIR");
  std::string tmpl = std::string(base && *base ? base : "/tmp");
  if (tmpl.back() != '/') tmpl += '/';
  tmpl += "kapitsa-restore-overlap-XXXXXX";
  std::vector<char> dir_buf(tmpl.begin(), tmpl.end());
  dir_buf.push_back(0);
  if (!mkdtemp(dir_buf.data())) {
    check(false, "disk restore overlap: mkdtemp");
    return;
  }
  const std::string root = dir_buf.data();
  struct Cleanup {
    std::string p;
    ~Cleanup() {
      std::error_code ec;
      std::filesystem::remove_all(p, ec);
    }
  } cleanup{root};

  pcache::Store st;
  pcache::Store::Options o;
  o.root = root;
  o.ns = pcache::Hasher().str("overlap-test").done().hex();
  o.about = "test namespace\n";
  o.quota = uint64_t(16) << 20;
  o.test_avail = uint64_t(100) << 30;
  o.test_volume = uint64_t(200) << 30;
  std::string why;
  if (!st.open(o, &why)) {
    check(false, "disk restore overlap: open store", why);
    return;
  }

  auto save = [&](uint64_t seed, const std::vector<size_t>& sizes) {
    struct Saved {
      pcache::Key entry, state;
      std::vector<pcache::Key> blocks;
      std::vector<std::vector<uint8_t>> payloads;
      uint64_t total = 0;
    } out;
    pcache::Entry e;
    e.block_rows = 16;
    for (size_t i = 0; i + 1 < sizes.size(); ++i) {
      for (int t = 0; t < 16; ++t) e.tokens.push_back(int(seed * 100 + i * 16 + t));
      out.blocks.push_back(pcache::Hasher().u64(seed).u64(i + 1).done());
      e.blocks.push_back(out.blocks.back());
    }
    e.fills = {{int(e.tokens.size()), seed}};
    out.state = pcache::Hasher().u64(seed).u64(99).done();
    e.snaps.push_back({int(e.tokens.size()), 0, 0, 0, out.state});
    std::vector<std::pair<pcache::Kind, pcache::Key>> list{{pcache::kState, out.state}};
    for (const auto& k : out.blocks) list.push_back({pcache::kKv, k});
    auto job = st.begin(list);
    for (size_t i = 0; i < sizes.size(); ++i) {
      std::vector<uint8_t> data(sizes[i]);
      for (size_t j = 0; j < data.size(); ++j) data[j] = uint8_t((seed * 31 + i * 17 + j) & 0xff);
      const pcache::Kind k = i == 0 ? pcache::kState : pcache::kKv;
      const pcache::Key key = i == 0 ? out.state : out.blocks[i - 1];
      const bool w = st.write(*job, k, key, i == 0 ? "st" : "kv", data.size(),
                              [&](uint64_t off, uint8_t* dst, size_t n) {
                                memcpy(dst, data.data() + off, n);
                                return true;
                              });
      check(w, "disk restore overlap: write piece");
      out.total += data.size();
      out.payloads.push_back(std::move(data));
    }
    check(st.put(*job, e), "disk restore overlap: put entry");
    const pcache::Hit h = st.lookup(e.tokens.data(), int(e.tokens.size()), int(e.tokens.size()) + 1);
    out.entry = h.entry;
    return out;
  };

  // A: 1 state + 2 KV blocks = 90 KB total; B: 1 state + 2 KV blocks = 250 KB total
  const auto a = save(1, {40000, 20000, 30000});
  const auto b = save(2, {110000, 60000, 80000});
  pcache::Entry ea, eb;
  check(st.pin(a.entry, &ea) && st.pin(b.entry, &eb), "disk restore overlap: pin both entries");

  auto make_pieces = [&](const auto& s, std::vector<std::vector<uint8_t>>& dst) {
    dst.resize(s.payloads.size());
    std::vector<Engine::DiskRestorePiece> p;
    for (size_t i = 0; i < s.payloads.size(); ++i) {
      dst[i].assign(s.payloads[i].size(), 0);
      uint8_t* out = dst[i].data();
      p.push_back({i == 0 ? pcache::kState : pcache::kKv, i == 0 ? s.state : s.blocks[i - 1],
                   i == 0 ? "st" : "kv", s.payloads[i].size(),
                   [out](uint64_t off, const uint8_t* src, size_t n) { memcpy(out + off, src, n); }});
    }
    return p;
  };

  std::vector<std::vector<uint8_t>> dst_a, dst_b;
  const auto pieces_a = make_pieces(a, dst_a), pieces_b = make_pieces(b, dst_b);
  std::mutex mu;
  std::condition_variable cv;
  bool a_mid = false, b_done = false, ok_a = false, ok_b = false;
  uint64_t bytes_a = 0, bytes_b = 0;

  std::thread tb([&] {
    {
      std::unique_lock<std::mutex> lk(mu);
      cv.wait_for(lk, std::chrono::seconds(5), [&] { return a_mid; });
    }
    ok_b = Engine::disk_read_pieces(st, pieces_b, &bytes_b);
    {
      std::lock_guard<std::mutex> lk(mu);
      b_done = true;
    }
    cv.notify_all();
  });

  ok_a = Engine::disk_read_pieces(st, pieces_a, &bytes_a, [&](size_t idx) {
    if (idx != 0) return;
    std::unique_lock<std::mutex> lk(mu);
    a_mid = true;
    cv.notify_all();
    cv.wait_for(lk, std::chrono::seconds(5), [&] { return b_done; });
  });
  tb.join();

  check(ok_a && ok_b, "disk restore overlap: both concurrent restores succeed");
  check(bytes_a == a.total && bytes_b == b.total,
        "disk restore overlap: each restore reports only its own read bytes",
        "got A=" + std::to_string(bytes_a) + " (want " + std::to_string(a.total) + "), B=" +
            std::to_string(bytes_b) + " (want " + std::to_string(b.total) + ")");
  check(st.stats().read >= a.total + b.total && bytes_a != bytes_b,
        "disk restore overlap: shared Store::stats().read saw both while per-restore counts stayed isolated");
  check(dst_a == a.payloads && dst_b == b.payloads, "disk restore overlap: all payloads restored byte-for-byte");

  std::vector<Engine::DiskRestorePiece> bad = pieces_a;
  bad[0].meta = "wrong-meta";
  uint64_t bytes_bad = 12345;
  check(!Engine::disk_read_pieces(st, bad, &bytes_bad) && bytes_bad == 0,
        "disk restore overlap: failed restore clears read_bytes to 0");

  st.unpin(a.entry, ok_a);
  st.unpin(b.entry, ok_b);
  st.clear();
}

void disk_startup_nonblocking_unit() {
  std::mutex mu;
  std::condition_variable cv;
  bool opener_entered = false, release_opener = false;
  bool health_ok = false, opener_released_before_health = false;
  const uint64_t quota = uint64_t(4) << 30;

  const Engine::DiskStartup after = Engine::disk_startup_selftest(
      quota,
      [&] {
        std::unique_lock<std::mutex> lk(mu);
        opener_entered = true;
        cv.notify_all();
        cv.wait_for(lk, std::chrono::seconds(5), [&] { return release_opener; });
      },
      [&](const Engine::DiskStartup& ds) {
        {
          std::unique_lock<std::mutex> lk(mu);
          cv.wait_for(lk, std::chrono::seconds(5), [&] { return opener_entered; });
          opener_released_before_health = release_opener;
        }
        check(ds.enabled && ds.opening && !ds.ready && ds.limit == quota,
              "disk startup nonblocking: pending cache opener reports opening without blocking");

        httplib::Server srv;
        srv.Get("/health", [](const httplib::Request&, httplib::Response& res) {
          res.set_content(R"({"status":"ok"})", "application/json");
        });
        const int port = srv.bind_to_any_port("127.0.0.1");
        check(port > 0, "disk startup nonblocking: bind HTTP server");
        std::thread serving([&] {
          if (port > 0) srv.listen_after_bind();
        });
        if (port > 0) {
          httplib::Client cli("127.0.0.1", port);
          cli.set_connection_timeout(2, 0);
          cli.set_read_timeout(2, 0);
          const auto res = cli.Get("/health");
          health_ok = res && res->status == 200;
        }
        {
          std::lock_guard<std::mutex> lk(mu);
          opener_released_before_health = opener_released_before_health || release_opener;
          release_opener = true;
        }
        cv.notify_all();
        srv.stop();
        if (serving.joinable()) serving.join();
      });

  check(health_ok && !opener_released_before_health,
        "disk startup nonblocking: /health answers 200 before pending cache opener is released");
  check(!after.opening && after.note == "test opener finished",
        "disk startup nonblocking: once opener completes, opening clears");
}

void history_gate_unit() {
  QuietGate g(250, 10, 0);
  check(!g.ready(10, 0, 100), "history gate: 100 ms after the reply it is not yet quiet");
  check(g.ready(10, 0, 250), "history gate: no request for 250 ms and none running: ready");
  check(!g.ready(11, 0, 300), "history gate: another conversation's request started: the quiet time restarts");
  check(!g.ready(11, 0, 549), "history gate: 249 ms after that request it is still not ready");
  check(g.ready(11, 0, 550), "history gate: ready once a request-free idle_ms has passed");
  check(!g.ready(11, 1, 900), "history gate: a request running holds it back however long ago it started");
  check(g.ready(11, 0, 901), "history gate: ready again when it has ended");
  QuietGate z(0, 5, 7);
  check(z.ready(5, 0, 7), "history gate: with no idle time it opens at once on an idle server");
  // the slot a history prefill takes when its own was used meanwhile (--slots 1: the other conversation's)
  check(pick_history_slot({{true, false, false, 5}}) == 0, "history slot: with one slot it takes that one, a continued conversation's");
  check(pick_history_slot({{true, false, false, 5}, {true, false, false, 2}}) == -1,
        "history slot: with several slots all holding continued conversations it gives up");
  check(pick_history_slot({{true, false, false, 5}, {true, false, true, 9}, {true, true, false, 7}}) == 2,
        "history slot: an empty slot is taken before a one-off");
  check(pick_history_slot({{true, false, false, 5}, {true, false, true, 9}, {true, false, true, 3}}) == 2,
        "history slot: of two one-offs the least recently used");
  check(pick_history_slot({{false, true, false, 1}, {true, false, false, 2}}) == -1, "history slot: a busy slot is never taken");
  {  // which older history prefill a newer request of the conversation supersedes
    auto msgs = [](const char* sys, std::initializer_list<const char*> rest) {
      ojson m = ojson::array();
      m.push_back({{"role", "system"}, {"content", sys}});
      int i = 0;
      for (const char* c : rest) m.push_back({{"role", i++ % 2 ? "assistant" : "user"}, {"content", c}});
      return history_message_hashes(m);
    };
    const auto a = msgs("date 1", {"q1"}), a2 = msgs("date 2", {"q1", "answer", "next"});
    check(history_superseded(a, a2), "history stale: the next request of the conversation supersedes it, whatever the system prompt now says");
    check(!history_superseded(a2, a), "history stale: an older request never supersedes a newer one");
    check(!history_superseded(msgs("s", {"q1"}), msgs("s", {"other", "answer", "next"})), "history stale: another conversation does not");
    check(!history_superseded({}, a2), "history stale: no messages supersede nothing");
    // identical first messages (a replay loop): the same prefix, so the older work is obsolete, but a different later turn is not
    check(!history_superseded(msgs("s", {"q1", "x", "y"}), msgs("s", {"q1", "z", "y"})), "history stale: same first message, different turns");
  }
  check(!history_should_yield(10, 10), "history yield: no request since the work began: it goes on");
  check(history_should_yield(10, 11), "history yield: a request arrived: it stops at the chunk boundary");
}

// A float tool argument keeps its text through the Qwen3.5 / Nemotron templates' `| string` (without a model folder: a
// minimal template with their argument line, so CI runs it).
// Engine::disk_lookup's wait for a conversation's SSD copy still being written: bounded by the write and by the prefill
void disk_wait_unit() {
  using namespace disk_wait;
  // 27B/35B scale: 1.5 GB queued at 3 GB/s = 500 ms; 17k rows at 0.5 rows/ms = 34 s: wait
  Decision d = decide(1.5e9, 17000, 3e6, 0.5);
  check(d.wait, "disk wait: a copy that writes in 0.5 s saves 34 s of prefill: waits");
  check(d.limit_ms == kMaxWaitMs, "disk wait: the limit is capped at 3 s");
  // a write slower than the cap would not finish: no wait (it cost +3 s before)
  d = decide(60e9, 17000, 3e6, 0.5);
  check(!d.wait, "disk wait: a copy over 3 s to write is not waited for");
  // the copy saves only a few rows: prefilling them is quicker than the write
  d = decide(0.5e9, 200, 3e6, 10);
  check(!d.wait && d.limit_ms < 30, "disk wait: a copy saving 200 rows (20 ms of prefill) is not waited for");
  // the queue ahead counts: the same copy behind a large one
  check(decide(0.1e9, 8000, 3e6, 3).wait && !decide(20e9, 8000, 3e6, 3).wait,
        "disk wait: bytes queued ahead lengthen the wait");
  // nothing measured yet
  check(!decide(1e8, 500, 0, 0).wait, "disk wait: unmeasured, a short gain is not waited for");
  check(decide(1e8, 4000, 0, 0).wait, "disk wait: unmeasured, a long gain is waited for");
  // first wait after a start: the queued bytes are weighed at the floor write speed (400 MB/s), so 1 GiB (2.7 s) waits
  // but 2.2 GB (5.5 s, over the cap) does not
  check(decide(1.0737e9, 17000, 0, 0).wait && !decide(2.2e9, 17000, 0, 0).wait,
        "disk wait: unmeasured write speed: bounded by the queued bytes at the floor speed");
  check(!decide(1e8, 0, 3e6, 3).wait, "disk wait: nothing saved: no wait");
  // a conversation too large to copy in memory (27B, 16k tokens: 1.5 GB), written before it is replaced: the SSD takes
  // 4 GB/s (0.4 s) against 33 s of prefill: written; a drive at 0.3 GB/s (5 s) is not, nor is a short conversation
  check(decide(1.5e9, 16000, 4e6, 0.5).wait, "disk wait: 1.5 GB at 4 GB/s saves 32 s of prefill: written inline");
  check(!decide(1.5e9, 16000, 0.3e6, 0.5).wait, "disk wait: 1.5 GB at 0.3 GB/s (5 s, over the cap): not written");
  check(!decide(1.5e9, 100, 4e6, 0.5).wait, "disk wait: 1.5 GB for 100 rows (0.2 s of prefill): not written");
}

void template_content_cache_unit() {
  ChatRequest r;
  r.messages = J(R"([{"role":"user","content":[{"type":"text","text":"hello"}]}])");
  const std::string typed = "{% for m in messages %}{% for p in m.content %}{{p.text}}{% endfor %}{% endfor %}";
  const std::string plain = "{% for m in messages %}{{m.content}}{% endfor %}";
  std::optional<minja::chat_template> slot;
  for (int i = 0; i < 4; ++i) {
    slot.emplace(i % 2 ? plain : typed, "", "");
    const std::string text = render_chat(*slot, r, false);
    check(text == "hello", "template content mode: reconstruct at the same address " + std::to_string(i), text);
  }
  for (const char* token : {"bos_token", "eos_token"}) {
    const std::string source = "{% if " + std::string(token) + " == 'typed' %}" + typed + "{% else %}" + plain + "{% endif %}";
    for (bool use_typed : {true, false, true}) {
      const std::string value = use_typed ? "typed" : "plain";
      slot.emplace(source, std::string(token) == "bos_token" ? value : "", std::string(token) == "eos_token" ? value : "");
      const std::string text = render_chat(*slot, r, false);
      check(text == "hello", "template content mode: same source with different " + std::string(token), text);
    }
  }
}

void float_arguments_text() {
  struct Form { const char* name; const char* tail; };  // the end of the real templates' argument line
  const Form forms[] = {{"plain", " else args_value | string %}"},
                        {"no spaces, -%}", " else args_value|string -%}"},
                        {"line break", "\n   else args_value | string %}"}};
  for (const Form& f : forms) {
    const std::string src =
        "{%- for m in messages %}{%- if m.tool_calls %}{%- for tool_call in m.tool_calls %}"
        "{%- if tool_call.function is defined %}{%- set tool_call = tool_call.function %}{%- endif %}"
        "{%- for args_name, args_value in tool_call.arguments|items %}"
        "{%- set args_value = args_value | tojson | safe if args_value is mapping or (args_value is sequence and args_value is not string)" +
        std::string(f.tail) + "{{- '<parameter=' + args_name + '>' + args_value + '</parameter>;' }}{%- endfor %}{%- endfor %}{%- endif %}{%- endfor %}";
    minja::chat_template tmpl(src, "", "");
    ChatRequest r;
    r.messages = J(R"([{"role": "assistant", "content": "", "tool_calls": [{"id": "1", "type": "function", "function": {"name": "f",
      "arguments": {"a": 1.5, "b": 2.0, "c": 0.1, "d": 3, "e": "text", "f": [1.5]}}}]}])");
    const std::string out = render_chat(tmpl, r, false);
    check(out == "<parameter=a>1.5</parameter>;<parameter=b>2.0</parameter>;<parameter=c>0.1</parameter>;<parameter=d>3</parameter>;<parameter=e>text</parameter>;<parameter=f>[1.5]</parameter>;",
          std::string("float arguments: 1.5, 2.0 and 0.1 keep their text through `| string` (") + f.name + ")", out);
  }
  // a template that renders arguments some other way is left alone
  minja::chat_template other("{%- for m in messages %}{%- for t in m.tool_calls %}{{- t.function.arguments | tojson }}{%- endfor %}{%- endfor %}", "", "");
  ChatRequest r;
  r.messages = J(R"([{"role": "assistant", "content": "", "tool_calls": [{"id": "1", "type": "function", "function": {"name": "f", "arguments": {"a": 1.5}}}]}])");
  check(render_chat(other, r, false).find("1.5") != std::string::npos && render_chat(other, r, false).find("1.500000") == std::string::npos, "float arguments: a template without `| string` renders them as before");
}

// preserve_thinking's default (engine.cpp: default_preserve_thinking, #820): a template that has the switch renders earlier
// turns' reasoning once it is on, so the engine turns it on unless the request sets it, false included; a template
// without it is left alone. The two templates are minimal copies of Qwen3.6's and Qwen3.8's condition (no model folder,
// so CI runs it).
void preserve_thinking_default_unit() {
  const std::string head =
      "{%- set ns = namespace(last=messages|length - 1) %}{%- for m in messages %}{%- if m.role == 'user' %}"
      "{%- set ns.last = loop.index0 %}{%- endif %}{%- endfor %}{%- for m in messages %}{%- if m.role == 'assistant' %}"
      "{%- if ";
  const std::string tail = " %}<think>{{ m.reasoning_content }}</think>{%- endif %}{{ m.content }};{%- else %}{{ m.content }};{%- endif %}{%- endfor %}";
  const std::string q36 = head + "(preserve_thinking is defined and preserve_thinking is true) or (loop.index0 > ns.last)" + tail;
  const std::string q38 = head + "preserve_thinking is undefined or preserve_thinking is true or loop.index0 > ns.last" + tail;
  const std::string plain = "{%- for m in messages %}{{ m.content }};{%- endfor %}";
  const std::string kept = "<think>R1</think>A1;";  // the first turn's reasoning, as the templates render it
  auto request = [](const char* kwargs) {
    ChatRequest r;
    r.messages = J(R"([{"role": "user", "content": "Q1"}, {"role": "assistant", "content": "A1", "reasoning_content": "R1"},
      {"role": "user", "content": "Q2"}])");
    if (*kwargs) r.template_kwargs = J(kwargs);
    return r;
  };
  auto rendered = [&](const std::string& src, const ChatRequest& r) {
    minja::chat_template tmpl(src, "", "");
    return render_chat(tmpl, r, false);
  };
  auto has = [&](const std::string& out) { return out.find(kept) != std::string::npos; };

  check(preserve_thinking_template(q36) && preserve_thinking_template(q38) && !preserve_thinking_template(plain),
        "preserve_thinking: a template is recognised by naming the switch");

  // Qwen3.6's condition drops the first turn's reasoning without the flag (the cache miss of #253) and keeps it with it
  ChatRequest bare = request("");
  check(!has(rendered(q36, bare)), "preserve_thinking: Qwen3.6's template drops earlier reasoning when the flag is unset", rendered(q36, bare));
  ChatRequest on = request("");
  default_preserve_thinking(on, true);
  check(on.template_kwargs == J(R"({"preserve_thinking": true})"), "preserve_thinking: the default sets it to true", on.template_kwargs.dump());
  check(has(rendered(q36, on)), "preserve_thinking: with the default, Qwen3.6's template renders earlier reasoning", rendered(q36, on));
  // Qwen3.8's renders it unset already: the default changes nothing there (q27 was token-identical in the #820 replay)
  check(rendered(q38, bare) == rendered(q38, on) && has(rendered(q38, on)),
        "preserve_thinking: Qwen3.8's template renders the same prompt with and without the default", rendered(q38, bare));

  // an explicit false is honoured, and so is an explicit true; other kwargs stay
  ChatRequest off = request(R"({"preserve_thinking": false, "enable_thinking": true})");
  default_preserve_thinking(off, true);
  check(off.template_kwargs == J(R"({"preserve_thinking": false, "enable_thinking": true})"),
        "preserve_thinking: an explicit false is kept", off.template_kwargs.dump());
  check(!has(rendered(q36, off)), "preserve_thinking: an explicit false still drops earlier reasoning", rendered(q36, off));
  ChatRequest yes = request(R"({"preserve_thinking": true})");
  default_preserve_thinking(yes, true);
  check(yes.template_kwargs == J(R"({"preserve_thinking": true})"), "preserve_thinking: an explicit true is kept", yes.template_kwargs.dump());
  ChatRequest other = request(R"({"enable_thinking": false})");
  default_preserve_thinking(other, true);
  check(other.template_kwargs == J(R"({"enable_thinking": false, "preserve_thinking": true})"),
        "preserve_thinking: the default adds to the request's other kwargs", other.template_kwargs.dump());

  // a template without the switch (and the engines that keep their own handling: the default is off for them) is untouched
  ChatRequest none = request("");
  default_preserve_thinking(none, preserve_thinking_template(plain));
  check(none.template_kwargs.is_null() || none.template_kwargs.empty(), "preserve_thinking: a template without the switch gets no kwarg", none.template_kwargs.dump());
  ChatRequest dis = request(R"({"enable_thinking": true})");
  default_preserve_thinking(dis, false);
  check(dis.template_kwargs == J(R"({"enable_thinking": true})"), "preserve_thinking: with the default off the request is untouched", dis.template_kwargs.dump());
}

void thinking_level_unit() {
  ChatRequest r;
  // Non-thinking model
  check(Engine::thinking_level(r, true, false, false).empty(), "thinking level: non-thinking model returns empty");

  // Thinking off cases
  r = ChatRequest{};
  r.effort = "none";
  check(Engine::thinking_level(r, false) == "none", "thinking level: effort none");
  r.effort = "minimal";
  check(Engine::thinking_level(r, false) == "minimal", "thinking level: effort minimal");

  r = ChatRequest{};
  check(Engine::thinking_level(r, false) == "off", "thinking level: think false returns off");
  r.thinking_budget = 0;
  check(Engine::thinking_level(r, false) == "off", "thinking level: budget 0 returns off");

  // Anthropic budget
  r = ChatRequest{};
  r.thinking_budget = 4096;
  check(Engine::thinking_level(r, true) == "budget 4096", "thinking level: Anthropic budget 4096");

  // Template WITH reasoning_effort (e.g. Qwen3.8): low and medium pass through; high, xhigh, max resolve to xhigh
  r = ChatRequest{};
  r.effort = "low";
  check(Engine::thinking_level(r, true, true) == "low", "thinking level: effort template low -> low");
  r.effort = "medium";
  check(Engine::thinking_level(r, true, true) == "medium", "thinking level: effort template medium -> medium");
  for (const char* eff : {"high", "xhigh", "max"}) {
    r.effort = eff;
    check(Engine::thinking_level(r, true, true) == "xhigh", std::string("thinking level: effort template ") + eff + " -> xhigh");
  }
  // Default on template with reasoning_effort is xhigh
  r = ChatRequest{};
  check(Engine::thinking_level(r, true, true) == "xhigh", "thinking level: default reasoning_effort template returns xhigh");

  // template_kwargs reasoning_effort on template with reasoning_effort
  r = ChatRequest{};
  r.template_kwargs["reasoning_effort"] = "low";
  check(Engine::thinking_level(r, true, true) == "low", "thinking level: template_kwargs reasoning_effort low");
  r.template_kwargs["reasoning_effort"] = "medium";
  check(Engine::thinking_level(r, true, true) == "medium", "thinking level: template_kwargs reasoning_effort medium");
  r.template_kwargs["reasoning_effort"] = "max";
  check(Engine::thinking_level(r, true, true) == "xhigh", "thinking level: template_kwargs reasoning_effort max -> xhigh");

  // Template WITHOUT reasoning_effort (binary thinking, e.g. Qwen3.6): any effort resolves to on
  for (const char* eff : {"low", "medium", "high", "xhigh", "max"}) {
    r = ChatRequest{};
    r.effort = eff;
    check(Engine::thinking_level(r, true, false) == "on", std::string("thinking level: binary template ") + eff + " -> on");
  }
  r = ChatRequest{};
  check(Engine::thinking_level(r, true, false) == "on", "thinking level: default binary thinking returns on");

  // ChatResult struct
  ChatResult res;
  res.thinking_level = "low";
  check(res.thinking_level == "low", "ChatResult holds thinking_level");
}

// Qwen 4's efforts (xhigh_high_effort): its template's own effort lines (no model folder, so CI runs it), rendered
// as Engine::render does for every API's effort, against what the template wrote before.
void xhigh_high_effort_unit() {
  const std::string qwen4 = R"(
{%- set enable_thinking = enable_thinking | default(none) -%}
{%- set reasoning_effort = reasoning_effort | default(none) -%}
{%- if reasoning_effort is not none and reasoning_effort not in ('xhigh', 'high', 'low', 'off') -%}
    {{- raise_exception('Unexpected reasoning effort ' ~ reasoning_effort ~ '. Supported efforts are xhigh, high, low and off.') -}}
{%- endif -%}
{%- if enable_thinking is none -%}
    {%- set effort = reasoning_effort if reasoning_effort is not none else 'high' -%}
{%- elif enable_thinking -%}
    {%- if reasoning_effort == 'off' -%}
        {{- raise_exception('Conflicting thinking settings: enable_thinking=true with reasoning_effort=off.') -}}
    {%- endif -%}
    {%- set effort = reasoning_effort if reasoning_effort is not none else 'high' -%}
{%- else -%}
    {%- if reasoning_effort is not none and reasoning_effort != 'off' -%}
        {{- raise_exception('Conflicting thinking settings: enable_thinking=false with reasoning_effort=' ~ reasoning_effort ~ '.') -}}
    {%- endif -%}
    {%- set effort = 'off' -%}
{%- endif -%}
{{- 'Reasoning effort is set to ' + effort + '.' -}})";
  check(xhigh_high_effort_template(qwen4), "qwen4 effort: Qwen 4's template recognised");
  check(!xhigh_high_effort_template("{%- if reasoning_effort not in ('xhigh', 'medium', 'low') -%}"),
        "qwen4 effort: Qwen3.8's (low, medium, xhigh) is not");
  check(!xhigh_high_effort_template("{%- if reasoning_effort not in ('no_think', 'high', 'max') -%}"),
        "qwen4 effort: Hy4-flash's (no_think, high, max) is not");
  check(!xhigh_high_effort_template("{{ 'xhigh' }} {{ 'high' }}"), "qwen4 effort: a template without reasoning_effort is not");

  minja::chat_template tmpl(qwen4, "", "");
  auto rendered = [&](const ChatRequest& r, bool remap) {
    ChatRequest q = r;
    const std::string want = remap ? xhigh_high_effort(r) : "";
    if (!want.empty()) q.template_kwargs["reasoning_effort"] = want;
    try {
      return render_chat(tmpl, q, false);
    } catch (const std::exception& e) {
      return std::string("raised: ") + e.what();
    }
  };
  auto chat = [](const char* e) {
    ojson b = J(R"({"messages": [{"role": "user", "content": "hi"}]})");
    if (e) b["reasoning_effort"] = e;
    return chat_request(b);
  };
  const std::vector<std::pair<const char*, const char*>> want = {
      {"none", "off"}, {"minimal", "off"}, {"low", "low"},     {"medium", "high"},
      {"high", "high"}, {"xhigh", "xhigh"}, {"max", "xhigh"}, {nullptr, "high"}};
  for (const auto& [e, level] : want) {
    const std::string out = rendered(chat(e), true);
    check(out == std::string("Reasoning effort is set to ") + level + ".",
          std::string("qwen4 effort: chat completions ") + (e ? e : "unset") + " renders " + level, out);
  }
  // before: medium raised, and xhigh and max rendered the default
  check(rendered(chat("medium"), false).rfind("raised: Unexpected reasoning effort medium", 0) == 0,
        "qwen4 effort: medium raised without the remap", rendered(chat("medium"), false));
  check(rendered(chat("xhigh"), false) == "Reasoning effort is set to high.", "qwen4 effort: xhigh was the default without it");

  // the Responses and Messages APIs' efforts the same
  ResponseStore store;
  for (const auto& [e, level] : std::vector<std::pair<const char*, const char*>>{{"medium", "high"}, {"xhigh", "xhigh"}}) {
    ojson b = J(R"({"model": "m", "input": "hi"})");
    b["reasoning"] = {{"effort", e}};
    std::string out = rendered(responses_request(b, store).chat, true);
    check(out == std::string("Reasoning effort is set to ") + level + ".", std::string("qwen4 effort: responses ") + e, out);
    b = J(R"({"model": "m", "max_tokens": 10, "thinking": {"type": "adaptive"}, "messages": [{"role": "user", "content": "hi"}]})");
    b["output_config"] = {{"effort", e}};
    out = rendered(messages_request(b).chat, true);
    check(out == std::string("Reasoning effort is set to ") + level + ".", std::string("qwen4 effort: messages ") + e, out);
  }
  ojson b = J(R"({"model": "m", "max_tokens": 10, "thinking": {"type": "disabled"}, "messages": [{"role": "user", "content": "hi"}]})");
  b["output_config"] = {{"effort", "xhigh"}};
  check(rendered(messages_request(b).chat, true) == "Reasoning effort is set to off.", "qwen4 effort: messages thinking disabled stays off");

  // a chat_template_kwargs reasoning_effort goes first: one the template takes is left as it is, medium is high
  ojson k = J(R"({"messages": [{"role": "user", "content": "hi"}], "reasoning_effort": "xhigh",
                  "chat_template_kwargs": {"reasoning_effort": "low"}})");
  check(rendered(chat_request(k), true) == "Reasoning effort is set to low.", "qwen4 effort: the kwargs' low over xhigh");
  k["chat_template_kwargs"]["reasoning_effort"] = "medium";
  check(rendered(chat_request(k), true) == "Reasoning effort is set to high.", "qwen4 effort: the kwargs' medium is high");

  // The level shown: thinking_level's Qwen3.8 rungs, as the request is rendered here
  const auto shown = [](const char* effort, const char* kwarg = nullptr) {
    ChatRequest r;
    if (effort) r.effort = effort;
    if (kwarg) r.template_kwargs["reasoning_effort"] = kwarg;
    return xhigh_high_thinking_level(Engine::thinking_level(r, true, true), r);
  };
  check(shown(nullptr) == "high", "xhigh-high level: default -> high");
  check(shown("low") == "low", "xhigh-high level: low -> low");
  check(shown("medium") == "high", "xhigh-high level: medium -> high");
  check(shown("high") == "high", "xhigh-high level: high -> high");
  check(shown("xhigh") == "xhigh", "xhigh-high level: xhigh -> xhigh");
  check(shown("max") == "xhigh", "xhigh-high level: max -> xhigh");
  check(shown("high", "xhigh") == "xhigh", "xhigh-high level: chat_template_kwargs effort ahead of the request's");
  for (const char* off : {"none", "minimal"}) {
    ChatRequest r;
    r.effort = off;
    check(xhigh_high_thinking_level(Engine::thinking_level(r, false, true), r) == off,
          std::string("xhigh-high level: ") + off + " kept");
  }
  ChatRequest budget;
  budget.thinking_budget = 2048;
  check(xhigh_high_thinking_level(Engine::thinking_level(budget, true, true), budget) == "budget 2048", "xhigh-high level: budget kept");
}

// Tool arguments keep each value's spelling (src/engine/tool_args.h) through the Qwen3.5 / Nemotron templates' `| string`
// (a minimal template with their argument line, no model folder, so CI runs it): what the model wrote (`true`, `null`,
// `2.50`, `[1,2]`, non-ASCII text) is what the next prompt holds, from an OpenAI client that sends the arguments text
// back (also re-spaced), from a Responses client, and from an Anthropic client that sends a parsed input.
void tool_arguments_spelling() {
  using namespace tool_args;
  const std::string src =
      "{%- for m in messages %}{%- if m.tool_calls %}{%- for tool_call in m.tool_calls %}"
      "{%- if tool_call.function is defined %}{%- set tool_call = tool_call.function %}{%- endif %}"
      "{%- for args_name, args_value in tool_call.arguments|items %}"
      "{%- set args_value = args_value | tojson | safe if args_value is mapping or (args_value is sequence and args_value is not string) else args_value | string %}"
      "{{- '<parameter=' + args_name + '>' + args_value + '</parameter>;' }}{%- endfor %}{%- endfor %}{%- endif %}{%- endfor %}";
  minja::chat_template tmpl(src, "", "");
  // the argument text the output parser writes for a call whose values the model spelled like this
  const std::string written =
      "{\"s\":\"text\",\"i\":10,\"t\":true,\"f\":false,\"z\":null,\"n\":2.50,\"e\":1e3,\"a\":[1,2],\"o\":{\"k\":[true,null]},\"u\":[\"caf\xc3\xa9\",1],\"c\":\"caf\xc3\xa9\"}";
  const std::string expect =
      "<parameter=s>text</parameter>;<parameter=i>10</parameter>;<parameter=t>true</parameter>;<parameter=f>false</parameter>;"
      "<parameter=z>null</parameter>;<parameter=n>2.50</parameter>;<parameter=e>1e3</parameter>;<parameter=a>[1,2]</parameter>;"
      "<parameter=o>{\"k\":[true,null]}</parameter>;<parameter=u>[\"caf\xc3\xa9\",1]</parameter>;<parameter=c>caf\xc3\xa9</parameter>;";
  auto render = [&](const ojson& call) {
    ChatRequest r;
    r.messages = ojson::array({{{"role", "assistant"}, {"content", ""}, {"tool_calls", ojson::array({call})}}});
    return render_chat(tmpl, r, false);
  };
  auto first_diff = [](const std::string& a, const std::string& b) {
    size_t i = 0;
    while (i < a.size() && i < b.size() && a[i] == b[i]) ++i;
    return "at " + std::to_string(i) + ": " + a.substr(i, 30) + " / " + b.substr(i, 30);
  };
  {  // the text helpers: the values as written, the object back with them
    const auto raw = raw_values(" { \"a\" : [1,2] , \"b\":true,\"c\" : \"x,}\" , \"d\":{\"k\":\"]\"} } ");
    check(raw.size() == 4 && raw[0].second == "[1,2]" && raw[1].second == "true" && raw[2].second == "\"x,}\"" && raw[3].second == "{\"k\":\"]\"}",
          "tool args: raw_values reads each top-level value's text as written (strings with delimiters, nested values)");
    check(raw_values("[1]").empty() && raw_values("{\"a\":").empty() && raw_values("not json").empty(), "tool args: raw_values of no object is nothing");
    const ojson args = ojson::parse(written);
    check(object_text(args, raw_values(written)) == written, "tool args: object_text with the raw values writes the arguments as written", first_diff(object_text(args, raw_values(written)), written));
    check(object_text(args, {{"n", "2.5000"}}).find("\"n\":2.5000,") != std::string::npos, "tool args: a raw text of the same value is written as it is");
    check(object_text(args, {{"n", "9"}}).find("\"n\":2.5") != std::string::npos, "tool args: a raw text that parses to another value is not used");
  }
  const ojson parsed_args = ojson::parse(written);
  {  // OpenAI chat: the arguments text comes back, the server parses it (normalize_messages) and keeps the spellings
    ojson fn = {{"name", "f"}, {"arguments", parsed_args}};
    note_raw(fn, written);
    const std::string out = render({{"id", "1"}, {"type", "function"}, {"function", fn}});
    check(out == expect, "tool arguments: true, false, null, 2.50, 1e3, [1,2] and non-ASCII text come back as written (OpenAI chat)", first_diff(out, expect));
    check(!fn["arguments"].is_string() && fn.contains("arguments_raw") && !fn["arguments_raw"].contains("i") && !fn["arguments_raw"].contains("s"),
          "tool arguments: strings and integers need no spelling noted");
  }
  {  // a client that re-spaces the text (a JSON pretty-printer): the spelling it sent is the spelling kept
    const std::string spaced = "{\"t\": true, \"a\": [1, 2], \"n\": 2.50, \"z\": null}";
    ojson fn = {{"name", "f"}, {"arguments", ojson::parse(spaced)}};
    note_raw(fn, spaced);
    const std::string out = render({{"id", "1"}, {"type", "function"}, {"function", fn}});
    check(out == "<parameter=t>true</parameter>;<parameter=a>[1, 2]</parameter>;<parameter=n>2.50</parameter>;<parameter=z>null</parameter>;",
          "tool arguments: a re-spaced arguments text is rendered as the client sent it", out);
  }
  {  // Responses: a function_call item's arguments text keeps its spellings the same way
    ResponseStore store;
    ojson body = {{"model", "m"}, {"input", ojson::array({{{"role", "user"}, {"content", "go"}},
                                                           {{"type", "function_call"}, {"call_id", "c1"}, {"name", "f"}, {"arguments", written}},
                                                           {{"type", "function_call_output"}, {"call_id", "c1"}, {"output", "ok"}}})}};
    const ResponsesRequest q = responses_request(body, store);
    std::string out;
    for (auto& m : q.chat.messages)
      if (m.contains("tool_calls")) {
        ChatRequest r;
        r.messages = ojson::array({m});
        out = render_chat(tmpl, r, false);
      }
    check(out == expect, "tool arguments: true, false, null, 2.50, [1,2] and non-ASCII text come back as written (Responses)", first_diff(out, expect));
  }
  {  // an arguments object without spellings (Anthropic's input): JSON's true, false, null and 2.5 for a float; lists the template's
    ojson fn = {{"name", "f"}, {"arguments", ojson::parse(R"({"t":true,"f":false,"z":null,"n":2.5,"a":[1,2],"i":3})")}};
    const std::string out = render({{"id", "1"}, {"type", "function"}, {"function", fn}});
    check(out == "<parameter=t>true</parameter>;<parameter=f>false</parameter>;<parameter=z>null</parameter>;<parameter=n>2.5</parameter>;<parameter=a>[1, 2]</parameter>;<parameter=i>3</parameter>;",
          "tool arguments: a parsed input renders true, false, null and floats as JSON writes them (Anthropic)", out);
  }
  {  // a spelling that no longer matches the value is ignored (a client that edited the arguments), and none reaches the template
    ojson fn = {{"name", "f"}, {"arguments", ojson::parse(R"({"t":false,"n":3})")}, {"arguments_raw", {{"t", "true"}, {"n", "4"}}}};
    const std::string out = render({{"id", "1"}, {"type", "function"}, {"function", fn}});
    check(out == "<parameter=t>false</parameter>;<parameter=n>3</parameter>;", "tool arguments: a spelling of another value is not used", out);
  }
  {  // a template that renders arguments some other way sees no arguments_raw
    minja::chat_template other("{%- for m in messages %}{%- for t in m.tool_calls %}{{- t.function | tojson }}{%- endfor %}{%- endfor %}", "", "");
    ChatRequest r;
    r.messages = J(R"([{"role": "assistant", "content": "", "tool_calls": [{"id": "1", "type": "function", "function": {"name": "f", "arguments": {"a": true}, "arguments_raw": {"a": "true"}}}]}])");
    check(render_chat(other, r, false).find("arguments_raw") == std::string::npos, "tool arguments: the spelling is not part of the call the template sees");
  }
  {  // Anthropic client and the memory: the spellings of what the server generated come back with the turn's reasoning kept by the client
    ReasoningMemory mem;
    const ojson before = J(R"([{"role": "user", "content": "go"}])");
    mem.remember(before, "", {{"f", written}}, "thinking");
    ojson msgs = before;
    msgs.push_back({{"role", "assistant"}, {"content", ""}, {"reasoning_content", "thinking"},
                    {"tool_calls", ojson::array({{{"id", "1"}, {"type", "function"}, {"function", {{"name", "f"}, {"arguments", parsed_args}}}}})}});
    mem.restore(msgs);
    check(msgs[1]["tool_calls"][0]["function"].contains("arguments_raw"), "tool arguments: a turn the server wrote gets its spellings back");
    ChatRequest r;
    r.messages = ojson::array({msgs[1]});
    const std::string out = render_chat(tmpl, r, false);
    check(out == expect, "tool arguments: [1,2] and the rest come back as written for a client that sends parsed input (Anthropic, memory)", first_diff(out, expect));
    // another conversation's identical call is not matched, so no spelling is taken from it
    ojson other = J(R"([{"role": "user", "content": "elsewhere"}])");
    other.push_back({{"role", "assistant"}, {"content", ""}, {"tool_calls", ojson::array({{{"id", "1"}, {"type", "function"}, {"function", {{"name", "f"}, {"arguments", parsed_args}}}}})}});
    mem.restore(other);
    check(!other[1]["tool_calls"][0]["function"].contains("arguments_raw"), "tool arguments: a call after another conversation gets no spelling");
  }
  {  // a turn with no reasoning (thinking off): the spellings are kept anyway, and win over a client's own re-dump of the arguments
    ReasoningMemory mem;
    const ojson before = J(R"([{"role": "user", "content": "go"}])");
    mem.remember(before, "", {{"f", written}}, "");
    ojson msgs = before;
    ojson fn = {{"name", "f"}, {"arguments", parsed_args}, {"arguments_raw", {{"a", "[1, 2]"}, {"t", "True"}}}};  // the client's re-dump
    msgs.push_back({{"role", "assistant"}, {"content", ""}, {"tool_calls", ojson::array({{{"id", "1"}, {"type", "function"}, {"function", fn}}})}});
    check(mem.restore(msgs) == 1 && !msgs[1].contains("reasoning_content"),
          "tool arguments: a turn written without reasoning gets its spellings back and no reasoning");
    ChatRequest r;
    r.messages = ojson::array({msgs[1]});
    const std::string out = render_chat(tmpl, r, false);
    check(out == expect, "tool arguments: the model's spelling wins over a client's re-dump (memory, no reasoning)", first_diff(out, expect));
  }
}

// An OpenAI chat client's tool loop (what `kapitsa serve` is mostly driven by): the reply's tool call goes back as
// arguments text, the server parses it into an object (normalize_messages in src/server/main.cpp) and the template
// writes it again. The parameter the model wrote must come back as the same text, else the next prompt diverges
// inside the call and the cache restarts at the last checkpoint.
void openai_tool_arguments(const TmplModel& m, const std::string& tag) {
  const ojson tools = J(R"([{"type": "function", "function": {"name": "f", "description": "d", "parameters": {"type": "object",
    "properties": {"s": {"type": "string"}, "i": {"type": "integer"}, "n": {"type": "number"}, "b": {"type": "boolean"},
                   "a": {"type": "array"}, "o": {"type": "object"}, "x": {"anyOf": [{"type": "string"}, {"type": "integer"}]}}}}}])");
  struct Case { const char* name; const char* param; const char* value; };
  const Case cases[] = {
      {"string", "s", "src/main.py"},
      {"multi-line string with a leading space", "s", " def f():\n    return 1\n"},
      {"integer", "i", "10"},
      {"negative integer", "i", "-3"},
      {"number 1.5", "n", "1.5"},
      {"number 2.0", "n", "2.0"},
      {"number 0.1", "n", "0.1"},
      {"untyped value 1.5", "x", "1.5"},
      // a boolean as JSON writes it, and as Python does (a model that writes `True` for a boolean keeps it as the text)
      {"boolean true", "b", "true"},
      {"boolean false", "b", "false"},
      {"null", "x", "null"},
      {"number 2.50", "n", "2.50"},
      {"number 1e3", "n", "1e3"},
      {"compact array", "a", "[1,2]"},
      {"compact array of text", "a", "[\"a\",\"b\"]"},
      {"compact object", "o", "{\"k\":[true,null],\"n\":2.50}"},
      {"non-ASCII in an array", "a", "[\"caf\xc3\xa9\",1]"},
      {"boolean True", "b", "True"},
      {"boolean False", "b", "False"},
      {"array", "a", "[\"a\", \"b\"]"},
      {"array of objects", "a", "[{\"k\": \"v\", \"n\": 1}]"},
      {"object", "o", "{\"path\": \"a.py\", \"line\": 3}"},
      {"object with non-ASCII text", "o", "{\"t\": \"caf\xc3\xa9\"}"},
      {"untyped value True", "x", "True"},
      {"untyped value 42", "x", "42"},
      {"untyped text", "x", "hello"},
  };
  for (const Case& c : cases) {
    ChatRequest q1;
    q1.messages = J(R"([{"role": "system", "content": "S"}, {"role": "user", "content": "Q"}])");
    q1.tools = tools;
    const std::string p1 = render_chat(*m.tmpl, q1, true);
    std::vector<int> g1;
    const std::string gen1 = std::string("Let me call it.\n</think>\n\n<tool_call>\n<function=f>\n<parameter=") + c.param +
                             ">\n" + c.value + "\n</parameter>\n</function>\n</tool_call>";
    auto d1 = generate(m, gen1, true, tools, &g1);
    const ChatResult res = finished(d1, int(g1.size()));
    ChatRequest q2 = q1;
    ojson calls = ojson::array();
    for (auto& tc : res.tool_calls)
      calls.push_back({{"id", tc.id}, {"type", "function"}, {"function", {{"name", tc.name}, {"arguments", tc.arguments}}}});
    // as the client sends it back: reasoning too (a client that keeps it), arguments as a string
    q2.messages.push_back({{"role", "assistant"}, {"content", res.content}, {"reasoning_content", res.reasoning},
                           {"tool_calls", calls}});
    q2.messages.push_back({{"role", "tool"}, {"tool_call_id", res.tool_calls.empty() ? "" : res.tool_calls[0].id}, {"content", "ok"}});
    for (auto& mm : q2.messages)  // normalize_messages
      if (mm.contains("tool_calls"))
        for (auto& tc : mm["tool_calls"]) {
          const std::string text = tc["function"]["arguments"].get<std::string>();
          tc["function"]["arguments"] = ojson::parse(text);
          tool_args::note_raw(tc["function"], text);
        }
    std::string why;
    const std::string p2 = render_chat(*m.tmpl, q2, true);
    check(res.tool_calls.size() == 1 && continues(m, p1, g1, p2, &why),
          tag + "openai: a tool call's argument as the model wrote it comes back as the same text (" + c.name + ")", why);
  }
}

// An Anthropic client sends a tool call back as a parsed input: JSON's true, false, null and 1.5 come back as written;
// a spelling JSON does not keep (`[1,2]`, `2.50`) comes back through the memory of what this server generated.
void anthropic_tool_arguments(const TmplModel& m, const std::string& tag) {
  const char* tools = R"([{"name": "f", "description": "d", "input_schema": {"type": "object", "properties": {
    "s": {"type": "string"}, "b": {"type": "boolean"}, "n": {"type": "number"}, "a": {"type": "array"}, "o": {"type": "object"}, "x": {}}}}])";
  struct Case { const char* name; const char* param; const char* value; bool memory; };
  const Case cases[] = {
      {"boolean true", "b", "true", false},
      {"boolean false", "b", "false", false},
      {"null", "x", "null", false},
      {"number 1.5", "n", "1.5", false},
      {"string", "s", "caf\xc3\xa9 text", false},
      {"array [1, 2]", "a", "[1, 2]", false},
      {"number 2.50", "n", "2.50", true},
      {"compact array", "a", "[1,2]", true},
      {"compact object with true and null", "o", "{\"k\":[true,null],\"n\":2.50}", true},
      {"non-ASCII in an array", "a", "[\"caf\xc3\xa9\",1]", true},
  };
  for (const Case& c : cases) {
    ojson body = J(R"({"model": "m", "max_tokens": 1000, "stream": true, "system": "S", "messages": [{"role": "user", "content": "Q"}],
      "thinking": {"type": "adaptive", "display": "omitted"}, "output_config": {"effort": "high"},
      "context_management": {"edits": [{"type": "clear_thinking_20251015", "keep": "all"}]}})");
    body["tools"] = J(tools);
    const MessagesRequest q1 = messages_request(body);
    const std::string p1 = render_chat(*m.tmpl, q1.chat, true);
    std::vector<int> g1;
    const std::string gen1 = std::string("Let me call it.\n</think>\n\n<tool_call>\n<function=f>\n<parameter=") + c.param + ">\n" + c.value +
                             "\n</parameter>\n</function>\n</tool_call>";
    auto d1 = generate(m, gen1, true, q1.chat.tools, &g1);
    const ChatResult res = finished(d1, int(g1.size()));
    MessagesStream w1("msg_a", "m", q1.show_thinking);
    const ojson reply1 = anthropic_reply(run(w1, d1, res));
    body["messages"].push_back(reply1);
    body["messages"].push_back(J(R"({"role": "user", "content": [{"type": "tool_result", "tool_use_id": "", "content": "ok"}]})"));
    body["messages"].back()["content"][0]["tool_use_id"] = reply1["content"].back()["id"];
    MessagesRequest q2 = messages_request(body);
    ReasoningMemory mem;
    std::vector<std::pair<std::string, std::string>> calls;
    for (auto& tc : res.tool_calls) calls.emplace_back(tc.name, tc.arguments);
    mem.remember(q1.chat.messages, res.content, calls, res.reasoning.empty() ? "r" : res.reasoning);
    if (c.memory) mem.restore(q2.chat.messages);
    std::string why;
    const std::string p2 = render_chat(*m.tmpl, q2.chat, true);
    check(res.tool_calls.size() == 1 && continues(m, p1, g1, p2, &why),
          tag + "anthropic: a tool call's argument as the model wrote it comes back as the same text (" + c.name + (c.memory ? ", with the memory)" : ")"), why);
  }
}

void template_checks(const TmplModel& m, const std::string& tag) {
  // a later system message is a system turn in place; images become a note; the template no longer raises
  ChatRequest r;
  r.messages = J(R"([{"role": "system", "content": "S"}, {"role": "user", "content": "Q"},
                     {"role": "assistant", "content": "", "tool_calls": [{"id": "1", "type": "function", "function": {"name": "f", "arguments": {}}}]},
                     {"role": "tool", "tool_call_id": "1", "content": "R"},
                     {"role": "system", "content": "Later."},
                     {"role": "user", "content": [{"type": "text", "text": "Look:"}, {"type": "image_url", "image_url": {"url": "data:image/png;base64,AA"}},
                                                  {"type": "text", "text": "what?"}]}])");
  r.tools = J(R"([{"type": "function", "function": {"name": "f", "parameters": {"type": "object"}}}])");
  std::string p;
  try {
    p = render_chat(*m.tmpl, r, true);
  } catch (const std::exception& e) {
    p = std::string("raised: ") + e.what();
  }
  check(p.find("</tool_response><|im_end|>\n<|im_start|>system\nLater.<|im_end|>\n<|im_start|>user\nLook:\n[image omitted: "
               "this model can't read images]\nwhat?<|im_end|>") != std::string::npos &&
            p.find("<|vision_start|>") == std::string::npos,
        tag + "template: a later system message is a system turn in place; an image is a note", p.substr(p.size() > 400 ? p.size() - 400 : 0));
  // with an image encoder: the image renders as the model's placeholder, without its data
  try {
    p = render_chat(*m.tmpl, r, true, true);
  } catch (const std::exception& e) {
    p = std::string("raised: ") + e.what();
  }
  check(p.find("<|im_start|>user\nLook:<|vision_start|><|image_pad|><|vision_end|>what?<|im_end|>") != std::string::npos &&
            p.find("base64") == std::string::npos,
        tag + "template: with an image encoder, an image is the image placeholder (its data left out)",
        p.substr(p.size() > 400 ? p.size() - 400 : 0));
}

// Read ahead (Engine::draft, POST /v1/draft): what a draft reads is a prefix of the request's prompt once the message
// is sent, token for token, at every point of typing it (so the request continues the state the drafts left), and its
// history part is the text prefill_history reads.
void draft_checks(const TmplModel& m, const std::string& tag) {
  const std::vector<std::string> messages = {
      "Thanks! Now make it handle three numbers, and explain why, in one sentence.",
      "Here is my code:\n\n```python\nclass Stack:\n    def __init__(self):\n        self.items = []\n\n    "
      "def push(self, x):\n        self.items.append(x)\n```\n\nWhat is wrong with it?   ",
      "Numbers: 12345, 3.14159 and 2,718 -- a URL https://example.com/a?b=c&d=e.\n\n\n  Indented.\tTabbed (it's "
      "\"quoted\"), done...",
      "Unicode: café, naïve, 日本語のテキスト, emoji 🙂👍🏽 and Ελληνικά done.",
      "  leading spaces and trailing ones   ",
      "one",
  };
  const std::string answer =
      "Here it is:\n\n```python\ndef add(a, b):\n    return a + b\n```\n\nCall it as `add(2, 3)`.";
  struct Conf {
    const char* name;
    const char* kwargs;
    std::string reasoning;
  };
  const std::vector<Conf> confs = {{"thinking off", R"({"enable_thinking": false})", ""},
                                   {"thinking on", R"({"enable_thinking": true})", "The user wants an add function."},
                                   {"preserve_thinking", R"({"enable_thinking": true, "preserve_thinking": true})",
                                    "The user wants an add function."}};
  auto render = [&](const ChatRequest& q) { return render_chat(*m.tmpl, q, false); };
  for (const Conf& c : confs) {
    ChatRequest r;
    r.messages = J(R"([{"role": "system", "content": "You are a helpful assistant."},
                       {"role": "user", "content": "Write a function that adds two numbers."}])");
    r.template_kwargs = ojson::parse(c.kwargs);
    // prefill_history's text: the conversation up to a placeholder user turn's start
    ChatRequest h = with_answer(r, answer, c.reasoning);
    h.messages.push_back({{"role", "user"}, {"content", "\x01nace-history-marker\x01"}});
    std::string hist = render_chat(*m.tmpl, h, false);
    hist.resize(hist.rfind("<|im_start|>", hist.rfind("\x01nace-history-marker\x01")));
    std::string bad, gap;
    int prefixes = 0;
    for (size_t i = 0; i < messages.size(); ++i) {
      const std::string& msg = messages[i];
      ChatRequest fin = with_answer(r, answer, c.reasoning);
      fin.messages.push_back({{"role", "user"}, {"content", msg}});
      const std::vector<int> want = m.tok.encode(render_chat(*m.tmpl, fin, true));
      for (size_t k = 0; k <= msg.size(); ++k) {
        if (k < msg.size() && (uint8_t(msg[k]) & 0xC0) == 0x80) continue;  // prefixes at character boundaries
        ++prefixes;
        const DraftPrompt dp = draft_prompt(with_answer(r, answer, c.reasoning), msg.substr(0, k), render);
        std::string why;
        int user_at = -1;
        std::vector<int> ids;
        if (dp.user_at == std::string::npos) {
          why = "no user turn";
        } else {
          ids = m.tok.encode(dp.text, dp.user_at, &user_at);
          ids.pop_back();  // the last token is left for the request
          if (dp.text.compare(0, dp.user_at, hist) != 0 || dp.user_at != hist.size()) why = "the history differs";
          else if (user_at != int(m.tok.encode(hist).size())) why = "the user turn's row differs";
          else if (ids.size() > want.size() || !std::equal(ids.begin(), ids.end(), want.begin()))
            why = "not a prefix of the request's prompt";
        }
        if (!why.empty() && bad.size() < 600)
          bad += "message " + std::to_string(i) + " at " + std::to_string(k) + " " + ojson(msg.substr(0, k)).dump() +
                 ": " + why + "; ";
        // the whole message: the request reads its last word and the end of the turn, no more
        if (k == msg.size() && why.empty()) {
          const std::vector<int> word = m.tok.encode(msg.substr(draft_readable(msg).size()));
          const size_t left = want.size() - ids.size();
          if (i == 0 && left > word.size() + 12)
            gap += "message 0 leaves " + std::to_string(left) + " tokens to the request; ";
        }
      }
    }
    check(bad.empty() && gap.empty(),
          tag + "draft (" + c.name + "): each of " + std::to_string(prefixes) +
              " drafts reads a prefix of the request's prompt, after the text prefill_history reads",
          bad + gap);
  }
}

// Which conversation a draft reads ahead in (draft_conversation, POST /v1/draft): the one its prompt_cache_key names,
// not the newest that ended with the same text. CPU only. (#297: a chat and a side request both answered "ready", and
// the drafts warmed the side request's 958 tokens instead of the chat's 2,656.)
void draft_conversation_unit() {
  std::deque<std::shared_ptr<const AnsweredReply>> seen;
  auto add = [&](const std::string& key, const std::string& reply) {
    auto a = std::make_shared<AnsweredReply>();
    a->r.cache_key = key;
    a->content = a->reply = reply;
    seen.push_back(a);
    return a;
  };
  const auto chat = add("chat-1", "ready");
  const auto side = add("side-7", "ready");     // newer, the same text
  const auto bare = add("", "Done.");           // a client that sends no key
  const auto other = add("chat-2", "Sure.");
  check(draft_conversation(seen, "chat-1", "ready") == chat, "draft: the key picks its chat, not a newer reply of the same text");
  check(draft_conversation(seen, "side-7", " ready\n") == side, "draft: the key and the trimmed text pick the side request");
  check(draft_conversation(seen, "", "ready") == side, "draft: no key, the newest reply of that text (as before)");
  check(draft_conversation(seen, "", "Done.") == bare, "draft: no key, a reply sent without one");
  check(draft_conversation(seen, "chat-2", "ready") == nullptr,
        "draft: the key's conversation ends otherwise: none (its last reply is not `after`)");
  check(draft_conversation(seen, "chat-9", "ready") == nullptr, "draft: an unknown key: none, not another chat's");
  check(draft_conversation(seen, "chat-3", "Done.") == nullptr, "draft: a key never picks a reply sent without one");
  (void)other;
}

// The slot a new conversation takes (pick_new_conversation_slot, Engine::pick_slot): with a prompt_cache_key, the slot
// whose conversation that key named, within the rank another slot would be taken from. CPU only. (#956: of four chats,
// one started again on a changed system prompt took the slot of the chat idle longest, and its old conversation kept
// its own.)
void new_conversation_slot_unit() {
  using V = NewConversationSlot;
  // A to D: continued conversations, B idle longest, A used last (its third turn)
  const std::vector<V> four = {{true, 2, "a", false, 9}, {true, 2, "b", false, 3}, {true, 2, "c", false, 5},
                               {true, 2, "d", false, 7}};
  check(pick_new_conversation_slot(four, "a") == 0, "new conversation: A's key takes A's slot, not B's (idle longest)");
  check(pick_new_conversation_slot(four, "") == 1, "new conversation: no key, the least recently used (as before)");
  check(pick_new_conversation_slot(four, "e") == 1, "new conversation: a key no slot holds, the least recently used");
  std::vector<V> unkeyed = four;
  for (V& v : unkeyed) v.key.clear();
  check(pick_new_conversation_slot(unkeyed, "") == 1, "new conversation: \"\" never matches a slot sent without a key");
  std::vector<V> busy = four;
  busy[0].usable = false;
  check(pick_new_conversation_slot(busy, "a") == 1, "new conversation: the key's slot busy: as before");
  // no more is evicted than without the key: an empty slot, then a one-off, go first
  std::vector<V> with_empty = four;
  with_empty.push_back({true, 0, "", false, 1});
  check(pick_new_conversation_slot(with_empty, "a") == 4, "new conversation: an empty slot before the key's");
  std::vector<V> with_one_off = four;
  with_one_off.push_back({true, 1, "x", false, 8});
  check(pick_new_conversation_slot(with_one_off, "a") == 4,
        "new conversation: a one-off before the key's conversation (a title request sent with its chat's key)");
  with_one_off.push_back({true, 1, "a", false, 10});
  check(pick_new_conversation_slot(with_one_off, "a") == 5, "new conversation: of two one-offs the key's");
  // the shared prefix: unchanged without the key, and after it with one
  std::vector<V> prefix = four;
  prefix[2].prefix = true;
  check(pick_new_conversation_slot(prefix, "") == 2, "new conversation: no key, the slot with the shared prefix");
  check(pick_new_conversation_slot(prefix, "a") == 0, "new conversation: the key's slot before a shared prefix");
  prefix[0].prefix = true;
  check(pick_new_conversation_slot(prefix, "a") == 0,
        "new conversation: compacted (the key's slot with the same system prompt) keeps its checkpoint");
  check(pick_new_conversation_slot({{false, 0, "", false, 1}}, "a") == -1, "new conversation: every slot busy: none");
  // by_key: the key chose the slot, so the SSD's entries of that key go first (Engine::disk_replaced)
  bool by = true;
  check(pick_new_conversation_slot(four, "a", &by) == 0 && by, "new conversation: A's key chose A's slot (by_key)");
  by = false;
  check(pick_new_conversation_slot(four, "b", &by) == 1 && by,
        "new conversation: the key's slot is also the least recently used: still by_key");
  check(pick_new_conversation_slot(four, "", &by) == 1 && !by, "new conversation: no key: not by_key");
  check(pick_new_conversation_slot(four, "e", &by) == 1 && !by, "new conversation: a key no slot holds: not by_key");
  check(pick_new_conversation_slot(with_empty, "a", &by) == 4 && !by, "new conversation: an empty slot taken: not by_key");
  check(pick_new_conversation_slot(with_one_off, "a", &by) == 5 && by,
        "new conversation: the key's one-off over another one-off: by_key");
  std::vector<V> one_key = four;
  for (V& v : one_key) v.key = "k";
  check(pick_new_conversation_slot(one_key, "k", &by) == 1 && !by,
        "new conversation: every slot holds the key (one key for everything): not by_key, as without it");
  one_key[2].usable = false, one_key[2].key = "x";
  check(pick_new_conversation_slot(one_key, "k", &by) == 1 && !by,
        "new conversation: only a busy slot holds another key: not by_key");
  std::vector<V> shared = four;
  shared[2].key = "a";
  check(pick_new_conversation_slot(shared, "a", &by) == 2 && by,
        "new conversation: two slots with the key and others without: the key's least recently used, by_key");
  check(pick_new_conversation_slot({{true, 2, "a", false, 1}}, "a", &by) == 0 && !by,
        "new conversation: one slot (nothing to tell it from): not by_key");
}

// The slot a new conversation takes when its prompt does not fit beside the other slots' caches (evicted_prefix_slot,
// Engine::pick_slot): the slot whose cache the memory rule would drop, if it holds a prefix checkpoint the prompt
// shares. CPU only. (An agent's compacted conversation read its system prompt again from row 0: the one-off slot took
// it, and the conversation's cache, with the checkpoint, was dropped to make room.)
void evicted_prefix_slot_unit() {
  using K = KvCacheSlot;
  // slot 0: a one-off (1,024 rows); slot 1: the conversation (56,832 rows), its prefix checkpoint at 13,145
  const std::vector<K> two = {{true, 1024, 0, 9}, {true, 56832, 13145, 5}};
  check(evicted_prefix_slot(two, 0, 30000, 34560) == 1, "evicted prefix: the prompt does not fit beside the cache: its slot");
  check(evicted_prefix_slot(two, 0, 40000, 34560) == -1, "evicted prefix: the prompt fits beside it: the pick (the copy)");
  check(evicted_prefix_slot(two, 0, 33536, 34560) == -1, "evicted prefix: it fits once the pick's own cache is dropped");
  check(evicted_prefix_slot(two, 1, 0, 34560) == -1, "evicted prefix: the pick holds the checkpoint itself");
  check(evicted_prefix_slot(two, 0, 0, 57088) == -1, "evicted prefix: a prompt longer than that cache keeps the pick");
  std::vector<K> none = two;
  none[1].prefix = 0;
  check(evicted_prefix_slot(none, 0, 30000, 34560) == -1, "evicted prefix: no shared checkpoint: the pick");
  std::vector<K> busy = two;
  busy[1].idle = false;
  check(evicted_prefix_slot(busy, 0, 30000, 34560) == -1, "evicted prefix: a busy slot's cache is not dropped: the pick");
  // three slots: the least recently used idle cache goes first, and when it makes the room the checkpoint's slot stays
  const std::vector<K> three = {{true, 0, 0, 9}, {true, 56832, 13145, 5}, {true, 20480, 0, 3}};
  check(evicted_prefix_slot(three, 0, 20000, 34560) == -1, "evicted prefix: an older cache makes the room: the pick");
  check(evicted_prefix_slot(three, 0, 10000, 34560) == 1, "evicted prefix: the older cache is not enough: the slot");
  // two slots share a prefix: the deeper checkpoint among those dropped
  const std::vector<K> deep = {{true, 0, 0, 9}, {true, 40960, 13145, 5}, {true, 40960, 20000, 3}};
  check(evicted_prefix_slot(deep, 0, 0, 34560) == 2, "evicted prefix: only the first cache is dropped: its checkpoint");
  check(evicted_prefix_slot(deep, 0, -10000, 34560) == 2, "evicted prefix: both dropped: the deeper checkpoint");
  check(evicted_prefix_slot(two, -1, 0, 1) == -1 && evicted_prefix_slot(two, 2, 0, 1) == -1, "evicted prefix: no pick");
}

// --dump DIR: the replies of each scenario as the server sends them, for tests/sdk_check.py (the official Python SDKs
// parse them from a fake server): <name>.sse (a stream, with keepalives), <name>.json (a response body), <name>.status
// (an error's)
void dump_cases(const std::string& dir) {
  auto write = [&](const std::string& name, const std::string& text) {
    FILE* f = fopen((dir + "/" + name).c_str(), "wb");
    if (!f) {
      check(false, "dump: can't write " + dir + "/" + name);
      return;
    }
    fwrite(text.data(), 1, text.size(), f);
    fclose(f);
  };
  struct Case {
    std::string name;
    std::vector<ChatDelta> deltas;
    ChatResult res;
  };
  ChatResult stop = result("stop"), tools = result("tool_calls"), length = result("length"), full = result("length"),
             seq = result("stop"), err = result("error");
  full.context_full = true;
  seq.stop_sequence = "STOP";
  err.error = "the engine failed";
  const std::vector<Case> cases = {
      {"text", {content("Hel"), content("lo")}, stop},
      {"reasoning-text", {reasoning("Th"), reasoning("ink."), content("Hi")}, stop},
      {"reasoning-tools", {reasoning("Two reads."), call("call_A", "Read", R"({"file_path":"/a"})"),
                           call("call_B", "Read", R"({"file_path":"/b","limit":5})")}, tools},
      {"custom-tool", {reasoning("Patch."), call("call_P", "apply_patch", R"({"input":"*** Begin Patch\n*** End Patch"})")}, tools},
      {"length", {reasoning("long"), content("cut")}, length},
      {"context-full", {content("cut")}, full},
      {"stop-sequence", {content("abc")}, seq},
      {"error", {}, err},
  };
  ResponseStore store;
  const ResponsesRequest rq = responses_request(J(R"({"model": "m", "input": "hi", "instructions": "I",
      "tools": [{"type": "function", "name": "Read", "parameters": {"type": "object"}},
                {"type": "custom", "name": "apply_patch"}]})"), store);
  for (const auto& c : cases) {
    ChatResult r = c.res;
    for (auto& d : c.deltas) {
      r.reasoning += d.reasoning;
      r.content += d.content;
      for (auto& t : d.tool_calls) r.tool_calls.push_back(t);
    }
    for (bool show : {true, false}) {
      MessagesStream w("msg_" + c.name, "m", show);
      std::string sse = w.begin(r) + w.keepalive();
      for (auto& d : c.deltas) sse += w.delta(d) + (d.content.empty() ? "" : w.keepalive());
      sse += w.end(r);
      write("anthropic-" + c.name + (show ? "" : "-omitted") + ".sse", sse);
      if (c.name != "error") write("anthropic-" + c.name + (show ? "" : "-omitted") + ".json", api::dump(messages_response("msg_" + c.name, "m", r, show)));
    }
    ResponsesStream w(rq, "resp_" + c.name, "m", 1760000000);
    std::string sse = w.begin(r);
    sse += w.keepalive();  // a statement each: keepalive() numbers its event after the ones before it
    for (auto& d : c.deltas) {
      sse += w.delta(d);
      sse += w.keepalive();
    }
    sse += w.end(r);
    write("responses-" + c.name + ".sse", sse);
    if (c.name != "error") write("responses-" + c.name + ".json", api::dump(responses_response(rq, "resp_" + c.name, "m", 1760000000, r)));
    ChatCompletionsStream cw("chatcmpl-" + c.name, "m", 1760000000);
    std::string chat = cw.begin(r);
    chat += cw.keepalive();
    for (auto& d : c.deltas) {
      chat += cw.delta(d);
      chat += cw.keepalive();
    }
    chat += cw.end(r);
    write("chat-" + c.name + ".sse", chat);
    if (c.name == "text") {  // with "return_progress": prompt_progress chunks while the prompt is read
      ChatCompletionsStream pw("chatcmpl-progress", "m", 1760000000);
      std::string sse = pw.begin(r);
      for (int read : {60, 80, 100}) sse += pw.progress({100, 60, read, (read - 60) * 25});
      for (auto& d : c.deltas) sse += pw.delta(d);
      write("chat-progress.sse", sse + pw.end(r));
    }
  }
  ChatResult big = result("error");
  big.prompt_tokens = 140000;
  big.prompt_limit = 131070;
  auto [as, ab] = messages_failure(big);
  write("anthropic-too-long.json", api::dump(ab));
  write("anthropic-too-long.status", std::to_string(as));
  auto [rs, rb] = responses_failure(big);
  write("responses-too-long.json", api::dump(rb));
  write("responses-too-long.status", std::to_string(rs));
  auto [cs, cb] = chat_failure(big);
  write("chat-too-long.json", api::dump(cb));
  write("chat-too-long.status", std::to_string(cs));
  write("anthropic-count.json", api::dump(ojson{{"input_tokens", 1234}}));
}

// The drafter an engine reports (drafter_use / drafter_line, the line `kapitsa bench` records): a loaded drafter's
// folder by name only, and the first reason no drafter model decodes. CPU only: no model, one temporary config.json
// for the plan's named-drafter check.
void drafter_report_unit() {
  auto line = [](const DrafterFacts& f) { return drafter_line(drafter_use(f)); };
  DrafterFacts q;
  q.model_dir = "/Users/me/models/Qwen3.8-27B";
  q.block_path = true;
  q.mtp_depth = 2;
  DrafterFacts f = q;
  f.loaded = q.model_dir + "/dflash2", f.loaded_kind = "DFlash2";
  check(line(f) == "drafter: DFlash2 dflash2 (found in the model's folder)", "a catalog drafter in the model's folder", line(f));
  f.loaded = "/Users/me/models/drafters/Qwen3.8-27B-DFlash2/";
  check(line(f) == "drafter: DFlash2 Qwen3.8-27B-DFlash2 (found beside the model)", "a drafter beside the model", line(f));
  f.loaded = "/Users/me/.cache/nace-infer-models/drafters/Qwen3.8-27B-DFlash", f.loaded_kind = "DFlash";
  check(line(f) == "drafter: DFlash Qwen3.8-27B-DFlash (found in the drafters cache)", "a drafter in the cache, no path",
        line(f));
  f.named = true;
  check(drafter_use(f).reason == "named with --dflash", "a named drafter", drafter_use(f).reason);
  f = q;
  check(line(f) == "drafter: MTP (no matching drafter found, MTP head drafts depth 2)", "none found: MTP", line(f));
  check(drafter_use(f).unused.empty(), "none found: nothing to warn about");
  f.left_out = "/Users/me/models/Qwen3.8-27B/dflash2";
  DrafterUse u = drafter_use(f);
  // the constructor already logs the drafter left out with its GB and token count: the warning would repeat it
  check(u.kind == "MTP" && u.unused.empty() && u.reason.find("dflash2 left out") == 0,
        "a drafter left out: its own line, no second warning", u.reason);
  f = q, f.unsupported = "/Users/me/models/x (old)", f.mtp_depth = 0;
  u = drafter_use(f);
  check(u.kind == "none" && u.unused.empty() && u.reason.find('(') == std::string::npos &&
            u.reason.find("x [old] does not fit") == 0,
        "an unsupported drafter: its own line, no second warning; the reason without parentheses", u.reason);
  f = q, f.off = true, f.spec_off = true, f.mtp_depth = 0, f.left_out = "/a/b";
  u = drafter_use(f);
  check(u.kind == "none" && u.unused.empty() && u.reason == "--spec 0 turns drafting off", "--spec 0: no warning", u.reason);
  f = q, f.off = true;
  check(drafter_use(f).reason == "turned off with --dflash none or NI_DFLASH, MTP head drafts depth 2", "--dflash none",
        drafter_use(f).reason);
  f = q, f.block_path = false, f.named = true, f.mtp_depth = 0, f.self_drafts = "prompt lookup";
  check(line(f) == "drafter: none (this model takes no block drafter, --dflash ignored, prompt lookup only)",
        "no block-drafter path: --dflash ignored, prompt lookup", line(f));
  f = q, f.block_path = false, f.mtp_depth = 0, f.unbound = "/Users/me/models/Qwen3.8-Flash-Next-DFlash2";
  u = drafter_use(f);
  check(u.kind == "none" && u.unused == "Qwen3.8-Flash-Next-DFlash2" &&
            u.reason == "Qwen3.8-Flash-Next-DFlash2 found, but this model takes no block drafter",
        "Flash-Next: a drafter found warns", u.reason);
  // a name typed wrong (the case a person actually hits) is never reported as a find, and nothing is warned about
  f = q, f.block_path = false, f.mtp_depth = 0, f.named = true, f.unbound = "/Users/me/typo/dflash2", f.unbound_missing = true;
  u = drafter_use(f);
  check(u.kind == "none" && u.unused.empty() && u.reason == "dflash2 named with --dflash, but no such folder",
        "Flash-Next: a name that is not on disk is not a find", u.reason);
  f.unbound_missing = false;  // on disk, named, no block drafter binds it: reported and warned, once
  u = drafter_use(f);
  check(u.kind == "none" && u.unused == "dflash2" && u.reason == "dflash2 named with --dflash, but this model takes no block drafter",
        "Flash-Next: a named drafter on disk warns without the found claim", u.reason);
  {  // what plan_load settles for a Flash-Next folder: a named drafter that is not on disk is flagged as such
    char tmpl[] = "/tmp/kap-api-drafter-XXXXXX";
    const char* root = mkdtemp(tmpl);
    check(root != nullptr, "drafter plan: a temporary folder");
    if (root) {
      const std::string dir = std::string(root) + "/flashnext", typo = std::string(root) + "/typo";
      mkdir(dir.c_str(), 0700);
      if (FILE* cf = fopen((dir + "/config.json").c_str(), "w")) {
        fwrite("{\"model_type\": \"qwen4_exp\"}", 1, 27, cf);
        fclose(cf);
      }
      const size_t budget = size_t(40) << 30;
      const LoadPlan a = plan_load(dir, typo, false, 32768, 1, budget, 2048);
      check(a.dflash_unbound == typo && a.dflash_unbound_missing, "a named drafter that is not on disk: flagged",
            a.dflash_unbound);
      const LoadPlan b = plan_load(dir, root, false, 32768, 1, budget, 2048);
      check(b.dflash_unbound == root && !b.dflash_unbound_missing, "a named drafter that is a folder: not flagged",
            b.dflash_unbound);
    }
  }
}

// A folder whose config.json is an architecture Kapitsa does not run is refused by unsupported_model(), the function
// the engine's constructor, model_plan and `kapitsa serve|bench|doctor` all refuse with (issue 447: Gemma 4 fell
// through to the Qwen3.5 loader and aborted in nlohmann instead of a message). CPU only: config.json files, no model.
// A prompt ending in the think tag, with or without a newline, starts the reply inside the reasoning (Qwen 4's template
// ends it with "<think>" and no newline); effort "off" (`<think></think>`), a closed block and text after the tag do not.
void prompt_opens_thinking_unit() {
  check(prompt_opens_thinking("<|im_start|>assistant\n<think>"), "thinking: a prompt ending in <think> (Qwen 4, Hy4-flash) opens it");
  check(prompt_opens_thinking("<|im_start|>assistant\n<think>\n"), "thinking: a prompt ending in <think> and a newline opens it");
  check(prompt_opens_thinking("x<think:opensource>"), "thinking: <think:opensource> opens it");
  check(!prompt_opens_thinking("<|im_start|>assistant\n<think></think>"), "thinking: <think></think> (effort off) does not");
  check(!prompt_opens_thinking("<think>\n\n</think>\n\n"), "thinking: a closed block does not");
  check(!prompt_opens_thinking("<think>x"), "thinking: text after the tag does not");
  check(!prompt_opens_thinking(""), "thinking: an empty prompt does not");
}

// Header-only Qwen4 expert packs. The base model is the same 35B config as the MTP checks below.
void affine_store_plan(const std::string& root, const std::string& cfg) {
  using json = nlohmann::json;
  const std::string base = root + "/expert-plans";
  std::filesystem::create_directory(base);
  std::map<std::string, std::optional<std::string>> saved;
  for (const char* key : {"NI_EXPERT_STORE", "NI_DEQUANT", "NI_REQUANT", "NI_NO_MTP", "NI_PREFIX_CKPT"}) {
    if (const char* v = getenv(key)) saved[key] = v;
    else saved[key] = std::nullopt;
    unsetenv(key);
  }
  auto pack = [&](const std::string& name, const std::string& prefix) {
    json config = json::parse(cfg), h;
    auto& q = config["quantization"];
    q = {{"bits", 8}, {"group_size", 64}};
    size_t off = 0;
    for (int i = 0; i < 40; ++i)
      for (std::string mat : {"gate", "up", "down"}) {
        const int n = mat == "down" ? 2048 : 512, k = mat == "down" ? 512 : 2048;
        const std::string key = prefix + "model.layers." + std::to_string(i) + ".mlp.switch_mlp." + mat + "_proj";
        q[key] = {{"bits", 4}};
        for (std::string part : {".weight", ".scales", ".biases"}) {
          const bool code = part == ".weight";
          const int cols = k / (code ? 8 : 64);
          const size_t end = off + size_t(256) * n * cols * (code ? 4 : 2);
          h[key + part] = {{"dtype", code ? "U32" : "BF16"}, {"shape", {256, n, cols}}, {"data_offsets", {off, end}}};
          off = end;
        }
      }
    const std::string last = "model.layers.39.mlp.switch_mlp.down_proj";
    if (name == "missing") h.erase(prefix + last + ".biases");
    if (name == "cast") h[prefix + last + ".scales"]["dtype"] = "F16";
    if (name == "shape") h[prefix + last + ".weight"]["shape"] = {256, 512, 256};
    if (name == "bytes") h[prefix + last + ".biases"]["data_offsets"][1] = off - 2;
    if (name == "override") q[last] = {{"bits", 8}};
    if (name == "group") q[last] = {{"group_size", 32}};
    if (name == "mode") q[last] = {{"mode", "mxfp4"}};
    // A shared expert and the head's switch_mlp must stay out of the arena.
    h[prefix + "model.layers.0.mlp.shared_expert.gate_proj.weight"] = {{"data_offsets", {off, off + 256}}};
    h["mtp.layers.0.mlp.switch_mlp.gate_proj.weight"] = {{"data_offsets", {off + 256, off + 768}}};
    const std::string dir = base + "/" + name, text = h.dump();
    std::filesystem::create_directory(dir);
    std::ofstream(dir + "/config.json") << config;
    std::ofstream file(dir + "/model.safetensors", std::ios::binary);
    const uint64_t len = text.size();
    file.write(reinterpret_cast<const char*>(&len), 8) << text;
    return dir;
  };
  constexpr size_t slot = 1769472, layer = 256 * slot, all = 40 * layer, table = 40 * 256 * 4;
  const std::string dir = pack("affine", "language_model.");
  const MemPlan m = Qwen4Exp::plan(dir);
  check(m.affine.slot == slot && m.weights == all + 256 && m.mtp == 512, "affine plan: trunk and MTP accounting");
  const size_t start = m.fixed(2) + 8192 * m.kv_per_pos;
  auto plan = [&](size_t budget) { return model_plan(dir, 2048, budget, 32768, 2); };
  check(!plan(start).streamed, "affine plan: exact resident start fits");
  const MemPlan a = plan(start - 1);
  check(a.streamed == all && a.store_all == all && a.store_least == 3 * layer && a.weights == 256 + 3 * layer &&
            a.activations == m.activations + layer + table && !a.group_slots,
        "affine plan: reuse one layer and one slot table when the resident start misses by one byte");
  const size_t need = a.weights + a.mtp + a.activations + 2 * a.slot_state + 8192 * a.kv_per_pos + (size_t(512) << 20);
  check(start_need(dir, {}, 2048, 32768, 2, need - 1).bytes == need &&
            start_need(dir, {}, 2048, 32768, 2, start).bytes == start,
        "affine plan: the startup gate includes the cache floor and the first 8K of KV");
  check(flash_next_model_budget(a, 2, 32768, need) == a.fixed(0) &&
            flash_next_model_budget(a, 2, 65536, start) == start - 2 * a.slot_state - 65536 * a.kv_per_pos,
        "affine plan: reserve the chosen conversation and both slot states without spending the store floor");
  check(!plan(start).streamed, "affine plan: the header cache does not retain a low budget");
  setenv("NI_PREFIX_CKPT", "0", 1);
  const size_t with_tokens = m.slot_state + (32768 + 8) * 4;
  check(a.slot_state == with_tokens + 66912256 && plan(need).slot_state == with_tokens,
        "affine plan: reserve the full token buffer and the third checkpoint only when enabled");
  check(model_plan(dir, 2048, need, 65536).slot_state == with_tokens + 32768 * 4,
        "affine plan: sizing probes update token storage when context grows before slots are chosen");
  unsetenv("NI_PREFIX_CKPT");
  check(Qwen4Exp::plan(pack("canonical", "")).affine.slot == slot, "affine plan: canonical module names");
  for (const char* bad : {"missing", "cast", "shape", "bytes", "override", "group", "mode"})
    check(!Qwen4Exp::plan(pack(bad, "language_model.")).affine.slot, std::string("affine plan: exclude ") + bad);
  const auto whole = Qwen4Exp::split();
  Qwen4Exp::set_split({0, 39, {}});
  check(!plan(need).affine.slot, "affine plan: a split does not reuse the cached whole-model plan");
  Qwen4Exp::set_split(whole);
  for (const char* pin : {"off", "0", "all", "19"}) {
    setenv("NI_EXPERT_STORE", pin, 1);
    check(!plan(start - 1).streamed, std::string("affine plan: resident with ") + pin);
  }
  setenv("NI_EXPERT_STORE", "8", 1);
  const MemPlan p = plan(start);
  check(p.streamed == all && p.store_least == 8000000000 / slot * slot && p.weights == 256 + p.store_least,
        "affine plan: a short pin charges every whole slot even on a roomy Mac");
  check(!p.store_keep && start_need(dir, {}, 2048, 32768, 2, need).bytes == need - a.store_keep + p.store_least - 3 * layer,
        "affine plan: a pin replaces automatic sizing and cannot silently shrink to the floor");
  for (const char* key : {"NI_DEQUANT", "NI_REQUANT"}) {
    setenv(key, "1", 1);
    check(!plan(start - 1).streamed, std::string("affine plan: exclude ") + key);
    unsetenv(key);
  }
  setenv("NI_EXPERT_STORE", "1", 1);
  FatalRecovery recover;
  std::string why;
  try {
    plan(start);
  } catch (const FatalError& e) {
    why = e.what();
  }
  check(why.find("1358954496") != std::string::npos, "affine plan: refuse a pin below the three-layer floor", why);
  for (const auto& [k, v] : saved) {
    if (v) setenv(k.c_str(), v->c_str(), 1);
    else unsetenv(k.c_str());
  }
  std::filesystem::remove_all(base);
}

void unsupported_model_unit() {
  char tmpl[] = "/tmp/kap-api-unsupported-XXXXXX";
  const char* root = mkdtemp(tmpl);
  check(root != nullptr, "unsupported_model: a temporary folder for the config.json files");
  if (!root) return;
  auto folder = [&](const std::string& name, const std::string& config) {
    const std::string dir = std::string(root) + "/" + name;
    mkdir(dir.c_str(), 0700);
    if (FILE* f = fopen((dir + "/config.json").c_str(), "w")) {
      fwrite(config.data(), 1, config.size(), f);
      fclose(f);
    }
    return dir;
  };
  auto refused = [&](const std::string& dir) { return unsupported_model(dir); };
  // the reporter's config.json (mlx-community/gemma-4-26B-A4B-it-qat-q4_0-mlx-aligned), cut to what is read
  const std::string gemma = refused(folder("gemma4", R"({"architectures": ["Gemma4ForConditionalGeneration"],
      "model_type": "gemma4", "text_config": {"model_type": "gemma4_text", "hidden_size": 2816,
      "num_hidden_layers": 30, "num_attention_heads": 16, "vocab_size": 262144},
      "quantization": {"group_size": 32, "bits": 4, "mode": "affine"}})"));
  check(gemma.find("is a gemma4 model") != std::string::npos && gemma.find("qwen3_5") != std::string::npos &&
            gemma.find("nemotron_h") != std::string::npos && gemma.find("flint") != std::string::npos &&
            gemma.find("clover_moe") != std::string::npos,
        "unsupported_model: another architecture is named by its model_type, with the ones Kapitsa runs");
  // a Flint folder is accepted, unless NI_KV_I8 asks for int8 KV rows (#1257): the refusal comes here, before an engine
  // is built or released, so a model switch leaves the old model up
  {
    const std::string flint = folder("flint", R"({"model_type": "flint"})");
    const char* old = getenv("NI_KV_I8");
    const std::string saved = old ? old : "";
    unsetenv("NI_KV_I8");
    check(refused(flint).empty(), "unsupported_model: a flint config is not refused without NI_KV_I8");
    setenv("NI_KV_I8", "0", 1);
    check(refused(flint).empty(), "unsupported_model: a flint config is not refused with NI_KV_I8=0");
    setenv("NI_KV_I8", "1", 1);
    check(refused(flint) == "int8 KV cache isn't supported with Flint models yet; unset NI_KV_I8",
          "unsupported_model: a flint config is refused with NI_KV_I8=1, with the one message");
    check(refused(folder("qwen35i8", R"({"model_type": "qwen3_5"})")).empty(),
          "unsupported_model: a qwen3_5 config is not refused with NI_KV_I8=1");
    if (old) setenv("NI_KV_I8", saved.c_str(), 1);
    else unsetenv("NI_KV_I8");
  }
  // the Qwen3.5 family is accepted by its model_type, and by the hybrid's shape when the config names none
  check(refused(folder("qwen35", R"({"model_type": "qwen3_5"})")).empty(),
        "unsupported_model: a qwen3_5 config is not refused");
  check(refused(folder("qwen35moe", R"({"model_type": "qwen3_5_moe"})")).empty(),
        "unsupported_model: a qwen3_5_moe config is not refused");
  check(refused(folder("qwen35text", R"({"text_config": {"model_type": "qwen3_5_moe_text"}})")).empty(),
        "unsupported_model: a qwen3_5_moe_text text_config is not refused");
  check(refused(folder("hybrid", R"({"linear_num_value_heads": 8, "num_hidden_layers": 4})")).empty(),
        "unsupported_model: a config with no model_type and the hybrid's shape is not refused");
  // a noncausal Qwen3.5 pack (Drex Max) is refused with a message naming kapitsa-systemone, wherever causal is read from;
  // an explicit causal=true is not refused
  for (const char* cfg : {R"({"model_type": "qwen3_5", "causal": false})",
                          R"({"text_config": {"model_type": "qwen3_5_text", "causal": false}})"}) {
    const std::string nc = refused(folder("noncausal", cfg));
    check(nc.find("noncausal") != std::string::npos && nc.find("kapitsa-systemone --model ") != std::string::npos,
          "unsupported_model: a noncausal Qwen3.5 pack is refused, pointing to kapitsa-systemone");
  }
  check(refused(folder("causal", R"({"model_type": "qwen3_5", "causal": true})")).empty(),
        "unsupported_model: an explicit causal=true is not refused");
  check(refused(folder("clover", R"({"model_type": "clover_moe"})")).empty(),
        "unsupported_model: a clover_moe config (DiffuSpace's Clover) is not refused");
  check(refused(folder("inkling2", R"({"model_type": "inkling2_loop"})")).empty(),
        "unsupported_model: an inkling2_loop config is not refused");
  // Unsupported quantization is refused from config.json alone, before any weight is read. 5-bit group 128 now
  // normalizes to group 64; keep 6-bit group 128 for the refusal. Header-only folders: no safetensors at all.
  const std::string text = R"("model_type": "qwen3_5_moe", "text_config": {"model_type": "qwen3_5_moe_text"})";
  auto quantized = [&](const std::string& name, const std::string& q) {
    return refused(folder(name, "{" + text + ", \"quantization\": " + q + "}"));
  };
  const std::string g128 = quantized("q6g128", R"({"group_size": 64, "bits": 4, "mode": "affine",
      "language_model.model.layers.0.linear_attn.out_proj": {"group_size": 128, "bits": 6},
      "language_model.model.layers.1.linear_attn.out_proj": {"group_size": 128, "bits": 6},
      "language_model.model.layers.2.mlp.gate": {"group_size": 64, "bits": 8}})");
  check(g128.find("2 modules in 6-bit group 128") != std::string::npos &&
            g128.find("language_model.model.layers.0.linear_attn.out_proj") != std::string::npos &&
            g128.find("4-bit group 32") != std::string::npos && g128.find("q6g128: its config.json") != std::string::npos,
        "unsupported_model: a per-module 6-bit group-128 override is refused up front, naming it and what is supported");
  check(quantized("q5default", R"({"group_size": 128, "bits": 5})").empty(),
        "unsupported_model: a 5-bit group-128 default is accepted for normalization to group 64");
  check(quantized("q4default", R"({"group_size": 128, "bits": 4})").find("1 module in 4-bit group 128 (the default)") !=
            std::string::npos,
        "unsupported_model: an unsupported default format is refused");
  check(quantized("supported", R"({"group_size": 64, "bits": 4, "a.b": {"group_size": 32, "bits": 4},
                    "c.d": {"group_size": 64, "bits": 6}, "e.f": {"group_size": 128, "bits": 8}, "g.h": false,
                    "i.j": {"group_size": 256, "bits": 3, "mode": "iq3_s"}, "k.l": {"bits": 2, "mode": "q2_0"},
                    "m.n": {"group_size": 128, "bits": 5}})")
            .empty(),
        "unsupported_model: 4-bit g32, 6-bit g64, 5/8-bit g128, IQ and Q2_0 entries and an unquantized module are not refused");
  // A head left out says so at load, naming why, never silently: the MTP modules' formats are read from config.json before any
  // weight is (a 4-bit group-128 head of a Qwen 4 pack would otherwise end the load in qlin, after the read)
  {
    const auto mtp = [&](const std::string& name, const std::string& q) {
      return unreadable_mtp_format(folder(name, "{\"model_type\": \"qwen4_moe\", \"quantization\": " + q + "}"));
    };
    const std::string m = "mtp.layers.0.mlp.switch_mlp.";
    const std::string one = mtp("mtpg128", "{\"group_size\": 64, \"bits\": 4, \"" + m + "down_proj\": {\"group_size\": 128, \"bits\": 4}}");
    check(one == m + "down_proj is 4-bit group 128, a format Kapitsa has no kernels for",
          "mtp warning: a 4-bit group-128 head module is named with its format, before any weight is read", one);
    check(mtp_off_warning(one) == "warning: MTP head not loaded (" + m + "down_proj is 4-bit group 128, a format Kapitsa has no kernels for); MTP drafting is off",
          "mtp warning: the load line names the reason and says MTP drafting is off");
    const std::string three = mtp("mtpg128x3", "{\"group_size\": 64, \"bits\": 4, \"" + m + "gate_proj\": {\"group_size\": 128, \"bits\": 4}, \"" + m +
                                                 "up_proj\": {\"group_size\": 128, \"bits\": 4}, \"language_model.mtp.layers.0.self_attn.q_proj\": {\"group_size\": 128, \"bits\": 4}}");
    check(three.find(" is 4-bit group 128, a format Kapitsa has no kernels for (2 more MTP modules too)") != std::string::npos,
          "mtp warning: the others are counted (mtp.* and language_model.mtp.*)", three);
    check(mtp("mtpok", "{\"group_size\": 64, \"bits\": 4, \"" + m + "down_proj\": {\"group_size\": 64, \"bits\": 8}, \"" + m +
                       "up_proj\": {\"group_size\": 32, \"bits\": 4}}").empty(),
          "mtp warning: a head in 8-bit g64 and 4-bit g32 is readable: no warning");
    check(mtp("mtptrunk", "{\"group_size\": 64, \"bits\": 4, \"language_model.model.layers.0.mlp.switch_mlp.down_proj\": {\"group_size\": 128, \"bits\": 4}}").empty(),
          "mtp warning: a trunk module in g128 is the trunk check's, not the head's");
    check(mtp("mtpmode", "{\"group_size\": 64, \"bits\": 4, \"mtp.fc\": {\"mode\": \"nvfp4\", \"bits\": 4, \"group_size\": 16}}").find("\"nvfp4\" mode") != std::string::npos,
          "mtp warning: a head module in a mode with no loader is named too");
    check(unreadable_mtp_format(folder("mtpnone", "{\"model_type\": \"qwen4_moe\"}")).empty(), "mtp warning: a config with no quantization has nothing to warn about");
  }
  // The memory plan and the weight filters ask the same question as the warning: an unreadable head is not planned, so a Mac
  // that fits the trunk is not refused for the head's bytes (NI_NO_MTP, the user's own choice, leaves it out silently).
  // A header-only safetensors file: the plan reads headers, never weights.
  {
    const std::string cfg = R"CFG({"architectures":["Qwen4MoeForConditionalGeneration"],"image_token_id":248056,"language_model_only":false,"model_type":"qwen4_moe","text_config":{"attention_bias":false,"attention_dropout":0.0,"bos_token_id":248044,"dtype":"bfloat16","eos_token_id":248044,"full_attention_interval":4,"hc_count":4,"hc_lowrank":256,"head_dim":256,"heads_per_ngram":8,"hidden_act":"silu","hidden_size":2048,"indexer_budget":2048,"indexer_compress_ratio":4,"indexer_head_dim":128,"indexer_kv_heads":1,"indexer_n_heads":4,"initializer_range":0.02,"layer_types":["linear_attention","linear_attention","linear_attention","full_attention","linear_attention","linear_attention","linear_attention","full_attention","linear_attention","linear_attention","linear_attention","full_attention","linear_attention","linear_attention","linear_attention","full_attention","linear_attention","linear_attention","linear_attention","full_attention","linear_attention","linear_attention","linear_attention","full_attention","linear_attention","linear_attention","linear_attention","full_attention","linear_attention","linear_attention","linear_attention","full_attention","linear_attention","linear_attention","linear_attention","full_attention","linear_attention","linear_attention","linear_attention","full_attention"],"linear_conv_kernel_dim":4,"linear_key_head_dim":128,"linear_num_key_heads":16,"linear_num_value_heads":32,"linear_value_head_dim":128,"make_ngram_vocab_size_divisible_by":512,"mamba_ssm_dtype":"float32","max_position_embeddings":1048576,"model_type":"qwen4_moe_text","moe_intermediate_size":512,"mtp":{"hybrid":true,"layer_types":["full_attention"],"mtp_use_hidden_state_from_layer":null,"num_hidden_layers":1,"rope_theta":10000000},"mtp_num_hidden_layers":1,"mtp_use_dedicated_embeddings":false,"ngram_size":3,"ngram_vocab_size_base":10000000,"num_attention_heads":16,"num_experts":256,"num_experts_per_tok":8,"num_hidden_layers":40,"num_key_value_heads":2,"output_gate_type":"sigmoid","output_router_logits":false,"pad_token_id":null,"partial_rotary_factor":0.25,"ple_conv_kernel_size":4,"ple_embed_dim":2048,"ple_layer_ids":[2],"rms_norm_eps":1e-06,"rope_parameters":{"mrope_interleaved":true,"mrope_section":[11,11,10],"partial_rotary_factor":0.25,"rope_theta":10000000,"rope_type":"default"},"router_aux_loss_coef":0.001,"shared_expert_intermediate_size":512,"split_ngram_parts":128,"tie_word_embeddings":false,"use_cache":true,"vocab_size":248320,"ple_storage":{"manifest":"ple_manifest.json","cache_rows":0}},"tie_word_embeddings":false,"transformers_version":"5.26.0.dev0","video_token_id":248057,"vision_config":{"deepstack_visual_indexes":[],"depth":27,"hidden_act":"gelu_pytorch_tanh","hidden_size":1152,"in_channels":3,"initializer_range":0.02,"intermediate_size":4304,"model_type":"qwen4_moe_vision","num_heads":16,"num_position_embeddings":2304,"out_hidden_size":2048,"patch_size":16,"spatial_merge_size":2,"temporal_patch_size":2},"vision_end_token_id":248054,"vision_start_token_id":248053})CFG";
    const auto plan_mtp = [&](const std::string& name, const std::string& q) {
      const std::string dir = folder(name, cfg.substr(0, cfg.size() - 1) + ",\"quantization\":" + q + "}");
      const std::string hdr =
          R"({"language_model.model.layers.0.self_attn.q_proj.weight":{"dtype":"U32","shape":[1],"data_offsets":[0,4096]},)"
          R"("mtp.layers.0.mlp.gate.weight":{"dtype":"U32","shape":[1],"data_offsets":[4096,8192]}})";
      if (FILE* f = fopen((dir + "/model.safetensors").c_str(), "wb")) {
        const uint64_t n = hdr.size();
        fwrite(&n, 8, 1, f);
        fwrite(hdr.data(), 1, hdr.size(), f);
        fclose(f);
      }
      return Qwen4Exp::plan(dir).mtp;
    };
    const std::string g64 = "{\"group_size\":64,\"bits\":4,\"mode\":\"affine\"}";
    const std::string g128 = "{\"group_size\":64,\"bits\":4,\"mode\":\"affine\",\"mtp.layers.0.mlp.gate\":{\"group_size\":128,\"bits\":4}}";
    unsetenv("NI_NO_MTP");
    check(plan_mtp("planmtp", g64) == 4096, "mtp plan: a readable head's tensors are planned");
    check(plan_mtp("planmtp128", g128) == 0, "mtp plan: a head in 4-bit group 128 is not planned (it is not loaded either)");
    setenv("NI_NO_MTP", "1", 1);
    check(plan_mtp("planmtpoff", g64) == 0, "mtp plan: NI_NO_MTP leaves the head out of the plan");
    unsetenv("NI_NO_MTP");
    affine_store_plan(root, cfg);
  }
  // A Qwen 4 pack (qwen4_moe / qwen4_exp, read with Qwen35's qlin) is refused for its quantization before its weights are
  // read, as the Qwen3.5 family is: one 4-bit group-128 expert module is enough (the staged Qwen4-35B-A3B g128 pack, whose
  // load died in qlin after 20 GB). The config is Flash-Next's text_config (src/model/qwen4_config).
  {
    nlohmann::json t4 = nlohmann::json::parse(R"({"attention_bias": false, "full_attention_interval": 4, "hc_count": 4,
      "hc_lowrank": 320, "head_dim": 256, "heads_per_ngram": 8, "hidden_act": "silu", "hidden_size": 2560,
      "indexer_budget": 2048, "indexer_compress_ratio": 4, "indexer_head_dim": 128, "indexer_kv_heads": 1,
      "indexer_n_heads": 4, "linear_conv_kernel_dim": 4, "linear_key_head_dim": 128, "linear_num_key_heads": 16,
      "linear_num_value_heads": 48, "linear_value_head_dim": 128, "make_ngram_vocab_size_divisible_by": 128,
      "max_position_embeddings": 262144, "model_type": "qwen4_exp_text", "moe_intermediate_size": 640,
      "mtp": {"hybrid": true, "layer_types": ["full_attention"], "mtp_use_hidden_state_from_layer": null,
      "num_hidden_layers": 1, "rope_theta": 10000000}, "mtp_num_hidden_layers": 1, "mtp_use_dedicated_embeddings": false,
      "ngram_size": 3, "ngram_vocab_size_base": 20000000, "num_attention_heads": 24, "num_experts": 512,
      "num_experts_per_tok": 10, "num_hidden_layers": 48, "num_key_value_heads": 2, "output_gate_type": "sigmoid",
      "partial_rotary_factor": 0.25, "ple_conv_kernel_size": 4, "ple_embed_dim": 2560, "ple_layer_ids": [2],
      "rms_norm_eps": 1e-06, "rope_parameters": {"mrope_interleaved": true, "mrope_section": [11, 11, 10],
      "partial_rotary_factor": 0.25, "rope_theta": 10000000, "rope_type": "default"},
      "shared_expert_intermediate_size": 640, "split_ngram_parts": 128, "tie_word_embeddings": false,
      "vocab_size": 248320})");
    t4["layer_types"] = nlohmann::json::array();
    for (int i = 0; i < 48; ++i) t4["layer_types"].push_back(i % 4 == 3 ? "full_attention" : "linear_attention");
    const auto quantized4 = [&](const std::string& name, const nlohmann::json& q) {
      nlohmann::json c = {{"architectures", {"Qwen4ExpForConditionalGeneration"}}, {"model_type", "qwen4_exp"},
                          {"language_model_only", false}, {"tie_word_embeddings", false}, {"text_config", t4}};
      if (!q.is_null()) c["quantization"] = q;
      return refused(folder(name, c.dump()));
    };
    const std::string e = "language_model.model.layers.0.mlp.switch_mlp.";
    const std::string g128_4 = quantized4("q4g128", {{"group_size", 64}, {"bits", 8}, {e + "gate_proj", {{"group_size", 128}, {"bits", 4}}},
                                                       {e + "up_proj", {{"group_size", 128}, {"bits", 4}}},
                                                       {e + "down_proj", {{"group_size", 128}, {"bits", 4}}}});
    check(g128_4.find("3 modules in 4-bit group 128") != std::string::npos && g128_4.find(e + "down_proj") != std::string::npos && /* keys are read in sorted order */
              g128_4.find("q4g128: its config.json") != std::string::npos,
          "unsupported_model: a qwen4 pack with 4-bit group-128 experts is refused up front, naming the first module", g128_4);
    check(quantized4("q4g128one", {{"group_size", 64}, {"bits", 4}, {e + "down_proj", {{"group_size", 128}, {"bits", 4}}}})
                  .find("1 module in 4-bit group 128") != std::string::npos,
          "unsupported_model: one 4-bit group-128 expert module of a qwen4 pack is enough");
    check(quantized4("q4ok", {{"group_size", 64}, {"bits", 8}, {e + "gate_proj", {{"group_size", 64}, {"bits", 4}}},
                               {"language_model.model.layers.1.ple.ple_embedding.ngram_embedding.shards.0", {{"group_size", 32}, {"bits", 4}}},
                               {e + "up_proj", {{"mode", "q2_0"}, {"bits", 2}, {"group_size", 64}}}})
              .empty(),
          "unsupported_model: a qwen4 pack of 8-bit g64, 4-bit g64, 4-bit g32 and q2_0 modules is not refused");
    check(quantized4("q4mtp", {{"group_size", 64}, {"bits", 4}, {"mtp.layers.0.mlp.switch_mlp.gate_proj", {{"group_size", 128}, {"bits", 4}}}}).empty(),
          "unsupported_model: this check is the trunk's: an unreadable MTP module of a qwen4 pack is left to the head's own load (not counted here)");
    check(quantized4("q4none", nlohmann::json()).empty(), "unsupported_model: a qwen4 pack with no quantization is not refused");
    // the n-gram tables are read by qwen4_exp.cpp's CPU reader (the formats the converter writes), not by qlin: a 4-bit
    // group-128 or 8-bit group-32 table is not refused; the PLE's key_proj / value_proj are qlin's and are
    const std::string tab = "language_model.model.layers.1.ple.ple_embedding.ngram_embedding.shards.0";
    check(quantized4("q4tab128", {{"group_size", 64}, {"bits", 4}, {tab, {{"group_size", 128}, {"bits", 4}}}}).empty(),
          "unsupported_model: a qwen4 n-gram table in 4-bit group 128 is not refused (the CPU table reader reads it)");
    check(quantized4("q4tab32x8", {{"group_size", 64}, {"bits", 4}, {tab, {{"group_size", 32}, {"bits", 8}}}}).empty(),
          "unsupported_model: a qwen4 n-gram table in 8-bit group 32 is not refused");
    const std::string ple = quantized4("q4plekey", {{"group_size", 64}, {"bits", 4}, {tab, {{"group_size", 128}, {"bits", 4}}},
                                                     {"language_model.model.layers.1.ple.key_proj", {{"group_size", 128}, {"bits", 4}}}});
    check(ple.find("1 module in 4-bit group 128 (language_model.model.layers.1.ple.key_proj)") != std::string::npos,
          "unsupported_model: a qwen4 PLE key_proj in 4-bit group 128 is refused (qlin reads it), the table beside it is not counted", ple);
  }
  // a mode with no loader is refused too, whatever its bits and group size: mxfp4 4-bit group 32 is a "supported" shape
  // for affine, and would have been read in full before qlin refused it
  const std::string fp4 = quantized("mxfp4", R"({"group_size": 32, "bits": 4, "mode": "mxfp4"})");
  check(fp4.find("1 module in \"mxfp4\" mode (the default)") != std::string::npos &&
            fp4.find("mxfp4: its config.json") != std::string::npos && fp4.find("3/4/5/6/8-bit group 64") != std::string::npos,
        "unsupported_model: an mxfp4 default is refused up front, not passed for its bits and group size");
  check(quantized("fp4mod", R"({"group_size": 64, "bits": 4, "a.b": {"group_size": 32, "bits": 4, "mode": "mxfp4"},
                    "c.d": {"group_size": 32, "bits": 4, "mode": "nvfp4"}})")
                .find("2 modules in \"mxfp4\" mode, \"nvfp4\" mode (a.b, ...)") != std::string::npos,
        "unsupported_model: a per-module mxfp4 or nvfp4 entry is refused, naming the first");
  check(quantized("novision", R"({"group_size": 64, "bits": 4,
                    "vision_tower.blocks.0.attn.qkv": {"group_size": 128, "bits": 6},
                    "language_model.mtp.fc": {"group_size": 128, "bits": 6}})")
            .empty(),
        "unsupported_model: the vision tower's and the MTP head's formats are not the trunk's: not refused");
  check(refused(folder("bf16", "{" + text + "}")).empty(), "unsupported_model: a config with no quantization is not refused");
  // a drafter's config is another architecture here: it is refused, with its type named
  check(refused(folder("drafter", R"({"model_type": "qwen3"})")).find("is a qwen3 model") != std::string::npos,
        "unsupported_model: a qwen3 drafter config is refused by its model_type");
  // no model_type at all, and a config.json that is not JSON: each says so instead of blaming an architecture
  check(refused(folder("notype", R"({"hidden_size": 2816})")).find("names no model_type") != std::string::npos,
        "unsupported_model: a config that names no model_type says that");
  check(refused(folder("badjson", "{ not json")).find("not valid JSON") != std::string::npos,
        "unsupported_model: a config.json that is not JSON says that");
  // a folder with no config.json is not refused here: it is refused where the folder is resolved
  const std::string noconfig = std::string(root) + "/noconfig";
  mkdir(noconfig.c_str(), 0700);
  check(refused(noconfig).empty(), "unsupported_model: a folder with no config.json returns nothing");
}

// Clover (src/model/clover.h): the self-speculative acceptance rules (SGLang's) and NI_CLOVER_DECODE's default
void clover_unit() {
  CloverRow r{};
  r.tok = 7, r.pc = 0.5f, r.ent = 0.0f;  // the draft's probability 0.5, entropy 0: the threshold is min(1, 0.6)
  check(!Clover::accept_draft(r, 7, false, 1.0f, 0.6f), "clover: threshold rejects 0.5 under min(1, 0.6)");
  check(Clover::accept_draft(r, 7, true, 1.0f, 0.6f), "clover: exact takes the argmax");
  check(!Clover::accept_draft(r, 8, true, 1.0f, 0.6f), "clover: exact rejects another token");
  r.ent = 1.0f;  // threshold 0.6 / e = 0.22
  check(Clover::accept_draft(r, 8, false, 1.0f, 0.6f), "clover: threshold takes 0.5 over 0.6 exp(-1), argmax or not");
  r.pc = 0.0f;
  check(!Clover::accept_draft(r, 8, false, 0.0f, 0.0f), "clover: a draft of probability 0 is never taken");
  unsetenv("NI_CLOVER_DECODE");
  check(Clover::decode_mode() == "auto", "clover: NI_CLOVER_DECODE defaults to auto");
  setenv("NI_CLOVER_DECODE", "diffusion", 1);
  check(Clover::decode_mode() == "diffusion", "clover: NI_CLOVER_DECODE=diffusion is read");
  unsetenv("NI_CLOVER_DECODE");
}

bool exists(const std::string& p) {
  struct stat st;
  return stat(p.c_str(), &st) == 0;
}

// The thinking budget's request fields (src/engine/think_control.h): budget_tokens stays the API's budget, the
// thinking_control extension sets the hard cap, its closing text and the tool-call end on every API; malformed ones are
// a 400 naming the field; usage reports the cap
void thinking_budget_mapping() {
  const char* base = R"({"model": "m", "max_tokens": 100, "messages": [{"role": "user", "content": "hi"}],
                         "thinking": {"type": "enabled", "budget_tokens": 2048}})";
  ChatRequest r = messages_prompt(J(base), nullptr);
  check(r.thinking_budget == 2048 && r.think_cap == -1 && r.think_close_text.empty() && r.think_end_on_tool_call == -1,
        "thinking budget: budget_tokens alone leaves the extension unset");
  ojson b = J(base);
  b["thinking_control"] = J(R"({"hard_cap": 0, "close_text": " Time to answer.", "end_on_tool_call": false})");
  r = messages_prompt(b, nullptr);
  check(r.think_cap == 0 && r.think_close_text == " Time to answer." && r.think_end_on_tool_call == 0,
        "thinking budget: thinking_control on /v1/messages (a cap of 0 is a cap)");
  ChatRequest c;
  request_think_field(J(R"({"thinking_control": {"hard_cap": 300, "end_on_tool_call": true}})"), c);
  check(c.think_cap == 300 && c.think_end_on_tool_call == 1, "thinking budget: thinking_control on the OpenAI APIs");
  for (const char* bad : {R"({"thinking_control": {"hard_cap": -1}})", R"({"thinking_control": {"hard_cap": 1.5}})",
                          R"({"thinking_control": {"close_text": 5}})", R"({"thinking_control": {"end_on_tool_call": 1}})",
                          R"({"thinking_control": {"budget_tokens": 512}})",
                          R"({"thinking_control": {"hard_cap": 512, "unknown": true}})",
                          R"({"thinking_control": 7})"}) {
    ChatRequest x;
    std::string param;
    try {
      request_think_field(J(bad), x);
    } catch (const ApiError& e) {
      param = e.param;
    }
    check(param.rfind("thinking_control", 0) == 0, std::string("thinking budget: refused ") + bad, "param " + param);
  }
  {
    ChatRequest x;
    std::string param, msg;
    try {
      request_think_field(J(R"({"thinking_control": {"budget_tokens": 512}})"), x);
    } catch (const ApiError& e) {
      param = e.param;
      msg = e.what();
    }
    check(param == "thinking_control.budget_tokens" && msg.find("hard_cap") != std::string::npos,
          "thinking budget: unknown key names the bad field and hints hard_cap", param + " / " + msg);
  }
  ChatResult res;
  check(kapitsa_usage(res).is_null(), "thinking budget: no usage field without a cap or loops");
  res.think_cap = 1024;
  res.reasoning_tokens = 1300;  // (a second reasoning block after the first: not capped, counted by the API's field)
  res.think_tokens = 1024;
  res.think_forced = true;
  check(kapitsa_usage(res) == J(R"({"thinking": {"hard_cap": 1024, "reasoning_tokens": 1024, "forced": true}})"),
        "thinking budget: usage reports the cap and the capped block's tokens", dump(kapitsa_usage(res)));
  res.loops = 2;
  check(kapitsa_usage(res)["loops"] == 2 && kapitsa_usage(res).contains("thinking"),
        "thinking budget: usage keeps a looped model's loop count beside it");
  // a cap of 0 is thinking off (Engine::chat then renders the prompt as thinking off)
  ojson z = J(base);
  z["thinking"]["budget_tokens"] = 0;
  const ChatRequest r0 = messages_prompt(z, nullptr);
  ojson zc = J(base);
  zc["thinking_control"] = J(R"({"hard_cap": 0})");
  const ChatRequest rc0 = messages_prompt(zc, nullptr);
  const ChatRequest off = messages_prompt(J(R"({"model": "m", "max_tokens": 100, "messages": [{"role": "user",
                                                "content": "hi"}], "thinking": {"type": "disabled"}})"), nullptr);
  check(think_cap_of(r0.think_cap, r0.thinking_budget) == 0 && think_cap_of(rc0.think_cap, rc0.thinking_budget) == 0,
        "thinking budget: budget_tokens 0 and thinking_control's cap 0 read as a cap of 0");
  // without a budget nothing changes: thinking disabled or absent is no cap, so chat_template_kwargs still decides
  ojson kwon = J(R"({"model": "m", "max_tokens": 100, "messages": [{"role": "user", "content": "hi"}],
                   "chat_template_kwargs": {"enable_thinking": true}})");
  const ChatRequest none = messages_prompt(kwon, nullptr);
  check(think_cap_of(off.think_cap, off.thinking_budget) == -1 &&
            think_cap_of(none.think_cap, none.thinking_budget) == -1 && none.template_kwargs["enable_thinking"] == true,
        "thinking budget: thinking disabled or absent is no cap");
  check(think_cap_of(-1, -1) == -1 && think_cap_of(-1, 4096) == 4096 && think_cap_of(300, 4096) == 300,
        "thinking budget: thinking_control's cap over budget_tokens, none without either");
  // Unsigned 64-bit JSON integers > INT64_MAX (e.g. 2^63..2^64-1) and 32-bit wrap values (2^32 + 1)
  {
    const ChatRequest big_b = messages_prompt(
        J(R"({"model": "m", "max_tokens": 100, "messages": [{"role": "user", "content": "hi"}],
              "thinking": {"type": "enabled", "budget_tokens": 18446744073709551615}})"),
        nullptr);
    check(big_b.thinking_budget == INT32_MAX,
          "thinking budget: uint64 budget_tokens > INT64_MAX clamps to INT32_MAX instead of wrapping to 0");
    ChatRequest big_hc;
    request_think_field(J(R"({"thinking_control": {"hard_cap": 18446744073709551615}})"), big_hc);
    check(big_hc.think_cap == INT32_MAX,
          "thinking budget: uint64 hard_cap > INT64_MAX clamps to INT32_MAX instead of wrapping negative");
    const MessagesRequest big_m = messages_request(
        J(R"({"model": "m", "max_tokens": 18446744073709551615, "top_k": 4294967297,
              "messages": [{"role": "user", "content": "hi"}]})"));
    check(big_m.chat.max_tokens == INT32_MAX && big_m.chat.top_k == INT32_MAX,
          "anthropic: uint64 max_tokens > INT64_MAX and top_k = 2^32 + 1 clamp to INT32_MAX (not -1 or greedy 1)");
    const ResponsesRequest big_r = responses_request(
        J(R"({"model": "m", "input": "hi", "max_output_tokens": 18446744073709551615, "top_k": 4294967297})"),
        ResponseStore());
    check(big_r.chat.max_tokens == INT32_MAX && big_r.chat.top_k == INT32_MAX,
          "responses: uint64 max_output_tokens > INT64_MAX and top_k = 2^32 + 1 clamp to INT32_MAX");
    check(clamp_top_k(J("4294967297")) == INT32_MAX && clamp_top_k(J("1e100")) == INT32_MAX &&
              clamp_top_k(J("-4294967297")) == INT32_MIN && clamp_top_k(J("-1")) == -1,
          "clamp_top_k: clamps out-of-range integers and floats without 32-bit wrap-around");
    check(extract_seed_u32(J("42")) == 42u && extract_seed_u32(J("1e100")) <= UINT32_MAX,
          "extract_seed_u32: handles integer and huge float seeds without UB");
  }
}


}  // namespace

// Qwen35::zero_centred_norm, which tells Hugging Face's zero-centred RMSNorm weights (applied as 1 + w) from MLX's when
// a pack has MLX's conv1d layout (#700: Swift 1.5 has HF's norms under it and repeated one token). Layer 0's
// input_layernorm of each pack below, cut to 8 values: HF-like (mean near 0, negatives) says yes; MLX-like (near 1, all
// positive), all zeros, one stray negative near 1, no values, a vector wider than a norm and a non-float dtype say no.
void norm_layout_unit() {
  auto bf16 = [](const std::vector<float>& v) {
    std::vector<uint16_t> h;
    for (float f : v) {
      uint32_t u;
      memcpy(&u, &f, 4);
      h.push_back(uint16_t(u >> 16));
    }
    return h;
  };
  auto f16 = [](const std::vector<float>& v) { return std::vector<_Float16>(v.begin(), v.end()); };
  const std::vector<float> hf = {0.031f, -0.012f, 0.054f, 0.12f, -0.07f, 0.008f, 0.02f, 0.14f};
  const std::vector<float> mlx = {0.97f, 1.03f, 0.95f, 1.1f, 0.88f, 1.0f, 0.99f, 1.02f};
  const std::vector<float> zeros(8, 0.0f);
  const std::vector<float> stray = {1.02f, -0.01f, 0.98f, 1.05f, 0.91f, 1.0f, 0.96f, 1.04f};
  check(Qwen35::zero_centred_norm(hf.data(), DType::F32, hf.size()), "norm layout: zero-centred f32 reads as 1 + w");
  check(Qwen35::zero_centred_norm(bf16(hf).data(), DType::BF16, hf.size()),
        "norm layout: zero-centred bf16 reads as 1 + w");
  check(Qwen35::zero_centred_norm(f16(hf).data(), DType::F16, hf.size()), "norm layout: zero-centred f16 reads as 1 + w");
  check(!Qwen35::zero_centred_norm(bf16(mlx).data(), DType::BF16, mlx.size()), "norm layout: MLX's norms read as w");
  check(!Qwen35::zero_centred_norm(mlx.data(), DType::F32, mlx.size()), "norm layout: MLX's f32 norms read as w");
  check(!Qwen35::zero_centred_norm(zeros.data(), DType::F32, zeros.size()), "norm layout: all zeros is not decided");
  check(!Qwen35::zero_centred_norm(stray.data(), DType::F32, stray.size()),
        "norm layout: one stray negative around 1 reads as w");
  check(!Qwen35::zero_centred_norm(hf.data(), DType::F32, 0), "norm layout: no values is not decided");
  check(!Qwen35::zero_centred_norm(nullptr, DType::F32, 8), "norm layout: a tensor without bytes is not decided");
  const std::vector<float> wide((1 << 16) + 1, -0.01f);
  check(!Qwen35::zero_centred_norm(wide.data(), DType::F32, wide.size()), "norm layout: wider than a norm is not one");
  check(!Qwen35::zero_centred_norm(hf.data(), DType::U32, hf.size()), "norm layout: a quantized norm is not decided");
}

static void chat_request_unit() {
  using namespace ni;
  using namespace ni::api;
  using json = nlohmann::ordered_json;

  // Omitted seed and null cache_salt/stop count as absent; developer role and null content are normalized
  {
    json body{{"messages", json::array({{{"role", "developer"}, {"content", "be brief"}},
                                        {{"role", "user"}, {"content", nullptr}}})},
              {"cache_salt", nullptr},
              {"stop", nullptr}};
    auto r = chat_request(body);
    check(r.messages.size() == 2 && r.messages[0]["role"] == "system" && r.messages[1]["content"] == "",
          "chat_request: developer->system and null content->empty string");
    check(!r.splash_seed.has_value() && !r.splash_seed_invalid,
          "chat_request: omitted seed stays random (not splash_seed_invalid)");
    check(r.cache_salt.is_null(), "chat_request: null cache_salt stays null");
    check(r.stop.empty(), "chat_request: null stop ignored");
  }
  // Explicit null or non-integer seed flags splash_seed_invalid; -1 stays random; integers keep their 64 bits
  for (const json& bad_seed : {json(nullptr), json(5.5), json(true), json("7")}) {
    json body{{"messages", json::array({{{"role", "user"}, {"content", "hi"}}})}, {"seed", bad_seed}};
    auto r = chat_request(body);
    check(!r.splash_seed.has_value() && r.splash_seed_invalid,
          "chat_request: invalid/null seed sets splash_seed_invalid");
  }
  {
    json body{{"messages", json::array({{{"role", "user"}, {"content", "hi"}}})}, {"seed", -1}};
    auto r = chat_request(body);
    check(!r.splash_seed.has_value() && !r.splash_seed_invalid, "chat_request: seed -1 stays random");
  }
  {
    json body{{"messages", json::array({{{"role", "user"}, {"content", "hi"}}})}, {"seed", 42}};
    auto r = chat_request(body);
    check(r.seed == 42u && r.splash_seed == 42ull && !r.splash_seed_invalid,
          "chat_request: valid integer seed populates native and splash seeds");
  }
  // cache_salt preserves non-string and empty values so Splash rejects them before dispatch
  for (const json& raw_salt : {json("tenant-a"), json(""), json(5), json::array({"x"})}) {
    json body{{"messages", json::array({{{"role", "user"}, {"content", "hi"}}})}, {"cache_salt", raw_salt}};
    auto r = chat_request(body);
    check(r.cache_salt == raw_salt, "chat_request: preserves raw cache_salt value for validation");
  }
  // stop ignores empty strings and non-string entries without throwing
  {
    json body{{"messages", json::array({{{"role", "user"}, {"content", "hi"}}})},
              {"stop", json::array({"", "END", nullptr, 42, "STOP"})}};
    auto r = chat_request(body);
    check(r.stop.size() == 2 && r.stop[0] == "END" && r.stop[1] == "STOP",
          "chat_request: stop array filters empty and non-string items");
  }
  {
    json body{{"messages", json::array({{{"role", "user"}, {"content", "hi"}}})}, {"stop", ""}};
    auto r = chat_request(body);
    check(r.stop.empty(), "chat_request: empty stop string ignored");
  }
  // tool_calls normalization parses JSON arguments and guards malformed entries
  {
    json tc_ok{{"id", "c1"}, {"type", "function"}, {"function", {{"name", "f"}, {"arguments", "{\"x\": 1.0}"}}}};
    json tc_bad = "not-an-object";
    json body{{"messages", json::array({{{"role", "assistant"}, {"content", nullptr}, {"tool_calls", json::array({tc_ok, tc_bad})}}})}};
    auto r = chat_request(body);
    check(r.messages[0]["tool_calls"][0]["function"]["arguments"].is_object() &&
              r.messages[0]["tool_calls"][0]["function"]["arguments"]["x"] == 1.0,
          "chat_request: parses stringified tool_calls arguments into object");
  }
  // Missing or malformed messages throws ApiError(400)
  for (const json& bad_body : {json::object(), json{{"messages", "not-an-array"}}, json{{"messages", json::array({42})}}}) {
    bool caught = false;
    try {
      chat_request(bad_body);
    } catch (const ApiError& e) {
      caught = e.status == 400 && e.param == "messages";
    }
    check(caught, "chat_request: malformed messages throws 400 ApiError");
  }
}

static void ollama_unit() {
  using namespace ni;
  using namespace ni::api;
  using json = nlohmann::ordered_json;

  // ollama_chat_request: basic message parsing
  {
    json body{{"model", "qwen3:35b"}, {"messages", json::array({{{"role", "user"}, {"content", "Hi"}}})}};
    ChatRequest defaults;
    defaults.temperature = 0.6f;
    auto r = ollama_chat_request(body, defaults);
    check(r.messages.size() == 1 && r.messages[0]["role"] == "user" && r.messages[0]["content"] == "Hi",
          "ollama: chat request parses a user message");
    check(r.temperature == 0.6f, "ollama: chat request preserves defaults");
  }
  // ollama_chat_request: options override defaults
  {
    json body{{"model", "m"}, {"messages", json::array({{{"role", "user"}, {"content", "x"}}})},
              {"options", {{"temperature", 0.1}, {"top_k", 5}, {"seed", 42}}}};
    ChatRequest defaults;
    auto r = ollama_chat_request(body, defaults);
    check(r.temperature == 0.1f, "ollama: options.temperature overrides default");
    check(r.top_k == 5, "ollama: options.top_k overrides default");
    check(r.seed == 42, "ollama: options.seed overrides default");
  }
  // ollama_chat_request: num_predict -1 leaves the server default
  {
    json body{{"model", "m"}, {"messages", json::array({{{"role", "user"}, {"content", "x"}}})},
              {"options", {{"num_predict", -1}}}};
    ChatRequest defaults;
    defaults.max_tokens = 8192;
    auto r = ollama_chat_request(body, defaults);
    check(r.max_tokens == 8192, "ollama: num_predict -1 leaves the server default (8192)");
  }
  // ollama_chat_request: num_predict -2 also leaves the server default
  {
    json body{{"model", "m"}, {"messages", json::array({{{"role", "user"}, {"content", "x"}}})},
              {"options", {{"num_predict", -2}}}};
    ChatRequest defaults;
    defaults.max_tokens = 8192;
    auto r = ollama_chat_request(body, defaults);
    check(r.max_tokens == 8192, "ollama: num_predict -2 leaves the server default");
  }
  // ollama_chat_request: think field
  {
    json body{{"model", "m"}, {"messages", json::array({{{"role", "user"}, {"content", "x"}}})}, {"think", true}};
    ChatRequest defaults;
    auto r = ollama_chat_request(body, defaults);
    check(r.template_kwargs.contains("enable_thinking") && r.template_kwargs["enable_thinking"] == true,
          "ollama: think:true sets enable_thinking");
  }
  // ollama_generate_request: prompt + system, and prompt-only
  {
    json b1{{"model", "m"}, {"prompt", "Why blue?"}, {"system", "Be brief"}};
    auto r1 = ollama_generate_request(b1, ChatRequest{});
    check(r1.messages.size() == 2 && r1.messages[0]["role"] == "system" && r1.messages[1]["content"] == "Why blue?",
          "ollama: generate builds system + user from prompt and system");
    json b2{{"model", "m"}, {"prompt", "Hello"}};
    auto r2 = ollama_generate_request(b2, ChatRequest{});
    check(r2.messages.size() == 1 && r2.messages[0]["role"] == "user",
          "ollama: generate without system has one user message");
  }
  // OllamaChatStream: NDJSON format (each line is valid JSON + newline, not SSE)
  {
    OllamaChatStream w("test-model");
    ChatResult prompt;
    std::string begin = w.begin(prompt);
    check(!begin.empty() && begin.back() == '\n', "ollama: chat stream begin ends with newline");
    check(begin.find("data: ") == std::string::npos, "ollama: chat stream begin is not SSE");
    auto parsed = json::parse(begin);
    check(parsed["model"] == "test-model" && parsed["done"] == false,
          "ollama: chat stream begin is valid NDJSON with done:false");
  }
  // OllamaChatStream: delta
  {
    OllamaChatStream w("m");
    ChatDelta d;
    d.content = "Hi";
    std::string out = w.delta(d);
    auto parsed = json::parse(out);
    check(parsed["message"]["content"] == "Hi" && parsed["done"] == false,
          "ollama: chat stream delta carries content in message");
  }
  // OllamaChatStream: end has eval stats
  {
    OllamaChatStream w("m");
    ChatResult res;
    res.finish_reason = "stop";
    res.prompt_tokens = 10;
    res.completion_tokens = 20;
    res.prefill_ms = 5.0;
    res.decode_ms = 10.0;
    std::string out = w.end(res);
    auto parsed = json::parse(out);
    check(parsed["done"] == true && parsed["done_reason"] == "stop",
          "ollama: chat stream end has done:true and done_reason");
    check(parsed.contains("eval_count") && parsed["eval_count"] == 20,
          "ollama: chat stream end has eval_count");
    check(parsed.contains("prompt_eval_count") && parsed["prompt_eval_count"] == 10,
          "ollama: chat stream end has prompt_eval_count");
  }
  // OllamaGenerateStream: NDJSON format
  {
    OllamaGenerateStream w("gen-model");
    ChatDelta d;
    d.content = "The";
    std::string out = w.delta(d);
    auto parsed = json::parse(out);
    check(parsed["response"] == "The" && parsed["done"] == false,
          "ollama: generate stream delta uses response field");
  }
  // ollama_now: ISO timestamp
  {
    std::string ts = ollama_now();
    check(ts.size() > 10 && ts.back() == 'Z' && ts[4] == '-',
          "ollama: ollama_now returns an ISO timestamp ending in Z");
  }
  // num_predict: large double clamped (1e20 would overflow int)
  {
    json body{{"model", "m"}, {"messages", json::array({{{"role", "user"}, {"content", "x"}}})},
              {"options", {{"num_predict", 1e20}}}};
    ChatRequest defaults;
    auto r = ollama_chat_request(body, defaults);
    check(r.max_tokens == int(1e9), "ollama: num_predict 1e20 clamped to 1e9");
  }
  // num_predict: normal positive value
  {
    json body{{"model", "m"}, {"messages", json::array({{{"role", "user"}, {"content", "x"}}})},
              {"options", {{"num_predict", 256}}}};
    ChatRequest defaults;
    auto r = ollama_chat_request(body, defaults);
    check(r.max_tokens == 256, "ollama: num_predict 256 passed through");
  }
  // Error JSON escaping: a model name with " does not break the JSON
  {
    std::string err_json = dump(json{{"error", "model \"evil\\name\" not found"}});
    auto parsed = json::parse(err_json);
    check(parsed["error"].get<std::string>() == "model \"evil\\name\" not found",
          "ollama: error JSON properly escapes quotes and backslashes");
  }
  // OllamaGenerateStream: reasoning goes in separate "thinking" field, not in "response"
  {
    OllamaGenerateStream w("m");
    ChatDelta d;
    d.reasoning = "Let me think...";
    d.content = "";
    std::string out = w.delta(d);
    auto parsed = json::parse(out);
    check(parsed.contains("thinking") && parsed["thinking"] == "Let me think...",
          "ollama: generate stream reasoning goes in thinking field");
    check(parsed["response"] == "",
          "ollama: generate stream reasoning does not go in response field");
  }
  // OllamaChatStream: reasoning in message.thinking
  {
    OllamaChatStream w("m");
    ChatDelta d;
    d.reasoning = "hmm";
    d.content = "";
    std::string out = w.delta(d);
    auto parsed = json::parse(out);
    check(parsed["message"].contains("thinking") && parsed["message"]["thinking"] == "hmm",
          "ollama: chat stream reasoning goes in message.thinking");
    check(parsed["message"]["content"] == "",
          "ollama: chat stream reasoning does not go in message.content");
  }
  // ollama_generate_request: null and absent prompt treated as empty
  {
    auto r1 = ollama_generate_request(json{{"model", "m"}, {"prompt", nullptr}}, ChatRequest{});
    check(r1.messages.size() == 1 && r1.messages[0]["content"] == "", "ollama: null prompt treated as empty");
    auto r2 = ollama_generate_request(json{{"model", "m"}}, ChatRequest{});
    check(r2.messages.size() == 1 && r2.messages[0]["content"] == "", "ollama: absent prompt treated as empty");
  }
  // ollama_chat_request: non-object options ignored
  {
    json body{{"model", "m"}, {"messages", json::array({{{"role", "user"}, {"content", "x"}}})},
              {"options", "invalid"}};
    ChatRequest defaults;
    defaults.temperature = 0.6f;
    auto r = ollama_chat_request(body, defaults);
    check(r.temperature == 0.6f, "ollama: non-object options ignored, defaults preserved");
  }
  // ollama_chat_request: message with null content treated as ""
  {
    json body{{"model", "m"}, {"messages", json::array({{{"role", "user"}, {"content", nullptr}}})}};
    ChatRequest defaults;
    auto r = ollama_chat_request(body, defaults);
    check(r.messages.size() == 1 && r.messages[0]["content"] == "",
          "ollama: null message content treated as empty string");
  }
  // ollama_chat_request: non-object message in messages array skipped
  {
    json body{{"model", "m"}, {"messages", json::array({42, {{"role", "user"}, {"content", "x"}}})}};
    ChatRequest defaults;
    auto r = ollama_chat_request(body, defaults);
    check(r.messages.size() == 1, "ollama: non-object message skipped");
  }
  // OllamaChatStream::end with error carries the error field
  {
    OllamaChatStream w("m");
    ChatResult res;
    res.finish_reason = "error";
    res.error = "out of memory";
    std::string out = w.end(res);
    auto parsed = json::parse(out);
    check(parsed["done"] == true && parsed["done_reason"] == "error" && parsed["error"] == "out of memory",
          "ollama: chat stream error end has error field");
  }
  // OllamaGenerateStream::end with error
  {
    OllamaGenerateStream w("m");
    ChatResult res;
    res.finish_reason = "error";
    res.error = "context full";
    std::string out = w.end(res);
    auto parsed = json::parse(out);
    check(parsed["done"] == true && parsed["error"] == "context full",
          "ollama: generate stream error end has error field");
  }
  // clover is text-only (no vision capability)
  {
    auto show = ollama_show_response("clover-35b-a3b", "clover-35b-a3b");
    bool has_vision = false;
    for (const auto& c : show["capabilities"]) if (c == "vision") has_vision = true;
    check(!has_vision, "ollama: clover-35b-a3b has no vision capability");
    // but it has tools and thinking
    bool has_tools = false, has_thinking = false;
    for (const auto& c : show["capabilities"]) {
      if (c == "tools") has_tools = true;
      if (c == "thinking") has_thinking = true;
    }
    check(has_tools && has_thinking, "ollama: clover-35b-a3b has tools and thinking");
  }
  // any Qwen name has tools and thinking
  for (const char* n : {"qwen4-32b", "qwen3.6-35b-a3b"}) {
    bool has_tools = false, has_thinking = false;
    const auto show = ollama_show_response(n, n);
    for (const auto& c : show["capabilities"]) {
      if (c == "tools") has_tools = true;
      if (c == "thinking") has_thinking = true;
    }
    check(has_tools && has_thinking, std::string("ollama: ") + n + " has tools and thinking");
  }
  // qwen3.6-35b-a3b has vision
  {
    auto show = ollama_show_response("qwen3.6-35b-a3b", "qwen3.6-35b-a3b");
    bool has_vision = false;
    for (const auto& c : show["capabilities"]) if (c == "vision") has_vision = true;
    check(has_vision, "ollama: qwen3.6-35b-a3b has vision capability");
  }
  // ollama_eval_stats: durations in nanoseconds
  {
    ChatResult res;
    res.prefill_ms = 5.0;
    res.decode_ms = 10.0;
    res.prompt_tokens = 100;
    res.completion_tokens = 50;
    json j;
    ollama_eval_stats(j, res);
    check(j["prompt_eval_duration"] == 5000000 && j["eval_duration"] == 10000000,
          "ollama: eval stats durations in nanoseconds");
    check(j["total_duration"] == 15000000,
          "ollama: eval stats total_duration = prefill + decode");
    check(j["prompt_eval_count"] == 100 && j["eval_count"] == 50,
          "ollama: eval stats token counts correct");
  }
  // ollama_chat_request: assistant tool_calls arguments stay as object, not string
  {
    json body{{"model", "m"}, {"messages", json::array({
      {{"role", "user"}, {"content", "Weather in Paris?"}},
      {{"role", "assistant"}, {"tool_calls", json::array({{{"function", {{"name", "get_weather"}, {"arguments", {{"city", "Paris"}}}}}}})}, {"content", ""}},
      {{"role", "tool"}, {"content", "18C"}}
    })}};
    auto r = ollama_chat_request(body, ChatRequest{});
    check(r.messages.size() == 3, "ollama: tool_calls round-trip has 3 messages");
    check(r.messages[1].contains("tool_calls") && r.messages[1]["tool_calls"].is_array(),
          "ollama: assistant message has tool_calls array");
    auto& args = r.messages[1]["tool_calls"][0]["function"]["arguments"];
    check(args.is_object(), "ollama: tool_calls arguments is an object, not a string");
    check(args.value("city", "") == "Paris", "ollama: tool_calls arguments.city == Paris");
  }
  // ollama_chat_request: string arguments parsed into object (client sends stringified JSON)
  {
    json body{{"model", "m"}, {"messages", json::array({
      {{"role", "user"}, {"content", "x"}},
      {{"role", "assistant"}, {"tool_calls", json::array({{{"function", {{"name", "f"}, {"arguments", "{\"n\":42}"}}}}})}, {"content", ""}},
      {{"role", "tool"}, {"content", "ok"}}
    })}};
    auto r = ollama_chat_request(body, ChatRequest{});
    auto& args = r.messages[1]["tool_calls"][0]["function"]["arguments"];
    check(args.is_object(), "ollama: string arguments parsed into object");
    check(args["n"] == 42, "ollama: parsed string arguments have correct value");
  }
  // ollama_chat_request: assistant thinking/reasoning_content and tool metadata round-trip
  {
    json body{{"model", "m"}, {"messages", json::array({
      {{"role", "user"}, {"content", "Weather in Paris?"}},
      {{"role", "assistant"}, {"content", ""}, {"thinking", "Need to call get_weather."},
       {"tool_calls", json::array({{{"id", "call_weather_1"}, {"function", {{"name", "get_weather"}, {"arguments", {{"city", "Paris"}}}}}}})}},
      {{"role", "tool"}, {"tool_name", "get_weather"}, {"tool_call_id", "call_weather_1"}, {"content", "18C"}},
      {{"role", "assistant"}, {"content", "It is 18C."}, {"reasoning_content", "Already have result."}}
    })}};
    auto r = ollama_chat_request(body, ChatRequest{});
    check(r.messages.size() == 4, "ollama: thinking and tool metadata round-trip keeps 4 messages");
    check(r.messages[1].value("reasoning_content", "") == "Need to call get_weather.",
          "ollama: assistant message.thinking maps to reasoning_content");
    check(r.messages[1]["tool_calls"][0].value("id", "") == "call_weather_1",
          "ollama: existing tool_call id is preserved");
    check(r.messages[2].value("name", "") == "get_weather",
          "ollama: tool message.tool_name maps to name");
    check(r.messages[2].value("tool_call_id", "") == "call_weather_1",
          "ollama: tool message.tool_call_id is preserved");
    check(r.messages[3].value("reasoning_content", "") == "Already have result.",
          "ollama: assistant reasoning_content fallback is preserved");
  }
  // ollama_chat_request: malformed tool_calls entries and non-object string arguments do not throw
  {
    json body{{"model", "m"}, {"messages", json::array({
      {{"role", "assistant"}, {"content", ""},
       {"tool_calls", json::array({
         nullptr,
         42,
         {{"function", {{"name", nullptr}, {"arguments", "[1, 2]"}}}},
         {{"id", ""}, {"function", {{"name", "ok_fn"}, {"arguments", "42"}}}}
       })}}
    })}};
    auto r = ollama_chat_request(body, ChatRequest{});
    check(r.messages.size() == 1 && r.messages[0]["tool_calls"].size() == 2,
          "ollama: non-object tool_calls entries are skipped without throwing");
    const auto& tc0 = r.messages[0]["tool_calls"][0];
    check(tc0["function"]["name"] == "" && tc0["function"]["arguments"].is_object() &&
              tc0["function"]["arguments"]["arguments"] == "[1, 2]",
          "ollama: non-string function.name becomes empty and non-object string arguments stay wrapped as an object");
    const auto& tc1 = r.messages[0]["tool_calls"][1];
    check(tc1["id"].is_string() && !tc1["id"].get<std::string>().empty() &&
              tc1["function"]["name"] == "ok_fn" && tc1["function"]["arguments"].is_object() &&
              tc1["function"]["arguments"]["arguments"] == "42",
          "ollama: empty tool_call id gets a generated id and scalar string arguments stay wrapped as an object");
  }
}

// chat_template_source's rewrite of Python's one-placeholder str.format, which minja does not have (Hy4-flash's
// template builds its special tokens with it): 'a{}b'.format(x) becomes ('a' ~ x ~ 'b') in a chat_template.jinja and in
// tokenizer_config.json's chat_template, renders as Python would, and leaves every other form and template unchanged.
void chat_template_format_unit() {
  char tmpl[] = "/tmp/api_test_format.XXXXXX";
  if (!mkdtemp(tmpl)) {
    check(false, "template format: mkdtemp");
    return;
  }
  const std::string dir = tmpl;
  const auto write = [&](const std::string& name, const std::string& text) {
    FILE* f = fopen((dir + "/" + name).c_str(), "w");
    if (f) fputs(text.c_str(), f), fclose(f);
  };
  const auto render = [](const std::string& src, const nlohmann::json& vars) {
    try {
      const auto ctx = minja::Context::make(minja::Value(nlohmann::ordered_json::parse(vars.dump())));
      return minja::Parser::parse(src, {false, false, false})->render(ctx);
    } catch (const std::exception& e) {
      return std::string("(error: ") + e.what() + ")";
    }
  };
  const std::string hy = "{{ '<|hy_{}|>'.format(role) }}{% set t = 'x{}y'.format(n) %}[{{ t }}]{{ '{}'.format(role) }}";
  write("chat_template.jinja", hy);
  std::string src = chat_template_source(dir);
  check(src == "{{ ('<|hy_' ~ role ~ '|>') }}{% set t = ('x' ~ n ~ 'y') %}[{{ t }}]{{ ('' ~ role ~ '') }}",
        "template format: '...{}...'.format(x) rewritten", src);
  check(render(src, {{"role", "user"}, {"n", 3}}) == "<|hy_user|>[x3y]user", "template format: renders as Python's",
        render(src, {{"role", "user"}, {"n", 3}}));
  // forms the rewrite does not take stay as they were: two placeholders, an expression, a named placeholder
  const std::string other = "{{ '{}{}'.format(a, b) }}{{ 'a{}'.format(x.y) }}{{ '{k}'.format(k=1) }}";
  write("chat_template.jinja", other);
  check(chat_template_source(dir) == other, "template format: other forms unchanged", chat_template_source(dir));
  const std::string plain = "{{ messages[0]['content'] | upper }}{{ 'a{}b' }}";
  write("chat_template.jinja", plain);
  check(chat_template_source(dir) == plain, "template format: a template without '.format( unchanged");
  // no chat_template.jinja: tokenizer_config.json's chat_template, rewritten the same way
  unlink((dir + "/chat_template.jinja").c_str());
  write("tokenizer_config.json", nlohmann::json{{"chat_template", hy}}.dump());
  check(chat_template_source(dir) == src, "template format: tokenizer_config.json's chat_template rewritten",
        chat_template_source(dir));
  unlink((dir + "/tokenizer_config.json").c_str());
  // tojson(ensure_ascii=False), whose keyword minja refuses (Hy4-flash's template renders its tools so): the keyword
  // dropped, and the JSON keeps non-ASCII text as Python's does with it
  write("chat_template.jinja", "{{ v | tojson(ensure_ascii=False) }}|{{ (w | tojson(ensure_ascii=False)) }}");
  src = chat_template_source(dir);
  check(src == "{{ v | tojson }}|{{ (w | tojson) }}", "template tojson: ensure_ascii=False dropped", src);
  const std::string tj = render(src, {{"v", "caf\xc3\xa9"}, {"w", {{"k", 1}}}});
  check(tj.rfind("\"caf\xc3\xa9\"|{", 0) == 0 && tj.find("error") == std::string::npos,
        "template tojson: renders, non-ASCII kept", tj);
  unlink((dir + "/chat_template.jinja").c_str());
  rmdir(dir.c_str());
}

// Qwen4's chat template orders a run of tool results by their call's position with `| sort(attribute='position')`, which
// minja lacks: chat_template_source turns it into a loop. The template's own ordering block (Qwen4-35B-A3B's
// chat_template.jinja, lines 126-173, unchanged) lists the roles and call ids of `order.messages`, which it ends with.
void chat_template_qwen4_sort_unit() {
  char tmpl[] = "/tmp/api_test_sort.XXXXXX";
  if (!mkdtemp(tmpl)) {
    check(false, "template sort: mkdtemp");
    return;
  }
  const std::string dir = tmpl;
  const std::string tail = "{%- for m in order.messages -%}{{ m.get('role') }}:{{ m.get('tool_call_id') or '-' }};{%- endfor -%}";
  const std::string src0 = std::string(R"JINJA({#- Sort text-only tool-result runs only when every explicit tool_call_id resolves. -#}
{%- set order = namespace(messages=[], call_ids=[], pending=[], unresolved=false) -%}
{%- for message in messages + [none] -%}
    {%- if message is none or message.get('role') != 'tool' -%}
        {%- if not order.unresolved -%}
            {%- set order.pending = order.pending | sort(attribute='position') -%}
        {%- endif -%}
        {%- for item in order.pending -%}
            {%- set order.messages = order.messages + [item.message] -%}
        {%- endfor -%}
        {%- set order.pending = [] -%}
        {%- set order.unresolved = false -%}
        {%- if message is not none -%}
            {%- if message.get('role') == 'assistant' -%}
                {%- set order.call_ids = [] -%}
                {%- for call in message.get('tool_calls') or [] -%}
                    {%- if call is mapping and call.get('id') is not none -%}
                        {%- set order.call_ids = order.call_ids + [call.id | string] -%}
                    {%- endif -%}
                {%- endfor -%}
            {%- endif -%}
            {%- set order.messages = order.messages + [message] -%}
        {%- endif -%}
    {%- else -%}
        {#- Do not reorder media independently of the processor's already-collected inputs. -#}
        {%- set content = message.get('content') -%}
        {%- if content is iterable and content is not string and content is not mapping -%}
            {%- for part in content -%}
                {%- if part is not string and (part is not mapping or part.get('type') != 'text') -%}
                    {%- set order.unresolved = true -%}
                {%- endif -%}
            {%- endfor -%}
        {%- elif content is not none and content is not string -%}
            {%- set order.unresolved = true -%}
        {%- endif -%}
        {%- set cid = message.get('tool_call_id') -%}
        {%- set match = namespace(position=none) -%}
        {%- for call_id in order.call_ids -%}
            {%- if cid is not none and call_id == (cid | string) and match.position is none -%}
                {%- set match.position = loop.index0 -%}
            {%- endif -%}
        {%- endfor -%}
        {%- if match.position is none -%}
            {%- set order.unresolved = true -%}
        {%- endif -%}
        {%- set order.pending = order.pending + [{'position': match.position, 'message': message}] -%}
    {%- endif -%}
{%- endfor -%})JINJA") + "\n" + tail;
  FILE* f = fopen((dir + "/chat_template.jinja").c_str(), "w");
  if (f) fputs(src0.c_str(), f), fclose(f);
  const std::string src = chat_template_source(dir);
  check(src.find("sort(attribute=") == std::string::npos, "template sort: the sort call is rewritten");
  const auto render = [&](const nlohmann::json& messages) {
    try {
      const auto ctx = minja::Context::make(minja::Value(nlohmann::ordered_json::parse(nlohmann::json{{"messages", messages}}.dump())));
      return minja::Parser::parse(src, {false, false, false})->render(ctx);
    } catch (const std::exception& e) {
      return std::string("(error: ") + e.what() + ")";
    }
  };
  using J = nlohmann::json;
  const J calls = J::array({{{"id", "a"}}, {{"id", "b"}}, {{"id", "c"}}});
  const J asst = {{"role", "assistant"}, {"content", ""}, {"tool_calls", calls}};
  const auto tool = [](const char* id) { return J{{"role", "tool"}, {"tool_call_id", id}, {"content", "r"}}; };
  const J user = {{"role", "user"}, {"content", "hi"}};
  std::string out = render(J::array({user, asst, tool("c"), tool("a"), tool("b"), user}));
  check(out == "user:-;assistant:-;tool:a;tool:b;tool:c;user:-;", "template sort: results come out in their calls' order", out);
  out = render(J::array({user, asst, tool("a"), tool("b"), tool("c")}));
  check(out == "user:-;assistant:-;tool:a;tool:b;tool:c;", "template sort: already ordered, a run at the end", out);
  // a result whose id matches no call leaves the run as it came
  out = render(J::array({user, asst, tool("c"), tool("zz"), tool("a")}));
  check(out == "user:-;assistant:-;tool:c;tool:zz;tool:a;", "template sort: an unresolved id keeps the order", out);
  unlink((dir + "/chat_template.jinja").c_str());
  rmdir(dir.c_str());
}

// chat_template_sort_rewritten rewrites one form only, as a real tag: `set NS.V = NS.V | sort(attribute='position')`
// (other names, either quote, any spacing, the tag's whitespace dashes kept; stable, integer positions). Anything
// that only prints that text stays verbatim, a template that defines its own `sort` macro or callable is left alone
// and accepted, and chat_template_sort_left names every other `| sort` in a real tag.
void chat_template_sort_variants_unit() {
  using J = nlohmann::json;
  const auto render = [](const std::string& tpl, bool rewrite = true) {
    try {
      const auto ctx = minja::Context::make(minja::Value(nlohmann::ordered_json::parse(J::object().dump())));
      return minja::Parser::parse(rewrite ? chat_template_sort_rewritten(tpl) : tpl, {false, false, false})->render(ctx);
    } catch (const std::exception& e) {
      return std::string("(error: ") + e.what() + ")";
    }
  };
  const std::string decl = "{%- set st = namespace(l=[{'position': 2, 'v': 'a'}, {'position': 1, 'v': 'b'}, {'position': 2, 'v': 'c'}, {'position': 1, 'v': 'd'}]) -%}";
  const std::string show = "{% for x in st.l %}{{ x.v }}{% endfor %}";
  const std::string tag = "{% set st.l = st.l | sort(attribute='position') %}";
  std::string out = render(decl + "{%- set st.l = st.l | sort(attribute='position') -%}" + show);
  check(out == "bdac", "sort rewrite: stable, ties in input order", out);
  out = render(decl + "{% set st.l = st.l|sort(attribute=\"position\") %}" + show);
  check(out == "bdac", "sort rewrite: double quotes, no spaces, no dashes", out);
  out = render("A\n{% set st = namespace(l=[{'position': 1}]) %}\nB{% set st.l = st.l | sort( attribute = 'position' ) %}\nC");
  check(out == "A\n\nB\nC", "sort rewrite: the tag's whitespace is kept when it has no dashes", out);
  out = render("{%- set p = namespace(l=[{'position': 3, 'v': 'x'}, {'position': 1, 'v': 'y'}], m=[{'position': 2, 'v': 'u'}, {'position': 0, 'v': 'w'}]) -%}"
               "{%- set p.l = p.l | sort(attribute='position') -%}{%- set p.m = p.m | sort(attribute='position') -%}"
               "{% for x in p.l %}{{ x.v }}{% endfor %}{% for x in p.m %}{{ x.v }}{% endfor %}");
  check(out == "yxwu", "sort rewrite: two sorts in one template", out);
  out = render("{%- set c = namespace(l=[{'position': 10, 'v': 'x'}, {'position': 9, 'v': 'y'}, {'position': 100, 'v': 'z'}]) -%}"
               "{%- set c.l = c.l | sort(attribute='position') -%}{% for x in c.l %}{{ x.v }}{% endfor %}");
  check(out == "yxz", "sort rewrite: integer positions compare as integers (9, 10, 100)", out);
  check(chat_template_sort_rewritten("no sort here") == "no sort here", "sort rewrite: a template without it is unchanged");
  // the rewrite's helper names never overwrite the template's own variables
  out = render("{%- set srt_st_l = 'keep1' -%}{%- set ins_st_l = 'keep2' -%}{%- set srt_item_st_l = 'keep3' -%}{%- set srt_kept_st_l = 'keep4' -%}{%- set item = 'keep5' -%}{%- set kept = 'keep6' -%}"
               + decl + tag + show + "|{{ srt_st_l }}{{ ins_st_l }}{{ srt_item_st_l }}{{ srt_kept_st_l }}{{ item }}{{ kept }}");
  check(out == "bdac|keep1keep2keep3keep4keep5keep6", "sort rewrite: a template's own srt_/ins_/item/kept variables survive the rewrite", out);
  out = render(decl + tag + "{%- set srt_st_l = 'later' -%}" + show + "{{ srt_st_l }}");
  check(out == "bdaclater", "sort rewrite: a variable set after the sort and named like its helper is the template's", out);
  out = render("{%- set p = namespace(l=[{'position': 2, 'v': 'x'}, {'position': 1, 'v': 'y'}]) -%}{%- set p.l = p.l | sort(attribute='position') -%}"
               "{%- set p.l = p.l | sort(attribute='position') -%}{% for x in p.l %}{{ x.v }}{% endfor %}");
  check(out == "yx", "sort rewrite: the same sort twice (their helper names differ)", out);
  // text that only prints the tag stays as it is
  const std::string raw = "{% raw %}" + tag + "{% endraw %}";
  check(chat_template_sort_rewritten(raw) == raw, "sort rewrite: a raw block is not rewritten");
  const std::string str = "{{ \"{% set st.l = st.l | sort(attribute='position') %}\" }}";
  check(chat_template_sort_rewritten(str) == str, "sort rewrite: a string literal is not rewritten");
  check(render(str) == "{% set st.l = st.l | sort(attribute='position') %}", "sort rewrite: a string literal prints the tag verbatim", render(str));
  const std::string cmt = "{# " + tag + " #}x";
  check(chat_template_sort_rewritten(cmt) == cmt, "sort rewrite: a comment is not rewritten");
  check(render(cmt) == "x", "sort rewrite: a comment renders nothing", render(cmt));
  check(chat_template_sort_left(raw).empty() && chat_template_sort_left(str).empty() && chat_template_sort_left(cmt).empty(),
        "sort left: a raw block, a string and a comment naming sort pass");
  check(chat_template_sort_left(chat_template_sort_rewritten(decl + tag)).empty(), "sort left: nothing after the rewrite");
  // a template that defines its own `sort` macro or callable works in minja as-is: neither rewritten nor refused
  const std::string macro_sort = "{% macro sort(x) %}local:{{ x }}{% endmacro %}\n{{ 'hello' | sort }}";
  check(chat_template_sort_left(macro_sort).empty(), "sort left: a template defining {% macro sort(x) %} passes",
        chat_template_sort_left(macro_sort));
  check(chat_template_sort_rewritten(macro_sort) == macro_sort,
        "sort rewrite: a template defining {% macro sort(x) %} is not rewritten");
  check(render(macro_sort) == "\nlocal:hello", "sort macro: minja renders the template's own sort macro",
        render(macro_sort));
  const std::string macro_plus_tag = "{%- macro sort(x, attribute='') -%}custom{%- endmacro -%}" + decl + tag;
  check(chat_template_sort_rewritten(macro_plus_tag) == macro_plus_tag,
        "sort rewrite: a template with its own sort macro keeps its sort tag verbatim");
  check(chat_template_sort_left(macro_plus_tag).empty(),
        "sort left: a template with its own sort macro passes even with sort(attribute='position')");
  const std::string set_sort = "{% macro my_sort(x) %}s:{{ x }}{% endmacro %}{% set sort = my_sort %}{{ 'hi' | sort }}";
  check(chat_template_sort_left(set_sort).empty(), "sort left: a template binding {% set sort = ... %} passes");
  check(render(set_sort) == "s:hi", "sort set: minja renders a callable bound to sort", render(set_sort));
  check(!chat_template_sort_left("{# {% macro sort(x) %}{% endmacro %} #}{{ 'hello' | sort }}").empty(),
        "sort left: a commented macro sort does not suppress the guard");
  check(!chat_template_sort_left("{% raw %}{% macro sort(x) %}{% endraw %}{{ 'hello' | sort }}").empty(),
        "sort left: a raw macro sort does not suppress the guard");
  // every other sort is refused, with its line
  const std::string other = "{{ a }}\n  {%- set st.l = st.l | sort(attribute='name') -%}";
  check(chat_template_sort_rewritten(other) == other, "sort rewrite: another attribute is not rewritten");
  check(chat_template_sort_left(other) == "{%- set st.l = st.l | sort(attribute='name') -%}", "sort left: another attribute is refused, its line named", chat_template_sort_left(other));
  check(!chat_template_sort_left("{% set a = a | sort(attribute='position', reverse=true) %}").empty(), "sort left: reverse is refused");
  check(!chat_template_sort_left("{% for x in items | sort(attribute='position') %}{% endfor %}").empty(), "sort left: a sort in a for is refused");
  check(!chat_template_sort_left("{{ x | sort }}").empty() && !chat_template_sort_left("{{ x|sort }}").empty(), "sort left: a bare sort is refused");
  check(chat_template_sort_left("{# c #}\n{{ x }}\n  {%- if y | sort -%}").find("if y | sort") != std::string::npos, "sort left: a real filter after a comment is found");
  check(chat_template_sort_left("lists are shown | sort of {{ x }}").empty(), "sort left: text outside tags passes");
  // dictionary braces: a "}}" inside {{ }} closes the tag only outside them
  check(!chat_template_sort_left("{{ [{'outer': {'inner': 1}}] | sort }}").empty(), "sort left: a sort after nested dictionary braces is refused");
  check(!chat_template_sort_left("{{ {'a': 1}}} {% if x | sort %}{% endif %}").empty(), "sort left: a tag that ends right after a dictionary is closed there, the next sort is found");
  check(chat_template_sort_left("{{ {'a': {'b': 1}} }}{{ '| sort' }}").empty(), "sort left: nested dictionary braces then a string naming sort passes");
  check(!chat_template_sort_left("{% set d = {'k': {'j': 1}} | sort %}").empty(), "sort left: a sort after a dictionary in a {% %} tag is refused");
  check(chat_template_sort_left("{{ sorted_items }} {{ x | sorted }}").empty(), "sort left: a longer word is not sort");
  check(chat_template_sort_left("{% raw %}{{ x | sort }}{% endraw %}{{ y }}").empty(), "sort left: a raw body passes");
}

// GLM and Hy4 output parsing on a byte-level vocabulary: issue 1400's malformed calls, typed values, and Hy4's
// :opensource tags as added (non-special) tokens. No model folder needed.
void glm_hy4_parser_unit() {
  nlohmann::json vocab = nlohmann::json::object(), added = nlohmann::json::array();
  for (int b = 0, n = 0; b < 256; ++b) {
    const bool keep = (b >= '!' && b <= '~') || (b >= 0xA1 && b <= 0xAC) || (b >= 0xAE && b <= 0xFF);
    const uint32_t c = keep ? uint32_t(b) : uint32_t(256 + n++);
    vocab[c < 0x80 ? std::string(1, char(c)) : std::string{char(0xC0 | (c >> 6)), char(0x80 | (c & 0x3F))}] = b;
  }
  int id = 256;
  for (const char* t : {"<think:opensource>", "</think:opensource>", "<tool_call:opensource>", "</tool_call:opensource>",
                        "<tool_calls:opensource>", "</tool_calls:opensource>", "<arg_key:opensource>",
                        "</arg_key:opensource>", "<arg_value:opensource>", "</arg_value:opensource>",
                        "<think>", "</think>", "<tool_call>", "</tool_call>"})
    added.push_back({{"id", id++}, {"content", t}, {"special", false}});
  char path[] = "/tmp/api_test_hy4tok.XXXXXX";
  const int fd = mkstemp(path);
  if (fd < 0) {
    check(false, "hy4 parser: mkstemp");
    return;
  }
  close(fd);
  if (FILE* f = fopen(path, "w")) {
    fputs(nlohmann::json{{"added_tokens", added}, {"normalizer", nullptr}, {"pre_tokenizer", nullptr},
                         {"model", {{"type", "BPE"}, {"vocab", vocab}, {"merges", nlohmann::json::array()}}}}
              .dump()
              .c_str(),
          f);
    fclose(f);
  }
  Tokenizer tok;
  tok.load(path);
  unlink(path);
  const ojson tools = ojson::parse(R"([
    {"type": "function", "function": {"name": "read_file", "parameters": {"type": "object", "properties": {
      "path": {"type": "string"}, "start_line": {"type": "integer"}}}}},
    {"type": "function", "function": {"name": "search", "parameters": {"type": "object", "properties": {
      "query": {"type": "string"}, "filters": {"type": "object"}}}}}])");
  struct Out {
    std::string content, reasoning;
    std::vector<ToolCall> calls;
    std::vector<ChatDelta> deltas;
  };
  const auto run = [&](const std::string& text, bool parse_tools, bool ended = true,
                       CallFormat fmt = CallFormat::Hy4) {
    const std::string sfx = fmt == CallFormat::Hy4 ? ":opensource" : "";
    OutputParser p(tok, tok.find("<think" + sfx + ">"), tok.find("</think" + sfx + ">"),
                   tok.find("<tool_call" + sfx + ">"), tok.find("</tool_call" + sfx + ">"), false, parse_tools, tools,
                   false, false, {}, fmt);
    Out o;
    const auto add = [&](const ChatDelta& d) {
      o.content += d.content;
      o.reasoning += d.reasoning;
      for (auto& c : d.tool_calls) o.calls.push_back(c);
      o.deltas.push_back(d);
    };
    for (int i : tok.encode(text)) add(p.push(i));
    add(p.finish(ended));
    return o;
  };
  for (const auto& [label, text, name, args] :
       std::vector<std::tuple<std::string, std::string, std::string, ojson>>{
           {"form A", "<tool_call>write<arg_key><arg_key>content</arg_key><arg_value># Handoff ...\nnext line\n"
                      "</arg_value><arg_key>path</arg_key><arg_value>.handoff.md</arg_value></tool_call>",
            "write", {{"content", "# Handoff ...\nnext line\n"}, {"path", ".handoff.md"}}},
           {"form B", "<tool_call>edit<arg_key>path</arg_key><arg_value>{worktree}/scripts/test_x.py</arg_value>"
                      "<arg_key>oldString</arg_key><arg_value>...</arg_value><arg_key>newString</arg_key>"
                      "<arg_value>...</arg_value><arg_key>oldString_is_replace</arg_key><arg_key>path</arg_key>"
                      "<arg_value>{worktree}/scripts/test_x.py</arg_value></tool_call>",
            "edit", {{"path", "{worktree}/scripts/test_x.py"}, {"oldString", "..."}, {"newString", "..."}}},
            {"trailing missing value", "<tool_call>read_file<arg_key>path</arg_key><arg_value>a.txt</arg_value>"
                                       "<arg_key>start_line</arg_key> \n</tool_call>",
             "read_file", {{"path", "a.txt"}}},
            {"only missing value", "<tool_call>read_file<arg_key>path</arg_key></tool_call>",
             "read_file", ojson::object()},
            {"missing duplicate value", "<tool_call>read_file<arg_key>path</arg_key><arg_value>a.txt</arg_value>"
                                        "<arg_key>path</arg_key></tool_call>",
             "read_file", {{"path", "a.txt"}}}}) {
    for (CallFormat fmt : {CallFormat::Glm, CallFormat::Hy4}) {
      std::string input = text;
      if (fmt == CallFormat::Hy4) {
        for (size_t pos = 0; (pos = input.find('>', pos)) != std::string::npos; pos += 12)
          input.insert(pos, ":opensource");
      }
      const std::string tag = std::string(fmt == CallFormat::Glm ? "glm" : "hy4") + " parser: issue 1400 " + label;
      const Out parsed = run(input, true, true, fmt);
      check(parsed.content.empty() && parsed.reasoning.empty() && parsed.calls.size() == 1 &&
                parsed.calls[0].name == name && ojson::parse(parsed.calls[0].arguments) == args,
            tag, parsed.content);
      const auto res = finished(parsed.deltas, 1);
      const auto calls = chat_tool_calls(res.tool_calls, 0, false);
      check(calls.size() == 1 && calls[0]["function"]["name"] == name &&
                ojson::parse(calls[0]["function"]["arguments"].get<std::string>()) == args,
            tag + " chat reply");
      ChatCompletionsStream cw("chat", "m", 1);
      std::string wire = cw.begin(res);
      for (const auto& d : parsed.deltas) wire += cw.delta(d);
      wire += cw.end(res);
      const size_t done = wire.find("data: [DONE]");
      std::string content, reason;
      ojson streamed = ojson::array();
      for (const auto& e : parse_sse(wire.substr(0, done))) {
        const auto& choice = e.data["choices"][0];
        const auto& delta = choice["delta"];
        if (delta.contains("content")) content += delta["content"].get<std::string>();
        if (delta.contains("tool_calls")) for (auto c : delta["tool_calls"]) {
          c.erase("index");
          streamed.push_back(std::move(c));
        }
        if (choice["finish_reason"].is_string()) reason = choice["finish_reason"];
      }
      check(done != std::string::npos && content.empty() && streamed == calls && reason == "tool_calls",
            tag + " chat stream");
      const Out off = run(input, false, true, fmt);
      check(off.calls.empty() && off.content == input, tag + " tools off keeps text", off.content);
    }
  }
  const std::string two =
      "<tool_calls:opensource><tool_call:opensource>read_file<arg_key:opensource>path</arg_key:opensource>"
      "<arg_value:opensource>src/main.py</arg_value:opensource><arg_key:opensource>start_line</arg_key:opensource>"
      "<arg_value:opensource>3</arg_value:opensource></tool_call:opensource><tool_call:opensource>search"
      "<arg_key:opensource>query</arg_key:opensource><arg_value:opensource>a \"b\"</arg_value:opensource>"
      "<arg_key:opensource>filters</arg_key:opensource><arg_value:opensource>{\"ext\": [\"py\"]}"
      "</arg_value:opensource></tool_call:opensource></tool_calls:opensource>\n";
  Out o = run("I'll look.\n" + two, true);
  check(o.calls.size() == 2 && o.calls[0].name == "read_file" &&
            ojson::parse(o.calls[0].arguments) == ojson({{"path", "src/main.py"}, {"start_line", 3}}) &&
            o.calls[1].name == "search" &&
            ojson::parse(o.calls[1].arguments) == ojson({{"query", "a \"b\""}, {"filters", {{"ext", {"py"}}}}}),
        "hy4 parser: two calls in one list, typed values", o.calls.size() == 2 ? o.calls[0].arguments + " " + o.calls[1].arguments : "");
  check(o.content == "I'll look.", "hy4 parser: the text before the list, nothing of the list's tags", o.content);
  o = run("<think:opensource>plan</think:opensource>" + two, true);
  check(o.calls.size() == 2 && o.reasoning == "plan" && o.content.empty(), "hy4 parser: calls after reasoning",
        o.reasoning + "|" + o.content);
  o = run(two, false);
  check(o.calls.empty() && o.content == two.substr(0, two.size() - 1),  // the turn's trailing newline dropped
        "hy4 parser: tools off, the tags stay text", o.content);
  const std::string bad = "<tool_call:opensource>read file<arg_key:opensource>path</arg_key:opensource>"
                          "</tool_call:opensource>";
  o = run("<tool_calls:opensource>" + bad + "</tool_calls:opensource>", true);
  check(o.calls.empty() && o.content == bad, "hy4 parser: a malformed call returned as its text", o.content);
  const std::string cut = "<tool_call:opensource>read_file<arg_key:opensource>pa";
  o = run("<tool_calls:opensource>" + cut, true, false);
  check(o.calls.empty() && o.content == cut, "hy4 parser: a call cut by max_tokens returned with its own tag",
        o.content);
}

// a4::default_arena (Hy4-flash's expert store): every expert only with room left for a conversation in the budget and
// the working set, the 42% rule otherwise; the 128 GB M5 Max's measured numbers, the review's 108 GB working set, a
// lowered --mem-budget, and a 48 GB Mac
void a4_arena_unit() {
  const double G = 1e9;
  const size_t all = size_t(83.58 * G), ram128 = size_t(137.44 * G), ram48 = size_t(51.54 * G);
  bool every = false;
  size_t b = a4::default_arena(size_t(115.45 * G), size_t(11.01 * G), ram128, all, size_t(110.83 * G), &every);
  check(every && b == all, "a4 arena: 128 GB M5 Max, every expert", std::to_string(b));
  b = a4::default_arena(size_t(108 * G), size_t(20 * G), ram128, all, 0, &every);
  check(!every && b == size_t(0.42 * double(ram128)), "a4 arena: a working set without room for KV, the 42% rule",
        std::to_string(b));
  b = a4::default_arena(size_t(115.45 * G), size_t(11.01 * G), ram128, all, size_t(80 * G), &every);
  check(!every && b == size_t(0.42 * double(ram128)), "a4 arena: --mem-budget 80, the 42% rule", std::to_string(b));
  b = a4::default_arena(size_t(38.65 * G), size_t(9 * G), ram48, all, 0, &every);
  check(!every && b == size_t(0.42 * double(ram48)), "a4 arena: 48 GB Mac, the 42% rule", std::to_string(b));
}

// Hy4Flash::plan from a plan folder (hub::plan_dir: config.json and every *.safetensors cut to its header, no index)
// equals its plan from the downloaded folder (index and whole files): before download the trunk counted 0 bytes, so a
// 16 GB Mac took the 134 GB pack as fitting (#1366's review)
void hy4_plan_unit() {
  char t1[] = "/tmp/api_test_hy4plan.XXXXXX", t2[] = "/tmp/api_test_hy4full.XXXXXX";
  if (!mkdtemp(t1) || !mkdtemp(t2)) {
    check(false, "hy4 plan: mkdtemp");
    return;
  }
  const std::string plan = t1, full = t2;
  const nlohmann::json cfg = {{"model_type", "hy_v4_flash"}, {"quantization", {{"bits", 4}, {"group_size", 64}}},
                              {"text_config", {{"layer_types", {"full_attention", "sliding_attention"}}}}};
  // file -> its tensors (name, bytes); the trunk's 4,096 B, one MoE layer's experts, an Engram table (mapped, not counted)
  const std::vector<std::pair<std::string, std::vector<std::pair<std::string, size_t>>>> files = {
      {"model-00001-of-00001.safetensors", {{"model.embed_tokens.weight", 4096}}},
      {"model-experts-L01.safetensors", {{"model.layers.1.mlp.switch_mlp.gate_proj.weight", 1024},
                                         {"model.layers.1.mlp.switch_mlp.up_proj.weight", 1024},
                                         {"model.layers.1.mlp.switch_mlp.down_proj.weight", 1024}}},
      {"model-engram-L01.safetensors", {{"model.layers.1.engram_layer.multi_head_embedding.embedding.weight", 8192}}}};
  nlohmann::json index = {{"weight_map", nlohmann::json::object()}};
  size_t trunk = 0, experts = 0;
  for (const auto& [f, ts] : files) {
    nlohmann::json h = nlohmann::json::object();
    size_t off = 0;
    for (const auto& [n, b] : ts) {
      h[n] = {{"dtype", "U8"}, {"shape", {b}}, {"data_offsets", {off, off + b}}};
      off += b;
      index["weight_map"][n] = f;
    }
    const std::string hs = h.dump();
    const uint64_t len = hs.size();
    const size_t total = 8 + hs.size() + off;
    (f.rfind("model-experts", 0) == 0 ? experts : f.rfind("model-engram", 0) == 0 ? off : trunk) += total;
    for (const std::string& d : {plan, full}) {
      FILE* o = fopen((d + "/" + f).c_str(), "wb");
      if (!o) continue;
      fwrite(&len, 8, 1, o);
      fwrite(hs.data(), 1, hs.size(), o);
      if (d == full) {  // the data, as a download has it; the plan folder stops at the header
        const std::vector<char> zero(off, 0);
        fwrite(zero.data(), 1, zero.size(), o);
      }
      fclose(o);
    }
  }
  for (const std::string& d : {plan, full})
    if (FILE* o = fopen((d + "/config.json").c_str(), "w")) fputs(cfg.dump().c_str(), o), fclose(o);
  if (FILE* o = fopen((full + "/model.safetensors.index.json").c_str(), "w")) fputs(index.dump().c_str(), o), fclose(o);
  const MemPlan a = Hy4Flash::plan(plan, 1024), b = Hy4Flash::plan(full, 1024);
  check(a.streamed == experts && b.streamed == experts, "hy4 plan: the experts' files counted as streamed from headers",
        std::to_string(a.streamed) + " " + std::to_string(b.streamed) + " want " + std::to_string(experts));
  check(a.weights == b.weights && a.weights >= trunk && a.store_all == b.store_all && a.store_least == b.store_least,
        "hy4 plan: a plan folder plans as the downloaded one", std::to_string(a.weights) + " vs " + std::to_string(b.weights));
  for (const std::string& d : {plan, full}) {
    for (const auto& [f, _] : files) unlink((d + "/" + f).c_str());
    unlink((d + "/config.json").c_str());
    unlink((d + "/model.safetensors.index.json").c_str());
    rmdir(d.c_str());
  }
}

void inkling2_plan_unit() {
  char t1[] = "/tmp/api_test_ink2plan.XXXXXX", t2[] = "/tmp/api_test_ink2full.XXXXXX";
  if (!mkdtemp(t1) || !mkdtemp(t2)) {
    check(false, "inkling2 plan: mkdtemp");
    return;
  }
  const std::string plan = t1, full = t2;
  const nlohmann::json cfg = {
      {"model_type", "inkling2_loop"},
      {"text_config",
       {{"model_type", "inkling2_loop_text"},
        {"hidden_size", 2048},
        {"num_hidden_layers", 24},
        {"vocab_size", 201024},
        {"unpadded_vocab_size", 200058},
        {"num_attention_heads", 16},
        {"num_key_value_heads", 2},
        {"head_dim", 128},
        {"d_rel", 16},
        {"rel_extent", 1024},
        {"sliding_window_size", 1024},
        {"n_layers_per_attn_res_block", 6},
        {"n_routed_experts", 128},
        {"num_experts_per_tok", 8},
        {"intermediate_size", 1152},
        {"local_layer_ids", {0, 1, 2, 3, 4, 6, 7, 8, 9, 10, 12, 13, 14, 15, 16, 18, 19, 20, 21, 22}},
        {"loop_config", {{"core_start", 6}, {"core_end", 18}, {"num_passes", 3}, {"gate_rank", 64}}}}}};
  // model.llm.* weights count; model.visual.* and companion mtp.* are ignored by Inkling2::plan (text-only)
  const size_t llm_bytes = 4096;
  nlohmann::json main_h = nlohmann::json::object();
  main_h["model.llm.embed_tokens.weight"] = {{"dtype", "BF16"}, {"shape", {2048}}, {"data_offsets", {0, llm_bytes}}};
  main_h["model.visual.patch_embed.weight"] = {
      {"dtype", "BF16"}, {"shape", {1024}}, {"data_offsets", {llm_bytes, llm_bytes + 2048}}};
  nlohmann::json mtp_h = nlohmann::json::object();
  mtp_h["fuse_weight"] = {{"dtype", "BF16"}, {"shape", {1024}}, {"data_offsets", {0, 2048}}};
  auto write_sf = [&](const std::string& path, const nlohmann::json& h, size_t data_bytes, bool write_data) {
    const std::string hs = h.dump();
    const uint64_t len = hs.size();
    FILE* o = fopen(path.c_str(), "wb");
    if (!o) return;
    fwrite(&len, 8, 1, o);
    fwrite(hs.data(), 1, hs.size(), o);
    if (write_data && data_bytes > 0) {
      const std::vector<char> zero(data_bytes, 0);
      fwrite(zero.data(), 1, zero.size(), o);
    }
    fclose(o);
  };
  for (const std::string& d : {plan, full}) {
    write_sf(d + "/model-00001-of-00001.safetensors", main_h, llm_bytes + 2048, d == full);
    write_sf(d + "/mtp.safetensors", mtp_h, 2048, d == full);
    if (FILE* o = fopen((d + "/config.json").c_str(), "w")) fputs(cfg.dump().c_str(), o), fclose(o);
  }
  const MemPlan a = Inkling2::plan(plan, 512), b = Inkling2::plan(full, 512);
  check(a.weights == llm_bytes && a.weights == b.weights && a.kv_per_pos == b.kv_per_pos &&
            a.slot_state == b.slot_state && a.activations == b.activations,
        "inkling2 plan: a header-only plan folder plans identically to a downloaded folder",
        std::to_string(a.weights) + " vs " + std::to_string(b.weights));
  for (const std::string& d : {plan, full}) {
    unlink((d + "/model-00001-of-00001.safetensors").c_str());
    unlink((d + "/mtp.safetensors").c_str());
    unlink((d + "/config.json").c_str());
    rmdir(d.c_str());
  }
}

void inkling2_unit() {
  // 1. render_inkling2_chat() exact parity against Jinja2 chat_template.jinja renderings
  {
    ChatRequest r;
    r.messages = ojson::array({{{"role", "user"}, {"content", "Hello!"}}});
    r.effort = "high";
    check(render_inkling2_chat(r) ==
              "<|message_system|><|content_text|>Thinking effort level: 0.9<|end_message|>"
              "<|message_user|><|content_text|>Hello!<|end_message|>",
          "inkling2 render: basic high");
  }
  {
    ChatRequest r;
    r.messages = ojson::array({{{"role", "system"}, {"content", "You are terse."}},
                               {{"role", "user"}, {"content", "Reply with one word: 2+2="}}});
    r.template_kwargs = {{"reasoning_effort", "none"}};
    check(render_inkling2_chat(r) ==
              "<|message_system|><|content_text|>You are terse.<|end_message|>"
              "<|message_system|><|content_text|>Thinking effort level: 0<|end_message|>"
              "<|message_user|><|content_text|>Reply with one word: 2+2=<|end_message|>",
          "inkling2 render: basic none");
  }
  {
    ChatRequest r;
    r.tools = J(R"([{
      "type": "function",
      "function": {
        "name": "GetWeather",
        "description": "Fetch weather",
        "parameters": {
          "type": "object",
          "properties": {
            "City": {"type": "string"},
            "units": {"type": "string"},
            "Alt": {"type": "integer"}
          },
          "required": ["City"]
        }
      }
    }])");
    r.messages = J(R"([
      {"role": "user", "content": "Weather in Taipei?"},
      {
        "role": "assistant",
        "content": "",
        "tool_calls": [{
          "id": "call_1",
          "type": "function",
          "function": {
            "name": "GetWeather",
            "arguments": {"units": "c", "City": "Taipei", "Alt": {"z": 1, "A": 2}}
          }
        }]
      },
      {"role": "tool", "tool_call_id": "call_1", "content": "25C"}
    ])");
    // Real chat_template.jinja: line 36 uses tojson(sort_keys=true) (recursive alphabetical sort), while line 116 uses
    // args | dictsort(case_sensitive=true) (byte-wise top-level sort) and line 117 keeps nested key order unchanged.
    const std::string want =
        "<|message_system|>tool_declare<|content_xml|>[{"
        "\"description\":\"Fetch weather\",\"name\":\"GetWeather\","
        "\"parameters\":{\"properties\":{\"Alt\":{\"type\":\"integer\"},\"City\":{\"type\":\"string\"},"
        "\"units\":{\"type\":\"string\"}},\"required\":[\"City\"],\"type\":\"object\"},\"type\":\"function\"}]"
        "<|end_message|>"
        "<|message_system|><|content_text|>Thinking effort level: 0.9<|end_message|>"
        "<|message_user|><|content_text|>Weather in Taipei?<|end_message|>"
        "<|message_model|>GetWeather<|content_invoke_tool_json|>"
        "{\"name\":\"GetWeather\",\"args\":{\"Alt\":{\"z\":1,\"A\":2},\"City\":\"Taipei\",\"units\":\"c\"}}"
        "<|end_message|>"
        "<|content_model_end_sampling|>"
        "<|message_tool|>GetWeather<|content_text|>25C<|end_message|>";
    const std::string got = render_inkling2_chat(r);
    check(got == want, "inkling2 render: mixed-case tools and args dictsort", got);
  }
  {
    auto check_effort = [&](const char* label, ChatRequest req, const std::string& want_lvl,
                            const std::string& want_val) {
      req.messages = ojson::array({{{"role", "user"}, {"content", "Hi"}}});
      const std::string lvl = inkling2_thinking_level(req);
      const std::string rendered = render_inkling2_chat(req);
      const std::string want_sys = "<|message_system|><|content_text|>Thinking effort level: " + want_val + "<|end_message|>";
      check(lvl == want_lvl && rendered.rfind(want_sys, 0) == 0,
            std::string("inkling2 effort parity: ") + label, lvl + " / " + rendered);
    };
    {
      ChatRequest r;
      r.effort = "high";
      r.template_kwargs = {{"reasoning_effort", "low"}};
      check_effort("template reasoning_effort overrides r.effort", r, "low", "0.2");
    }
    {
      ChatRequest r;
      r.effort = "high";
      r.template_kwargs = {{"reasoning_effort", 0.5}};
      check_effort("numeric reasoning_effort overrides r.effort", r, "0.5", "0.5");
    }
    {
      ChatRequest r;
      r.effort = "medium";
      r.template_kwargs = {{"reasoning_effort", nullptr}};
      check_effort("null template reasoning_effort falls back to r.effort", r, "medium", "0.7");
    }
    {
      ChatRequest r;
      r.thinking_budget = 0;
      check_effort("thinking_budget 0 resolves to none/0", r, "none", "0");
    }
    {
      ChatRequest r;
      r.think_cap = 0;
      check_effort("think_cap 0 resolves to none/0", r, "none", "0");
    }
    {
      ChatRequest r;
      r.think_cap = 0;
      r.effort = "high";
      check_effort("think_cap 0 overrides r.effort", r, "none", "0");
    }
    {
      ChatRequest r;
      r.think_cap = 0;
      r.template_kwargs = {{"reasoning_effort", "high"}};
      check_effort("think_cap 0 overrides template reasoning_effort", r, "none", "0");
    }
    {
      ChatRequest r;
      r.template_kwargs = {{"enable_thinking", false}};
      check_effort("enable_thinking false resolves to none/0", r, "none", "0");
    }
    check_effort("default resolves to high/0.9", ChatRequest{}, "high", "0.9");
  }

  // 2. Inline minimal O200k byte-level Tokenizer + OutputParser (CallFormat::Inkling2) + LogitMask (CI-runnable)
  {
    nlohmann::json vocab = nlohmann::json::object(), added = nlohmann::json::array();
    for (int b = 0, n = 0; b < 256; ++b) {
      const bool keep = (b >= '!' && b <= '~') || (b >= 0xA1 && b <= 0xAC) || (b >= 0xAE && b <= 0xFF);
      const uint32_t c = keep ? uint32_t(b) : uint32_t(256 + n++);
      vocab[c < 0x80 ? std::string(1, char(c)) : std::string{char(0xC0 | (c >> 6)), char(0x80 | (c & 0x3F))}] = b;
    }
    const std::vector<std::pair<int, const char*>> specials = {
        {199999, "<|endoftext|>"},
        {200000, "<|message_user|>"},
        {200001, "<|message_model|>"},
        {200002, "<|message_system|>"},
        {200003, "<|message_tool|>"},
        {200004, "<|content_text|>"},
        {200005, "<|content_thinking|>"},
        {200006, "<|end_message|>"},
        {200007, "<|content_invoke_tool_json|>"},
        {200008, "<|content_invoke_tool_text|>"},
        {200009, "<|content_tool_error|>"},
        {200010, "<|content_model_end_sampling|>"},
    };
    for (const auto& [sid, name] : specials)
      added.push_back({{"id", sid}, {"content", name}, {"special", true}});
    const std::string o200k_re =
        "[^\\r\\n\\p{L}\\p{N}]?[\\p{Lu}\\p{Lt}\\p{Lm}\\p{Lo}\\p{M}]*[\\p{Ll}\\p{Lm}\\p{Lo}\\p{M}]+"
        "(?i:'s|'t|'re|'ve|'m|'ll|'d)?|"
        "[^\\r\\n\\p{L}\\p{N}]?[\\p{Lu}\\p{Lt}\\p{Lm}\\p{Lo}\\p{M}]+[\\p{Ll}\\p{Lm}\\p{Lo}\\p{M}]*"
        "(?i:'s|'t|'re|'ve|'m|'ll|'d)?|"
        "\\p{N}{1,3}| ?[^\\s\\p{L}\\p{N}]+[\\r\\n/]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+";
    const nlohmann::json tj = {
        {"added_tokens", added},
        {"normalizer", nullptr},
        {"pre_tokenizer",
         {{"type", "Sequence"},
          {"pretokenizers",
           nlohmann::json::array({{{"type", "Split"},
                                   {"pattern", {{"Regex", o200k_re}}},
                                   {"behavior", "Isolated"},
                                   {"invert", false}},
                                  {{"type", "ByteLevel"},
                                   {"add_prefix_space", false},
                                   {"trim_offsets", true},
                                   {"use_regex", false}}})}}},
        {"model", {{"type", "BPE"}, {"vocab", vocab}, {"merges", nlohmann::json::array()}}},
    };
    char tpath[] = "/tmp/api_test_ink2tok.XXXXXX";
    const int tfd = mkstemp(tpath);
    if (tfd < 0) {
      check(false, "inkling2: mkstemp tok");
      return;
    }
    close(tfd);
    if (FILE* f = fopen(tpath, "w")) fputs(tj.dump().c_str(), f), fclose(f);
    Tokenizer tok;
    tok.load(tpath);
    unlink(tpath);

    const ojson tools = J(R"([{"type":"function","function":{"name":"get_weather","parameters":{"type":"object"}}}])");
    auto run_parse = [&](const std::string& gen) {
      OutputParser p(tok, tok.find("<|content_thinking|>"), tok.find("<|end_message|>"),
                     tok.find("<|content_invoke_tool_json|>"), tok.find("<|end_message|>"), false, true, tools, false,
                     true, {}, CallFormat::Inkling2);
      ChatResult out;
      for (int id : tok.encode(gen)) {
        const ChatDelta d = p.push(id);
        out.reasoning += d.reasoning;
        out.content += d.content;
        out.tool_calls.insert(out.tool_calls.end(), d.tool_calls.begin(), d.tool_calls.end());
      }
      const ChatDelta f = p.finish(true);
      out.reasoning += f.reasoning;
      out.content += f.content;
      out.tool_calls.insert(out.tool_calls.end(), f.tool_calls.begin(), f.tool_calls.end());
      return out;
    };
    const ChatResult r1 = run_parse(
        "<|message_model|><|content_thinking|>Step 1.<|end_message|><|message_model|><|content_text|> 4<|end_message|>");
    check(r1.reasoning == "Step 1." && r1.content == " 4" && r1.tool_calls.empty(),
          "inkling2 OutputParser: reasoning + content keeps leading space");
    const ChatResult r2 = run_parse(
        "<|content_thinking|>Need weather.<|end_message|>"
        "<|message_model|>get_weather<|content_invoke_tool_json|>{\"name\":\"get_weather\",\"args\":{\"city\":\"Taipei\"}}<|end_message|>"
        "<|message_model|>get_weather<|content_invoke_tool_json|>{\"name\":\"get_weather\",\"args\":{\"city\":\"Tokyo\"}}<|end_message|>");
    check(r2.reasoning == "Need weather." && r2.content.empty() && r2.tool_calls.size() == 2 &&
              r2.tool_calls[0].name == "get_weather" && r2.tool_calls[0].arguments == "{\"city\":\"Taipei\"}" &&
              r2.tool_calls[1].arguments == "{\"city\":\"Tokyo\"}",
          "inkling2 OutputParser: reasoning + 2 tool calls");

    // Inline LogitMask suppression on Inkling-2 vocab & protected special/EOS IDs
    char mpath[] = "/tmp/api_test_ink2mask.XXXXXX";
    const int mfd = mkstemp(mpath);
    if (mfd >= 0) {
      close(mfd);
      if (FILE* f = fopen(mpath, "w")) fputs(R"({"target_token_ids":[1,32,65,255]})", f), fclose(f);
      std::vector<int> prot{199999, 200006};
      for (const auto& [sid, _] : specials)
        if (std::find(prot.begin(), prot.end(), sid) == prot.end()) prot.push_back(sid);
      const TokenSuppressionMask mask = token_suppression_mask(read_token_suppression_file(mpath), 200058, prot);
      check(mask.count == 4 && mask.words.size() == (200058 + 31) / 32 &&
                (mask.words[0] & (1u << 1)) == 0 && (mask.words[1] & (1u << 0)) == 0 &&
                (mask.words[2] & (1u << 1)) == 0 && (mask.words[7] & (1u << 31)) == 0,
            "inkling2 inline token suppression mask clears exact bits");
      bool refused_special = false;
      try {
        (void)token_suppression_mask(nlohmann::json{200006}, 200058, prot);
      } catch (const std::runtime_error&) {
        refused_special = true;
      }
      check(refused_special, "inkling2 inline token suppression refuses protected EOS token");
      unlink(mpath);
    }

    // Inkling-2 ThinkControl sequence: <|message_model|> waits in kPre for <|content_thinking|> (or disarms on
    // <|content_text|>) and keeps OutputParser synchronized when <|end_message|> is forced.
    {
      const int m_tok = tok.find("<|message_model|>");
      const int open_tok = tok.find("<|content_thinking|>");
      const int close_tok = tok.find("<|end_message|>");
      const int text_tok = tok.find("<|content_text|>");
      const int call_tok = tok.find("<|content_invoke_tool_json|>");
      std::vector<uint8_t> ink2_pre(size_t(tok.vocab_size()), 0);
      if (m_tok >= 0 && size_t(m_tok) < ink2_pre.size()) ink2_pre[size_t(m_tok)] = 1;
      ThinkControl tc;
      tc.start(4, {close_tok}, open_tok, close_tok, call_tok, false, &ink2_pre);
      OutputParser p(tok, open_tok, close_tok, call_tok, close_tok, false, true, tools, false, true, {},
                     CallFormat::Inkling2);
      auto feed_tok = [&](int id, ChatResult& out) {
        tc.push(id);
        const ChatDelta d = p.push(id);
        out.reasoning += d.reasoning;
        out.content += d.content;
      };
      ChatResult out;
      const size_t mw = (size_t(tok.vocab_size()) + 31) / 32;
      std::vector<uint32_t> mask(mw, 0xffffffffu);
      auto is_forced = [&](int row_tok) -> int {
        tc.fill(mask.data(), mw, &row_tok, 0, 1, nullptr, 1);
        int cnt = 0, pick = -1;
        for (int w = 0; w < int(mw); ++w)
          for (int b = 0; b < 32; ++b)
            if (mask[size_t(w)] >> b & 1u) {
              ++cnt;
              if (cnt > 1) return -1;
              pick = w * 32 + b;
            }
        return cnt == 1 ? pick : -1;
      };
      feed_tok(m_tok, out);
      check(tc.armed() && !tc.in_reasoning() && tc.count() == 0,
            "inkling2 ThinkControl: <|message_model|> stays in kPre");
      feed_tok(open_tok, out);
      check(tc.armed() && tc.in_reasoning() && tc.count() == 0,
            "inkling2 ThinkControl: <|content_thinking|> enters kThink");
      for (int id : tok.encode("abc")) {
        if (is_forced(id) >= 0) break;
        feed_tok(id, out);
      }
      const int forced_tok = is_forced(tok.encode("d")[0]);
      check(forced_tok == close_tok && tc.count() == 3,
            "inkling2 ThinkControl: forces <|end_message|> at reasoning pos 3 for cap 4");
      feed_tok(forced_tok, out);
      check(!tc.armed() && tc.forced() && tc.count() == 4,
            "inkling2 ThinkControl: ends at exact cap 4 on forced <|end_message|>");
      for (int id : {m_tok, text_tok, tok.encode("4")[0], close_tok}) feed_tok(id, out);
      const ChatDelta tail = p.finish(true);
      out.reasoning += tail.reasoning;
      out.content += tail.content;
      check(out.reasoning == "abc" && out.content == "4",
            "inkling2 ThinkControl + OutputParser: forced close cleanly splits reasoning and content",
            out.reasoning + " | " + out.content);

      ThinkControl nt;
      nt.start(4, {close_tok}, open_tok, close_tok, call_tok, false, &ink2_pre);
      nt.push(m_tok);
      nt.push(text_tok);
      check(!nt.armed() && nt.count() == 0 && !nt.forced(),
            "inkling2 ThinkControl: <|message_model|><|content_text|> disarms cleanly");
    }
  }

  // 3. Inkling2::read_config & plan validation (valid plan uses 3x slot_state; bad shapes refuse with std::runtime_error)
  {
    char dir_tmpl[] = "/tmp/api_test_ink2cfg.XXXXXX";
    if (mkdtemp(dir_tmpl)) {
      const std::string dir = dir_tmpl;
      auto make_base_cfg = []() {
        return nlohmann::json{
            {"model_type", "inkling2_loop"},
            {"eos_token_id", 200006},
            {"text_config",
             {{"model_type", "inkling2_loop_text"},
              {"hidden_size", 2304},
              {"num_hidden_layers", 24},
              {"vocab_size", 201024},
              {"unpadded_vocab_size", 200058},
              {"num_attention_heads", 24},
              {"num_key_value_heads", 8},
              {"head_dim", 128},
              {"d_rel", 16},
              {"rel_extent", 1024},
              {"sliding_window_size", 1024},
              {"n_layers_per_attn_res_block", 6},
              {"n_routed_experts", 128},
              {"num_experts_per_tok", 8},
              {"intermediate_size", 1152},
              {"sconv_kernel_size", 4},
              {"n_shared_experts", 0},
              {"q_bias", false},
              {"o_bias", false},
              {"use_value_norm_no_gamma", true},
              {"attn_res_normalize_values", true},
              {"use_gate_bias", true},
              {"mlp_gate_softcap", 4.0},
              {"mlp_up_softcap", 25.0},
              {"local_layer_ids", {0, 1, 2, 3, 4, 6, 7, 8, 9, 10, 12, 13, 14, 15, 16, 18, 19, 20, 21, 22}},
              {"loop_config",
               {{"core_start", 6}, {"core_end", 18}, {"num_passes", 3}, {"gate_rank", 64}, {"is_varloop", false}}}}}};
      };
      auto write_cfg = [&](const nlohmann::json& j) {
        if (FILE* f = fopen((dir + "/config.json").c_str(), "w")) fputs(j.dump().c_str(), f), fclose(f);
      };
      write_cfg(make_base_cfg());
      const Ink2Config okc = Inkling2::read_config(dir);
      const MemPlan mp = Inkling2::plan(dir, 512);
      const MemPlan mp2048 = Inkling2::plan(dir, 2048);
      const size_t T2048 = 2048, H = size_t(okc.hidden), QD = size_t(okc.hq) * okc.head_dim;
      const size_t KVD = size_t(okc.hkv) * okc.head_dim, V = size_t(okc.vocab);
      const size_t expect_2048 =
          T2048 * (29 * H * 4 + 3 * QD * 4 + 2 * KVD * 4 + size_t(okc.hq) * okc.d_rel * 4 + size_t(okc.hq) * 4 +
                   4 * size_t(okc.hkv) * 4 + size_t(okc.hq) * okc.rel_extent * 4 + size_t(okc.n_experts) * 4 +
                   2 * size_t(okc.top_k) * 4 + size_t(okc.top_k) * okc.moe_I * 4) +
          size_t(okc.core_end - okc.core_start) * 4 * H * 4 + size_t(okc.num_layers) * 2 * okc.n_experts * 4 +
          size_t(okc.hq) * 64 * (2 + size_t(okc.head_dim)) * 4 + V * 4 + 2 * (V / 2048 + 2) * 64 * 4 + 2 * 64 * 4;
      check(Inkling2::is_model(dir) && okc.schedule.size() == 48 &&
                mp.slot_state == 3 * (Inkling2::ring_bytes_per_seq(okc, 512) + Inkling2::conv_bytes_per_seq(okc)) &&
                mp2048.activations >= expect_2048,
            "inkling2 read_config & plan (3x slot_state and chunk-2048 activations)");

      auto must_refuse = [&](const char* label, auto mutator) {
        nlohmann::json bad = make_base_cfg();
        mutator(bad);
        write_cfg(bad);
        bool refused_cfg = false, refused_plan = false;
        try {
          (void)Inkling2::read_config(dir);
        } catch (const std::runtime_error& e) {
          refused_cfg = dynamic_cast<const FatalError*>(&e) == nullptr;
        }
        try {
          (void)Inkling2::plan(dir, 512);
        } catch (const std::runtime_error& e) {
          refused_plan = dynamic_cast<const FatalError*>(&e) == nullptr;
        }
        check(refused_cfg && refused_plan, std::string("inkling2 refuses invalid config with runtime_error: ") + label);
      };
      must_refuse("hidden > 2304", [](nlohmann::json& j) { j["text_config"]["hidden_size"] = 2560; });
      must_refuse("hidden not mult 128", [](nlohmann::json& j) { j["text_config"]["hidden_size"] = 200; });
      must_refuse("head_dim != 128", [](nlohmann::json& j) { j["text_config"]["head_dim"] = 64; });
      must_refuse("n_routed_experts != 128", [](nlohmann::json& j) { j["text_config"]["n_routed_experts"] = 64; });
      must_refuse("top_k > 8", [](nlohmann::json& j) { j["text_config"]["num_experts_per_tok"] = 16; });
      must_refuse("gate_rank != 64", [](nlohmann::json& j) { j["text_config"]["loop_config"]["gate_rank"] = 32; });
      must_refuse("core_start unaligned to block",
                  [](nlohmann::json& j) { j["text_config"]["loop_config"]["core_start"] = 3; });
      must_refuse("unpadded_vocab_size > vocab_size",
                  [](nlohmann::json& j) { j["text_config"]["unpadded_vocab_size"] = 202000; });
      must_refuse("out-of-range local_layer_ids",
                  [](nlohmann::json& j) { j["text_config"]["local_layer_ids"].push_back(24); });
      must_refuse("layer 0 not local",
                  [](nlohmann::json& j) { j["text_config"]["local_layer_ids"] = nlohmann::json::array({1, 2}); });

      if (FILE* f = fopen((dir + "/config.json").c_str(), "w")) fputs("{not valid json", f), fclose(f);
      bool refused_corrupt = false;
      try {
        (void)Inkling2::plan(dir, 512);
      } catch (const std::runtime_error& e) {
        refused_corrupt = dynamic_cast<const FatalError*>(&e) == nullptr;
      }
      check(refused_corrupt, "inkling2 refuses corrupt config.json with runtime_error");

      unlink((dir + "/config.json").c_str());
      bool refused_missing = false;
      try {
        (void)Inkling2::plan(dir, 512);
      } catch (const std::runtime_error& e) {
        refused_missing = dynamic_cast<const FatalError*>(&e) == nullptr;
      }
      check(refused_missing, "inkling2 refuses missing config.json with runtime_error");
      rmdir(dir.c_str());
    }
  }

  // 4. model_context_limit(): max_position_embeddings takes precedence; falls back to model_max_length
  {
    char dir_tmpl[] = "/tmp/api_test_ctxlim.XXXXXX";
    if (mkdtemp(dir_tmpl)) {
      const std::string dir = dir_tmpl;
      auto write_cfg = [&](const nlohmann::json& j) {
        if (FILE* f = fopen((dir + "/config.json").c_str(), "w")) fputs(j.dump().c_str(), f), fclose(f);
      };
      write_cfg({{"text_config", {{"model_max_length", 1048576}}}});
      check(model_context_limit(dir) == 1048576, "model_context_limit reads text_config.model_max_length");

      write_cfg({{"model_max_length", 65536}});
      check(model_context_limit(dir) == 65536, "model_context_limit reads top-level model_max_length");

      write_cfg({{"llm_config", {{"model_max_length", 262144}}}});
      check(model_context_limit(dir) == 262144, "model_context_limit reads llm_config.model_max_length");

      write_cfg({{"text_config", {{"max_position_embeddings", 131072}, {"model_max_length", 1048576}}}});
      check(model_context_limit(dir) == 131072,
            "model_context_limit prefers max_position_embeddings over model_max_length");

      unlink((dir + "/config.json").c_str());
      rmdir(dir.c_str());
    }
  }
}

// "defer_loading": true (Anthropic's and OpenAI's tool search): a tool the prompt leaves out, which every API still
// keeps for parsing and the grammar (ChatRequest::deferred_tools)
void deferred_tools_mapping() {
  auto names = [](const ojson& tools) {
    std::string out;
    for (const auto& t : tools) out += t["function"]["name"].get<std::string>() + " ";
    return out;
  };
  // chat completions: the flag on the tool or in its function, taken out of both; false is declared
  {
    const ojson body = J(R"({"tools": [
      {"type": "function", "function": {"name": "a", "parameters": {"type": "object"}}},
      {"type": "function", "defer_loading": true, "function": {"name": "b", "parameters": {"type": "object"}}},
      {"type": "function", "function": {"name": "c", "defer_loading": true, "parameters": {"type": "object"}}},
      {"type": "function", "defer_loading": false, "function": {"name": "d", "parameters": {"type": "object"}}}]})");
    ChatRequest r;
    chat_tools(body, r);
    check(names(r.tools) == "a d " && names(r.deferred_tools) == "b c " && names(r.call_tools()) == "a d b c ",
          "chat: defer_loading tools are deferred, on the tool or in its function", names(r.tools) + "| " + names(r.deferred_tools));
    check(r.call_tools().dump().find("defer_loading") == std::string::npos, "chat: the flag is taken out of every tool",
          r.call_tools().dump());
    ojson none = body;
    none["tool_choice"] = "none";
    ChatRequest n;
    chat_tools(none, n);
    check(n.tools.empty() && n.deferred_tools.empty(), "chat: tool_choice none = no tools, deferred ones too");
    ojson named = body;
    named["tool_choice"] = J(R"({"type": "function", "function": {"name": "c"}})");
    check(chat_grammar(named, r.call_tools()) != nullptr, "chat: a named tool_choice of a deferred tool has its grammar");
  }
  // anthropic: the flag on the tool; tool_addition keeps it, tool_removal takes a deferred tool out
  {
    const ojson body = J(R"({"model": "m", "max_tokens": 10, "tool_choice": {"type": "tool", "name": "b"},
      "tools": [{"name": "a", "input_schema": {"type": "object"}},
                {"name": "b", "defer_loading": true, "input_schema": {"type": "object"}},
                {"name": "c", "defer_loading": true, "input_schema": {"type": "object"}}],
      "messages": [{"role": "user", "content": "hi"},
        {"role": "system", "content": [{"type": "tool_removal", "tool": {"type": "tool_reference", "name": "c"}},
          {"type": "tool_addition", "tool": {"type": "tool_definition",
            "definition": {"name": "d", "defer_loading": true, "input_schema": {"type": "object"}}}},
          {"type": "tool_addition", "tool": {"type": "tool_definition",
            "definition": {"name": "a", "defer_loading": true, "input_schema": {"type": "object"}}}}]}]})");
    const MessagesRequest q = messages_request(body);
    check(q.chat.tools.empty() && names(q.chat.deferred_tools) == "b d a ",
          "anthropic: defer_loading tools, tool_addition and tool_removal keep the deferred list",
          names(q.chat.tools) + "| " + names(q.chat.deferred_tools));
    check(q.chat.grammar != nullptr, "anthropic: a tool_choice of a deferred tool has its grammar");
  }
  // responses: a function, or a namespace's tools, by the namespace's flag or their own
  {
    ResponseStore store;
    const ResponsesRequest q = responses_request(J(R"({"input": "hi", "tools": [
      {"type": "function", "name": "a", "parameters": {"type": "object"}},
      {"type": "function", "name": "b", "defer_loading": true, "parameters": {"type": "object"}},
      {"type": "namespace", "name": "ns", "defer_loading": true, "tools": [{"type": "function", "name": "f"}]},
      {"type": "namespace", "name": "mx", "tools": [{"type": "function", "name": "g"},
                                                     {"type": "function", "name": "h", "defer_loading": true}]}]})"),
                                                 store);
    check(names(q.chat.tools) == "a mx__g " && names(q.chat.deferred_tools) == "b ns__f mx__h ",
          "responses: defer_loading on a function, a namespace or a namespace's tool",
          names(q.chat.tools) + "| " + names(q.chat.deferred_tools));
  }
}

// Through the template: deferred tools leave the prompt as it is without them, and a call to one is typed by its schema
void deferred_tools_round_trip(const TmplModel& m, const std::string& tag) {
  const ojson declared = J(R"({"type": "function", "function": {"name": "search", "description": "Search",
    "parameters": {"type": "object", "properties": {"q": {"type": "string"}}}}})");
  const ojson make = J(R"({"type": "function", "defer_loading": true, "function": {"name": "make", "description": "Make",
    "parameters": {"type": "object", "properties": {"name": {"type": "string"}, "n": {"type": "integer"},
      "urgent": {"type": "boolean"}, "blocks": {"type": "array", "items": {"type": "object"}}}}}})");
  const ojson messages = J(R"([{"role": "system", "content": "S"}, {"role": "user", "content": "Make one."}])");
  ChatRequest without, with;
  chat_tools(ojson{{"tools", ojson::array({declared})}}, without);
  chat_tools(ojson{{"tools", ojson::array({declared, make})}}, with);
  without.messages = with.messages = messages;
  check(render_chat(*m.tmpl, without, true) == render_chat(*m.tmpl, with, true),
        tag + "deferred tools: the prompt is the one without them");

  const std::string body = "<function=make>\n<parameter=name>\nMahina\n</parameter>\n<parameter=n>\n3\n</parameter>\n"
                           "<parameter=urgent>\ntrue\n</parameter>\n<parameter=blocks>\n[{\"page\": \"paul\"}]\n"
                           "</parameter>\n</function>\n</tool_call>";
  for (const bool opener : {true, false}) {
    const std::string label = tag + "deferred tools: a call " + (opener ? "" : "without its opener ");
    std::vector<int> ids;
    const auto res = finished(generate(m, (opener ? "<tool_call>\n" : "") + body, false, with.call_tools(), &ids), int(ids.size()));
    const auto calls = chat_tool_calls(res.tool_calls, 0, false);
    const ojson args = calls.size() == 1 ? ojson::parse(calls[0]["function"]["arguments"].get<std::string>(), nullptr, false)
                                         : ojson();
    check(calls.size() == 1 && calls[0]["function"]["name"] == "make" && args.is_object() && args["name"] == "Mahina" &&
              args["n"] == 3 && args["urgent"] == true && args["blocks"].is_array() && args["blocks"][0]["page"] == "paul",
          label + "is typed by its schema", calls.empty() ? res.content : calls[0].dump());
  }
  // (without the schema, as a tool left out of the request: every argument its text)
  std::vector<int> ids;
  const auto res = finished(generate(m, "<tool_call>\n" + body, false, with.tools, &ids), int(ids.size()));
  const auto calls = chat_tool_calls(res.tool_calls, 0, false);
  const ojson args = calls.size() == 1 ? ojson::parse(calls[0]["function"]["arguments"].get<std::string>(), nullptr, false)
                                       : ojson();
  check(args.is_object() && args["n"] == "3" && args["blocks"].is_string(),
        tag + "deferred tools: an unknown tool's arguments stay text", calls.empty() ? res.content : calls[0].dump());
}

int main(int argc, char** argv) {
  hy4_plan_unit();
  inkling2_plan_unit();
  a4_arena_unit();
  glm_hy4_parser_unit();
  stop_filter_unit();
  anthropic_mapping();
  responses_mapping();
  anthropic_events();
  responses_events();
  chat_events();
  clients();
  reasoning_memory_unit();
  template_content_cache_unit();
  float_arguments_text();
  tool_arguments_spelling();
  preserve_thinking_default_unit();
  thinking_level_unit();
  xhigh_high_effort_unit();
  disk_wait_unit();
  disk_saved_unit();
  chat_template_format_unit();
  chat_template_qwen4_sort_unit();
  chat_template_sort_variants_unit();
  disk_retry_wiring_unit();
  disk_restore_overlapping_reads_unit();
  disk_startup_nonblocking_unit();
  history_gate_unit();
  kflash_lookup_unit();
  prompt_opens_thinking_unit();
  unsupported_model_unit();
  clover_unit();
  inkling2_unit();
  norm_layout_unit();
  chat_request_unit();
  ollama_unit();
  drafter_report_unit();
  draft_conversation_unit();
  new_conversation_slot_unit();
  evicted_prefix_slot_unit();
  thinking_budget_mapping();
  deferred_tools_mapping();
  std::vector<std::string> dirs;
  for (int i = 1; i < argc; ++i) {
    if (std::string(argv[i]) == "--dump" && i + 1 < argc) dump_cases(argv[++i]);
    else dirs.push_back(argv[i]);
  }
  if (dirs.empty()) {
    const char* home = getenv("HOME");
    const std::string base = std::string(home ? home : "") + "/.cache/kapitsa/models/";
    for (const char* d : {"qwen3.6-35b-a3b-4bit", "qwen3.8-27b-4bit"})
      if (exists(base + d + "/tokenizer.json")) dirs.push_back(base + d);
  }
  if (dirs.empty()) printf("SKIP round trips through a chat template: no model folder (api_test <model_dir>)\n");
  for (const auto& dir : dirs) {
    TmplModel m;
    m.dir = dir;
    m.tok.load(dir + "/tokenizer.json");
    m.tmpl = std::make_unique<minja::chat_template>(chat_template_source(dir), "", "<|im_end|>");
    const std::string tag = "[" + dir.substr(dir.find_last_of('/') + 1) + "] ";
    anthropic_round_trip(m, tag);
    nameless_tool_replies(m, tag);
    call_without_opener(m, tag);
    reasoning_memory(m, tag);
    responses_round_trip(m, tag, false);
    responses_round_trip(m, tag, true);
    openai_tool_arguments(m, tag);
    anthropic_tool_arguments(m, tag);
    template_checks(m, tag);
    draft_checks(m, tag);
    thinking_cap_zero_render(m, tag);
    deferred_tools_round_trip(m, tag);
  }
  printf("%d passed, %d failed\n", passes, fails);
  return fails ? 1 : 0;
}
