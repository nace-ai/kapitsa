#include "api/clients.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <stdexcept>

namespace ni::api {

using ojson = nlohmann::ordered_json;

bool known_agent(const std::string& name) {
  return name == "claude" || name == "codex" || name == "opencode" || name == "pi" || name == "omp" ||
         name == "hermes" || name == "aider" || name == "goose" || name == "copilot";
}

std::string agent_install_hint(const std::string& name) {
  if (name == "claude")
    return "Claude Code is not installed (no `claude` on the PATH). Install it:\n"
           "  curl -fsSL https://claude.ai/install.sh | bash      (or: npm install -g @anthropic-ai/claude-code)";
  if (name == "codex")
    return "Codex is not installed (no `codex` on the PATH). Install it:\n"
           "  npm install -g @openai/codex      (or: brew install --cask codex)";
  if (name == "opencode")
    return "opencode is not installed (no `opencode` on the PATH). Install it:\n"
           "  curl -fsSL https://opencode.ai/install | bash      (or: npm install -g opencode-ai)";
  if (name == "pi")
    return "Pi is not installed (no `pi` on the PATH). Install it:\n"
           "  npm install -g @earendil-works/pi-coding-agent";
  if (name == "omp")
    return "omp (Oh My Pi) is not installed (no `omp` on the PATH). Install it:\n"
           "  bun install -g @oh-my-pi/pi-coding-agent";
  if (name == "hermes")
    return "Hermes is not installed (no `hermes` on the PATH). Install it:\n"
           "  curl -fsSL https://hermes-agent.nousresearch.com/install.sh | bash";
  if (name == "aider")
    return "aider is not installed (no `aider` on the PATH). Install it:\n"
           "  pip install aider-chat      (or: brew install aider)";
  if (name == "copilot") return "GitHub Copilot CLI is not installed (no `copilot` on the PATH). Install @github/copilot.";
  if (name == "goose")
    return "Goose is not installed (no `goose` on the PATH). Install it:\n"
           "  See https://block.github.io/goose/docs/getting-started/installation";
  return "";
}

namespace {

std::string toml_string(const std::string& s) {
  std::string o = "\"";
  for (char c : s) {
    if (c == '"' || c == '\\') o += '\\';
    o += c;
  }
  return o + "\"";
}

AgentLaunch claude(const std::string& path, const AgentServer& s, const std::vector<std::string>& args,
                   const std::map<std::string, std::string>& env) {
  AgentLaunch l;
  const std::string n = std::to_string(s.context);
  l.set = {{"ANTHROPIC_BASE_URL", s.base_url},
           {"KAPITSA_API_KEY", s.api_key.empty() ? "kapitsa" : s.api_key},
           {"ANTHROPIC_MODEL", s.model},
           {"ANTHROPIC_DEFAULT_OPUS_MODEL", s.model},
           {"ANTHROPIC_DEFAULT_SONNET_MODEL", s.model},
           {"ANTHROPIC_DEFAULT_HAIKU_MODEL", s.model},
           {"ANTHROPIC_DEFAULT_FABLE_MODEL", s.model},
           {"ANTHROPIC_SMALL_FAST_MODEL", s.model},
           // the window Claude Code tracks and compacts at: the server's context
           {"CLAUDE_CODE_MAX_CONTEXT_TOKENS", n},
           {"CLAUDE_CODE_AUTO_COMPACT_WINDOW", n},
           // the direct endpoint, even in a shell set up for a cloud provider
           {"CLAUDE_CODE_USE_BEDROCK", "0"},
           {"CLAUDE_CODE_USE_VERTEX", "0"},
           {"CLAUDE_CODE_USE_FOUNDRY", "0"}};
  // its replies ask for 32,000 tokens; a smaller window keeps room for the conversation
  if (s.context < 128000 && !env.count("CLAUDE_CODE_MAX_OUTPUT_TOKENS"))
    l.set.push_back({"CLAUDE_CODE_MAX_OUTPUT_TOKENS", std::to_string(std::max(4096, s.context / 4))});
  // The server's key through an apiKeyHelper (settings layered over the user's own, for this run only): Claude Code
  // then sends it, and only it, as x-api-key and as the bearer token. Otherwise it also sends the user's saved Console
  // key or claude.ai login to the local server. ANTHROPIC_AUTH_TOKEN beside a helper would add a "Both ... set" warning;
  // ANTHROPIC_API_KEY would ask whether to use a custom key.
  l.unset = {"ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN"};
  l.argv = {path, "--settings", R"({"apiKeyHelper":"printf '%s' \"$KAPITSA_API_KEY\""})", "--model", s.model,
            "--disallowedTools", "WebSearch"};
  l.argv.insert(l.argv.end(), args.begin(), args.end());
  l.notes = {"WebSearch is off: Claude Code runs it on Anthropic's servers. Other tools and MCP servers work as usual."};
  return l;
}

AgentLaunch codex(const std::string& path, const AgentServer& s, const std::vector<std::string>& args) {
  AgentLaunch l;
  l.set = {{"KAPITSA_API_KEY", s.api_key.empty() ? "kapitsa" : s.api_key}};
  const std::vector<std::string> cfg = {
      "model=" + toml_string(s.model),
      "model_provider=\"kapitsa\"",
      "model_providers.kapitsa={name=\"Kapitsa\",base_url=" + toml_string(s.base_url + "/v1") +
          ",env_key=\"KAPITSA_API_KEY\",wire_api=\"responses\"}",
      "model_context_window=" + std::to_string(s.context),
      // compact before the window is full: the rest is room for the reply and the compaction itself
      "model_auto_compact_token_limit=" + std::to_string(s.context / 10 * 9),
      "web_search=\"disabled\"",
      // Qwen's reasoning comes as reasoning text, which Codex shows only with this
      "show_raw_agent_reasoning=true"};
  l.argv = {path};
  for (const auto& c : cfg) l.argv.insert(l.argv.end(), {"-c", c});
  // the user's config overrides go with ours, before any subcommand: a subcommand's -c list replaces the root's
  std::vector<std::string> overrides, rest;
  for (size_t i = 0; i < args.size(); ++i) {
    const std::string& a = args[i];
    if (a == "--") {
      rest.insert(rest.end(), args.begin() + long(i), args.end());
      break;
    }
    if ((a == "-c" || a == "--config") && i + 1 < args.size()) overrides.insert(overrides.end(), {"-c", args[++i]});
    else if (a.rfind("--config=", 0) == 0) overrides.insert(overrides.end(), {"-c", a.substr(9)});
    else if (a.size() > 2 && a.rfind("-c", 0) == 0 && a[2] != '-') overrides.insert(overrides.end(), {"-c", a.substr(a[2] == '=' ? 3 : 2)});
    else rest.push_back(a);
  }
  l.argv.insert(l.argv.end(), overrides.begin(), overrides.end());
  l.argv.insert(l.argv.end(), rest.begin(), rest.end());
  l.notes = {"Web search is off: Codex runs it on OpenAI's servers. Other tools and MCP servers work as usual."};
  return l;
}

ojson object_at(const ojson& j, const char* key) {
  if (!j.contains(key)) return ojson::object();
  if (!j[key].is_object()) throw std::runtime_error(std::string("OPENCODE_CONFIG_CONTENT: \"") + key + "\" must be a JSON object");
  return j[key];
}

AgentLaunch opencode(const std::string& path, const AgentServer& s, const std::vector<std::string>& args,
                     const std::map<std::string, std::string>& env, int major) {
  AgentLaunch l;
  ojson cfg = ojson::object();
  if (auto it = env.find("OPENCODE_CONFIG_CONTENT"); it != env.end() && !it->second.empty()) {
    cfg = ojson::parse(it->second, nullptr, false);
    if (!cfg.is_object()) throw std::runtime_error("OPENCODE_CONFIG_CONTENT must be a JSON object");
  }
  const std::string served = "kapitsa/" + s.model;
  cfg["model"] = served;
  cfg["small_model"] = served;
  // a model set per agent (in the user's config) outranks the top-level one: the built-in agents use this one too
  ojson agents = object_at(cfg, "agent");
  for (const char* a : {"build", "plan", "general", "explore", "title", "compaction"}) {
    ojson one = object_at(agents, a);
    one["model"] = served;
    agents[a] = one;
  }
  cfg["agent"] = agents;
  ojson providers = object_at(cfg, "provider");
  const int out = std::min(32768, std::max(1, s.context / 4));
  ojson variants = ojson::object();
  for (const char* e : {"none", "low", "medium", "high"}) variants[e] = {{"reasoningEffort", e}};
  providers["kapitsa"] = {
      {"npm", "@ai-sdk/openai-compatible"},
      {"name", "Kapitsa"},
      // no timeouts: the server sends its headers at once and a chunk every 15 s of a wait or a long prefill, which
      // resets opencode's chunkTimeout (5 min in 1.19, 15 in 2.x); its whole-request timeout has no default
      {"options", {{"baseURL", s.base_url + "/v1"}, {"apiKey", s.api_key.empty() ? "kapitsa" : s.api_key}}},
      {"models",
       {{s.model,
         {{"name", s.model},
          {"reasoning", true},  // reasoning_content streams as thinking and goes back with the turn
          {"tool_call", true},
          {"variants", variants},
          // the window holds the reply too; an input budget leaves opencode its compaction reserve
          {"limit", {{"context", s.context}, {"input", std::max(1, s.context - out)}, {"output", out}}}}}}}};
  cfg["provider"] = providers;
  l.set = {{"OPENCODE_CONFIG_CONTENT", cfg.dump()}};
  l.argv = {path};
  l.argv.insert(l.argv.end(), args.begin(), args.end());
  // opencode 2 reads its configuration in a background service that never sees this environment; a private server
  // (--standalone, a flag of the command, so after any subcommand and before "--") reads it. Not when the user picked
  // a server.
  bool chosen = false;
  for (const auto& a : args) {
    if (a == "--") break;
    chosen = chosen || a == "--standalone" || a == "--server" || a.rfind("--server=", 0) == 0;
  }
  if (major >= 2 && !chosen) {
    auto dd = std::find(l.argv.begin() + 1, l.argv.end(), std::string("--"));
    l.argv.insert(dd, "--standalone");
  }
  return l;
}

// The server, for a provider extension that reads it from the environment (Pi's, omp's): <p>BASE_URL, <p>MODEL,
// <p>CONTEXT, <p>MODELS (the served model first, then every other one a server started with --allow-switch loads, each
// with its context) and KAPITSA_API_KEY
std::vector<std::pair<std::string, std::string>> extension_env(const std::string& p, const AgentServer& s) {
  ojson models = ojson::array({{{"id", s.model}, {"context", s.context}}});
  for (const auto& [id, context] : s.switch_to) models.push_back({{"id", id}, {"context", context}});
  return {{"KAPITSA_API_KEY", s.api_key.empty() ? "kapitsa" : s.api_key}, {p + "BASE_URL", s.base_url},
          {p + "MODEL", s.model}, {p + "CONTEXT", std::to_string(s.context)}, {p + "MODELS", models.dump()}};
}

// Pi's provider for the server: an extension that `kapitsa pi` loads for that run (pi -e), so nothing in ~/.pi
// changes. It reads the server from the environment, so the file stays the same and runs on other ports do not race.
// Its models: the one served and, on a server `kapitsa pi` started (--allow-switch), every other downloaded one, each
// with its context; picking one in Pi switches the server to it (src/server/model_manager.h, switch_to).
// Anthropic Messages: each turn's reasoning goes back exactly (in our signature; a turn cut short keeps its thinking,
// with an empty signature), so every request of a tool loop continues the prompt the server has cached. Pi's thinking
// levels go as efforts (adaptive thinking), which the server maps for the models that have levels.
const char* const kPiExtension = R"JS(// Kapitsa as a provider for Pi, written by `kapitsa pi`, which loads it for one run (pi -e): the server it started
// or found, from the environment it gives Pi (KAPITSA_PI_BASE_URL, KAPITSA_PI_MODEL, KAPITSA_PI_CONTEXT, KAPITSA_API_KEY;
// KAPITSA_PI_MODELS: every model the server serves or switches to, [{"id", "context"}], the served one first).
export default function (pi) {
  const env = process.env;
  if (!env.KAPITSA_PI_BASE_URL || !env.KAPITSA_PI_MODEL) return;
  let list = [{ id: env.KAPITSA_PI_MODEL, context: env.KAPITSA_PI_CONTEXT }];
  try {
    const all = JSON.parse(env.KAPITSA_PI_MODELS || "[]");
    if (Array.isArray(all) && all.length) list = all;
  } catch {}
  pi.registerProvider("kapitsa", {
    name: "Kapitsa",
    baseUrl: env.KAPITSA_PI_BASE_URL,
    api: "anthropic-messages",
    apiKey: "$KAPITSA_API_KEY",
    models: list.map((m) => {
      const context = Number(m.context) || 32768;
      return {
        id: m.id,
        name: m.id + " (Kapitsa)",
        reasoning: true,
        input: ["text", "image"],
        contextWindow: context,
        // Pi sends this as max_tokens and fits it to the room the prompt leaves (window - prompt - 4096), and compacts at
        // window - 16384 whatever it is: the window is the ceiling, not a quarter of it
        maxTokens: context,
        cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0 },
        compat: { forceAdaptiveThinking: true, allowEmptySignature: true },
      };
    }),
  });
}
)JS";

AgentLaunch pi(const std::string& path, const AgentServer& s, const std::vector<std::string>& args, const std::string& dir) {
  AgentLaunch l;
  const std::string ext = (dir.empty() ? std::string(".") : dir) + "/pi-kapitsa.js";
  l.files = {{ext, kPiExtension}};
  l.set = extension_env("KAPITSA_PI_", s);
  if (!s.switch_to.empty())
    l.notes.push_back("Pi lists the other downloaded models too: picking one (/model) loads it in place of " + s.model +
                      ", which takes a moment.");
  l.argv = {path, "-e", ext, "--provider", "kapitsa", "--model", s.model};
  l.argv.insert(l.argv.end(), args.begin(), args.end());
  return l;
}

// omp's (Oh My Pi, a fork of Pi) provider for the server: an extension that `kapitsa omp` loads for that run (omp -e),
// as Pi's, so nothing in ~/.omp changes. omp names its options differently: adaptive thinking comes from the model's
// thinking mode, and a thinking block without a signature (a turn cut short) goes back as thinking only with
// replayUnsignedThinking (else as text, which the server's cached prompt does not hold).
// A "kapitsa" provider of omp's own settings (~/.omp/agent/models.yml) puts its models, at its own address, in the
// place of these (omp 19.4.1: its discovered rows win), so the extension stops omp before the session starts on one
// at another address, before each prompt (a /model pick) and before each request (compaction, subagents).
const char* const kOmpExtension = R"JS(// Kapitsa as a provider for omp, written by `kapitsa omp`, which loads it for one run (omp -e): the server it
// started or found, from the environment it gives omp (KAPITSA_OMP_BASE_URL, KAPITSA_OMP_MODEL, KAPITSA_OMP_CONTEXT,
// KAPITSA_API_KEY; KAPITSA_OMP_MODELS: every model the server serves or switches to, [{"id", "context"}], the served
// one first).
export default function (omp) {
  const env = process.env;
  if (!env.KAPITSA_OMP_BASE_URL || !env.KAPITSA_OMP_MODEL) return;
  let list = [{ id: env.KAPITSA_OMP_MODEL, context: env.KAPITSA_OMP_CONTEXT }];
  try {
    const all = JSON.parse(env.KAPITSA_OMP_MODELS || "[]");
    if (Array.isArray(all) && all.length) list = all;
  } catch {}
  omp.registerProvider("kapitsa", {
    baseUrl: env.KAPITSA_OMP_BASE_URL,
    api: "anthropic-messages",
    apiKey: "KAPITSA_API_KEY",  // the name of the environment variable that holds it
    models: list.map((m) => {
      const context = Number(m.context) || 32768;
      return {
        id: m.id,
        name: m.id + " (Kapitsa)",
        reasoning: true,
        // adaptive thinking with output_config.effort, which the server maps; thinking off sends no thinking
        thinking: { mode: "anthropic-adaptive", efforts: ["low", "medium", "high", "xhigh", "max"] },
        input: ["text", "image"],
        contextWindow: context,
        // omp fits max_tokens to the room the prompt leaves: the window is the ceiling
        maxTokens: context,
        cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0 },
        compat: { replayUnsignedThinking: true },
      };
    }),
  });
  // Every request to these models goes to the server kapitsa omp started or found, or omp stops before it is sent
  const root = (url) => String(url || "").trim().replace(/\/+$/, "").replace(/\/v1$/, "");
  const want = root(env.KAPITSA_OMP_BASE_URL);
  const guard = (event, ctx) => {
    const m = ctx.model;
    if (!m || m.provider !== "kapitsa" || root(m.baseUrl) === want) return;
    process.stderr.write(`\nkapitsa omp: omp would send kapitsa/${m.id} to ${m.baseUrl}, not to Kapitsa at ${want}: ` +
                         `a "kapitsa" provider in omp's own settings (~/.omp/agent/models.yml) takes the place of ` +
                         `Kapitsa's. Rename or remove it.\n`);
    process.exit(1);
  };
  for (const e of ["session_start", "before_agent_start", "before_provider_request"]) omp.on(e, guard);
}
)JS";

AgentLaunch omp(const std::string& path, const AgentServer& s, const std::vector<std::string>& args,
                const std::string& dir) {
  AgentLaunch l;
  const std::string ext = (dir.empty() ? std::string(".") : dir) + "/omp-kapitsa.js";
  l.files = {{ext, kOmpExtension}};
  l.set = extension_env("KAPITSA_OMP_", s);
  if (!s.switch_to.empty())
    l.notes.push_back("omp lists the other downloaded models too: picking one (/model) loads it in place of " +
                      s.model + ", which takes a moment.");
  // --models, not --model: omp resolves a --model with a ':' in it (qwen3.6-35b-a3b:6bit) before it loads extensions,
  // and fails; --models is resolved after them, and the session starts on its first model. It also limits Ctrl+P's
  // cycling to that model.
  l.argv = {path, "-e", ext, "--models", "kapitsa/" + s.model};
  l.argv.insert(l.argv.end(), args.begin(), args.end());
  return l;
}

// Hermes Agent by Nous Research: the openai-api provider with --provider and -m on the command line, the server's
// URL and key through OPENAI_BASE_URL and OPENAI_API_KEY. The CLI flags override any config.yaml, so a first run
// needs no `hermes model` step.
AgentLaunch hermes(const std::string& path, const AgentServer& s, const std::vector<std::string>& args) {
  AgentLaunch l;
  l.set = {{"OPENAI_API_KEY", s.api_key.empty() ? "kapitsa" : s.api_key},
           {"OPENAI_BASE_URL", s.base_url + "/v1"}};
  // --provider and -m tell Hermes which provider and model to use for this session, overriding config.yaml;
  // only add them when the user did not pass their own
  bool has_provider = false, has_model = false;
  for (size_t i = 0; i < args.size(); ++i) {
    if (args[i] == "--") break;
    if (args[i] == "--provider" || args[i].rfind("--provider=", 0) == 0) has_provider = true;
    if (args[i] == "-m" || args[i] == "--model" || args[i].rfind("-m=", 0) == 0) has_model = true;
  }
  l.argv = {path};
  if (!has_provider) l.argv.insert(l.argv.end(), {"--provider", "openai-api"});
  if (!has_model) l.argv.insert(l.argv.end(), {"-m", s.model});
  l.argv.insert(l.argv.end(), args.begin(), args.end());
  return l;
}

// aider (https://aider.chat): reads OPENAI_API_BASE and OPENAI_API_KEY, and takes --model openai/<name>.
AgentLaunch aider(const std::string& path, const AgentServer& s, const std::vector<std::string>& args) {
  AgentLaunch l;
  l.set = {{"OPENAI_API_BASE", s.base_url + "/v1"},
           {"OPENAI_API_KEY", s.api_key.empty() ? "kapitsa" : s.api_key}};
  // --model openai/<name> tells aider to use the OpenAI-compatible endpoint; only add it when the user did not
  // pass --model themselves
  bool has_model = false;
  for (size_t i = 0; i < args.size(); ++i) {
    if (args[i] == "--") break;
    if (args[i] == "--model" || args[i].rfind("--model=", 0) == 0) { has_model = true; break; }
  }
  l.argv = {path};
  if (!has_model) l.argv.insert(l.argv.end(), {"--model", "openai/" + s.model});
  l.argv.insert(l.argv.end(), args.begin(), args.end());
  // aider learns the context window from its model metadata, not from an env var or flag; unknown models get a
  // warning and a conservative default. --model-metadata-file could override it, but a temporary file for one
  // number is not worth the complexity.
  return l;
}

AgentLaunch copilot(const std::string& path, const AgentServer& s, const std::vector<std::string>& args,
                    const std::map<std::string, std::string>& env) {
  AgentLaunch l;
  // A named providers file takes precedence over the environment. An inherited provider may also supply
  // credentials, headers or a different wire model. Configure this child for the selected server.
  for (const auto& [key, value] : env)
    if (key == "COPILOT_PROVIDERS_CONFIG" || key.starts_with("COPILOT_PROVIDER_")) l.unset.push_back(key);
  const int out = std::max(1, std::min(32768, s.context / 4));
  l.set = {{"COPILOT_PROVIDER_TYPE", "openai"}, {"COPILOT_PROVIDER_BASE_URL", s.base_url + "/v1"},
           {"COPILOT_PROVIDER_API_KEY", s.api_key.empty() ? "kapitsa" : s.api_key}, {"COPILOT_MODEL", s.model},
           {"COPILOT_PROVIDER_MAX_PROMPT_TOKENS", std::to_string(std::max(1, s.context - out))},
           {"COPILOT_PROVIDER_MAX_OUTPUT_TOKENS", std::to_string(out)}, {"COPILOT_OFFLINE", "true"}};
  l.argv = {path};
  l.argv.insert(l.argv.end(), args.begin(), args.end());
  return l;
}

// Goose by Block (https://block.github.io/goose): OpenAI provider with OPENAI_HOST and OPENAI_API_KEY.
// GOOSE_CONTEXT_LIMIT tells Goose the model's context window so it compacts at the right time.
// Bare `goose` prints help; `goose session` starts a chat. Insert `session` when the user did not pass a subcommand
// (the first arg is a known Goose subcommand or starts with `-`).
AgentLaunch goose(const std::string& path, const AgentServer& s, const std::vector<std::string>& args) {
  AgentLaunch l;
  l.set = {{"OPENAI_API_KEY", s.api_key.empty() ? "kapitsa" : s.api_key},
           {"OPENAI_HOST", s.base_url},
           {"GOOSE_PROVIDER", "openai"},
           {"GOOSE_MODEL", s.model},
           {"GOOSE_CONTEXT_LIMIT", std::to_string(s.context)}};
  l.argv = {path};
  // Insert `session` so bare `kapitsa goose` opens a chat. Without it, bare `goose` prints help.
  // Insert it when: no args at all, or the first arg is a flag that belongs to `session` (anything starting with
  // `-` except goose's top-level flags -h/--help/-V/--version). A word that does not start with `-` is a subcommand
  // (run, configure, doctor, ...) and stays as typed.
  bool insert_session = args.empty();
  if (!insert_session && !args.empty() && !args[0].empty() && args[0][0] == '-') {
    const std::string& f = args[0];
    insert_session = f != "-h" && f != "--help" && f != "-V" && f != "--version";
  }
  if (insert_session) l.argv.push_back("session");
  l.argv.insert(l.argv.end(), args.begin(), args.end());
  return l;
}

}  // namespace

AgentLaunch agent_launch(const std::string& name, const std::string& path, const AgentServer& s,
                         const std::vector<std::string>& args, const std::map<std::string, std::string>& env, int major,
                         const std::string& dir) {
  if (name == "claude") return claude(path, s, args, env);
  if (name == "codex") return codex(path, s, args);
  if (name == "opencode") return opencode(path, s, args, env, major);
  if (name == "pi") return pi(path, s, args, dir);
  if (name == "omp") return omp(path, s, args, dir);
  if (name == "hermes") return hermes(path, s, args);
  if (name == "aider") return aider(path, s, args);
  if (name == "copilot") return copilot(path, s, args, env);
  if (name == "goose") return goose(path, s, args);
  throw std::runtime_error("unknown coding agent: " + name);
}

}  // namespace ni::api
