// `kapitsa bench`'s core on the CPU, without a model (tests/test_bench.py drives it):
//   bench_test self                    the Mac table, the names and formats, the embedded corpus (exit 1 on a failure)
//   bench_test protocol CASES.json     the protocol's functions on the cases' inputs, as JSON (compared with bench.py's)
//   bench_test result [quick]          a result file from a made-up run, as JSON (checked against schema.json)
//   bench_test plan RESULT.json LOGIN  the pull request's plan for a result, as JSON
//   bench_test machine                 this Mac and its conditions now, as the command records them
//   bench_test run PORT                the protocol against a server on 127.0.0.1:PORT, with fixed nonces
//   bench_test lock [HOLD_S]           takes the GPU lock (BENCH_GPU_LOCK), holds it HOLD_S seconds
//   bench_test precision               a folder's precision from its config and weight bytes (exit 1 on a failure)
//   bench_test lock-held               GpuLock::held_by_caller() under each spelling of the variable (exit 1 if wrong)
#include "bench/bench.h"
#include <arpa/inet.h>
#include <netinet/in.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/wait.h>
#include <csignal>
#ifndef KAPITSA_VERSION
#define KAPITSA_VERSION "0.0.0"
#endif

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <cstdlib>
#include <thread>
#include <unistd.h>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

using namespace ni::bench;

namespace {

int fails = 0, checks = 0;

void check(bool ok, const std::string& name, const std::string& got = "") {
  ++checks;
  if (!ok) ++fails;
  if (!ok) printf("FAIL %s%s\n", name.c_str(), got.empty() ? "" : ("  (got: " + got + ")").c_str());
}

std::string read(const std::string& p) {
  std::ifstream f(p, std::ios::binary);
  std::stringstream ss;
  ss << f.rdbuf();
  return ss.str();
}

int self_test() {
  // the corpus
  check(sha256_hex(corpus()) == kCorpusSha256, "the embedded corpus is the frozen one", sha256_hex(corpus()));
  check(corpus().size() == 653464, "the corpus has 653,464 bytes", std::to_string(corpus().size()));
  auto chars = [](const std::string& x) {
    size_t n = 0;
    for (unsigned char c : x) n += (c & 0xC0) != 0x80;
    return n;
  };
  check(chars(corpus()) == 650000 && sha256_hex(corpus().substr(0, build_context(34000).size())) == kCorpusSha256V1,
        "its first 144,500 characters are the corpus before the extension", "");
  check(chars(build_context(4000)) == 17000 && chars(build_context(16000)) == 68000, "contexts of int(tokens * 4.25) characters");
  check(chars(build_context(2700, 100000)) == 11475, "the warm-up context: 11,475 characters from character 100,000");
  check(build_context(16000).size() > 68000, "the 16K context holds non-ASCII characters (more bytes than characters)");
  bool threw = false;
  try {
    build_context(160000);
  } catch (const std::exception&) {
    threw = true;
  }
  check(threw, "a context past the corpus' end is refused");
  check(chars(build_context(128000)) == 544000, "a 128K context fits", "");
  // the Mac table: every entry named and dated, and this one's known models
  const ojson& t = mac_models();
  check(t.contains("models") && t["models"].size() >= 58, "the Mac table is embedded");
  std::set<std::string> seen;
  for (const auto& m : t["models"]) {
    const std::string id = m.value("identifier", "");
    check(!id.empty() && !m.value("name", std::string()).empty(), "entry has an identifier and a name: " + id);
    check(m.value("year", 0) >= 2020 && m.value("year", 0) <= 2030, "entry's year is plausible: " + id);
    check(seen.insert(id).second, "identifier listed once: " + id);
    std::string n;
    int y = 0;
    check(mac_model(id, &n, &y) && n == m["name"].get<std::string>() && y == m["year"].get<int>(), "lookup of " + id);
  }
  struct Case {
    const char* id;
    const char* name;
    int year;
  };
  for (const Case& c : {Case{"Mac16,7", "MacBook Pro (16-inch, 2024)", 2024}, Case{"Mac16,8", "MacBook Pro (14-inch, 2024)", 2024},
                        Case{"Mac16,6", "MacBook Pro (14-inch, 2024)", 2024}, Case{"Mac17,6", "MacBook Pro (16-inch, M5 Pro or M5 Max)", 2026},
                        Case{"Mac17,2", "MacBook Pro (14-inch, M5)", 2025}, Case{"MacBookAir10,1", "MacBook Air (M1, 2020)", 2020},
                        Case{"Mac15,3", "MacBook Pro (14-inch, Nov 2023)", 2023}, Case{"Mac14,8", "Mac Pro (2023)", 2023},
                        Case{"Mac13,2", "Mac Studio (2022)", 2022}, Case{"iMac21,2", "iMac (24-inch, M1, 2021)", 2021},
                        Case{"Macmini9,1", "Mac mini (M1, 2020)", 2020}, Case{"Mac16,11", "Mac mini (2024)", 2024}}) {
    std::string n;
    int y = 0;
    check(mac_model(c.id, &n, &y) && n == c.name && y == c.year, std::string("Apple's name for ") + c.id, n);
  }
  std::string n;
  int y = 0;
  check(!mac_model("MacBookPro16,1", &n, &y), "an Intel Mac is not in the table");
  check(!mac_model("Mac99,1", &n, &y), "an unknown identifier is not in the table");
  // display names: the year where Apple's name has none, the chip where it names two
  struct Disp {
    const char* name;
    int year;
    const char* chip;
    const char* want;
  };
  for (const Disp& d : {Disp{"MacBook Pro (16-inch, 2024)", 2024, "Apple M4 Pro", "MacBook Pro (16-inch, 2024)"},
                        Disp{"MacBook Pro (14-inch, M5)", 2025, "Apple M5", "MacBook Pro (14-inch, 2025)"},
                        Disp{"MacBook Pro (16-inch, M5 Pro or M5 Max)", 2026, "Apple M5 Max", "MacBook Pro (16-inch, 2026)"},
                        Disp{"Mac mini (M6)", 2026, "Apple M6", "Mac mini (2026)"},
                        Disp{"Mac mini (M5 Pro)", 2026, "Apple M5 Pro", "Mac mini (2026)"},
                        Disp{"MacBook Air (13-inch, M5)", 2026, "Apple M5", "MacBook Air (13-inch, 2026)"},
                        Disp{"MacBook Pro (14-inch, Nov 2023)", 2023, "Apple M3", "MacBook Pro (14-inch, Nov 2023)"},
                        Disp{"MacBook Air (15-inch, M4, 2025)", 2025, "Apple M4", "MacBook Air (15-inch, M4, 2025)"},
                        Disp{"iMac (24-inch, 2024, Four ports)", 2024, "Apple M4", "iMac (24-inch, 2024, Four ports)"},
                        Disp{"Mac Studio (M5 Ultra)", 2026, "Apple M5 Ultra", "Mac Studio (2026)"},
                        Disp{"", 0, "Apple M9", "Mac99,1"}}) {
    const std::string got = mac_display(d.name, d.year, d.chip, "Mac99,1");
    check(got == d.want, std::string("display of ") + (*d.name ? d.name : "an unknown Mac"), got);
  }
  check(chip_short("Apple M4 Pro") == "M4 Pro", "chip_short");
  // the decoding method by the server's "engine ready" line (src/engine/engine.cpp's mode), issue #295
  const std::pair<const char*, const char*> lines[] = {
      {"KFlash speculative decoding (DFlash2 lattice, tree verify)", "KFlash"},
      {"KFlash speculative decoding (DFlash2 lattice, tree verify), KFlash (DFlash2)", "KFlash"},
      {"prompt-lookup speculative decoding (up to 4 drafts per cycle)", "prompt-lookup"},
      {"DFlash2 speculative decoding (verify 7 of 7)", "DFlash2"},
      {"LiLiCorr speculative decoding (7-token blocks)", "LiLiCorr"},
      {"DSpark speculative decoding (7-token blocks)", "DSpark"},
      {"MTP speculative decoding depth 2", "MTP"},
      {"plain decoding", "plain"},
      {"plain decoding, 2 loops by default (requests take 1-4), last-loop KV", "plain"},
      {"plain decoding, self-speculative from 180000-token prompts (2 drafts per cycle, their full attention over the "
       "last 4096 positions)", "plain"},
      {"", "unknown"},
      {"a server kapitsa bench did not start (KAPITSA_BENCH_SERVER)", "unknown"}};
  for (const auto& [line, want] : lines) check(decoding_of(line) == want, std::string("the decoding of '") + line + "'", decoding_of(line));
  check(decoding_has_drafter("KFlash") && decoding_has_drafter("DSpark") && !decoding_has_drafter("prompt-lookup") &&
            !decoding_has_drafter("MTP") && !decoding_has_drafter("plain") && !decoding_has_drafter("unknown"),
        "the methods that record a drafter");
  // --dflash none requires plain decoding (MTP, prompt lookup and self-speculative decoding must not pass silently),
  // while a named drafter folder requires a drafter model (issue #1498).
  {
    check(decoding_matches_dflash("none", "plain decoding") &&
              decoding_matches_dflash("none", "plain decoding, KFlash (none)") &&
              decoding_matches_dflash("none", "plain decoding, 2 loops by default (requests take 1-4), last-loop KV") &&
              decoding_matches_dflash("none", ""),
          "--dflash none accepts plain decoding and unknown lines");
    for (const char* spec_line : {
             "MTP speculative decoding depth 2, KFlash (MTP)",
             "MTP speculative decoding depth 1",
             "KFlash speculative decoding (DFlash2 lattice, tree verify), KFlash (DFlash2)",
             "DFlash2 speculative decoding (verify 7 of 7)",
             "LiLiCorr speculative decoding (7-token blocks)",
             "DSpark speculative decoding (7-token blocks)",
             "prompt-lookup speculative decoding (up to 4 drafts per cycle)",
             "speculative decoding (prompt lookup, 2-3 per cycle), 2 loops by default (requests take 1-4), per-loop KV",
             "plain decoding, self-speculative from 180000-token prompts (2 drafts per cycle, their full attention over "
             "the last 4096 positions)",
         }) {
      check(!decoding_matches_dflash("none", spec_line),
            std::string("--dflash none rejects speculative line '") + spec_line + "'");
    }
    check(decoding_matches_dflash("/tmp/drafter", "KFlash speculative decoding (DFlash2 lattice, tree verify)") &&
              decoding_matches_dflash("/tmp/drafter", "DFlash2 speculative decoding (verify 7 of 7)") &&
              decoding_matches_dflash("/tmp/drafter", "LiLiCorr speculative decoding (7-token blocks)") &&
              decoding_matches_dflash("/tmp/drafter", "DSpark speculative decoding (7-token blocks)") &&
              decoding_matches_dflash("/tmp/drafter", ""),
          "named --dflash accepts drafter models and unknown lines");
    for (const char* non_drafter : {
             "plain decoding",
             "MTP speculative decoding depth 2, KFlash (MTP)",
             "prompt-lookup speculative decoding (up to 4 drafts per cycle)",
             "speculative decoding (prompt lookup, 2-3 per cycle)",
         }) {
      check(!decoding_matches_dflash("/tmp/drafter", non_drafter),
            std::string("named --dflash rejects non-drafter line '") + non_drafter + "'");
    }
    check(decoding_matches_dflash("", "MTP speculative decoding depth 2, KFlash (MTP)") &&
              decoding_matches_dflash("auto", "MTP speculative decoding depth 2, KFlash (MTP)"),
          "empty and auto --dflash accept any decoding");
    // bench_server_args passes --spec 0 alongside --dflash none, and omits --spec otherwise.
    auto has_pair = [](const std::vector<std::string>& v, const std::string& k, const std::string& val) {
      for (size_t i = 0; i + 1 < v.size(); ++i)
        if (v[i] == k && v[i + 1] == val) return true;
      return false;
    };
    auto has_flag = [](const std::vector<std::string>& v, const std::string& k) {
      return std::find(v.begin(), v.end(), k) != v.end();
    };
    const auto a_none = bench_server_args("kapitsa", "/m", "q4", 8192, 32768, 0, "none");
    check(has_pair(a_none, "--dflash", "none") && has_pair(a_none, "--spec", "0"),
          "bench_server_args(--dflash none) passes --dflash none and --spec 0");
    const auto a_auto = bench_server_args("kapitsa", "/m", "q4", 8192, 32768, 2048, "auto");
    check(has_pair(a_auto, "--dflash", "auto") && has_pair(a_auto, "--prefill-chunk", "2048") && !has_flag(a_auto, "--spec"),
          "bench_server_args(--dflash auto) passes --dflash auto without --spec");
    const auto a_dir = bench_server_args("kapitsa", "/m", "q4", 8192, 32768, 0, "/drafters/d");
    check(has_pair(a_dir, "--dflash", "/drafters/d") && !has_flag(a_dir, "--spec"),
          "bench_server_args(--dflash DIR) passes --dflash DIR without --spec");
    const auto a_def = bench_server_args("kapitsa", "/m", "q4", 8192, 32768, 0, "");
    check(!has_flag(a_def, "--dflash") && !has_flag(a_def, "--spec"),
          "bench_server_args(default) passes neither --dflash nor --spec");

    // Clover runs self-speculative decoding when no drafter is loaded, so --dflash none is refused for Clover
    // (catalog name or local clover_moe folder) while auto / drafter folder and other models remain allowed.
    check(dflash_model_problem("none", "clover-35b-a3b", "").find("not supported for Clover") != std::string::npos,
          "dflash_model_problem rejects --dflash none for catalog Clover");
    check(dflash_model_problem("auto", "clover-35b-a3b", "").empty() &&
              dflash_model_problem("", "clover-35b-a3b", "").empty() &&
              dflash_model_problem("/tmp/dflash2", "clover-35b-a3b", "").empty(),
          "dflash_model_problem allows default/auto/named drafter for Clover");
    char cdir[] = "/tmp/kap-bench-clover-XXXXXX";
    if (const char* root = mkdtemp(cdir)) {
      const std::string clover_dir = std::string(root) + "/clover", q4_dir = std::string(root) + "/qwen4";
      mkdir(clover_dir.c_str(), 0755);
      mkdir(q4_dir.c_str(), 0755);
      { std::ofstream f(clover_dir + "/config.json"); f << R"({"model_type":"clover_moe"})"; }
      { std::ofstream f(q4_dir + "/config.json"); f << R"({"model_type":"qwen4_exp"})"; }
      check(dflash_model_problem("none", "", clover_dir).find("not supported for Clover") != std::string::npos,
            "dflash_model_problem rejects --dflash none for local clover_moe folder");
      check(dflash_model_problem("auto", "", clover_dir).empty() &&
                dflash_model_problem("/tmp/dflash2", "", clover_dir).empty(),
            "dflash_model_problem allows auto/named drafter for local clover_moe folder");
      check(dflash_model_problem("none", "", q4_dir).empty() &&
                dflash_model_problem("none", "qwen3.6-35b-a3b", "").empty(),
            "dflash_model_problem allows --dflash none for non-Clover models");
      unlink((clover_dir + "/config.json").c_str());
      unlink((q4_dir + "/config.json").c_str());
      rmdir(clover_dir.c_str());
      rmdir(q4_dir.c_str());
      rmdir(root);
    }
  }
  // the engine's "drafter: " line (src/engine/engine.cpp drafter_line): the last one, with or without a log prefix
  {
    const DrafterLine d = parse_drafter(
        "[kapitsa] drafter: MTP (found nothing)\n"
        "warning: drafter Qwen3.8-27B-DFlash2 was found but is not used: left out\n"
        "12:00:01 [kapitsa] drafter: DFlash2 Qwen3.8 (27B)-DFlash2 (found beside the model)\r\n"
        "engine ready: x, context 32768, 1 slots, DFlash2 speculative decoding (verify 7 of 7)\n");
    check(d.kind == "DFlash2" && d.source == "Qwen3.8 (27B)-DFlash2" && d.reason == "found beside the model",
          "the drafter line's kind, source and reason", d.kind + "|" + d.source + "|" + d.reason);
    const DrafterLine n = parse_drafter("drafter: none (this model takes no block drafter, prompt lookup only)\n");
    check(n.kind == "none" && n.source.empty() && n.reason == "this model takes no block drafter, prompt lookup only",
          "a drafter line without a source", n.kind + "|" + n.source + "|" + n.reason);
    check(parse_drafter("engine ready: x\ndrafter: broken\n").kind.empty(), "no drafter line: no kind");
    check(drafter_kind_is_model("DFlash") && drafter_kind_is_model("DSpark") && !drafter_kind_is_model("MTP") &&
              !drafter_kind_is_model("none") && !drafter_kind_is_model("unknown"),
          "the drafter kinds that are drafter models");
  }
  // formats and Python's rounding
  check(py_round(2.675, 2) == 2.67, "round(2.675, 2) is 2.67 (binary value below the tie)");
  check(py_round(0.125, 2) == 0.12, "round(0.125, 2) is 0.12 (tie to even)");
  check(py_round(153.7449, 1) == 153.7, "round(153.7449, 1)");
  check(median({3, 1, 2}) == 2 && median({4, 1, 3, 2}) == 2.5, "median");
  check(thousands(1169) == "1,169" && thousands(16286) == "16,286" && thousands(999) == "999", "thousands");
  check(fmt_tps(153.72) == "153.7 tok/s" && fmt_tps(1169.4, true) == "1,169 tok/s", "fmt_tps", fmt_tps(1169.4, true));
  check(fmt_secs(0.0603) == "0.06 s" && fmt_gb(22678000000.0) == "21.1 GB", "fmt_secs / fmt_gb", fmt_gb(22678000000.0));
  check(model_display("Qwen3.6-35B-A3B") == "Qwen3.6 35B-A3B" && model_display("Nemotron 3.5 Bolt 74B-A9B") == "Nemotron 3.5 Bolt 74B-A9B",
        "model_display");
  check(shell_quote("abc") == "abc" && shell_quote("a b") == "'a b'" && shell_quote("it's") == "'it'\\''s'", "shell_quote");
  // the reference prompt counts
  check(reference_prompt_tokens("qwen3.5").at(4000) == 4133 && reference_prompt_tokens("qwen3.5").at(16000) == 16286,
        "Qwen's reference prompt tokens");
  check(reference_prompt_tokens("nemotron-h").at(16000) == 16514, "Nemotron's reference prompt tokens");
  check(reference_prompt_tokens("flint").at(4000) == 3874 && reference_prompt_tokens("flint").at(16000) == 15066,
        "Flint's reference prompt tokens (configs/flint.json's)");
  // the writing runs' temperature in the texts: the result's own, or for a result written before it was recorded, Flint's
  // 1.0 by its catalog name and 0.6 for any other model
  check(fmt_temp(0.6) == "0.6" && fmt_temp(1.0) == "1.0", "fmt_temp", fmt_temp(1.0));
  check(writing_temperature(ojson{{"protocol", {{"temperature", 1.0}}}, {"model", {{"name", "flint-int4"}}}}) == 1.0,
        "the writing temperature a result records (a Flint folder outside the catalog)");
  check(writing_temperature(ojson{{"protocol", ojson::object()}, {"model", {{"name", "flint"}}}}) == 1.0 &&
            writing_temperature(ojson{{"protocol", ojson::object()}, {"model", {{"name", "qwen3.6-35b-a3b"}}}}) == 0.6,
        "an older result's writing temperature: Flint's 1.0, any other model's 0.6");
  // nonces: the shapes bench.py makes
  Nonces nn;
  const std::string r = nn.run(), h64 = nn.hex(64), h48 = nn.hex(48);
  check(r.size() == 8 && r.rfind("0.", 0) == 0, "decode nonce like 0.123456", r);
  check(h64.size() == 16 && h48.size() == 12 && h64.find_first_not_of("0123456789abcdef") == std::string::npos, "hex nonces", h64);
  // KAPITSA_BENCH_SERVER's process: the one listening on the port, here a child listening on an ephemeral port
  {
    int pfd[2] = {-1, -1};
    check(pipe(pfd) == 0, "a pipe for the listening child", strerror(errno));
    fflush(stdout);
    const pid_t child = pfd[0] >= 0 ? fork() : -1;
    if (child == 0) {
      close(pfd[0]);
      const int fd = socket(AF_INET, SOCK_STREAM, 0);
      sockaddr_in a{};
      a.sin_family = AF_INET;
      a.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
      socklen_t len = sizeof a;
      int port = 0;
      if (fd >= 0 && bind(fd, (sockaddr*)&a, sizeof a) == 0 && listen(fd, 1) == 0 && getsockname(fd, (sockaddr*)&a, &len) == 0)
        port = ntohs(a.sin_port);
      (void)!::write(pfd[1], &port, sizeof port);
      close(pfd[1]);
      pause();  // until the parent kills it
      _exit(0);
    }
    if (pfd[1] >= 0) close(pfd[1]);
    int port = 0;
    const bool got = child > 0 && ::read(pfd[0], &port, sizeof port) == ssize_t(sizeof port);
    if (pfd[0] >= 0) close(pfd[0]);
    check(got && port > 0, "a child listening on an ephemeral loopback port", std::to_string(port));
    const int found = port > 0 ? listening_pid(port) : -1;
    check(found == child, "listening_pid finds the child listening on the port, not this process",
          std::to_string(found) + ", child " + std::to_string(child) + ", self " + std::to_string(getpid()));
    if (child > 0) {
      kill(child, SIGKILL);
      waitpid(child, nullptr, 0);
    }
    const int after = port > 0 ? listening_pid(port) : -1;
    check(after == 0, "listening_pid finds none once the child is gone", std::to_string(after));
  }
  printf("%s: %d checks, %d failed\n", fails ? "FAIL" : "ok", checks, fails);
  return fails ? 1 : 0;
}

// The protocol's functions on given inputs: the cases come from tests/test_bench.py, which runs bench.py on the same
int protocol(const std::string& path) {
  const ojson cases = ojson::parse(read(path));
  ojson out = ojson::object();
  Settings s;
  s.model = cases.value("model", std::string("qwen3.6-35b-a3b"));
  // prompts with fixed nonces, and the request bodies
  ojson prompts = ojson::object();
  for (const auto& c : cases["contexts"]) {
    const int size = c["size"], offset = c.value("offset", 0);
    const std::string ctx = build_context(size, offset);
    prompts["context_" + std::to_string(size) + "_" + std::to_string(offset)] = {{"sha256", sha256_hex(ctx)}, {"bytes", ctx.size()}};
  }
  const std::string nonce = cases.value("nonce", std::string("session 0123456789abcdef"));
  const std::string run = cases.value("run", std::string("0.123456"));
  prompts["prefill_messages_4000"] = prefill_messages(build_context(4000), nonce, kPrefillQuestion);
  prompts["warm_messages"] = prefill_messages(build_context(kWarmTokens, kWarmOffsetChars), "warmup 0123456789abcdef", kWarmQuestion);
  prompts["decode_messages"] = decode_messages(run);
  prompts["tools_messages"] = tools_messages();
  prompts["tools"] = tools();
  prompts["followups"] = ojson::array({kFollowups[0], kFollowups[1], kFollowups[2]});
  prompts["tool_result"] = kToolResult;
  prompts["body_decode"] = body_of(s, decode_messages(run), s.decode_tokens);
  prompts["body_greedy"] = body_of(s, decode_messages(run), s.decode_tokens, true);
  prompts["body_prefill"] = body_of(s, prefill_messages("CTX", nonce, kPrefillQuestion), 256);
  prompts["body_tools_off"] = body_of(s, tools_messages(), 512, false, false, {{"tools", tools()}, {"tool_choice", "auto"}});
  prompts["body_tools_on"] = body_of(s, tools_messages(), 4096, false, true, {{"tools", tools()}, {"tool_choice", "auto"}});
  out["prompts"] = prompts;
  // rates and checks
  ojson rates = ojson::array();
  for (const auto& c : cases["rates"]) {
    std::vector<double> t;
    for (const auto& x : c["t"]) t.push_back(x);
    std::vector<int> ch;
    for (const auto& x : c["c"]) ch.push_back(x);
    const Rate r = decode_rates(t, ch, c["ct"], c.value("head", 16), c.value("tail", 4));
    rates.push_back({{"mid", r.mid ? ojson(*r.mid) : ojson(nullptr)}, {"e2e", r.e2e ? ojson(*r.e2e) : ojson(nullptr)}, {"info", r.info}});
  }
  out["rates"] = rates;
  ojson d4 = ojson::array();
  for (const auto& c : cases["distinct4"]) {
    const auto v = distinct4(c.get<std::string>());
    d4.push_back(v ? ojson(*v) : ojson(nullptr));
  }
  out["distinct4"] = d4;
  ojson leaks = ojson::array();
  for (const auto& c : cases["leaks"]) {
    Stream r;
    r.content = c.value("content", "");
    r.reasoning = c.value("reasoning", "");
    leaks.push_back(thinking_leak(r));
  }
  out["leaks"] = leaks;
  ojson rounds = ojson::array();
  for (const auto& c : cases["rounds"]) rounds.push_back(py_round(c[0].get<double>(), c[1].get<int>()));
  out["rounds"] = rounds;
  ojson sums = ojson::array();
  for (const auto& c : cases["summaries"]) sums.push_back(summary(c));
  out["summaries"] = sums;
  printf("%s\n", out.dump().c_str());
  return 0;
}

// A made-up run: what make_result does with it is what tests/test_bench.py checks against the schema
int result(bool quick) {
  RunInputs in;
  in.mac.identifier = "Mac16,7";
  mac_model(in.mac.identifier, &in.mac.name, &in.mac.year);
  in.mac.chip = "Apple M4 Pro";
  in.mac.cpu_cores = 14, in.mac.cpu_performance_cores = 10, in.mac.cpu_efficiency_cores = 4, in.mac.gpu_cores = 20;
  in.mac.memory_bytes = 51539607552ull;
  in.mac.macos = "27.0.1", in.mac.macos_build = "26A434";
  in.model = {.name = "qwen3.6-35b-a3b", .title = "Qwen3.6-35B-A3B", .variant = "4bit", .precision = "4-bit",
              .quant = "MLX affine 4-bit, group 64", .catalog = true, .repo = "Youssofal/Qwen3.6-35B-A3B-MTPLX-Optimized-Speed",
              .revision = "95460516fbfe34c48f577f67c9ed191f5d61fbaf", .decoding = "DFlash2",
              .decoding_detail = "DFlash2 speculative decoding (verify 7 of 7)", .drafter = "incoai/Qwen3.6-35B-A3B-DFlash2@51ef7b6"};
  in.quick = quick;
  if (quick) in.settings.decode_runs = 3, in.settings.greedy_runs = 3, in.settings.sizes = {4000};
  in.settings.model = "qwen3.6-35b-a3b";
  in.settings.ref_prompt_tokens = reference_prompt_tokens("qwen3.5");
  in.version = KAPITSA_VERSION, in.commit = "940ee7d";
  in.time_utc = "2026-10-18T09:12:44Z";
  in.power_start = {.source = "ac", .battery_percent = 84, .low_power_mode = false, .power_mode = "high"};
  in.power_end = in.power_start;
  in.vm_start.swap_used_mb = 0, in.vm_start.swapouts = 100, in.vm_start.memorystatus_level = 70;
  in.vm_end = in.vm_start;
  in.thermal_start = "nominal";
  in.quiet_wait_s = 16.2;
  ojson& raw = in.raw;
  double t = 1000;
  auto runs = [&](int n, double base, bool greedy) {
    ojson a = ojson::array();
    for (int i = 0; i < n; ++i)
      a.push_back({{"greedy", greedy}, {"invalid", ojson::array()}, {"flags", ojson::array()}, {"completion_tokens", 512},
                   {"decode_tps", base + i * 3.1}, {"decode_tps_e2e", base + i * 3.1 - 2}, {"finish", "length"}, {"distinct4", 0.91}});
    return a;
  };
  raw["warmup"] = {{"ok", true}};
  raw["phases"]["warmup"] = {t, t + 4};
  raw["decode"] = runs(in.settings.decode_runs, 147.5, false);
  raw["decode_summary"] = summary(raw["decode"]);
  raw["phases"]["decode"] = {t + 20, t + 40};
  raw["decode_greedy"] = runs(in.settings.greedy_runs, 172.2, true);
  raw["decode_greedy_summary"] = summary(raw["decode_greedy"]);
  raw["phases"]["decode_greedy"] = {t + 40, t + 56};
  raw["prefill"] = ojson::array();
  for (int size : in.settings.sizes) {
    const int pt = size == 4000 ? 4133 : 16286;
    const double ttft = size == 4000 ? 3.5355 : 16.517;
    raw["prefill"].push_back({{"target", size}, {"invalid", ojson::array()}, {"flags", ojson::array()}, {"prompt_tokens", pt},
                              {"expected_prompt_tokens", pt}, {"ttft_s", ttft}, {"prefill_tps", pt / ttft}, {"cold_cached_tokens", 0},
                              {"finish", "stop"},
                              {"cached", {{"samples", ojson::array({{{"ttft_s", 0.061}, {"prompt_tokens", pt + 40}, {"cached_tokens", pt + 30}},
                                                                    {{"ttft_s", 0.0603}, {"prompt_tokens", pt + 80}, {"cached_tokens", pt + 70}},
                                                                    {{"ttft_s", 0.0598}, {"prompt_tokens", pt + 120}, {"cached_tokens", pt + 110}}})},
                                          {"invalid", ojson::array()}, {"flags", ojson::array()}, {"median_ttft_s", 0.0603}}}});
    raw["phases"]["prefill_" + std::to_string(size)] = {t + 60, t + 70 + ttft};
    t += 30;
  }
  raw["tools"] = ojson::array({{{"thinking", false}, {"stream", {{"ok", true}}}, {"nonstream", {{"ok", true}}}, {"round_trip", {{"ok", true}}}},
                               {{"thinking", true}, {"stream", {{"ok", true}}}, {"nonstream", {{"ok", true}}}, {"round_trip", {{"ok", true}}}}});
  raw["tools_pass"] = tools_pass(raw["tools"]);
  raw["phases"]["tools"] = {t + 100, t + 110};
  for (const auto& [name, span] : raw["phases"].items())
    raw["memory"][name] = {{"phys_footprint", 21000000000ull}, {"phys_footprint_peak", 22678000000ull}, {"mapped_file_clean", 2506752},
                           {"swap_used_mb", 0}, {"memorystatus_level", 70}, {"swapouts_delta", 0}};
  // the GPU: quiet but for one busy stretch in the 4K prefill (flagged), and a little ambient load
  for (double x = 1000; x < t + 112; x += 2) {
    Sample sm;
    sm.t = x;
    const bool busy = x >= 1060 && x <= 1068;
    sm.foreign = busy ? 12.5 : 0.4;
    sm.top = busy ? "Google Chrome" : "-";
    sm.top_pct = sm.foreign;
    sm.ambient = 3.0;
    if (busy) sm.users = {{"Google Chrome", 12.5}};
    sm.thermal = "nominal";
    sm.power_source = "ac";
    in.samples.push_back(sm);
  }
  printf("%s", make_result(in).dump(2).c_str());
  printf("\n");
  return 0;
}

int plan(const std::string& path, const std::string& login) {
  const std::string content = read(path);
  const ojson r = ojson::parse(content);
  const PrPlan p = pr_plan(target_repo(), login, r, content);
  printf("%s\n", ojson{{"repo", p.repo}, {"fork", p.fork}, {"branch", p.branch}, {"path", p.path}, {"title", p.title},
                       {"body", p.body}, {"commands", p.commands},
                       {"submit_problem", submit_problem(r)}, {"file_name", result_file_name(r)}}
                     .dump()
                     .c_str());
  return 0;
}

// The protocol against a server (tests/test_bench.py's scripted one), with fixed nonces: warm-up, one decode at
// T = 0.6 and one greedy, the 4K prefill with its follow-ups, the tool checks
int run_protocol(int port) {
  Settings s;
  s.port = port;
  s.model = "qwen3.6-35b-a3b";
  s.turn_gap = 0.2;
  s.ref_prompt_tokens = reference_prompt_tokens("qwen3.5");
  Nonces n;
  n.fixed = true;
  ojson out = {{"warmup", warmup(s, n)}, {"decode", t_decode(s, false, n)}, {"greedy", t_decode(s, true, n)},
               {"prefill", t_prefill(s, 4000, n)}, {"tools_off", t_tools(s, false)}, {"tools_on", t_tools(s, true)}};
  printf("%s\n", out.dump().c_str());
  return 0;
}

// The GPU lock (BENCH_GPU_LOCK names a test file): takes it, says how long it waited and who held it, holds it for
// `hold` seconds, releases it
int lock_test(double hold) {
  const auto t0 = std::chrono::steady_clock::now();
  std::string holders;
  bool waited = false;
  GpuLock l;
  const bool ok = l.acquire([&](const std::string& who) { holders = who, waited = true; });
  const double secs = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  printf("%s\n", ojson{{"ok", ok}, {"path", GpuLock::path()}, {"waited", waited}, {"wait_s", secs}, {"holders", holders}}.dump().c_str());
  fflush(stdout);
  if (ok && hold > 0) std::this_thread::sleep_for(std::chrono::milliseconds(long(hold * 1000)));
  l.release();
  return ok ? 0 : 1;
}

int machine() {
  const Mac m = this_mac();
  const Power p = power();
  const Vm v = vm();
  const GpuSnap g = gpu_snapshot();
  printf("%s\n", ojson{{"identifier", m.identifier}, {"name", m.name}, {"year", m.year},
                       {"display", mac_display(m.name, m.year, m.chip, m.identifier)}, {"chip", m.chip}, {"cpu_cores", m.cpu_cores},
                       {"cpu_performance_cores", m.cpu_performance_cores}, {"cpu_efficiency_cores", m.cpu_efficiency_cores},
                       {"gpu_cores", m.gpu_cores}, {"memory_bytes", m.memory_bytes}, {"macos", m.macos}, {"macos_build", m.macos_build},
                       {"power_source", p.source}, {"battery_percent", p.battery_percent}, {"low_power_mode", p.low_power_mode},
                       {"power_mode", p.power_mode}, {"thermal", thermal_state()}, {"swap_used_mb", v.swap_used_mb},
                       {"swapouts", v.swapouts}, {"memorystatus_level", v.memorystatus_level}, {"gpu_clients", g.size()},
                       {"gpu_memory_in_use", gpu_memory_in_use()}, {"ancestors", ancestors().size()}, {"ambient", ambient_names()}}
                     .dump(2)
                     .c_str());
  return 0;
}

// A folder's precision, counted in weight bytes: a pack's top-level "bits" is only the default its per-module entries
// override, and in the Q2_0 Flash-Next pack 91% of the bytes are Q2_0 2-bit experts under a "bits": 4 default.
int precision_test() {
  char dir[] = "/tmp/kapitsa-precision-XXXXXX";
  if (!mkdtemp(dir)) return 1;
  const std::string d = dir;
  int bad = 0;
  auto check = [&](const char* what, const std::string& got, const std::string& want) {
    const bool ok = got == want;
    printf("%s %s -> \"%s\" (want \"%s\")\n", ok ? "ok  " : "FAIL", what, got.c_str(), want.c_str());
    if (!ok) ++bad;
  };
  auto write = [&](const std::string& name, const std::string& s) {
    std::ofstream(d + "/" + name, std::ios::binary) << s;
  };
  // a safetensors file is an 8-byte header length, the JSON header, then the tensors: only the byte counts matter here
  auto shard = [&](const std::string& name, const std::vector<std::pair<std::string, size_t>>& tensors) {
    ojson h = ojson::object();
    size_t off = 0;
    for (auto& [n, bytes] : tensors) {
      h[n] = {{"dtype", "U32"}, {"shape", {1}}, {"data_offsets", {off, off + bytes}}};
      off += bytes;
    }
    const std::string body = h.dump();
    uint64_t n = body.size();
    std::string f(8, '\0');
    memcpy(f.data(), &n, sizeof n);
    write(name, f + body + std::string(off, '\0'));
  };
  std::string q;

  write("config.json", R"({"quantization": {"bits": 4, "group_size": 64, "a.p": {"bits": 4, "group_size": 64}}})");
  shard("model-1.safetensors", {{"a.p.weight", 100}, {"b.q.weight", 300}});
  check("one format: the config's default", folder_precision(d, &q) + " / " + q, "4-bit / 4-bit group 64 100%");

  write("config.json", R"({"quantization": {"bits": 4, "group_size": 64,
      "a.p": {"bits": 4, "group_size": 64}, "e.x": {"bits": 2, "group_size": 64, "mode": "q2_0"}}})");
  shard("model-1.safetensors", {{"a.p.weight", 9}, {"e.x.weight", 91}});
  check("a dominant per-module format", folder_precision(d, &q) + " / " + q,
        "2-bit (mixed) / 4-bit group 64 9%, Q2_0 2-bit 91%");

  write("config.json", R"({"model_type": "qwen4_exp"})");
  shard("model-1.safetensors", {{"a.p.weight", 100}});
  check("no quantization", folder_precision(d, &q) + " / " + q, "bf16 / bf16");

  // the weights unreadable here: the config's default, stated as that and not as a measurement
  std::remove((d + "/model-1.safetensors").c_str());
  write("config.json", R"({"quantization": {"bits": 6, "group_size": 64, "a.p": {"bits": 6, "group_size": 64}}})");
  check("no weights to count", folder_precision(d, &q) + " / " + q, "6-bit / 6-bit group 64");

  std::remove((d + "/config.json").c_str());
  rmdir(dir);
  return bad ? 1 : 0;
}

// AGENTS.md's rule for a caller that already holds the lock, under each spelling: NI_LOCK_HELD or NACE_GPU_LOCK_HELD,
// unset or "0" meaning no. A caller holding the lock must be recognized: flock() is per open file description, so
// taking it a second time in the same process blocks on the first, which is what a wrapper script did before this
// check existed for `kapitsa bench`.
int lock_held_test() {
  struct Case {
    const char* ni;
    const char* nace;
    bool want;
  } cases[] = {{"1", nullptr, true},    {nullptr, "1", true},  {"1", "1", true},  {"0", nullptr, false},
               {nullptr, "0", false},   {"", nullptr, false},  {nullptr, nullptr, false}, {nullptr, "", false}};
  int bad = 0;
  for (const Case& c : cases) {
    unsetenv("NI_LOCK_HELD");
    unsetenv("NACE_GPU_LOCK_HELD");
    if (c.ni) setenv("NI_LOCK_HELD", c.ni, 1);
    if (c.nace) setenv("NACE_GPU_LOCK_HELD", c.nace, 1);
    const bool got = GpuLock::held_by_caller();
    printf("%s NI_LOCK_HELD=%s NACE_GPU_LOCK_HELD=%s -> %s (want %s)\n", got == c.want ? "ok  " : "FAIL",
           c.ni ? c.ni : "-", c.nace ? c.nace : "-", got ? "held" : "not held", c.want ? "held" : "not held");
    if (got != c.want) ++bad;
  }
  unsetenv("NI_LOCK_HELD");
  unsetenv("NACE_GPU_LOCK_HELD");
  return bad ? 1 : 0;
}

}  // namespace

int main(int argc, char** argv) {
  const std::string cmd = argc > 1 ? argv[1] : "self";
  if (cmd == "self") return self_test();
  if (cmd == "protocol" && argc > 2) return protocol(argv[2]);
  if (cmd == "result") return result(argc > 2 && std::string(argv[2]) == "quick");
  if (cmd == "plan" && argc > 3) return plan(argv[2], argv[3]);
  if (cmd == "machine") return machine();
  if (cmd == "run" && argc > 2) return run_protocol(atoi(argv[2]));
  if (cmd == "lock") return lock_test(argc > 2 ? atof(argv[2]) : 0);
  if (cmd == "precision") return precision_test();
  if (cmd == "lock-held") return lock_held_test();
  fprintf(stderr, "usage: bench_test self | protocol CASES.json | result [quick] | plan RESULT.json LOGIN | machine | run PORT | lock [HOLD_S] | precision | lock-held\n");
  return 2;
}
