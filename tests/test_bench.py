#!/usr/bin/env python3
"""`kapitsa bench` against the harness it ports, on the CPU: no model, no GPU, nothing sent anywhere.

usage: test_bench.py [BUILD_DIR]   (default: build; needs BUILD_DIR/bench_test and BUILD_DIR/kapitsa)

1. bench_test self: the Mac table, the names and formats, the embedded corpus.
2. One protocol, two clients: bench/harness/bench.py and the C++ port run the same steps against one scripted server
   in this process, with the same nonces. Every request must be the same, body for body and key for key in order (the
   chat template renders the tools as JSON), with the same headers, and their records of the replies alike.
3. The rates and checks on the published runs' own data: decode_rates on every decode run's recorded events, distinct4
   on every saved text, Python's rounding, bench.py's summaries; with edge cases.
4. The result file: bench/community/schema.json (with jsonschema, when installed) and tools/community_check.py.
5. Submitting: the plan, `kapitsa bench submit --dry-run` with and without gh (a pull request is the only way in: no
   issue, no browser), and a stand-in gh that records what it is asked: nothing without an answer at a terminal, one question (Enter is a yes),
   then the pull request's calls.
6. `kapitsa bench` fails before loading anything when the model can't be had (a home without models, no network).
7. The GPU lock, on a test file: it waits for lockf's holder and names it, and lockf waits for it.
8. The whole command against the scripted server (KAPITSA_BENCH_SERVER, a test hook: no model, no lock): plain,
   --json and on a terminal; the result saved, valid against the schema, refused for submission.
"""
import glob, http.server, json, os, pty, random, re, select, shutil, signal, socketserver, subprocess, sys, tempfile, threading, time

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.normpath(os.path.join(HERE, ".."))
BUILD = os.path.abspath(sys.argv[1] if len(sys.argv) > 1 else os.path.join(REPO, "build"))
BENCH_TEST, KAPITSA = os.path.join(BUILD, "bench_test"), os.path.join(BUILD, "kapitsa")
sys.path.insert(0, os.path.join(REPO, "bench", "harness"))
import bench  # noqa: E402  (bench/harness/bench.py)
import agentic  # noqa: E402  (bench/harness/agentic.py)

FAILS = []


def check(ok, name, detail=""):
    print(("PASS " if ok else "FAIL ") + name + ("" if ok or not detail else f"  ({detail})"), flush=True)
    if not ok:
        FAILS.append(name)


def run(args, **kw):
    return subprocess.run(args, capture_output=True, text=True, timeout=kw.pop("timeout", 300), **kw)


# ---------------------------------------------------------------- 1. self checks
r = run([BENCH_TEST, "self"])
check(r.returncode == 0, "bench_test self", (r.stdout + r.stderr)[-500:])

# ---------------------------------------------------------------- 1b. the POWER flag and the POWER-INFO note
# pmset powermode is 0 automatic, 1 low power, 2 high power (the mapping src/bench/system.mm reads). Only battery and
# Low Power Mode drop a run: High Power Mode is this Mac's permanent AC state and most committed results sit at it, so
# it is provenance plus a POWER-INFO line, never a flag (ROUND 311/326).
check(bench.power_flags("Now drawing from 'AC Power'", "0") == [], "plugged in at powermode 0 needs no POWER flag")
one = ["POWER: run started on battery (High Power Mode) (numbers are not comparable with plugged-in automatic-mode "
       "runs)"]
check(bench.power_flags("Now drawing from 'Battery Power'", "2") == one, "battery in High Power Mode is one flag",
      str(bench.power_flags("Now drawing from 'Battery Power'", "2")))
check(bench.power_flags("Now drawing from 'Battery Power'", "0") ==
      ["POWER: run started on battery (numbers are not comparable with plugged-in automatic-mode runs)"],
      "battery at powermode 0 is flagged on the battery alone")
lp = bench.power_flags("Now drawing from 'AC Power'", "1")
check(lp == ["POWER: run started at pmset powermode 1 (Low Power Mode) (numbers are not comparable with plugged-in "
             "automatic-mode runs)"], "powermode 1 is Low Power Mode on AC", str(lp))
check(bench.power_flags("Now drawing from 'AC Power'", "2") == [],
      "AC in High Power Mode raises no flag", str(bench.power_flags("Now drawing from 'AC Power'", "2")))
check(bench.power_info("Now drawing from 'AC Power'", "2") == ["POWER-INFO: High Power Mode (pmset powermode 2)"],
      "AC in High Power Mode records one POWER-INFO line", str(bench.power_info("Now drawing from 'AC Power'", "2")))
check(bench.power_info("Now drawing from 'AC Power'", "0") == [] and bench.power_info("Now drawing from 'AC Power'", "1") == [],
      "automatic mode and Low Power Mode need no info line (the low one is already a flag)")
check(bench.power_info(None, None) == [], "no power state recorded, no info note")
check(bench.power_flags(None, None) == [], "no power state recorded, no claim made")
# A release that prints no powermode still flags Low Power Mode from the client's own reading.
check(bench.power_flags("Now drawing from 'AC Power'", None, True) ==
      ["POWER: run started in Low Power Mode (numbers are not comparable with plugged-in automatic-mode runs)"],
      "the client's lowpowermode reading raises the flag without a powermode", str(bench.power_flags("", None, True)))
check(bench.power_flags("Now drawing from 'AC Power'", "1", True) == lp,
      "powermode 1 and the client's reading are one flag, not two", str(bench.power_flags("", "1", True)))
check(agentic.parse_thermal("", "Now drawing from 'AC Power'", " powermode            1\n")["low_power"] is True,
      "powermode 1 reads as Low Power Mode")
check(agentic.parse_thermal("", "Now drawing from 'AC Power'", " powermode            2\n")["low_power"] is False,
      "powermode 2 is High Power Mode, not Low Power Mode")
check(agentic.parse_thermal("", "Now drawing from 'AC Power'", " lowpowermode         1\n")["low_power"] is True,
      "the older lowpowermode 1 spelling still reads as Low Power Mode")
check(agentic.parse_thermal("", "", " lowpowermode\n highpowermode\n")["low_power"] is False,
      "the bare capability tokens pmset -g cap prints are not a mode")
check(agentic.parse_thermal("", "Now drawing from 'Battery Power'", " powermode            0\n")["battery"] is True,
      "battery is read from pmset -g batt")
# Both keys on one release: "lowpowermode 0" also contains "powermode", so the read has to be anchored to the line.
check(bench.parse_powermode("System-wide power settings:\n lowpowermode         0\n powermode            2\n") == "2",
      "the anchored read takes powermode past a lowpowermode line", bench.parse_powermode(" lowpowermode 0\n powermode 2\n"))
check(bench.parse_powermode(" lowpowermode         1\n") == "1", "lowpowermode alone still gives the mode")
check(bench.parse_powermode("") is None, "no pmset text, no mode")
check(agentic.parse_thermal("", "", " lowpowermode 0\n powermode 2\n")["powermode"] == "2",
      "both clients read the same mode from the same text")
# An --agentic run passes through bench.py and then compare_engines; the flag must appear once, not twice.
f = bench.power_flags("Now drawing from 'Battery Power'", "2")
check(bench.add_power_flags(f, "Now drawing from 'AC Power'", "2") == f and len(f) == 1,
      "an existing POWER flag is not duplicated", str(f))
g = []
check(bench.add_power_flags(g, "Now drawing from 'AC Power'", "0") == [] and g == [],
      "no flag when the power state is normal")
notes = bench.add_power_info([], "Now drawing from 'AC Power'", "2")
check(notes == ["POWER-INFO: High Power Mode (pmset powermode 2)"]
      and bench.add_power_info(notes, "Now drawing from 'AC Power'", "2") == notes and len(notes) == 1,
      "the POWER-INFO note appears once, not twice", str(notes))
# A table whose arms started in different modes is not a comparison: a row read in a mode the rest of the table did
# not record is marked and kept out of the best values (ROUND 326 item 3). Built through the real
# path — result files on disk, then load(), then table() — so a wrong key (conditions.power_mode is community-only; the
# harness writes provenance.system_start.powermode) or grouping by config instead of by the table fails here.
import compare_table  # noqa: E402  (bench/harness/compare_table.py)


def pair_result(dirpath, name, engine, pm, tps):
    """One harness result file: schema 2, one prefill point, the mode where compare_engines records it."""
    d = {"label": name, "config_label": name, "model_name": "Test Model", "schema": 2, "engine": engine,
         "display": engine, "when": "2026-10-25", "decode_summary": {"median_tps": tps},
         "prefill": [{"target": 4000, "prefill_tps": 1000.0}],
         "provenance": {"system_start": {"power": "Now drawing from 'AC Power'", "powermode": pm}}}
    with open(os.path.join(dirpath, name + ".json"), "w") as fh:
        json.dump(d, fh)


def one_table(dirpath):
    best, _, _ = compare_table.load([dirpath], False)
    return compare_table.table("Test Model", [r for (m, _), r in best.items() if m == "Test Model"]), best


with tempfile.TemporaryDirectory() as tmp:  # two arms at 0, ours at 2: the 2 row is the odd one out
    pair_result(tmp, "kapitsa-4bit", "Kapitsa", "2", 100.0)
    pair_result(tmp, "llamacpp-4bit", "llama.cpp", "0", 200.0)
    pair_result(tmp, "ollama-4bit", "ollama", "0", 150.0)
    md, best = one_table(tmp)
    check(sorted(str(r["powermode"]) for r in best.values()) == ["0", "0", "2"],
          "the mode is read from provenance.system_start.powermode, where the harness writes it",
          str([(k, r["powermode"]) for k, r in best.items()]))
    check("power-mode mismatch (2 vs 0)" in md, "the odd-mode row is marked in the flag column", md[-400:])
    check("**200.0**" in md and "**100.0**" not in md,
          "a best among the reference-mode rows still counts; the odd-mode row is out", md[-400:])
with tempfile.TemporaryDirectory() as tmp:  # one arm each: no reference mode, so no comparison at all
    pair_result(tmp, "kapitsa-4bit", "Kapitsa", "2", 100.0)
    pair_result(tmp, "llamacpp-4bit", "llama.cpp", "0", 200.0)
    md, _ = one_table(tmp)
    check(md.count("power-mode mismatch (2 vs 0)") == 2, "a two-mode tie marks every arm", md[-400:])
    check("**" not in md, "a two-mode tie keeps no best values", md[-400:])
with tempfile.TemporaryDirectory() as tmp:  # same mode everywhere: nothing to mark
    pair_result(tmp, "kapitsa-4bit", "Kapitsa", "2", 100.0)
    pair_result(tmp, "llamacpp-4bit", "llama.cpp", "2", 200.0)
    md, _ = one_table(tmp)
    check("power-mode mismatch" not in md, "a table whose arms share one mode is not marked", md[-300:])
check(compare_table.short_flags({"power_mismatch": "power-mode mismatch (2 vs 0)", "invalid": [], "contended": False,
                                 "flags": []}).startswith("power-mode mismatch"),
      "the mismatch shows in the flag column")

# ---------------------------------------------------------------- 2. one protocol, two clients


class Script(http.server.BaseHTTPRequestHandler):
    """A server that answers like Kapitsa's /v1/chat/completions (SSE in HTTP/1.1 chunks) and records each request."""
    protocol_version = "HTTP/1.1"
    log = []
    prompt = {}  # session -> last prompt_tokens
    custom_context = 0
    in_context = False
    cache_override = None
    interrupt_pid = 0

    def do_GET(self):
        b = json.dumps({"data": [{"context_length": Script.custom_context,
                                  "context_fit": Script.custom_context}]}).encode()
        self.send_response(200)
        self.send_header("Content-Length", str(len(b)))
        self.end_headers()
        self.wfile.write(b)

    @staticmethod
    def custom_count(body):
        system = body.get("system", "")
        messages = body.get("messages", [])
        return (len(system) + sum(len(m.get("content", "")) for m in messages)) // 4 + 16


    def log_message(self, *a):
        pass

    def send_events(self, events):
        if self.headers.get("X-Kapitsa-Bench-Telemetry") == "1":
            usage = next((e['usage'] for e in reversed(events) if isinstance(e, dict) and 'usage' in e), {})
            total = usage.get('prompt_tokens', 0)
            count = usage.get('completion_tokens', 0)
            base = dict(phase=1, prompt_tokens=total, processed_tokens=total // 2, cached_tokens=0,
                        completion_tokens=0, cycles=0, speculative=2, final=False)
            final = dict(base, phase=3, processed_tokens=total, completion_tokens=count, cycles=128, final=True)
            events = [{'kapitsa_progress': base}] + events + [{'kapitsa_progress': final}]

        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Transfer-Encoding", "chunked")
        self.send_header("Connection", "close")
        self.end_headers()
        for ev in events + ["[DONE]"]:
            data = ("data: " + (ev if isinstance(ev, str) else json.dumps(ev)) + "\n\n").encode()
            self.wfile.write(b"%x\r\n%s\r\n" % (len(data), data))
            self.wfile.flush()
            if isinstance(ev, dict) and 'kapitsa_progress' in ev and not ev['kapitsa_progress']['final']:
                time.sleep(0.35)  # prove telemetry does not start TTFT, and make the bar visible in terminal checks
            time.sleep(0.0005)
        self.wfile.write(b"0\r\n\r\n")

    def do_POST(self):
        n = int(self.headers.get("Content-Length", "0"))
        raw = self.rfile.read(n)
        body = json.loads(raw)
        headers = {k.lower(): v for k, v in self.headers.items()
                   if k.lower() not in ("host", "user-agent", "accept", "accept-encoding", "content-length", "connection")}
        Script.log.append({"path": self.path, "headers": dict(sorted(headers.items())), "body": body})
        if self.path == "/v1/messages/count_tokens":
            Script.in_context = True
            if Script.interrupt_pid:
                os.kill(Script.interrupt_pid, signal.SIGINT)
                Script.interrupt_pid = 0
            b = json.dumps({"input_tokens": self.custom_count(body)}).encode()
            self.send_response(200)
            self.send_header("Content-Length", str(len(b)))
            self.end_headers()
            self.wfile.write(b)
            return
        msgs = body["messages"]
        chunk = lambda delta, finish=None, usage=None: dict({"choices": [{"index": 0, "delta": delta, "finish_reason": finish}]},
                                                            **({"usage": usage} if usage else {}))
        role = [chunk({"role": "assistant", "content": ""})]
        if body.get("tools"):
            if msgs[-1]["role"] == "tool":
                events = role + [chunk({"content": "It prints hello "}), chunk({"content": "from nace."}),
                                 chunk({}, "stop", {"prompt_tokens": 210, "completion_tokens": 7})]
            else:
                call = {"index": 0, "id": "call_7", "type": "function",
                        "function": {"name": "read_file", "arguments": "{\"path\": \"src/main.py\"}"}}
                think = body.get("chat_template_kwargs", {}).get("enable_thinking")
                events = role + ([chunk({"reasoning_content": "I should open it."})] if think else []) + \
                    [chunk({"tool_calls": [call]}), chunk({}, "tool_calls", {"prompt_tokens": 180, "completion_tokens": 20})]
            if not body.get("stream"):
                msg = {"role": "assistant", "content": "", "tool_calls": [
                    {"id": "call_8", "type": "function", "function": {"name": "read_file", "arguments": "{\"path\": \"src/main.py\"}"}}]}
                out = json.dumps({"choices": [{"index": 0, "message": msg, "finish_reason": "tool_calls"}],
                                  "usage": {"prompt_tokens": 180, "completion_tokens": 20}}).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(out)))
                self.end_headers()
                self.wfile.write(out)
                return
            return self.send_events(events)
        if body["max_tokens"] == 512:  # a decode: 512 tokens in 436 events of 1 or 2 tokens, distinct words
            rng = random.Random(len(Script.log))
            words = [f"w{rng.randrange(10**6)}" for _ in range(600)]
            events, k = role, 0
            for i in range(436):
                take = 2 if i < 76 else 1
                events.append(chunk({"content": " ".join(words[k:k + take]) + " "}))
                k += take
            events.append(chunk({}, "length", {"prompt_tokens": self.custom_count(body) if Script.in_context else 64, "completion_tokens": 512}))
            return self.send_events(events)
        sid = self.headers.get("X-Session-Id") or "-"
        sys_len = len(msgs[0]["content"])
        if len(msgs) == 2:  # a cold prompt: its size by its characters
            pt = self.custom_count(body) if Script.in_context else 4133 if 15000 < sys_len < 20000 else 16286 if sys_len > 60000 else 2900
            cached = 0
        else:  # a follow-up: the conversation so far, from the cache
            cached = Script.prompt.get(sid, 0) + 6
            pt = cached + 30
        Script.prompt[sid] = pt
        cache_details = {"cached_tokens": cached}
        if Script.in_context and len(msgs) > 2 and Script.cache_override is not None:
            cache_details = {} if Script.cache_override == "missing" else {"cached_tokens": pt + 100}
        answer = "ok" if body["max_tokens"] == 64 else "The first file implements a speech recognition model."
        events = role + [chunk({"content": w + " "}) for w in answer.split()] + \
            [chunk({}, "stop", {"prompt_tokens": pt, "completion_tokens": len(answer.split()),
                                "prompt_tokens_details": cache_details})]
        self.send_events(events)


class Threaded(socketserver.ThreadingMixIn, http.server.HTTPServer):
    daemon_threads = True


srv = Threaded(("127.0.0.1", 0), Script)
port = srv.server_address[1]
threading.Thread(target=srv.serve_forever, daemon=True).start()

# the C++ port (fixed nonces) ...
Script.log, Script.prompt = [], {}
r = run([BENCH_TEST, "run", str(port)], timeout=120)
cpp = json.loads(r.stdout) if r.returncode == 0 else {}
cpp_log = Script.log
check(r.returncode == 0 and cpp, "the C++ protocol runs against the scripted server", r.stderr[-300:])
# ... and bench.py with the same nonces
Script.log, Script.prompt = [], {}
bench.random.random = lambda: 0.123456
bench.random.getrandbits = lambda n: 0x0123456789abcdef & ((1 << n) - 1)
a = bench.parse_args(["--base-url", f"http://127.0.0.1:{port}/v1", "--model", "qwen3.6-35b-a3b", "--label", "t",
                      "--turn-gap", "0.2"])
py = {"warmup": bench.warmup(a, log=lambda m: None), "decode": bench.t_decode(a), "greedy": bench.t_decode(a, greedy=True),
      "prefill": bench.t_prefill(a, 4000, bench.parse_ref(a)), "tools_off": bench.t_tools(a, False),
      "tools_on": bench.t_tools(a, True)}
py_log = Script.log
# warm-up 2, decode 1, greedy 1, the 4K prompt and its 3 follow-ups, and 3 per tool test (streamed, whole, round trip)
check(len(cpp_log) == len(py_log) == 14, "both send the same 14 requests", f"{len(cpp_log)} vs {len(py_log)}")
for i, (c, p) in enumerate(zip(cpp_log, py_log)):
    if c["headers"] != p["headers"]:
        check(False, f"request {i + 1} sends the same headers", f"{c['headers']} vs {p['headers']}")
        break
    same = c["path"] == p["path"] and json.dumps(c["body"]) == json.dumps(p["body"])
    if not same:
        diff = [k for k in set(c["body"]) | set(p["body"]) if json.dumps(c["body"].get(k)) != json.dumps(p["body"].get(k))]
        check(False, f"request {i + 1} is the same", f"keys differ: {diff}; order: {list(c['body'])} vs {list(p['body'])}")
        break
else:
    check(bool(cpp_log), "every request is the same, key for key, in order (bodies, paths, headers)")
# the prompts themselves: byte for byte the harness's
four_k = [x for x in py_log if x["body"]["max_tokens"] == 256 and len(x["body"]["messages"]) == 2][0]["body"]["messages"][0]["content"]
check(four_k == f"[session 0123456789abcdef] {bench.SYS}\n\n# Repository context\n{bench.build_context(4000)}",
      "the 4K prompt is the harness's, from the frozen corpus")


def pick(d, keys):
    return {k: d.get(k) for k in keys}


for k in ("decode", "greedy"):
    keys = ("greedy", "invalid", "flags", "completion_tokens", "chunks", "finish", "usage_reported", "distinct4")
    check(pick(cpp[k], keys) == pick(py[k], keys), f"t_decode ({k}) records alike", f"{pick(cpp[k], keys)} vs {pick(py[k], keys)}")
    check(cpp[k]["rate"]["rate_method"] == py[k]["rate"]["rate_method"] == "chars" and
          cpp[k]["rate"]["events"] == py[k]["rate"]["events"], f"t_decode ({k}): the same rate method over the same events")
keys = ("target", "invalid", "flags", "prompt_tokens", "expected_prompt_tokens", "cold_cached_tokens", "finish")
check(pick(cpp["prefill"], keys) == pick(py["prefill"], keys), "t_prefill records alike",
      f"{pick(cpp['prefill'], keys)} vs {pick(py['prefill'], keys)}")
cs = [pick(s, ("prompt_tokens", "cached_tokens", "finish")) for s in cpp["prefill"]["cached"]["samples"]]
ps = [pick(s, ("prompt_tokens", "cached_tokens", "finish")) for s in py["prefill"]["cached"]["samples"]]
check(cs == ps and len(cs) == 3, "the follow-ups alike", f"{cs} vs {ps}")
check(cpp["prefill"]["cached"]["invalid"] == py["prefill"]["cached"]["invalid"] and
      cpp["prefill"]["cached"]["flags"] == py["prefill"]["cached"]["flags"], "the follow-ups' checks alike")
for k in ("tools_off", "tools_on"):
    c, p = cpp[k], py[k]
    st = lambda x: {kk: x["stream"].get(kk) for kk in ("ok", "finish", "content_leak")} | {
        "calls": [(t["name"], t["arguments"], t["id"]) for t in x["stream"]["tool_calls"]]}
    check(st(c) == st(p), f"t_tools ({k}): the streamed call alike", f"{st(c)} vs {st(p)}")
    ns = lambda x: (x["nonstream"]["ok"], [(t["name"], t["arguments"], t["id"]) for t in x["nonstream"].get("tool_calls", [])])
    check(ns(c) == ns(p), f"t_tools ({k}): the whole reply alike")
    check(c["round_trip"]["ok"] == p["round_trip"]["ok"] == True, f"t_tools ({k}): the round trip passes in both")
check(bench.tools_pass([py["tools_off"], py["tools_on"]]), "the scripted tool checks pass")
wk = lambda w: [pick(s, ("name", "ok", "prompt_tokens", "completion_tokens", "finish", "thinking_leak")) for s in w["steps"]]
check(wk(cpp["warmup"]) == wk(py["warmup"]), "the warm-up alike", f"{wk(cpp['warmup'])} vs {wk(py['warmup'])}")

# ---------------------------------------------------------------- 3. rates and checks on the published runs' data
cases = {"model": "qwen3.6-35b-a3b", "nonce": "session 0123456789abcdef", "run": "0.123456",
         "contexts": [{"size": 4000}, {"size": 16000}, {"size": 2700, "offset": 100000}], "rates": [], "distinct4": [],
         "leaks": [], "rounds": [], "summaries": []}
runs = []
for f in sorted(glob.glob(os.path.join(REPO, "bench", "results", "*", "*.json"))):
    try:
        res = json.load(open(f))
    except Exception:
        continue
    if not isinstance(res, dict):  # not a run's record (2026-10-21-kflash-trees/kflash-merge.json lists its arms)
        continue
    for d in (res.get("decode") or []) + (res.get("decode_greedy") or []):
        if d.get("events_t_ms") and d.get("completion_tokens"):
            runs.append(d)
runs = runs[:400]
for d in runs:
    cases["rates"].append({"t": [x / 1000 for x in d["events_t_ms"]], "c": d["events_chars"], "ct": d["completion_tokens"]})
    cases["distinct4"].append(d.get("text") or d.get("reasoning") or "")
# edge cases: one token per event, too few events, all text in one event, no tokens
cases["rates"] += [{"t": [0.1 * i for i in range(512)], "c": [3] * 512, "ct": 512},
                   {"t": [0.5], "c": [10], "ct": 512}, {"t": [0.1, 0.2], "c": [0, 0], "ct": 10},
                   {"t": [0.1, 0.2, 0.3], "c": [100, 1, 1], "ct": 30, "head": 16, "tail": 4},
                   {"t": [0.01 * i for i in range(100)], "c": [5] * 100, "ct": 0}]
cases["distinct4"] += ["café naïve façade_1 x² 東京 東京 🚨🚨 été ٣٤ … — «quote»" * 3, "a b c", "", "x" * 50,
                       " ".join(["same words again"] * 40), "tab\tsep\nnew line nbsp　ideo"]
cases["leaks"] = [{"content": "<think>x</think>y"}, {"content": "  \n<think>"}, {"content": "a</think>b"}, {"reasoning": " \n"},
                  {"reasoning": "hmm", "content": "ok"}, {"content": "plain"}]
cases["rounds"] = [[2.675, 2], [0.125, 2], [0.375, 2], [1169.45, 1], [0.06035, 4], [153.7449999, 1], [-0.5, 0], [1e-9, 4]]
cases["summaries"] = [[{"invalid": [], "flags": [], "decode_tps": x, "decode_tps_e2e": x - 1} for x in (150.1, 147.25, 160.9, 152.3)],
                      [{"invalid": ["x"], "flags": ["f1"], "decode_tps": 10}, {"invalid": [], "flags": ["f2"], "decode_tps": None},
                       {"invalid": [], "flags": [], "decode_tps": 0}, {"invalid": [], "flags": ["f1"], "decode_tps": 99.999}]]
with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as fh:
    json.dump(cases, fh)
r = run([BENCH_TEST, "protocol", fh.name], timeout=300)
os.unlink(fh.name)
out = json.loads(r.stdout) if r.returncode == 0 else {}
check(r.returncode == 0, "bench_test protocol", r.stderr[-300:])
ctxs = out.get("prompts", {})
import hashlib  # noqa: E402
for c in cases["contexts"]:
    s = bench.build_context(c["size"], offset=c.get("offset", 0)).encode()
    got = ctxs.get(f"context_{c['size']}_{c.get('offset', 0)}", {})
    check(got.get("sha256") == hashlib.sha256(s).hexdigest() and got.get("bytes") == len(s),
          f"build_context({c['size']}, offset {c.get('offset', 0)}) is the harness's, byte for byte")
p = out.get("prompts", {})
check(json.dumps(p.get("tools")) == json.dumps(bench.TOOLS), "TOOLS, key for key")
check(p.get("followups") == bench.FOLLOWUPS, "the follow-up questions")
check(json.dumps(p.get("tools_messages")) == json.dumps(bench.tools_messages()), "the tool test's messages")
bench.random.random = lambda: 0.123456
check(json.dumps(p.get("decode_messages")) == json.dumps(bench.decode_messages()), "the decode prompt (with the same nonce)")
check(json.dumps(p.get("prefill_messages_4000")) == json.dumps(bench.prefill_messages(bench.build_context(4000), "session 0123456789abcdef",
      "In one sentence, what is the first file in the repository context about?")), "the 4K prefill messages")
check(json.dumps(p.get("warm_messages")) == json.dumps(bench.prefill_messages(bench.build_context(bench.WARM_TOKENS, offset=bench.WARM_OFFSET_CHARS),
      "warmup 0123456789abcdef", "Summarize the first file in the repository context.")), "the warm-up messages")
check(json.dumps(p.get("body_decode")) == json.dumps(bench.body_of(a, bench.decode_messages(), 512)), "the decode request body")
check(json.dumps(p.get("body_greedy")) == json.dumps(bench.body_of(a, bench.decode_messages(), 512, greedy=True)), "the greedy request body")
check(json.dumps(p.get("body_tools_on")) == json.dumps(bench.body_of(a, bench.tools_messages(), 4096, think=True, tools=bench.TOOLS,
      tool_choice="auto")), "the thinking-on tool request body")
bad = 0
for i, (c, got) in enumerate(zip(cases["rates"], out.get("rates", []))):
    mid, e2e, info = bench.decode_rates({"ev_t": c["t"], "ev_c": c["c"]}, c["ct"], c.get("head", 16), c.get("tail", 4))
    same = (mid is None) == (got["mid"] is None) and (mid is None or abs(mid - got["mid"]) <= 1e-9 * abs(mid)) and \
        (e2e is None) == (got["e2e"] is None) and (e2e is None or abs(e2e - got["e2e"]) <= 1e-9 * abs(e2e)) and \
        json.dumps(info, sort_keys=True) == json.dumps(got["info"], sort_keys=True)
    if not same:
        bad += 1
        if bad <= 3:
            print(f"   rate case {i}: py {mid} {e2e} {info} / c++ {got}")
check(bad == 0 and len(out.get("rates", [])) == len(cases["rates"]),
      f"decode_rates on {len(runs)} published runs' events and the edge cases ({bad} differ)")
bad = [i for i, (t, got) in enumerate(zip(cases["distinct4"], out.get("distinct4", []))) if bench.distinct4(t) != got]
check(not bad and len(out.get("distinct4", [])) == len(cases["distinct4"]), f"distinct4 on {len(cases['distinct4'])} texts",
      f"differ at {bad[:5]}: {[(bench.distinct4(cases['distinct4'][i]), out['distinct4'][i]) for i in bad[:3]]}")
leaks = [bench.thinking_leak(x) for x in cases["leaks"]]
check(leaks == out.get("leaks"), "thinking_leak", f"{leaks} vs {out.get('leaks')}")
rounds = [round(x, n) for x, n in cases["rounds"]]
check(rounds == out.get("rounds"), "Python's round()", f"{rounds} vs {out.get('rounds')}")
sums = [bench._summary(s) for s in cases["summaries"]]
check(json.dumps(sums, sort_keys=True) == json.dumps(out.get("summaries"), sort_keys=True), "bench.py's _summary",
      f"{sums} vs {out.get('summaries')}")

# ---------------------------------------------------------------- 4. the result file
tmp = tempfile.mkdtemp(prefix="kapitsa-bench-test-")
results = {}
for mode in ("full", "quick"):
    r = run([BENCH_TEST, "result"] + (["quick"] if mode == "quick" else []))
    results[mode] = r.stdout
    with open(os.path.join(tmp, f"{mode}.json"), "w") as fh:
        fh.write(r.stdout)
schema = json.load(open(os.path.join(REPO, "bench", "community", "schema.json")))
try:
    import jsonschema
    jsonschema.Draft202012Validator.check_schema(schema)
    for mode, text in results.items():
        errs = list(jsonschema.Draft202012Validator(schema).iter_errors(json.loads(text)))
        check(not errs, f"the {mode} result validates against schema.json", "; ".join(e.message for e in errs[:3]))
    broken = json.loads(results["full"])
    broken["mac"]["serial"] = "C02XXXX"
    broken["results"]["decode"]["median_tps"] = "fast"
    check(len(list(jsonschema.Draft202012Validator(schema).iter_errors(broken))) == 2,
          "schema.json refuses an extra field (a serial number) and a wrong type")
except ImportError:
    print("SKIP schema validation: pip install jsonschema", flush=True)
r = run([sys.executable, os.path.join(REPO, "tools", "community_check.py"), "--no-git", os.path.join(tmp, "full.json"),
         os.path.join(tmp, "quick.json")])
check(r.returncode == 0, "tools/community_check.py accepts both", (r.stdout + r.stderr)[-600:])
full = json.loads(results["full"])
check(len(json.dumps(full, separators=(",", ":"))) < 2500, "the result is small enough to read and to travel in an address",
      str(len(json.dumps(full))))
check(full["protocol"].get("temperature") == 0.6, "the result records its writing runs' temperature", str(full["protocol"]))
import getpass  # noqa: E402


def private_names():
    """This Mac's user name and its names on the network (scutil), and the words for a serial number and a path"""
    out = [("user name", getpass.getuser()), ("home path", "/Users/"), ("serial number", "serial")]
    for k in ("LocalHostName", "ComputerName", "HostName"):
        v = run(["/usr/sbin/scutil", "--get", k]).stdout.strip()
        if len(v) >= 6:
            out.append((k, v))
    return out


for what, k in private_names():
    check(k.lower() not in results["full"].lower(), f"no {what} in the result")

# ---------------------------------------------------------------- 5. submitting
r = run([BENCH_TEST, "plan", os.path.join(tmp, "full.json"), "tester"])
plan = json.loads(r.stdout)
check(plan["title"] == "Benchmark: MacBook Pro (16-inch, 2024) · M4 Pro · 48 GB · Qwen3.6 35B-A3B 4-bit", "the pull request's title",
      plan["title"])
check(plan["path"].startswith("bench/community/results/kapitsa-bench-2026-10-18-m4-pro-qwen3.6-35b-a3b-4bit-") and
      plan["path"].endswith(".json"), "the file's path", plan["path"])
check(plan["fork"] == "tester/kapitsa" and plan["submit_problem"] == "", "the fork, and nothing in the way")
check("issue_url" not in plan, "the plan has no issue form: a pull request is the only way in")
# Flint writes at 1.0, its model card's: its card says so, from the result's record or, in a result written before
# kapitsa bench recorded the temperature, from the model's name
flint = json.loads(results["full"])
flint["model"].update(name="flint", title="Recursive Flint 40B-A2.5B", variant="4bit", precision="4-bit", decoding="plain",
                      decoding_detail="plain decoding", drafter=None)
for kind in ("recorded", "older"):
    if kind == "recorded":
        flint["protocol"]["temperature"] = 1.0
    else:
        del flint["protocol"]["temperature"]
    with open(os.path.join(tmp, f"flint-{kind}.json"), "w") as fh:
        json.dump(flint, fh, indent=2)
    body = json.loads(run([BENCH_TEST, "plan", os.path.join(tmp, f"flint-{kind}.json"), "tester"]).stdout)["body"]
    check("| Writing, T = 1.0 |" in body and "T = 0.6" not in body, f"Flint's card: writing at T = 1.0 ({kind} result)",
          body[:300])

# the conditions line names the decoding: "DFlash2 drafter", "KFlash decoding" (its drafter recorded, issue #295),
# "prompt-lookup decoding"
for decoding, detail, drafter, want in (
        ("DFlash2", "DFlash2 speculative decoding (verify 7 of 7)", "incoai/Qwen3.6-35B-A3B-DFlash2@51ef7b6", " · DFlash2 drafter · "),
        ("KFlash", "KFlash speculative decoding (DFlash2 lattice, tree verify)", "incoai/Qwen3.6-35B-A3B-DFlash2@51ef7b6",
         " · KFlash decoding · "),
        ("prompt-lookup", "prompt-lookup speculative decoding (up to 4 drafts per cycle)", None, " · prompt-lookup decoding · ")):
    r = json.loads(results["full"])
    r["model"].update(decoding=decoding, decoding_detail=detail, drafter=drafter)
    with open(os.path.join(tmp, f"dec-{decoding}.json"), "w") as fh:
        json.dump(r, fh, indent=2)
    body = json.loads(run([BENCH_TEST, "plan", os.path.join(tmp, f"dec-{decoding}.json"), "tester"]).stdout)["body"]
    check(want in body, f"the card's conditions line: {want.strip(' ·')}", [l for l in body.splitlines() if l.startswith("Kapitsa ")])

# a stand-in gh: records its calls, answers like GitHub
gh_dir = tempfile.mkdtemp(prefix="kapitsa-fake-gh-")
gh_log = os.path.join(gh_dir, "calls.jsonl")
with open(os.path.join(gh_dir, "gh"), "w") as fh:
    fh.write(f"""#!{sys.executable}
import json, sys
a = sys.argv[1:]
rec = {{"args": a}}
if "--input" in a:
    rec["input"] = json.load(open(a[a.index("--input") + 1]))
open({gh_log!r}, "a").write(json.dumps(rec) + "\\n")
path = next((x for x in a if x.startswith("repos/") or x == "user"), "")
if path == "user":
    print("tester" if "--jq" in a else json.dumps({{"login": "tester"}}))
elif path.endswith("/forks"):
    print(json.dumps({{"full_name": "tester/kapitsa"}}))
elif path == "repos/nace-ai/kapitsa":
    print(json.dumps({{"default_branch": "main"}}))
elif "/git/ref/heads/" in path:
    print(json.dumps({{"object": {{"sha": "0123456789abcdef0123456789abcdef01234567"}}}}))
elif path.endswith("/git/refs"):
    print(json.dumps({{"ref": "refs/heads/x"}}))
elif "/contents/" in path:
    print(json.dumps({{"content": {{"path": path}}}}))
elif path.endswith("/pulls"):
    print(json.dumps({{"html_url": "https://github.com/nace-ai/kapitsa/pull/4242"}}))
else:
    sys.exit(1)
""")
os.chmod(os.path.join(gh_dir, "gh"), 0o755)
# no model can be had: an empty Kapitsa home, a HOME without the Hugging Face cache or the app's models, no network to
# Hugging Face; and a temporary GPU lock (never the shared /tmp/kapitsa-gpu.lock, which another session's benchmark may hold
# for hours), so that even a run that got further could not load a model outside a lock
home = tempfile.mkdtemp(prefix="kapitsa-home-")
env = dict(os.environ, PATH=gh_dir + ":/usr/bin:/bin", KAPITSA_HOME=home, HOME=os.path.join(home, "user"),
           HF_ENDPOINT="http://127.0.0.1:9", HF_HUB_CACHE=os.path.join(home, "hf"), NO_COLOR="1",
           BENCH_GPU_LOCK=os.path.join(home, "gpu.lock"))
os.makedirs(env["HOME"])
env.pop("NACE_GPU_LOCK_HELD", None)
env.pop("GH_TOKEN", None)
env.pop("GITHUB_TOKEN", None)


def calls():
    return [json.loads(l) for l in open(gh_log)] if os.path.exists(gh_log) else []


r = run([KAPITSA, "bench", "submit", os.path.join(tmp, "full.json"), "--dry-run"], env=env)
check(r.returncode == 0 and "gh api -X POST repos/nace-ai/kapitsa/forks" in r.stdout and "issues/new" not in r.stdout,
      "submit --dry-run with gh: prints the gh commands and no issue form", (r.stdout + r.stderr)[-400:])
check([c["args"][:4] for c in calls()] == [["api", "--hostname", "github.com", "user"]], "the dry run only asked gh who is logged in",
      json.dumps(calls()))
open(gh_log, "w").close()
r = run([KAPITSA, "bench", "--dry-run"], env=env)
check(r.returncode == 2, "--dry-run without --submit is a usage error")
nogh = dict(env, PATH="/usr/bin:/bin")
r = run([KAPITSA, "bench", "submit", os.path.join(tmp, "full.json"), "--dry-run"], env=nogh)
check(r.returncode == 0 and "gh is not installed" in r.stdout and "gh api -X POST repos/nace-ai/kapitsa/pulls" in r.stdout
      and "issues/new" not in r.stdout, "submit --dry-run without gh: says so and shows the pull request, no issue form", r.stdout[-300:])
r = run([KAPITSA, "bench", "submit", os.path.join(tmp, "full.json")], env=nogh, stdin=subprocess.DEVNULL, start_new_session=True)
check(r.returncode == 1 and "gh is not installed" in r.stderr and "pull request" in r.stderr and "issue" not in r.stderr.lower()
      and "browser" not in r.stderr.lower(), "submit without gh: explains how to get gh, offers no other path", r.stderr[-300:])
r = run([KAPITSA, "bench", "submit", os.path.join(tmp, "full.json")], env=env, stdin=subprocess.DEVNULL, start_new_session=True)
check(r.returncode == 1 and "terminal" in r.stderr, "without a terminal nothing is submitted", r.stderr[-200:])
check(not [c for c in calls() if c["args"][:2] != ["api", "--hostname"]], "and gh was asked for nothing else")


def with_terminal(args, answers, timeout=60, environ=None):
    """Runs args on a pseudo-terminal, typing each answer when a [Y/n] question appears; returns (code, output)."""
    pid, fd = pty.fork()
    if pid == 0:
        os.execve(args[0], args, environ or env)
    out, left = b"", list(answers)
    t0 = time.time()
    while time.time() - t0 < timeout:
        rl, _, _ = select.select([fd], [], [], 0.2)
        if rl:
            try:
                b = os.read(fd, 4096)
            except OSError:
                break
            if not b:
                break
            out += b
            if out.count(b"[Y/n]") > len(answers) - len(left) and left:
                os.write(fd, (left.pop(0) + "\n").encode())
    _, st = os.waitpid(pid, 0)
    return os.waitstatus_to_exitcode(st), out.decode("utf-8", "replace")


open(gh_log, "w").close()
code, text = with_terminal([KAPITSA, "bench", "submit", os.path.join(tmp, "full.json")], ["n"])
check(code == 0 and f"Not sent. kapitsa bench submit {os.path.join(tmp, 'full.json')} sends it later" in " ".join(text.split()),
      "a no sends nothing and names the saved file", text[-300:])
check(all(c["args"][:2] == ["api", "--hostname"] for c in calls()), "nothing but the login was asked of gh", json.dumps(calls())[:300])
check(os.path.exists(os.path.join(tmp, "full.json")), "the result stays where it was saved")
busy = json.loads(results["full"])
busy["conditions"].update(gpu_other_mean_pct=12.4, gpu_other_max_pct=40.2, gpu_users=["Google Chrome", "Slack"],
                          contention=["decode", "prefill_4000"])
busy["flags"] = busy["flags"] + ["CONTENTION: sustained foreign GPU load > 5% in ['decode', 'prefill_4000'] (mean 12.4%, top "
                                 "['Google Chrome', 'Slack'])"]
with open(os.path.join(tmp, "busy.json"), "w") as fh:
    json.dump(busy, fh, indent=2)
tenv = dict(env, TERM="xterm-256color", COLUMNS="100")
tenv.pop("NO_COLOR", None)
code, text = with_terminal([KAPITSA, "bench", "submit", os.path.join(tmp, "busy.json")], ["n"], environ=tenv)
plain = " ".join(re.sub(r"\x1b\[[0-9;?]*[A-Za-z]", "", text).replace("│", " ").split())
check(code == 0 and "Writing" in plain and "Google Chrome and Slack used the GPU: 12% on average, up to 40%. Close them for a clean run."
      in plain and "CONTENTION" not in plain and plain.count("[Y/n]") == 1,
      "submitting a saved result shows its card first, with who used the GPU in words", plain[-500:])
code, text = with_terminal([KAPITSA, "bench", "submit", os.path.join(tmp, "flint-older.json")], ["n"], environ=tenv)
plain = " ".join(re.sub(r"\x1b\[[0-9;?]*[A-Za-z]", "", text).replace("│", " ").split())
check(code == 0 and "T = 1.0" in plain and "T = 0.6" not in plain, "a saved Flint result's card on screen: T = 1.0", plain[-500:])
open(gh_log, "w").close()
code, text = with_terminal([KAPITSA, "bench", "submit", os.path.join(tmp, "full.json")], [""])
got = calls()
check(code == 0 and "pull/4242" in text and text.count("[Y/n]") == 1, "one question, and Enter opens the pull request",
      text[-300:])
paths = [next((x for x in c["args"] if x.startswith("repos/") or x == "user"), "") for c in got]
check(paths == ["user", "repos/nace-ai/kapitsa/forks", "repos/nace-ai/kapitsa", "repos/nace-ai/kapitsa/git/ref/heads/main",
                "repos/tester/kapitsa/git/refs", f"repos/tester/kapitsa/contents/{plan['path']}", "repos/nace-ai/kapitsa/pulls"],
      "the calls: login, fork, base, its head, the branch, the file, the pull request", json.dumps(paths))
put = next(c for c in got if "/contents/" in " ".join(c["args"]))
import base64  # noqa: E402
check(base64.b64decode(put["input"]["content"]).decode() == results["full"], "the file sent is the saved file, byte for byte")
pr = next(c for c in got if c["args"][-3:-1] == ["repos/nace-ai/kapitsa/pulls", "--input"] or "pulls" in " ".join(c["args"]))
check(pr["input"]["head"] == f"tester:{plan['branch']}" and pr["input"]["base"] == "main" and pr["input"]["title"] == plan["title"]
      and "| Writing, T = 0.6 |" in pr["input"]["body"], "the pull request: head, base, title and the summary table")

# ---------------------------------------------------------------- 6. no model: fails before loading anything
r = run([KAPITSA, "bench", "--model", "4b", "--yes"], env=nogh, timeout=120)
check(r.returncode != 0 and not glob.glob(os.path.join(home, "logs", "bench-*.log")),
      "a model that can't be downloaded stops the run before any server starts", (r.stdout + r.stderr)[-300:])
r = run([KAPITSA, "bench", "--model", os.path.join(home, "nothing-here")], env=nogh)
check(r.returncode == 2, "a folder that is not a model is refused", (r.stdout + r.stderr)[-200:])
r = run([KAPITSA, "bench", "--help"], env=nogh)
check(r.returncode == 0 and "kapitsa bench [--model MODEL]" in r.stdout, "--help")

# ---------------------------------------------------------------- 7. the GPU lock (a test file, immutable like this Mac's)
if not shutil.which("lockf"):  # lockf(1) came with macOS 15
    print("SKIP the GPU lock against lockf: this Mac has no lockf (macOS 14)", flush=True)
else:
    lockfile = os.path.join(tmp, "gpu.lock")
    open(lockfile, "w").close()
    subprocess.run(["chflags", "uchg", lockfile], check=True)
    lenv = dict(os.environ, BENCH_GPU_LOCK=lockfile)
    holder = subprocess.Popen(["lockf", "-k", lockfile, "sleep", "2"])
    time.sleep(0.5)
    r = run([BENCH_TEST, "lock"], env=lenv)
    info = json.loads(r.stdout or "{}")
    holder.wait()
    check(info.get("ok") and info.get("waited") and info.get("wait_s", 0) >= 1.0 and "lockf" in info.get("holders", ""),
          "waits for lockf's holder of an immutable lock file, and names it", r.stdout)
    p = subprocess.Popen([BENCH_TEST, "lock", "2"], env=lenv, stdout=subprocess.PIPE, text=True)
    first = p.stdout.readline()
    r2 = run(["lockf", "-k", "-t", "0", lockfile, "true"])
    p.wait()
    r3 = run(["lockf", "-k", "-t", "0", lockfile, "true"])
    check(json.loads(first).get("ok") and r2.returncode != 0 and r3.returncode == 0,
          "while it holds the lock lockf can't take it; released after", f"{first} {r2.returncode} {r3.returncode}")
    subprocess.run(["chflags", "nouchg", lockfile])

# ---------------------------------------------------------------- 7b. a folder's precision
# config.json's top-level quantization is a default that per-module entries override: the Q2_0 Flash-Next pack keeps 91%
# of its weight bytes in Q2_0 2-bit experts under a "bits": 4 default, and reading the default alone called it 4-bit.
r = run([BENCH_TEST, "precision"])
check(r.returncode == 0 and r.stdout.count("ok  ") == 4 and "FAIL" not in r.stdout,
      "folder_precision counts weight bytes: one format, a dominant override, no quantization, no weights", r.stdout)

# ---------------------------------------------------------------- 7c. a caller that says it holds the lock
# AGENTS.md's rule: NI_LOCK_HELD or NACE_GPU_LOCK_HELD, unset or "0" meaning no. Getting this wrong deadlocks: flock() is
# per open file description, so a tool wrapped in `lockf ... <tool>` blocks on the lock it was told it already holds.
henv = {k: v for k, v in os.environ.items() if k not in ("NI_LOCK_HELD", "NACE_GPU_LOCK_HELD")}
r = run([BENCH_TEST, "lock-held"], env=henv)
check(r.returncode == 0 and r.stdout.count("ok  ") == 8 and "FAIL" not in r.stdout,
      "held_by_caller under each spelling of NI_LOCK_HELD / NACE_GPU_LOCK_HELD", r.stdout)

# ---------------------------------------------------------------- 8. the whole command, against the scripted server
# KAPITSA_BENCH_SERVER: kapitsa bench measures the scripted server instead of starting one (no download, lock or quiet
# wait); everything else is the real command: the protocol, the monitor, the result, the screens. Its result is invalid.
xhome = tempfile.mkdtemp(prefix="kapitsa-bench-e2e-")
xenv = dict(env, KAPITSA_BENCH_SERVER=str(port), KAPITSA_HOME=xhome, HOME=os.path.join(xhome, "user"))
os.makedirs(xenv["HOME"])
Script.log, Script.prompt = [], {}
r = run([KAPITSA, "bench", "--model", "4b", "--quick"], env=xenv, timeout=300)
saved = glob.glob(os.path.join(xhome, "bench", "kapitsa-bench-*-qwen3.5-4b-4bit-quick.json"))
check(r.returncode == 1 and len(saved) == 1, "plain: a quick run against the scripted server completes and is saved", (r.stdout + r.stderr)[-500:])
check(len(Script.log) == 18, "the quick protocol's 18 requests (warm-up 2, writing 3 + 3, the 4K prompt and 3 follow-ups, tools 6)",
      str(len(Script.log)))
res = json.load(open(saved[0])) if saved else {}
check(res.get("invalid") == ["server: a server kapitsa bench did not start (KAPITSA_BENCH_SERVER), so its settings are unknown"],
      "its result is invalid (an external server), so it can't be submitted", str(res.get("invalid")))
# the scripted server listens in this process: bench finds it as the server's process, so its GPU work is bench's own
check(f"(KAPITSA_BENCH_SERVER, pid {os.getpid()})" in r.stderr and
      not any("no process found" in f for f in res.get("flags", [])),
      "the external server's process is found (this test's), and no flag says it was not", (r.stderr[-400:], res.get("flags")))
check(res.get("mode") == "quick" and res.get("model", {}).get("name") == "qwen3.5-4b" and res["model"]["variant"] == "4bit" and
      res["model"]["precision"] == "4-bit", "the model and the mode", str(res.get("model")))
check(res["protocol"]["sizes"] == [4000] and res["protocol"]["decode_runs"] == 3 and len(res["results"]["decode"]["runs_tps"]) == 3,
      "the quick protocol: 3 + 3 runs, the 4K prompt")
check(res["results"]["prefill"][0]["prompt_tokens"] == 4133 and len(res["results"]["prefill"][0]["followup_s"]) == 3 and
      res["results"]["tool_calls"] == "pass", "the prompt, the follow-ups and the tool check as the server answered")
ft = res["results"]["prefill"][0]
check(ft.get("followup_suffix_tps", 0) > 0 and ft["followup_suffix_tps"] != ft["tps"],
      "the follow-ups' prefill tok/s counts the uncached suffix only (additive field)", str(ft))
dec = res["results"]["decode"]
check(res["model"].get("drafter_kind") == "unknown" and res["model"]["drafter"] is None,
      "an external server's drafter is unknown, none recorded", str(res["model"]))
check(0 < dec.get("median_accepted_draft_share", 0) < 1 and 0 < dec.get("median_accepted_draft_tps", 0) < dec["median_tps"] and
      "median_accepted_draft_tps" in res["results"]["decode_greedy"],
      "writing runs record accepted drafts from the server's cycle counts (additive fields)", str(dec))
check(re.search(r"decode T=0\.6: median [0-9.]+ tok/s over 3/3 valid, accepted drafts [0-9.]+ tok/s \(\d+\.\d% of tokens\)",
                r.stderr), "the progress shows the accepted drafts per second", r.stderr[-800:])
hw = run(["sysctl", "-n", "hw.model"]).stdout.strip()
check(res["mac"]["identifier"] == hw and res["mac"]["memory_gb"] > 0 and res["mac"]["chip"].startswith("Apple"), "this Mac")
try:
    import jsonschema
    errs = list(jsonschema.Draft202012Validator(schema).iter_errors(res))
    check(not errs, "the run's result validates against schema.json", "; ".join(e.message for e in errs[:3]))
except ImportError:
    pass
check("| Writing, T = 0.6 |" in r.stdout and "decode T=0.6: median" in r.stderr and "Saved " in r.stderr,
      "plain: the summary table on stdout, the progress on stderr")
r = run([KAPITSA, "bench", "--model", "4b", "--quick", "--submit", "--dry-run"], env=xenv, timeout=300)
check(r.returncode == 1 and "invalid measurements" in r.stderr, "--submit refuses an invalid result", r.stderr[-300:])
r = run([KAPITSA, "bench", "--model", "4b", "--quick", "--json"], env=xenv, timeout=300)
try:
    js = json.loads(r.stdout)
except Exception:
    js = {}
check(js.get("kind") == "kapitsa-bench" and "decode T=0.6" in r.stderr, "--json: the result on stdout, the progress on stderr")
code, text = with_terminal([KAPITSA, "bench", "--model", "4b", "--quick"], [], timeout=300,
                           environ=dict(xenv, TERM="xterm-256color", COLUMNS="100"))
plain = __import__("re").sub(r"\x1b\[[0-9;?]*[A-Za-z]", "", text)
check(code == 1 and "Writing, T = 0.6" in plain and "Reading 4K" in plain and "Follow-up at 4K" in plain and "Tool calls" in plain
      and "╭" in plain and "Saved" in plain, "a terminal: the phases and the summary card", plain[-600:])
# Flint from a folder of its own (config.json's model_type, a name outside the catalog): its writing runs at 1.0, its model
# card's, and the progress, the summary and the saved result say so
flint_dir = os.path.join(xhome, "my-flint")
os.makedirs(flint_dir)
with open(os.path.join(flint_dir, "config.json"), "w") as fh:
    json.dump({"model_type": "flint"}, fh)
r = run([KAPITSA, "bench", "--model", flint_dir, "--quick"], env=xenv, timeout=300)
saved = glob.glob(os.path.join(xhome, "bench", "kapitsa-bench-*-my-flint-quick.json"))
res = json.load(open(saved[0])) if saved else {}
check(res.get("protocol", {}).get("temperature") == 1.0 and "decode T=1.0: median" in r.stderr and "T=0.6" not in r.stderr
      and "| Writing, T = 1.0 |" in r.stdout, "Flint from a folder: its writing at T = 1.0, shown and recorded",
      (r.stdout + r.stderr)[-500:])
# Custom contexts exercise the real command against a server with deterministic token counting.
Script.custom_context = 65536
Script.log, Script.prompt = [], {}
custom_file = os.path.join(xhome, "custom-64k.json")
r = run([KAPITSA, "bench", "--model", "4b", "--ctx", "64k", "--quick", "--json", "--out", custom_file], env=xenv)
custom = json.load(open(custom_file)) if os.path.exists(custom_file) else {}
check(custom.get("mode") == "context-quick", "--ctx selects a labelled custom-context run", r.stderr[-500:])
checkpoint_file = custom_file.removesuffix(".json") + ".standard.json"
checkpoint = json.load(open(checkpoint_file)) if os.path.exists(checkpoint_file) else {}
check(checkpoint.get("mode") == "quick" and "context" not in checkpoint and
      checkpoint.get("results") == custom.get("results") and "context_window" not in checkpoint.get("protocol", {}),
      "standard checkpoint is a standalone result saved before the context stage")
check(not glob.glob(custom_file + ".tmp-*") and not glob.glob(checkpoint_file + ".tmp-*"),
      "atomic result writes leave no temporary files")
pr = custom.get("protocol", {})
cx = custom.get("context", {})
check(pr.get("context_window") == 65536 and pr.get("sizes") == [4000] and cx.get("reply_reserve_tokens") == 2048,
      "64k appends a separate context stage and retains the standard protocol", str(pr))
check(63000 <= cx.get("prefill_prompt_tokens", 0) <= 63488 and 63000 <= cx.get("decode_prompt_tokens", 0) <= 63488,
      "reading AND writing prompts fill the selected context", str(cx)[:500])
writing = [x['body'] for x in Script.log if x['path'] == '/v1/chat/completions' and
           x['body'].get('max_tokens') == 512 and not x['body'].get('tools')]
check(len(writing) == 12 and all(len(x['messages'][0]['content']) < 1000 for x in writing[:6]) and
      all(len(x['messages'][0]['content']) > 200000 for x in writing[6:]),
      "standard decode runs first, followed by six long-context decode requests")
check(all(x['body'].get('chat_template_kwargs', {}).get('enable_thinking') is False
          for x in Script.log if x['path'] == '/v1/messages/count_tokens'),
      'context fitting uses the same thinking-off template options as measured requests')
count_index = next(i for i, x in enumerate(Script.log) if x['path'] == '/v1/messages/count_tokens')
check(any(x['body'].get('tools') for x in Script.log[:count_index]) and
      custom.get("results", {}).get("prefill", [{}])[0].get("size") == 4000,
      "standard reading and tool tests finish before context preparation")
check(len(cx.get('decode', [])) == 3 and all(63000 <= d['prompt_tokens'] <= 63488 for d in cx['decode']),
      'actual per-run context writing prompt counts are saved separately')
check(len(cx.get('reading_samples', [])) == 3 and
      all(len(p['cached']['samples']) == 1 for p in cx['reading_samples']),
      'three independent cold/cached pairs')
check(all(d['chunks'] == 436 and d['diagnostics']['cycles'] == 128 and
          abs(d['diagnostics']['tokens_per_cycle'] - 511 / 128) < 1e-9 and
          d['diagnostics']['accepted_draft_tokens'] == 383 for d in cx['decode']),
      'telemetry is excluded from content event counts and reports per-request cycle yield')
check(len(cx.get('diagnostics', {}).get('decode', {}).get('tokens_per_cycle', {}).get('samples', [])) == 3,
      'context speculative diagnostics summarize three measured writing runs')
check(all(p['ttft_s'] >= 0.3 for p in cx['reading_samples']), 'TTFT starts at content after early progress events, not at telemetry arrival')
check(len(cx.get('ttft_speedup', {}).get('samples', [])) == 3 and
      all(abs(x - p['ttft_s'] / p['cached']['samples'][0]['ttft_s']) < 1e-6
          for x, p in zip(cx['ttft_speedup']['samples'], cx['reading_samples'])),
      'TTFT speedup uses each matched cold/cached pair')
check(len(cx.get('uncached_ttft_s', {}).get('samples', [])) == 3 and
      len(cx.get('cached_ttft_s', {}).get('samples', [])) == 3,
      'cold and cached TTFT each have three samples, median and range')
check(all(c['new_input_tokens'] == c['prompt_tokens'] - c['cached_tokens'] and
          abs(c['new_input_effective_tps'] - c['new_input_tokens'] / c['ttft_s']) < 1e-6 and
          abs(c['cache_reuse_pct'] - 100 * c['cached_tokens'] / c['prompt_tokens']) < 1e-6
          for p in cx.get('reading_samples', []) for c in p['cached']['samples']),
      'cached throughput excludes reused tokens and cache percentage uses actual usage')
check(not cx.get('invalid', ['missing context']) and custom['results']['decode']['median_tps'] > 0,
      'context validity and standard measurements are preserved independently', str(cx.get('invalid')))
try:
    import jsonschema
    errors = list(jsonschema.Draft202012Validator(schema).iter_errors(custom))
    check(not errors, "custom-context JSON validates", '; '.join(e.message for e in errors[:3]))
except ImportError:
    pass
r = run([KAPITSA, "bench", "submit", custom_file, "--dry-run"], env=xenv)
check(r.returncode != 0 and "Custom-context" in r.stderr, "saved custom runs cannot be submitted as standard benchmarks")
for value in ['0', '-1', 'max', '2k', 'abc', '9999999999999k']:
    r = run([KAPITSA, 'bench', '--ctx', value, '--model', '4b'], env=xenv)
    check(r.returncode != 0 and not r.stdout, f'--ctx rejects {value!r} before starting a benchmark')
r = run([KAPITSA, 'bench', '--ctx', '64k', '--submit'], env=xenv)
check(r.returncode != 0 and 'custom-context' in r.stderr, '--ctx --submit rejected before model loading')
Script.custom_context = 32768
Script.in_context = False
failed_file = os.path.join(xhome, 'context-failed.json')
r = run([KAPITSA, 'bench', '--ctx', '64k', '--model', '4b', '--quick', '--out', failed_file], env=xenv)
check(r.returncode != 0 and 'does not fit' in r.stderr, 'custom run refuses a server with a smaller context')
failed = json.load(open(failed_file)) if os.path.exists(failed_file) else {}
check(failed.get('results', {}).get('tool_calls') == 'pass' and
      failed.get('results', {}).get('decode', {}).get('median_tps', 0) > 0 and
      failed.get('context', {}).get('invalid'), 'failed context stage retains completed standard results')
# Unknown cache usage must not masquerade as measured new-input throughput; impossible counts invalidate it.
Script.custom_context = 65536
for mode in ["missing", "inconsistent"]:
    Script.in_context = False
    Script.cache_override = mode
    cache_file = os.path.join(xhome, "cache-" + mode + ".json")
    r = run([KAPITSA, "bench", "--model", "4b", "--ctx", "64k", "--quick", "--out", cache_file], env=xenv)
    cr = json.load(open(cache_file))['context']
    check(cr['new_input_effective_tps'] is None and cr['cache_reuse_pct'] is None,
          mode + " cache counts never produce a derived throughput or reuse summary")
    if mode == "inconsistent":
        check(cr['invalid'] and cr['cached_ttft_s'] is None and cr['cached_tokens'] is None,
              'impossible cache counts are rejected and excluded from summaries')
    else:
        check(cr['flags'] and not cr['invalid'], 'missing cache usage is explicitly flagged while TTFT stays usable')
Script.cache_override = None
Script.in_context = False
flint_dir = os.path.join(xhome, 'flint-fixture')
os.mkdir(flint_dir)
with open(os.path.join(flint_dir, 'config.json'), 'w') as fh:
    json.dump({'model_type': 'flint', 'max_position_embeddings': 65536}, fh)
flint_file = os.path.join(xhome, 'flint-context.json')
r = run([KAPITSA, 'bench', '--model', flint_dir, '--ctx', '64k', '--quick', '--out', flint_file], env=xenv)
fctx = json.load(open(flint_file))['context'] if os.path.exists(flint_file) else {}
check(fctx.get('reply_reserve_tokens') == 3072 and fctx.get('temperature') == 1.0 and
      62100 <= fctx.get('prefill_prompt_tokens', 0) <= 62464,
      'reasoning-only models keep their benchmark temperature and extra reply headroom', r.stderr[-300:])
Script.in_context = False
interrupt_file = os.path.join(xhome, 'interrupted.json')
p = subprocess.Popen([KAPITSA, 'bench', '--model', '4b', '--ctx', '64k', '--quick', '--out', interrupt_file],
                     env=xenv, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
Script.interrupt_pid = p.pid
stdout, stderr = p.communicate(timeout=120)
Script.interrupt_pid = 0
saved_standard = interrupt_file.removesuffix('.json') + '.standard.json'
check(p.returncode == 130 and os.path.exists(saved_standard) and not os.path.exists(interrupt_file) and
      'standard results are saved' in stderr,
      'interrupting the context stage retains the standard checkpoint and reports its location', stderr[-500:])
Script.custom_context = 0
Script.in_context = False
# A prefill chunk override is independent of the default benchmark workload.
check(js.get("mode") == "quick" and "prefill_chunk" not in js.get("protocol", {}),
      "omitting prefill chunk keeps the automatic default report")
for chunk, json_output, quick in ((1024, False, True), (4096, True, True), (2048, True, False)):
    independent_file = os.path.join(xhome, f"chunk-{chunk}.json")
    args = [KAPITSA, "bench", "--model", "4b", "--prefill-chunk", str(chunk), "--out", independent_file]
    if quick:
        args.append("--quick")
    if json_output:
        args.append("--json")
    independent_run = run(args, env=xenv)
    independent = json.load(open(independent_file))
    check(independent.get("mode") == ("prefill-quick" if quick else "prefill") and independent["protocol"].get("prefill_chunk") == chunk,
          f"standalone chunk {chunk}: requested chunk and full/quick mode")
    if json_output:
        check(json.loads(independent_run.stdout) == independent, "standalone chunk: --json matches saved report")
    else:
        check("| Prefill chunk (requested) | 1,024 tokens |" in independent_run.stdout,
              "standalone chunk: Markdown displays requested size")
    try:
        import jsonschema
        jsonschema.validate(independent, schema)
        check(True, f"standalone chunk {chunk}: schema validates")
    except ImportError:
        pass
    submitted = run([KAPITSA, "bench", "submit", independent_file, "--dry-run"], env=xenv)
    check(submitted.returncode != 0 and "Custom prefill chunks" in submitted.stderr,
          f"standalone chunk {chunk}: saved custom report refused for standard submission")
missing = run([KAPITSA, "bench", "--prefill-chunk"], env=xenv)
check(missing.returncode != 0 and "needs a value" in missing.stderr, "prefill chunk requires a value")

for value in ("0", "-1", "abc", "4096x", "99999999999999999"):
    bad = run([KAPITSA, "bench", "--prefill-chunk", value], env=xenv)
    check(bad.returncode != 0 and "prefill-chunk" in bad.stderr,
          f"invalid prefill chunk {value!r} rejected before loading")
bad = run([KAPITSA, "bench", "--prefill-chunk", "4096", "--submit"], env=xenv)
check(bad.returncode != 0 and "standard community" in bad.stderr, "custom chunk submission rejected before loading")

# --dflash carries the drafter to the server bench starts: that server takes no NI_ variables (#1201's A/B of the
# drafter read the default in both arms). Help documents that `none` also passes --spec 0 for MTP/prompt-lookup models.
help_out = run([KAPITSA, "bench", "--help"], env=xenv)
check(help_out.returncode == 0 and "--spec 0" in help_out.stdout,
      "bench --help documents --spec 0 for --dflash none", help_out.stdout[-300:])
# A name that is neither auto, none nor a folder is refused before loading:
# --model names the model, so the refusal that comes back is the flag's, not "no model on this offline Mac".
missing = run([KAPITSA, "bench", "--dflash"], env=xenv)
check(missing.returncode != 0 and "needs a value" in missing.stderr, "dflash requires a value")
for value in ("of", "0", "off", os.path.join(xhome, "no-such-drafter"), flint_file):
    bad = run([KAPITSA, "bench", "--model", "4b", "--quick", "--dflash", value], env=xenv)
    check(bad.returncode != 0 and "--dflash takes auto, none or a drafter folder" in bad.stderr,
          f"--dflash {value!r} refused before loading", bad.stderr[-200:])
# a run that picked its own drafter is not the published protocol, so it cannot go to the community results
for value in ("none", "auto"):
    bad = run([KAPITSA, "bench", "--model", "4b", "--quick", "--dflash", value, "--submit"], env=xenv)
    check(bad.returncode != 0 and "cannot be submitted" in bad.stderr,
          f"--dflash {value} refused with --submit", bad.stderr[-200:])
# a `~` in the drafter folder is expanded once, where the flag is parsed: `kapitsa serve` does not expand a `~` in
# --dflash, so a path left unexpanded here would pass this folder check and then fail to load in the server it starts
tilde_dir = os.path.join(xhome, "user", "drafters", "ornith")
os.makedirs(tilde_dir, exist_ok=True)
bad = run([KAPITSA, "bench", "--model", "4b", "--quick", "--dflash", "~/drafters/ornith"], env=xenv)
check("drafter folder" not in bad.stderr,
      "a ~ drafter folder is found, not refused as missing", bad.stderr[-200:])
bad = run([KAPITSA, "bench", "--model", "4b", "--quick", "--dflash", "~/drafters/no-such"], env=xenv)
check(bad.returncode != 0 and "--dflash takes auto, none or a drafter folder" in bad.stderr,
      "a ~ drafter folder that does not exist is still refused", bad.stderr[-200:])
# and --dflash configures only the server bench starts: against a KAPITSA_BENCH_SERVER one it would be dropped
ext = dict(xenv, KAPITSA_BENCH_SERVER="9")
bad = run([KAPITSA, "bench", "--model", "4b", "--quick", "--dflash", "none"], env=ext)
check(bad.returncode != 0 and "KAPITSA_BENCH_SERVER" in bad.stderr,
      "--dflash refused against a server it did not start", bad.stderr[-200:])
# Clover has no plain decoding path (without a drafter it runs self-speculative decoding), so --dflash none is refused
# before downloading or starting a server — both by catalog name and for a local clover_moe folder.
bad = run([KAPITSA, "bench", "--model", "clover", "--quick", "--dflash", "none"], env=xenv)
check(bad.returncode == 2 and "not supported for Clover" in bad.stderr and "self-speculative" in bad.stderr,
      "--dflash none refused for catalog Clover before loading", bad.stderr[-200:])
clover_dir = os.path.join(xhome, "clover-local")
os.makedirs(clover_dir, exist_ok=True)
with open(os.path.join(clover_dir, "config.json"), "w") as fh:
    json.dump({"model_type": "clover_moe"}, fh)
bad = run([KAPITSA, "bench", "--model", clover_dir, "--quick", "--dflash", "none"], env=xenv)
check(bad.returncode == 2 and "not supported for Clover" in bad.stderr,
      "--dflash none refused for local clover_moe folder before loading", bad.stderr[-200:])
bad = run([KAPITSA, "bench", "--model", clover_dir, "--quick", "--dflash", "auto"], env=ext)
check(bad.returncode != 0 and "KAPITSA_BENCH_SERVER" in bad.stderr and "not supported for Clover" not in bad.stderr,
      "--dflash auto is not refused by the Clover --dflash none guard", bad.stderr[-200:])


shutil.rmtree(xhome, ignore_errors=True)

shutil.rmtree(tmp, ignore_errors=True)
shutil.rmtree(gh_dir, ignore_errors=True)
shutil.rmtree(home, ignore_errors=True)
srv.shutdown()
print(f"\n{'FAIL' if FAILS else 'ok'}: {len(FAILS)} failed" + (f": {FAILS}" if FAILS else ""))
sys.exit(1 if FAILS else 0)
