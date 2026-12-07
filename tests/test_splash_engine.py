#!/usr/bin/env python3
"""`kapitsa serve --engine splash` against tests/fake_splash.py (a protocol-v11 stand-in for the Splash binary), CPU only:
no model, no GPU. It needs Splash's resolved model folder for its tokenizer and chat template (default: the one under
~/Library/Application Support/Splash/models/.resolved, or give SPLASH_MODEL_DIR); without one it uses the small stand-in
folder tests/fixtures/splash_model, so it needs no model (the CI PR, #743, adds it to ci.yml).
usage: test_splash_engine.py build/kapitsa"""
import glob, json, os, re, shutil, socket, subprocess, sys, tempfile, threading, time, urllib.error, urllib.request
from pathlib import Path

CLI = os.path.abspath(sys.argv[1] if len(sys.argv) > 1 else "build/kapitsa")  # absolute: some cases run it from another folder
HERE = os.path.dirname(os.path.abspath(__file__))
FAKE = os.path.join(HERE, "fake_splash.py")
dirs = [os.environ["SPLASH_MODEL_DIR"]] if os.environ.get("SPLASH_MODEL_DIR") else sorted(
    glob.glob(os.path.expanduser("~/Library/Application Support/Splash/models/.resolved/*/tokenizer/tokenizer.json")))
failures = 0
def check(c, what):
    global failures
    if not c:
        failures += 1
        print("FAIL:", what)

def free_port():
    s = socket.socket(); s.bind(("127.0.0.1", 0)); p = s.getsockname()[1]; s.close(); return p

# no model needed: what the flags refuse and what discovery says
# the flags of the native path do not apply: refused at once, not overwritten or passed on
for extra in (["--model", "x"], ["--allow-switch"], ["--split", "127.0.0.1:1"]):
    r = subprocess.run([CLI, "serve", "--engine", "splash", "--splash-binary", FAKE, "--splash-model", tempfile.gettempdir(), *extra,
                        "--private", "--port", str(free_port())], capture_output=True, text=True, timeout=60)
    check(r.returncode != 0 and "do not apply" in r.stderr + r.stdout, "native flag %s refused: %d %r" % (extra, r.returncode, (r.stderr + r.stdout)[-300:]))

# no flags: the binary and the model are looked for where Splash installs them, and what is missing is named
with tempfile.TemporaryDirectory() as home:
    env = {k: v for k, v in os.environ.items() if k != "SPLASH_HOME"}
    env.update(HOME=home, KAPITSA_HOME=home + "/kapitsa", PATH="/usr/bin:/bin")
    r = subprocess.run([CLI, "serve", "--engine", "splash", "--private", "--port", str(free_port())], capture_output=True, text=True, timeout=60, env=env)
    if not os.path.isfile("/Applications/Splash/engine/splash"):  # a system-wide install is looked at too, and HOME= does not hide it
        check(r.returncode != 0 and "no engine binary found" in r.stderr and "SPLASH_HOME" in r.stderr, "no binary: %r" % r.stderr[-300:])
    if not os.path.isfile("/Applications/Splash/engine/splash"):  # same reason: a system-wide install would be found after this one
        os.makedirs(home + "/Applications/Splash/engine")
        open(home + "/Applications/Splash/engine/splash", "w").close()
        r = subprocess.run([CLI, "serve", "--engine", "splash", "--private", "--port", str(free_port())], capture_output=True, text=True, timeout=60, env=env)
        check(r.returncode != 0 and "no engine binary found" in r.stderr, "a file that cannot be run is not the engine: %r" % r.stderr[-300:])
    os.makedirs(home + "/Applications/Splash/engine", exist_ok=True)
    open(home + "/Applications/Splash/engine/splash", "a").close()
    os.chmod(home + "/Applications/Splash/engine/splash", 0o755)
    r = subprocess.run([CLI, "serve", "--engine", "splash", "--private", "--port", str(free_port())], capture_output=True, text=True, timeout=60, env=env)
    check(r.returncode != 0 and "no model found" in r.stderr, "no model: %r" % r.stderr[-300:])


# no Splash installed (CI): the small stand-in folder of tests/fixtures/make_splash_model.py
MODEL = (dirs[0] if os.environ.get("SPLASH_MODEL_DIR") else os.path.dirname(os.path.dirname(dirs[0]))) if dirs else os.path.join(HERE, "fixtures/splash_model")
TOK = json.load(open(MODEL + "/tokenizer/tokenizer.json"))
VOCAB = TOK["model"]["vocab"]
ADDED = {a["content"]: a["id"] for a in TOK["added_tokens"]}
def tid(piece): return ADDED[piece] if piece in ADDED else VOCAB[piece]
THINK_OPEN, THINK_CLOSE, EOS = tid("<think>"), tid("</think>"), tid("<|im_end|>")
NL = tid("Ċ")
# "ok\n</think>\n\nHi there" then the end of turn
REPLY = [tid("ok"), NL, THINK_CLOSE, tid("ĊĊ"), tid("Hi"), tid("Ġthere"), EOS]
last_headers = {}
def post(base, body, timeout=30, path="/v1/chat/completions"):
    req = urllib.request.Request(base + path, json.dumps(body).encode(), {"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            last_headers.clear(); last_headers.update(r.headers)
            return r.status, json.loads(r.read())
    except urllib.error.HTTPError as e:
        last_headers.clear(); last_headers.update(e.headers)
        return e.code, json.loads(e.read() or b"{}")

class Server:
    def __init__(self, *fake_args, context=None, extra_serve=(), model=None, cwd=None, hold_replacement=False, kapitsa_home=None):
        self.tmp = tempfile.TemporaryDirectory()
        self.log = self.tmp.name + "/prompts.jsonl"
        self.pid_file = self.tmp.name + "/engine.pid"  # the engine child's pid (fake_splash.py --pid-file)
        self.replacement_ready_file = self.tmp.name + "/replacement-ready"
        self.port = free_port()
        self.base = "http://127.0.0.1:%d" % self.port
        cmd = [CLI, "serve", "--engine", "splash", "--splash-binary", FAKE, "--splash-model", model or MODEL, "--private",
               "--port", str(self.port), *extra_serve, "--splash-arg", "--prompt-log", "--splash-arg", self.log,
               "--splash-arg", "--pid-file", "--splash-arg", self.pid_file]
        for a in fake_args: cmd += ["--splash-arg", a]
        if hold_replacement:
            cmd += ["--splash-arg", "--replacement-ready-file", "--splash-arg", self.replacement_ready_file]
        env = dict(os.environ, HOME=self.tmp.name, KAPITSA_HOME=kapitsa_home or self.tmp.name + "/kapitsa")
        self.proc = subprocess.Popen(cmd, env=env, cwd=cwd, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
        for _ in range(100):
            if self.proc.poll() is not None: raise SystemExit("server exited: " + self.proc.stderr.read().decode()[-2000:])
            try:
                urllib.request.urlopen(self.base + "/v1/models", timeout=1).read(); return
            except Exception: time.sleep(0.1)
        raise SystemExit("server did not start")
    def prompts(self):
        return [json.loads(l) for l in open(self.log)] if os.path.exists(self.log) else []
    def close(self):
        self.proc.terminate()
        try: self.proc.wait(10)
        except subprocess.TimeoutExpired: self.proc.kill()
        self.tmp.cleanup()

MSG = [{"role": "user", "content": "hello"}]
ROUTES = [("/v1/chat/completions", {"messages": MSG, "max_tokens": 3}),
          ("/v1/messages", {"messages": MSG, "max_tokens": 3}),
          ("/v1/responses", {"input": "hello", "max_output_tokens": 3})]
s = Server("--reply", ",".join(map(str, REPLY)))
try:
    st, r = post(s.base, {"messages": MSG, "max_tokens": 50, "temperature": 0})
    check(st == 200, "chat 200: %s %s" % (st, r))
    m = r.get("choices", [{}])[0].get("message", {})
    check(m.get("content") == "Hi there", "content %r" % m.get("content"))
    check("ok" in (m.get("reasoning_content") or m.get("reasoning") or ""), "reasoning %r" % m)
    check(r["choices"][0]["finish_reason"] == "stop", "finish %r" % r["choices"][0]["finish_reason"])
    check(r["usage"]["completion_tokens"] == len(REPLY), "completion_tokens %r" % r["usage"])
    p = s.prompts()
    check(len(p) == 1 and p[0]["prompt"][-2:] == [THINK_OPEN, NL], "prompt ends with <think>\\n: %r" % (p[0]["prompt"][-4:] if p else p))
    check(p and p[0]["max"] == 50, "max_output_tokens %r" % (p and p[0]["max"]))
    # max_tokens ends the reply as length and cancels the engine's request
    st, r = post(s.base, {"messages": MSG, "max_tokens": 4, "temperature": 0})
    check(st == 200 and r["choices"][0]["finish_reason"] == "length", "length: %s %s" % (st, r))
    # a stop string ends it at the string
    st, r = post(s.base, {"messages": MSG, "max_tokens": 50, "stop": ["there"], "temperature": 0})
    check(st == 200 and r["choices"][0]["message"]["content"] == "Hi ", "stop string: %s %s" % (st, r))
    # streaming
    req = urllib.request.Request(s.base + "/v1/chat/completions", json.dumps({"messages": MSG, "max_tokens": 50, "stream": True}).encode(),
                                 {"Content-Type": "application/json"})
    body = urllib.request.urlopen(req, timeout=30).read().decode()
    check("Hi" in body and "[DONE]" in body, "stream: %r" % body[-300:])
    # refused up front
    st, r = post(s.base, {"messages": [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": "data:image/png;base64,iVBORw0KGgo="}}]}]})
    check(st == 400, "image refused with 400, got %s %s" % (st, r))
    st, r = post(s.base, {"messages": MSG, "response_format": {"type": "json_object"}, "ignore_eos": True})
    check(st == 400 and "ignore_eos" in json.dumps(r), "json mode with ignore_eos refused with 400: %s %s" % (st, r))
    check(not any(p.get("constraint") for p in s.prompts()), "no constrained request reached the engine")
    check(s.proc.poll() is None, "server still running")

    # sampling: an absent field is Splash's own default (1.0 / 0.95 / 20), a given one goes through, penalties and min_p
    # included, ignore_eos is the engine's flag; an out-of-range value is a 400 naming the field and queues nothing
    n0 = len(s.prompts())
    post(s.base, {"messages": MSG, "max_tokens": 3})
    post(s.base, {"messages": MSG, "max_tokens": 3, "temperature": 0.3, "top_p": 0.5, "top_k": 7, "presence_penalty": 0.5,
                  "frequency_penalty": -0.5, "repetition_penalty": 1.25, "min_p": 0.125, "ignore_eos": True})
    p = s.prompts()[n0:]
    check(len(p) == 2, "two sampling requests reached the engine: %r" % p)
    if len(p) == 2:
        d, g = p[0]["sampling"], p[1]["sampling"]
        check((d["temperature"], round(d["top_p"], 4), d["top_k"]) == (1.0, 0.95, 20) and p[0]["flags"] == 0, "defaults %r" % p[0])
        check((round(g["temperature"], 4), g["top_p"], g["top_k"], g["presence"], g["frequency"], g["repetition"], g["min_p"]) ==
              (0.3, 0.5, 7, 0.5, -0.5, 1.25, 0.125) and p[1]["flags"] == 1, "given sampling %r" % p[1])
    for field, value in [("temperature", 3), ("top_p", 0), ("presence_penalty", 5), ("frequency_penalty", -3),
                         ("repetition_penalty", 0), ("min_p", 2)]:
        st, r = post(s.base, {"messages": MSG, "max_tokens": 3, field: value})
        check(st == 400 and field in json.dumps(r), "%s=%s is a 400 naming it: %s %s" % (field, value, st, r))
    check(len(s.prompts()) == n0 + 2, "refused requests were not queued")

    # /v1/messages and /v1/responses: an absent field is Splash's default too, a given one goes through (#754)
    for path, body in [("/v1/messages", {"messages": MSG, "max_tokens": 3}), ("/v1/responses", {"input": "hello", "max_output_tokens": 3})]:
        n0 = len(s.prompts())
        st, r = post(s.base, body, path=path)
        check(st == 200, "%s 200: %s %s" % (path, st, r))
        st, r = post(s.base, dict(body, temperature=0.3, top_p=0.5, top_k=7), path=path)
        p = s.prompts()[n0:]
        check(len(p) == 2, "%s: two requests reached the engine: %r" % (path, p))
        if len(p) == 2:
            d, g = p[0]["sampling"], p[1]["sampling"]
            check((d["temperature"], round(d["top_p"], 4), d["top_k"]) == (1.0, 0.95, 20), "%s defaults %r" % (path, d))
            check((round(g["temperature"], 4), g["top_p"], g["top_k"]) == (0.3, 0.5, 7), "%s given sampling %r" % (path, g))

    # the seed as Splash's frontend.py takes it: absent or -1 random, any other integer its 64 bits, 0 included
    n0 = len(s.prompts())
    seeds = [None, -1, None, -1, 0, 7, 2**40 + 5, -2, 2**64 - 1]
    for v in seeds:
        post(s.base, dict({"messages": MSG, "max_tokens": 1}, **({} if v is None else {"seed": v})))
    got = [q["seed"] for q in s.prompts()[n0:]]
    check(len(got) == len(seeds), "seed requests reached the engine: %r" % got)
    if len(got) == len(seeds):
        check(got[4:] == [0, 7, 2**40 + 5, 2**64 - 2, 2**64 - 1], "given seeds are their 64 bits: %r" % got[4:])
        check(len(set(got[:4])) == 4 and max(got[:4]) >= 2**32, "absent and -1 seeds are random 64-bit ones: %r" % got[:4])
    st, r = post(s.base, {"messages": MSG, "max_tokens": 1, "seed": -2**63})
    check(st == 200 and s.prompts()[-1]["seed"] == 2**63, "seed -2^63 is its 64 bits: %s %r" % (st, s.prompts()[-1]))
    # anything else is Splash's 400 (frontend.py:1153-1159), before it is queued
    n0 = len(s.prompts())
    for v in [1.5, 5.0, True, None, "7", 2**64, -2**63 - 1]:
        st, r = post(s.base, {"messages": MSG, "max_tokens": 1, "seed": v})
        check(st == 400 and "seed must be a 64-bit integer" in json.dumps(r), "seed %r is a 400: %s %s" % (v, st, r))
    check(len(s.prompts()) == n0, "refused seeds were not queued")

    # non-object JSON bodies return 400 before dispatch, and null/non-string model falls back to the loaded model
    n0 = len(s.prompts())
    for path in ("/v1/chat/completions", "/v1/messages", "/v1/messages/count_tokens", "/v1/responses"):
        for bad_body in ([], None):
            st, r = post(s.base, bad_body, path=path)
            check(st == 400 and "must be a JSON object" in json.dumps(r),
                  "%s non-object %r is 400: %s %s" % (path, bad_body, st, r))
    check(len(s.prompts()) == n0, "non-object requests were not queued")
    for path, body in (
        ("/v1/chat/completions", {"messages": MSG, "max_tokens": 1}),
        ("/v1/messages", {"messages": MSG, "max_tokens": 1}),
        ("/v1/messages/count_tokens", {"messages": MSG}),
        ("/v1/responses", {"input": "hello", "max_output_tokens": 1}),
    ):
        for model_val in (None, 123):
            st, r = post(s.base, dict(body, model=model_val), path=path)
            check(st == 200, "%s model=%r 200: %s %s" % (path, model_val, st, r))
finally:
    s.close()

# an engine child that dies under a running server: 503 on every route, naming the dead engine, no Retry-After (#754)
s = Server("--reply", ",".join(map(str, REPLY)))
try:
    st, r = post(s.base, {"messages": MSG, "max_tokens": 3, "temperature": 0})
    check(st == 200, "served before the engine dies: %s %s" % (st, r))
    os.kill(int(open(s.pid_file).read()), 9)
    time.sleep(0.5)
    for path, body in ROUTES:
        for stream in (False, True):
            st, r = post(s.base, dict(body, stream=stream), path=path)
            text = json.dumps(r)
            check(st == 503 and "the engine has exited" in text and "restart kapitsa serve" in text and "not running: the" not in text,
                  "%s dead engine: 503 naming it, got %s %s" % (path, st, r))
            check(not last_headers.get("Retry-After"), "%s dead engine: no Retry-After, got %r" % (path, dict(last_headers)))
    check(s.proc.poll() is None, "server still answering after the engine died")
finally:
    s.close()

# a fatal child error cannot claim runtime recovery by copying its code or retryable bit
s = Server("--fatal-code", "cancel_timeout")
try:
    old_pid = int(open(s.pid_file).read())
    for path, body in ROUTES:
        for stream in (False, True):
            st, response = post(s.base, dict(body, stream=stream), path=path)
            text = json.dumps(response)
            check(st == 503 and "cancel_timeout" in text and "restart kapitsa serve" in text and "restarting" not in text,
                  "%s foreign fatal code stays permanent: %s %s" % (path, st, response))
            check(not last_headers.get("Retry-After"), "%s foreign fatal code: no Retry-After, got %r" % (path, dict(last_headers)))
    check(int(open(s.pid_file).read()) == old_pid, "foreign fatal code did not start another child")
finally:
    s.close()

# the engine dying in the middle of a request: that request is the same 503, not a 200 cut short or a 400
s = Server("--reply", ",".join(map(str, REPLY[:-1] + [tid("Ġthere")] * 200)), "--slow", "50")  # no end of turn: 200 tokens
try:
    out = {}
    t = threading.Thread(target=lambda: out.update(r=post(s.base, {"messages": MSG, "max_tokens": 200, "temperature": 0})))
    t.start()
    time.sleep(1.0)  # well inside the reply: 200 tokens at 50 ms each
    os.kill(int(open(s.pid_file).read()), 9)
    t.join(30)
    st, r = out.get("r", (None, None))
    text = json.dumps(r)
    check(st == 503 and "the engine has exited" in text and "restart kapitsa serve" in text,
          "engine killed mid-request: 503 naming it, got %s %s" % (st, r))
    check(not last_headers.get("Retry-After"), "engine killed mid-request: no Retry-After, got %r" % dict(last_headers))
finally:
    s.close()

# the engine's request capacity (the stand-in's is two) answers the third at once: 503 with Retry-After, before a stream starts
s = Server("--reply", ",".join(map(str, REPLY * 40)), "--slow", "50")
try:
    held = []
    for _ in range(2):
        req = urllib.request.Request(s.base + "/v1/chat/completions", json.dumps({"messages": MSG, "max_tokens": 200, "stream": True}).encode(),
                                     {"Content-Type": "application/json"})
        r = urllib.request.urlopen(req, timeout=30); r.read(20); held.append(r)
    st, r = post(s.base, {"messages": MSG, "max_tokens": 3})
    check(st == 503 and last_headers.get("Retry-After"), "full engine: 503 + Retry-After, got %s %s %r" % (st, r, dict(last_headers)))
    req = urllib.request.Request(s.base + "/v1/chat/completions", json.dumps({"messages": MSG, "max_tokens": 3, "stream": True}).encode(),
                                 {"Content-Type": "application/json"})
    try:
        urllib.request.urlopen(req, timeout=30).read()
        check(False, "a streamed request to a full engine is a 503 before the stream")
    except urllib.error.HTTPError as e:
        check(e.code == 503 and e.headers.get("Retry-After"), "streamed: 503 + Retry-After, got %s" % e.code)
    for r in held: r.close()
    time.sleep(1.0)
    st, r = post(s.base, {"messages": MSG, "max_tokens": 3, "temperature": 0}, timeout=30)
    check(st == 200, "served once the held ones are gone: %s %s" % (st, r))
finally:
    s.close()

# the client going away cancels the engine's request: the next one is served (the pool is two, a leak would block)
s = Server("--reply", ",".join(map(str, REPLY * 40)), "--slow", "20")
try:
    for _ in range(4):
        req = urllib.request.Request(s.base + "/v1/chat/completions", json.dumps({"messages": MSG, "max_tokens": 200, "stream": True}).encode(),
                                     {"Content-Type": "application/json"})
        r = urllib.request.urlopen(req, timeout=30); r.read(200); r.close()
        time.sleep(0.5)  # the server sees the client gone at its next write and cancels; a full engine answers 503
    time.sleep(0.5)
    st, r = post(s.base, {"messages": MSG, "max_tokens": 3, "temperature": 0}, timeout=30)
    check(st == 200, "served after four abandoned streams: %s %s" % (st, r))
finally:
    s.close()

# an ignored cancellation replaces the child without replaying the abandoned request
model_store = tempfile.TemporaryDirectory()
root = Path(model_store.name).resolve()
models = root / "models"
first = models / "fixture--model@first"
second = models / "fixture--model@second"
for target, marker in ((first, "first revision"), (second, "second revision")):
    shutil.copytree(Path(HERE) / "fixtures/splash_model", target)
    (target / "revision-marker").write_text(marker)
alias = root / "model-alias"
alias.symlink_to(first)
serve_home = root / "serve-home"
serve_home.mkdir()
(serve_home / "models").symlink_to(models)
s = Server("--reply", ",".join(map(str, REPLY[:-1] + [tid("Ġthere")] * 2000)), "--slow", "20", "--ignore-first-cancel", "1",
           "--model-marker", "revision-marker", model=alias, kapitsa_home=serve_home, hold_replacement=True)
try:
    old_pid = int(open(s.pid_file).read())
    retarget = root / "retarget"
    retarget.symlink_to(second)
    retarget.replace(alias)
    check(alias.resolve() == second, "fixture alias points to the second revision before recovery")
    req = urllib.request.Request(s.base + "/v1/chat/completions", json.dumps({"messages": MSG, "max_tokens": 2000, "stream": True}).encode(),
                                 {"Content-Type": "application/json"})
    stream = urllib.request.urlopen(req, timeout=30)
    stream.read(200); stream.close()
    deadline = time.monotonic() + 40  # the production cancellation deadline is 30 seconds
    replacement = old_pid
    while time.monotonic() < deadline:
        try: replacement = int(open(s.pid_file).read())
        except (OSError, ValueError): pass
        if replacement != old_pid: break
        time.sleep(0.1)
    check(replacement != old_pid, "ignored cancel starts a new child within the default deadline")
    for path, body in ROUTES:
        for stream in (False, True):
            st, response = post(s.base, dict(body, stream=stream), path=path)
            check(st == 503 and "restarting" in json.dumps(response), "%s recovering engine: 503, got %s %s" % (path, st, response))
            check(last_headers.get("Retry-After") == "1", "%s recovering engine: Retry-After 1, got %r" % (path, dict(last_headers)))
    check(len(s.prompts()) == 1, "requests during recovery do not reach either child")
    open(s.replacement_ready_file, "w").close()
    for path, body in ROUTES:
        ready_deadline = time.monotonic() + 5
        while True:
            st, response = post(s.base, body, timeout=30, path=path)
            if st != 503 or "restarting" not in json.dumps(response) or time.monotonic() >= ready_deadline: break
            time.sleep(0.05)
        check(st == 200, "%s recovers in the same server: %s %s" % (path, st, response))
        usage = response.get("usage", {})
        check(usage.get("completion_tokens", usage.get("output_tokens", 0)) > 0, "%s completed new work: %s" % (path, response))
    prompts = s.prompts()
    old_requests = [p for p in prompts if p["pid"] == old_pid]
    new_requests = [p for p in prompts if p["pid"] == replacement]
    check(len(old_requests) == 1 and len(new_requests) == 3, "only new work reaches replacement: %r" % [(p["pid"], p["request_id"]) for p in prompts])
    check(len({p["request_id"] for p in prompts}) == len(prompts), "old request ids are not reused or replayed")
    check(s.proc.poll() is None, "the same server survived cancellation recovery")
    for name, requests in (("initial", old_requests), ("replacement", new_requests)):
        seen = {(p["args"][1], p["model_marker"]) for p in requests}
        print(f"Splash {name}: {sorted(seen)}")
        check(seen == {(str(first), "first revision")}, f"{name} Splash child opened {seen!r}, expected {first}")
    st, _ = post(s.base, {"model": str(second)}, path="/v1/models/switch")
    check(st == 403, f"Splash cannot switch models: {st}")
    rm = [CLI, "rm", str(first)]
    rm_env = dict(os.environ, HOME=str(root), KAPITSA_HOME=str(root))
    held = subprocess.run(rm, env=rm_env, capture_output=True, text=True, timeout=10)
    print(f"Splash leased rm: exit {held.returncode}: {(held.stderr + held.stdout).strip()}")
    check(held.returncode == 1 and "Another kapitsa is using" in held.stderr and first.is_dir(),
          "rm from another home must not remove the first revision while Splash holds the lease")
finally:
    s.close()
released = subprocess.run(rm, env=rm_env, capture_output=True, text=True, timeout=10)
print(f"Splash released rm: exit {released.returncode}: {(released.stderr + released.stdout).strip()}")
check(released.returncode == 0 and "Deleted" in released.stdout and not first.exists() and second.is_dir(),
      "rm can remove the first revision after Splash stops without touching the second")
model_store.cleanup()

# an engine that cannot start ends the server with its reason and a plain exit status, not an abort
with tempfile.TemporaryDirectory() as d:
    bad = d + "/splash"
    open(bad, "w").write("#!/bin/sh\nexit 3\n")
    os.chmod(bad, 0o755)
    r = subprocess.run([CLI, "serve", "--engine", "splash", "--splash-binary", bad, "--splash-model", MODEL,
                        "--private", "--port", str(free_port())], capture_output=True, text=True, timeout=60)
    check(r.returncode == 1 and "did not start" in r.stderr + r.stdout, "start failure: %d %r" % (r.returncode, (r.stderr + r.stdout)[-300:]))
    # a --splash-binary that is missing or not executable: serve and --check refuse it with the same words, before anything starts
    plain = d + "/plain"
    open(plain, "w").write("x")
    for path, words in (("/nonexistent/splash", "no such file"), (plain, "not an executable file")):
        out = []
        for extra in ([], ["--check"]):
            r = subprocess.run([CLI, "serve", "--engine", "splash", "--splash-binary", path, "--splash-model", MODEL, *extra,
                                "--private", "--port", str(free_port())], capture_output=True, text=True, timeout=60)
            out.append(r)
            check(r.returncode != 0 and "--splash-binary " + path + ": " + words in r.stderr + r.stdout,
                  "--splash-binary %s %s: %d %r" % (path, extra, r.returncode, (r.stderr + r.stdout)[-300:]))
            check("did not start" not in r.stderr + r.stdout, "refused before starting: %s %s" % (path, extra))

# a name that matches no resolved model is refused at once, naming it; nothing is downloaded
with tempfile.TemporaryDirectory() as home:
    env = dict(os.environ, HOME=home, KAPITSA_HOME=home + "/kapitsa")
    r = subprocess.run([CLI, "serve", "--engine", "splash", "--splash-binary", FAKE, "--splash-model", "/nonexistent/qwen3.5-35b-a3b",
                        "--private", "--port", str(free_port())], capture_output=True, text=True, timeout=60, env=env)
    check(r.returncode != 0 and "no model found" in r.stderr + r.stdout,
          "model name refused: %d %r" % (r.returncode, (r.stderr + r.stdout)[-300:]))

# turn 2 is what plain Splash sends: the client's own history, no reasoning put back (it only lengthens the prompt: Splash's
# engine caches prompt blocks, not outputs)
s = Server("--reply", ",".join(map(str, REPLY)))
try:
    u1 = [{"role": "user", "content": "hello " * 50}]
    st, r = post(s.base, {"messages": u1, "max_tokens": 50, "temperature": 0})
    m = r["choices"][0]["message"]
    post(s.base, {"messages": u1 + [{"role": "assistant", "content": m["content"]}, {"role": "user", "content": "and again"}], "max_tokens": 50, "temperature": 0})
    p = s.prompts()
    check(tid("ok") not in p[1]["prompt"], "turn 2 carries no restored reasoning")
finally:
    s.close()

# the cache salt: zero without --splash-conversation-salt; with it one per conversation, kept by its later turns
s = Server("--reply", ",".join(map(str, REPLY)))
try:
    post(s.base, {"messages": MSG, "max_tokens": 5, "temperature": 0})
    check(s.prompts()[0]["salt"] == [0, 0], "no salt by default: %r" % s.prompts()[0]["salt"])
    a = s.prompts()[0]["args"]
    check("--idle-release" in a and a[a.index("--idle-release") + 1] == "off", "idle release off is passed: %r" % a)
    check("--persistent-cache" not in a, "persistent cache off by default: %r" % a)
finally:
    s.close()
s = Server("--reply", ",".join(map(str, REPLY)), extra_serve=["--splash-conversation-salt", "--splash-persistent-cache"])
try:
    c1 = [{"role": "system", "content": "be brief"}, {"role": "user", "content": "first conversation"}]
    c2 = [{"role": "system", "content": "be brief"}, {"role": "user", "content": "another conversation"}]
    st, r = post(s.base, {"messages": c1, "max_tokens": 5, "temperature": 0})
    m = r["choices"][0]["message"]
    post(s.base, {"messages": c1 + [{"role": "assistant", "content": m["content"]}, {"role": "user", "content": "more"}], "max_tokens": 5, "temperature": 0})
    post(s.base, {"messages": c2, "max_tokens": 5, "temperature": 0})
    p = s.prompts()
    check(p[0]["salt"] != [0, 0] and p[0]["salt"] == p[1]["salt"], "turn 2 keeps turn 1's salt: %r %r" % (p[0]["salt"], p[1]["salt"]))
    check(p[2]["salt"] != p[0]["salt"], "another conversation has another salt")
    a = p[0]["args"]
    cd1 = a[a.index("--cache-dir") + 1] if "--cache-dir" in a else ""
    check("--persistent-cache" in a and re.search(r"/Library/Caches/Kapitsa/splash-prefix-cache/" + re.escape(os.path.basename(os.path.realpath(MODEL))) + r"-[0-9a-f]{16}$", cd1), "persistent cache in a per-model dir: %r" % a)
finally:
    s.close()
# a trailing slash on --splash-model must not empty the per-model cache folder (every model would share one)
s = Server("--reply", ",".join(map(str, REPLY)), extra_serve=["--splash-persistent-cache"], model=MODEL.rstrip("/") + "/")
try:
    post(s.base, {"messages": MSG, "max_tokens": 5, "temperature": 0})
    a = s.prompts()[0]["args"]
    cd2 = a[a.index("--cache-dir") + 1] if "--cache-dir" in a else ""
    check(re.search(r"/splash-prefix-cache/" + re.escape(os.path.basename(os.path.realpath(MODEL))) + r"-[0-9a-f]{16}$", cd2) and cd2.split("/")[-1] == cd1.split("/")[-1], "trailing slash: the same per-model cache dir: %r vs %r" % (cd2, cd1))
finally:
    s.close()

# a symlink to the model folder is the same model: its cache dir carries the real folder's name and hash, not the link's
link = os.path.join(tempfile.mkdtemp(), "some-link")
os.symlink(os.path.realpath(MODEL), link)
s = Server("--reply", ",".join(map(str, REPLY)), extra_serve=["--splash-persistent-cache"], model=link)
try:
    post(s.base, {"messages": MSG, "max_tokens": 5, "temperature": 0})
    a = s.prompts()[0]["args"]
    cd3 = a[a.index("--cache-dir") + 1] if "--cache-dir" in a else ""
    check(cd3.split("/")[-1] == cd1.split("/")[-1] and "some-link" not in cd3, "symlinked model folder: the real folder's cache dir: %r vs %r" % (cd3, cd1))
finally:
    s.close()
# `.` and `..` name a folder too: run from inside the model folder (or its child), the cache dir still carries the folder's real name
for rel, cwd in (".", os.path.realpath(MODEL)), ("..", os.path.join(os.path.realpath(MODEL), "tokenizer")):
    s = Server("--reply", ",".join(map(str, REPLY)), extra_serve=["--splash-persistent-cache"], model=rel, cwd=cwd)
    try:
        post(s.base, {"messages": MSG, "max_tokens": 5, "temperature": 0})
        a = s.prompts()[0]["args"]
        cd4 = a[a.index("--cache-dir") + 1] if "--cache-dir" in a else ""
        check(cd4.split("/")[-1] == cd1.split("/")[-1] and not cd4.endswith(("/.", "/..")), "--splash-model %s: the real folder's cache dir: %r vs %r" % (rel, cd4, cd1))
    finally:
        s.close()
# a client's cache_salt: honoured (same salt same key, another salt another key), whatever the flag; a bad one is a 400
s = Server("--reply", ",".join(map(str, REPLY)), extra_serve=["--splash-conversation-salt"])
try:
    for salt in ("tenant-a", "tenant-a", "tenant-b"):
        post(s.base, {"messages": MSG, "max_tokens": 5, "temperature": 0, "cache_salt": salt})
    post(s.base, {"messages": MSG, "max_tokens": 5, "temperature": 0})
    p = s.prompts()
    check(p[0]["salt"] == [4268102603047165630, 14543633796230781686], "tenant-a's salt is Splash's blake2b of it: %r" % p[0]["salt"])
    check(p[0]["salt"] == p[1]["salt"] and p[2]["salt"] != p[0]["salt"], "same salt same key, another salt another key")
    check(p[3]["salt"] not in (p[0]["salt"], p[2]["salt"]) and p[3]["salt"] != [0, 0], "no client salt: the conversation's, shared with no tenant")
    for bad in ("", 5, ["x"]):
        st, r = post(s.base, {"messages": MSG, "max_tokens": 5, "cache_salt": bad})
        check(st == 400 and "cache_salt" in json.dumps(r), "cache_salt %r is a 400 naming the field: %s %r" % (bad, st, r))
    check(len(s.prompts()) == 4, "a refused request reaches no engine")
finally:
    s.close()
# several resolved models and no --splash-model: it still starts, on the one Splash resolved last, and says which
with tempfile.TemporaryDirectory() as home:
    models = home + "/Library/Application Support/Splash/models"
    for i, (name, family, age) in enumerate([("aaaaaa1111", "Qwen3.8-27B", 30), ("bbbbbb2222", "Qwen3.8-Flash-Next", 10), ("cccccc3333", "Qwen3.6-35B-A3B", 20)]):
        d = "%s/.resolved/%s" % (models, name)
        os.makedirs(d)
        for e in os.listdir(MODEL):
            if e != "model.json": os.symlink(os.path.join(MODEL, e), os.path.join(d, e))
        json.dump({"family": family}, open(d + "/model.json", "w"))
        os.makedirs(models + "/.selections", exist_ok=True)
        link = "%s/.selections/sel%d" % (models, i)
        os.symlink(d, link)
        os.utime(link, (time.time() - age * 3600,) * 2, follow_symlinks=False)
    os.makedirs(home + "/Applications/Splash/engine")
    os.symlink(FAKE, home + "/Applications/Splash/engine/splash")
    env = {k: v for k, v in os.environ.items() if k != "SPLASH_HOME"}
    env.update(HOME=home, KAPITSA_HOME=home + "/kapitsa", PATH="/usr/bin:/bin")
    port = free_port()
    proc = subprocess.Popen([CLI, "serve", "--engine", "splash", "--private", "--port", str(port)], env=env,
                            stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
    up = False
    for _ in range(100):
        if proc.poll() is not None: break
        try:
            urllib.request.urlopen("http://127.0.0.1:%d/v1/models" % port, timeout=1).read(); up = True; break
        except Exception: time.sleep(0.1)
    proc.terminate()
    try: err = proc.communicate(timeout=15)[1].decode()
    except subprocess.TimeoutExpired: proc.kill(); err = proc.communicate()[1].decode()
    check(up, "several models, no --splash-model: started: %r" % err[-400:])
    check("Model: Qwen3.8-Flash-Next bbbbbb2222" in err and "--splash-model" in err, "several models: says which: %r" % err[-400:])
    # a started run remembers its binary and model (splash.json, under KAPITSA_HOME)
    try: saved = json.load(open(home + "/kapitsa/splash.json"))
    except Exception: saved = {}
    check(saved.get("binary", "").endswith("Applications/Splash/engine/splash") and saved.get("model", "").endswith("/bbbbbb2222"),
          "splash.json after a started run: %r" % saved)
    # --check: says what would run, exit 0 when ready and 1 when not, and writes nothing (not splash.json either)
    os.remove(home + "/kapitsa/splash.json")
    r = subprocess.run([CLI, "serve", "--engine", "splash", "--check"], capture_output=True, text=True, timeout=60, env=env)
    check(r.returncode == 0 and "Ready" in r.stdout and "bbbbbb2222" in r.stdout, "--check ready: %d %r" % (r.returncode, r.stdout[-300:]))
    r2 = subprocess.run([CLI, "serve", "--engine", "splash", "--check", "--splash-model", "no-such-model"], capture_output=True, text=True, timeout=60, env=env)
    check(r2.returncode == 1 and "NOT DECIDED" in r2.stdout and "Ready" not in r2.stdout, "--check not ready: %d %r" % (r2.returncode, r2.stdout[-300:]))
    check(not os.path.exists(home + "/kapitsa/splash.json"), "--check wrote splash.json")
    # a --splash-model that cannot be looked at (a file, a name too long for the file system, a path under a folder that cannot be
    # searched) is no folder: --check says NOT DECIDED and exits 1, it does not abort on a filesystem_error
    afile = home + "/not-a-folder"
    open(afile, "w").close()
    locked = home + "/locked"
    os.makedirs(locked, exist_ok=True)
    os.chmod(locked, 0)
    try:
        for label, bad in (("a file", afile), ("5000 characters", "x" * 5000), ("under an unsearchable folder", locked + "/model")):
            rb = subprocess.run([CLI, "serve", "--engine", "splash", "--check", "--splash-model", bad], capture_output=True, text=True, timeout=60, env=env)
            check(rb.returncode == 1 and "NOT DECIDED" in rb.stdout and "Ready" not in rb.stdout,
                  "--check with a --splash-model that is %s: %d %r %r" % (label, rb.returncode, rb.stdout[-200:], rb.stderr[-200:]))
    finally:
        os.chmod(locked, 0o700)

# structured output: Kapitsa's grammar answers the engine's mask requests. The stand-in asks for a mask before every token
# (with the reply's next two as simulation tokens: row i masks the i-th) and logs what each row allows; before </think> every token is allowed.
NTOK = max(max(VOCAB.values()), max(ADDED.values())) + 1
W = (NTOK + 31) // 32 + 2  # the engine's rows may be wider than the tokenizer (padding past it stays 0)
JREPLY = [tid("ok"), NL, THINK_CLOSE, tid("{"), tid("}"), EOS]
mlog = tempfile.mktemp(suffix=".jsonl")
s = Server("--reply", ",".join(map(str, JREPLY)), "--mask-words", str(W), "--mask-log", mlog)
try:
    n0 = len(s.prompts())
    st, r = post(s.base, {"messages": MSG, "max_tokens": 50, "temperature": 0, "response_format": {"type": "json_object"}})
    check(st == 200 and r["choices"][0]["message"]["content"] == "{}" and r["choices"][0]["finish_reason"] == "stop",
          "json mode through masks: %s %s" % (st, r))
    p = s.prompts()[n0:]
    check(len(p) == 1 and p[0]["constraint"] == 1 and not p[0]["flags"] & 1, "TOKEN_MASK constraint, no ignore_eos: %r" % p)
    m = [json.loads(l) for l in open(mlog)] if os.path.exists(mlog) else []
    check(len(m) == len(JREPLY), "one mask per token: %r" % m)
    if len(m) == len(JREPLY):
        full = W * 32
        check(m[0]["rows"][0] == [full, True] and m[1]["rows"][0][0] == full, "before </think> a row allows every token: %r" % m[:2])
        # mask 2 drafts </think> and "{": its row 1 is the grammar's first, which allows "{" and not every token
        check(m[2]["rows"][0] == [full, True], "</think> itself is masked by a thinking row: %r" % m[2])
        check(m[2]["rows"][1][1] and 0 < m[2]["rows"][1][0] < NTOK, "the row after </think> is the grammar's: %r" % m[2])
        check(m[3]["rows"][0] == m[2]["rows"][1], "a draft row is the committed row it becomes: %r %r" % (m[2], m[3]))
        check(m[4]["rows"][0][1] and 0 < m[4]["rows"][0][0] < NTOK, "after '{', '}' is allowed: %r" % m[4])
        check(m[5]["rows"][0][1], "after '{}', the end of turn is allowed: %r" % m[5])
    # a token the grammar refuses is never sampled: the stand-in takes row 0's lowest allowed token instead of "Hi"
    os.remove(mlog)
    s.close()
    s = Server("--reply", ",".join(map(str, [tid("ok"), NL, THINK_CLOSE, tid("Hi"), EOS])), "--mask-words", str(W), "--mask-log", mlog)
    st, r = post(s.base, {"messages": MSG, "max_tokens": 10, "temperature": 0, "response_format": {"type": "json_object"}})
    m = [json.loads(l) for l in open(mlog)] if os.path.exists(mlog) else []
    check(len(m) >= 4 and m[3]["token"] == tid("Hi") and not m[3]["rows"][0][1], "'Hi' is outside the json grammar's first row: %r" % m)
    check(st == 200 and "Hi" not in r["choices"][0]["message"]["content"], "the reply did not get 'Hi': %s %s" % (st, r))
    check(s.proc.poll() is None, "server still running")
finally:
    s.close()
# masks narrower than the tokenizer: the request fails with a clear error, the server lives on
s = Server("--reply", ",".join(map(str, JREPLY)), "--mask-words", str((NTOK + 31) // 32 - 1))
try:
    st, r = post(s.base, {"messages": MSG, "max_tokens": 50, "temperature": 0, "response_format": {"type": "json_object"}})
    check(st >= 400 or r["choices"][0]["finish_reason"] == "error", "narrow masks fail the request: %s %s" % (st, r))
    check("masks cover" in json.dumps(r), "narrow masks named: %r" % r)
    st, r = post(s.base, {"messages": MSG, "max_tokens": 50, "temperature": 0})
    check(st == 200, "an unconstrained request after it: %s %s" % (st, r))
finally:
    s.close()

print("test_splash_engine: %s" % ("ok" if not failures else "%d FAILED" % failures))
sys.exit(1 if failures else 0)
