#!/usr/bin/env python3
"""A thinking budget at the context's end, compared by token ids. Needs a model folder with an MTP head and the GPU
(the GPU lock: $BENCH_GPU_LOCK, default /tmp/kapitsa-gpu.lock, unless NACE_GPU_LOCK_HELD=1 or NI_LOCK_HELD=1).
Servers in turn (--context 4096, --dflash none, --disk-cache 0, NI_ANE=0, NI_TRACE_TOKENS): --spec 0 (plain steps
only), then for each MTP depth the MTP loop with NI_TC_INLINE=1 and with NI_TC_INLINE=0 (the hand-over to masked plain
steps). Each gets the same greedy requests: prompts of 4,030 and 4,050 tokens, so the reply runs into the context's
end, with caps from before the end to past it, with no cap, and with a closing text of several tokens whose forced
run crosses the end. Every reply must end at the context ("length") and its full generated token ids (the trace's
"ids") must be the plain steps' ones.
usage: test_think_cap_edge.py <kapitsa> <model dir> [--depths 1,2,3] [--port 8199] [--keep]"""
import fcntl, json, os, shutil, signal, subprocess, sys, tempfile, time, urllib.error, urllib.request

ARGS = sys.argv[1:]


def opt(name, default=None, flag=False):
    if name not in ARGS:
        return default
    i = ARGS.index(name)
    v = True if flag else ARGS[i + 1]
    del ARGS[i:i + (1 if flag else 2)]
    return v


PORT = int(opt("--port", "8199"))
DEPTHS = [int(d) for d in opt("--depths", "1,2,3").split(",")]
KEEP = opt("--keep", flag=True)
if len(ARGS) < 2:
    sys.exit(__doc__)
KAPITSA, MODEL = os.path.abspath(ARGS[0]), os.path.abspath(os.path.expanduser(ARGS[1]))
BASE = f"http://127.0.0.1:{PORT}"
PROMPTS = {4030: 65, 4050: 45}  # prompt tokens: the reply's room with --context 4096
CLOSE = "\n\nI have thought enough and will answer now.\n"


def cases(room):
    """(cap, closing text): the close forced before, at and past the context's end, no cap; a long closing text forced
    across the end"""
    return ([(c, None) for c in (20, 40, 45, 50, 60, 64, 66, 200, None)] +
            [(room + k, CLOSE) for k in (-4, -2, 0, 2, 4, 8)])


WORDS = "the quick brown fox jumps over a lazy dog while seven sailors count stars above quiet harbors".split()
fails = 0


def check(ok, name, detail=""):
    global fails
    print(("PASS " if ok else "FAIL ") + name + ("" if ok or not detail else "\n     " + str(detail)), flush=True)
    fails += 0 if ok else 1


def gpu_lock():
    if os.environ.get("NACE_GPU_LOCK_HELD") == "1" or os.environ.get("NI_LOCK_HELD") == "1":
        return None
    path = os.environ.get("BENCH_GPU_LOCK") or "/tmp/kapitsa-gpu.lock"
    os.makedirs(os.path.dirname(path), exist_ok=True)
    f = os.fdopen(os.open(path, os.O_RDONLY | os.O_CREAT, 0o644), "rb")
    print(f"waiting for the GPU lock {path} ...", flush=True)
    fcntl.flock(f, fcntl.LOCK_EX)
    return f


def post(body):
    req = urllib.request.Request(BASE + "/v1/chat/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=900) as r:
            return json.load(r)
    except urllib.error.HTTPError as e:
        raise SystemExit(f"HTTP {e.code}: {e.read()[:400]!r}")


def text(words):
    return " ".join(WORDS[i % len(WORDS)] for i in range(words))


def run(tmp, name, env, extra):
    """{(prompt tokens, cap, closing text): (finish reason, generated ids)} from one server"""
    trace, log_path = os.path.join(tmp, f"{name}.trace.jsonl"), os.path.join(tmp, f"{name}.log")
    e = {k: v for k, v in os.environ.items() if not k.startswith("NI_") and not k.startswith("KAPITSA_")}
    e.update({"KAPITSA_HOME": os.path.join(tmp, f"home-{name}"), "KAPITSA_NO_AUTO_UPDATE": "1",
              "KAPITSA_NO_PROMPT": "1", "NI_ANE": "0", "NI_LOG": "2", "NI_TRACE_TOKENS": trace}, **env)
    log = open(log_path, "w")
    p = subprocess.Popen([KAPITSA, "serve", "--model", MODEL, "--port", str(PORT), "--context", "4096",
                          "--dflash", "none", "--disk-cache", "0"] + extra, env=e, stdout=log, stderr=subprocess.STDOUT)

    def traced():
        if not os.path.exists(trace):
            return []
        with open(trace) as f:
            return [json.loads(line) for line in f if line.strip()]

    out = {}
    try:
        t0 = time.time()
        while True:
            if p.poll() is not None:
                raise SystemExit(f"the server exited ({p.returncode}); its log: {log_path}")
            try:
                if urllib.request.urlopen(BASE + "/health", timeout=2).status == 200:
                    break
            except (urllib.error.URLError, OSError):
                if time.time() - t0 > 600:
                    raise SystemExit("the server did not start in 600 s")
                time.sleep(0.5)
        for n in PROMPTS:
            words = int(n * 0.85)  # the filler's length for exactly n prompt tokens, from one-token requests
            for _ in range(8):
                got = post({"messages": [{"role": "user", "content": text(words)}], "max_tokens": 1,
                            "temperature": 0})["usage"]["prompt_tokens"]
                if got == n:
                    break
                words += n - got
            if got != n:
                raise SystemExit(f"no filler gives a {n}-token prompt (last: {got})")
            for cap, close in cases(PROMPTS[n]):
                body = {"messages": [{"role": "user", "content": text(words)}], "max_tokens": 4096, "temperature": 0}
                if cap is not None:
                    body["thinking_control"] = {"hard_cap": cap}
                    if close is not None:
                        body["thinking_control"]["close_text"] = close
                seen = len(traced())
                r = post(body)
                lines = traced()[seen:]
                if len(lines) != 1 or lines[0]["prompt_tokens"] != n:
                    raise SystemExit(f"{name}: expected one trace line for the {n}-token request, got {len(lines)}")
                out[(n, cap, close)] = (r["choices"][0]["finish_reason"], lines[0]["ids"])
    finally:
        p.send_signal(signal.SIGTERM)
        try:
            p.wait(timeout=60)
        except subprocess.TimeoutExpired:
            p.kill()
            p.wait()
        log.close()
    with open(log_path, errors="replace") as f:
        ran_mtp = "spec:" in f.read()
    check(ran_mtp == (name != "spec0"), f"{name}: the MTP loop {'ran' if name != 'spec0' else 'did not run'}",
          f"see {log_path}")
    return out


def main():
    lock = gpu_lock()
    tmp = tempfile.mkdtemp(prefix="kapitsa-think-edge-")
    try:
        plain = run(tmp, "spec0", {}, ["--spec", "0"])
        for depth in DEPTHS:
            for name, inline in (("inline", "1"), ("handover", "0")):
                arm = run(tmp, f"{name}-d{depth}", {"NI_TC_INLINE": inline}, ["--spec", str(depth)])
                for key, (fp, ids) in plain.items():
                    n, cap, close = key
                    f, got = arm[key]
                    case = f"depth {depth}, NI_TC_INLINE={inline}, prompt {n}, cap {cap}{', closing text' if close else ''}"
                    diff = next((k for k, (a, b) in enumerate(zip(got, ids)) if a != b), min(len(got), len(ids)))
                    check(f == fp == "length" and got == ids, f"{case}: the plain steps' {len(ids)} ids",
                          f"finish {f} / {fp}, {len(got)} ids, first difference at {diff}")
    finally:
        if KEEP:
            print(f"kept {tmp}")
        else:
            shutil.rmtree(tmp, ignore_errors=True)
        if lock:
            lock.close()
    print(f"{'FAILED: ' + str(fails) if fails else 'all passed'}")
    sys.exit(1 if fails else 0)


main()
