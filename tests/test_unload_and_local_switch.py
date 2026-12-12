#!/usr/bin/env python3
"""End-to-end GPU test for POST /v1/models/unload and POST /v1/models/switch local_only.

  python3 tests/test_unload_and_local_switch.py [--model 4b] [--undownloaded <catalog-or-repo>]

Takes the GPU lock (unless NI_LOCK_HELD=1 or NACE_GPU_LOCK_HELD=1 says the caller holds it).
"""
import argparse
import fcntl
import json
import os
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request

BINARY = os.path.abspath("build/kapitsa")
PORT = 8934
BASE = f"http://127.0.0.1:{PORT}"


def check(name, ok, extra=""):
    print(("PASS: " if ok else "FAIL: ") + name + (f" {extra}" if not ok and extra else ""))
    if not ok:
        sys.exit(1)


def req(path, body=None, timeout=180):
    data = json.dumps(body).encode() if body is not None else None
    headers = {"Content-Type": "application/json"} if data is not None else {}
    r = urllib.request.Request(BASE + path, data=data, headers=headers, method="POST" if data is not None else "GET")
    try:
        with urllib.request.urlopen(r, timeout=timeout) as resp:
            return resp.status, json.loads(resp.read())
    except urllib.error.HTTPError as e:
        raw = e.read().decode(errors="replace")
        try:
            return e.code, json.loads(raw)
        except Exception:
            return e.code, raw


def post_empty(path, timeout=180):
    r = urllib.request.Request(BASE + path, data=b"", headers={"Content-Type": "application/json"}, method="POST")
    try:
        with urllib.request.urlopen(r, timeout=timeout) as resp:
            return resp.status, json.loads(resp.read())
    except urllib.error.HTTPError as e:
        raw = e.read().decode(errors="replace")
        try:
            return e.code, json.loads(raw)
        except Exception:
            return e.code, raw


def wait_health(proc, timeout=300):
    deadline = time.time() + timeout
    while time.time() < deadline:
        if proc.poll() is not None:
            return False
        try:
            with urllib.request.urlopen(BASE + "/health", timeout=2) as resp:
                if resp.status == 200:
                    return True
        except Exception:
            pass
        time.sleep(0.5)
    return False


def stop_server(proc):
    if proc and proc.poll() is None:
        proc.terminate()
        try:
            proc.wait(timeout=15)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()


def run_gpu_tests(model, undownloaded):
    # 1. Without --allow-switch: POST /v1/models/unload must return 403
    log1 = tempfile.NamedTemporaryFile("w+", delete=False)
    proc = subprocess.Popen(
        [BINARY, "serve", "--model", model, "--port", str(PORT), "--ctx", "4096", "--slots", "1"],
        stdout=log1,
        stderr=subprocess.STDOUT,
    )
    try:
        check("server starts without --allow-switch", wait_health(proc))
        code, body = post_empty("/v1/models/unload")
        check("unload returns 403 without --allow-switch", code == 403, f"got {code} {body}")
    finally:
        stop_server(proc)
        log1.close()
        os.unlink(log1.name)

    # 2. With --allow-switch: explicit unload, idempotency, reload, and local_only switch
    log2 = tempfile.NamedTemporaryFile("w+", delete=False)
    proc = subprocess.Popen(
        [
            BINARY,
            "serve",
            "--model",
            model,
            "--port",
            str(PORT),
            "--ctx",
            "4096",
            "--slots",
            "1",
            "--allow-switch",
            "--idle-unload",
            "0",
        ],
        stdout=log2,
        stderr=subprocess.STDOUT,
    )
    try:
        check("server starts with --allow-switch", wait_health(proc))

        code, chat1 = req(
            "/v1/chat/completions",
            {"model": model, "messages": [{"role": "user", "content": "Say hi."}], "max_tokens": 8, "temperature": 0},
        )
        check("chat before unload succeeds", code == 200, f"got {code} {chat1}")

        code, u1 = post_empty("/v1/models/unload")
        check(
            "explicit unload returns 200 and unloaded=true",
            code == 200 and u1.get("status") == "ok" and u1.get("unloaded") is True and bool(u1.get("previous_model")),
            f"got {code} {u1}",
        )

        code, u2 = post_empty("/v1/models/unload")
        check(
            "repeated unload is idempotent (unloaded=false, previous_model=null)",
            code == 200 and u2.get("status") == "ok" and u2.get("unloaded") is False and u2.get("previous_model") is None,
            f"got {code} {u2}",
        )

        code, _ = req("/health")
        check("server stays alive after unload (/health 200)", code == 200)

        code, chat2 = req(
            "/v1/chat/completions",
            {"model": model, "messages": [{"role": "user", "content": "Say hi."}], "max_tokens": 8, "temperature": 0},
        )
        check("next chat request reloads model and returns 200", code == 200, f"got {code} {chat2}")

        code, bad_type = req("/v1/models/switch", {"model": model, "local_only": "yes"})
        check("switch rejects non-boolean local_only with 400", code == 400, f"got {code} {bad_type}")

        code, refused = req("/v1/models/switch", {"model": undownloaded, "local_only": True})
        check("switch with local_only=true refuses undownloaded model with 400", code == 400, f"got {code} {refused}")

        code, chat3 = req(
            "/v1/chat/completions",
            {"model": model, "messages": [{"role": "user", "content": "Say hi."}], "max_tokens": 8, "temperature": 0},
        )
        check("active model still serves after refused local_only switch", code == 200, f"got {code} {chat3}")

        code, sw = req("/v1/models/switch", {"model": model, "local_only": True})
        check(
            "switch with local_only=true succeeds for downloaded model",
            code == 200 and sw.get("status") == "ok",
            f"got {code} {sw}",
        )
    finally:
        stop_server(proc)
        log2.close()
        os.unlink(log2.name)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="4b")
    ap.add_argument("--undownloaded", default="incoai/not-downloaded-local-only-test")
    args = ap.parse_args()

    held = os.environ.get("NI_LOCK_HELD") == "1" or os.environ.get("NACE_GPU_LOCK_HELD") == "1"
    lock_fd = None
    if not held:
        lock_path = os.environ.get("BENCH_GPU_LOCK", "/tmp/kapitsa-gpu.lock")
        lock_fd = open(lock_path, "a+")
        fcntl.flock(lock_fd.fileno(), fcntl.LOCK_EX)
        os.environ["NI_LOCK_HELD"] = "1"
        os.environ["NACE_GPU_LOCK_HELD"] = "1"
    try:
        run_gpu_tests(args.model, args.undownloaded)
    finally:
        if lock_fd is not None:
            fcntl.flock(lock_fd.fileno(), fcntl.LOCK_UN)
            lock_fd.close()


if __name__ == "__main__":
    main()
