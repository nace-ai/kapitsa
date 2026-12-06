#!/usr/bin/env python3
"""Real CLI refresh against a loopback Hub; no model load."""
import hashlib, http.server, json, os, signal, socket, subprocess, sys, tempfile, threading, time, unittest
from contextlib import suppress
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.parse import unquote
from urllib.request import Request, urlopen

REPO, KAPITSA = "test/refresh", "build/kapitsa"
OLD, NEW = "a" * 40, "b" * 40
INDEX, TEMPLATE, MANIFEST = "model.safetensors.index.json", "chat_template.jinja", ".kapitsa/manifest.json"
CONFIG = {"model_type": "qwen3_5", "linear_num_value_heads": 1, "num_hidden_layers": 1}
LISTING, RESOLVE = f"/api/models/{REPO}/revision/", f"/{REPO}/resolve/"
MAIN = LISTING + "main?blobs=true"

def sharded(count):
    shards = {f"model-{i:05d}-of-{count:05d}.safetensors": f"shard {i}/{count}".encode()
              for i in range(1, count + 1)}
    return {"config.json": json.dumps(CONFIG).encode(), "tokenizer.json": b'{"model": {}}',
            "tokenizer_config.json": b"{}", TEMPLATE: b"{{ messages }} " + (b"old\n" if count == 2 else b"new\n"),
            INDEX: json.dumps({"weight_map": {f"tensor.{i}": name for i, name in enumerate(shards)}}).encode(),
            **shards}

def model_path(home):
    return home / "models" / REPO.replace("/", "--")

def snapshot(model):
    return {p.relative_to(model).as_posix(): p.read_bytes() for p in model.rglob("*") if p.is_file()}

def port():
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return str(sock.getsockname()[1])

class HubHandler(http.server.BaseHTTPRequestHandler):
    def log_message(self, *_):
        pass

    def do_GET(self):
        hub, span = self.server, self.headers.get("Range")
        hub.requests.append((self.path, span))
        if hub.on_request:
            hub.on_request(self.path, span)
        data = hub.routes.get(unquote(self.path))
        if data is None or (self.path == hub.short_range and span and not span.startswith("bytes=0-")):
            self.send_error(404)
            return
        self.send_response(206 if span else 200)
        if span:
            first, last = map(int, span.removeprefix("bytes=").split("-"))
            if self.path == hub.short_range:
                last = min(last, first + 4095)
            self.send_header("Content-Range", f"bytes {first}-{last}/{len(data)}")
            data = data[first:last + 1]
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        with suppress(BrokenPipeError, ConnectionResetError):
            self.wfile.write(data)

class Hub(http.server.ThreadingHTTPServer):
    def offer(self, commit, files, *, missing=(), listed_sizes=None):
        listed_sizes = listed_sizes or {}
        listing = {"sha": commit, "siblings": [
            {"rfilename": n, "size": listed_sizes.get(n, len(b)), "lfs": {"sha256": hashlib.sha256(b).hexdigest()}}
            for n, b in files.items()]}
        prefix = f"{RESOLVE}{commit}/"
        self.routes = {url: b for url, b in self.routes.items() if not url.startswith(prefix)}
        self.routes[MAIN] = self.routes[f"{LISTING}{commit}?blobs=true"] = json.dumps(listing).encode()
        self.routes.update({prefix + n: b for n, b in files.items() if n not in missing})
        self.requests.clear()

    def cli(self, home, *args, live=False, **env):
        cmd = [self.kapitsa, *(args or ("pull", REPO))]
        env = self.env | {"KAPITSA_HOME": str(home)} | env
        opts = dict(cwd=self.root, env=env, stdin=subprocess.DEVNULL, text=True,
                    stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        return subprocess.Popen(cmd, **opts) if live else subprocess.run(cmd, timeout=30, **opts)

class HubCase(unittest.TestCase):
    def setup_hub(self, binary, home="store"):
        tmp = tempfile.TemporaryDirectory(prefix="kr-")
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()
        self.home = self.root / home
        self.model = model_path(self.home)
        self.hub = hub = Hub(("127.0.0.1", 0), HubHandler)
        self.addCleanup(hub.server_close)
        hub.root, hub.kapitsa = self.root, Path(binary).resolve()
        hub.routes, hub.requests, hub.on_request, hub.short_range = {}, [], None, None
        hf = self.root / "hf"
        hub.env = dict(PATH=os.defpath, HOME=str(self.root), HF_HOME=str(hf), HF_HUB_CACHE=str(hf / "hub"),
                       HF_TOKEN_PATH=str(hf / "no-token"), HF_ENDPOINT=f"http://127.0.0.1:{hub.server_port}",
                       NO_PROXY="127.0.0.1", KAPITSA_NO_AUTO_UPDATE="1", KAPITSA_NO_PROMPT="1",
                       NI_MEM_BUDGET="1", NI_LOG="0")
        thread = threading.Thread(target=hub.serve_forever, kwargs={"poll_interval": 0.05})
        thread.start()
        self.addCleanup(thread.join)
        self.addCleanup(hub.shutdown)

    def assert_ok(self, result):
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)

    def assert_install(self, actual, commit, files, local):
        manifest = json.loads(actual[MANIFEST])
        self.assertEqual((manifest["repo"], manifest["commit"]), (REPO, commit))
        self.assertEqual({f["path"]: f["size"] for f in manifest["files"]}, {n: len(b) for n, b in files.items()})
        self.assertEqual({n: actual.get(n) for n in local}, local)
        self.assertEqual({n: b for n, b in actual.items() if not n.startswith(".kapitsa/")},
                         {n: b for n, b in (files | local).items() if not n.startswith(".kapitsa/")})

    def install(self, home, files, local=None):
        self.hub.offer(OLD, files)
        self.assert_ok(self.hub.cli(home))
        model = model_path(home)
        self.assert_install(snapshot(model), OLD, files, {})
        for name, data in (local or {}).items():
            path = model / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(data)
        return model

class RefreshTests(HubCase):
    old, new = sharded(2), sharded(3)
    local = {"local.note": b"user notes", ".kapitsa/local.note": b"local metadata",
             ".kapitsa/parts/local.note": b"local bytes under parts"}
    shard = "model-00003-of-00003.safetensors"

    def setUp(self):
        self.setup_hub(KAPITSA)

    def install_old(self, files=None):
        self.install(self.home, self.old if files is None else files, self.local)

    def chat_from_install(self):
        fixture = Path(__file__).resolve().parent
        vocab = json.loads((self.model / "tokenizer.json").read_bytes())["model"]["vocab"]
        listen_port = port()
        endpoint = "http://127.0.0.1:" + listen_port
        with self.hub.cli(self.home, "serve", "--private", "--port", listen_port, "--engine", "splash",
                          "--splash-model", str(self.model), "--splash-binary", str(fixture / "fake_splash.py"),
                          "--splash-arg", "--reply", "--splash-arg", str(vocab["Hi"]), live=True) as server:
            try:
                deadline = time.monotonic() + 10
                while server.poll() is None and time.monotonic() < deadline:
                    try:
                        with urlopen(endpoint + "/v1/models", timeout=1):
                            break
                    except URLError:
                        time.sleep(0.05)
                else:
                    server.terminate()
                    _, error = server.communicate(timeout=5)
                    self.fail(f"fixture server did not start: {error}")
                request = Request(endpoint + "/v1/chat/completions",
                                  b'{"messages":[{"role":"user","content":"hello"}],"max_tokens":4}',
                                  {"Content-Type": "application/json"})
                try:
                    with urlopen(request, timeout=5) as response:
                        return response.status, json.load(response)
                except HTTPError as response:
                    with response:
                        return response.code, json.load(response)
            finally:
                if server.poll() is None:
                    server.terminate()
                    try:
                        server.communicate(timeout=5)
                    except subprocess.TimeoutExpired:
                        server.kill()
                        server.communicate()

    def test_refresh_replaces_chat_template_that_returns_400(self):
        fixture = Path(__file__).resolve().parent / "fixtures/splash_model/tokenizer"
        tokenizer = {p.name: p.read_bytes() for p in fixture.glob("*.json")}
        template = b"{% for message in messages %}{{ message.content }}{% endfor %}"
        broken = b"{% set pending = [] | sort(attribute='position') %}" + template
        self.install_old(self.old | tokenizer | {TEMPLATE: broken})

        status, body = self.chat_from_install()
        self.assertEqual(status, 400, body)
        self.assertIn("Value is not callable: null", body["error"]["message"])
        self.assertIn("sort(attribute='position')", body["error"]["message"])

        incoming = self.new | tokenizer | {TEMPLATE: template}
        before = snapshot(self.model)
        self.hub.offer(NEW, {n: b for n, b in incoming.items() if n != self.shard})
        result = self.hub.cli(self.home)
        self.assertNotEqual(result.returncode, 0, result.stderr)
        self.assertEqual(snapshot(self.model), before)

        self.hub.offer(NEW, incoming, missing=(self.shard,))
        result = self.hub.cli(self.home)
        self.assertNotEqual(result.returncode, 0, result.stderr)
        self.assertTrue(any(span and url == f"{RESOLVE}{NEW}/{self.shard}" for url, span in self.hub.requests))
        self.assertEqual(snapshot(self.model), before)

        self.hub.offer(NEW, incoming)
        self.assert_ok(self.hub.cli(self.home))
        status, body = self.chat_from_install()
        self.assertEqual(status, 200, body)
        self.assertEqual(body["choices"][0]["message"]["content"], "Hi")
        self.assert_install(snapshot(self.model), NEW, incoming, self.local)

    def test_refresh_recovers_at_each_write_cut(self):
        shim = self.root / "checkpoint.dylib"
        source = Path(__file__).with_name("hub_repair_checkpoint.c")
        subprocess.run(["cc", "-dynamiclib", "-o", shim, source], check=True)
        weight = "model.safetensors"
        metadata = {n: b for n, b in self.old.items() if n != INDEX and not n.endswith(".safetensors")}
        old = metadata | {weight: b"old", "EMPTY": b""}
        new = metadata | {weight: b"new" * (1 << 20), "EMPTY": b""}
        cuts = ("empty-file-publish", "part-size", "part-write", "journal-publish", "weights-publish",
                "manifest-publish", "lock-link", "before-swap", "after-swap", "during-cleanup")
        for cut in cuts:
            with self.subTest(cut=cut):
                home = self.root / cut
                model = self.install(home, old, self.local)
                before = snapshot(model)
                self.hub.offer(NEW, new)
                self.hub.short_range = f"{RESOLVE}{NEW}/{weight}" if cut == "journal-publish" else None
                try:
                    result = self.hub.cli(home, DYLD_INSERT_LIBRARIES=str(shim), KAPITSA_REPAIR_CUT=cut)
                finally:
                    self.hub.short_range = None
                self.assertEqual(result.returncode, -signal.SIGKILL, result.stderr)
                self.assertIn(f"repair-cut={cut}", result.stderr)
                stage, = model.parent.glob(".kapitsa-pin-repair.*")
                if cut in ("after-swap", "during-cleanup"):
                    self.assert_install(snapshot(model), NEW, new, self.local)
                    self.assert_ok(self.hub.cli(home, "rm", REPO))
                    self.assertFalse(model.exists())
                else:
                    self.assertEqual(snapshot(model), before)
                    self.assert_ok(self.hub.cli(home))
                    self.assert_install(snapshot(model), NEW, new, self.local)
                self.assertFalse(stage.exists())

    def test_shared_store_remove_refuses_during_refresh(self):
        self.install_old()
        before = snapshot(self.model)
        other = self.root / "other-home"
        other.mkdir()
        (other / "models").symlink_to(self.model.parent, target_is_directory=True)
        entered, resume = threading.Event(), threading.Event()

        def pause(url, span):
            if span and url == f"{RESOLVE}{NEW}/{self.shard}":
                entered.set()
                resume.wait(12)

        self.hub.offer(NEW, self.new)
        self.hub.on_request = pause
        with self.hub.cli(self.home, live=True) as active:
            try:
                self.assertTrue(entered.wait(10), "refresh never requested the new shard")
                result = self.hub.cli(other, "rm", REPO)
                self.assertNotEqual(result.returncode, 0, result.stderr)
                self.assertIn("Another kapitsa is using", result.stderr)
                self.assertEqual(snapshot(self.model), before)
            finally:
                resume.set()
                _, stderr = active.communicate(timeout=15)
            self.assertEqual(active.returncode, 0, stderr)
        self.assert_install(snapshot(self.model), NEW, self.new, self.local)

    def test_serve_refreshes_before_preload_refusal(self):
        config = {"config.json": json.dumps(CONFIG | {"causal": False}).encode()}
        self.install_old(self.old | config)
        incoming = self.new | config
        self.hub.offer(NEW, incoming)
        result = self.hub.cli(self.home, "serve", "--private", "--port", port(), "--model", REPO)
        self.assertEqual(result.returncode, 2, result.stderr)
        self.assertIn("is a noncausal (bidirectional) model", result.stderr)
        self.assert_install(snapshot(self.model), NEW, incoming, self.local)

if __name__ == "__main__":
    if len(sys.argv) > 1:
        KAPITSA = sys.argv.pop(1)
    unittest.main(verbosity=2)
