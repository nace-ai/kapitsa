"""Resume an installed pin's repair after a kill or failed transfer, on loopback."""
import hashlib
import http.server
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import threading


PIN = "test/resume@refs/pr/123"
WEIGHT = "model.safetensors"
PART = WEIGHT + ".part"
JOURNAL = PART + ".json"
MANIFEST = ".kapitsa/manifest.json"
SIZE = 2 << 20
OLD = b"A" * SIZE
NEW = b"B" * (1 << 20) + b"C" * (1 << 20)
DIGEST = hashlib.sha256(NEW).hexdigest()


def _copy_home(source, target):
    # Preserve links inside the copy, without sharing inodes with the subject.
    copied = {}

    def copy_file(src, dst):
        st = os.stat(src)
        key = (st.st_dev, st.st_ino)
        if key in copied:
            os.link(copied[key], dst)
        else:
            shutil.copy2(src, dst)
            if st.st_nlink > 1:
                copied[key] = dst
        return dst

    shutil.copytree(source, target, symlinks=True, copy_function=copy_file)


def _read(path):
    return path.read_bytes() if path.is_file() else None


def _staged(home, model):
    return {p.relative_to(home): p.read_bytes()
            for parts in (home / "models").glob("**/.kapitsa/parts")
            if parts != model / ".kapitsa/parts"
            for name in (PART, JOURNAL) if (p := parts / name).is_file()}


def _json(raw):
    try:
        return json.loads(raw) if raw is not None else None
    except ValueError:
        return None


def check_repair_resume(exe, root, shim, check):
    exe, root, shim = (Path(p).resolve() for p in (exe, root, shim))
    config = b'{"model_type":"qwen3_5","linear_num_value_heads":1,"num_hidden_layers":1}'
    common = {"config.json": config, "tokenizer.json": b"fixture tokenizer"}
    # v1 needs a missing file to force a repair. Leave it out of v2 so the
    # weight is the only transfer that can hit the journal checkpoint.
    files = {"v1": {**common, "README.md": b"documentation", WEIGHT: OLD},
             "v2": {**common, WEIGHT: NEW}}
    listings = {rev: json.dumps({"sha": rev, "siblings": [
        {"rfilename": name, "size": len(content),
         "lfs": {"sha256": hashlib.sha256(content).hexdigest()}}
        for name, content in data.items()]}).encode() for rev, data in files.items()}
    offer = ("v1", 0)
    ranges = []

    class Hub(http.server.BaseHTTPRequestHandler):
        def log_message(self, *_):
            pass

        def do_GET(self):
            rev, prefix = offer
            base = f"/test/resume/resolve/{rev}/"
            if self.path == "/api/models/test/resume/revision/refs%2Fpr%2F123?blobs=true":
                data, is_weight = listings[rev], False
            elif self.path.startswith(base) and (name := self.path[len(base):]) in files[rev]:
                data, is_weight = files[rev][name], name == WEIGHT
            else:
                self.send_error(404)
                return
            span = self.headers.get("Range")
            if is_weight:
                ranges.append(span)
                if prefix and (len(ranges) != 1 or span != f"bytes=0-{SIZE - 1}"):
                    self.send_error(404)
                    return
            if span:
                start, end = map(int, span.removeprefix("bytes=").split("-"))
                if is_weight and prefix:
                    # A complete short 206 makes the delivered prefix independent
                    # of how NSURLSession batches a body cut short by EOF.
                    end = prefix - 1
                self.send_response(206)
                self.send_header("Content-Range", f"bytes {start}-{end}/{len(data)}")
                data = data[start:end + 1]
            else:
                self.send_response(200)
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            try:
                self.wfile.write(data)
            except (BrokenPipeError, ConnectionResetError):
                pass

    with http.server.ThreadingHTTPServer(("127.0.0.1", 0), Hub) as server:
        worker = threading.Thread(target=server.serve_forever)
        worker.start()
        try:
            def cli(home, *args, cut=False):
                env = dict(HOME=str(home), KAPITSA_HOME=str(home),
                           HF_ENDPOINT=f"http://127.0.0.1:{server.server_port}",
                           HF_HOME=str(home / "hf"), HF_TOKEN_PATH=str(home / "no-token"),
                           NO_PROXY="127.0.0.1", KAPITSA_NO_AUTO_UPDATE="1", KAPITSA_NO_PROMPT="1", NI_LOG="0")
                if cut:
                    env.update(DYLD_INSERT_LIBRARIES=str(shim), KAPITSA_REPAIR_CUT="journal-publish")
                ranges.clear()
                return subprocess.run([exe, *args], env=env, capture_output=True, text=True, timeout=30)

            for cut, prefix in ((True, 490012), (False, 163372)):
                case = "killed repair" if cut else "failed repair"
                home = root / ("repair-resume-killed" if cut else "repair-resume-failed")
                offer = ("v1", 0)
                installed = cli(home, "pull", PIN)
                manifests = list((home / "models").glob(f"*/{MANIFEST}"))
                if installed.returncode != 0 or len(manifests) != 1:
                    check(f"{case}: fixture installs v1", False, installed.stderr)
                    continue
                manifest = manifests[0]
                model = manifest.parent.parent
                old_manifest = manifest.read_bytes()
                (model / "README.md").unlink()

                offer = ("v2", prefix)
                stopped = cli(home, "pull", PIN, cut=cut)
                gap = f"bytes={prefix}-{SIZE - 1}"
                interruptions = [f"bytes=0-{SIZE - 1}", gap]
                interrupted = (stopped.returncode == -signal.SIGKILL and "repair-cut=journal-publish" in stopped.stderr
                               if cut else stopped.returncode > 0 and "HTTP 404" in stopped.stderr)
                unchanged = _read(manifest) == old_manifest and _read(model / WEIGHT) == OLD
                check(f"{case}: stops after {prefix} bytes and preserves installed manifest and weight",
                      interrupted and ranges == interruptions and unchanged,
                      f"exit={stopped.returncode}; ranges={ranges!r}; expected={interruptions!r}; "
                      f"installed unchanged={unchanged}\n{stopped.stderr}")
                before = _staged(home, model)
                journals = {p: _json(raw) for p, raw in before.items() if p.name == JOURNAL}
                check(f"{case}: staged part and journal retain {prefix} bytes",
                      len(before) == 2 and len(journals) == 1
                      and all(record == {"id": DIGEST, "size": SIZE, "done": [[0, prefix]]}
                              and len(part := before.get(p.with_suffix(""), b"")) == SIZE
                              and part[:prefix] == NEW[:prefix] for p, record in journals.items()),
                      f"ranges={ranges!r}; journals={journals!r}; staged files={list(before)!r}")

                def resume(resume_home, label):
                    done = cli(resume_home, "pull", PIN)
                    final = resume_home / model.relative_to(home)
                    record = _json(_read(final / MANIFEST))
                    check(f"{case}: {label} requests only {gap} and installs v2",
                          done.returncode == 0 and ranges == [gap] and _read(final / WEIGHT) == NEW
                          and isinstance(record, dict) and record.get("commit") == "v2",
                          f"exit={done.returncode}; requested={ranges!r}; expected={[gap]!r}\n{done.stderr}")

                offer = ("v2", 0)
                if cut:
                    control = root / "repair-resume-control"
                    _copy_home(home, control)
                    resume(control, "direct pull of the copied home")
                    listed = cli(home, "list", "--json")
                    after = _staged(home, model)
                    check(f"{case}: list preserves the installed files and both staged files",
                          listed.returncode == 0 and bool(before) and after == before
                          and _read(manifest) == old_manifest and _read(model / WEIGHT) == OLD,
                          f"exit={listed.returncode}; staged before={list(before)!r}; "
                          f"staged after={list(after)!r}\n{listed.stderr}")
                resume(home, "pull after list" if cut else "retry")
        finally:
            server.shutdown()
            worker.join()
