#!/usr/bin/env python3
"""Real pull/resume against a local Hub; tiny files, no model load or external network."""
import fcntl
import hashlib
import http.server
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import tempfile
import threading


def download_checks(kapitsa, check):
    config = json.dumps({"model_type": "qwen3_5", "linear_num_value_heads": 1,
                         "num_hidden_layers": 1}).encode()
    files = {"config.json": config, "model.safetensors": b"new weights",
             "README.md": b"new metadata", "tokenizer.json": b"unchanged",
             "NOTICE": b"no digest"}

    def blob(data):
        return hashlib.sha1(b"blob " + str(len(data)).encode() + b"\0" + data).hexdigest()

    def make_listing(sha, file_map, extra):
        entries = []
        for name, data in [*file_map.items(), *extra]:
            entry = {"rfilename": name, "size": len(data)}
            if name.endswith(".safetensors"):
                entry["lfs"] = {"sha256": hashlib.sha256(data).hexdigest()}
            elif name != "NOTICE":
                entry["blobId"] = blob(data)
            entries.append(entry)
        return {"sha": sha, "siblings": entries}

    class Hub(http.server.BaseHTTPRequestHandler):
        def log_message(self, *_):
            pass

        def do_GET(self):
            self.server.requests.append((self.path, self.headers.get("Range")))
            if self.server.unavailable:
                self.send_error(404)
                return
            if self.path in ("/api/models/test/resume/revision/main?blobs=true",
                             "/api/models/test/resume/revision/refs%2Fpr%2F123?blobs=true"):
                data = json.dumps(make_listing(self.server.commit, self.server.files,
                                               self.server.extra_siblings)).encode()
            elif self.path.startswith(f"/test/resume/resolve/{self.server.commit}/"):
                name = self.path.rsplit("/", 1)[1]
                if name not in self.server.files or name in self.server.missing_files:
                    self.send_error(404)
                    return
                data = self.server.files[name]
                if self.server.corrupt and name == "model.safetensors":
                    data = b"bad weights"
            else:
                self.send_error(404)
                return
            status = 200
            content_range = None
            if span := self.headers.get("Range"):
                first, last = map(int, span.removeprefix("bytes=").split("-"))
                content_range = f"bytes {first}-{last}/{len(data)}"
                data = data[first:last + 1]
                status = 206
            self.send_response(status)
            self.send_header("Content-Length", str(len(data)))
            if content_range:
                self.send_header("Content-Range", content_range)
            self.end_headers()
            self.wfile.write(data)

    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Hub)
    server.requests = []
    server.unavailable = False
    server.corrupt = False
    server.commit, server.files = "fixture-revision", files
    server.missing_files = set()
    server.extra_siblings = []
    thread = threading.Thread(target=server.serve_forever)
    thread.start()
    try:
        with tempfile.TemporaryDirectory(prefix="kapitsa-pull-") as tmp:
            root = Path(tmp)
            # Neither the user's Hub credentials nor their file caches reach this fixture.
            env = dict(os.environ, HF_ENDPOINT=f"http://127.0.0.1:{server.server_port}",
                       HF_HOME=str(root / "hf"), HF_HUB_CACHE=str(root / "hf" / "hub"),
                       HUGGINGFACE_HUB_CACHE=str(root / "hf" / "hub"), HF_TOKEN="",
                       HUGGING_FACE_HUB_TOKEN="", HF_TOKEN_PATH=str(root / "no-token"),
                       KAPITSA_NO_AUTO_UPDATE="1", KAPITSA_NO_PROMPT="1", NI_LOG="0")

            def pull(home, model_ref="test/resume", *, flags=(), command="pull", **settings):
                return subprocess.run([kapitsa, command, *flags, model_ref],
                                      env=dict(env, KAPITSA_HOME=str(home), **settings),
                                      capture_output=True, text=True, timeout=30)

            revision_home = root / "revision"
            result = pull(revision_home, "test/resume@refs/pr/123")
            downloaded = list((revision_home / "models").glob("*/model.safetensors"))
            check("pull: a revision with slashes is one URL segment",
                  result.returncode == 0 and len(downloaded) == 1
                  and downloaded[0].read_bytes() == files["model.safetensors"], result.stderr)

            home = root / "adopt"
            model = home / "models" / "test--resume"
            model.mkdir(parents=True)
            old = dict(files, **{"model.safetensors": b"old weights", "README.md": b"old metadata",
                                 "NOTICE": b"old notes"})
            for name, data in old.items():
                (model / name).write_bytes(data)
            kept = {name: (model / name).stat().st_mtime_ns for name in ("config.json", "tokenizer.json", "NOTICE")}
            manifest = model / ".kapitsa" / "manifest.json"
            server.unavailable = True
            failed = pull(home)
            check("pull: failed adoption keeps old files and leaves no complete manifest",
                  failed.returncode != 0 and not (model / ".kapitsa").exists()
                  and all((model / name).read_bytes() == data for name, data in old.items()), failed.stderr)
            server.unavailable = False
            server.requests.clear()
            resumed = pull(home)
            check("pull: retry of failed adoption completes", resumed.returncode == 0 and manifest.exists(), resumed.stderr)
            for name in ("model.safetensors", "README.md"):
                check(f"pull: retry replaces same-size stale {name} using its digest",
                      (model / name).read_bytes() == files[name])
                check(f"pull: retry actually fetches stale {name}",
                      any(path.endswith("/" + name) and span for path, span in server.requests))
            check("pull: matching files and size-only files are retained without range downloads",
                  all((model / name).read_bytes() == old[name] and (model / name).stat().st_mtime_ns == stamp
                      for name, stamp in kept.items())
                  and not any(path.rsplit("/", 1)[-1] in kept and span for path, span in server.requests))
            server.unavailable = True
            server.requests.clear()
            completed = pull(home)
            check("pull: a completed manifest is still reused when the Hub listing fails",
                  completed.returncode == 0
                  and server.requests == [("/api/models/test/resume/revision/main?blobs=true", None)], completed.stderr)

            # A failed transfer can also leave verified final files but no manifest.
            home = root / "transfer"
            model = home / "models" / "test--resume"
            manifest = model / ".kapitsa" / "manifest.json"
            server.unavailable = False
            server.corrupt = True
            bad = pull(home)
            check("pull: a bad downloaded digest cannot publish a complete manifest",
                  bad.returncode != 0 and "checksum mismatch" in bad.stderr and not manifest.exists(), bad.stderr)
            server.corrupt = False
            retry = pull(home)
            check("pull: a failed transfer resumes to the complete requested bytes",
                  retry.returncode == 0 and manifest.exists()
                  and all((model / name).read_bytes() == data for name, data in files.items()), retry.stderr)

            name = "model.safetensors"
            data = files[name]
            size = len(data)
            identity = hashlib.sha256(data).hexdigest()
            cases = [
                ("end past file", [[0, size + 1]]),
                ("negative end", [[0, -1]]),
                ("maximum end", [[0, 2**64 - 1]]),
                ("negative start", [[-1, size]]),
                ("fractional end", [[0, size + 0.5]]),
                ("boolean start", [[False, size]]),
                ("extra endpoint", [[0, size, size]]),
                ("object instead of list", {"range": [0, size]}),
                ("valid then invalid", [[0, 4], [4, size + 1]]),
                ("reversed range", [[0, 4], [size, 4]]),
                ("empty range", [[0, 4], [4, 4]]),
            ]
            for label, ranges in cases:
                home = root / ("invalid-" + label.replace(" ", "-"))
                model = home / "models" / "test--resume"
                parts = model / ".kapitsa" / "parts"
                parts.mkdir(parents=True)
                for other, content in files.items():
                    if other != name:
                        (model / other).write_bytes(content)
                (parts / (name + ".part")).write_bytes(b"?" * size)
                (parts / (name + ".part.json")).write_text(json.dumps(
                    {"id": identity, "size": size, "done": ranges}))
                server.requests.clear()
                result = pull(home)
                final = model / name
                completed = (model / ".kapitsa" / "manifest.json").exists()
                detail = f"exit={result.returncode}, final={final.exists()}, manifest={completed}\n{result.stderr}"
                check(f"pull: invalid resume state ({label}) restarts the entire file",
                      result.returncode == 0 and final.exists() and final.read_bytes() == data
                      and (model / ".kapitsa" / "manifest.json").exists()
                      and any(path.endswith("/" + name) and span == f"bytes=0-{size - 1}"
                              for path, span in server.requests),
                      detail)

            # Valid ranges may overlap or arrive out of order; only their gaps need fetching.
            for label, ranges, spans in [
                ("prefix", [[0, 4]], [f"bytes=4-{size - 1}"]),
                ("overlap", [[2, 4], [0, 3], [7, size]], ["bytes=4-6"]),
                ("complete", [[0, size]], []),
            ]:
                home = root / ("valid-" + label)
                model = home / "models" / "test--resume"
                parts = model / ".kapitsa" / "parts"
                parts.mkdir(parents=True)
                for other, content in files.items():
                    if other != name:
                        (model / other).write_bytes(content)
                partial = bytearray(b"?" * size)
                for first, last in ranges:
                    partial[first:last] = data[first:last]
                (parts / (name + ".part")).write_bytes(partial)
                (parts / (name + ".part.json")).write_text(json.dumps(
                    {"id": identity, "size": size, "done": ranges}))
                server.requests.clear()
                result = pull(home)
                final = model / name
                fetched = [span for path, span in server.requests if path.endswith("/" + name) and span]
                check(f"pull: valid resume state ({label}) fetches only missing bytes",
                      result.returncode == 0 and final.exists() and final.read_bytes() == data
                      and fetched == spans, result.stderr)

            server.unavailable = True
            revisions = ("refs/pr/123", "refs-pr-123")
            for saved, requested in (revisions, revisions[::-1]):
                home = root / ("legacy-" + saved.replace("/", "_"))
                legacy = home / "models" / "test--resume@refs-pr-123"
                meta = legacy / ".kapitsa" / "manifest.json"
                meta.parent.mkdir(parents=True)
                data = saved.encode()
                (legacy / "model.safetensors").write_bytes(data)
                meta.write_text(json.dumps({"repo": "test/resume", "revision": saved,
                                            "files": [{"path": "model.safetensors", "size": len(data)}]}))
                server.requests.clear()
                def pull_revision(ref):
                    return subprocess.run([kapitsa, "pull", "test/resume@" + ref],
                                          env=dict(env, KAPITSA_HOME=str(home)), capture_output=True, text=True, timeout=30)
                exact = pull_revision(saved)
                check("pull: reuse the matching legacy revision " + saved,
                      exact.returncode == 0 and not server.requests, exact.stderr)
                other = pull_revision(requested)
                check("pull: a different ref cannot reuse the legacy revision " + saved,
                      other.returncode != 0 and server.requests and (legacy / "model.safetensors").read_bytes() == data
                      and json.loads(meta.read_bytes())["revision"] == saved, other.stderr)
            shim = root / "hub-swap-interrupt.dylib"
            subprocess.run(["cc", "-dynamiclib", str(Path(__file__).with_name("hub_swap_interrupt.c")), "-o", str(shim)], check=True)
            storage_checks(root, server, pull, config, shim, check)
            refresh_checks(root, server, pull, config, shim, check)
    finally:
        server.shutdown()
        server.server_close()
        thread.join()


def snapshot(model):
    return {p.relative_to(model).as_posix(): p.read_bytes() for p in model.rglob('*') if p.is_file()}

def storage_checks(root, server, pull, config, shim, check):
    old = {'config.json': config, 'tokenizer.json': b'tokens-v1', 'model.safetensors': b'old weights', 'README.md': b'unchanged'}
    new = dict(old, **{'tokenizer.json': b'tokens-v2', 'model.safetensors': b'new weights', 'added.txt': b'added'})
    manifest_rel = '.kapitsa/manifest.json'
    pinned_ref = 'test/resume@refs/pr/123'

    def offer(commit, files, missing=()):
        server.unavailable = server.corrupt = False
        server.commit, server.files = commit, files
        server.missing_files = set(missing)
        server.requests.clear()

    def slot(home):
        return home / 'models/test--resume'

    def install(home, files=old, ref='test/resume'):
        offer('review-old', files)
        r = pull(home, ref)
        assert r.returncode == 0, r.stderr

    def has(model, commit, files):
        current = snapshot(model)
        data = current.pop(manifest_rel, None)
        return (data is not None and json.loads(data)['commit'] == commit
                and {n: b for n,b in current.items() if not n.startswith('.kapitsa/')} == files)

    for complete in (True, False):
        home = root / f'foreign-{complete}'
        model = slot(home)
        manifest = model / manifest_rel
        manifest.parent.mkdir(parents=True)
        for n,b in old.items(): (model / n).write_bytes(b)
        items = old if complete else dict(old, **{'missing-model-sidecar': b'absent'})
        manifest.write_text(json.dumps({'name': 'test--resume', 'repo': '', 'revision': '', 'commit': '', 'variant': 'gguf', 'quant': 'converted from GGUF', 'gguf': {}, 'files': [{'path': n, 'size': len(b)} for n,b in items.items()], 'companions': [], 'total_bytes': sum(map(len, items.values()))}))
        before = snapshot(model)
        offer('review-new', new, ('model.safetensors',))
        r = pull(home)
        check(f"foreign GGUF {'complete' if complete else 'incomplete'}", r.returncode != 0 and 'manifest does not identify' in r.stderr and not server.requests and snapshot(model) == before)

    home = root / 'redirected-stage'
    install(home)
    model = slot(home)
    before = snapshot(model)
    other = home / 'models/other-local-model' / model.name
    other.mkdir(parents=True)
    (other / 'notes.txt').write_bytes(b'keep')
    (home / 'models/.kapitsa-hub/stages').symlink_to(other.parent, target_is_directory=True)
    offer('review-new', new)
    r = pull(home)
    check('redirected stages parent leaves both folders intact', r.returncode != 0 and 'redirected or foreign Kapitsa metadata' in r.stderr and not server.requests and snapshot(model) == before and (other / 'notes.txt').read_bytes() == b'keep')

    home = root / 'incomplete-hub'
    install(home)
    model = slot(home)
    (model / 'README.md').unlink()
    before = snapshot(model)
    offer('review-new', new, ('model.safetensors',))
    r = pull(home)
    check('incomplete unpinned Hub repair preserves all existing bytes after 404', r.returncode != 0 and any(p.endswith('/model.safetensors') and span for p,span in server.requests) and snapshot(model) == before)

    home = root / 'mixed-store'
    install(home, ref=pinned_ref)
    pinned = next((home / 'models').glob('test--resume@*'))
    pin_before = snapshot(pinned)
    install(home)
    model = slot(home)
    offer('review-new', new)
    refresh = pull(home)
    server.unavailable = True
    server.requests.clear()
    pin_reuse = pull(home, pinned_ref)
    check('unpinned refresh leaves adjacent intact pin byte-identical and reusable offline', refresh.returncode == 0 and has(model, 'review-new', new) and pin_reuse.returncode == 0 and not server.requests and snapshot(pinned) == pin_before)
    (pinned / 'README.md').unlink()
    before = snapshot(pinned)
    unpinned_before = snapshot(model)
    offer('review-new', new, ('model.safetensors',))
    r = pull(home, pinned_ref)
    contacted = any(p.endswith('/model.safetensors') and span for p,span in server.requests)
    lost = sorted(before.keys() - snapshot(pinned).keys())
    check('failed explicit-pin repair preserves old manifest and surviving files', r.returncode != 0 and contacted and snapshot(pinned) == before, f'exit={r.returncode}; weight range requested={contacted}; deleted={lost}')
    check('failed explicit-pin repair leaves adjacent unpinned bytes unchanged', snapshot(model) == unpinned_before)

    home = root / 'shard-index-removed'
    first = 'model-00001-of-00002.safetensors'
    last = 'model-00002-of-00002.safetensors'
    index = 'model.safetensors.index.json'
    full = {'config.json': config, 'tokenizer.json': old['tokenizer.json'], first: b'shard one', last: b'shard two', index: json.dumps({'weight_map': {'a': first, 'b': last}}).encode()}
    install(home, full)
    model = slot(home)
    before = snapshot(model)
    partial = {k:v for k,v in full.items() if k not in (index, last)}
    offer('review-missing-shard', partial)
    r = pull(home)
    replaced = has(model, 'review-missing-shard', partial)
    check('unpinned refresh refuses missing numbered weight shard even when incoming index is absent', r.returncode != 0 and snapshot(model) == before, f'exit={r.returncode}; incomplete snapshot installed={replaced}; old index or shard present={any((model/n).exists() for n in (index,last))}')

    local = {'review-local.txt': b'keep this'}
    cuts = ('marker-publish', 'part-size', 'part-write', 'parts-journal-publish', 'config.json', 'README.md', 'model.safetensors', 'tokenizer.json', 'added.txt', 'manifest-publish', 'marker-remove', 'local-file-preserve', 'before-swap', 'after-swap')
    for cut in cuts:
        home = root / f'crash-{cut}'
        install(home)
        model = slot(home)
        for n,b in local.items(): (model/n).write_bytes(b)
        offer('review-new', new, ('model.safetensors',) if cut == 'parts-journal-publish' else ())
        r = pull(home, DYLD_INSERT_LIBRARIES=str(shim), REVIEW_CRASH_AT=cut)
        expected_commit, expected = ('review-new', new) if cut == 'after-swap' else ('review-old', old)
        immediate = has(model, expected_commit, dict(expected, **local))
        server.unavailable = True
        offline = pull(home)
        offline_ok = offline.returncode == 0 and has(model, expected_commit, dict(expected, **local))
        offer('review-new', new)
        retry = pull(home)
        retry_ok = retry.returncode == 0 and has(model, 'review-new', dict(new, **local))
        hit = r.returncode == -signal.SIGKILL and f'review-crash-at={cut}' in r.stderr
        check(f'SIGKILL {cut}', hit and immediate and offline_ok and retry_ok, f'hit={hit}; immediate={immediate}; offline={offline_ok}; retry={retry_ok}; revision={expected_commit}')


def refresh_checks(root, server, pull, config, shim, check):
    server.missing_files.clear()
    v1 = {"config.json": config, "model.safetensors": b"weights v1!", "NOTICE": b"aa",
          "tokenizer.json": b"tokens-v1", "README.md": b"old notes", "old.txt": b"drop me"}
    v2 = dict(v1, NOTICE=b"bb", **{"model.safetensors": b"weights v2!", "tokenizer.json": b"tokens-v2", "added.txt": b"new file"})
    v2["README.MD"] = v2.pop("README.md")
    del v2["old.txt"]

    def has_revision(model, revision, files):
        manifest = model / ".kapitsa" / "manifest.json"
        return (manifest.exists() and json.loads(manifest.read_bytes())["commit"] == revision
                and {p.name: p.read_bytes() for p in model.iterdir() if p.name != ".kapitsa"} == files)

    def start(label, files=v1, home=None):
        home = root / label if home is None else home
        model = home / "models" / "test--resume"
        server.unavailable, server.corrupt, server.commit, server.files = False, False, "commit-v1", files
        result = pull(home)
        assert result.returncode == 0 and has_revision(model, "commit-v1", files), result.stderr
        return home, model

    def offer(files=v2):
        server.commit, server.files = "commit-v2", files
        server.requests.clear()

    def ranges():
        return {path.rsplit("/", 1)[-1] for path, span in server.requests if span}

    def offline(home, model, revision, files):
        server.unavailable = True
        server.requests.clear()
        dry = pull(home, flags=("--dry-run", "--json"))
        dry_offline = not server.requests
        result = pull(home)
        return (dry.returncode == 0 and json.loads(dry.stdout)["downloaded"] and dry_offline
                and result.returncode == 0 and not ranges() and has_revision(model, revision, files))

    for foreign in (True, False):
        home, model = start(f"incomplete-{foreign}")
        manifest = model / ".kapitsa/manifest.json"
        if foreign:
            imported = json.loads(manifest.read_bytes())
            imported.update(repo="", revision="", commit="", variant="gguf", gguf={})
            manifest.write_text(json.dumps(imported))
        (model / "old.txt").unlink()
        paths = [manifest, *(model / name for name in v1 if name != "old.txt")]
        before = {p: p.read_bytes() for p in paths}
        offer()
        server.missing_files = {"model.safetensors"}
        result = pull(home)
        server.missing_files.clear()
        changed = [p.name for p, data in before.items() if not p.exists() or p.read_bytes() != data]
        check(f"pull: failed transfer preserves incomplete {'GGUF import' if foreign else 'Hub install'}",
              result.returncode != 0 and not changed and (not foreign or not server.requests), f"changed={changed}")

    home, model = start("missing-shard")
    index = {"weight_map": {"a": "model.safetensors", "b": "model-00002-of-00002.safetensors"}}
    offer(dict(v2, **{"model.safetensors.index.json": json.dumps(index).encode()}))
    result = pull(home)
    check("pull: an incomplete weight index leaves v1 intact",
          result.returncode != 0 and "missing or invalid weight shard" in result.stderr and has_revision(model, "commit-v1", v1), result.stderr)

    home, model = start("refresh")
    insensitive = (model / "README.MD").exists()
    offer()
    result = pull(home)
    expected_ranges = {"model.safetensors", "tokenizer.json", "NOTICE", "added.txt"} | (set() if insensitive else {"README.MD"})
    check("pull: new Hub commit refreshes changed, added, dropped, case-renamed and unhashed files",
          result.returncode == 0 and has_revision(model, "commit-v2", v2) and ranges() == expected_ranges, result.stdout + result.stderr)
    server.requests.clear()
    result = pull(home)
    check("pull: unchanged Hub head makes only the listing request",
          result.returncode == 0 and server.requests == [("/api/models/test/resume/revision/main?blobs=true", None)], str(server.requests))
    for fault in ("404", "checksum"):
        home, model = start(f"failed-refresh-{fault}")
        offer()
        server.missing_files, server.corrupt = ({"model.safetensors"} if fault == "404" else set()), (fault == "checksum")
        result = pull(home)
        check(f"pull: failed {fault} transfer leaves v1 complete offline",
              result.returncode != 0 and offline(home, model, "commit-v1", v1), result.stdout + result.stderr)
        server.missing_files.clear()
    template = b"{{ messages[0].content }}"
    home, model = start("local-additions")
    (model / "chat_template.jinja").write_bytes(template)
    drafter = model / "dflash2/model.safetensors"
    drafter.parent.mkdir(); drafter.write_bytes(b"local drafter")
    alias = model / "local-drafter.safetensors"
    alias.symlink_to(drafter.relative_to(model))
    offer()
    result = pull(home)
    installed = json.loads((model / ".kapitsa/manifest.json").read_bytes())
    check("pull: refresh preserves local template and drafter without making them Hub-managed",
          result.returncode == 0 and installed["commit"] == "commit-v2" and (model / "chat_template.jinja").read_bytes() == template
          and drafter.read_bytes() == b"local drafter" and alias.is_symlink() and alias.read_bytes() == b"local drafter"
          and {"chat_template.jinja", "dflash2/model.safetensors"}.isdisjoint(f["path"] for f in installed["files"]), result.stderr)
    home, model = start("local-name-collision")
    (model / "added.txt").write_bytes(b"local notes")
    offer(); result = pull(home)
    check("pull: the Hub cannot overwrite a local addition",
          result.returncode != 0 and "local name added.txt" in result.stderr
          and offline(home, model, "commit-v1", dict(v1, **{"added.txt": b"local notes"})), result.stderr)
    with_template = dict(v1, **{"chat_template.jinja": template})
    for label, new_config in (("no-source", {}), ("no-embedded-template", {"tokenizer_config.json": b"{}"})):
        home, model = start(label, with_template)
        offer(dict(v2, **new_config)); result = pull(home)
        check(f"pull: {label} cannot replace the only chat template",
              result.returncode != 0 and "chat template" in result.stderr and offline(home, model, "commit-v1", with_template), result.stderr)
    home, model = start("embedded-template", with_template)
    embedded = dict(v2, **{"tokenizer_config.json": json.dumps({"chat_template": template.decode()}).encode()})
    offer(embedded); result = pull(home)
    check("pull: an embedded chat template can replace a standalone template", result.returncode == 0 and has_revision(model, "commit-v2", embedded), result.stderr)
    refresh_meta, refresh_stage, refresh_lock = (lambda m: m.parent / ".kapitsa-hub"), (lambda m: m.parent / ".kapitsa-hub/stages" / m.name), (lambda m: m.parent / ".kapitsa-hub/locks" / m.name)
    for redirect in ("stages", "stages/test--resume/.kapitsa", "stages/test--resume/.kapitsa/parts"):
        home, model = start("redirect-" + redirect.replace("/", "-"))
        target, decoy = refresh_meta(model) / redirect, home / "local"
        target.parent.mkdir(parents=True, exist_ok=True); decoy.mkdir()
        (decoy / "weights").write_bytes(b"local weights")
        target.symlink_to(decoy, target_is_directory=True)
        offer(); result = pull(home)
        check(f"pull: redirected {redirect} is rejected before any Hub request or cleanup",
              result.returncode != 0 and not server.requests and target.is_symlink()
              and (decoy / "weights").read_bytes() == b"local weights" and has_revision(model, "commit-v1", v1), result.stderr)

    def interrupted_swap(name, home=None):
        home, model = start("recover-stage-" + name, home=home)
        offer()
        result = pull(home, DYLD_INSERT_LIBRARIES=str(shim), REVIEW_CRASH_AT="after-swap")
        stage = refresh_stage(model)
        assert result.returncode == -signal.SIGKILL and has_revision(stage, "commit-v1", v1), result.stderr
        return home, model, stage
    home, model, stage = interrupted_swap("offline-pull")
    check("pull: offline reuse reclaims the exchanged old weights", offline(home, model, "commit-v2", v2) and not stage.exists())
    # Lock selection before the first install and across an atomic directory exchange.
    home = root / "lock-lifecycle"; model = home / "models/test--resume"; lock = refresh_lock(model); lock.parent.mkdir(parents=True)
    server.unavailable, server.corrupt, server.commit, server.files = False, False, "commit-v1", v1
    with lock.open("a+") as fd:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        blocked_first, pre_lock_stat = pull(home), os.fstat(fd.fileno())
    check("pull: pre-install lock blocks first download without creating model folder",
          blocked_first.returncode != 0 and "Another kapitsa" in blocked_first.stderr and not model.exists(), blocked_first.stderr)
    first_ok = pull(home); v1_ino, same_after_first = model.stat().st_ino, lock.exists() and os.path.samestat(pre_lock_stat, lock.stat())
    offer(); swap_ok = pull(home); v2_ino, same_after_swap = model.stat().st_ino, lock.exists() and os.path.samestat(pre_lock_stat, lock.stat())
    with lock.open("r+") as fd:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB); blocked_after_swap = pull(home, command="rm")
    check("pull: slot lock survives first install and directory exchange despite model inode change",
          first_ok.returncode == 0 and swap_ok.returncode == 0 and has_revision(model, "commit-v2", v2)
          and v1_ino != v2_ino and same_after_first and same_after_swap
          and blocked_after_swap.returncode != 0 and "Another kapitsa" in blocked_after_swap.stderr,
          first_ok.stderr + swap_ok.stderr + blocked_after_swap.stderr)
    for form, name in (("repo", lambda m: "test/resume"), ("folder name", lambda m: m.name), ("absolute folder", str)):
        home, model, stage = interrupted_swap(form)
        with refresh_lock(model).open("r+") as fd:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB); blocked = pull(home, name(model), command="rm")
            check(f"rm: {form} cannot delete while refresh is locked",
                  blocked.returncode != 0 and "Another kapitsa" in blocked.stderr and has_revision(model, "commit-v2", v2) and has_revision(stage, "commit-v1", v1), blocked.stderr)
        home, model, stage = interrupted_swap(form + "-unlocked"); removed = pull(home, name(model), command="rm")
        check(f"rm: {form} removes installed and hidden weights", removed.returncode == 0 and not model.exists() and not stage.exists(), removed.stderr)
        home, model, stage = interrupted_swap(form + "-stage-only"); model.rename(home / "manually-removed"); removed = pull(home, name(model), command="rm")
        check(f"rm: {form} cleans up even if only the hidden weights remain", removed.returncode == 0 and not stage.exists(), removed.stderr)
    for label in ("locks", "LOCKS", "absolute metadata directory", "absolute lock directory", "absolute stages directory",
                  "model alias of lock directory", "unrelated folder", "local locks folder", "stage alias of lock directory"):
        home, model, stage = interrupted_swap("isolated-" + label)
        lock, name, expected, other, alias = refresh_lock(model), label, 2, None, None
        if label.startswith("absolute "):
            name, expected = str({"absolute metadata directory": refresh_meta(model), "absolute lock directory": lock.parent, "absolute stages directory": stage.parent}[label]), 1
        elif label == "model alias of lock directory":
            name, alias, expected = "lock-alias", model.parent / "lock-alias", 1; alias.symlink_to(lock.parent, target_is_directory=True)
        elif label in ("unrelated folder", "local locks folder", "stage alias of lock directory"):
            name = "locks" if label == "local locks folder" else "unrelated"
            other = model.parent / name; other.mkdir(); (other / "notes.txt").write_text("local notes"); expected = 0
            if label == "stage alias of lock directory":
                alias, expected = refresh_stage(other), 1; alias.parent.mkdir(parents=True, exist_ok=True); alias.symlink_to(lock.parent, target_is_directory=True)
        with lock.open("r+") as fd:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB); assert "Another kapitsa" in pull(home, command="rm").stderr
            attempted, blocked = pull(home, name, command="rm"), pull(home, command="rm")
            check(f"rm: {label} cannot disturb another model's lock in store metadata",
                  attempted.returncode == expected and lock.exists() and os.path.samestat(os.fstat(fd.fileno()), lock.stat())
                  and lock.parent == refresh_meta(model) / "locks" and blocked.returncode != 0 and "Another kapitsa" in blocked.stderr
                  and has_revision(model, "commit-v2", v2) and has_revision(stage, "commit-v1", v1)
                  and (other is None or other.exists() == (expected != 0)) and (alias is None or alias.is_symlink()), attempted.stderr + blocked.stderr)
    # Mixed-volume APFS check (#1499): case-sensitive KAPITSA_HOME with models/ symlinked to case-insensitive APFS.
    if insensitive:
        cs_dmg, cs_mnt, attached = root / "case-sensitive.sparseimage", root / "case-sensitive-mnt", False; cs_mnt.mkdir()
        try:
            mk = subprocess.run(["hdiutil", "create", "-size", "8m", "-type", "SPARSE", "-fs", "Case-sensitive APFS", "-volname", "KapitsaHubTestCS", str(cs_dmg)], capture_output=True, text=True, timeout=30)
            attached = mk.returncode == 0 and subprocess.run(["hdiutil", "attach", "-nobrowse", "-mountpoint", str(cs_mnt), str(cs_dmg)], capture_output=True, text=True, timeout=30).returncode == 0
            if attached:
                mixed_home, real_models = cs_mnt / "home", root / "mixed-ci-models"; mixed_home.mkdir(); real_models.mkdir()
                (mixed_home / "models").symlink_to(real_models, target_is_directory=True); (mixed_home / "CaseProbe").write_text("cs")
                assert not (mixed_home / "caseprobe").exists(), "expected case-sensitive KAPITSA_HOME"
                mixed_home, mixed_model, mixed_stage = interrupted_swap("mixed-volume", home=mixed_home)
                mixed_lock, other_lock = refresh_lock(mixed_model), refresh_lock(mixed_model).with_name("other--model")
                with mixed_lock.open("r+") as fd, other_lock.open("a+") as other_fd:
                    fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB); fcntl.flock(other_fd, fcntl.LOCK_EX | fcntl.LOCK_NB); other_stat = os.fstat(other_fd.fileno())
                    for label, arg in (("repo", "test/resume"), ("lower folder", "test--resume"), ("upper folder", "TEST--RESUME"),
                                       ("home absolute upper", str(mixed_home / "models/TEST--RESUME")), ("real absolute upper", str(real_models / "TEST--RESUME"))):
                        blocked = pull(mixed_home, arg, command="rm")
                        check(f"rm (mixed-volume): {label} refuses deletion while refresh lock is held",
                              blocked.returncode != 0 and "Another kapitsa" in blocked.stderr and has_revision(mixed_model, "commit-v2", v2) and has_revision(mixed_stage, "commit-v1", v1), blocked.stderr)
                with other_lock.open("r+") as other_fd:
                    fcntl.flock(other_fd, fcntl.LOCK_EX | fcntl.LOCK_NB); removed = pull(mixed_home, "TEST--RESUME", command="rm")
                    check("rm (mixed-volume): uppercase folder cleans live and staged copy without disturbing other locks",
                          removed.returncode == 0 and not mixed_model.exists() and not mixed_stage.exists() and other_lock.exists() and os.path.samestat(other_stat, other_lock.stat()), removed.stderr)
        finally:
            if attached: subprocess.run(["hdiutil", "detach", str(cs_mnt)], capture_output=True, text=True, timeout=30)
    hard_v1 = dict(v1, **{"tokenizer.backup.json": v1["tokenizer.json"]}); hard_v2 = dict(hard_v1, **{"tokenizer.backup.json": b"new-token"})
    home, model = start("hardlinks", hard_v1); (model / "tokenizer.backup.json").unlink(); os.link(model / "tokenizer.json", model / "tokenizer.backup.json")
    alias, cache_alias = root / "runtime-tokenizer.json", root / "cache-tokenizer.json"; os.link(model / "tokenizer.backup.json", alias); cache_alias.symlink_to(model / "tokenizer.json")
    offer(hard_v2); result = pull(home)
    check("pull: two hard-linked filenames refresh independently and old file aliases still resolve",
          result.returncode == 0 and offline(home, model, "commit-v2", hard_v2) and alias.read_bytes() == v1["tokenizer.json"] and cache_alias.read_bytes() == v1["tokenizer.json"], result.stdout + result.stderr)
    home, model = start("case-collision"); collision = dict(v1, **{"Tokenizer.json": b"not-token"}); offer(collision); result = pull(home)
    if insensitive:
        check("pull: tokenizer.json and Tokenizer.json collide on the destination volume", result.returncode != 0 and not ranges() and offline(home, model, "commit-v1", v1), result.stdout + result.stderr)
    else:
        check("pull: distinct case spellings both survive on a case-sensitive volume", result.returncode == 0 and has_revision(model, "commit-v2", collision), result.stderr)
    home, model = start("exact-collision"); offer(v1); server.extra_siblings = [("tokenizer.json", b"dup-token")]; result, no_transfers = pull(home), not ranges(); server.extra_siblings = []
    check("pull: duplicate Hub filename is rejected on any volume", result.returncode != 0 and no_transfers and offline(home, model, "commit-v1", v1), result.stderr)
    fn_text = {"model_type": "qwen4_exp_text", "hidden_size": 2560, "num_hidden_layers": 48, "vocab_size": 248320, "layer_types": (["linear_attention"] * 3 + ["full_attention"]) * 12,
               "full_attention_interval": 4, "num_attention_heads": 24, "num_key_value_heads": 2, "head_dim": 256, "partial_rotary_factor": 0.25, "linear_num_key_heads": 16,
               "linear_num_value_heads": 48, "linear_key_head_dim": 128, "linear_value_head_dim": 128, "linear_conv_kernel_dim": 4, "num_experts": 512, "num_experts_per_tok": 10,
               "moe_intermediate_size": 640, "shared_expert_intermediate_size": 640, "hc_count": 4, "hc_lowrank": 320, "indexer_budget": 2048, "indexer_compress_ratio": 4,
               "indexer_head_dim": 128, "indexer_kv_heads": 1, "indexer_n_heads": 4, "max_position_embeddings": 262144, "rms_norm_eps": 1e-06, "ngram_size": 3, "heads_per_ngram": 8,
               "ngram_vocab_size_base": 20000000, "split_ngram_parts": 128, "make_ngram_vocab_size_divisible_by": 128, "ple_embed_dim": 2560, "ple_layer_ids": [2],
               "ple_conv_kernel_size": 4, "output_gate_type": "sigmoid", "eos_token_id": 248044,
               "rope_parameters": {"mrope_interleaved": True, "mrope_section": [11, 11, 10], "partial_rotary_factor": 0.25, "rope_theta": 10000000, "rope_type": "default"}}
    fn_v1 = dict(v1, **{"config.json": json.dumps({"model_type": "qwen4_exp", "text_config": fn_text}).encode(), "ngram_table.bin": b"fn-table-v1"})
    for missing, message in (("ngram_table.bin", "n-gram table"), ("tokenizer.json", "tokenizer.json"), ("model.safetensors", "safetensors weights")):
        home, model = start("missing-" + missing, fn_v1)
        candidate = {k: v for k, v in fn_v1.items() if k != missing}
        if missing == "model.safetensors": candidate["ple.safetensors"] = b"not trunk weights"
        offer(candidate); result = pull(home)
        check(f"pull: Flash-Next refresh missing {missing} keeps v1 offline",
              result.returncode != 0 and message in result.stderr and not ranges() and offline(home, model, "commit-v1", fn_v1), result.stdout + result.stderr)


def auth_checks(kapitsa, check):
    config = json.dumps({"model_type": "qwen3_5", "linear_num_value_heads": 1,
                         "num_hidden_layers": 1}).encode()
    files = {"config.json": config, "tokenizer_config.json": b"{}",
             "model.safetensors": b"fixture weights"}
    listing = json.dumps({"sha": "fixture-revision", "siblings": [
        {"rfilename": name, "size": len(data),
         "lfs": {"sha256": hashlib.sha256(data).hexdigest()}}
        for name, data in files.items()]}).encode()

    class Hub(http.server.BaseHTTPRequestHandler):
        def log_message(self, *_):
            pass

        def do_GET(self):
            authenticated = self.headers.get("Authorization") is not None
            span = self.headers.get("Range")
            self.server.requests.append((self.path, span, authenticated))
            name = self.path.rsplit("/", 1)[-1]
            denied = ((self.server.denied == "listing" and self.path.startswith("/api/"))
                      or (self.server.denied == "metadata" and name == "config.json" and not span)
                      or (self.server.denied == "chunk" and name == "tokenizer_config.json"))
            if denied and (authenticated or self.server.anonymous_status):
                self.send_error(self.server.token_status if authenticated else self.server.anonymous_status)
                return
            data = listing if self.path.startswith("/api/") else files[name]
            status = 200
            content_range = None
            if span:
                first, last = map(int, span.removeprefix("bytes=").split("-"))
                content_range = f"bytes {first}-{last}/{len(data)}"
                data = data[first:last + 1]
                status = 206
            self.send_response(status)
            self.send_header("Content-Length", str(len(data)))
            if content_range:
                self.send_header("Content-Range", content_range)
            self.end_headers()
            self.wfile.write(data)

    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Hub)
    thread = threading.Thread(target=server.serve_forever)
    thread.start()
    try:
        with tempfile.TemporaryDirectory(prefix="kapitsa-auth-") as tmp:
            root = Path(tmp)
            # A synthetic token only; never read credentials or reuse the user's cache.
            env = dict(os.environ, HF_ENDPOINT=f"http://127.0.0.1:{server.server_port}",
                       HF_HOME=str(root / "hf"), HF_HUB_CACHE=str(root / "hf" / "hub"),
                       HUGGINGFACE_HUB_CACHE=str(root / "hf" / "hub"),
                       HF_TOKEN="fixture-token", HUGGING_FACE_HUB_TOKEN="",
                       HF_TOKEN_PATH=str(root / "no-token"), KAPITSA_NO_AUTO_UPDATE="1",
                       KAPITSA_NO_PROMPT="1", NI_LOG="0")
            cases = [(stage, status, 0) for stage in ("listing", "metadata", "chunk")
                     for status in (401, 403)]
            cases += [("chunk", 403, 404), ("listing", 401, 403), ("chunk", 404, 0)]
            for i, (stage, status, anonymous_status) in enumerate(cases):
                server.requests = []
                server.denied = stage
                server.token_status = status
                server.anonymous_status = anonymous_status
                home = root / str(i)
                result = subprocess.run([kapitsa, "pull", "test/public"],
                                        env=dict(env, KAPITSA_HOME=str(home)),
                                        capture_output=True, text=True, timeout=30)
                retried = [(path, span) for path, span, auth in server.requests if not auth]
                label = f"pull: {stage} HTTP {status}"
                if not anonymous_status and status in (401, 403):
                    model = home / "models" / "test--public"
                    check(label + " retries anonymously and verifies downloaded bytes",
                          result.returncode == 0 and retried
                          and all((model / name).read_bytes() == data for name, data in files.items()),
                          result.stderr)
                    if stage in ("listing", "metadata"):
                        # These requests complete before the download workers start.
                        ranges = [auth for _, span, auth in server.requests if span]
                        check(label + " keeps subsequent file requests anonymous",
                              bool(ranges) and not any(ranges), result.stderr)
                elif anonymous_status:
                    check(label + " preserves the original error after anonymous failure",
                          result.returncode != 0 and len(retried) == 1
                          and f"(HTTP {status})" in result.stderr, result.stderr)
                    if stage == "chunk":
                        check("pull: chunk auth error links to the repo, not the filename",
                              "https://huggingface.co/test/public" in result.stderr
                              and "https://huggingface.co/tokenizer_config" not in result.stderr,
                              result.stderr)
                else:
                    check(label + " does not retry anonymously",
                          result.returncode != 0 and not retried, result.stderr)

            server.denied = "listing"
            server.token_status = 403
            server.anonymous_status = 401
            server.requests = []
            result = subprocess.run([kapitsa, "pull", "test/public"],
                                    env=dict(env, HF_TOKEN="", KAPITSA_HOME=str(root / "anonymous")),
                                    capture_output=True, text=True, timeout=30)
            check("pull: an already-anonymous auth failure is not retried",
                  result.returncode != 0 and len(server.requests) == 1
                  and not server.requests[0][2], result.stderr)

            server.denied = "none"
            server.requests = []
            result = subprocess.run([kapitsa, "pull", "test/public"],
                                    env=dict(env, KAPITSA_HOME=str(root / "authorized")),
                                    capture_output=True, text=True, timeout=30)
            check("pull: a working token stays on every request",
                  result.returncode == 0 and bool(server.requests)
                  and all(auth for _, _, auth in server.requests), result.stderr)
    finally:
        server.shutdown()
        server.server_close()
        thread.join()


def reader_lock_checks(check):
    # Check the producer-to-reader ownership boundary without starting Metal or loading a model.
    server = Path(__file__).resolve().parents[1] / "src/server"
    serve = (server / "main.cpp").read_text()
    manager = (server / "model_manager.h").read_text()
    stage = (server / "stage_cmd.cpp").read_text()
    check("serve: shared revision lock survives init and model switches",
          "startup_rev.release()" not in serve and "std::move(startup_rev)" in serve
          and "revision_ = std::move(revision)" in manager and "revision_ = std::move(rev_lock)" in manager)
    check("stage: shared revision lock survives entry to the handshake loop",
          "po.revision_lock = &startup_rev" in stage and "startup_rev.release()" not in stage
          and "cluster::run_stage(o, std::move(startup_rev));" in stage)


if __name__ == "__main__":
    failures = []

    def report(name, ok, detail=""):
        print(("PASS " if ok else "FAIL ") + name)
        if not ok:
            failures.append(name)
            if detail:
                print(detail)

    kapitsa = str(Path(sys.argv[1] if len(sys.argv) > 1 else "build/kapitsa").resolve())
    reader_lock_checks(report)
    download_checks(kapitsa, report)
    auth_checks(kapitsa, report)
    sys.exit(bool(failures))
