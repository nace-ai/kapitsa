#!/usr/bin/env python3
"""Real pull/resume against a local Hub; tiny files, no model load or external network."""
import hashlib
import http.server
import json
import os
from pathlib import Path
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

    def make_listing(sha, file_map):
        entries = []
        for name, data in file_map.items():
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
            rev = self.server.commit
            file_map = self.server.files
            if self.path in ("/api/models/test/resume/revision/main?blobs=true",
                             "/api/models/test/resume/revision/refs%2Fpr%2F123?blobs=true"):
                data = json.dumps(make_listing(rev, file_map)).encode()
            elif self.path.startswith(f"/test/resume/resolve/{rev}/"):
                name = self.path.rsplit("/", 1)[1]
                if name not in file_map or name in self.server.missing_files:
                    self.send_error(404)
                    return
                data = file_map[name]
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
    server.missing_files = set()
    server.commit = "fixture-revision"
    server.files = dict(files)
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

            def pull(home, model_ref="test/resume"):
                return subprocess.run([kapitsa, "pull", model_ref],
                                      env=dict(env, KAPITSA_HOME=str(home)),
                                      capture_output=True, text=True, timeout=30)

            def dry_run(home, model_ref="test/resume"):
                return subprocess.run([kapitsa, "pull", "--dry-run", "--json", model_ref],
                                      env=dict(env, KAPITSA_HOME=str(home)),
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
                  failed.returncode != 0 and not manifest.exists() and (model / ".kapitsa").is_dir()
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
            # Same Hub commit: checks the listing once, touches no files, reports already downloaded.
            server.requests.clear()
            same_stamps = {name: (model / name).stat().st_mtime_ns for name in files}
            unchanged = pull(home)
            check("pull: an up-to-date unpinned repo checks the Hub head without downloading files",
                  unchanged.returncode == 0
                  and server.requests == [("/api/models/test/resume/revision/main?blobs=true", None)]
                  and "already downloaded" in unchanged.stdout
                  and all((model / name).stat().st_mtime_ns == stamp for name, stamp in same_stamps.items()),
                  unchanged.stdout + unchanged.stderr)

            server.unavailable = True
            server.requests.clear()
            completed = pull(home)
            check("pull: a completed unpinned repo falls back to its local copy when the Hub is unavailable",
                  completed.returncode == 0 and "Using the copy of test/resume already here" in completed.stderr
                  and not any(span for _, span in server.requests)
                  and all((model / name).read_bytes() == (old[name] if name == "NOTICE" else files[name])
                          for name in files),
                  completed.stdout + completed.stderr)

            server.requests.clear()
            pinned_offline = pull(revision_home, "test/resume@refs/pr/123")
            check("pull: a completed pinned @revision repo is reused offline without network requests",
                  pinned_offline.returncode == 0 and not server.requests, pinned_offline.stderr)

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

            # Unpinned repo refresh (#1499): changed/added files fetched, unchanged kept, dropped files removed.
            def is_dl(home):
                r = dry_run(home)
                return r.returncode == 0 and json.loads(r.stdout).get("downloaded") is True

            def rnames():
                return {p.rsplit("/", 1)[-1] for p, s in server.requests if s}

            server.unavailable = server.corrupt = False
            v1_files = {"config.json": config, "model.safetensors": b"weights v1!",
                        "chat_template.jinja": b"{{ old }}", "tokenizer.json": b"unchanged tokenizer",
                        "README.md": b"will be dropped"}
            server.commit, server.files = "commit-v1", dict(v1_files)
            refresh_home = root / "refresh"
            refresh_model = refresh_home / "models" / "test--resume"
            refresh_manifest = refresh_model / ".kapitsa" / "manifest.json"
            first = pull(refresh_home)
            check("pull: initial unpinned pull succeeds at commit-v1",
                  first.returncode == 0 and json.loads(refresh_manifest.read_bytes())["commit"] == "commit-v1", first.stderr)

            kept_v1 = {n: (refresh_model / n).stat().st_mtime_ns for n in ("config.json", "tokenizer.json")}
            v2_files = {"config.json": config, "model.safetensors": b"weights v2!",
                        "chat_template.jinja": b"{{ fixed template v2 }}", "tokenizer.json": b"unchanged tokenizer",
                        "added.txt": b"new file in v2"}
            server.commit, server.files = "commit-v2", dict(v2_files)
            server.requests.clear()
            refreshed = pull(refresh_home)
            range_names = rnames()
            check("pull: unpinned repo refreshes changed and added files when Hub head advances",
                  refreshed.returncode == 0 and "is ready" in refreshed.stdout
                  and json.loads(refresh_manifest.read_bytes())["commit"] == "commit-v2"
                  and all((refresh_model / n).read_bytes() == d for n, d in v2_files.items())
                  and not (refresh_model / "README.md").exists()
                  and range_names == {"model.safetensors", "chat_template.jinja", "added.txt"}
                  and all((refresh_model / n).stat().st_mtime_ns == s for n, s in kept_v1.items()),
                  f"rc={refreshed.returncode} ranges={sorted(range_names)}\n{refreshed.stdout}{refreshed.stderr}")

            server.requests.clear()
            second = pull(refresh_home)
            check("pull: second pull at refreshed commit-v2 does not re-download",
                  second.returncode == 0 and "already downloaded" in second.stdout
                  and server.requests == [("/api/models/test/resume/revision/main?blobs=true", None)],
                  second.stdout + second.stderr)

            # Failed refresh (404 / corrupt weight during v2 -> v3): keeps v2 complete and usable offline.
            v3_files = {k: v for k, v in v2_files.items() if k != "added.txt"} | {
                "model.safetensors": b"weights v3!", "chat_template.jinja": b"{{ template v3 }}",
                "README.md": b"readme v3", "drop_me.txt": b"dropped in v4"}
            server.commit, server.files, server.missing_files = "commit-v3", dict(v3_files), {"model.safetensors"}
            missing_refresh = pull(refresh_home)
            check("pull: 404 weight transfer during unpinned refresh fails while keeping complete v2 copy",
                  missing_refresh.returncode != 0 and refresh_manifest.exists()
                  and json.loads(refresh_manifest.read_bytes())["commit"] == "commit-v2"
                  and all((refresh_model / n).read_bytes() == d for n, d in v2_files.items())
                  and not (refresh_model / "README.md").exists(), missing_refresh.stdout + missing_refresh.stderr)

            server.missing_files, server.unavailable = set(), True
            server.requests.clear()
            offline_after_404 = pull(refresh_home)
            check("pull: going offline right after failed 404 refresh still reuses complete v2 copy",
                  is_dl(refresh_home) and offline_after_404.returncode == 0
                  and "Using the copy of test/resume already here" in offline_after_404.stderr and not rnames()
                  and json.loads(refresh_manifest.read_bytes())["commit"] == "commit-v2"
                  and all((refresh_model / n).read_bytes() == d for n, d in v2_files.items()),
                  offline_after_404.stdout + offline_after_404.stderr)

            server.unavailable, server.corrupt = False, True
            bad_refresh = pull(refresh_home)
            check("pull: corrupt weight during unpinned refresh fails while keeping complete v2 copy",
                  bad_refresh.returncode != 0 and "checksum mismatch" in bad_refresh.stderr
                  and json.loads(refresh_manifest.read_bytes())["commit"] == "commit-v2"
                  and all((refresh_model / n).read_bytes() == d for n, d in v2_files.items()),
                  bad_refresh.stdout + bad_refresh.stderr)

            server.corrupt, server.unavailable = False, True
            server.requests.clear()
            offline_after_corrupt = pull(refresh_home)
            check("pull: going offline right after corrupt refresh still reuses complete v2 copy",
                  offline_after_corrupt.returncode == 0
                  and "Using the copy of test/resume already here" in offline_after_corrupt.stderr and not rnames()
                  and json.loads(refresh_manifest.read_bytes())["commit"] == "commit-v2"
                  and all((refresh_model / n).read_bytes() == d for n, d in v2_files.items()),
                  offline_after_corrupt.stdout + offline_after_corrupt.stderr)

            server.unavailable = False
            server.requests.clear()
            ok_refresh = pull(refresh_home)
            retry_ranges = rnames()
            check("pull: online retry after failed refresh finishes commit-v3, reuses staged files, and removes dropped files",
                  ok_refresh.returncode == 0 and "is ready" in ok_refresh.stdout
                  and json.loads(refresh_manifest.read_bytes())["commit"] == "commit-v3"
                  and not (refresh_model / "added.txt").exists() and not (refresh_model / ".kapitsa" / "stage").exists()
                  and retry_ranges == {"model.safetensors"} and is_dl(refresh_home)
                  and all((refresh_model / n).read_bytes() == d for n, d in v3_files.items()),
                  f"rc={ok_refresh.returncode} ranges={sorted(retry_ranges)}\n{ok_refresh.stdout}{ok_refresh.stderr}")

            # Case-only renames on case-insensitive volumes: preserve kept entity (identical & changed bytes) and downloaded=true.
            probe_lo, probe_hi = root / ".case-probe", root / ".CASE-PROBE"
            probe_lo.write_bytes(b"p")
            case_insensitive = probe_hi.exists() and os.lstat(probe_lo).st_ino == os.lstat(probe_hi).st_ino

            v4_files = {k: v for k, v in v3_files.items() if k not in ("README.md", "drop_me.txt")} | {"README.MD": v3_files["README.md"]}
            server.commit, server.files = "commit-v4", dict(v4_files)
            server.requests.clear()
            case_same = pull(refresh_home)
            entries_v4 = set(os.listdir(refresh_model))
            check("pull: case-only rename with identical bytes preserves file, prunes dropped file, and stays downloaded",
                  case_same.returncode == 0 and "is ready" in case_same.stdout and is_dl(refresh_home)
                  and json.loads(refresh_manifest.read_bytes())["commit"] == "commit-v4"
                  and "README.MD" in entries_v4 and (refresh_model / "README.MD").read_bytes() == v4_files["README.MD"]
                  and not (refresh_model / "drop_me.txt").exists() and (not case_insensitive or not rnames()),
                  f"ci={case_insensitive} entries={sorted(entries_v4)}\n{case_same.stdout}{case_same.stderr}")

            v5_files = {k: v for k, v in v4_files.items() if k != "README.MD"} | {"readme.md": b"updated readme bytes in v5"}
            server.commit, server.files = "commit-v5", dict(v5_files)
            case_diff = pull(refresh_home)
            entries_v5 = set(os.listdir(refresh_model))
            check("pull: case-only rename with changed bytes updates content, preserves file, and stays downloaded",
                  case_diff.returncode == 0 and "is ready" in case_diff.stdout and is_dl(refresh_home)
                  and json.loads(refresh_manifest.read_bytes())["commit"] == "commit-v5"
                  and "readme.md" in entries_v5 and (refresh_model / "readme.md").read_bytes() == v5_files["readme.md"],
                  f"ci={case_insensitive} entries={sorted(entries_v5)}\n{case_diff.stdout}{case_diff.stderr}")

            # 1) Transaction commit: destination collision, mid-commit rollback, and crash/interrupted install recovery.
            tx_home = root / "tx-dir-collision"
            tx_model = tx_home / "models" / "test--resume"
            tx_manifest = tx_model / ".kapitsa" / "manifest.json"
            tx_v1 = {"model.safetensors": b"weights-v1!", "config.json": config, "tokenizer.json": b"tok-v1!"}
            server.unavailable = server.corrupt = False
            server.missing_files = set()
            server.commit, server.files = "tx-v1", dict(tx_v1)
            check("pull: initial v1 pull for transaction check succeeds", pull(tx_home).returncode == 0 and tx_manifest.exists())
            tx_manifest_v1 = tx_manifest.read_bytes()
            (tx_model / "extra.txt").mkdir()
            tx_v2 = {"model.safetensors": b"weights-v2!", "extra.txt": b"blocked by dir",
                     "tokenizer.json": b"tok-v2!", "config.json": config}
            server.commit, server.files = "tx-v2", dict(tx_v2)
            dir_fail = pull(tx_home)
            server.unavailable = True
            tx_off_pull = pull(tx_home)
            check("pull: destination directory blocks commit atomically and keeps v1 intact offline",
                  dir_fail.returncode != 0 and tx_manifest.read_bytes() == tx_manifest_v1 and is_dl(tx_home)
                  and tx_off_pull.returncode == 0 and all((tx_model / k).read_bytes() == v for k, v in tx_v1.items()),
                  f"rc={dir_fail.returncode} off={tx_off_pull.returncode}\n{dir_fail.stderr}{tx_off_pull.stderr}")
            (tx_model / "extra.txt").rmdir()
            server.unavailable = False
            server.requests.clear()
            tx_retry = pull(tx_home)
            check("pull: online retry after clearing destination directory reuses staged files and publishes v2",
                  tx_retry.returncode == 0 and json.loads(tx_manifest.read_bytes())["commit"] == "tx-v2"
                  and all((tx_model / k).read_bytes() == v for k, v in tx_v2.items())
                  and not rnames() and not (tx_model / ".kapitsa" / "stage").exists(),
                  f"rc={tx_retry.returncode}\n{tx_retry.stdout}{tx_retry.stderr}")

            rb_manifest_v2 = tx_manifest.read_bytes()
            (tx_model / ".kapitsa" / "manifest.json.tmp").mkdir()
            tx_v3 = {"model.safetensors": b"weights-v3!", "extra.txt": b"updated extra!",
                     "tokenizer.json": b"tok-v3!", "config.json": config}
            server.commit, server.files = "tx-v3", dict(tx_v3)
            rb_fail = pull(tx_home)
            (tx_model / ".kapitsa" / "manifest.json.tmp").rmdir()
            server.unavailable = True
            rb_off_pull = pull(tx_home)
            check("pull: mid-commit manifest write failure rolls back swapped live files to previous revision",
                  rb_fail.returncode != 0 and tx_manifest.read_bytes() == rb_manifest_v2 and is_dl(tx_home)
                  and rb_off_pull.returncode == 0 and all((tx_model / k).read_bytes() == v for k, v in tx_v2.items()),
                  f"rc={rb_fail.returncode}\n{rb_fail.stderr}{rb_off_pull.stderr}")

            # 1c) Interrupted install (killed after first live swap): dry-run rejects, offline pull rolls back, online finishes.
            (tx_model / ".kapitsa" / "backup").mkdir(parents=True, exist_ok=True)
            (tx_model / ".kapitsa" / "stage").mkdir(parents=True, exist_ok=True)
            (tx_model / ".kapitsa" / "backup" / "0").write_bytes(tx_v2["model.safetensors"])
            (tx_model / "model.safetensors").write_bytes(tx_v3["model.safetensors"])
            (tx_model / ".kapitsa" / "stage" / "model.safetensors").unlink(missing_ok=True)
            (tx_model / ".kapitsa" / "stage" / "extra.txt").write_bytes(tx_v3["extra.txt"])
            (tx_model / ".kapitsa" / "stage" / "tokenizer.json").write_bytes(tx_v3["tokenizer.json"])
            (tx_model / ".kapitsa" / "txn.json").write_text(json.dumps({
                "manifest_sha256": "0" * 64, "case_renames": [], "drop": [],
                "swaps": [
                    {"stage": ".kapitsa/stage/model.safetensors", "live": "model.safetensors",
                     "restore": "model.safetensors", "backup": ".kapitsa/backup/0"},
                    {"stage": ".kapitsa/stage/extra.txt", "live": "extra.txt",
                     "restore": "extra.txt", "backup": ".kapitsa/backup/1"},
                    {"stage": ".kapitsa/stage/tokenizer.json", "live": "tokenizer.json",
                     "restore": "tokenizer.json", "backup": ".kapitsa/backup/2"},
                ]}))
            mid_dry_before = dry_run(tx_home)
            mid_off_pull = pull(tx_home)
            check("pull: interrupted install mid-swap is not trusted by dry-run and rolls back cleanly on offline pull",
                  mid_dry_before.returncode == 0 and json.loads(mid_dry_before.stdout).get("downloaded") is False
                  and mid_off_pull.returncode == 0 and tx_manifest.read_bytes() == rb_manifest_v2
                  and all((tx_model / k).read_bytes() == v for k, v in tx_v2.items())
                  and not (tx_model / ".kapitsa" / "txn.json").exists() and is_dl(tx_home),
                  f"dry={mid_dry_before.stdout} off={mid_off_pull.returncode}\n{mid_off_pull.stderr}")
            server.unavailable = False
            server.requests.clear()
            mid_online = pull(tx_home)
            check("pull: online retry after rolled-back interrupted install reuses staged files and completes v3",
                  mid_online.returncode == 0 and json.loads(tx_manifest.read_bytes())["commit"] == "tx-v3"
                  and all((tx_model / k).read_bytes() == v for k, v in tx_v3.items())
                  and not rnames() and is_dl(tx_home), mid_online.stdout + mid_online.stderr)

            # 1d) Post-commit interruption (manifest written, dropped file and txn.json left behind): rolls forward cleanly.
            (tx_model / "stale.txt").write_bytes(b"old dropped file")
            (tx_model / ".kapitsa" / "txn.json").write_text(json.dumps({
                "manifest_sha256": hashlib.sha256(tx_manifest.read_bytes()).hexdigest(),
                "swaps": [], "case_renames": [], "drop": ["stale.txt"]}))
            server.unavailable = True
            post_dry_before = dry_run(tx_home)
            post_off_pull = pull(tx_home)
            check("pull: interrupted post-commit cleanup is not trusted until offline pull prunes dropped files",
                  post_dry_before.returncode == 0 and json.loads(post_dry_before.stdout).get("downloaded") is False
                  and post_off_pull.returncode == 0 and not (tx_model / "stale.txt").exists()
                  and not (tx_model / ".kapitsa" / "txn.json").exists() and is_dl(tx_home),
                  f"dry={post_dry_before.stdout} off={post_off_pull.returncode}\n{post_off_pull.stderr}")

            # 2) Same-length file without a digest (NOTICE: "aa" -> "bb") must be fetched when Hub commit changes.
            nd_home = root / "no-digest-refresh"
            nd_model = nd_home / "models" / "test--resume"
            nd_manifest = nd_model / ".kapitsa" / "manifest.json"
            nd_v1 = {"config.json": config, "model.safetensors": b"weights nd",
                     "tokenizer.json": b"tok nd", "NOTICE": b"aa"}
            server.unavailable = False
            server.commit, server.files = "nd-v1", dict(nd_v1)
            check("pull: initial pull with unhashed NOTICE succeeds",
                  pull(nd_home).returncode == 0 and (nd_model / "NOTICE").read_bytes() == b"aa")
            nd_v2 = dict(nd_v1, NOTICE=b"bb")
            server.commit, server.files = "nd-v2", dict(nd_v2)
            server.requests.clear()
            nd_ref = pull(nd_home)
            check("pull: unhashed same-length NOTICE is re-fetched when Hub commit advances",
                  nd_ref.returncode == 0 and json.loads(nd_manifest.read_bytes())["commit"] == "nd-v2"
                  and (nd_model / "NOTICE").read_bytes() == b"bb" and rnames() == {"NOTICE"},
                  f"rc={nd_ref.returncode} ranges={sorted(rnames())}\n{nd_ref.stdout}{nd_ref.stderr}")

            # 3) Revision missing required tokenizer.json must be rejected before changing or pruning the local copy.
            nd_manifest_v2 = nd_manifest.read_bytes()
            server.commit = "nd-v3-no-tok"
            server.files = {"config.json": config, "model.safetensors": b"weights v3", "NOTICE": b"cc"}
            server.requests.clear()
            no_tok = pull(nd_home)
            no_tok_ranges = rnames()
            server.unavailable = True
            check("pull: refresh missing required tokenizer.json fails without deleting or mutating v2 copy",
                  no_tok.returncode != 0 and "tokenizer.json" in no_tok.stderr and not no_tok_ranges
                  and nd_manifest.read_bytes() == nd_manifest_v2
                  and all((nd_model / k).read_bytes() == v for k, v in nd_v2.items())
                  and is_dl(nd_home) and pull(nd_home).returncode == 0,
                  f"rc={no_tok.returncode} ranges={sorted(no_tok_ranges)}\n{no_tok.stderr}")

            # 4) Model-specific required files: Flash-Next (qwen4_exp) with PLE enabled requires an n-gram table and trunk weights.
            fn_text = {
                "model_type": "qwen4_exp_text", "hidden_size": 2560, "num_hidden_layers": 48, "vocab_size": 248320,
                "layer_types": (["linear_attention"] * 3 + ["full_attention"]) * 12, "full_attention_interval": 4,
                "num_attention_heads": 24, "num_key_value_heads": 2, "head_dim": 256, "partial_rotary_factor": 0.25,
                "linear_num_key_heads": 16, "linear_num_value_heads": 48, "linear_key_head_dim": 128,
                "linear_value_head_dim": 128, "linear_conv_kernel_dim": 4, "num_experts": 512, "num_experts_per_tok": 10,
                "moe_intermediate_size": 640, "shared_expert_intermediate_size": 640, "hc_count": 4, "hc_lowrank": 320,
                "indexer_budget": 2048, "indexer_compress_ratio": 4, "indexer_head_dim": 128, "indexer_kv_heads": 1,
                "indexer_n_heads": 4, "max_position_embeddings": 262144, "rms_norm_eps": 1e-06,
                "ngram_size": 3, "heads_per_ngram": 8, "ngram_vocab_size_base": 20000000, "split_ngram_parts": 128,
                "make_ngram_vocab_size_divisible_by": 128, "ple_embed_dim": 2560, "ple_layer_ids": [2],
                "ple_conv_kernel_size": 4, "output_gate_type": "sigmoid", "eos_token_id": 248044,
                "rope_parameters": {"mrope_interleaved": True, "mrope_section": [11, 11, 10],
                                    "partial_rotary_factor": 0.25, "rope_theta": 10000000, "rope_type": "default"},
            }
            fn_cfg = json.dumps({"model_type": "qwen4_exp", "text_config": fn_text}).encode()
            fn_home = root / "flash-next-ple"
            fn_model = fn_home / "models" / "test--resume"
            fn_manifest = fn_model / ".kapitsa" / "manifest.json"
            fn_v1 = {"config.json": fn_cfg, "model.safetensors": b"fn-weights-v1",
                     "tokenizer.json": b"fn-tok", "ngram_table.bin": b"fn-table-v1"}
            server.unavailable = False
            server.commit, server.files = "fn-v1", dict(fn_v1)
            check("pull: initial Flash-Next PLE pull with ngram_table.bin succeeds",
                  pull(fn_home).returncode == 0 and (fn_model / "ngram_table.bin").read_bytes() == b"fn-table-v1")
            fn_manifest_v1 = fn_manifest.read_bytes()
            server.commit = "fn-v2-no-ple"
            server.files = {"config.json": fn_cfg, "model.safetensors": b"fn-weights-v2", "tokenizer.json": b"fn-tok"}
            server.requests.clear()
            no_ple = pull(fn_home)
            no_ple_ranges = rnames()
            server.unavailable = True
            check("pull: Flash-Next PLE refresh omitting ngram_table.bin is rejected without pruning table",
                  no_ple.returncode != 0 and "n-gram table" in no_ple.stderr and not no_ple_ranges
                  and fn_manifest.read_bytes() == fn_manifest_v1
                  and (fn_model / "ngram_table.bin").read_bytes() == b"fn-table-v1"
                  and (fn_model / "model.safetensors").read_bytes() == b"fn-weights-v1"
                  and is_dl(fn_home) and pull(fn_home).returncode == 0,
                  f"rc={no_ple.returncode} ranges={sorted(no_ple_ranges)}\n{no_ple.stderr}")
            server.unavailable = False
            server.commit = "fn-v3-ple-only"
            server.files = {"config.json": fn_cfg, "ple.safetensors": b"fn-ple-st", "tokenizer.json": b"fn-tok"}
            ple_only = pull(fn_home)
            check("pull: Flash-Next refresh with ple.safetensors alone (no trunk weights) is rejected",
                  ple_only.returncode != 0 and "safetensors weights" in ple_only.stderr
                  and fn_manifest.read_bytes() == fn_manifest_v1 and (fn_model / "ngram_table.bin").exists(),
                  ple_only.stderr)
            server.commit = "fn-v4-ple-st"
            server.files = {"config.json": fn_cfg, "model.safetensors": b"fn-weights-v4",
                            "ple.safetensors": b"fn-ple-st", "tokenizer.json": b"fn-tok"}
            ple_ok = pull(fn_home)
            check("pull: Flash-Next PLE refresh migrating ngram_table.bin to ple.safetensors succeeds",
                  ple_ok.returncode == 0 and json.loads(fn_manifest.read_bytes())["commit"] == "fn-v4-ple-st"
                  and (fn_model / "ple.safetensors").read_bytes() == b"fn-ple-st"
                  and not (fn_model / "ngram_table.bin").exists() and is_dl(fn_home),
                  ple_ok.stdout + ple_ok.stderr)
    finally:
        server.shutdown()
        server.server_close()
        thread.join()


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


if __name__ == "__main__":
    failures = []

    def report(name, ok, detail=""):
        print(("PASS " if ok else "FAIL ") + name)
        if not ok:
            failures.append(name)
            if detail:
                print(detail)

    kapitsa = str(Path(sys.argv[1] if len(sys.argv) > 1 else "build/kapitsa").resolve())
    download_checks(kapitsa, report)
    auth_checks(kapitsa, report)
    sys.exit(bool(failures))
