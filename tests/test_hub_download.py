#!/usr/bin/env python3
"""Real pull/resume against a local Hub; tiny files, no model load or external network."""
import hashlib
import http.server
import json
import os
from pathlib import Path
import select
import signal
import stat
import subprocess
import sys
import tempfile
import threading
from urllib.parse import unquote


def interrupted_pin_checks(root, env, server, listing, files, kapitsa, check):
    shim = root / "repair-checkpoint.dylib"
    subprocess.run(["cc", "-dynamiclib", "-o", shim, Path(__file__).with_name("hub_repair_checkpoint.c")], check=True)
    pin = "test/resume@refs/pr/123"
    other_pin = "test/resume@refs/pr/124"
    slot = "test--resume@refs%2Fpr%2F123"
    weight = "model.safetensors"
    manifest = ".kapitsa/manifest.json"
    part_path = f".kapitsa/parts/{weight}.part"
    stage_glob = ".kapitsa-pin-repair.*"
    size = 2 << 20
    prefix = 490012
    old, new = b"A" * size, b"B" * size
    full, gap = f"bytes=0-{size - 1}", f"bytes={prefix}-{size - 1}"
    weight_entry = next(e for e in listing["siblings"] if e["rfilename"] == weight)
    server.prefix = prefix

    def offer(commit, data):
        listing["sha"] = commit
        files[weight] = data
        weight_entry.update(size=len(data), lfs={"sha256": hashlib.sha256(data).hexdigest()})

    def snapshot(model):
        return {p.relative_to(model): (p.stat().st_ino, p.read_bytes() if p.is_file() else None)
                for p in model.rglob("*")}

    def cli_env(home, **extra):
        return dict(env, KAPITSA_HOME=str(home), **extra)

    def cli(home, *args, timeout=30, **extra):
        return subprocess.run([kapitsa, *args], env=cli_env(home, **extra), capture_output=True, text=True, timeout=timeout)

    def install(home, extra_pins=()):
        offer("c" * 40, old)
        for ref in (pin, "test/resume", *extra_pins):
            result = cli(home, "pull", ref)
            assert result.returncode == 0, result.stderr
        models = home / "models"
        neighbor = models / "test--resume"
        pinned = models / slot
        (pinned / "README.md").unlink()
        offer("d" * 40, new)
        return models, pinned, neighbor

    def interrupt(home, cut, ref=pin):
        server.partial = weight if cut == "journal-publish" else None
        try:
            crashed = cli(home, "pull", ref, DYLD_INSERT_LIBRARIES=str(shim), KAPITSA_REPAIR_CUT=cut)
        finally:
            server.partial = None
        return crashed

    def weight_ranges():
        return [span for path, span in server.requests if path.endswith("/" + weight) and span]

    def journal_matches(part, end):
        journal = part.with_suffix(".part.json")
        expected = {"id": weight_entry["lfs"]["sha256"], "size": size, "done": [[0, end]]}
        return (journal.is_file() and json.loads(journal.read_bytes()) == expected and part.is_file()
                and part.stat().st_size == size and part.read_bytes()[:end] == new[:end])

    donor = root / "lock-collision"
    collision = donor / "models" / ".model-locks"
    collision.mkdir(parents=True)
    (collision / "config.json").write_bytes(files["config.json"])
    before = snapshot(collision)
    offer("c" * 40, old)
    installed = cli(donor, "pull", pin)
    assert installed.returncode == 0, installed.stderr
    check("pull: leaves an existing .model-locks model folder untouched", snapshot(collision) == before)

    home = root / "read-only-pin"
    models = home / "models"
    models.mkdir(parents=True)
    # Move only the install so no lock from the donor can mask a write requirement.
    pinned = (collision.parent / slot).rename(models / slot)
    for complete in (True, False):
        if not complete:
            (pinned / "README.md").unlink()
        modes = {p: p.stat().st_mode & 0o777 for p in (home, *home.rglob("*"))}
        try:
            for p, mode in modes.items():
                p.chmod(mode & ~0o222)
            before = snapshot(home)
            server.requests.clear()
            server.unavailable = complete
            result = cli(home, "pull", pin)
            label = ("reuses a complete pin offline on read-only model and state directories" if complete
                     else "refuses a pin repair on a read-only model store")
            ok = result.returncode == 0 if complete else result.returncode != 0 and "lock" in result.stderr.lower()
            check(f"pull: {label} without writes or Hub requests",
                  ok and snapshot(home) == before and not server.requests, result.stderr + repr(server.requests))
        finally:
            server.unavailable = False
            for p, mode in modes.items():
                if p.exists():
                    p.chmod(mode)

    cuts = ("clone", "lock-link", "empty-file-publish", "part-size", "part-write", "journal-publish",
            "weights-publish", "manifest-publish", "before-swap", "after-swap", "during-cleanup")
    owner_xattr = "com.naceai.kapitsa.pin-repair.v1"

    def read_owner(path):
        return subprocess.run(["/usr/bin/xattr", "-px", owner_xattr, path], capture_output=True, text=True, timeout=5)

    for cut in cuts:
        for op in ("pull", "rm"):
            label = f"{cut}: {op}"
            home = root / f"{cut}-{op}"
            models, pinned, neighbor = install(home, (other_pin,) if cut == "before-swap" else ())
            before, adjacent = snapshot(pinned), snapshot(neighbor)
            old_inode = (pinned / weight).stat().st_ino
            if cut == "empty-file-publish":
                files["EMPTY"] = b""
                listing["siblings"].append({"rfilename": "EMPTY", "size": 0})
            server.requests.clear()
            alias = pinned.with_name(pinned.name.replace("test--", "Test--", 1))
            alias_list = cut == "journal-publish" and op == "pull" and alias.exists() and alias.samefile(pinned)
            crashed = interrupt(home, cut, pin.replace("test/", "Test/", 1) if alias_list else pin)
            stages = list(models.glob(stage_glob))
            swapped = cut in ("after-swap", "during-cleanup")
            landed = crashed.returncode == -signal.SIGKILL and f"repair-cut={cut}" in crashed.stderr and len(stages) == 1
            if landed and cut == "during-cleanup":
                landed = not (stages[0] / "model").exists()
            check(f"{label}: kill reaches the checkpoint with the expected installed state",
                  landed and ((pinned / weight).read_bytes() == new if swapped else snapshot(pinned) == before),
                  crashed.stderr)
            if not landed:
                if cut == "empty-file-publish":
                    listing["siblings"].pop()
                    files.pop("EMPTY")
                continue
            stage, = stages
            staged_weight = stage / "model" / weight
            if cut == "after-swap":
                assert staged_weight.stat().st_ino == old_inode, cut
            if op == "pull" and cut == "journal-publish":
                check(f"{label}: a reusable-looking range exists in the abandoned stage",
                      journal_matches(stage / "model" / part_path, prefix) and weight_ranges() == [full, gap],
                      repr(weight_ranges()))
            if op == "pull" and cut in ("weights-publish", "manifest-publish", "before-swap"):
                assert staged_weight.read_bytes() == new, cut

            unmarked = models / ".kapitsa-pin-repair.KeepMe"
            sentinel = unmarked / "model" / weight
            sentinel.parent.mkdir(parents=True)
            sentinel.write_bytes(b"unmarked")
            untouched = snapshot(unmarked)
            if op == "pull" and cut in ("journal-publish", "after-swap"):
                tree = snapshot(home)
                listed = cli(home, "list", "--json")
                entries = json.loads(listed.stdout) if listed.returncode == 0 else []
                reclaimable = [m for m in entries if m.get("reclaimable_bytes")]
                check(f"{label}: list reports allocated repair bytes on the installed row without deleting files",
                      len(entries) == 2 and len(reclaimable) == 1 and not reclaimable[0].get("repair_only")
                      and Path(reclaimable[0]["dir"]).samefile(pinned)
                      and reclaimable[0]["reclaimable_bytes"] >= (size if swapped else prefix)
                      and snapshot(home) == tree, listed.stdout + listed.stderr)
            local = pinned / "local.txt"
            other_stage = copied = None
            if cut == "before-swap":
                owner = read_owner(stage)
                marker = "".join(owner.stdout.split())
                check(f"{label}: the interrupted stage has an owner marker to copy",
                      owner.returncode == 0 and bool(marker), owner.stderr)
                if owner.returncode == 0 and marker:
                    copied = models / ".kapitsa-pin-repair.Copied"
                    copied_sentinel = copied / "model" / weight
                    copied_sentinel.parent.mkdir(parents=True)
                    copied_sentinel.write_bytes(b"restored from backup")
                    assert not copied.samefile(stage)
                    subprocess.run(["/usr/bin/xattr", "-wx", owner_xattr, marker, copied],
                                   check=True, timeout=5)
                    copied_before = snapshot(copied)
                other = models / "test--resume@refs%2Fpr%2F124"
                (other / "README.md").unlink()
                stopped = interrupt(home, cut, other_pin)
                assert stopped.returncode == -signal.SIGKILL and f"repair-cut={cut}" in stopped.stderr, stopped.stderr
                other_stage, = set(models.glob(stage_glob)) - {stage, unmarked, copied}
                other_before = snapshot(other), snapshot(other_stage)
                if op == "pull":
                    local.write_bytes(b"added between attempts")

            server.unavailable = swapped or op == "rm"
            server.requests.clear()
            recovered = cli(home, op, pin)
            server.unavailable = False
            if op == "pull":
                final = pinned / weight
                model_ok = (final.is_file() and final.read_bytes() == new
                            and json.loads((pinned / manifest).read_bytes())["commit"] == "d" * 40)
            else:
                model_ok = not pinned.exists()
            expected_stages = {unmarked, other_stage, copied} - {None}
            remaining = set(models.glob(stage_glob))
            old_retained = any(p.stat().st_ino == old_inode for p in models.rglob(weight))
            check(f"{label}: reclaims the stage and old weight, leaving unrelated files alone",
                  recovered.returncode == 0 and model_ok and remaining == expected_stages and not old_retained
                  and snapshot(unmarked) == untouched and snapshot(neighbor) == adjacent,
                  f"remaining stages={[p.name for p in remaining]} old inode retained={old_retained}\n{recovered.stderr}")
            if other_stage is not None:
                check(f"{label}: preserves the separately owned repair and its install",
                      (snapshot(other), snapshot(other_stage)) == other_before, recovered.stderr)
            if copied is not None:
                check(f"{label}: preserves a backup copy with the same marker on a different inode",
                      snapshot(copied) == copied_before and read_owner(copied).stdout == owner.stdout, recovered.stderr)
            if swapped or op == "rm":
                check(f"{label}: completes without Hub requests", not server.requests, repr(server.requests))
            else:
                check(f"{label}: downloads from zero instead of reusing staged data",
                      weight_ranges() == [full], repr(server.requests))
            if op == "pull" and cut == "before-swap":
                check("pull keeps a local file added after the interrupted repair",
                      local.is_file() and local.read_bytes() == b"added between attempts", recovered.stderr)
            if cut == "empty-file-publish":
                listing["siblings"].pop()
                files.pop("EMPTY")

    for run_list in (False, True):
        home = root / ("ordinary-list" if run_list else "ordinary-direct")
        offer("d" * 40, new)
        server.requests.clear()
        server.partial = weight
        interrupted = cli(home, "pull", pin)
        server.partial = None
        models = home / "models"
        pinned, = (p for p in models.iterdir() if not p.name.startswith("."))
        check(f"ordinary pin (list={run_list}): incomplete first pull keeps the {prefix}-byte range",
              interrupted.returncode > 0 and "HTTP 404" in interrupted.stderr and weight_ranges() == [full, gap]
              and not (pinned / manifest).exists() and not list(models.glob(stage_glob))
              and journal_matches(pinned / part_path, prefix), f"{weight_ranges()!r}\n{interrupted.stderr}")
        if run_list:
            tree = snapshot(home)
            listed = cli(home, "list", "--json")
            check("list leaves an ordinary pin's part and journal alone",
                  listed.returncode == 0 and not any(m.get("reclaimable_bytes") for m in json.loads(listed.stdout))
                  and snapshot(home) == tree, listed.stdout + listed.stderr)
        server.requests.clear()
        retry = cli(home, "pull", pin)
        check(f"ordinary pin (list={run_list}): resumes at {prefix}",
              retry.returncode == 0 and weight_ranges() == [gap] and (pinned / weight).read_bytes() == new
              and (pinned / manifest).is_file() and not list(models.glob(stage_glob)),
              f"{weight_ranges()!r}\n{retry.stderr}")

    home = root / "legacy-no-manifest"
    models, pinned, _ = install(home)
    legacy = pinned.rename(models / "test--resume@refs-pr-123")
    stopped = interrupt(home, "after-swap")
    assert stopped.returncode == -signal.SIGKILL and "repair-cut=after-swap" in stopped.stderr, stopped.stderr
    stage, = models.glob(stage_glob)
    (legacy / manifest).unlink()
    kept = snapshot(legacy)
    server.requests.clear()
    for revision in ("refs-pr-123", "refs/PR/123"):
        different = cli(home, "rm", f"test/resume@{revision}")
        check(f"rm: distinct revision {revision} leaves the legacy stage alone",
              different.returncode == 0 and stage.is_dir() and snapshot(legacy) == kept and not server.requests,
              different.stdout + different.stderr)
    removed = cli(home, "rm", pin)
    check("rm: reclaims an orphaned legacy stage without deleting the now-unidentified install",
          removed.returncode == 0 and not stage.exists() and not pinned.exists()
          and (legacy / weight).read_bytes() == new and snapshot(legacy) == kept and not server.requests,
          removed.stdout + removed.stderr)

    alias = pin.replace("test/", "Test/", 1)
    alias_dir = legacy.with_name(legacy.name.replace("test--", "Test--", 1))
    if alias_dir.exists() and alias_dir.samefile(legacy):
        for op in ("pull", "rm"):
            for manifest_lost in (False, True):
                label = f"legacy case alias {op} (manifest present={not manifest_lost})"
                home = root / f"legacy-alias-{op}-{manifest_lost}"
                models, pinned, _ = install(home)
                legacy = pinned.rename(models / legacy.name)
                old_inode = (legacy / weight).stat().st_ino
                stopped = interrupt(home, "after-swap")
                assert stopped.returncode == -signal.SIGKILL and "repair-cut=after-swap" in stopped.stderr, stopped.stderr
                stage, = models.glob(stage_glob)
                assert (legacy / weight).read_bytes() == new and (stage / "model" / weight).stat().st_ino == old_inode
                if manifest_lost:
                    (legacy / manifest).unlink()
                result = cli(home, op, alias)
                check(f"{label}: reclaims the stage and old weight", result.returncode == 0 and not stage.exists()
                      and all(p.stat().st_ino != old_inode for p in models.rglob(weight)),
                      f"exit={result.returncode}, stage present={stage.exists()}\n{result.stderr}")
    else:
        print("SKIP legacy case aliases: volume distinguishes case")

    home = root / "active"
    models, pinned, _ = install(home)
    listing["siblings"][:] = [e for e in listing["siblings"] if e["rfilename"] != "README.md"]
    before = snapshot(pinned)
    entered, release = threading.Event(), threading.Event()

    def pause(path, span):
        if path.endswith("/" + weight) and span:
            entered.set()
            if not release.wait(15):
                raise TimeoutError("waiting to release repair weight request")

    other_home = root / "active-other-home"
    other_home.mkdir()
    (other_home / "models").symlink_to(models, target_is_directory=True)
    competitors = [(home, ("pull", pin)), (home, ("list", "--json"))]
    alias = pinned.with_name(pinned.name.replace("test--", "Test--", 1))
    if alias.exists() and alias.samefile(pinned):
        # Exercise alias rm before canonical rm on a baseline that can delete the active install.
        competitors.append((home, ("rm", pin.replace("test/", "Test/", 1))))
    else:
        print("SKIP case alias: volume distinguishes case")
    competitors.extend(((home, ("rm", pin)), (other_home, ("rm", pin))))
    server.observe = pause
    with subprocess.Popen([kapitsa, "pull", pin], env=cli_env(home), stdout=subprocess.PIPE,
                          stderr=subprocess.PIPE, text=True) as active:
        try:
            assert entered.wait(10), "repair never requested its weight range"
            stage, = models.glob(stage_glob)
            part = stage / "model" / part_path
            staged_before = (stage.stat().st_ino, part.stat().st_ino, part.read_bytes())
            for competitor, args in competitors:
                requests = server.requests.copy()
                source = " from a second home sharing the store" if competitor == other_home else ""
                label = f"active repair: {' '.join(args)}{source}"
                try:
                    result = cli(competitor, *args, timeout=3)
                except subprocess.TimeoutExpired as e:
                    check(f"{label} refuses promptly", False, str(e))
                    continue
                if args[0] == "list":
                    ok = result.returncode == 0 and not any(m.get("reclaimable_bytes") for m in json.loads(result.stdout))
                else:
                    ok = result.returncode != 0
                check(f"{label} leaves the stage and install alone",
                      ok and stage.is_dir() and part.is_file()
                      and (stage.stat().st_ino, part.stat().st_ino, part.read_bytes()) == staged_before
                      and snapshot(pinned) == before and server.requests == requests,
                      f"exit={result.returncode}, install={pinned.is_dir()}, stage={stage.is_dir()}\n" + result.stdout + result.stderr)
        finally:
            server.observe = None
            release.set()
        _, stderr = active.communicate(timeout=30)
    check("active repair publishes and removes its stage when the owner finishes",
          active.returncode == 0 and (pinned / weight).is_file() and (pinned / weight).read_bytes() == new
          and not list(models.glob(stage_glob)), stderr)

    listing["siblings"].append({"rfilename": "README.md", "size": len(files["README.md"])})
    for layout in ("modern", "legacy"):
        label = f"paused rm ({layout})"
        home = root / f"paused-rm-{layout}"
        models, pinned, _ = install(home)
        live = pinned.rename(models / "test--resume@refs-pr-123") if layout == "legacy" else pinned
        stopped = interrupt(home, "after-swap")
        assert stopped.returncode == -signal.SIGKILL and "repair-cut=after-swap" in stopped.stderr, stopped.stderr
        assert json.loads((live / manifest).read_bytes())["revision"] == "refs/pr/123"
        ready_r, ready_w = os.pipe()
        release_r, release_w = os.pipe()
        try:
            server.requests.clear()
            pause_env = cli_env(home, DYLD_INSERT_LIBRARIES=str(shim), KAPITSA_RM_PAUSE_PATH=str(live),
                                KAPITSA_RM_READY_FD=str(ready_w), KAPITSA_RM_RELEASE_FD=str(release_r))
            with subprocess.Popen([kapitsa, "rm", pin], env=pause_env, pass_fds=(ready_w, release_r),
                                  stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True) as removing:
                os.close(ready_w)
                ready_w = None
                try:
                    ready = bool(select.select([ready_r], [], [], 10)[0]) and os.read(ready_r, 1) == b"R"
                    check(f"{label}: reaches the checkpoint after removing the live directory",
                          ready and not live.exists() and not pinned.exists())
                    if ready:
                        try:
                            pull = cli(home, "pull", pin, timeout=3)
                            check(f"{label}: pull refuses without requests or recreating the install",
                                  pull.returncode != 0 and not live.exists() and not pinned.exists()
                                  and not server.requests, pull.stderr)
                        except subprocess.TimeoutExpired as e:
                            check(f"{label}: pull refuses promptly", False, str(e))
                finally:
                    os.close(release_r)
                    release_r = None
                    if removing.poll() is None:
                        try:
                            os.write(release_w, b"R")
                        except BrokenPipeError:
                            pass
                    os.close(release_w)
                    release_w = None
                out, err = removing.communicate(timeout=15)
            check(f"{label}: completes with the live directory and stage gone",
                  removing.returncode == 0 and not live.exists() and not pinned.exists()
                  and not list(models.glob(stage_glob)), out + err)
        finally:
            for fd in (ready_r, ready_w, release_r, release_w):
                if fd is not None:
                    os.close(fd)

    home = root / "dangling-unpinned"
    dangling = home / "models" / "test--resume"
    dangling.parent.mkdir(parents=True)
    dangling.symlink_to("missing-target")
    inode = dangling.lstat().st_ino
    server.requests.clear()
    removed = cli(home, "rm", "test/resume")
    check("rm: leaves a dangling unpinned cache symlink untouched",
          removed.returncode == 0 and dangling.is_symlink() and not dangling.exists()
          and dangling.lstat().st_ino == inode and os.readlink(dangling) == "missing-target"
          and not server.requests, removed.stdout + removed.stderr)


def pin_metadata_checks(root, env, server, listing, files, blob, kapitsa, check):
    shim = root / "metadata-failure.dylib"
    subprocess.run(["cc", "-dynamiclib", "-o", shim, Path(__file__).with_name("hub_repair_checkpoint.c")], check=True)
    pin = "test/resume@refs/pr/123"
    attr = "com.naceai.test.pin-metadata"
    empty_attr = attr + ".empty"

    def pull(home, *args, **extra):
        return subprocess.run([kapitsa, "pull", pin, *args], env=dict(env, KAPITSA_HOME=str(home), **extra),
                              capture_output=True, text=True, timeout=30)

    def install(home):
        models = home / "models"
        models.mkdir(parents=True)
        subprocess.run(["chmod", "+a", "everyone allow readattr,file_inherit,directory_inherit", models], check=True)
        installed = pull(home)
        assert installed.returncode == 0, installed.stderr
        model = models / "test--resume@refs%2Fpr%2F123"
        (model / "README.md").unlink()
        (model / "local").mkdir()
        (model / "local/note").write_bytes(b"my note")
        for rel, mode in {".": 0o700, "local": 0o710, "local/note": 0o640, "config.json": 0o640,
                          "model.safetensors": 0o600, "tokenizer.json": 0o440,
                          ".kapitsa/manifest.json": 0o640}.items():
            path = model / rel
            subprocess.run(["chmod", "+a#", "0", "everyone deny chown", path], check=True)
            subprocess.run(["xattr", "-wx", attr, "00ff" + rel.encode().hex(), path], check=True)
            subprocess.run(["xattr", "-w", empty_attr, "", path], check=True)
            path.chmod(mode)
        subprocess.run(["chmod", "-N", model / "tokenizer.json"], check=True)
        subprocess.run(["chmod", "-N", models], check=True)
        return model

    def metadata(path):
        attrs = subprocess.check_output(["xattr", path], text=True).splitlines()
        return (stat.S_IMODE(path.stat().st_mode), subprocess.check_output(["ls", "-lde", path]).splitlines()[1:],
                {name: subprocess.check_output(["xattr", "-px", name, path]) for name in attrs})

    def snapshot(model):
        return {path.relative_to(model): (path.stat().st_ino, metadata(path),
                                         path.read_bytes() if path.is_file() else None)
                for path in [model, *model.rglob("*")]}

    home, failure_home = root / "metadata", root / "metadata-error"
    model, failure_model = install(home), install(failure_home)
    before, before_failure = snapshot(model), snapshot(failure_model)
    assert any(b"inherited" in acl for acl in before[Path(".")][1][1]), before[Path(".")]
    weight, tokenizer = "model.safetensors", "tokenizer.json"
    updated = {weight: b"bad weights", tokenizer: b"new tokenizer"}
    donor = root / "donor-tokenizer"
    donor.write_bytes(updated[tokenizer])
    subprocess.run(["xattr", "-w", attr, "donor metadata", donor], check=True)
    subprocess.run(["xattr", "-w", attr + ".donor-only", "wrong install", donor], check=True)
    subprocess.run(["chmod", "+a", "everyone allow readextattr", donor], check=True)
    donor.chmod(0o444)
    previous_commit = listing["sha"]
    listing["sha"] = "e" * 40
    entries = {entry["rfilename"]: entry for entry in listing["siblings"]}
    old_entries = {name: entries[name].copy() for name in updated}
    old_files = {name: files[name] for name in updated}
    for name, data in updated.items():
        files[name] = data
        entries[name].update(size=len(data))
        if name == weight:
            entries[name]["lfs"] = {"sha256": hashlib.sha256(data).hexdigest()}
        else:
            entries[name]["blobId"] = blob(data)
    try:
        config = failure_model / "config.json"
        original_config = config.read_bytes()
        edited_config = original_config.replace(b'"num_hidden_layers": 1', b'"num_hidden_layers": 2')
        assert edited_config != original_config
        config.write_bytes(edited_config)
        before_edit = snapshot(failure_model)
        edited = pull(failure_home, "--from", str(donor), DYLD_INSERT_LIBRARIES=str(shim),
                      KAPITSA_REPAIR_FAIL_METADATA="1")
        check("pull: local config edits are refused before metadata writes",
              edited.returncode != 0 and "config.json" in edited.stderr and "bytes have changed" in edited.stderr
              and "repair-test: metadata write denied" not in edited.stderr and snapshot(failure_model) == before_edit,
              edited.stdout + edited.stderr)
        config.write_bytes(original_config)

        server.requests.clear()
        denied = pull(failure_home, "--from", str(donor), DYLD_INSERT_LIBRARIES=str(shim),
                      KAPITSA_REPAIR_FAIL_METADATA="1")
        fetched = {Path(path).name for path, span in server.requests if span}
        check("pull: a metadata write error leaves the installed pin untouched",
              denied.returncode != 0 and "repair-test: metadata write denied" in denied.stderr
              and weight in fetched and tokenizer not in fetched and snapshot(failure_model) == before_failure
              and not list(failure_model.parent.glob(".kapitsa-pin-repair.*")), denied.stdout + denied.stderr)

        server.requests.clear()
        repaired = pull(home, "--from", str(donor))
        fetched = {Path(path).name for path, span in server.requests if span}
        manifest = json.loads((model / ".kapitsa/manifest.json").read_bytes())
        check("pull: repaired pin publishes downloaded and reused managed bytes",
              repaired.returncode == 0 and manifest["commit"] == listing["sha"]
              and fetched == {weight, "README.md"} and (model / "local/note").read_bytes() == b"my note"
              and all((model / name).read_bytes() == data for name, data in files.items()),
              repaired.stdout + repaired.stderr)
        for rel, (_, original, _) in before.items():
            actual = metadata(model / rel)
            check(f"pull: repair preserves mode, ACL and xattrs at {rel}", actual == original,
                  f"expected={original!r}\nactual={actual!r}")
    finally:
        listing["sha"] = previous_commit
        for name in old_entries:
            entries[name].clear()
            entries[name].update(old_entries[name])
        files.update(old_files)


def download_checks(kapitsa, check, interruptions=False):
    config = json.dumps({"model_type": "qwen3_5", "linear_num_value_heads": 1,
                         "num_hidden_layers": 1}).encode()
    files = {"config.json": config, "model.safetensors": b"new weights",
             "README.md": b"new metadata", "tokenizer.json": b"unchanged",
             "chat_template.jinja": b"published", "NOTICE": b"no digest"}

    def blob(data):
        return hashlib.sha1(b"blob " + str(len(data)).encode() + b"\0" + data).hexdigest()

    listing = {"sha": "c" * 40, "siblings": []}
    for name, data in files.items():
        entry = {"rfilename": name, "size": len(data)}
        if name.endswith(".safetensors"):
            entry["lfs"] = {"sha256": hashlib.sha256(data).hexdigest()}
        elif name != "NOTICE":
            entry["blobId"] = blob(data)
        listing["siblings"].append(entry)

    class Hub(http.server.BaseHTTPRequestHandler):
        def log_message(self, *_):
            pass

        def do_GET(self):
            span = self.headers.get("Range")
            name = unquote(self.path.rsplit("/", 1)[-1])
            self.server.requests.append((self.path, span))
            if observe := self.server.observe:
                observe(self.path, span)
            if self.server.unavailable:
                self.send_error(404)
                return
            path = self.path.replace("/Test/resume/", "/test/resume/", 1)
            if path == f"/api/models/test/resume/revision/{self.server.old_commit}?blobs=true" and self.server.old_listing:
                data = self.server.old_listing
            elif path in ("/api/models/test/resume/revision/main?blobs=true",
                        "/api/models/test/resume/revision/refs%2Fpr%2F123?blobs=true",
                        "/api/models/test/resume/revision/refs%2Fpr%2F124?blobs=true"):
                data = json.dumps(listing).encode()
            elif path.startswith(f"/test/resume/resolve/{listing['sha']}/"):
                if (name not in files or name == self.server.missing
                        or (name == self.server.partial and span and not span.startswith("bytes=0-"))):
                    self.send_error(404)
                    return
                data = files[name]
                if name == "config.json" and not span and self.server.config_probe is not None:
                    data = self.server.config_probe
                if self.server.corrupt and name == "model.safetensors":
                    data = b"bad weights"
            else:
                self.send_error(404)
                return
            status = 200
            content_range = None
            if span:
                first, last = map(int, span.removeprefix("bytes=").split("-"))
                if name == self.server.partial:
                    last = min(last, self.server.prefix - 1)
                content_range = f"bytes {first}-{last}/{len(data)}"
                data = data[first:last + 1]
                status = 206
            self.send_response(status)
            self.send_header("Content-Length", str(len(data)))
            if content_range:
                self.send_header("Content-Range", content_range)
            self.end_headers()
            try:
                self.wfile.write(data)
            except (BrokenPipeError, ConnectionResetError):
                pass

    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Hub)
    server.requests = []
    server.unavailable = False
    server.corrupt = False
    server.missing = None
    server.partial = None
    server.observe = None
    server.config_probe = None
    server.old_commit = "a" * 40
    server.old_listing = None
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

            if interruptions:
                interrupted_pin_checks(root, env, server, listing, files, kapitsa, check)
                return

            pin_metadata_checks(root, env, server, listing, files, blob, kapitsa, check)

            def pull(home, model_ref="test/resume", *flags):
                return subprocess.run([kapitsa, "pull", model_ref, *flags],
                                      env=dict(env, KAPITSA_HOME=str(home)),
                                      capture_output=True, text=True, timeout=30)

            revision_home = root / "revision"
            result = pull(revision_home, "test/resume@refs/pr/123")
            downloaded = list((revision_home / "models").glob("*/model.safetensors"))
            check("pull: a revision with slashes is one URL segment",
                  result.returncode == 0 and len(downloaded) == 1
                  and downloaded[0].read_bytes() == files["model.safetensors"], result.stderr)

            neighbor = revision_home / "models" / "test--resume"
            result = pull(revision_home)
            assert result.returncode == 0, result.stderr
            pinned = downloaded[0].parent

            def snapshot(model):
                return {p.relative_to(model).as_posix(): p.read_bytes()
                        for p in model.rglob("*") if p.is_file()}

            neighbor_before = snapshot(neighbor)
            (pinned / "README.md").unlink()
            server.requests.clear()
            repaired = pull(revision_home, "test/resume@refs/pr/123")
            ranges = {path.rsplit("/", 1)[-1] for path, span in server.requests if span}
            check("pull: same-revision pinned repair fetches only the missing file",
                  repaired.returncode == 0 and ranges == {"README.md"}
                  and all((pinned / name).read_bytes() == data for name, data in files.items()),
                  f"ranged files={sorted(ranges)}\n{repaired.stderr}")

            (pinned / "README.md").unlink()
            before = snapshot(pinned)
            listing["sha"] = "d" * 40
            weight = next(e for e in listing["siblings"] if e["rfilename"] == "model.safetensors")
            old_digest = weight["lfs"]["sha256"]
            weight["lfs"]["sha256"] = hashlib.sha256(b"bad weights").hexdigest()
            server.missing = "model.safetensors"
            server.requests.clear()
            failed = pull(revision_home, "test/resume@refs/pr/123")
            requested = any(path.endswith(f"/{listing['sha']}/model.safetensors") and span
                            for path, span in server.requests)
            after = snapshot(pinned)
            check("pull: failed explicit-pin repair preserves old manifest and surviving files",
                  failed.returncode != 0 and requested and "404" in failed.stderr and after == before,
                  f"exit={failed.returncode}; weight requested={requested}; deleted={sorted(before.keys() - after.keys())}\n"
                  + failed.stderr)
            check("pull: failed explicit-pin repair leaves adjacent unpinned bytes unchanged",
                  snapshot(neighbor) == neighbor_before)
            listing["sha"] = "c" * 40
            weight["lfs"]["sha256"] = old_digest
            server.missing = None

            pin = "test/resume@refs/pr/123"
            home = root / "edited-pin"
            installed = pull(home, pin)
            assert installed.returncode == 0, installed.stderr
            model = home / "models" / pinned.name
            name = "chat_template.jinja"
            original, edited, incoming = files[name], b"localedit", b"upstream!"
            assert len(original) == len(edited) == len(incoming)
            (model / name).write_bytes(edited)
            (model / "README.md").unlink()  # an incomplete install revisits the named revision
            before = snapshot(model)
            entry = next(e for e in listing["siblings"] if e["rfilename"] == name)
            listing["sha"] = "d" * 40
            files[name], entry["blobId"] = incoming, blob(incoming)
            try:
                commit = listing.pop("sha")
                try:
                    no_sha = pull(home, pin, "--force")
                    check("pull: a repair with no incoming commit leaves the old install unchanged",
                          no_sha.returncode != 0 and snapshot(model) == before, no_sha.stderr)
                finally:
                    listing["sha"] = commit
                refused = pull(home, pin)
                check("pull: a moving revision refuses to replace a same-size local edit and names it",
                      refused.returncode != 0 and name in refused.stderr and "--force" in refused.stderr
                      and snapshot(model) == before,
                      f"exit={refused.returncode}, local edit preserved={(model / name).read_bytes() == edited}\n"
                      + refused.stderr)
                # Reinstall the edit if testing against an older binary which already replaced it.
                (model / name).write_bytes(edited)
                (model / "README.md").unlink(missing_ok=True)
                forced = pull(home, pin, "--force")
                check("pull: --force installs the moving revision over the named edit",
                      forced.returncode == 0 and (model / name).read_bytes() == incoming
                      and json.loads((model / ".kapitsa/manifest.json").read_bytes())["commit"] == "d" * 40,
                      forced.stderr)
            finally:
                listing["sha"] = "c" * 40
                files[name], entry["blobId"] = original, blob(original)

            # Use an older receipt that has no Git blob IDs. The previous commit is still available.
            home = root / "legacy-digest"
            model = home / "models" / pinned.name
            receipt = model / ".kapitsa/manifest.json"
            listing["sha"] = server.old_commit
            installed = pull(home, pin)
            assert installed.returncode == 0, installed.stderr
            old = json.loads(receipt.read_bytes())
            for f in old["files"]:
                f.pop("blob", None)
            receipt.write_text(json.dumps(old))
            server.old_listing = json.dumps(listing).encode()
            listing["sha"] = "b" * 40
            files[name], entry["blobId"] = incoming, blob(incoming)
            (model / "README.md").unlink()
            note = model / "README.md.kapitsa-tmp"
            note.write_bytes(b"keep my note")
            donor = root / "donor"
            donor.mkdir()
            (donor / "README.md").write_bytes(files["README.md"])
            before = snapshot(model)
            server.requests.clear()

            def edit_during_repair(path, span):
                if span and path.endswith("/" + name):
                    (model / name).write_bytes(edited)

            try:
                server.observe = edit_during_repair
                refused = pull(home, pin, "--from", str(donor))
                server.observe = None
                check("pull: a local edit during transfer is not lost at the swap",
                      refused.returncode != 0 and name in refused.stderr and snapshot(model) == dict(before, **{name: edited}),
                      refused.stderr)
                (model / name).write_bytes(original)
                (model / "README.md").unlink(missing_ok=True)
                receipt.write_text(json.dumps(old))
                note.write_bytes(b"keep my note")
                server.requests.clear()
                updated = pull(home, pin, "--from", str(donor))
                check("pull: a clean legacy Git file is verified at the previous commit before replacement",
                      updated.returncode == 0 and (model / name).read_bytes() == incoming
                      and any(f"/revision/{server.old_commit}?" in path for path, _ in server.requests), updated.stderr)
                check("pull: reuse does not consume a local file named like a transfer temporary",
                      note.exists() and note.read_bytes() == b"keep my note"
                      and (model / "README.md").read_bytes() == files["README.md"], updated.stderr)
            finally:
                server.observe = None
                server.old_listing = None
                listing["sha"] = "c" * 40
                files[name], entry["blobId"] = original, blob(original)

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
            server.unavailable = True
            server.requests.clear()
            completed = pull(home)
            check("pull: an unavailable listing keeps a completed install and explains the fallback",
                  completed.returncode == 0 and len(server.requests) == 1
                  and "could not check for updates" in completed.stderr, completed.stderr)

            server.unavailable = False
            template = "chat_template.jinja"
            original, published = files[template], b"upstream!"
            assert len(published) == len(original)
            siblings = listing["siblings"]
            listing["siblings"] = [dict(e) for e in siblings if e["rfilename"] != "NOTICE"]
            try:
                home = root / "refresh"
                model = home / "models" / "test--resume"
                manifest = model / ".kapitsa" / "manifest.json"
                initial = pull(home)
                assert initial.returncode == 0, initial.stderr
                assert json.loads(manifest.read_bytes())["commit"] == "c" * 40
                assert all((model / e["rfilename"]).read_bytes() == files[e["rfilename"]]
                           for e in listing["siblings"])
                server.requests.clear()
                inode, receipt_inode, receipt = model.stat().st_ino, manifest.stat().st_ino, manifest.read_bytes()
                same = pull(home)
                check("pull: same commit checks only the listing", same.returncode == 0 and server.requests == [
                    ("/api/models/test/resume/revision/main?blobs=true", None)], same.stderr)
                check("pull: same commit keeps the installed inode and manifest",
                      model.stat().st_ino == inode and manifest.stat().st_ino == receipt_inode
                      and manifest.read_bytes() == receipt, same.stderr)
                edited_home = root / "refresh-local-edit"
                edited_model = edited_home / "models" / "test--resume"
                edited_manifest = edited_model / ".kapitsa" / "manifest.json"
                installed = pull(edited_home)
                assert installed.returncode == 0, installed.stderr
                local = b"my longer chat template"
                (edited_model / template).write_bytes(local)
                note = next(e for e in listing["siblings"] if e["rfilename"] == "README.md")
                old_note = files["README.md"]
                try:
                    for revision, name in [("1" * 40, b"revision one"), ("2" * 40, b"revision two")]:
                        listing["sha"] = revision
                        files["README.md"] = name
                        note.update(size=len(name), blobId=blob(name))
                        server.requests.clear()
                        updated = pull(edited_home)
                        check("pull: preserve an edited file upstream left unchanged at " + revision[:1],
                              updated.returncode == 0 and (edited_model / template).read_bytes() == local
                              and (edited_model / "README.md").read_bytes() == name
                              and json.loads(edited_manifest.read_bytes())["commit"] == revision
                              and not any(path.endswith("/" + template) for path, _ in server.requests),
                              updated.stderr)
                    server.unavailable = True
                    try:
                        saved = next(f for f in json.loads(edited_manifest.read_bytes())["files"]
                                     if f["path"] == template)
                        assert saved["installed_size"] == len(local) != saved["size"] == len(original)
                        for state, body, complete in [("carried edit", local, True),
                                                      ("restored upstream bytes", original, True),
                                                      ("different bytes of upstream size", b"x" * len(original), False)]:
                            (edited_model / template).write_bytes(body)
                            before = snapshot(edited_model)
                            listed = subprocess.run([kapitsa, "list", "--json"],
                                                    env=dict(env, KAPITSA_HOME=str(edited_home)),
                                                    capture_output=True, text=True, timeout=15)
                            assert listed.returncode == 0, listed.stderr
                            [entry] = json.loads(listed.stdout)
                            server.requests.clear()
                            offline = pull(edited_home)
                            check("pull: offline completeness with " + state,
                                  (offline.returncode == 0) == complete and snapshot(edited_model) == before
                                  and len(server.requests) == 1, offline.stderr)
                            check("list: completeness with " + state, entry["complete"] == complete, listed.stdout)
                    finally:
                        server.unavailable = False
                        (edited_model / template).write_bytes(local)
                    repaired_note = (edited_model / "README.md").read_bytes()
                    (edited_model / "README.md").unlink()
                    (edited_model / template).write_bytes(local + b" again")
                    repaired = pull(edited_home)
                    check("pull: same-revision repair keeps an edited template",
                          repaired.returncode == 0 and (edited_model / "README.md").read_bytes() == repaired_note
                          and (edited_model / template).read_bytes() == local + b" again", repaired.stderr)
                    # A later upstream edit must still be compared to the original upstream digest.
                    files[template] = published
                    incoming = next(e for e in listing["siblings"] if e["rfilename"] == template)
                    incoming["blobId"] = blob(published)
                    listing["sha"] = "3" * 40
                    kept = snapshot(edited_model)
                    refused = pull(edited_home)
                    check("pull: a later upstream change still conflicts with a carried edit",
                          refused.returncode != 0 and template in refused.stderr and snapshot(edited_model) == kept,
                          refused.stderr)
                    (edited_model / "README.md").write_bytes(b"my local readme")
                    files["README.md"] = b"the next upstream readme"
                    note.update(size=len(files["README.md"]), blobId=blob(files["README.md"]))
                    kept = snapshot(edited_model)
                    refused = pull(edited_home)
                    conflicts = [line for line in refused.stderr.splitlines() if "Can't replace" in line]
                    check("pull: report both edited files without changing the installed copy",
                          refused.returncode != 0 and len(conflicts) == 2
                          and all(any("/" + name + ":" in line for line in conflicts) for name in (template, "README.md"))
                          and snapshot(edited_model) == kept, refused.stderr)
                    forced = pull(edited_home, "test/resume", "--force")
                    check("pull: force replaces both edited files",
                          forced.returncode == 0 and all((edited_model / name).read_bytes() == files[name]
                                                         for name in (template, "README.md")), forced.stderr)
                finally:
                    listing["sha"] = "c" * 40
                    files["README.md"] = old_note
                    note.update(size=len(old_note), blobId=blob(old_note))
                    files[template] = original
                    next(e for e in listing["siblings"] if e["rfilename"] == template)["blobId"] = blob(original)

                (model / "personal.txt").write_bytes(b"keep my note")
                (model / template).chmod(0o640)
                listing["sha"] = "d" * 40
                files[template] = published
                next(e for e in listing["siblings"] if e["rfilename"] == template)["blobId"] = blob(published)
                listing["siblings"] = [e for e in listing["siblings"] if e["rfilename"] != "README.md"]
                linked = home / "outside-note.txt"
                linked.hardlink_to(model / "personal.txt")
                before = snapshot(model)
                refused = pull(home)
                check("pull: refresh keeps an unmanaged hard link intact",
                      refused.returncode != 0 and "hard-linked" in refused.stderr and "personal.txt" in refused.stderr
                      and snapshot(model) == before and linked.samefile(model / "personal.txt"), refused.stderr)
                linked.unlink()
                late = model / "late.txt"

                def add_note(path, span):
                    if span and path.endswith("/" + template):
                        # Range requests arrive after the installed directory was cloned.
                        late.write_bytes(b"written while downloading")

                server.observe = add_note
                try:
                    refused = pull(home)
                finally:
                    server.observe = None
                check("pull: refuse to swap out a file created during refresh",
                      refused.returncode != 0 and "changed during refresh" in refused.stderr
                      and snapshot(model) == dict(before, **{"late.txt": b"written while downloading"}),
                      refused.stderr)
                if late.exists():
                    late.unlink()

                # The next listing otherwise offers a valid config and weights.
                offered = listing["siblings"]
                listing["siblings"] = [e for e in offered if e["rfilename"] != "tokenizer.json"]
                missing_tokenizer = pull(home)
                check("pull: refuse an incoming revision without tokenizer.json",
                      missing_tokenizer.returncode != 0 and "tokenizer.json" in missing_tokenizer.stderr
                      and snapshot(model) == before, missing_tokenizer.stderr)
                listing["siblings"] = offered
                server.requests.clear()
                updated = pull(home)
                latest = json.loads(manifest.read_bytes())["commit"]
                ranges = {path.rsplit("/", 1)[-1] for path, span in server.requests if span}
                check("pull: refresh a complete unpinned install when main changes",
                      updated.returncode == 0 and latest == listing["sha"]
                      and (model / template).read_bytes() == published and ranges == {template},
                      f"exit={updated.returncode}; commit={latest}; ranged files={sorted(ranges)}\n"
                      + updated.stderr)
                check("pull: prune a retired file, keep an unmanaged note and preserve the replaced file's mode",
                      not (model / "README.md").exists() and (model / "personal.txt").read_bytes() == b"keep my note"
                      and (model / template).stat().st_mode & 0o777 == 0o640, updated.stderr)
                listing["sha"] = "e" * 40
                listing["siblings"] = [e for e in listing["siblings"] if e["rfilename"] != template]
                (model / template).write_bytes(b"localedit")
                before = snapshot(model)
                refused = pull(home)
                check("pull: a refresh names an edited retired file and keeps the whole install",
                      refused.returncode != 0 and "Can't remove" in refused.stderr and template in refused.stderr
                      and snapshot(model) == before, refused.stderr)
                forced = pull(home, "test/resume", "--force")
                check("pull: force allows deleting an edited tracked file after backup",
                      forced.returncode == 0 and not (model / template).exists()
                      and json.loads(manifest.read_bytes())["commit"] == listing["sha"], forced.stderr)
                listing["sha"] = "f" * 40
                files["personal.txt"] = b"their note!"
                listing["siblings"].append({"rfilename": "personal.txt", "size": len(files["personal.txt"]),
                                            "blobId": blob(files["personal.txt"])})
                before = snapshot(model)
                blocked = pull(home, "test/resume", "--force")
                check("pull: force never takes over an unmanaged file",
                      blocked.returncode != 0 and "personal.txt" in blocked.stderr and snapshot(model) == before,
                      blocked.stderr)
            finally:
                files.pop("personal.txt", None)
                listing["sha"], listing["siblings"] = "c" * 40, siblings
                files[template] = original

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
            server.unavailable = False
            ple_checks(root, pull, snapshot, server, listing, files, blob, check)
            serve_refresh_checks(root, env, pull, snapshot, server, listing, files, blob, kapitsa, check)
    finally:
        server.shutdown()
        server.server_close()
        thread.join()


def serve_refresh_checks(root, env, pull, snapshot, server, listing, files, blob, kapitsa, check):
    import socket
    import time
    from urllib.request import urlopen

    here = Path(__file__).resolve().parent
    home = root / "serve-refresh"
    model = home / "models" / "test--resume"
    manifest = model / ".kapitsa" / "manifest.json"
    env = dict(env, HOME=str(root), KAPITSA_HOME=str(home))

    files.clear()
    tokenizer = here / "fixtures" / "splash_model" / "tokenizer"
    files.update({p.name: p.read_bytes() for p in tokenizer.iterdir() if p.is_file()})
    files["model.safetensors.index.json"] = b'{"weight_map":{"weight":"model.safetensors"}}'
    files["ngram_table.bin"] = b"n-gram table"
    original_template = files["chat_template.jinja"]

    def offer(commit, causal, *, weights=None):
        files["config.json"] = json.dumps({"model_type": "qwen3_5", "linear_num_value_heads": 1,
                                           "num_hidden_layers": 1, "causal": causal}).encode()
        files["model.safetensors"] = commit.encode() if weights is None else weights
        listing.update(sha=commit, siblings=[{"rfilename": name, "size": len(data), "blobId": blob(data)}
                                             for name, data in files.items()])
        server.requests.clear()

    def port():
        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            return str(s.getsockname()[1])

    # Native serve reads config.json but exits before loading weights in either revision.
    def native_args():
        return [kapitsa, "serve", "--private", "--port", port(), "--mem-budget", "1",
                "--model", "test/resume", "--context", "max"]

    def native():
        return subprocess.run(native_args(), env=env, capture_output=True, text=True, timeout=15)

    old, new = "1" * 40, "2" * 40
    offer(old, causal=False)
    installed = pull(home)
    assert installed.returncode == 0, installed.stderr
    before = snapshot(model)
    inode = model.stat().st_ino

    def splash(port, source):
        return [kapitsa, "serve", "--private", "--port", port, "--mem-budget", "1", "--engine", "splash",
                "--splash-binary", str(here / "fake_splash.py"), "--splash-model", source]

    # Splash loads the stand-in tokenizer without native weights and holds the serving lease.
    holder_port = port()
    with subprocess.Popen(splash(holder_port, str(model)), env=env, stdout=subprocess.DEVNULL,
                          stderr=subprocess.PIPE, text=True) as holder:
        ready = False
        try:
            deadline = time.monotonic() + 10
            while holder.poll() is None and time.monotonic() < deadline:
                try:
                    with urlopen(f"http://127.0.0.1:{holder_port}/v1/models", timeout=1) as response:
                        ready = response.status == 200
                except OSError:
                    time.sleep(0.05)
                if ready:
                    break
            if ready:
                offer(new, causal=True)
                held = native()
                check("serve: a second server reads the same revision while the slot is leased",
                      held.returncode == 2 and "is in use; keeping its installed revision" in held.stderr
                      and "noncausal (bidirectional)" in held.stderr and not server.requests
                      and snapshot(model) == before and model.stat().st_ino == inode,
                      f"exit={held.returncode}, Hub={server.requests!r}\n{held.stderr}")
        finally:
            if holder.poll() is None:
                holder.terminate()
            try:
                _, holder_log = holder.communicate(timeout=10)
            except subprocess.TimeoutExpired:
                holder.kill()
                _, holder_log = holder.communicate()
        assert ready, holder_log

    server.requests.clear()
    refreshed = native()
    check("serve: after the lease is released, native serve refreshes and reads the new revision",
          refreshed.returncode == 2 and "does not state the context" in refreshed.stderr
          and json.loads(manifest.read_bytes())["commit"] == new and model.stat().st_ino != inode
          and all((model / name).read_bytes() == data for name, data in files.items())
          and any(f"/resolve/{new}/model.safetensors" in path and span for path, span in server.requests),
          f"exit={refreshed.returncode}, Hub={server.requests!r}\n{refreshed.stderr}")

    before = snapshot(model)
    inode = model.stat().st_ino
    offer("3" * 40, causal=True)
    waiting_for_weights = threading.Event()
    release_response = threading.Event()

    def hold_weights(path, span):
        if span and path.endswith("/model.safetensors"):
            waiting_for_weights.set()
            release_response.wait(10)

    server.observe = hold_weights
    try:
        with subprocess.Popen(native_args(), env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                              text=True) as process:
            try:
                assert waiting_for_weights.wait(10), "native serve did not start the refresh download"
                process.terminate()
            finally:
                release_response.set()
                try:
                    _, stderr = process.communicate(timeout=15)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.communicate()
                    raise
        check("serve: SIGTERM during refresh stops rather than opening the installed copy",
              process.returncode == 130 and "Download stopped" in stderr
              and "using the installed copy" not in stderr.lower() and "does not state the context" not in stderr
              and snapshot(model) == before and model.stat().st_ino == inode
              and not list(model.parent.glob(".kapitsa-pin-repair.*")), stderr)
    finally:
        server.observe = None

    # An incompatible candidate must not stop startup on the installed config.
    for flag, reason in [(False, "noncausal (bidirectional)"), ("false", "config.json")]:
        offer(old, causal=flag)
        refused = native()
        check("serve: warn and use the installed config when incoming causal is " + repr(flag),
              refused.returncode == 2 and "Warning: using the installed copy" in refused.stderr
              and reason in refused.stderr and "does not state the context" in refused.stderr
              and snapshot(model) == before and model.stat().st_ino == inode, refused.stderr)

    # Pull must still refuse this conflict. Serve should reach the old config's CPU-only exit.
    weight = model / "model.safetensors"
    weight.write_bytes(b"x" * weight.stat().st_size)
    before = snapshot(model)
    offer("3" * 40, causal=True)
    refused = native()
    check("serve: warn and open the installed copy on a local edit conflict",
          refused.returncode == 2 and "Warning: using the installed copy" in refused.stderr
          and "Can't replace" in refused.stderr and "model.safetensors" in refused.stderr
          and "does not state the context" in refused.stderr
          and snapshot(model) == before and model.stat().st_ino == inode, refused.stderr)
    server.requests.clear()
    with socket.socket() as busy:
        busy.bind(("127.0.0.1", 0))
        busy.listen()
        refused = subprocess.run(splash(str(busy.getsockname()[1]), "test/resume"),
                                 env=env, capture_output=True, text=True, timeout=15)
    check("serve: a busy port prevents Splash from checking for a refresh",
          refused.returncode == 1 and "already in use" in refused.stderr and not server.requests
          and snapshot(model) == before,
          f"exit={refused.returncode}, Hub={server.requests!r}\n{refused.stderr}")

    # Start again from unedited weights, then edit a template without a recorded installed_size.
    weight.write_bytes(new.encode())
    template = model / "chat_template.jinja"
    template.write_bytes(template.read_bytes() + b"\n{# Local customization #}\n")
    before = snapshot(model)
    files["chat_template.jinja"] += b"\n{# Upstream customization #}\n"
    offer("3" * 40, causal=True)
    refused = native()
    check("serve: warn and use the installed copy on a longer template conflict",
          refused.returncode == 2 and "Warning: using the installed copy" in refused.stderr
          and "Can't replace" in refused.stderr and "chat_template.jinja" in refused.stderr
          and "does not state the context" in refused.stderr
          and snapshot(model) == before and model.stat().st_ino == inode, refused.stderr)

    server.unavailable = True
    try:
        offline = native()
        check("serve: use the installed copy offline with a longer local template",
              offline.returncode == 2 and "could not check for updates" in offline.stderr
              and "does not state the context" in offline.stderr and snapshot(model) == before, offline.stderr)
        weight.write_bytes(b"short")
        incomplete = native()
        check("serve: don't fall back to a truncated weight file offline",
              incomplete.returncode == 1 and "was not found on Hugging Face" in incomplete.stderr
              and "Using the installed copy" not in incomplete.stderr, incomplete.stderr)
    finally:
        weight.write_bytes(new.encode())
        server.unavailable = False

    template.write_bytes(original_template)
    receipt = manifest.read_bytes()
    upper_weight = model / "model.SAFETENSORS"
    server.unavailable = True
    try:
        outside_template = root / template.name
        outside_template.write_bytes(original_template)
        template.unlink()
        template.symlink_to(outside_template)
        before = snapshot(model)
        refusal = native()
        check("serve: refuse a symlinked template offline even when its target matches",
              refusal.returncode == 1 and "was not found on Hugging Face" in refusal.stderr
              and "using the installed copy" not in refusal.stderr.lower() and snapshot(model) == before
              and template.is_symlink() and template.readlink() == outside_template, refusal.stderr)
        template.unlink()
        template.write_bytes(original_template)

        manifest.write_text(json.dumps(dict(json.loads(receipt), files=[])))
        before = snapshot(model)
        refusal = native()
        check("serve: don't treat a manifest with no files as a complete offline install",
              refusal.returncode == 1 and "installed manifest does not match" in refusal.stderr
              and "using the installed copy" not in refusal.stderr.lower() and snapshot(model) == before,
              refusal.stderr)

        upper_receipt = json.loads(receipt)
        entry = next(f for f in upper_receipt["files"] if f["path"] == weight.name)
        entry["path"] = upper_weight.name
        manifest.write_text(json.dumps(upper_receipt))
        weight.rename(upper_weight)
        offline = native()
        assert offline.returncode == 2 and "could not check for updates" in offline.stderr, offline.stderr
        upper_weight.write_bytes(b"short")
        before = snapshot(model)
        refusal = native()
        check("serve: don't fall back to a truncated upper-case .SAFETENSORS file offline",
              refusal.returncode == 1 and "was not found on Hugging Face" in refusal.stderr
              and "using the installed copy" not in refusal.stderr.lower() and snapshot(model) == before,
              refusal.stderr)
    finally:
        if template.is_symlink():
            template.unlink()
            template.write_bytes(original_template)
        upper_weight.unlink(missing_ok=True)
        weight.write_bytes(new.encode())
        manifest.write_bytes(receipt)
        server.unavailable = False

    offer("3" * 40, causal=True, weights=new.encode())
    protected = ("tokenizer.json", "model.safetensors", "model.safetensors.index.json", "ngram_table.bin")
    for name in protected:
        path = model / name
        assert path.read_bytes() == files[name]
        path.write_bytes(files[name] + b"\n")
    before = snapshot(model)
    refused = pull(home)
    for name in protected:
        check("pull: refuse to carry a local edit to unchanged upstream " + name,
              refused.returncode != 0 and any("Can't replace " in line and f"/{name}:" in line
                                               for line in refused.stderr.splitlines())
              and snapshot(model) == before and model.stat().st_ino == inode, refused.stderr)

    for name in protected[1:]:
        (model / name).write_bytes(files[name])
    before = snapshot(model)
    server.unavailable = True
    try:
        incomplete = native()
        check("serve: don't treat a size-changing tokenizer edit as a complete offline install",
              incomplete.returncode == 1 and "was not found on Hugging Face" in incomplete.stderr
              and "using the installed copy" not in incomplete.stderr.lower() and snapshot(model) == before,
              incomplete.stderr)
    finally:
        server.unavailable = False


def ple_checks(root, pull, snapshot, server, listing, files, blob, check):
    pin = "test/resume@refs/pr/123"
    table = "ngram_table.bin"
    shard_table = "ple.safetensors"
    text = {"linear_num_value_heads": 1, "num_hidden_layers": 1, "hidden_size": 256,
            "num_attention_heads": 1, "num_key_value_heads": 1, "linear_key_head_dim": 128,
            "linear_value_head_dim": 128, "num_experts": 32, "num_experts_per_tok": 1,
            "moe_intermediate_size": 64, "indexer_n_heads": 1, "indexer_head_dim": 128,
            "indexer_budget": 4, "indexer_compress_ratio": 4}
    configs = {
        "disabled": dict(text, model_type="qwen4_exp", ple_layer_ids=[]),
        "enabled": {"model_type": "qwen4_exp", "text_config": dict(text, model_type="qwen4_exp_text", ple_layer_ids=[1])},
    }

    def offer(commit, ple, tables=None, hashless=()):
        files.clear()
        files.update({"config.json": json.dumps(configs[ple]).encode(), "model.safetensors": commit.encode(),
                      "README.md": commit.encode(), "tokenizer.json": b"{}"})
        files.update(tables or {})
        listing.update(sha=hashlib.sha1(commit.encode()).hexdigest(), siblings=[
            {"rfilename": name, "size": len(data), **({} if name in hashless else {"blobId": blob(data)})}
            for name, data in files.items()])
        server.requests.clear()

    home = root / "ple-edited-config"
    model = home / "models" / "test--resume"
    tables = {table: b"original table"}
    offer("edited-ple-before", "disabled", tables)
    installed = pull(home)
    assert installed.returncode == 0, installed.stderr
    (model / "config.json").write_text(json.dumps(configs["enabled"]))
    (model / table).write_bytes(b"")
    before = snapshot(model)
    offer("edited-ple-after", "disabled", tables)
    refused = pull(home)
    check("PLE: retained config cannot publish a truncated required table",
          refused.returncode != 0 and table in refused.stderr and snapshot(model) == before, refused.stderr)

    for i, (label, tables, hashless) in enumerate([
        ("missing", {}, ()),
        ("nested only", {"other/" + table: b"incoming"}, ()),
        ("GGUF only", {"ple.gguf": b"incoming"}, ()),
        ("empty", {table: b""}, ()),
        ("no checksum", {table: b"incoming"}, (table,)),
    ]):
        offer("incoming", "enabled", tables, hashless)
        home = root / f"ple-generic-{i}"
        model = home / "models" / "test--resume"
        (model / ".kapitsa").mkdir(parents=True)
        (model / ".kapitsa" / "lock").touch()
        (model / "config.json").write_text(json.dumps(configs["disabled"]))
        (model / table).write_bytes(b"stale123")
        before = snapshot(model)
        result = pull(home)
        check(f"PLE generic pull rejects {label} and keeps old files",
              result.returncode != 0 and "n-gram table" in result.stderr and snapshot(model) == before
              and not any(span for _, span in server.requests),
              f"exit={result.returncode}, unchanged={snapshot(model) == before}\n{result.stderr}")

    for i, (label, old_tables, incoming, expected) in enumerate([
        ("unlisted stale table", {table: b"old table"}, {}, False),
        ("hashless stale table", {table: b"old table"}, {table: b"new table"}, False),
        ("unlisted table shadows incoming table", {shard_table: b"old table"}, {table: b"new table"}, False),
        ("incoming table replaces same-size old bytes", {table: b"old table"}, {table: b"new table"}, True),
        ("incoming table matches existing bytes", {table: b"new table"}, {table: b"new table"}, True),
        ("incoming sharded table", {}, {shard_table: b"new table"}, True),
    ]):
        home = root / f"ple-pin-{i}"
        model = home / "models" / "test--resume@refs%2Fpr%2F123"
        offer("old", "disabled", old_tables)
        result = pull(home, pin)
        assert result.returncode == 0, result.stderr
        (model / "README.md").unlink()
        before = snapshot(model)
        inode = model.stat().st_ino
        offer("new", "enabled", incoming, (table,) if label.startswith("hashless") else ())
        if expected and i == 3:
            server.missing = table
            result = pull(home, pin)
            server.missing = None
            check("PLE pin repair keeps old files when the listed table cannot be fetched",
                  result.returncode != 0 and "404" in result.stderr and snapshot(model) == before
                  and model.stat().st_ino == inode, result.stderr)
        result = pull(home, pin)
        if expected:
            published = result.returncode == 0 and model.stat().st_ino != inode
            check(f"PLE pin repair commits {label}", published
                  and all((model / name).read_bytes() == data for name, data in files.items()), result.stderr)
        else:
            check(f"PLE pin repair rejects {label} and keeps installed files",
                  result.returncode != 0 and "n-gram table" in result.stderr and snapshot(model) == before
                  and model.stat().st_ino == inode and not list(model.parent.glob(".kapitsa-pin-repair.*")),
                  f"exit={result.returncode}, unchanged={snapshot(model) == before}\n{result.stderr}")

    home = root / "ple-pin-edited-config"
    model = home / "models" / "test--resume@refs%2Fpr%2F123"
    offer("old", "disabled", {table: b"old table"})
    result = pull(home, pin)
    assert result.returncode == 0, result.stderr
    (model / "README.md").unlink()
    (model / "config.json").write_bytes(files["config.json"].replace(b"256", b"257"))
    before = snapshot(model)
    inode = model.stat().st_ino
    offer("new", "enabled", {table: b"new table"})
    result = pull(home, pin)
    check("PLE pin repair refuses to overwrite an edited config.json",
          result.returncode != 0 and "config.json" in result.stderr and "bytes have changed" in result.stderr
          and snapshot(model) == before and model.stat().st_ino == inode, result.stderr)
    result = pull(home, pin, "--force")
    check("PLE pin repair with --force can replace the edited config.json",
          result.returncode == 0 and model.stat().st_ino != inode
          and all((model / name).read_bytes() == data for name, data in files.items()), result.stderr)

    home = root / "ple-incomplete-unpinned"
    offer("old", "disabled", {table: b"old table"})
    result = pull(home)
    assert result.returncode == 0, result.stderr
    model = home / "models" / "test--resume"
    (model / "README.md").unlink()
    before = snapshot(model)
    offer("new", "enabled", {table: b"new table"})
    server.missing = table
    result = pull(home)
    server.missing = None
    result_files = {name: data for name, data in snapshot(model).items() if not name.startswith(".kapitsa/parts/")}
    check("PLE generic pull keeps old model and manifest if the listed table is unavailable",
          result.returncode != 0 and "404" in result.stderr and result_files == before, result.stderr)
    files[table] = b"bad table"
    result = pull(home)
    check("PLE generic pull keeps old model and manifest if the fetched table fails its checksum",
          result.returncode != 0 and "checksum mismatch" in result.stderr and snapshot(model) == before, result.stderr)
    files[table] = b"new table"
    cache = root / "hf" / "hub" / "models--test--resume"
    target = cache / "blobs" / blob(files[table])
    target.parent.mkdir(parents=True)
    target.write_bytes(b"bad table")
    cached = cache / "snapshots" / listing["sha"] / table
    cached.parent.mkdir(parents=True)
    cached.symlink_to(target)
    server.requests.clear()
    result = pull(home)
    check("PLE generic pull downloads the incoming table instead of reusing a corrupt HF blob",
          result.returncode == 0 and all((model / name).read_bytes() == data for name, data in files.items())
          and any(path.endswith("/" + table) and span for path, span in server.requests), result.stderr)
    target.write_bytes(files[table])
    home = root / "ple-hf-cache"
    model = home / "models" / "test--resume"
    server.requests.clear()
    result = pull(home)
    config_requests = [span for path, span in server.requests if path.endswith("/config.json")]
    check("PLE generic pull reuses a verified HF blob and the checked config response",
          result.returncode == 0 and all((model / name).read_bytes() == data for name, data in files.items())
          and not any(path.endswith("/" + table) for path, _ in server.requests) and config_requests == [None],
          result.stderr)
    before = snapshot(model)
    server.requests.clear()
    server.unavailable = True
    result = pull(home)
    server.unavailable = False
    check("completed PLE pull keeps its install when the listing is unavailable",
          result.returncode == 0 and len(server.requests) == 1 and snapshot(model) == before, result.stderr)

    home = root / "ple-changing-donor"
    model = home / "models" / "test--resume"
    donor = root / "weights-donor.safetensors"
    offer("donor-before", "disabled")
    result = pull(home)
    assert result.returncode == 0, result.stderr
    before = snapshot(model)
    offer("donor-after", "enabled", {table: b"added table"})
    donor.write_bytes(files["model.safetensors"])

    def replace_donor(path, span):
        if path.endswith("/" + table) and span:
            donor.write_bytes(b"x" * len(files["model.safetensors"]))

    server.observe = replace_donor
    try:
        result = pull(home, "test/resume", "--from", str(donor))
    finally:
        server.observe = None
    check("PLE refresh refuses a verified donor that changes before the copy",
          result.returncode != 0 and "changed while reusing model.safetensors" in result.stderr
          and donor.read_bytes() != files["model.safetensors"] and snapshot(model) == before, result.stderr)

    home = root / "ple-config-tmp"
    offer("old", "disabled", {table: b"old table"})
    result = pull(home)
    assert result.returncode == 0, result.stderr
    model = home / "models" / "test--resume"
    (model / "README.md").unlink()
    unrelated = model / "config.json.tmp"
    unrelated.mkdir()
    (unrelated / "note").write_bytes(b"keep me")
    unrelated.chmod(0o750)
    offer("new", "enabled", {table: b"new table"})
    result = pull(home)
    check("PLE pull preserves the contents and mode of the unrelated config.json.tmp directory",
          result.returncode == 0 and unrelated.stat().st_mode & 0o777 == 0o750
          and snapshot(unrelated) == {"note": b"keep me"}
          and all((model / name).read_bytes() == data for name, data in files.items())
          and [span for path, span in server.requests if path.endswith("/config.json")] == [None], result.stderr)

    home = root / "ple-config-staging-fails"
    offer("old", "disabled", {table: b"current table"})
    result = pull(home)
    assert result.returncode == 0, result.stderr
    model = home / "models" / "test--resume"
    (model / "README.md").unlink()
    parts = model / ".kapitsa" / "parts"
    if parts.exists():
        parts.rmdir()
    parts.write_bytes(b"keep me")
    before = snapshot(model)
    offer("new", "enabled", {table: b"current table"})
    result = pull(home)
    check("PLE pull leaves the model and manifest alone if it cannot stage the config",
          result.returncode != 0 and snapshot(model) == before
          and not any(span for _, span in server.requests), result.stderr)

    for with_digest in (True, False):
        home = root / f"config-dispatch-{with_digest}"
        model = home / "models" / "test--resume"
        offer("old", "disabled")
        result = pull(home)
        assert result.returncode == 0, result.stderr
        (model / "README.md").unlink()
        before = snapshot(model)
        offer("new", "enabled", hashless=() if with_digest else ("config.json",))
        probe = json.dumps({"model_type": "qwen3_5", "linear_num_value_heads": 1, "num_hidden_layers": 1}).encode()
        probe = probe.ljust(len(files["config.json"]))
        server.config_probe = probe
        result = pull(home)
        server.config_probe = None
        config_requests = [span for path, span in server.requests if path.endswith("/config.json")]
        if with_digest:
            check("pull rejects a config probe that disagrees with the listing before family dispatch",
                  result.returncode != 0 and "size or checksum" in result.stderr
                  and snapshot(model) == before and not any(span for _, span in server.requests), result.stderr)
        else:
            check("pull installs the classified bytes when the listed config has no digest",
                  result.returncode == 0 and (model / "config.json").read_bytes() == probe
                  and config_requests == [None], result.stderr)

    home = root / "ple-unpinned"
    offer("old", "disabled")
    result = pull(home)
    assert result.returncode == 0, result.stderr
    model = home / "models" / "test--resume"
    before = snapshot(model)
    offer("new", "enabled")
    result = pull(home)
    check("completed unpinned refresh refuses an incoming config that needs a missing table",
          result.returncode != 0 and "n-gram table" in result.stderr and snapshot(model) == before
          and not any(span for _, span in server.requests), result.stderr)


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
    results = []

    def report(name, ok, detail=""):
        results.append(bool(ok))
        print(("PASS " if ok else "FAIL ") + name)
        if not ok and detail:
            print(detail)

    kapitsa = str(Path(sys.argv[1] if len(sys.argv) > 1 else "build/kapitsa").resolve())
    args = sys.argv[2:]
    if args not in ([], ["--interruptions"], ["--all"]):
        sys.exit("usage: test_hub_download.py [kapitsa] [--interruptions|--all]")
    if args != ["--interruptions"]:
        download_checks(kapitsa, report)
        auth_checks(kapitsa, report)
    if args:
        download_checks(kapitsa, report, interruptions=True)
    print(f"Hub checks: {sum(results)} passed, {results.count(False)} failed")
    sys.exit(not all(results))
