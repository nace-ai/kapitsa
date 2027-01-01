#!/usr/bin/env python3
"""The community results' checks and table (tools/community_check.py, tools/community_table.py), offline.

usage: test_community.py [BUILD_DIR]   (default: build; needs BUILD_DIR/bench_test for the sample results, and
                                        jsonschema: pip install jsonschema)

Sample results come from `bench_test result` (a made-up run, as `kapitsa bench` writes it). The checker must accept
them and refuse each kind of implausible one; the labels must follow; the table must group by Mac, then model and
precision, with units and the contention marks; and the pull request check must work end to end against a stand-in
GitHub API: the files read as data at the head commit, the labels set, the report in the job summary.
"""
import copy, glob, http.server, json, os, re, shutil, socketserver, subprocess, sys, tempfile, threading, urllib.parse

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.normpath(os.path.join(HERE, ".."))
BUILD = os.path.abspath(sys.argv[1] if len(sys.argv) > 1 else os.path.join(REPO, "build"))
sys.path.insert(0, os.path.join(REPO, "tools"))
import build_leaderboard_data as lb  # noqa: E402
import community_check as cc  # noqa: E402
import community_table as ct  # noqa: E402
import models_table as mt  # noqa: E402

FAILS = []


def check(ok, name, detail=""):
    print(("PASS " if ok else "FAIL ") + name + ("" if ok or not detail else f"  ({detail})"), flush=True)
    if not ok:
        FAILS.append(name)


def sample(quick=False):
    out = subprocess.run([os.path.join(BUILD, "bench_test"), "result"] + (["quick"] if quick else []), capture_output=True,
                         text=True, check=True).stdout
    return json.loads(out)


import jsonschema  # noqa: E402

schema = json.load(open(os.path.join(REPO, "bench", "community", "schema.json")))
cat, macs, versions = cc.catalog(), cc.mac_models(), cc.known_versions(use_git=False)

# ---------------------------------------------------------------- what the checker knows
check(list(cat) == ["qwen3.5-4b", "qwen3.5-9b", "qwen3.8-27b", "qwen3.6-35b-a3b", "qwen4-35b-a3b", "qwen3.8-flash-next",
                   "nemotron-labs-dory1.0-4b", "nemotron-3-nano-4b", "nemotron-nano-9b-v2", "nemotron-3.5-lightning", "nemotron-3.5-bolt",
                   "nemotron-3.5-super-vl", "flint",
                   "ornith-1.5-35b-a3b", "clover-35b-a3b", "hy4-flash", "inkling-2-mini"], "the catalog's models, in order",
      str(list(cat)))
check(cat["qwen3.6-35b-a3b"]["variants"] == {"4bit": "4-bit", "5bit": "5-bit", "6bit": "6-bit", "8bit": "8-bit", "bf16": "bf16",
                                                   "16gb": "2-bit experts", "q5": "Nace Q5"},
      "the 35B's precisions", str(cat["qwen3.6-35b-a3b"]["variants"]))
# every variant in catalog.cpp is found by the checker: a comment between a variant's `{.name` and its `.quant` hid the 4B's and the 9B's 4-bit
# (and the 35B's) from it, and a result for them was refused (kapitsa#1149, 10 Nov 2026)
_src = open(os.path.join(REPO, "src", "hub", "catalog.cpp")).read()
_n_variants = len(re.findall(r"^\s*\.quant\s*=", _src, re.M))
check(sum(len(m["variants"]) for m in cat.values()) == _n_variants, "the checker finds every variant of catalog.cpp",
      f"{sum(len(m['variants']) for m in cat.values())} found, {_n_variants} `.quant =` initializer fields in the source")
_model9 = next(m for m in mt.parse_catalog(_src) if m["name"] == "qwen3.5-9b")
check(cat["qwen3.5-9b"] == {"title": _model9["title"], "variants": {"4bit": "4-bit", "q4": "Nace Q4", "q5": "Nace Q5"}}
      and [v["name"] for v in _model9["variants"]] == ["4bit", "q4", "q5"],
      "the community checker and models table read the same 9B row through catalog overloads")
check(cat["nemotron-3.5-bolt"]["variants"] == {"24gb": "NVIDIA 24 GB"} and cat["qwen3.5-4b"]["title"] == "Qwen3.5-4B",
      "Bolt's precision and the 4B's title")
check(macs["Mac16,7"]["name"] == "MacBook Pro (16-inch, 2024)" and len(macs) >= 58, "the Mac table")
check(cat["qwen3.8-flash-next"]["variants"] == {"4bit": "4-bit", "q4": "4-bit Nace", "64gb": "2-bit experts"},
      "a variant whose .quant string spans several lines is still read", str(cat["qwen3.8-flash-next"]["variants"]))
check(versions, "a known version from CMakeLists.txt", str(versions))

# ---------------------------------------------------------------- accepted, refused, warned
full, quick = sample(), sample(True)
for name, r in (("full", full), ("quick", quick)):
    errs = list(jsonschema.Draft202012Validator(schema).iter_errors(r))
    e, w = cc.check_result(r, cat, macs, versions)
    check(not errs and not e, f"a {name} result passes", "; ".join([x.message for x in errs] + e))
    check(any("CONTENTION" in x for x in w), f"its contention flag is a warning, not an error ({name})")


def refused(change, why, text, schema_only=False, existing=()):
    r = copy.deepcopy(full)
    change(r)
    errs = [x.message for x in jsonschema.Draft202012Validator(schema).iter_errors(r)]
    e = [] if errs else cc.check_result(r, cat, macs, versions, existing=existing)[0]
    hit = errs if schema_only else e
    check(bool(hit) and (schema_only or any(text in x for x in e)), f"refused: {why}", str(errs + e)[:300])


other = copy.deepcopy(full)
refused(lambda r: r["kapitsa"].update(version="0.0.9"), "a version never released", "not a released version")
refused(lambda r: r["model"].update(name="llama-3-8b", catalog=False), "a model outside the catalog", "not in the catalog")
refused(lambda r: r["model"].update(variant="3bit"), "a precision the model has not", "has no variant")
refused(lambda r: r["model"].update(precision="6-bit"), "a precision that is not its variant's", "precision")
refused(lambda r: r["model"].update(title="Qwen3.6-35B"), "a wrong title", "title")
refused(lambda r: r.update(mode="context"), "a --ctx report", "not a standard community run")
refused(lambda r: r.update(mode="context-quick"), "a --quick --ctx report", "not a standard community run")
refused(lambda r: r.update(mode="prefill"), "a --prefill-chunk report", "not a standard community run")
refused(lambda r: r.update(mode="prefill-quick"), "a --quick --prefill-chunk report", "not a standard community run")
lightning = copy.deepcopy(full)  # what kapitsa bench writes for Lightning: DSpark decoding, with its drafter
lightning["model"].update(name="nemotron-3.5-lightning", title=cat["nemotron-3.5-lightning"]["title"], variant="nvfp4",
                          precision=cat["nemotron-3.5-lightning"]["variants"]["nvfp4"], decoding="DSpark",
                          drafter="nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-NVFP4-DSpark@" + "0" * 40)
errs = [x.message for x in jsonschema.Draft202012Validator(schema).iter_errors(lightning)]
e = cc.check_result(lightning, cat, macs, versions)[0]
check(not errs and not any("decoding" in x or "drafter" in x for x in e), "DSpark decoding (Lightning) passes", str(errs + e)[:300])
refused(lambda r: r["model"].update(decoding="DSpark", drafter=None), "DSpark decoding without its drafter", "drafter")
# KFlash (the Qwen default since 0.2.0) and prompt lookup (the Nemotron Nano 4B), issue #295
kflash = copy.deepcopy(full)
kflash["model"].update(decoding="KFlash", decoding_detail="KFlash speculative decoding (DFlash2 lattice, tree verify)")
lookup = copy.deepcopy(full)
lookup["model"].update(name="nemotron-3-nano-4b", title=cat["nemotron-3-nano-4b"]["title"], variant="fp8",
                       precision=cat["nemotron-3-nano-4b"]["variants"]["fp8"], decoding="prompt-lookup",
                       decoding_detail="prompt-lookup speculative decoding (up to 4 drafts per cycle)", drafter=None)
for name, r in (("KFlash decoding with its drafter", kflash), ("prompt-lookup decoding, no drafter", lookup)):
    errs = [x.message for x in jsonschema.Draft202012Validator(schema).iter_errors(r)]
    e = cc.check_result(r, cat, macs, versions)[0]
    check(not errs and not any("decoding" in x or "drafter" in x for x in e), f"{name} passes", str(errs + e)[:300])
refused(lambda r: r["model"].update(decoding="KFlash", drafter=None), "KFlash decoding without its drafter", "drafter")
# The engine writes this shape for Flint self-speculation, and at its own defaults (engine.h: 4096, 180000) it runs to 145-158
# characters; the schema's 120 cap refused every such result, including kapitsa#1203's M5 Pro Flint result. The cap is 200, and
# the string below is that result's own, so this case would fail at 120 and passes at 200.
selfspec = copy.deepcopy(full)
_detail = ("plain decoding, self-speculative from 180000-token prompts (2 drafts per cycle, their full attention over the last "
           "4096 positions), KFlash (none)")
selfspec["model"].update(decoding="plain", decoding_detail=_detail, drafter=None)
check(len(_detail) > 120, "the Flint self-speculative detail is longer than the old 120 cap", str(len(_detail)))
errs = [x.message for x in jsonschema.Draft202012Validator(schema).iter_errors(selfspec)]
e = cc.check_result(selfspec, cat, macs, versions)[0]
check(not errs and not any("decoding" in x or "drafter" in x for x in e),
      "a Flint result whose detail is 145 characters passes (kapitsa#1203)", str(errs + e)[:300])
refused(lambda r: r["model"].update(decoding="KFlash (DFlash2)"), "a decoding name outside the schema's", "", schema_only=True)
for detail, want in (("KFlash speculative decoding (DFlash2 lattice, tree verify)", "KFlash"),
                     ("KFlash speculative decoding (DFlash2 lattice, tree verify), KFlash (DFlash2)", "KFlash"),
                     ("prompt-lookup speculative decoding (up to 4 drafts per cycle)", "prompt-lookup"),
                     ("a server kapitsa bench did not start (KAPITSA_BENCH_SERVER)", "unknown")):
    model = {"decoding": "unknown", "decoding_detail": detail}
    got = ct.decoding(model)
    check(lb.trim({"model": model})["model"]["decoding"] == want, f"the leaderboard labels the same run {want}")
    check(got == want, f"the table names a result 0.2.0-0.2.14 recorded as unknown by its detail: {want}", got)
check(ct.decoding({"decoding": "DFlash2", "decoding_detail": "KFlash speculative decoding"}) == "DFlash2",
      "the table keeps a recorded decoding as it is")
dory = copy.deepcopy(full)
dory["model"].update(name="nemotron-labs-dory1.0-4b", title="Nemotron-Labs Dory1.0 4B", variant="nvfp4",
                     precision=cat["nemotron-labs-dory1.0-4b"]["variants"]["nvfp4"])
e = cc.check_result(dory, cat, macs, versions)[0]
check(not any("title" in x for x in e), "a title from an earlier release passes (Dory's, until 0.1.35)", str(e))
check(ct.model_name(dory["model"]) == "Nemotron Dory1.0 4B", "the table names a model as the catalog does now",
      ct.model_name(dory["model"]))

# The 0.2.35 release made two results under the variants `kquant` and `kquant5`, which the catalog now calls q4 and q5. Those
# published files are read as they are (never rewritten): the checker maps the old names, the table keeps what they say.
_RES = os.path.join(REPO, "bench", "community", "results")
for _name, _old, _precision in (("kapitsa-bench-2026-11-12-m2-max-qwen3.8-27b-kquant-22d879.json", "kquant", "kquant"),
                                ("kapitsa-bench-2026-11-12-m5-pro-qwen3.6-35b-a3b-kquant5-b460e8.json", "kquant5", "KQuant Q5")):
    _r = json.load(open(os.path.join(_RES, _name), encoding="utf-8"))
    check(_r["model"]["variant"] == _old and _r["model"]["precision"] == _precision,
          f"{_name} is the published file, with its original variant and precision", str(_r["model"]))
    check(not list(jsonschema.Draft202012Validator(schema).iter_errors(_r)), f"{_name} still follows the schema")
    _e, _w = cc.check_result(_r, cat, macs, versions | {_r["kapitsa"]["version"]})
    check(not _e, f"the published {_old} result passes the checker", str(_e))
    _bad = copy.deepcopy(_r)
    _bad["model"]["precision"] = "something else"
    check(any("precision" in x for x in cc.check_result(_bad, cat, macs, versions | {_r["kapitsa"]["version"]})[0]),
          f"a {_old} result with a made-up precision is still refused")
    _bad = copy.deepcopy(_r)
    _bad["model"]["variant"] = _old + "9"
    check(any("no variant" in x for x in cc.check_result(_bad, cat, macs, versions | {_r["kapitsa"]["version"]})[0]),
          f"an unknown old variant ({_old}9) is still refused")


def prompts(r, sizes):
    for p, n in zip(r["results"]["prefill"], sizes):
        p.update(prompt_tokens=n, tps=round(n / p["ttft_s"], 1))


# src/bench/protocol.cpp reference_prompt_tokens("hy4"), not the Qwen fallback (kapitsa#1473).
for mode, source, counts in (("full", full, (4175, 16065)), ("quick", quick, (4175,))):
    hy4 = copy.deepcopy(source)
    hy4["model"].update(name="hy4-flash", title=cat["hy4-flash"]["title"], variant="4bit",
                        precision=cat["hy4-flash"]["variants"]["4bit"])
    prompts(hy4, counts)
    e = cc.check_result(hy4, cat, macs, versions)[0]
    check(not e, f"Hy4's {mode} prompts pass against its runtime reference", str(e))
    r = copy.deepcopy(hy4)
    prompts(r, (4133, 16286))
    e = cc.check_result(r, cat, macs, versions)[0]
    check(any("not within 1% of 4175" in x for x in e), f"refused: Hy4 {mode} with Qwen's prompt sizes", str(e))
    for i, count in enumerate(counts):
        for sign in (-1, 1):
            for delta, accepted in ((int(count * 0.01), True), (int(count * 0.01) + 1, False)):
                changed = list(counts)
                changed[i] += sign * delta
                r = copy.deepcopy(hy4)
                prompts(r, changed)
                e = cc.check_result(r, cat, macs, versions)[0]
                check((not e) == accepted, f"Hy4 {mode} {r['results']['prefill'][i]['size']}: {sign * delta:+} tokens "
                      f"{'passes' if accepted else 'is refused'} at the 1% limit", str(e))


flint = copy.deepcopy(full)  # what kapitsa bench writes for Flint: its prompts as Flint's own tokenizer counts them, T = 1.0
flint["model"].update(name="flint", title=cat["flint"]["title"], variant="4bit", precision=cat["flint"]["variants"]["4bit"])
flint["protocol"]["temperature"] = 1.0
prompts(flint, (3873, 15065))
e = cc.check_result(flint, cat, macs, versions)[0]
check(not e, "Flint's prompts pass against its own reference (3,874 and 15,066 tokens)", str(e))
r = copy.deepcopy(flint)
prompts(r, (4133, 16286))
e = cc.check_result(r, cat, macs, versions)[0]
check(any("not within 1% of 3874" in x for x in e), "refused: Flint with the Qwen templates' prompt sizes", str(e))
r = copy.deepcopy(flint)
r["protocol"]["temperature"] = 0.6
e = cc.check_result(r, cat, macs, versions)[0]
check(any("protocol temperature is 0.6" in x for x in e), "refused: Flint writing at 0.6, not its 1.0", str(e))
del r["protocol"]["temperature"]
e = cc.check_result(r, cat, macs, versions)[0]
check(not e and not list(jsonschema.Draft202012Validator(schema).iter_errors(r)),
      "a result from before the temperature was recorded passes", str(e))
refused(lambda r: r["protocol"].update(temperature=1.0), "the 35B writing at 1.0, not its 0.6", "protocol temperature is 1.0")
refused(lambda r: r["mac"].update(name="MacBook Pro (14-inch, 2024)"), "a Mac name that is not its identifier's", "is MacBook Pro (16-inch, 2024)")
refused(lambda r: r["mac"].update(identifier="Mac99,9"), "a name for an identifier the table does not have", "not in mac-models.json")
refused(lambda r: r.update(invalid=["decode: reasoning text returned (12 chars)"]), "invalid measurements", "invalid measurements")
refused(lambda r: r["results"]["decode"].update(median_tps=170.0), "a median that is not its runs'", "is not the median")
refused(lambda r: r["results"]["decode"].update(runs_tps=[150.0, 151.0, 152.0], median_tps=151.0), "too few runs for the mode", "valid runs")
refused(lambda r: r["results"]["prefill"][0].update(prompt_tokens=4300, tps=round(4300 / r["results"]["prefill"][0]["ttft_s"], 1)),
        "a prompt 4% off the reference", "not within 1%")
refused(lambda r: r["results"]["prefill"][0].update(tps=5000.0), "a rate that is not tokens / time", "is not")
refused(lambda r: r["results"]["prefill"][1].update(followup_median_s=0.5), "follow-ups and a median that disagree", "disagree")
refused(lambda r: r["protocol"].update(decode_runs=3), "a protocol that is not its mode's", "protocol decode_runs")
refused(lambda r: r["protocol"].update(corpus_sha256="0" * 64), "prompts from another corpus", "frozen corpus")
refused(lambda r: r["results"].update(peak_memory_gb=200.0), "more memory than the Mac has", "peak memory")
refused(lambda r: r.update(time_utc="2031-01-01T00:00:00Z"), "a run in the future", "not plausible")
refused(lambda r: r["results"]["decode"].update(runs_tps=[3000.0] * 5, median_tps=3000.0), "an impossible rate", "outside 1-2000")
refused(lambda r: None, "a copy of a result already in the table", "already in the table",
        existing=[(os.path.join(REPO, "bench", "community", "results", "other.json"), other)])
refused(lambda r: r["mac"].update(serial="C02X"), "an extra field (a serial number)", "", schema_only=True)
refused(lambda r: r["mac"].update(chip="Intel Core i9"), "a chip that is not Apple's", "", schema_only=True)
refused(lambda r: r["conditions"].update(contention=["rm -rf /"]), "a phase name that is not a phase", "", schema_only=True)
r = copy.deepcopy(full)
r["mac"].update(identifier="Mac99,9", name=None, year=None)
e, w = cc.check_result(r, cat, macs, versions)
check(not e and any("not in mac-models.json" in x for x in w), "an unknown Mac (no name) passes, with a warning", str(e))
r = copy.deepcopy(full)
r["results"].update(tool_calls="fail", tool_calls_failed=["thinking on: round_trip"])
e, w = cc.check_result(r, cat, macs, versions)
check(not e and any("tool calls failed" in x for x in w), "a failed tool check passes, with a warning")
check(cc.labels_for(quick, []) == {"benchmark", "quick", "contention"}, "labels: a quick run with contention", str(cc.labels_for(quick, [])))
r = copy.deepcopy(full)
r["conditions"]["contention"], r["flags"] = [], ["power: on battery (a Mac on battery may run slower)"]
check(cc.labels_for(r, []) == {"benchmark", "flagged"} and cc.labels_for(r, ["x"]) == {"benchmark", "flagged", "invalid"},
      "labels: flagged, and invalid when a check fails")

# A run on this Mac in High Power Mode (pmset powermode 2) records a POWER-INFO note and no POWER flag, so it must not land
# in the `flagged` bucket the community table reads: the note is provenance, not a disqualification (ROUND 326/382).
r = copy.deepcopy(full)
r["conditions"]["contention"], r["flags"] = [], []
r["power_info"] = ["POWER-INFO: High Power Mode (pmset powermode 2)"]
check(cc.labels_for(r, []) == {"benchmark"}, "labels: a High Power Mode run is not flagged", str(cc.labels_for(r, [])))
r["conditions"]["contention"] = ["a benchmark"]
check(cc.labels_for(r, []) == {"benchmark", "contention"},
      "labels: contention still labels an info-noted High Power Mode run", str(cc.labels_for(r, [])))

# ---------------------------------------------------------------- the table
tmp = tempfile.mkdtemp(prefix="kapitsa-community-test-")
res_dir = os.path.join(tmp, "results")
os.makedirs(res_dir)
files = {"kapitsa-bench-2026-10-18-m4-pro-qwen3.6-35b-a3b-4bit-aaaaaa.json": full,
         "kapitsa-bench-2026-10-18-m4-pro-qwen3.6-35b-a3b-4bit-quick-bbbbbb.json": quick}
m5 = copy.deepcopy(full)
m5["mac"].update(identifier="Mac17,6", name="MacBook Pro (16-inch, M5 Pro or M5 Max)", year=2026, chip="Apple M5 Max", gpu_cores=40,
                 memory_gb=128)
m5["model"].update(name="qwen3.8-27b", title="Qwen3.8-27B", variant="6bit", precision="6-bit")
m5["conditions"]["contention"], m5["flags"], m5["time_utc"] = [], [], "2026-10-19T08:00:00Z"
files["kapitsa-bench-2026-10-19-m5-max-qwen3.8-27b-6bit-cccccc.json"] = m5
for n, r in files.items():
    json.dump(r, open(os.path.join(res_dir, n), "w"), indent=2)
open(os.path.join(res_dir, "notes.json"), "w").write("[]")  # not a result: skipped
out = os.path.join(tmp, "RESULTS.md")
p = subprocess.run([sys.executable, os.path.join(REPO, "tools", "community_table.py"), "--results", res_dir, "--out", out],
                   capture_output=True, text=True)
md = open(out).read() if os.path.exists(out) else ""
check(p.returncode == 0 and "skipped" in p.stderr, "the table is written; a file that is not a result is skipped", p.stderr[-200:])
i_m5, i_m4 = md.find("## MacBook Pro (16-inch, 2026) · M5 Max 40-core GPU · 128 GB"), md.find(
    "## MacBook Pro (16-inch, 2024) · M4 Pro 20-core GPU · 48 GB")
check(0 < i_m5 < i_m4, "grouped by Mac, the newest first, an M5 Mac named with its year")
for name, year, want in (("MacBook Pro (14-inch, M5)", 2025, "MacBook Pro (14-inch, 2025)"), ("Mac mini (M6)", 2026, "Mac mini (2026)"),
                         ("MacBook Air (15-inch, M4, 2025)", 2025, "MacBook Air (15-inch, M4, 2025)"),
                         ("MacBook Pro (16-inch, M5 Pro or M5 Max)", 2026, "MacBook Pro (16-inch, 2026)")):
    check(ct.mac_name({"name": name, "year": year, "identifier": "x", "chip": "Apple M5"}) == want, f"the table names {name} {want}")
check("### Qwen3.6 35B-A3B · 4-bit" in md and "### Qwen3.8 27B · 6-bit" in md, "then by model and precision")
rows = [l for l in md.splitlines() if l.startswith("| [2026-")]
check(len(rows) == 3, "a row per run", str(len(rows)))
# the measurement columns (writing, reading, follow-ups, memory): each number carries its unit
cells = [c.strip() for l in rows for c in l.strip("|").split("|")[1:8]]
check(all(c == "–" or c.endswith(("tok/s", "tok/s ⚠", " s", " s ⚠", " GB")) or " GB + " in c for c in cells),
      "every number with its unit", str([c for c in cells if not c.endswith(("tok/s", " s", " GB", "⚠", "–"))]))
m4_rows = md[i_m4:].splitlines()
check(any("1,169 tok/s ⚠" in l and "contention (prefill_4000)" in l for l in m4_rows), "a disturbed measurement is marked, and its flag listed")
check(any(") quick |" in l for l in m4_rows), "a quick run says so")
both = ct.render([(os.path.join(res_dir, "flint.json"), flint), (os.path.join(res_dir, "qwen.json"), full)], res_dir, out)
sections = {s.split("\n", 1)[0]: s for s in both.split("\n### ")[1:]}
check("| Run | Writing, T = 1.0 |" in sections.get("Recursive Flint 40B-A2.5B · 4-bit", "")
      and "| Run | Writing, T = 0.6 |" in sections.get("Qwen3.6 35B-A3B · 4-bit", ""),
      "Flint's writing is headed T = 1.0 (its model card's), every other model's T = 0.6", str(list(sections)))
p = subprocess.run([sys.executable, os.path.join(REPO, "tools", "community_table.py"), "--results", res_dir, "--out", out, "--check"],
                   capture_output=True, text=True)
check(p.returncode == 0, "--check: up to date")
os.remove(os.path.join(res_dir, "kapitsa-bench-2026-10-19-m5-max-qwen3.8-27b-6bit-cccccc.json"))
p = subprocess.run([sys.executable, os.path.join(REPO, "tools", "community_table.py"), "--results", res_dir, "--out", out, "--check"],
                   capture_output=True, text=True)
check(p.returncode == 1, "--check: a result removed, the table is out of date")
empty = os.path.join(tmp, "empty")
os.makedirs(empty)
p = subprocess.run([sys.executable, os.path.join(REPO, "tools", "community_table.py"), "--results", empty, "--out",
                    os.path.join(tmp, "E.md")], capture_output=True, text=True)
check("No results yet" in open(os.path.join(tmp, "E.md")).read(), "no results: says how to add the first")

# the repository's own table: one command writes RESULTS.md and docs/site/leaderboard-data.js; a table written
# elsewhere (--results/--out) leaves the leaderboard alone. A stand-in repo, since the scripts find the repo from their folder.
fake = os.path.join(tmp, "repo")
for rel in ("tools/community_table.py", "tools/community_check.py", "tools/build_leaderboard_data.py", "src/hub/catalog.cpp",
            "bench/community/schema.json", "bench/community/mac-models.json"):
    os.makedirs(os.path.dirname(os.path.join(fake, rel)), exist_ok=True)
    shutil.copy(os.path.join(REPO, rel), os.path.join(fake, rel))
shutil.copytree(res_dir, os.path.join(fake, "bench", "community", "results"))
os.remove(os.path.join(fake, "bench", "community", "results", "notes.json"))  # not a result; the leaderboard's reader has no skip for it
fake_table, fake_board = (os.path.join(fake, "bench", "community", "RESULTS.md"),
                          os.path.join(fake, "docs", "site", "leaderboard-data.js"))
fake_cmd = [sys.executable, os.path.join(fake, "tools", "community_table.py")]
p = subprocess.run(fake_cmd + ["--results", res_dir, "--out", os.path.join(tmp, "elsewhere.md")], capture_output=True, text=True)
check(p.returncode == 0 and not os.path.exists(fake_board) and not os.path.exists(fake_table),
      "a table written elsewhere leaves the repo's RESULTS.md and leaderboard data alone", p.stderr[-200:])
p = subprocess.run(fake_cmd, capture_output=True, text=True)
board = open(fake_board).read() if os.path.exists(fake_board) else ""
n_results = len(glob.glob(os.path.join(fake, "bench", "community", "results", "*.json")))
check(p.returncode == 0 and os.path.exists(fake_table) and board.count('{"time_utc"') == n_results,
      "the repo's own table: RESULTS.md and the leaderboard data from one command", p.stderr[-200:] + str(board.count('{"time_utc"')))
check("git add bench/community/RESULTS.md docs/site/leaderboard-data.js" in p.stdout, "and it names the two files to commit", p.stdout[-200:])
p = subprocess.run([sys.executable, os.path.join(fake, "tools", "build_leaderboard_data.py"), "--check"], capture_output=True, text=True)
check(p.returncode == 0, "that leaderboard data is what build_leaderboard_data.py --check expects", p.stderr[-200:])

# ---------------------------------------------------------------- the pull request check, against a stand-in API
good_name = "bench/community/results/kapitsa-bench-2026-10-18-m4-pro-qwen3.6-35b-a3b-4bit-quick-bbbbbb.json"
bad = copy.deepcopy(full)
bad["model"]["precision"] = "6-bit"
bad_name = "bench/community/results/kapitsa-bench-2026-10-18-m4-pro-qwen3.6-35b-a3b-4bit-dddddd.json"
contents = {good_name: json.dumps(quick, indent=2), bad_name: json.dumps(bad, indent=2)}
calls = []
source = {"id": 42, "full_name": "someone/kapitsa"}
head = {"repo": source, "sha": "feedface", "ref": "bench/one"}
pull = {"number": 7, "state": "open", "base": {"ref": "main"}, "head": head, "labels": [{"name": "flagged"}]}
candidates = [pull]
advance = False
results_changed = True


class Api(http.server.BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def reply(self, obj, status=200, raw=False):
        body = obj if raw else json.dumps(obj).encode()
        self.send_response(status)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        u = urllib.parse.urlparse(self.path)
        calls.append(("GET", u.path, self.headers.get("Accept")))
        if u.path == "/repos/nace-ai/kapitsa/pulls":
            assert urllib.parse.parse_qs(u.query)["head"] == ["someone:bench/one"]
            return self.reply(candidates)
        if u.path == "/repos/nace-ai/kapitsa/pulls/7":
            if advance and any("/contents/" in c[1] for c in calls):
                return self.reply(dict(pull, head=dict(head, sha="deadbeef")))
            return self.reply(pull)
        if u.path == "/repos/nace-ai/kapitsa/pulls/7/files":
            if not results_changed:
                return self.reply([{"filename": "README.md", "status": "modified"}])
            return self.reply([{"filename": good_name, "status": "added"}, {"filename": bad_name, "status": "added"},
                               {"filename": "README.md", "status": "modified"}])
        if u.path.startswith("/repos/someone/kapitsa/contents/"):
            name = urllib.parse.unquote(u.path[len("/repos/someone/kapitsa/contents/"):])
            assert urllib.parse.parse_qs(u.query)["ref"] == ["feedface"]
            return self.reply(contents[name].encode(), raw=True)
        self.reply({}, 404)

    def do_POST(self):
        n = int(self.headers.get("Content-Length", "0"))
        calls.append(("POST", self.path, json.loads(self.rfile.read(n))))
        self.reply({}, 201)

    def do_DELETE(self):
        calls.append(("DELETE", self.path, None))
        self.reply({})


class T(socketserver.ThreadingMixIn, http.server.HTTPServer):
    daemon_threads = True


srv = T(("127.0.0.1", 0), Api)
threading.Thread(target=srv.serve_forever, daemon=True).start()
summary = os.path.join(tmp, "summary.md")
env = dict(os.environ, GITHUB_API_URL=f"http://127.0.0.1:{srv.server_address[1]}", GH_TOKEN="test-token",
           GITHUB_REPOSITORY="nace-ai/kapitsa", PR_NUMBER="7", GITHUB_STEP_SUMMARY=summary)
p = subprocess.run([sys.executable, os.path.join(REPO, "tools", "community_check.py"), "--github"], env=env, capture_output=True,
                   text=True, timeout=120)
rep = open(summary).read() if os.path.exists(summary) else ""
check(p.returncode == 1, "--github: one bad file fails the check", (p.stdout + p.stderr)[-300:])
check("✅" in rep and "❌" in rep and "precision '6-bit'" in rep, "--github: the report names the passing file and why the other fails")
check("README.md" in rep, "--github: other files the pull request changes are mentioned")
gets = [c for c in calls if c[0] == "GET" and "/contents/" in c[1]]
check(len(gets) == 2 and all(c[2] == "application/vnd.github.raw" for c in gets), "--github: the result files read as data at the head commit")
check(all(c[0] == "GET" for c in calls), "the PR check never writes labels")
event = os.path.join(tmp, "run.json")
with open(event, "w") as f:
    json.dump({"workflow_run": {"head_repository": source, "head_branch": head["ref"],
                                "head_sha": head["sha"], "pull_requests": []}}, f)
env.update(GITHUB_EVENT_PATH=event, GITHUB_EVENT_NAME="workflow_run")
del env["PR_NUMBER"]


def run_labels():
    calls.clear()
    result = subprocess.run([sys.executable, os.path.join(REPO, "tools", "community_check.py"), "--label-run"],
                            env=env, capture_output=True, text=True, timeout=120)
    check(result.returncode == 0, "label job completed", result.stderr[-300:])


for case, candidates in [
    ("stale", [dict(pull, head=dict(head, sha="deadbeef"))]),
    ("closed", [dict(pull, state="closed")]),
    ("wrong repository", [dict(pull, head=dict(head, repo={"id": 43}))]),
    ("wrong base", [dict(pull, base={"ref": "other"})]),
    ("ambiguous", [pull, pull]),
]:
    run_labels()
    check(all(c[0] == "GET" for c in calls), case + " run cannot write labels")
candidates = [pull]
results_changed = False
run_labels()
check(all(c[0] == "GET" for c in calls), "an unrelated PR cannot change labels")
results_changed = True
advance = True
run_labels()
check(all(c[0] == "GET" for c in calls), "a push during validation suppresses stale labels")
advance = False
run_labels()
set_labels = [c for c in calls if c[0] == "POST" and c[1] == "/repos/nace-ai/kapitsa/issues/7/labels"]
check(set_labels and set(set_labels[0][2]["labels"]) == {"benchmark", "invalid", "quick", "contention"},
      "--label-run: labels benchmark, invalid, quick, contention", str(set_labels))
check(("DELETE", "/repos/nace-ai/kapitsa/issues/7/labels/flagged", None) in calls, "--label-run: a stale label it manages is removed")
srv.shutdown()

shutil.rmtree(tmp, ignore_errors=True)
print(f"\n{'FAIL' if FAILS else 'ok'}: {len(FAILS)} failed" + (f": {FAILS}" if FAILS else ""))
sys.exit(1 if FAILS else 0)
