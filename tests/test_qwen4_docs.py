#!/usr/bin/env python3
"""Qwen 4's decode-only documentation matches its measured rows; CPU only."""
import json
from pathlib import Path
from statistics import median

ROOT = Path(__file__).resolve().parents[1]
record = ROOT / "bench/results/2026-12-04-m5-pro-qwen4"
r = json.loads((record / "decode.json").read_text())
assert r["model"] == "Qwen4-35B-A3B"
assert r["mac"]["chip"] == "Apple M5 Pro"
assert r["mac"]["memory_gb"] == 48
assert r["protocol"]["decode_tokens"] == 512
for key in ("decode", "decode_greedy"):
    assert len(r[key]["runs_tps"]) == 5
    assert median(r[key]["runs_tps"]) == r[key]["median_tps"]
assert "prefill" not in r
assert "kapitsa" not in r  # the executable's stale build metadata is not a source identity
for path in (record / "README.md", ROOT / "docs/benchmarks.md"):
    text = path.read_text()
    for key in ("decode", "decode_greedy"):
        assert f'{r[key]["median_tps"]:.2f} tok/s' in text, path
    assert f'{r["peak_memory_gb"]:.2f} GB' in text, path
for path in (ROOT / "README.md", ROOT / "docs/models.md"):
    text = path.read_text()
    assert "kapitsa serve --model nace-ai/Qwen4-35B-A3B-MLX-4bit" in text
    assert "kapitsa run" not in text
readme = (ROOT / "README.md").read_text()
assert "128 tok/s" in readme and "24.0 GB" in readme
assert "k396:speed-slot" not in readme
print("test_qwen4_docs: ok")
