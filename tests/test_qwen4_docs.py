#!/usr/bin/env python3
"""Keep Qwen 4's launch entry compact and its run command literal; CPU only."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
readme = (ROOT / "README.md").read_text()
launch = readme.split("<!-- k396:banner:begin -->", 1)[1].split("<!-- k396:banner:end -->", 1)[0]
assert "128 tok/s writing, about 2,000 tok/s reading" in launch
assert "M5 Pro with 48 GB RAM" in launch
assert "Kapitsa 0.2.41 with the Qwen 4 chat fix" in launch
assert "https://huggingface.co/nace-ai/Qwen4-35B-A3B-MLX-4bit#speed" in launch
assert "|" not in launch
assert "k396:speed-slot" not in readme
assert "### Qwen 4\n" not in readme
for path in (ROOT / "README.md", ROOT / "docs/models.md"):
    text = path.read_text()
    assert "kapitsa serve --model nace-ai/Qwen4-35B-A3B-MLX-4bit" in text
    assert "kapitsa run" not in text
print("test_qwen4_docs: ok")
