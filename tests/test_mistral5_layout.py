"""Exercise the Nano loader on headers only. Usage: test_mistral5_layout.py BUILD MODEL_DIR."""

import json
from pathlib import Path
import struct
import subprocess
import sys
import tempfile


def main(build, model):
    config = json.loads((model / "config.json").read_text())
    tensors = {}
    for shard in sorted(model.glob("*.safetensors")):
        with shard.open("rb") as f:
            size, = struct.unpack("<Q", f.read(8))
            tensors.update(json.loads(f.read(size)))
    tensors.pop("__metadata__", None)
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)

        def inspect(expected=None):
            (root / "config.json").write_text(json.dumps(config))
            header = json.dumps(tensors).encode()
            (root / "model.safetensors").write_bytes(struct.pack("<Q", len(header)) + header)
            result = subprocess.run([build / "mistral5_check", root, "--inspect"], text=True, capture_output=True,
                                    timeout=60)
            if expected is None:
                assert result.returncode == 0 and "Validated 56" in result.stdout, result.stderr
            else:
                assert result.returncode == 1 and expected in result.stderr, result.stderr

        inspect()
        config["omlx_oqh"]["version"] = 1
        inspect("expected Mistral Large 5 oQh v2")
        config["omlx_oqh"]["version"] = 2
        text = config["text_config"]
        for key, value, error in [
            ("num_experts_per_tok", 9, "MoE geometry"),
            ("router_bias_space", "other", "normalization or routing"),
            ("index_topk", 1024, "decoder geometry"),
        ]:
            old = text[key]
            text[key] = value
            inspect(error)
            text[key] = old

        key = next(k for k in tensors if k.endswith("switch_mlp.gate_up_proj.tq_words")
                   and k.startswith("language_model.model.layers."))
        tensor = tensors[key]
        tensor["shape"][0], tensor["shape"][1] = tensor["shape"][1], tensor["shape"][0]
        inspect("missing or malformed " + key)
        del tensors[key]
        inspect("missing trellis weights")
    print("Nano header checks passed")


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
