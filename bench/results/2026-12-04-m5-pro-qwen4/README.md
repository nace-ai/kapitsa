# Qwen4-35B-A3B on M5 Pro

Measured on 4 December 2026 with `kapitsa bench`: MacBook Pro, Apple M5 Pro, 20-core GPU, 48 GB RAM, macOS 26.5.2. AC power, High Power mode. MTP drafting at depth 2.

| Measurement | Result | Protocol |
| --- | ---: | --- |
| Writing | 128.03 tok/s | T 0.6, median of 5 runs |
| Greedy writing | 132.06 tok/s | T 0, median of 5 runs |
| Peak memory | 24.01 GB | Whole-run peak |

Each writing run generates 512 tokens. [The measured rows](decode.json) include each run's throughput and the source receipt's SHA-256. These are throughput measurements, not a quality benchmark. Reading speed is not included.

The executable's embedded version metadata is stale, so this record does not assign it a source commit. The original receipt and log are retained by the benchmark lead.
