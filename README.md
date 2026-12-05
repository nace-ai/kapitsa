<picture>
  <source media="(max-width: 600px)" srcset="docs/assets/header-narrow.svg">
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/header-dark.svg">
  <img alt="Kapitsa writes 351 tok/s on Qwen3.6 35B-A3B on an M5 Max, against 138-281 for MLX, Ollama, llama.cpp, oMLX, mlx-serve and Splash." src="docs/assets/header-light.svg">
</picture>

<!-- k396:banner:begin -->
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/qwen4-banner-dark.svg">
  <img alt="Qwen 4 runs on Kapitsa: Qwen4-35B-A3B, a mixture-of-experts model with 35B parameters, 3B of them active per token, image input, Apache 2.0." src="docs/assets/qwen4-banner-light.svg">
</picture>

**Qwen 4 runs on Kapitsa.** Qwen released [Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) on 3 December 2026: 35B parameters, 3B of them active per token, image input and an Apache 2.0 license. [MLX 4-bit](https://huggingface.co/nace-ai/Qwen4-35B-A3B-MLX-4bit).

<!-- k396:speed-slot: the measured speed row goes here (decode and prefill tok/s, the Mac, the commit, a link to its bench/results folder). Empty until a row is measured; no speed, "first", "fastest" or comparison before then. -->
<!-- k396:banner:end -->

Kapitsa is an inference engine for Apple silicon that runs Qwen, Nemotron and Recursive's Flint models locally, built for coding agents. It starts opencode, Claude Code, Codex, Pi, omp, Hermes, aider or Goose on a local model, and serves OpenAI and Anthropic APIs.

[Quickstart](#quickstart) · [What's new](#-whats-new) · [Features](#features) · [Benchmarks](#benchmarks) · [CLI](#cli) · [Models](#models) · [How KFlash works](docs/kflash.md) · [Docs](docs/usage.md) · [Xcode 26 guide](docs/xcode-guide.md) · [日本語](README.ja.md)

## Quickstart

**Requirements:** a Mac with Apple silicon (M1 or newer) and macOS 14 Sonoma or later.

**Limits:** Apple silicon only: no Linux or Windows. Flint, the four text-only Nemotrons, Clover, Ornith, Hy4-flash, Inkling-2-Mini and the 35B's `16gb` build read text only, not images ([which models read images](docs/usage.md#images)).

```bash
brew install nace-ai/tap/kapitsa
# or: curl -fsSL https://raw.githubusercontent.com/nace-ai/kapitsa/main/install.sh | bash
```

```bash
kapitsa opencode --model 35b    # also: claude, codex, pi
```

<sub>On a 16-24 GB Mac use `--model 9b`, or `4b` for the quickest replies.</sub>

## 🔥 What's new

<!-- k396:whatsnew:begin -->
- [2026/12] 🚀 **Qwen 4 runs on Kapitsa**: Qwen4-35B-A3B, 35B parameters with 3B active per token and image input, under Apache 2.0 ([MLX 4-bit](https://huggingface.co/nace-ai/Qwen4-35B-A3B-MLX-4bit)).
<!-- k396:whatsnew:end -->
- [2026/11] 🐉 **Tencent's Hy4-flash runs on a 128 GB M5 Max at 36 tok/s, and still 35 tok/s at 32K context**: mlx-lm runs out of memory on the same 4-bit weights on that Mac, and on the 3.1-bit pack it decodes at 21 tok/s short and 4.4 at 32K; prefill 970 tok/s with `--profile fast` (`kapitsa serve --model hy4`, or `kapitsa opencode --model hy4`; [numbers](bench/results/2026-11-20-m5-max-hy4/README.md#against-mlx-lm), [how](docs/usage.md#other-models)).
- [2026/11] 🎯 **Nace quants now cover Qwen, Hy4, Inkling and DeepSeek, led by Hy4-flash's lowest measured KL at 122.58 GB or smaller** ([downloads and results](#nace-quants)).
- [2026/11] ⚡ **Qwen3.8-Flash-Next 180B writes 6% faster on an M5 Max**, with the same tokens: greedy decode 107.3 → 113.9 tok/s after three verify-kernel changes ([numbers](bench/results/2026-11-04-m5-max-flash-next/README.md)).
- [2026/10] 🍀 **DiffuSpace's Clover-35B-A3B, a block-diffusion MoE, writes at 304 tok/s on an M5 Max**: `kapitsa serve --model clover` ([numbers](docs/benchmarks.md#diffuspace-clover-35b-a3b-m5-max-2026-10-28), [how](docs/usage.md#other-models)).
- [2026/10] 🗄️ **A 180B model runs on a 48 GB Mac**: Qwen3.8-Flash-Next's Q2_0 experts stream from the SSD ([numbers](bench/results/2026-10-28-m5-pro-flash-next-engines/README.md)).
- [2026/10] 🏆 **The fastest decode in 33 of the 38 model and Mac pairs** measured against nine engines ([poster](#benchmarks)).

## Features

- 🏆 **Fastest decode in 33 of 38 Mac and model pairs**: 351 tok/s on Qwen3.6 35B (M5 Max) ([numbers](docs/benchmarks.md), [how](docs/kflash.md))
- 🤖 **Runs your coding agent**: `kapitsa claude`, `codex`, `opencode`, `pi`, `omp`, `hermes`, `aider`, `goose`, `copilot`
- 🗄️ **Big models on small Macs**: 180B at 61 tok/s on a 48 GB M5 Pro
- 💾 **No waiting after a restart**: a 16K follow-up starts in 0.16 s, not 17 s, on an M4 Pro ([numbers](docs/usage.md#ssd-prefix-cache))
- 🎯 **Nace quants**: MLX and GGUF downloads for Qwen, Hy4, Inkling and DeepSeek ([quality and downloads](#nace-quants))
- 🔌 **OpenAI and Anthropic APIs**: plus a chat page, on `127.0.0.1:8000`
- 🧠 **GPU and Neural Engine together**: prefill hands part of its work to the Neural Engine
- 🖥️ **Several Macs, one model**: a Mac that can't hold a model uses one that can ([how](docs/usage.md#several-macs))

### Nace quants

Download Nace quants for Qwen, Hy4, Inkling and DeepSeek in MLX and GGUF. Each model card has quality results and runtime instructions.

#### Hy4

**Hy4-flash at 122.58 GB has lower KL than [every measured file](https://huggingface.co/nace-ai/Hy4-flash-GGUF) at its size or smaller.** Our [IQ4_XS-4.48bpw GGUF](https://huggingface.co/nace-ai/Hy4-flash-GGUF) scores **0.0946 KL** against native Hy4-flash on 5,621 token positions across 11 texts. KL measures how far the next-token probabilities move from the reference model. Lower is closer. References and corpora differ by model, so compare KL only within a row or matched evaluation.

| Model | Download | Weight size |
| --- | --- | ---: |
| Hy4-flash | [GGUF](https://huggingface.co/nace-ai/Hy4-flash-GGUF): IQ3_XXS · Q3_K_M · IQ4_XS-4.48bpw · Q4_K_M | 87.8 to 127.22 GB |
| Hy4-flash | [MLX 3.1bit](https://huggingface.co/nace-ai/Hy4-flash-MLX-3.1bit) | 85.5 GB |
| Hy4-flash | [MLX 3.8bit](https://huggingface.co/nace-ai/Hy4-flash-MLX-3.8bit) | 103.65 GB |
| Hy4-flash | [MLX 4.6bit](https://huggingface.co/nace-ai/Hy4-flash-MLX-4.6bit) | 125.20 GB |
| Hy4-flash | [MLX 4bit](https://huggingface.co/nace-ai/Hy4-flash-MLX-4bit) | 131.20 GB |
| Hy4 | [MLX 4.6bit](https://huggingface.co/nace-ai/Hy4-MLX-4.6bit) | 456.3 GB |

Sizes include required Engram tables. The Hy4-flash MLX 4bit row counts complete text-model weight files. Its [catalog download](docs/models.md) is 133.83 GB. Full Hy4 includes nontext weights and keeps every routed expert. Its card includes a Linux CUDA runner. Kapitsa's `hy4` alias runs Hy4-flash; see [supported models](docs/models.md).

#### Qwen

**Closer to BF16 across all five model sizes.** Published MLX comparisons below use each model card's evaluation. Sizes count language-model weights, excluding vision and MTP. The KL column reads other pack → Nace.

| Model | Nace, GB | Compared with, GB | KL, lower is closer |
| --- | ---: | --- | --- |
| [4B](https://huggingface.co/nace-ai/Qwen3.5-4B-MLX) | 2.37 | [public 4-bit](https://huggingface.co/lmstudio-community/Qwen3.5-4B-MLX-4bit), 2.37 | 0.070 → **0.048** |
| [9B Q4](https://huggingface.co/nace-ai/Qwen3.5-9B-MLX) | 5.29 | [public 4-bit](https://huggingface.co/mlx-community/Qwen3.5-9B-4bit), 5.04 | 0.0814 → **0.0301** |
| [27B](https://huggingface.co/nace-ai/Qwen3.8-27B-MLX) | 15.13 | [public 4-bit](https://huggingface.co/mlx-community/Qwen3.8-27B-4bit), 15.13 | 0.054 → **0.035** |
| [35B-A3B](https://huggingface.co/nace-ai/Qwen3.6-35B-A3B-MLX) | 19.51 | [public 4-bit](https://huggingface.co/mlx-community/Qwen3.6-35B-A3B-4bit), 19.51 | 0.096 → **0.059** |
| [Flash-Next 180B-A7B Q4](https://huggingface.co/nace-ai/Qwen3.8-Flash-Next-MLX) | 105.20 | [public 4-bit](https://huggingface.co/mlx-community/Qwen3.8-Flash-Next-4bit), 110.62 | 0.249 → **0.067** |

9B Q4 is closer to BF16 with 5% more language-model weight, 5.29 vs 5.04 GB.

For Flash-Next Q4, use the runtime in its model card. Kapitsa's `flash-next` alias downloads the [plain 4bit pack](https://huggingface.co/nace-ai/Qwen3.8-Flash-Next-MLX-4bit).

The [9B Q5](https://huggingface.co/nace-ai/Qwen3.5-9B-MLX-Q5) reaches **0.0097 KL at 6.213 GB**, closer to BF16 than the larger [OptiQ 4-bit](https://huggingface.co/mlx-community/Qwen3.5-9B-OptiQ-4bit) and [UD-Q4_K_XL](https://huggingface.co/Brooooooklyn/Qwen3.5-9B-UD-Q4_K_XL-mlx) community packs. The [Flash-Next IQ4_XS GGUF](https://huggingface.co/nace-ai/Qwen3.8-Flash-Next-GGUF) has lower KL than all 13 measured GGUF rivals in its size band at 512 tokens, and all eight measured at 128K.

<details>
<summary>Qwen downloads</summary>

| Model | MLX | GGUF |
| --- | --- | --- |
| Qwen3.5-4B | [MLX](https://huggingface.co/nace-ai/Qwen3.5-4B-MLX) | |
| Qwen3.5-9B | [MLX](https://huggingface.co/nace-ai/Qwen3.5-9B-MLX) · [4bit](https://huggingface.co/nace-ai/Qwen3.5-9B-MLX-4bit) · [Q5](https://huggingface.co/nace-ai/Qwen3.5-9B-MLX-Q5) | [GGUF](https://huggingface.co/nace-ai/Qwen3.5-9B-GGUF) |
| Qwen3.8-27B | [MLX](https://huggingface.co/nace-ai/Qwen3.8-27B-MLX) · [3bit](https://huggingface.co/nace-ai/Qwen3.8-27B-MLX-3bit) · [4bit](https://huggingface.co/nace-ai/Qwen3.8-27B-MLX-4bit) · [Q5](https://huggingface.co/nace-ai/Qwen3.8-27B-MLX-Q5) · [8bit](https://huggingface.co/nace-ai/Qwen3.8-27B-MLX-8bit) | [GGUF](https://huggingface.co/nace-ai/Qwen3.8-27B-GGUF) |
| Qwen3.6-35B-A3B | [MLX](https://huggingface.co/nace-ai/Qwen3.6-35B-A3B-MLX) · [Q5](https://huggingface.co/nace-ai/Qwen3.6-35B-A3B-MLX-Q5) | [GGUF](https://huggingface.co/nace-ai/Qwen3.6-35B-A3B-GGUF) |
| Qwen3.8-Flash-Next 180B-A7B | [MLX](https://huggingface.co/nace-ai/Qwen3.8-Flash-Next-MLX) · [4bit](https://huggingface.co/nace-ai/Qwen3.8-Flash-Next-MLX-4bit) | [GGUF](https://huggingface.co/nace-ai/Qwen3.8-Flash-Next-GGUF) |

Also available: [Qwen3.8-27B NVFP4](https://huggingface.co/nace-ai/Qwen3.8-27B-NVFP4) for NVIDIA Blackwell GPUs. For Kapitsa downloads, use the [model aliases](docs/models.md). [Earlier Kapitsa MLX task scores](docs/benchmarks.md#nace-quants-against-the-packs-they-replace).

</details>

#### Inkling 2 Mini

Both releases score **0.004 mean KL** against the original checkpoint with BF16 activations on the held-out 2,040-position split.

| Download | Weight size |
| --- | ---: |
| [NVFP4 GGUF](https://huggingface.co/nace-ai/Inkling-2-Mini-GGUF) | 19.103 GB text backbone |
| [MLX 5.8bit](https://huggingface.co/nace-ai/Inkling-2-Mini-MLX-5.8bit) | 18.932 GB text tensors; 20.234 GB full runtime download |

Use the pinned CUDA llama.cpp build for GGUF, or the pinned mlx-lm port for MLX, as linked in their cards.

#### DeepSeek V4.1 Flash Coding

**37 of 38 LiveCodeBench v6 problems solved**, level with ISTA Coder on the same two seeds.

Our [coding-specialized pruned GGUF](https://huggingface.co/nace-ai/DeepSeek-V4.1-Flash-Coding-GGUF) is **71.8 GB of main weights plus a required 110.6 GB Engram table**. Use the model card's llama.cpp runtime and download instructions.

### Drex decision models

The [Drex decision models](https://github.com/nace-ai/drex-decision-models) run through `kapitsa-systemone`. These commands import the v1 Q8_0 GGUF to Kapitsa's affine 8-bit layout and need Kapitsa v0.2.25 or later (an affine Q4 checkpoint is in [the guide](docs/drex-max.md#run-the-affine-q4-checkpoint)):

```bash
brew install nace-ai/tap/kapitsa
kapitsa import /path/to/drex-max-v1-Q8_0.gguf --name drex-max-v1
kapitsa-drex-pointer /path/to/drex-max-v1-Q8_0.gguf ~/.cache/kapitsa/models/drex-max-v1/pointer.bin
kapitsa-systemone --model ~/.cache/kapitsa/models/drex-max-v1 --port 8000 --context 2048
```

[The guide](docs/drex-max.md) has the request, the memory a longer context needs and the encoding.

Drex GGUF files: [drex-dlm-Q8_0](https://huggingface.co/nace-ai/drex-dlm-Q8_0) · [drex-v1.5-Q8_0](https://huggingface.co/nace-ai/drex-v1.5-Q8_0) · [drex-max-v1-Q8_0](https://huggingface.co/nace-ai/drex-max-v1-Q8_0) · [drex-v2.0-Q8_0](https://huggingface.co/nace-ai/drex-v2.0-Q8_0) · [drex-v2.0-Q4_K_M](https://huggingface.co/nace-ai/drex-v2.0-Q4_K_M), and the affine Q4 checkpoint [drex-max-v1-affine-q4](https://huggingface.co/nace-ai/drex-max-v1-affine-q4).


## Benchmarks

Kapitsa has the fastest decode in 33 of the 38 model and Mac pairs measured against nine engines ([how each number was measured](docs/benchmarks.md#how-the-readme-poster-was-measured)).

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/benchmarks-dark.webp">
  <img alt="Poster of prefill / decode speed for Kapitsa and nine other engines on a MacBook Pro M5 Max, M5 Pro, M4 Pro, M3 Pro and M1 Pro; the numbers are in the poster and in the Speed on each Mac section's tables" src="docs/assets/benchmarks-light.webp">
</picture>

<sub>Each cell reads prefill / decode in tokens per second, from a 4K-token prompt and a 512-token answer at T 0.6 (Flint at its card's T 1.0). The M5 Pro's Flash-Next 180B Q2 row is a 256-token answer at T 0 on that run's own 4,074-token prompt, and its Kapitsa column is Kapitsa with KFlash against plain Splash 1.5.0: a tie, the two engines' ranges overlap ([record](bench/results/2026-10-30-m5-pro-flash-next-kflash/README.md)). Footnotes, run dates and flags: [docs/benchmarks.md](docs/benchmarks.md#how-the-readme-poster-was-measured).</sub>

The poster's numbers, and the models it leaves out, are in each Mac's table under [Speed on each Mac](#speed-on-each-mac). Every recorded run, with its Mac, model, prefill and decode speed, is in the [benchmark table](bench/README.md). Measure your Mac: `kapitsa bench --submit` adds it to the [community results](bench/community/RESULTS.md) and the [community leaderboard](https://kapitsa.vercel.app/leaderboard.html). Another engine faster on your Mac? `kapitsa bench compare` ranks every engine you have installed, and `--report` writes a Markdown report.

How Kapitsa's speed holds from 1K tokens of context to each model's limit, up to 512K, every model on the M5 Max (log scale; the [table](docs/benchmarks.md#m5-max)). The decode chart is the poster's 512-token coding answer written after a document of each length: with a document in front of it a drafter guesses fewer tokens right, so a drafted model's 1K point can sit well below its poster cell (the 27B: 82 against 143), while Flint, which drafts nothing, matches its cell:

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/context-prefill-dark.webp">
  <img alt="Kapitsa's prefill speed in tokens per second on a MacBook Pro M5 Max, from 1K-token prompts to each model's context limit (128K to 512K), one line per model: Qwen3.6 35B-A3B 4,674 at 1K to 1,114 at 256K; Clover 35B-A3B 4,688 at 1K to 1,894 at 128K; Qwen3.8 27B 743 at 1K to 343 at 256K; Flash-Next 180B 1,511 at 1K to 1,087 at 256K; Lightning 30B 5,205 at 1K to 1,131 at 512K; Super-VL 120B 956 at 1K to 546 at 512K; Bolt 74B 916 at 1K to 746 at 256K; Dory1.0 4B 3,307 at 1K to 700 at 256K; Flint 40B 4,266 at 1K to 1,241 at 256K." src="docs/assets/context-prefill-light.webp">
</picture>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/context-decode-dark.webp">
  <img alt="Kapitsa's decode speed in tokens per second on a MacBook Pro M5 Max after 1K tokens of context to each model's context limit (128K to 512K), one line per model: Qwen3.6 35B-A3B 335 at 1K to 136 at 256K; Clover 35B-A3B 294 at 1K to 181 at 128K; Qwen3.8 27B 82 at 1K to 43 at 256K; Flash-Next 180B 97 at 1K to 76 at 256K; Lightning 30B 241 at 1K to 116 at 512K; Super-VL 120B 97 at 1K to 44 at 512K; Bolt 74B 142 at 1K to 91 at 256K; Dory1.0 4B 123 at 1K to 23 at 256K; Flint 40B 258 at 1K to 62 at 256K." src="docs/assets/context-decode-light.webp">
</picture>

## How it works

<picture>
  <source media="(max-width: 600px)" srcset="docs/assets/how-it-works-narrow.svg">
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/how-it-works-dark.svg">
  <img alt="How Kapitsa works: DFlash2 vs KFlash. DFlash2, the drafter's chain, as Splash, oMLX and mlx-serve run it: the drafter guesses the next 7 tokens, the big model checks them in one pass and keeps them up to the first wrong guess (return a, 2 tokens). KFlash, Kapitsa's: in the same one pass the big model checks a best-first tree of the drafter's top candidates in 8 rows; where the drafter is unsure its runner-ups ride along, and the longest branch the big model agrees with is kept (return a + b, 4 tokens). Same output as plain decoding, tree size measured on each Mac, 8-17% more tokens per pass on short prompts. Below: GPU, hand-written Metal code; Neural Engine, helps read long prompts on the 4B, 27B, Bolt and Super-VL; Memory, keeps conversations ready, up to 4 at once." src="docs/assets/how-it-works-light.svg">
</picture>

Kapitsa decodes with **KFlash**. A draft model such as DFlash2 guesses the next seven tokens, with a few candidates for each one. Engines that run it as published (Splash, oMLX, mlx-serve) check one chain of guesses and stop at the first wrong one. KFlash checks a best-first tree of the drafter's candidates in the same pass, so where the drafter hesitates, its runner-ups are checked too and more tokens survive each pass. The tree's size comes from what a verify row costs on your Mac, measured there, and it changes no output: the big model checks every token. It runs on z-lab's DFlash, DFlash2, and NVIDIA's DSpark and LiLiCorr as published, and on our retrain of the 27B's DFlash2 with a 16-row block. [How KFlash works](docs/kflash.md)

## CLI

```bash
kapitsa serve                   # chat + OpenAI/Anthropic APIs at http://127.0.0.1:8000
kapitsa claude                  # Claude Code on Kapitsa
kapitsa doctor                  # this Mac's GPU and memory, and which models fit it
kapitsa cluster                 # the Macs on this network that run Kapitsa, and their models
kapitsa bench                   # benchmark this Mac, share it with the community
kapitsa bench compare           # the same test against the other engines installed here
kapitsa pull 27b                # download a model without starting it
kapitsa list                    # downloaded models and their size
kapitsa rm 27b                  # delete a downloaded model
kapitsa import model.gguf       # import a supported Qwen, Flint or unsplit Inkling-2 GGUF
kapitsa update                  # update now (it also updates itself)
```

<sub>`--model` picks the model and its precision (`35b:6bit`). `kapitsa <command> --help` has the options.
A Mac that cannot hold a model whole uses another Mac on the network that runs it, and two Macs that would each stream
Flash-Next pair to hold it in memory between them ([Several Macs](docs/usage.md#several-macs)); `--private` keeps a
server to its own Mac. [Usage guide](docs/usage.md)</sub>

### In-process SDK

The opt-in [C ABI SDK](sdk/README.md) lets desktop clients reuse a loaded model,
stream and cancel requests. See its build instructions and host-process lifetime limitations.
The [Node.js / TypeScript binding](sdk/node/README.md) provides async calls over the same C ABI.

**Roadmap** — what is open in the [tracker](https://github.com/nace-ai/kapitsa/issues): KV cache quantization ([#547](https://github.com/nace-ai/kapitsa/issues/547)).

## Models

The most precise variant of each catalog model that runs on a Mac of each size. Which Hugging Face repo each alias downloads, with its pinned revision, draft model and size: [docs/models.md](docs/models.md). Sizes, download times and draft models: [Models and downloads](docs/usage.md#models-and-downloads); `kapitsa doctor` prints the same for this Mac.

| Model | 16 GB | 24 GB | 32 GB | 36 GB | 48 GB | 64 GB | 128 GB |
| --- | --- | --- | --- | --- | --- | --- | --- |
| **Qwen3.5-4B** · `4b` | BF16 | BF16 | BF16 | BF16 | BF16 | BF16 | BF16 |
| **Qwen3.5-9B** · `9b` | 4-bit | 4-bit | 4-bit | 4-bit | 4-bit | 4-bit | 4-bit |
| **Qwen3.8-27B** · `27b` | — | 4-bit† | 5-bit | 5-bit | 8-bit | 8-bit | BF16 |
| **Qwen3.6-35B-A3B** · `35b` | 2-bit† | 2-bit | 4-bit | 4-bit | 6-bit | 8-bit | BF16 |
| **Qwen3.8-Flash-Next 180B-A7B** · `flash-next` | — | — | — | — | 2-bit + SSD | 2-bit | 4-bit |
| **Nemotron 3.5 Lightning 30B-A3B** · `lightning` | — | NVFP4† | NVFP4 | NVFP4 | NVFP4 | NVFP4 | NVFP4 |
| **Nemotron 3.5 Bolt 74B-A9B** · `bolt` | — | — | 2-bit† | 2-bit | 2-bit | 2-bit | 2-bit |
| **Nemotron 3.5 Super-VL 120B-A12B** · `super-vl` | — | — | — | — | — | — | NVFP4 |
| **Recursive Flint 40B-A2.5B** · `flint` | 2-bit† | 2-bit | 2-bit | 4-bit | 4-bit | 4-bit | 4-bit |
| **Clover-35B-A3B-Preview** · `clover` | — | — | 4-bit | 4-bit | 4-bit | 4-bit | 4-bit |
| **Hy4-flash** · `hy4` | — | 4-bit + SSD | 4-bit + SSD | 4-bit + SSD | 4-bit + SSD | 4-bit + SSD | 4-bit |
| **Inkling-2-Mini** · `inkling2` | — | — | NVFP4 | NVFP4 | NVFP4 | NVFP4 | NVFP4 |
| **Nemotron Dory1.0 4B** · `dory` | BF16 | BF16 | BF16 | BF16 | BF16 | BF16 | BF16 |
| **Nemotron 3 Nano 4B** · `nano-4b` | BF16 | BF16 | BF16 | BF16 | BF16 | BF16 | BF16 |
| **Nemotron Nano 9B v2** · `nano-9b` | NVFP4 | NVFP4 | NVFP4 | NVFP4 | NVFP4 | NVFP4 | NVFP4 |
| **Drex 2.0** · `kapitsa-systemone` | — | — | — | Q4† | Q4 | Q8 | Q8 |

The `9b` pack is mixed 4/5-bit Nace Q4 on Macs with matrix units (M5 and newer), and legacy 4-bit Nace on other Macs, including M3 and M4.

<sub>Cells name the catalog's variant labels — `4bit`, `5bit`, `6bit`, `8bit`, `bf16` and `nvfp4`, with `16gb`, `24gb` and Flash-Next's `64gb` shown as 2-bit — that `kapitsa serve <name>:<variant>` takes, the most precise one that starts on that Mac at the bottom of its working-set range: weights, drafter, activations and 8K tokens of context. † needs the top of the range, about 80% of the RAM against 69% at the bottom; — nothing starts. Flash-Next's 48 GB cell is its Q2_0 pack with the experts the budget does not hold streamed from the SSD, and Drex 2.0's Q4 and Q8 are its release builds, served by `kapitsa-systemone` ([decisions](docs/systemone.md)). The 24, 32 and 64 GB columns are `kapitsa doctor`'s plan, and so is any cell in the 16, 36, 48 and 128 GB ones that differs from the default variant those [Macs](#speed-on-each-mac) ran, usually 4-bit; `kapitsa doctor` prints the plan for this Mac.</sub>

## Speed on each Mac

The catalog models measured on each Mac, against the engines that run them: one collapsed section per Mac, with a table for each model family. Decode is a 512-token coding answer at T 0.6 (Flint at its card's T 1.0), prefill a 4K-token prompt. Under each model's name are the weights Kapitsa ran; the other engines' weights and how each number was measured are in [docs/benchmarks.md](docs/benchmarks.md#the-readmes-tables). Flint's speed from 1K to 128K tokens of prompt on the M5 Pro, against llama.cpp: [bench/results/2026-10-24-flint-m5pro-context](bench/results/2026-10-24-flint-m5pro-context/README.md).

<sub>Each cell: prefill / decode, tokens/s (a lone number is decode: no prefill run) · 🟩 fastest decode · ≈ a decode tie with Kapitsa · small type: the decoding method (none: no speculative decoding) · × can't run on that Mac · — not measured</sub>

<details>
<summary><b>MacBook Pro (16-inch, 2026) · M5 Max · 128 GB</b> · 10 models</summary>

**Qwen and Nemotron**

| Model | <mark>**Kapitsa**</mark> | <sub>mlx‑serve</sub> | <sub>oMLX</sub> | <sub>Splash</sub> | <sub>Ollama</sub> | <sub>MTPLX</sub> | <sub>MLX<br>(mlx-lm / mlx-vlm)</sub> | <sub>llama.cpp</sub> | <sub>LM&nbsp;Studio</sub> |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Qwen3.8-27B** · `27b`<br><sub>dense · 4-bit, 20.2 GB</sub> | 🟩 1126 / **144**<br><sub>KFlash · 7afb51d</sub> | 792 / 128<br><sub>DFlash2 · 26.10.3</sub> | 902 / 92<br><sub>DFlash2 · 0.7.3.dev2</sub> | 1039 / 116<br><sub>DFlash2 · 1.4.0</sub> | 844 / 71<br><sub>MTP · 0.40.11, MLX runner</sub> | 848 / 73<br><sub>MTP · 2.12.2</sub> | 856 / 56<br><sub>MTP · mlx-vlm 0.7.10</sub> | 578 / 48<br><sub>MTP · b11871</sub> | 918 / 33<br><sub>MLX runtime 1.13.1 (nax)</sub> |
| **Qwen3.6-35B-A3B** · `35b`<br><sub>MoE, 3B active · 4-bit, 22.1 GB</sub> | 🟩 6539 / **351**<br><sub>KFlash · 39f20c8</sub> | 4622 / 235<br><sub>MTP · 26.10.3</sub> | 3005 / 189<br><sub>DFlash2 · 0.7.3.dev2</sub> | 6386 / 281<br><sub>DFlash2 · 1.4.0</sub> | 3077 / 162<br><sub>MTP · 0.40.11, MLX runner</sub> | 4291 / 130<br><sub>MTP · 2.12.2</sub> | 4439 / 138<br><sub>DFlash2 · mlx-vlm 0.7.10</sub> | 2881 / 171<br><sub>MTP · b11669</sub> | 4672 / 136<br><sub>MLX runtime 1.13.1 (nax)</sub> |
| **Qwen3.8-Flash-Next 180B-A7B** · `flash-next`<br><sub>MoE, 7B active · 4-bit, 105.9 GB</sub> | 🟩 1726 / **108**<br><sub>KFlash · af7d795</sub> | 🟩 1720 / **108**<br><sub>26.10.2</sub> | 1260 / 107<br><sub>MTP · 0.7.1rc1</sub> | × | 60<br><sub>0.40.6</sub> | 1263 / 88<br><sub>MTP · 2.12.2</sub> | 1030 / 77<br><sub>MTP · mlx-vlm 0.7.8</sub> | 842 / 96<br><sub>b11669</sub> | × |
| **Nemotron Dory1.0 4B** · `dory`<br><sub>looped dense · NVFP4, 3.2 GB</sub> | 🟩 **122**<br><sub>KFlash · 7f4e709</sub> | × | × | × | × | × | 76<br><sub>mlx-lm 0.32.3.dev3</sub> | 9<br><sub>b11551</sub> | × |
| **Nemotron 3.5 Lightning 30B-A3B** · `lightning`<br><sub>hybrid MoE, 3B active · NVFP4, 22.9 GB</sub> | 🟩 **287**<br><sub>KFlash · 7f4e709</sub> | 190<br><sub>26.10.2</sub> | 190<br><sub>0.7.1rc1</sub> | × | 153<br><sub>0.40.6</sub> | 131<br><sub>2.12.2</sub> | 139<br><sub>mlx-lm 0.32.2</sub> | 159<br><sub>b11669</sub> | 110<br><sub>llama.cpp runtime 2.60.0</sub> |
| **Nemotron 3.5 Bolt 74B-A9B** · `bolt`<br><sub>hybrid MoE, 9B active · 2/4/8-bit mix, 25.1 GB</sub> | 🟩 1075 / **154**<br><sub>KFlash · 7f4e709</sub> | × | 903 / 71<br><sub>0.7.3.dev2</sub> | × | × | × | 936 / 66<br><sub>version not recorded</sub> | × | × |
| **Nemotron 3.5 Super-VL 120B-A12B** · `super`<br><sub>hybrid MoE, 12B active · NVFP4, 76.4 GB</sub> | 🟩 **87**<br><sub>KFlash · 7f4e709</sub> | × | 52<br><sub>0.7.1rc1</sub> | × | 64<br><sub>0.40.6</sub> | 44<br><sub>2.12.2</sub> | 46<br><sub>mlx-vlm git main 73d366e</sub> | 66<br><sub>b11669</sub> | 61<br><sub>llama.cpp runtime 2.60.0</sub> |

**Recursive Flint**

| Model | <mark>**Kapitsa**</mark> | <sub>llama.cpp</sub> | <sub>rec</sub> |
| --- | ---: | ---: | ---: |
| **Recursive Flint 40B-A2.5B** · `flint`<br><sub>MoE, 2.5B active · 4-bit, 22.6 GB</sub> | 🟩 5770 / **265**<br><sub>KFlash</sub> | 3827 / 130<br><sub>Q4_1, b11871</sub> | 2863 / 224<br><sub>0.1.0</sub> |

**DiffuSpace Clover**

| Model | <mark>**Kapitsa**</mark> |
| --- | ---: |
| **Clover-35B-A3B-Preview** · `clover`<br><sub>block-diffusion MoE, 3B active · 4-bit pack converted by tools/convert_clover.py, 19.5 GB (measured; the catalog's `clover` serves the same files)</sub> | 🟩 5981 / **304**<br><sub>KFlash</sub> |

**Tencent Hy4-flash**

| Model | <mark>**Kapitsa**</mark> | <sub>MLX<br>(mlx-lm / mlx-vlm)</sub> |
| --- | ---: | ---: |
| **Hy4-flash**<br><sub>MoE, 512 experts, top-16 · 8-bit trunk, 4-bit experts, 133.8 GB with its Engram tables (`nace-ai/Hy4-flash-MLX-4bit`, a model folder: not in the catalog)</sub> | 🟩 596 / **36**<br><sub>plain decoding</sub> | 228 / 21<br><sub>3.1-bit pack (the 4-bit one runs out of memory) · mlx-lm 0.32.2</sub> |

<sub>Kapitsa's cells are the 2026-11-01 runs (main 7f4e709, [results](bench/results/2026-11-01-m5-max-kapitsa/README.md)), each the median of three runs (Super-VL five) on AC power in High Power mode, Clover's in [its own folder](bench/results/2026-11-01-m5-max-clover/README.md), Flash-Next's a 2026-11-04 re-run on main af7d795 after #921, #922 and #923, three runs the same way, greedy 113.9 against 107.3 on 2026-11-01 ([results](bench/results/2026-11-04-m5-max-flash-next/README.md)), and the 27B's a 2026-11-05 re-run on 7afb51d (the tree of main 87d7dd5: 0.2.29 with #964, #969 and #970), three runs the same way ([results](bench/results/2026-11-05-m5-max-qwen-cells-87d7dd5/README.md)), and the 35B-A3B's a re-run on main 39f20c8 after #975 (its GPU prefill wavefront), three runs the same way ([results](bench/results/2026-11-05-m5-max-35b-cell-39f20c8/README.md)). The other engines' 27B, 35B-A3B and Bolt cells are the 2026-10-25 session (each engine's latest release, macOS 26.4); llama.cpp's 35B-A3B cell and the other engines' Flash-Next, Lightning, Super-VL and Dory cells are the 2026-10-18 runs, not yet re-measured; rec's and llama.cpp's Flint cells are one block on 2026-10-26 ([results](bench/results/2026-10-26-m5-max/README.md)). The build each cell ran is under its number; details in [bench/results/2026-10-25-m5-max](bench/results/2026-10-25-m5-max/README.md) and [its re-runs](bench/results/2026-10-25-m5-max/2026-10-26-reruns.md). Hy4-flash's cell is one `kapitsa bench` run on fearampgreed's MacBook Pro on the default profile, on 2026-11-20 at 21c5d9ce, #1360's head before its review commit (which changed only the expert store's sizing; on this Mac it still takes every expert) ([results](bench/results/2026-11-20-m5-max-hy4/README.md)); its mlx-lm cell is the 3.1-bit pack on 2026-11-20, one run, since mlx-lm runs out of memory on the 4-bit pack on this Mac ([head-to-head](bench/results/2026-11-20-m5-max-hy4/README.md#against-mlx-lm)).</sub>

</details>

<details>
<summary><b>MacBook Pro (16-inch, 2026) · M5 Pro · 48 GB</b> · 7 models</summary>

**Qwen and Nemotron**

| Model | <mark>**Kapitsa**</mark> | <sub>mlx‑serve</sub> | <sub>oMLX</sub> | <sub>Splash</sub> | <sub>Ollama</sub> | <sub>MTPLX</sub> | <sub>MLX<br>(mlx-lm / mlx-vlm)</sub> | <sub>llama.cpp</sub> | <sub>LM&nbsp;Studio</sub> |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Qwen3.8-27B** · `27b`<br><sub>dense · 4-bit, 20.2 GB</sub> | 606 / 77<br><sub>KFlash</sub> | 🟩 464 / **78**<br><sub>DFlash2 · 26.10.2</sub> | 446 / 51<br><sub>DFlash2 · 0.7.1rc1</sub> | 674 / 72<br><sub>DFlash2 · 1.4.0</sub> | 470 / 40<br><sub>MTP · 0.40.6</sub> | 462 / 41<br><sub>MTP · 2.12.2</sub> | 421 / 32<br><sub>MTP · mlx-vlm 0.7.8</sub> | 322 / 30<br><sub>MTP · b11669</sub> | 118 / 17<br><sub>MLX runtime 1.13.1</sub> |
| **Qwen3.6-35B-A3B** · `35b`<br><sub>MoE, 3B active · 4-bit, 22.1 GB</sub> | 🟩 2802 / **201**<br><sub>KFlash</sub> | 2494 / 156<br><sub>MTP · 26.10.2</sub> | 1619 / 144<br><sub>DFlash2 · 0.7.1rc1</sub> | 3514 / 181<br><sub>DFlash2 · 1.4.0</sub> | 1518 / 102<br><sub>MTP · 0.40.6</sub> | 2569 / 89<br><sub>MTP · 2.12.2</sub> | 2474 / 98<br><sub>DFlash2 · mlx-vlm 0.7.8</sub> | 1755 / 107<br><sub>MTP · b11669</sub> | 997 / 96<br><sub>MLX runtime 1.13.1</sub> |
| **Qwen3.8-Flash-Next 180B-A7B** · `flash-next`<br><sub>MoE, 7B active · Q2_0 experts streamed from the SSD</sub> | 🟩 1218 / **61**<br><sub>KFlash · e67b764f</sub> | × | × | 1178 / **≈56**<br><sub>1.5.0</sub> | — | × | × | 37 / 9<br><sub>c7474afc</sub> | — |
| **Nemotron Dory1.0 4B** · `dory`<br><sub>looped dense · NVFP4, 3.2 GB</sub> | 🟩 **70**<br><sub>KFlash</sub> | × | × | × | × | × | 53<br><sub>mlx-lm 0.32.2.dev0</sub> | 13<br><sub>version not recorded</sub> | × |
| **Nemotron 3.5 Lightning 30B-A3B** · `lightning`<br><sub>hybrid MoE, 3B active · NVFP4, 22.9 GB</sub> | 🟩 3141 / **159**<br><sub>KFlash</sub> | 1728 / 115<br><sub>MTP · 26.10.2</sub> | 1938 / 124<br><sub>MTP · 0.7.1rc1</sub> | × | 2369 / 92<br><sub>0.40.6</sub> | 1743 / 101<br><sub>2.12.2</sub> | 1881 / 94<br><sub>mlx-lm 0.32.2</sub> | 1915 / 101<br><sub>MTP · b11669</sub> | 1479 / 72<br><sub>llama.cpp runtime 2.60.0</sub> |
| **Nemotron 3.5 Bolt 74B-A9B** · `bolt`<br><sub>hybrid MoE, 9B active · 2/4/8-bit mix, 25.1 GB</sub> | 🟩 **79**<br><sub>KFlash</sub> | × | 39<br><sub>0.7.1rc1</sub> | × | × | × | 41<br><sub>version not recorded</sub> | × | × |

**Recursive Flint**

| Model | <mark>**Kapitsa**</mark> | <sub>llama.cpp</sub> | <sub>rec</sub> |
| --- | ---: | ---: | ---: |
| **Recursive Flint 40B-A2.5B** · `flint`<br><sub>MoE, 2.5B active · 4-bit, 22.6 GB</sub> | 🟩 2691 / **149**<br><sub>KFlash</sub> | 2072 / 92<br><sub>b11804</sub> | 2138 / 145<br><sub>0.1.0</sub> |

<sub>Qwen3.8-Flash-Next 180B-A7B does not fit in 48 GB, so both engines stream its experts from the SSD. With Q2_0 weights on both and Kapitsa's expert store pinned at 24 GB (the auto size here is about 29.9 GB, but four runs at that size were stopped at memory pressure), Kapitsa's prefill is behind on short prompts, level at 4K and 16K and 2.7% ahead at 32K: not the fastest everywhere (correction, 24 Oct: on Kapitsa's warm second leg alone its prefill is 13.5-14.5% behind at 1K, level at 4K and a few percent ahead at 16K and 32K; [numbers and caveats](docs/benchmarks.md#qwen38-flash-next-streamed-from-the-ssd-kapitsa-against-llamacpp-m5-pro-48-gb-2026-10-24)). The Flash-Next 180B Q2 row's Kapitsa and Splash cells are a 2026-10-30 re-measure ([record](bench/results/2026-10-30-m5-pro-flash-next-kflash/README.md)): Kapitsa at main `e67b764f` running **KFlash** against the plain Splash 1.5.0 release, both at `--expert-memory 16G --idle-release off`, interleaved K S K S, 5 legs per arm of 2 runs each, with the scripts of the 2026-10-27 run. Its decode is a 256-token answer at T 0, not this table's 512-token answer at T 0.6, counted from the first token to the last over 10 requests per engine; its 4K prefill is prompt tokens over time to first token on that run's own 4,074-token prompt, against this table's 4,133. Kapitsa read 61.3 decode (53.7-64.7) and 1,218 prefill (976-1,269) against Splash's 56.5 (51.9-60.2) and 1,178 (1,040-1,262): the ranges overlap, so by the rule registered before the run it is a tie, not a win. KFlash's interleaved A/B at `--expert-memory 20G` (29 Oct, more runs per arm) measured decode 1.101x and 4K prefill 1.004x the release, the same tokens as the release on 6 prompts × 22 runs ([numbers](docs/benchmarks.md#m5-pro)). The llama.cpp cell is the 2026-10-27 four-engine run, PR #751 ([record](bench/results/2026-10-28-m5-pro-flash-next-engines/README.md)), 2 requests. Kapitsa's own engine ran in that record too, with MTP depth 2 and its expert store pinned at 24 GB, not sized from free memory: 847 prefill and 53.7 decode at T 0, but three of its legs were stopped at memory-pressure level 4, with up to 4.5 GB of swap, late in the leg (16K prefill or turn 2), so its 16K and turn-2 cells have 9 runs against 12. Ollama and LM Studio were not run on that Q2_0 pack, so their cells are dashes, and mlx-serve, oMLX, MTPLX and MLX have no pack of this model that fits 48 GB.</sub>

</details>

<details>
<summary><b>MacBook Pro (16-inch, 2024) · M4 Pro · 48 GB</b> · 7 models</summary>

**Qwen and Nemotron**

| Model | <mark>**Kapitsa**</mark> | <sub>mlx‑serve</sub> | <sub>oMLX</sub> | <sub>Splash</sub> | <sub>Ollama</sub> | <sub>MTPLX</sub> | <sub>MLX<br>(mlx-lm / mlx-vlm)</sub> | <sub>llama.cpp</sub> | <sub>LM&nbsp;Studio</sub> |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Qwen3.5-4B** · `4b`<br><sub>dense · 4-bit, 4.6 GB</sub> | 🟩 1930 / **201**<br><sub>KFlash</sub> | 874 / 137<br><sub>MTP · 26.10.2</sub> | 803 / 102<br><sub>MTP · 0.7.1rc1</sub> | × | 758 / 109<br><sub>MTP · 0.40.6</sub> | 780 / 104<br><sub>MTP · 2.12.2</sub> | 843 / 88<br><sub>MTP · mlx-vlm 0.7.8</sub> | 650 / 70<br><sub>MTP · b11669</sub> | 801 / 81<br><sub>MLX runtime 1.13.1</sub> |
| **Qwen3.8-27B** · `27b`<br><sub>dense · 4-bit, 20.2 GB</sub> | 🟩 396 / **63**<br><sub>KFlash</sub> | 129 / 54<br><sub>DFlash2 · 26.10.2</sub> | 136 / 45<br><sub>DFlash2 · 0.7.1rc1</sub> | 53<br><sub>DFlash2 · 1.4.0</sub> | 124 / 32<br><sub>MTP · 0.40.5</sub> | 126 / 36<br><sub>MTP · 2.12.2</sub> | 131 / 28<br><sub>MTP · mlx-vlm 0.7.8</sub> | 84 / 18<br><sub>MTP · b11669</sub> | 127 / 15<br><sub>MLX runtime 1.13.1</sub> |
| **Qwen3.6-35B-A3B** · `35b`<br><sub>MoE, 3B active · 4-bit, 22.1 GB</sub> | 🟩 1168 / **161**<br><sub>KFlash</sub> | 986 / 124<br><sub>MTP · 26.10.2</sub> | 1035 / 127<br><sub>DFlash2 · 0.7.1rc1</sub> | 135<br><sub>DFlash2 · 1.4.0</sub> | 892 / 89<br><sub>MTP · 0.40.5</sub> | 918 / 80<br><sub>MTP · 2.12.2</sub> | 985 / 86<br><sub>DFlash2 · mlx-vlm 0.7.8</sub> | 663 / 69<br><sub>MTP · b11669</sub> | 957 / 86<br><sub>MLX runtime 1.13.1</sub> |
| **Nemotron Dory1.0 4B** · `dory`<br><sub>looped dense · NVFP4, 3.2 GB</sub> | 🟩 **64**<br><sub>KFlash</sub> | × | × | × | × | × | 48<br><sub>mlx-lm 0.32.3.dev3</sub> | 6<br><sub>version not recorded</sub> | × |
| **Nemotron 3.5 Lightning 30B-A3B** · `lightning`<br><sub>hybrid MoE, 3B active · NVFP4, 22.9 GB</sub> | 🟩 945 / **112**<br><sub>KFlash</sub> | — | — | × | — | — | 721 / 65<br><sub>DSpark · mlx-vlm 0.7.8</sub> | — | — |
| **Nemotron 3.5 Bolt 74B-A9B** · `bolt`<br><sub>hybrid MoE, 9B active · 2/4/8-bit mix, 25.1 GB</sub> | 🟩 519 / **69**<br><sub>KFlash</sub> | — | 298 / 35<br><sub>0.7.1rc1</sub> | × | — | — | 300 / 32<br><sub>mlx-vlm 0.7.8</sub> | × | — |

**Recursive Flint**

| Model | <mark>**Kapitsa**</mark> | <sub>llama.cpp</sub> | <sub>rec</sub> |
| --- | ---: | ---: | ---: |
| **Recursive Flint 40B-A2.5B** · `flint`<br><sub>MoE, 2.5B active · 4-bit, 22.6 GB</sub> | 🟩 968 / **128**<br><sub>KFlash</sub> | 977 / 80<br><sub>b11804</sub> | 796 / 127<br><sub>0.1.0</sub> |

<sub>Splash's cells are Splash 1.4.0 at decode only (2026-10-21): Splash needs macOS 26.4 or later, and this MacBook is on 27.0.1. On an AWS EC2 Mac mini M4 Pro (48 GB, macOS 26.7) on 2026-10-28, Splash 1.4.1 read 1056 / 140 on the 35B-A3B and 251 / 50 on the 27B, against Kapitsa 0.2.23's 1171 / 169 and 392 / 65 on the same Mac ([record](bench/results/2026-10-28-m4pro-ec2-macos26/README.md)).</sub>

</details>

<details>
<summary><b>MacBook Pro (16-inch, 2023) · M3 Pro · 36 GB</b> · 10 models</summary>

**Qwen and Nemotron**

| Model | <mark>**Kapitsa**</mark> | <sub>Ollama</sub> | <sub>MTPLX</sub> | <sub>MLX<br>(mlx-lm / mlx-vlm)</sub> | <sub>llama.cpp</sub> |
| --- | ---: | ---: | ---: | ---: | ---: |
| **Qwen3.5-4B** · `4b`<br><sub>dense · 4-bit, 4.6 GB</sub> | 🟩 703 / **120**<br><sub>KFlash</sub> | 600 / 67<br><sub>MTP · 0.40.8</sub> | 612 / 64<br><sub>MTP · 2.12.2</sub> | 642 / 56<br><sub>MTP · mlx-vlm 0.7.8</sub> | 512 / 50<br><sub>MTP · b11804</sub> |
| **Qwen3.5-9B** · `9b`<br><sub>dense · legacy 4-bit pack, 9.0 GB</sub> | 🟩 381 / **77**<br><sub>KFlash</sub> | — | — | 353 / 27<br><sub>mlx-lm 0.32.2</sub> | 307 / 23<br><sub>b11804</sub> |
| **Qwen3.8-27B** · `27b`<br><sub>dense · 4-bit, 20.2 GB</sub> | 🟩 110 / **40**<br><sub>KFlash</sub> | 99 / 23<br><sub>MTP · 0.40.8</sub> | 99 / 22<br><sub>MTP · 2.12.2</sub> | 102 / 18<br><sub>MTP · mlx-vlm 0.7.8</sub> | 86 / 16<br><sub>MTP · b11804</sub> |
| **Qwen3.6-35B-A3B** · `35b`<br><sub>MoE, 3B active · 4-bit, 22.1 GB</sub> | 🟩 855 / **106**<br><sub>KFlash</sub> | 681 / 58<br><sub>MTP · 0.40.8</sub> | 671 / 53<br><sub>MTP · 2.12.2</sub> | 695 / 53<br><sub>DFlash2 · mlx-vlm 0.7.8</sub> | 578 / 53<br><sub>MTP · b11804</sub> |
| **Nemotron Dory1.0 4B** · `dory`<br><sub>looped dense · NVFP4, 3.2 GB</sub> | 🟩 450 / **36**<br><sub>KFlash</sub> | × | × | 344 / 30<br><sub>mlx-lm 0.32.2.dev0</sub> | — |
| **Nemotron 3 Nano 4B** · `nano-4b`<br><sub>hybrid Mamba-2 · FP8, 5.3 GB</sub> | 765 / 34<br><sub>KFlash</sub> | — | — | — | 🟩 413 / **35**<br><sub>Q4_K_M, b11804</sub> |
| **Nemotron Nano 9B v2** · `nano-9b`<br><sub>hybrid Mamba-2 · NVFP4, 7.9 GB</sub> | 330 / 21<br><sub>KFlash</sub> | — | — | 🟩 **25**<br><sub>4-bit, mlx-lm 0.32.2</sub> | — |
| **Nemotron 3.5 Lightning 30B-A3B** · `lightning`<br><sub>hybrid MoE, 3B active · NVFP4, 22.9 GB</sub> | 🟩 788 / **75**<br><sub>KFlash</sub> | — | — | 514 / 39<br><sub>DSpark · mlx-vlm 0.7.8</sub> | — |
| **Nemotron 3.5 Bolt 74B-A9B** · `bolt`<br><sub>hybrid MoE, 9B active · 2/4/8-bit mix, 25.1 GB</sub> | 🟩 256 / **50**<br><sub>KFlash</sub> | — | — | — | — |

**Recursive Flint**

| Model | <mark>**Kapitsa**</mark> | <sub>llama.cpp</sub> |
| --- | ---: | ---: |
| **Recursive Flint 40B-A2.5B** · `flint`<br><sub>MoE, 2.5B active · 4-bit, 22.6 GB</sub> | 🟩 801 / **74**<br><sub>KFlash</sub> | 772 / 51<br><sub>b11804</sub> |

<sub>macOS 14.1, on AC power: Kapitsa's macOS 14 kernels (macOS 15 and later run fused ones). mlx-serve, oMLX and Splash need a newer macOS (×); LM Studio was not installed; rec 0.1.0 refuses this Mac: it requires 48 GiB. Each cell but Flint's is one run of the M4 Pro's protocol (Flint's is the mean of two runs, #341), the other engines in the M4 Pro's setup (not re-tuned here). Nano 4B and 9B v2: Kapitsa runs NVIDIA's published checkpoints, which keep some layers in BF16/FP8, so it reads more per token than the 4-bit files: the 4B's FP8 is ~1 byte per weight against Q4_K_M's ~0.6, the 9B's NVFP4 ~6.11 GB per token against 4.67 GB for mlx-lm's 4-bit. Nano 9B v2 on mlx-lm: no prefill shown, because its template ignores enable_thinking and the timed first token is a thinking token.</sub>

</details>

<details>
<summary><b>MacBook Pro (14-inch, 2021) · M1 Pro · 16 GB</b> · 7 models</summary>

**Qwen and Nemotron**

| Model | <mark>**Kapitsa**</mark> | <sub>mlx‑serve</sub> | <sub>oMLX</sub> | <sub>Ollama</sub> | <sub>MTPLX</sub> | <sub>MLX<br>(mlx-lm / mlx-vlm)</sub> | <sub>llama.cpp</sub> | <sub>LM&nbsp;Studio</sub> |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Qwen3.5-4B** · `4b`<br><sub>dense · 4-bit, 4.6 GB</sub> | 🟩 401 / **97**<br><sub>KFlash</sub> | 286 / 62<br><sub>MTP · 26.10.2</sub> | 281 / 55<br><sub>MTP · 0.7.1rc1</sub> | 298 / 55<br><sub>MTP · 0.40.6</sub> | 305 / 42<br><sub>MTP · 2.12.2</sub> | 308 / 46<br><sub>mlx-lm 0.32.2</sub> | 315 / 38<br><sub>MTP · b11669</sub> | 308 / 47<br><sub>MLX runtime 1.13.1</sub> |
| **Qwen3.5-9B** · `9b`<br><sub>dense · legacy 4-bit pack, 9.0 GB</sub> | 🟩 217 / **57**<br><sub>KFlash</sub> | 159 / 37<br><sub>MTP · 26.10.2</sub> | — | — | — | 170 / 30<br><sub>mlx-lm 0.32.2</sub> | — | — |
| **Qwen3.6-35B-A3B** · `35b:16gb`<br><sub>MoE, 3B active · 2-bit experts (GGUF), 10.8 GB</sub> | 🟩 462 / **52**<br><sub>KFlash</sub> | × | × | — | × | × | 38<br><sub>b11669</sub> | — |
| **Nemotron Dory1.0 4B** · `dory`<br><sub>looped dense · NVFP4, 3.2 GB</sub> | 🟩 **39**<br><sub>KFlash</sub> | × | × | × | × | 30<br><sub>mlx-lm 0.32.3.dev3</sub> | 4<br><sub>b11551</sub> | × |
| **Nemotron 3 Nano 4B** · `nano-4b`<br><sub>hybrid Mamba-2 · FP8, 5.3 GB</sub> | 🟩 **37**<br><sub>KFlash</sub> | — | — | — | — | 21<br><sub>BF16, version not recorded</sub> | 28<br><sub>Q4_K_M, b11669</sub> | — |
| **Nemotron Nano 9B v2** · `nano-9b`<br><sub>hybrid Mamba-2 · NVFP4, 7.9 GB</sub> | 🟩 **25**<br><sub>KFlash</sub> | — | — | — | — | 18<br><sub>mlx-lm 0.32.2</sub> | 14<br><sub>Q4_K_M, version not recorded</sub> | — |

**Recursive Flint**

| Model | <mark>**Kapitsa**</mark> | <sub>llama.cpp</sub> |
| --- | ---: | ---: |
| **Recursive Flint 40B-A2.5B** · `flint:16gb`<br><sub>MoE, 2.5B active · 2-bit experts (GGUF), 11.9 GB</sub> | 🟩 414 / **61**<br><sub>KFlash</sub> | 43<br><sub>d772569</sub> |

</details>

<sub>Other precisions: `--model 35b:6bit` is five times closer to bf16 than the 4-bit default ([KL](docs/benchmarks.md#quality-qwen36-35b-a3b-against-bf16-2026-10-19)). All but Lightning, Dory, the two Nemotron Nanos, Flint, Clover, Ornith and the 35B's `16gb` read images. What runs on a Mac of each size: [Models](#models). [Every model's variants and draft models](docs/usage.md#models-and-downloads)</sub>

## Get release notices

Watch → Custom → Releases on [nace-ai/kapitsa](https://github.com/nace-ai/kapitsa) puts every new version in your notifications.

## Star history

<a href="https://star-history.com/#nace-ai/kapitsa&Date">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://api.star-history.com/svg?repos=nace-ai/kapitsa&type=Date&theme=dark">
    <img alt="Star history of nace-ai/kapitsa on GitHub" src="https://api.star-history.com/svg?repos=nace-ai/kapitsa&type=Date">
  </picture>
</a>

<sub>[How KFlash works](docs/kflash.md) · [Architecture](docs/architecture.md) · [Contributing](CONTRIBUTING.md) · [Press kit](docs/assets/brand/README.md) ·
Apache 2.0, © 2026 [Nace AI](https://nace.ai) · [Third-party notices](THIRD_PARTY_NOTICES)</sub>
