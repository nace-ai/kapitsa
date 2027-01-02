# Contributing

Thanks for helping make Kapitsa faster. A few rules keep it fast and correct.

## Build from source

You need a Mac with Apple silicon and macOS 14 or later (Kapitsa is tested on macOS 15 and later), the Xcode Command
Line Tools (`xcode-select --install`) and CMake 3.24 or later.

```bash
git clone https://github.com/nace-ai/kapitsa.git && cd kapitsa
./install.sh                                                               # check, build, put kapitsa on the PATH
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release && cmake --build build -j   # or: everything, tools included
```

In a clone, `./install.sh` checks for Apple silicon (and a terminal not running under Rosetta), macOS 14 or later, the
Command Line Tools (it opens their installer) and CMake (it offers `brew install cmake`; `--yes` doesn't ask). It builds
the `kapitsa` and `systemone` targets in Release and installs `kapitsa` to `/opt/homebrew/bin` when that is writable,
else to `~/.local/bin` (`--prefix DIR` picks another folder), with `LICENSE` and `THIRD_PARTY_NOTICES` in
`../share/kapitsa` relative to that folder, and `kapitsa-systemone` (the Drex decision server, docs/systemone.md) and
`kapitsa-drex-pointer` beside it. Run it again to update; `./install.sh --help` lists its options. By hand,
`cmake --build build --target kapitsa` builds only the `kapitsa` command, into `build/kapitsa` (`--target systemone` is
the server, into `build/systemone`).

The Metal kernels are embedded in the binary as source and compiled by macOS at runtime, so neither Xcode nor the
offline `metal` compiler is needed. The GPU pipelines are created when a model loads; `NI_PREWARM=0` creates them on
first use instead.

## SDK build and tests

See [sdk/README.md](sdk/README.md) for the opt-in C ABI build, usage and CPU tests.
The [Node/TypeScript binding](sdk/node/README.md) adds CPU-only FFI tests and a type check;
its opt-in real-model test follows the same GPU authorization and locking rules.
`build/load_error_test` checks error recovery, joined workers, file cleanup and the CLI's fatal exit on the CPU.
Its optional `--gpu` mode checks real Metal failures and buffer cleanup under the GPU lock.
`build/sdk_model_test MODEL_DIR` additionally checks streaming, retained handles,
concurrent requests, cross-thread cancellation, failed loads and loading again after destruction.
`build/sdk_deferred_test --small-gpu` checks deferred Metal compilation with tiny buffers.
`build/sdk_deferred_test MODEL_DIR` injects missing pipelines during initial generation,
concurrent requests and a real DFlash2 batch, then checks failure, teardown and reload; the model
must have a compatible DFlash2 drafter. Fault hooks are compiled only into this test executable.
CI compiles `sdk_model_test` and `sdk_deferred_test` but does not run their GPU modes;
`fn_store_test` is built and run as a CPU test. All `sdk_deferred_test` modes use Metal.
GPU modes require authorization, the shared GPU lock and an idle GPU under [AGENTS.md](AGENTS.md).
The SDK model tests additionally exercise ownership on a temporary lock file. Report actual runs in the PR.

## Tests

`build/dflash_row_test` checks the CPU draft-row decoder against independently packed 2–8-bit rows and BF16 copies,
including group boundaries, cross-word codes, buffer offsets and output guards. No model or GPU is needed.

`build/dflash_lowrank_cache_test` checks the low-rank drafter cache identity on the CPU: changing Q4 codes
with unchanged scales and biases changes both the key and the computed factors. No model or GPU is needed.
`build/dflash_plan_test` checks optional low-rank drafter memory reservations on the CPU.
`build/dflash_plan_test --gpu MODEL_DIR` compares a real drafter load against its reservation, allowing 8 MiB
for buffer page rounding and existing small scratch estimates. The latter mode takes the GPU lock.

These run on the CPU. The tools (`build/api_test`, `build/parser_test`, `build/tokenizer_test`, `build/vit_check`,
`build/bench_test`) come with the full build.

| Command | What it checks | Needs |
| --- | --- | --- |
| `python3 tests/test_server.py --cli build/kapitsa` | The command line, offline: model names and aliases, `pull --dry-run`, `list`, `rm`, refusals, early port errors. It starts `kapitsa serve` on stand-in models, so it takes the GPU lock itself and waits for it (not when `NI_LOCK_HELD=1` says you hold it) | the GPU lock |
| `python3 tests/test_server_lock.py` | That lock behavior of `test_server.py --cli`, on a throwaway lock file | nothing |
| `python3 tests/test_vk_cpu_tests_lock.py` | `vk cpu-tests`' `test_server_cli` entry fails at once when another process holds the GPU lock, and runs when it is free or the caller says it holds it, on a throwaway lock and a stub checkout | `lsof`, `git` |
| `python3 tests/test_idle_unload.py [--no-gpu] [--model 4b]` | `kapitsa serve --idle-unload`: bad values refused (CPU, `--no-gpu`, also in CI); on a Mac with a small model (takes the GPU lock): released after idle, loaded again by the next request with the same reply, the `auto` pressure gate both ways, `/v1/models` and a second request during a slow load | `--no-gpu`: `build/kapitsa`; the rest: a Mac and a small model |
| `python3 tests/test_sidecar.py build/kapitsa` | `kapitsa mtp-sidecar` writes the same bytes as `tools/mtp_sidecar.py` | nothing |
| `python3 tests/test_hub_download.py build/kapitsa` | Interrupted model adoption and download retries against a local HTTP fixture: existing SHA256/Git-blob digests, matching files, corrupt transfers and completed offline reuse. Also runs in `test_server.py --cli`. | nothing; no model load |
| `python3 tests/test_bench.py build` | `kapitsa bench` against the harness: the same requests as `bench.py` (both run against a scripted server), its rates on the published runs' data, the result file, submitting (dry runs, a stand-in gh), the GPU lock; `build/bench_test self` checks the Mac table and formats | `pip install jsonschema` for the schema check |
| `python3 tests/test_update.py build` | `kapitsa update` and the automatic update against a release server in the test (`KAPITSA_UPDATE_URL`; nothing from GitHub), on temporary installs made by `install.sh`: real signed releases, the checks that refuse bad ones, the switch, the rollback, Homebrew, app and source installs, the background check (throttle, off switches, time limit, `kapitsa bench`), what the requests carry; `build/update_test` checks version order and kinds of install | nothing (the full build, for `build/update_test`) |
| `python3 tests/test_community.py build` | The community results: `tools/community_check.py`'s checks and labels, `tools/community_table.py` (and the leaderboard data it writes), the pull request check against a stand-in API | `pip install jsonschema` |
| `python3 tests/test_logit_compare.py` | `tools/logit_compare.py` on synthetic dumps: its numbers against a direct computation, records matched in any order, the gate's verdicts and refusals, numpy against the standard library; `tools/logit_floor.py`'s gate | nothing |
| `python3 tests/test_sampled_tokens.py --reference OLD/ni_run --candidate build/ni_run --model MODEL --out NEW_DIR` | Actual sampled token IDs from two Release builds, frozen Qwen prompt, seed 42, T=.7, K20, top-p=.95, 512 tokens; `--spec 1` also requires an active MTP head. Takes the GPU lock; saves logs, IDs and hashes. Numerical check, not a timing run; see the script's docstring | a compatible Qwen tokenizer, the model and GPU |
| `python3 tests/test_sampled_tokens_harness.py` | Failure controls for the sampled-token comparison, using fake executables and temporary GPU lock files | nothing |
| `python3 tests/test_logit_dump.py build` | `build/logit_dump`'s output directory: a nested missing path made with its parents, an existing one kept, one under a file refused, each before the corpus, the GPU lock and the model; a `--verify-rows` other than 8, 16 or 32 refused before the directory is made | nothing |
| `python3 tests/test_reasoning.py` | `bench/reasoning`: the grader's equivalences and near misses, the frozen problem sets, a run against a scripted server (the requests, grading, resuming, the GPU lock on a test file) and the report; with the problems downloaded, `reasoning.py check` and the sets' draw | nothing (`python3 bench/reasoning/reasoning.py fetch` for the last two) |
| `python3 tests/test_structured.py --cli build [MODEL_DIR]` | Structured output, offline: `build/grammar_test` (JSON Schema and tool-call grammars against accepted, open and rejected texts, the schemas refused; with a tokenizer, every mask along valid replies and random walks against brute force, and the mask's time per token) and how the three APIs read `response_format`, `text.format`, `output_format`, `tool_choice` and strict tools (`build/structured_check`) | nothing (the 4B's tokenizer, when downloaded, for the mask checks) |
| `build/execution_session_test` | `ExecutionSession` (`src/engine/execution_session.h`) over a fake work function: one start, cancel from another thread, `cancelled` never after `finished`, `finished` held until an in-flight `cancelled` returns, `wait()` from a delta or a cancel callback refused, a session destroyed without starting, and the worker joined once | nothing |
| `build/think_control_test` | The thinking budget's control (`src/engine/think_control.h`): chains, trees, a drafted `<think>`, closing text, tool calls, a cap of 0, the first block only, `fill()` against `push()` on random chains and trees, and whole replies under each decode loop's gating, through the functions `src/engine/engine.cpp` calls for it | nothing |
| `build/http_stream_test` | The HTTP stream (`src/server/http_stream.h`) with a fake execution, through httplib's own chunked writer: success, an empty end, an engine error before and after the first byte, a throwing writer and meter, an abandoned provider, a client disconnect (the session cancelled, `after` skipped), the keepalive frame ahead of the end frame, early-accept mode, telemetry, prompt progress events in order between the first event and the first delta | nothing |
| `build/disconnect_test` | Non-streaming requests over loopback with a fake decode: close and reset cancellation, a reset behind queued request bytes, a live pipelined request left intact, and a wait outside a served request | nothing |
| `build/prefix_cache_test` | The SSD prefix cache's store: pieces and entries written and read back byte for byte and taken back after a restart, CRCs, torn writes, the quota and its eviction order, the volume filling up, threads writing and reading at once, other models' caches, the namespace's lock | nothing |
| `build/vision_pixels_test` | Image pixel storage: page alignment, mapped length and padding, copy/move lifetime, overflow, and every Qwen bicubic resize branch | nothing |
| `build/cluster_test [--live]` | Several Macs (`src/cluster/`): the Bonjour TXT record and `GET /cluster`'s JSON read back, where a Mac that would not hold a model whole sends its requests (`pick_server`), `kapitsa cluster`'s table; `--live`: a stand-in server advertised over Bonjour, then found, read and timed by a browser on this Mac | nothing (`--live`: the local network) |
| `build/attn_reduce_test --gpu [--small]` | Shared split maxima and exponential weights against the original reduction bitwise and against fp64: 1-1024 splits, live row counts, empty splits with poisoned partials, tied maxima, underflow and output guards. Takes the GPU lock; run `--small` first with `MTL_SHADER_VALIDATION=1 MTL_DEBUG_LAYER=1` | the GPU |
| `build/attn_reduce_test --bench` | Interleaved original/shared-statistics reduction timings on the 27B's head layout, after warmup. Includes short shapes where production keeps the original kernel (fewer than 8 splits). Takes the GPU lock; kernel time, not model throughput | the GPU |
| `build/tree_reduce_test --gpu [P]` | Fused tree-tail attention and reduction against the separate kernels bitwise and against fp64: live row counts, branch slots, KV strides, empty history, nonzero gates and poisoned unused scratch. Without `P`, covers positions through 128K. Takes the GPU lock; run with `MTL_SHADER_VALIDATION=1 MTL_DEBUG_LAYER=1` | the GPU |
| `build/tree_reduce_test --bench P` | Interleaved separate/fused attention timings at logical position `P` on the 27B's head layout. Includes history, tail and reduction; takes the GPU lock. Kernel time, not model throughput | the GPU |
| `build/norm_x8_test small`, `check`, `bench` | Fused RMSNorm + X8 preparation against separate kernels bytewise and fp64, including low tables, transposed tables, normalized rows and guard bytes. Takes the GPU lock; run `small` first with both Metal validation layers. `bench` prints 32 interleaved AB/BA pairs per shape, kernel time only. | the GPU |
| `build/norm_x8_model_check MODEL IDS PREFIX OUT [PASSES=24] [R=1]` | Teacher-forced one/two-row verification and native MTP hidden outputs on fixed prefixes (not covered by `logit_dump`'s eight-row verify). Takes the GPU lock; compare new output directories from `NI_NORM_X8=0` and the default, plus the standard `logit_dump` gate. | a Qwen model with native MTP, the GPU |
| `build/rope_pair_test --gpu [--small]` | RoPE and M-RoPE against the original kernels bitwise, including untouched cache rows and guard bytes. Run `--small` first with `MTL_SHADER_VALIDATION=1 MTL_DEBUG_LAYER=1`; the full matrix covers head dimensions through 512 and zero, partial and full rotary widths. Takes the GPU lock | the GPU |
| `build/rope_pair_test --bench` | Six interleaved original/shared-angle pairs per shape on the 27B head layout. Prints every GPU timing and thermal state; takes the GPU lock. Kernel time, not model throughput | the GPU |
| `build/fn_store_test` | The streamed-expert cache (`src/model/expert_store.h`) on a synthetic pack in a temporary folder, a thread playing the GPU: every routed expert in its slot at each handshake and still there at the next, read-ahead (right and wrong), verify windows, prefill sweeps, a hot set kept through a sweep (ARC), direct and widened 16 KiB reads; the n-gram table's reader (GGUF IQ4_NL and Q8_0 rows, affine shards) | nothing |
| `build/fn_dflash_test [--gpu]` | Qwen3.8-Flash-Next's DFlash2 plumbing: the target's streams from `hc_count`, the drafts' `target_hidden_reduction` checks; `--gpu`: the `stream_mean` capture kernel against the CPU (GPU lock) | nothing |
| `build/drafter_attach_test [--net]` | `kapitsa import`'s drafter attach (`src/hub/`): which model shape gets which catalog drafter, and a folder that already has one, has no config or has an unknown shape is left alone; `--net`: also fetches the Qwen3.5-4B drafter (1.3 GB) into a temp folder, checks the files and the manifest, and that a second call fetches nothing | nothing (`--net`: network, 1.3 GB) |
| `python3 tools/qwen4_exp_q20_test.py` | The Q2_0 Flash-Next converter on a tiny synthetic GGUF and pack: planes, dequantization, config, index, sparse table, the table from the GGUF (`--table gguf`) | numpy |
| `python3 tools/qwen4_exp_pack_test.py` | The Flash-Next converter's n-gram table from a `config.json`: Flash-Next's hash constants, the ids against `src/model/ngram.cpp` on another geometry, the table layout checked against a checkpoint's shard shapes | numpy |
| `build/fn_q2_bench check --small`, `build/fn_q2_bench store` | The Q2_0 expert kernels at small shapes against a CPU reference in double (and through the slot table, bit for bit), and through the expert store mid-pass; run them under `MTL_SHADER_VALIDATION=1 MTL_DEBUG_LAYER=1` and the GPU lock | the GPU |
| `build/exl3_test` | The EXL3 reference decoder (`src/model/moe_exl3.h`): tile 0 of two of Sushi's MCG fixtures (K2.5 at window 12, K3 at window 16) against the weights exllamav3 decodes, bit for bit; the tensor-core placement, the rates and `shapes_ok`'s refusals; `Qwen4Exp::norm_offset`, which tells a Flash-Next pack's RMSNorm convention | nothing |
| `build/exl3_check [--fixtures DIR] [--pack DIR]` | The prefill's register weight fragments against the CPU decoder, bit for bit, at every even rate 16-64 and every window 8-16, with output guards. The EXL3 routed-expert kernels (`src/kernels/exl3moe.metal`, the community EXL3 packs) against the CPU reference on random experts at K1 to K4 (n 16, 24, 32, 40, 48, 64) and windows 16 and 15: decode / verify rows (1, 3, 8) and prefill tiles (37 and 300 tokens), each with a corrupted tile that must fail the bar; `--fixtures` (Sushi's `src/exl3/fixtures`): the reference decoder against the weights exllamav3 decodes, bit for bit; `--pack`: layer 0's experts of an EXL3 pack. Takes the GPU lock; run under `MTL_SHADER_VALIDATION=1 MTL_DEBUG_LAYER=1` | the GPU (Sushi's repo for `--fixtures`, a pack for `--pack`) |
| `build/api_test [MODEL_DIR...]` | The Anthropic Messages and OpenAI Responses translations: request mapping, exact event sequences, each coding agent's settings; the Chat Completions stream's bytes, keepalive, prompt progress (`return_progress`) and errors; with a model folder, tool loops through its chat template, and what a draft read ahead (`POST /v1/draft`) reads at every point of typing a message: a prefix of the request's prompt | a model folder for the template checks (default: the 35B and 27B, if downloaded) |
| `venv/bin/python tests/sdk_check.py build/api_test` | The official `anthropic` and `openai` Python SDKs parse every recorded reply | a venv: `python3 -m venv venv && venv/bin/pip install anthropic openai` |
| `build/parser_test MODEL_DIR` | The streaming parser (reasoning, content, tool calls) on real token ids; with a Flint folder, its GLM-format tool calls too | a Qwen or Flint model folder |
| `build/tokenizer_test` | Flint's pre-tokenizer split against the pieces Hugging Face tokenizers 0.23.3 makes of the same texts (a synthetic tokenizer.json, one token per piece) | nothing |
| `build/split_place_test` | Where a split model's layers go (`src/cluster/place.h`): runs that fit every Mac's memory with the fastest pass (each Mac's layers over its bandwidth), the head's own tensors and its n-gram layers, ties broken towards the most memory left everywhere; when the Macs stream the experts the runs follow their memory instead (each holds the same multiple of its budget, so a small fast Mac takes the smaller share); nothing when the Macs do not hold the model | nothing |
| `build/gemm_slices_test` | A large prefill GEMM's 2048-row slices (`src/model/gemm_slices.h`): every row covered once, each slice's input and output views inside their buffers, aligned, and refused on overflow; and which model shapes take the slices | nothing |
| `build/kv_grow_test` | How far a conversation's KV cache grows within the memory budget (`src/model/kv_grow.h`): the copy a grow holds is counted and kept to what the room allows, so a growing conversation is served up to its room (kapitsa#1300's numbers), and a roomy grow is unchanged | nothing |
| `build/draft_ids_test` | Which ids a conversation's MTP drafts score beside the static ones (`src/model/draft_ids.h`): ids one by one and whole pages of a script, English and code without pages, the cap, and a slot used again giving what a new conversation gets | nothing |
| `build/slot_policy_test` | Whether a prompt extends all live rows in a slot, so a short continuation can keep its conversation slot (`src/engine/slot_policy.h`) | nothing |
| `build/qwen4_config_test` | What a Qwen 4 config.json asks that the Qwen3.8-Flash-Next path does not run (`src/model/qwen4_config.h`): Flash-Next's published config runs, with the 2-bit EXL3 pack's YaRN only named as not applied, and each setting the path does not run is refused alone | nothing |
| `build/qwen4_layout_test` | Where a Qwen 4 folder keeps its n-gram table and MTP head (`src/model/qwen4_layout.h`), on synthetic folders: a community mixed-precision layout (table row shards and MTP head in the model's own shards, a shard's codes and coefficients in different files, an 8-bit group-64 `block_inject_weight` dequantized to bf16 by `affine_to_bf16`) and Kapitsa's own (`ple.safetensors`, `mtp.safetensors`, a bf16 injection), the table's rows read back through `NgramTable`, and what the trunk load reads | nothing |
| `build/json_file_test` | The parsed-JSON cache the planners read config.json through (`src/util/json_file.h`): a synthetic 8 MB Nemotron-H config read back as nlohmann's own parse, a second read without a parse, 2,000 reads in well under a second, a rewritten file read again, missing / empty / broken files null, eviction past the cache's size, threads reading at once | nothing |
| `build/affine_pack_test` | The loader's helpers for MLX affine packs (`src/model/affine_pack.h`): a weight's bit width from its shapes (3/4/5/6/8, a community 6-bit MTP sidecar's real shapes, shapes that fit none), float16 / float32 to bf16 over every float16 bit pattern (finite stays finite, error within bf16 rounding, the count of changed values exact) | nothing |
| `build/ffn_share_test` | The kernels the Neural Engine split's GPU part runs a dense FFN layer on (`src/model/ffn_share.h`'s `gpu_part`, the one rule `plan()`, `init_ane()` and `enc_mlp_gpu_part_qmt` decide by): a projection's format from its shapes; one format throughout and a GGUF Q4_K_M import's Q4_K gate/up with Q6_K down take the matrix units, while 3-bit gate/up with a 4-bit g64 down keeps the older share. |
| `build/systemone_test` | System One's pointer heads (`src/systemone/systemone.cpp`): a readout head (Drex Max v1) and a projected one (Drex v2.0) read back from synthetic files, the first N readout outputs, the temperature rules, wrong sizes and options past the head's width refused | nothing |
| `python3 tests/test_drex_max.py --cli build` | Drex Max v1: `tools/drex_pointer.py` extracting the readout head from a synthetic safetensors / GGUF, and `systemone --encode` laying out Max requests (one ChatML row per question, the decide row, refused images and oversize rows) with no backbone weights | nothing |
| `build/remote_test` | A split model's reserve on its other Macs (`src/model/remote.h`, `remote_reserve`): a fake stage records each growth asked of it and answers by its own rounding (or fails, or is lost); the reserves the engine makes must ask only past what it holds, take what it holds from its answer, and ask again after a failure | nothing |
| `build/ane_segment_check [--gpu]` | Dense ANE FFN supported input widths through 8192 and rejection of wider inputs; `--gpu` checks rotation against an fp64 reference and segmented/full activation packing and weight staging, offsets, tails, padding and guards. GPU mode takes the GPU lock; use `MTL_SHADER_VALIDATION=1 MTL_DEBUG_LAYER=1` | nothing (`--gpu`: a Mac with Metal) |
| `python3 tests/test_ane_profile.py [build/ane_segment_check]` | 224 fresh-process M1/M2/M3/M4/M4 Max/M5/M5 Max, profile, NI_ANE override and NI_ANE_UNITS cases; device-independent disabled shapes reserve no ANE memory | built segment checker; CPU only |
| `build/iq_layout_test` | GGUF IQ expert blocks (IQ1_S, IQ2_XXS, IQ2_S, IQ3_XXS, IQ3_S) repacked into the layout of `src/kernels/wfmt_iq.metal` and decoded as the kernels build their MMA operands, from the Metal source's own grid tables, against `gguf::dequantize`; the type helpers | nothing |
| `build/ink2_gguf_test` | Inkling-2-Mini GGUF import (`src/model/inkling2_gguf.h`): scalar reads of its GGUF blocks against `gguf::dequantize`, the NVFP4 repack's values, and the Q8 bytes and gate/up rows | nothing |
| `build/plan_weights_test` | `kapitsa doctor`'s plan of a GGUF or native checkpoint from its headers, offline, in temp folders: which plans have their weights on this Mac and which are only planned | runs `build/kapitsa`; the native-checkpoint case also needs one downloaded catalog model (its `config.json` and `model.safetensors.index.json`) and is skipped without one |
| `build/bench_moe_iq --validate --fmt GU:DN [--topk K --shared SI --shared-bits 4]` | The IQ MoE kernels (rows, 8-row verify, prefill) at small shapes against a CPU reference in double (`gguf::dequantize` of the GGUF blocks); without `--validate`, the real shapes and their time per call; `--tensors FILE.gguf --layer L` a real layer. Flint's forms: `--topk 6 --shared 1024 --shared-bits 4`. Run `--validate` under `MTL_SHADER_VALIDATION=1 MTL_DEBUG_LAYER=1` and the GPU lock | the GPU |
| `build/flint_compile` | Compiles Flint's kernels and the base library's pipelines it runs (no GPU work); run Flint's kernels themselves under `MTL_SHADER_VALIDATION=1 MTL_DEBUG_LAYER=1` (`build/logit_dump` on a Flint folder takes the 16-key tiles there) | a Mac with Metal |
| `build/ink2_check MODEL_DIR [GOLDEN_JSON]` | Inkling-2-Mini tokenizer, layer-checkpoint parity, top-10 logits and 24-token greedy rollouts against `tests/fixtures/ink2_golden.json`; run under `lockf -k /tmp/kapitsa-gpu.lock` and `MTL_SHADER_VALIDATION=1 MTL_DEBUG_LAYER=1` (`ink2_msg_gate` uses `9,600 B` static threadgroup memory). `python3 tools/make_ink2_golden.py [--model-dir DIR] [--out FILE]` regenerates the self-referential PyTorch golden (`Inkling2Ref`) from pinned `thinkingmachines/Inkling-2-Mini` | an Inkling-2-Mini folder and the GPU (`torch`, `numpy`, `safetensors`, `tokenizers` for `make_ink2_golden.py`) |
| `python3 tests/vision/check_cpu.py build/vit_check MODEL_DIR [--quick]` | The Qwen image processor against Pillow (and Hugging Face's processors when torch and transformers are installed) | a Qwen3.5-4B, Qwen3.6 or Qwen3.8 folder; Pillow and numpy |
| `python3 tests/vision/check_radio_cpu.py MODEL_DIR build/vit_check IMAGE.png...` | Nemotron 3.5 Bolt's image processor against NVIDIA's own | the Bolt folder; torch |

`qmm_draft_check MODEL_DIR PROMPT_IDS NEW_OUTPUT [--from REFERENCE_OUTPUT]` dumps a DFlash2 pass under the GPU lock.
It checks seven proposal rows, hidden states, top candidates and per-layer debug tensors on three fixed anchors;
`--from` compares every saved byte and fails on any difference. Build the tool explicitly and use a new output
directory for each run. These are correctness runs, not performance measurements.

`qmm_packed_coeff_check` (build explicitly) checks the auxiliary Q4 image: `check-cpu-codec` uses no GPU;
`check-codec`, `check-small`, `check-segments` and `check-scales` exercise small kernels under the GPU lock
and should run with `MTL_SHADER_VALIDATION=1 MTL_DEBUG_LAYER=1`. `check-shapes` checks full-size GPU
outputs and fixed FP64 samples. The default kernel is `qmm8pc_b4_nf1`; an explicit `qmm8snb_b4_nf2` checks the
original path. Failures exit nonzero; dispatch counts distinguish candidate coverage from fallback. The kernel
retains the original K partitions, including when a geometry falls back to the original output tile.
`check-shapes-9b` additionally covers the 9B target/drafter matrix sizes, including the 4096-by-12288 down projection.
`NI_QMM_COEFF_FIXTURES=MANIFEST` enables `check-cpu-fixtures` (no GPU) and `check-real-coeff` (full GPU outputs and FP64).

`tools/qmm_device_ab.py` checks the 4B packed-QMM device default with interleaved builds. Build
`qmm_device_conditions` explicitly, then pass `--old OLD/kapitsa --new NEW/kapitsa --model MODEL_DIR
--probe build/qmm_device_conditions --out NEW_DIRECTORY`. The controller holds the GPU lock and warms both greedy
and 4K sampled execution with distinct inputs. Measured prompts are evicted between requests and must report zero
cached tokens. It checks actual AC power, one-minute load, thermal state and paging counters before and after each
arm and request, plus 250 ms GPU
samples and CPU usage over rolling one-second windows. One resident native sampler reads IOKit's `AppUsage` counters
directly, avoiding probe/ps/ioreg process launches at every sample. `proc_pid_rusage` records the tested process tree's CPU time;
both total usage and estimated background usage (total minus that owned work, as a share of all CPU cores) are retained.
Defaults require load <= 2, background CPU <= 10%, nominal thermal state, automatic AC power mode, no pageouts or swap,
and no observed foreign GPU activity (only WindowServer is excluded). Missing samples and failed probes invalidate
the run. CPU contention is gated on each timed request; CPU peaks in the surrounding bookkeeping remain diagnostic.
The 10% background budget preserves the preparation rule of at least 90% total CPU idle when the tested process is
idle; during inference its own CPU work is accounted separately. This is the limit used in the M4 Pro validation
record, whose accepted requests peaked at 9.47% estimated background usage across all 14 CPU cores.
All other checks cover the entire arm as well. All requested pairs and identical nonempty outputs are required.
`--pair-attempts N` optionally retries both arms after an environment failure (default 1: no retry), accepting only the
first fully valid pair within the declared cap. A valid half of a rejected pair is discarded with its counterpart;
every attempt remains in the output, and output/shape/cache failures stop the series rather than trigger retries.
`--start-seconds FIRST LAST` can restrict starts within each minute to avoid a known periodic desktop refresh;
it never bypasses the environment checks. Use more pairs when reducing repeats per leg, and report the complete protocol.
`python3 tests/test_qmm_device_ab.py` fault-injects these checks on the CPU without a model or GPU.

End to end, against a running server (this one runs the 4B on the GPU and downloads it, 3.3 GB, the first time):

```bash
build/kapitsa serve --model 4b --port 8090 &
python3 tests/test_server.py http://127.0.0.1:8090   # --api-key KEY for a server started with one
kill %1
```

The SSD prefix cache across restarts (starts its own servers, takes the GPU lock; a temporary `KAPITSA_HOME`, a 2 GiB
cache, removed at the end): `python3 tests/test_disk_cache.py build/kapitsa ~/.cache/kapitsa/models/qwen3.5-4b-4bit`
(`--ttft` also times the follow-up cold, from the SSD and from memory).

Cancellation during continuation prefill (starts its own servers, takes the GPU lock):
`python3 tests/test_prefill_cancel.py --cli build/kapitsa --model MODEL_DIR --output NEW_DIR` checks repeated
prefill cancellation, retention of a completed prefix, retry text against an uninterrupted request, and cold-cancel
fallback. It takes the GPU lock, disables the SSD cache and ANE, and retains request/event/server logs in a new folder.
`--reference OTHER_BINARY` uses another build for the uninterrupted request. This does not replace the logit gate or
interleaved performance checks.

Reading a user's draft ahead (`POST /v1/draft`; starts its own servers, takes the GPU lock):
`python3 tests/test_draft.py build/kapitsa ~/.cache/kapitsa/models/qwen3.5-4b-4bit` checks that a follow-up writes the
same tokens with and without drafts before it (drafts extended, edited in the middle, deleted, a paste, a reading a
request interrupts) and that the request continues the drafts' state; `--measure` times the follow-up's first token
without and after a draft.

A thinking budget at the context's end (starts its own servers, takes the GPU lock):
`python3 tests/test_think_cap_edge.py build/kapitsa ~/.cache/kapitsa/models/qwen3.5-4b-4bit` sends greedy capped
requests whose reply runs into a 4,096-token context and checks that the MTP loop at depths 1 to 3, with
`NI_TC_INLINE` on and off, writes the same generated token ids as `--spec 0` (from `NI_TRACE_TOKENS`, whose lines
carry every generated id as `ids`).

## Layout

- `src/server/`: the command line, the HTTP server, the coding-agent launchers and the chat page.
- `src/api/`: the Anthropic Messages and OpenAI Responses translations, and each coding agent's settings.
- `src/engine/`: chat templates, conversation slots and prefix reuse, the SSD prefix cache (`prefix_cache.*`: the
  store; `engine_disk.cpp`: what a slot saves and restores), the output parser, `kapitsa doctor`.
- `src/model/`: the Qwen3.5-family and Nemotron-H backends and their drafters; `src/kernels/` and `src/metal/`: the
  Metal kernels and runtime.
- `src/ane/`: the Neural Engine bridge; `src/vision/`: image decoding, processors and vision towers.
- `src/hub/`: the model catalog, `--model` resolution and downloads; `src/gguf/`: `kapitsa import`.
- `src/update/`: Kapitsa updating itself (the kind of install, the latest release, the checks, the switch);
  `src/server/update_cmd.cpp`: `kapitsa update` and the daily background check.
- `src/bench/`: `kapitsa bench`: the benchmark harness's protocol, the Mac and its conditions, the result file and its
  submission; `bench/community/`: the community results and their checks.
- `src/loader/`: the safetensors loader; `src/tokenizer/`: byte-level BPE, identical to Hugging Face's tokenizers.
- `tools/`: check, measurement and benchmark programs, each built as `build/<name>`; `bench/`: benchmark prompts,
  quality data and the cross-engine harness (`bench/batch/`: requests at once, their latency, throughput and exactness,
  batched decoding's tokens against single-stream ones, and a stress test); `tests/`: the checks above.

[docs/architecture.md](docs/architecture.md) walks through a request and maps the sources;
[docs/usage.md](docs/usage.md) documents the commands, options and switches.

## Code style

- Keep new code in the style of the code around it: C++20, in the existing formatting. Comments explain why.
- No new dependencies without a strong reason: Kapitsa builds with the Xcode Command Line Tools and CMake alone.
- Run new or changed Metal kernels at small sizes first, with `MTL_SHADER_VALIDATION=1 MTL_DEBUG_LAYER=1`: a kernel
  that reads or writes out of bounds can fault the GPU and take the desktop down with it. The layer counts static
  threadgroup memory twice on macOS 26.x, so kernels above 16,384 B of it abort under the layer whatever the change is
  (AGENTS.md has the measurements); say so in the PR instead.

## Speed changes

- Measure on the GPU only when nothing else runs on it, and interleave the runs of the old and the new build (A B A B
  ...). Report every run, not the best one, with the Mac, the macOS version and the commit.
- A default changes only after an interleaved A/B and the [output check](#output-check): the logits against the old
  build's, with differences allowed only within this Mac's noise floor (near-ties). A default that only switches which
  published pack a catalog name downloads has its own rule in AGENTS.md (KL to BF16 for both packs, a task score and the
  speed A/B), not the floor check.
- Put the numbers in the pull request, with the change that produced them.
- A new feature ships on by default for the whole class of hardware or model it targets: a matrix-unit optimization for
  every Mac with matrix units, a MoE path for every MoE model. Show the interleaved A/B and the output check on at least
  two setups that differ in chip class or model family when two such setups exist for the class (one is enough when
  only one exists). A narrow gate (an exact chip, core count, RAM size or one model) needs a win of at least 10% on the
  target that is slower or broken on the wider class, with that evidence cited. A feature that is promising but not yet
  faster anywhere stays an open PR until it is, even when a paper or another engine has the idea. Kill switches, debug switches and measuring tools are exempt.
  AGENTS.md ("Defaults follow the concept, not the measured cell") has the full rule.
- On in the fast profile for a class counts as on by default, for a feature that moves outputs no more than the
  fastest other engine does there (docs/profiles.md). The same class and evidence rules apply.

## Output check

Did a change move the model's outputs beyond noise? Dump the logits over the whole vocabulary after the same fixed
prefixes with the old and the new build, compare the dumps, and gate the difference at twice the model's noise floor on
this Mac:

```bash
build-main/logit_dump MODEL_DIR /tmp/ref              # the old build (origin/main built in build-main); GPU lock
build/logit_dump MODEL_DIR /tmp/new --from /tmp/ref   # the new build, on the reference's prefixes
python3 tools/logit_compare.py /tmp/ref /tmp/new      # exit status 1 past the gate
```

- `logit_dump` (its header has the details) prefills 8 windows cut from `bench/corpus.txt` (prefixes of 512 to 3200
  tokens) as the engine prefills a prompt, then feeds the next 24 tokens of each teacher-forced (every row the text's own
  next token, whatever the model would pick) through each decode path: `step` (plain decoding), `verify` (the
  single-stream verify: KFlash's tree verify on Qwen, as DFlash2's cycle runs it) and `batch` (four requests in one
  pass, as the engine batches them); `prefill` holds each window's last prompt row as the prefill samples it. Per path
  it writes `sequences.txt`, `records.txt` and `logits.f32` (about 190 MB on the Qwen models: delete them after):
  a plain binary layout, so a dump of the same prefixes from another engine compares too.
- `--paths` defaults to `step,verify,batch`. Flint, Dory and Flash-Next decode one request at a
  time, and `batch` is fatal on them ("... no batch path"): pass `--paths step,verify` to both builds. Dory's `verify`
  needs `--loop-kv per-loop`; with its default last-loop KV pass `--paths step`. `prefill` is written whatever
  `--paths` says. `logit_dump MODEL_DIR OUT --list-paths` prints the paths a model has, from its config.json alone (a
  Qwen under a new `model_type` in `src/model/qwen4_config.cpp`'s table gets its layout's), and `tools/logit_floor.py`
  takes its paths from it.
- Each path feeds a window's scored rows in passes of `k` rows (`verify`: 8, or Qwen's `--verify-rows`, or Flint's
  `NI_FLINT_VERIFY_ROWS`, or Flash-Next's MTP depth + 1; `batch`: `--batch-rows`; `step`: 1), rounded up to whole
  passes. A window whose sequence
  is shorter than its first scored prefix plus that rounded count is fatal ("the verify path's passes of 8 rows need
  ..."). The corpus's windows hold their scored rows and one token more, so the default 24 rows fit every default pass;
  a `--rows` or `NI_FLINT_VERIFY_ROWS` whose pass does not divide the rows can fail, and so can a `--from` set whose
  windows do not fill whole passes.
- `--verify-rows 16` or `32` (Qwen with KFlash's tree verify): the verify's tree is a chain of that many live rows, a wide
  tree verify, as the 27B's 16-row DFlash2 block runs it; the default 8-row pass takes other kernels there (on the M5,
  `attn8m_partial_zone` instead of `attn8t_partial_tree_g6`). A change to the wide verify gates on a dump with it, with
  `--rows 32` so that the windows hold whole passes.
- `--from DIR` reads `DIR`'s records (or its `verify`, `step` or `batch` subfolder's). If it stops at
  `cannot read DIR/sequences.txt`, the reference run most likely failed before it wrote its dumps (they are written
  after the model loads and the paths are checked): read that run's error, not the new build's.
- `meta.json`'s `build` names the commit, as `kapitsa --version` does. CMake reads it with `git rev-parse` when it
  configures (`CMakeLists.txt`), so a `cmake --build` of a build directory configured at another commit keeps the
  old one, and a `-DKAPITSA_GIT=` value stays in the cache until you pass another. Re-run `cmake -S . -B build`
  after you check out a commit, and read `meta.json`'s `build` before you cite a dump.
- `tools/logit_compare.py` matches records by their prefix tokens and reports, in fp64 over the vocabulary, the rows
  that are bitwise the same, the top-1 agreement and every flip with the reference's margin between the two tokens, the
  mean, median, p99 and largest KL of the candidate from the reference, and the change in the next token's negative
  log-likelihood. It passes when the mean and p99 KL are at most twice the floor's, there are at most twice its flips
  (two in 192 rows at least), and every flip is a near-tie: at a reference margin under `near_tie`, the largest margin
  the floor's own differences moved by half or more (twice them can flip it). When the two dumps' `prefill` rows are
  bitwise the same, the change touched only the passes after the prefill, and the decode paths are held to the decode
  floor; otherwise to the whole floor. The bounds are in `tools/logit_floors/<model>.json` (the dump's `meta.json`
  names the model); `--against SOURCE` takes one source of the floor, a flag overrides its own bound. With numpy it
  takes a second per path, without ~20 s.
- The noise floor is how far the logits of the same prefixes move between the ways the engine legitimately computes
  them: alone or decoding together with three others, plain decoding or the verify, DFlash2's chains or KFlash's trees,
  a prefill cut into chunks of 512 rows instead of 2048 (a conversation's cached turns cut it anywhere), the Neural
  Engine split or the GPU alone (dense models: the split takes chunks of 512 rows or more, and the server prefills on
  the GPU until its program is ready). The worst of them per measure is the floor; the decode floor is the worst of
  those that leave the prefill bitwise the same (the first three). `tools/logit_floor.py MODEL_DIR` measures both
  (minutes on the GPU) and writes the JSON with every source's numbers. On the M4 Pro (MacBook Pro 16-inch 2024,
  48 GB), macOS 27.0.1, 0.1.39 (0553f55), the KL of the 192 verify rows (Dory: of plain decoding), mean / p99:

  | Model | Decode passes (alone vs 4 together) | Chunks of 512 vs 2048 | Neural Engine vs GPU | Gate: KL mean / p99, near-tie | Decode gate |
  | --- | --- | --- | --- | --- | --- |
  | Qwen3.6 35B-A3B 4-bit | 2.6e-4 / 3.0e-3 | 2.0e-4 / 6.8e-3 | (no split) | 5.1e-4 / 1.4e-2, 0.060 | 5.1e-4 / 6.0e-3, 0.060 |
  | Qwen3.8 27B 4-bit | 2.0e-7 / 3.3e-6 | 6.6e-5 / 1.5e-3 (GPU alone: 4.6e-8 / 1.2e-6) | 1.9e-4 / 7.0e-3 | 3.8e-4 / 1.4e-2, 0.40 | 4.1e-7 / 6.6e-6, 0 |
  | Qwen3.5 4B 4-bit | 5.1e-7 / 5.3e-6 | 2.1e-4 / 3.7e-3 (GPU alone: 1.0e-6 / 7.0e-6) | 9.3e-4 / 6.6e-3, 1 flip | 1.9e-3 / 1.3e-2, 1.52 | 1.0e-6 / 1.1e-5, 0 |
  | Nemotron-Labs Dory 4B NVFP4 | (one request at a time) | 1.4e-3 / 1.6e-2, 2 flips | (no split) | 2.8e-3 / 3.1e-2, 0.99 | bitwise only |

  The same build twice is bitwise the same on every path of all four. On the dense models the batched rows are bitwise
  the chain verify's (alone against together is KFlash's tree verify against chains; plain decoding is closer still),
  and chunking moves the prefill only where it moves rows between the Neural Engine and the GPU. The 35B's decode
  floor is 500 to 1300 times theirs: batched, its experts run in other groupings than in the tree verify's
  row-independent tiles, and a few rows move far (one by KL 0.034). A near-tie bound of 0 means no row came within
  twice the floor's reach of a flip: any flip fails. Dory's chunking changes its arithmetic (last-loop KV: a chunk's
  rows see each other's same-loop keys), not only its rounding. For scale, on the 4B: the verify's MLP gate/up on one
  fused kernel (`NI_V8_GUSPLIT=0`) passes the decode gate (KL mean 7.2e-7); its codes as 1024 + q (`NI_V8_CM=0`) fail
  it (3.3e-6, one row at 5.4e-4); the same weights re-encoded as 8-bit (`NI_REQUANT=8`: every kernel other) pass the
  whole gate (7.7e-4, one flip at a margin of 0.03).
- An M5 or later takes `tools/logit_floors/<model>.m<N>.json` when there is one (`logit_compare.floor_name`, from the
  dump's `meta.json` Mac; `--floor` still wins): its tensor_ops paths sum in an order no earlier GPU runs, so its floor
  is its own, and `logit_floor.py` writes it there instead of over the M4 Pro's. `flint-4bit.m5.json` (M5 Pro 48 GB,
  macOS 26.5.2, 0.2.7 `9d88378`) is the first. Flint's repeat and 512-row chunks are bitwise on both chips, so its floor
  is the verify against plain decoding alone, a few rows whose routing flips: on 768 rows (`--rows 96`) the medians are
  1.6e-6 and 4.8e-6 against means of 1.9e-3 with the shipped tensor_ops prefill GEMMs and 1.1e-2 with `NI_QMT=0`, a
  swing of 6x (23x on 192 rows, kept in the file's `rows_192`); no source of Flint's moves the prefill. Both paths ship
  on the M5 (the default and its kill switch), so the gate is twice the worst of the two on 768 rows (`--also
  NI_QMT=0`): mean 2.2e-2, p99 0.19, 6 flips in 768 (M4 Pro: 1.0e-2 / 8.4e-2 on 192). The file also carries Flint's
  own `reorder_gate`, which `--reorder` takes instead of the 35B's (exceeded 7-13x by a pure reorder of Flint): twice
  the qmt against `NI_QMT=0` drift of the decode paths, fast and safe math (mean 2.8e-2, median 1.7e-4, p99 0.39), with
  a median bound (3.3e-4) a larger error on every row would cross first (not yet shown with one). It bounds a reorder's
  drift only (a flip under 5.8 logits is not refused by itself): a change gated with it also shows the per-GEMM check
  and the temperature-0 continuations above. `logit_floor.py --rows 96 --also NI_QMT=0 --reorder` measures all of it;
  `--rescore` derives the floors and both gates again from the file's sources (this Mac's file by default).
- `flash-next-q20.m5.json` (Qwen3.8-Flash-Next, Q2_0 pack streaming its experts from the SSD, store pinned at 24 GB
  with `NI_EXPERT_STORE=24`; M5 Pro 48 GB, macOS 26.5.2, 0.2.15 `e24a59ea`, `--also NI_QMT=0 --reorder`): every source
  is bitwise on 192 rows, with and without `NI_QMT=0`: the repeat on every path, the 512-row chunks, and plain decoding
  against the verify, which is the MTP cycle's 3 rows (no batch path, no Neural Engine split). Its floor and decode
  floor are 0, so its gate is bitwise: a change that moves any row fails it. Its `reorder_gate` is twice the qmt against
  `NI_QMT=0` drift of the decode paths, with fast and with safe math (1 flip in 192 at a margin under 0.55): mean KL
  1.8e-3, median 1.0e-4, p99 2.8e-2, near-tie 0.55. It bounds a change of summation order only. A kernel that also
  rounds an intermediate differently (an attention whose P goes to half before P·V, as tensor_ops' operands are)
  changes what is computed. It stays on the floor's gate and shows its numbers. The prefill is covered only through
  the KV cache that the step and verify rows read; the 8 prefill rows' logits are in the file but are not gated. In
  QSA prefill attention, the 2432-, 2816- and 3200-token windows reach the masked arm (`attn_prefill11m`): the second
  of their two even 2048-row chunks, and the later 512-row chunks, end past the 2048-key budget. The other windows take
  the dense kernel, and no window reaches the per-row list arm past 8192 keys. The step and verify rows of the windows
  of 2048 tokens or more decode over the selected blocks only.
- Put the comparison's output in the pull request. A change that is not meant to move outputs shows "every row bitwise
  identical" or passes the gate; one that moves them on purpose (a precision, a quantization) fails it and says so, with
  the numbers. A floor changes only with the conditions it measures (re-measured, in a pull request of its own), never
  to let a change pass.
- Raw dumps of `nh_eval --vcheck`, `ni_v8check` (`NI_V8CHECK_DUMP`) and `ni_run --dump-all-logits` compare with
  `tools/logit_compare.py --vocab V`. Other questions have their own checks: `tools/kflash_invariance.py` and
  `moe_tree_check` (a tree's size or shape must not change a row, bit for bit), `moe_exact_check` (nor how many rows of
  a short prefill pass share an expert), `logit_dump --chunk 128` against `--chunk 37` (nor how a prompt is cut into
  short passes: every row bitwise identical), `bench/batch/match.py` (batched
  against single-stream greedy replies through the server); `batch_check` and `ni_v8check` time their passes while a
  kernel is developed.

## Benchmarks

The [benchmark harness](bench/harness/README.md) runs Kapitsa and other engines through the same client-side benchmark,
one engine at a time; [docs/benchmarks.md](docs/benchmarks.md) has the published results.

A result from `kapitsa bench --submit` goes in as a pull request from a fork ([bench/community](bench/community/README.md))
with the two files generated from it: `bench/community/RESULTS.md` and `docs/site/leaderboard-data.js`. One command writes
both, and the `community-table` check fails when either is stale:

```bash
python3 tools/community_table.py    # also runs python3 tools/build_leaderboard_data.py
git add bench/community/RESULTS.md docs/site/leaderboard-data.js
```

If main moves before the merge (another result landed), rebase and run it again.

## Releasing

A release is a pull request that sets the version (`CMakeLists.txt`, the `KAPITSA_VERSION` fallbacks in `src/`, the
`install.sh` example and `packaging/homebrew/kapitsa.rb`) and, once it is merged, the tag `vX.Y.Z` on the merge commit.
The tag runs [`.github/workflows/release.yml`](.github/workflows/release.yml): it builds the tarball, publishes the
GitHub release with its `.sha256`, makes the Homebrew bottle (`kapitsa-X.Y.Z.arm64_{tahoe,sequoia,sonoma}.bottle.tar.gz`,
one file under three names, uploaded to the same release), pours the formula with its `bottle do` block from that release
and tests it locally, and opens a pull request with the formula in
[nace-ai/homebrew-tap](https://github.com/nace-ai/homebrew-tap). The bottle is what lets `brew install` work on a Mac with
stale or missing Command Line Tools: a formula without one is a source build to Homebrew, which checks for a CLT that
supports the macOS version before it installs anything, though Kapitsa compiles nothing. The tap's default branch needs an approval, so a tap
reviewer approves and merges that pull request before `brew install nace-ai/tap/kapitsa` serves the release. Then
write the release notes (`gh release edit vX.Y.Z --notes-file FILE`), one line per user-facing change, crediting
outside authors.

### The `TAP_GITHUB_TOKEN` secret (Homebrew tap)

Without this repository secret the workflow cannot open the formula's pull request in
[nace-ai/homebrew-tap](https://github.com/nace-ai/homebrew-tap) (the tap refuses direct pushes to its default branch),
and a stable release's `Homebrew formula` step fails instead of passing quietly: `brew install nace-ai/tap/kapitsa` is
an install path (README, docs/usage.md, and what `kapitsa update` tells Homebrew users to run). Its job summary then
holds the formula to put there by hand. To make the tap update automatic, an owner of the `nace-ai`
organization sets it up once:

1. Create a [fine-grained personal access token](https://github.com/settings/personal-access-tokens/new) (for a shared
   machine user rather than a person, where the organization has one). Resource owner: `nace-ai`. Repository access:
   only `nace-ai/homebrew-tap`. Permissions: Repository permissions, Contents, Read and write (the formula's branch) and Pull requests, Read and
   write (its pull request); nothing else. Pick an
   expiry (90 days to a year) and note the date. If the organization requires approval for tokens, an owner approves it
   under Organization settings, Personal access tokens.
2. Add it to this repository: Settings, Secrets and variables, Actions, New repository secret, name `TAP_GITHUB_TOKEN`,
   the token as the value. Or: `gh secret set TAP_GITHUB_TOKEN -R nace-ai/kapitsa` and paste it.
3. Check it on the next release: the `Homebrew formula` step should end with a warning that the tap serves the previous
   version until its pull request is merged, and a `kapitsa X.Y.Z` pull request by `github-actions[bot]` should be open
   in the tap. It fails if the branch's formula sha256 is not the release's. If it fails with a 403, the token lacks
   Contents or Pull requests write on the tap, has expired, or is waiting for organization approval. Then have a tap
   reviewer approve and merge that pull request.

When the token expires, create a new one the same way and replace the secret. Never commit the token or paste it into an
issue or pull request.

## Pull requests

- One change per pull request, with its measurements when it touches speed or memory.
- New code follows the [code style](#code-style) above.
- By contributing you agree that your contribution is licensed under the Apache License 2.0 (see [LICENSE](LICENSE)).

Report security issues privately: see [SECURITY.md](SECURITY.md).
