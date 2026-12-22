// The models `kapitsa serve --model <name>[:<variant>]` knows by name: the one table to edit to add a model, add a
// variant (another precision of the same model) or change a model's default variant. Nothing else needs to change:
// the downloader, `pull`, `list`, `--help` and the folder names (<name>-<variant>) follow this table.
//
// - Models are listed as the README and the picker show them: Qwen from small to large, then Nemotron from small to
//   large, then Recursive's Flint, then DiffuSpace's Clover. `kapitsa serve` without --model takes the most capable one that fits this Mac
//   (best_model's order, src/server/main.cpp).
// - `--model <name>` takes the model's default variant where the engine's memory plan of its headers leaves room for
//   one --ctx conversation with its drafter, else the first of its fallbacks that does (smaller variants, best
//   first). The default is the highest-quality variant whose decode with speculative decoding stays within ~10% of
//   the 4-bit variant's on a 48 GB M4 Pro (measured: quality against
//   the bf16 model, decode and prefill speed); today that is 4-bit for every model, as each step up in precision
//   reads 22% (5-bit) to 89% (8-bit) more bytes per token.
// - A variant pins its weights to a revision (a commit), so a download is always the same bytes; every file of the
//   repo but .gitattributes is fetched. Its companions are fetched with it: an MTP head ("mtp": files taken from a
//   repo; "mtp-sidecar": built from an official checkpoint's mtp.* tensors, with the result's sha256 and size) and a
//   DFlash2 drafter ("dflash2", in the dflash2/ folder that `--dflash auto` looks in first; "dflash": a DFlash (v1)
//   drafter, Qwen3.5-4B's, in the same folder). Both run with a trunk of any precision (the drafter reads the trunk's
//   embedding and output layer in any format). Nemotron 3.5 Bolt's and Super-VL's companion is NVIDIA's LiLiCorr
//   drafter for each ("lilicorr", in dflash/ as oMLX lays it out), Lightning's NVIDIA's DSpark drafter ("dspark", in
//   dflash/ too).
// - A GGUF variant (`gguf`: one file of the repo, pinned by sha256 and size) downloads that file alone and converts it
//   with `kapitsa import` into the variant's folder, which keeps the conversion, not the file. It has no companions
//   (the import replaces the folder).
// - download_gb is shown before a download (weights and companions). Memory needs no entry: the engine plans it
//   from the variant's headers (a GGUF variant's: the import's plan of the file's header).
// - The 4-bit variants' repos and revisions are the Nace Agent app's, so the app and the CLI download the same bytes.
#include "hub/hub.h"
#include "engine/device_profile.h"

namespace ni::hub {

namespace {

// The companions every precision of a model shares
Companion mtp35() {
  // the MTP head a community release ships with the public 4-bit 35B (its own file in the repo)
  return {.kind = "mtp",
          .repo = "Youssofal/Qwen3.6-35B-A3B-MTPLX-Optimized-Speed",
          .revision = "95460516fbfe34c48f577f67c9ed191f5d61fbaf",
          .files = {"mtp.safetensors", "mtplx_runtime.json"}};
}
Companion dflash35() {
  return {.kind = "dflash2",
          .repo = "incoai/Qwen3.6-35B-A3B-DFlash2",
          .revision = "51ef7b6923ad6c14cb1bb41c37a9041446496ab6",
          .files = {"config.json", "model.safetensors", "LICENSE"},
          .subdir = "dflash2"};
}
Companion mtp27() {
  // the MLX packs have no MTP head; this community 27B MTP pack ships Qwen's (mtplx_runtime.json: it reads the post-norm hidden
  // state)
  return {.kind = "mtp",
          .repo = "Youssofal/Qwen3.8-27B-MTPLX-Optimized-Speed",
          .revision = "1d5087d2062c02b279180a53e4016cf9cd7a3d7e",
          .files = {"mtp.safetensors", "mtplx_runtime.json"}};
}
Companion dflash27() {
  // Nace AI's retrain of incoai/Qwen3.8-27B-DFlash2 with a 16-row block, the block KFlash drafts with on one slot
  // (the same shape and size; 5.36 tokens per cycle against 5.04 on an M5 Pro, #401)
  return {.kind = "dflash2",
          .repo = "nace-ai/Qwen3.8-27B-DFlash2-Kapitsa",
          .revision = "4f950469095a4c799ca2297b1f444b349e672b71",
          .files = {"config.json", "model.safetensors"},
          .subdir = "dflash2"};
}
Companion mtp4() {
  // the MLX packs drop the MTP head: built from the official checkpoint's 15 mtp.* tensors (241 MB by range requests,
  // not the 9.3 GB checkpoint), byte for byte what tools/mtp_sidecar.py makes; bf16, quantized to 4-bit at load
  return {.kind = "mtp-sidecar",
          .repo = "Qwen/Qwen3.5-4B",
          .revision = "851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a",
          .sha256 = "4f491dd27975520ec9c9bfa970ca215cc7f12a0328761d3656ab7b9f388e472a",
          .size = 241200816};
}

Companion dflash4() {
  // z-lab's DFlash (v1) block drafter for Qwen3.5-4B (Apache-2.0; 1.27 GB of bf16, 4-bit at load), in the dflash2/
  // folder that --dflash auto looks in first: the DFlash2 path runs DFlashDraftModel checkpoints too (no block conv,
  // no candidate selector)
  return {.kind = "dflash",
          .repo = "z-lab/Qwen3.5-4B-DFlash",
          .revision = "9a1996ccf887b79ab3af4fcbf8c1d1f4b5658bcf",
          .files = {"config.json", "model.safetensors"},
          .subdir = "dflash2"};
}

Companion mtp9() {
  // as the 4B's: built from the official checkpoint's 15 mtp.* tensors (487 MB by range requests, not the 19 GB
  // checkpoint), byte for byte what tools/mtp_sidecar.py makes; bf16, quantized to 4-bit at load
  return {.kind = "mtp-sidecar",
          .repo = "Qwen/Qwen3.5-9B",
          .revision = "c202236235762e1c871ad0ccb60c8ee5ba337b9a",
          .sha256 = "5f7c656b3930220c704c52d6c9ad0ab82cacf8da4b66c2f2361cbc3acee25a1f",
          .size = 486582960};
}

Companion dflash9() {
  // z-lab's DFlash (v1) block drafter for Qwen3.5-9B (2.58 GB of bf16, 4-bit at load), in dflash2/ as the 4B's
  return {.kind = "dflash",
          .repo = "z-lab/Qwen3.5-9B-DFlash",
          .revision = "5fc3b3d474760f18c516db87d84c37edbfd3ede6",
          .files = {"config.json", "model.safetensors"},
          .subdir = "dflash2"};
}

Companion lilicorr_bolt() {
  // NVIDIA's LiLiCorr block drafter for Bolt (1.11B, NVFP4 / BF16), in dflash/ where --dflash auto finds it
  return {.kind = "lilicorr",
          .repo = "nvidia/NVIDIA-Nemotron-3.5-Bolt-74B-A9B-24GB-LiLiCorr",
          .revision = "abd478065678ee83a93821c4b3f512da24e4cecb",
          .files = {"config.json", "model.safetensors", "LICENSE"},
          .subdir = "dflash"};
}

Companion lilicorr_super() {
  // NVIDIA's LiLiCorr block drafter for Super-VL (NVFP4 / BF16, with its own NVFP4 copy of the LM head), in dflash/
  return {.kind = "lilicorr",
          .repo = "nvidia/NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-NVFP4-LiLiCorr",
          .revision = "292bf1efc06ba39567da7351f2ad7a522afa3959",
          .files = {"config.json", "model.safetensors"},
          .subdir = "dflash"};
}

Companion dspark_lightning() {
  // NVIDIA's DSpark block drafter for Lightning (NVFP4 MLP and Markov head, BF16 attention), in dflash/
  return {.kind = "dspark",
          .repo = "nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-NVFP4-DSpark",
          .revision = "6d127b50ecd98562cea85d0087680b7d86091fb0",
          .files = {"config.json", "model.safetensors", "LICENSE"},
          .subdir = "dflash"};
}

Companion dflash_ornith() {
  // jzinno's DFlash2 drafter for Ornith-1.5-35B-A3B (Apache-2.0; 0.98 GB of bf16, 4-bit at load): six draft layers
  // over Ornith's feature layers 1, 6, 11, ... 37, a 16-row block, a 4096-token window. Trained on projected features
  // warm-started from z-lab's Qwen3.5-35B-A3B-DFlash. Its author's serving numbers (DGX Spark, concurrency 1: 4.02
  // accepted tokens per cycle against 3.48 for the unadapted Qwen3.5 drafter) are a different backend, not Kapitsa's
  return {.kind = "dflash2",
          .repo = "jzinno/Ornith-1.5-35B-A3B-DFlash2",
          .revision = "9b4852c05fd00b672b7434b1bb105bc03c8682b0",
          .files = {"config.json", "model.safetensors", "LICENSE"},
          .subdir = "dflash2"};
}

}  // namespace

const Companion* drafter_for_shape(int hidden, int layers) {
  // what each catalog drafter's config.json says it was trained on (hidden_size, num_target_layers)
  struct Shape {
    const char* model;
    int hidden, layers;
  };
  static const Shape shapes[] = {{"qwen3.8-27b", 5120, 64}, {"qwen3.6-35b-a3b", 2048, 40}, {"qwen3.5-4b", 2560, 32},
                                 {"qwen3.5-9b", 4096, 32}, {"ornith-1.5-35b-a3b", 2048, 40}};
  for (const Shape& sh : shapes) {
    if (sh.hidden != hidden || sh.layers != layers) continue;
    const CatalogModel* m = find_model(sh.model);
    const Variant* v = m ? m->variant() : nullptr;
    if (v)
      for (const Companion& c : v->companions)
        if (c.drafter()) return &c;
  }
  return nullptr;
}

const std::vector<CatalogModel>& catalog(const ni::DeviceProfile& device) {
  static const std::vector<CatalogModel> c = {
      {.name = "qwen3.5-4b",
       .aliases = {"4b"},
       .title = "Qwen3.5-4B",
       .about = "small and quick: for 16-24 GB Macs and simple tasks",
       .brief = "small and quick, for 16-24 GB Macs",
       // 4-bit: no other precision decodes within 10% of it with MTP (6bit: KL 0.022 from bf16 against 0.113,
       // decode -28%: the quality choice)
       .default_variant = "4bit",
       .fallbacks = {},
       .variants = {
           // Nace quant (#421): the public 4-bit pack (c43ee1d) with its quantized weights rebuilt
           // as a Nace quant, every other file the same content. KL from bf16 0.048 against 0.070,
           // GSM8K (1319) 0.923 against 0.914, M5 Pro decode (T 0.6 and greedy, two legs each, Kapitsa 0.2.35,
           // both packs with the drafter and MTP head `4b` ships) 223 against 218 tok/s, inside the 3% tie band
           {.name = "4bit",
            .quant = "MLX affine 4-bit, group 64 (Nace)",
            .repo = "nace-ai/Qwen3.5-4B-MLX",
            .revision = "9f7d3278cdab59ea0d8c23c25f89987b36e8cd89",
            .companions = {mtp4(), dflash4()},
            .download_gb = 4.57},
           {.name = "6bit",
            .quant = "MLX affine 6-bit, group 64",
            .repo = "mlx-community/Qwen3.5-4B-6bit",
            .revision = "fbb1092aa9daef007603ea9273cd24c225a409f1",
            .companions = {mtp4(), dflash4()},
            .download_gb = 5.62},
           {.name = "8bit",
            .quant = "MLX affine 8-bit, group 64",
            .repo = "lmstudio-community/Qwen3.5-4B-MLX-8bit",
            .revision = "59098e5fc57e3b33fd18fd3eb6deffa42b320f25",
            .companions = {mtp4(), dflash4()},
            .download_gb = 6.67},
           {.name = "bf16",
            .quant = "bf16, unquantized",
            .repo = "mlx-community/Qwen3.5-4B-bf16",
            .revision = "491fdc7c087ba7fb48adcb1253f8e76d011db783",
            .companions = {mtp4(), dflash4()},
            .download_gb = 10.62},
       }},
      {.name = "qwen3.5-9b",
       .aliases = {"9b"},
       .title = "Qwen3.5-9B",
       .about = "the 4B's bigger sibling: the most capable model for a 16 GB Mac",
       .brief = "more capable than the 4B, for 16-24 GB Macs",
       .default_variant = "4bit",
       .fallbacks = {},
       .variants = {
           // Nace Q4: mixed 4/5-bit language weights with the packaged vision tower and tokenizer.
           {.name = "4bit",
            .quant = "MLX affine mixed 4/5-bit (Nace Q4)",
            .repo = "nace-ai/Qwen3.5-9B-MLX",
            .revision = "ff7b61b8c655186cdd50ddc4f485d3d5b93e1af4",
            .companions = {mtp9(), dflash9()},
            .download_gb = 9.30},
           // The released Nace packs (#495): no MTP head or drafter in the repos, so the 9B's companions come with
           // them, by name or by repo id. `q4` is the Q4 pack `4bit` is on a Mac with matrix units (the repo id
           // then finds `4bit`, listed first); on a Mac that keeps the older 9B pack it is how to opt into Q4.
           {.name = "q4",
            .quant = "MLX affine mixed 4/5-bit (Nace Q4)",
            .label = "Nace Q4",
            .repo = "nace-ai/Qwen3.5-9B-MLX",
            .revision = "ff7b61b8c655186cdd50ddc4f485d3d5b93e1af4",
            .companions = {mtp9(), dflash9()},
            .download_gb = 9.30},
           {.name = "q5",
            .quant = "MLX affine mixed 5/6/8-bit (Nace Q5)",
            .label = "Nace Q5",
            .repo = "nace-ai/Qwen3.5-9B-MLX-Q5",
            .revision = "bbddf39f41d3e0f682f2293351c67a9616d5941d",
            .companions = {mtp9(), dflash9()},
            .download_gb = 10.22},
       }},
      {.name = "qwen3.8-27b",
       .aliases = {"27b"},
       .title = "Qwen3.8-27B",
       .about = "dense: the strongest coder of the three, slower to write",
       .brief = "dense: the strongest coder, slower",
       // Nace quant (#495): `27b:4bit` keeps the plain pack
       .default_variant = "q4",
       .fallbacks = {},
       .variants = {
           {.name = "4bit",
            .quant = "MLX affine 4-bit, group 64",
            // the public 4-bit pack's weights (same shard hashes) with Qwen's own tokenizer files: that pack's
            // tokenizer.json lost \p{M} from the pre-tokenizer regex, so Devanagari and Thai text got other ids in
            // mlx-lm and LM Studio (#443). Kapitsa's tokenizer splits with \p{M} either way (tools/tokenizer_test.cpp), so
            // the 5-bit, 6-bit and bf16 packs stay where they are. The repo has no MTP files (mtp27() brings the head)
            .repo = "nace-ai/Qwen3.8-27B-MLX-4bit",
            .revision = "d76e1f92eb8c16a3f3058d438cd6af30bce86557",
            .companions = {mtp27(), dflash27()},
            .download_gb = 20.17},
           // Nace quant (#436), the default since #495: the 4-bit pack above with its quantized weights rebuilt
           // as a Nace quant, MTP head and runtime file in the repo (so no mtp27()), base tokenizer files. KL from bf16
           // 0.035 against 0.054, GSM8K (1319) 0.953 against 0.950; M5 Pro decode (Kapitsa 0.2.35, both packs with
           // the nace-ai drafter and the same MTP head, T 0.6 and T 0): pooled 87.9 against 84.5 tok/s, +4.0%;
           // M4 Pro 67.2 against 66.8, +0.6% (bench/results/2026-11-12-kquant-27b-0.2.35)
           {.name = "q4",
            .quant = "MLX affine 4-bit, group 64 (Nace)",
            .label = "Nace Q4",
            .repo = "nace-ai/Qwen3.8-27B-MLX",
            .revision = "8e62e9e0d989f71ce2d0ab5c4b8e0249c1e33364",
            .companions = {dflash27()},
            .download_gb = 20.17},
           // The released Nace Q5 pack (#495): its MTP head sits in optiq/, where the loader does not look, so it
           // takes mtp27() as the plain packs do.
           {.name = "q5",
            .quant = "MLX affine mixed 4/6/8-bit (Nace Q5)",
            .label = "Nace Q5",
            .repo = "nace-ai/Qwen3.8-27B-MLX-Q5",
            .revision = "9f3187857e1940bf32fe7f23b4df0fb65631a874",
            .companions = {mtp27(), dflash27()},
            .download_gb = 24.77},
           {.name = "5bit",
            .quant = "MLX affine 5-bit, group 64",
            .repo = "lmstudio-community/Qwen3.8-27B-MLX-5bit",
            .revision = "b9ad7b92aa2fd07b041f4b8b3aa459941f8abbf7",
            .companions = {mtp27(), dflash27()},
            .download_gb = 23.53},
           {.name = "6bit",
            .quant = "MLX affine 6-bit, group 64",
            .repo = "lmstudio-community/Qwen3.8-27B-MLX-6bit",
            .revision = "05f38c1f39e2f39619653616fe8e96a5d676358e",
            .companions = {mtp27(), dflash27()},
            .download_gb = 26.90},
           {.name = "8bit",
            .quant = "MLX affine 8-bit, group 64",
            // as the 4-bit pack
            .repo = "nace-ai/Qwen3.8-27B-MLX-8bit",
            .revision = "40f543676624c62cee5ada47443947e05da70331",
            .companions = {mtp27(), dflash27()},
            .download_gb = 33.62},
           {.name = "bf16",
            .quant = "bf16, unquantized",
            .repo = "mlx-community/Qwen3.8-27B-bf16",
            .revision = "6f265714824f3c38d4452baa1628aef3d9b9aae9",
            .companions = {mtp27(), dflash27()},
            .download_gb = 58.83},
       }},
      {.name = "qwen3.6-35b-a3b",
       .aliases = {"qwen3.6-35b", "35b", "35b-a3b"},
       .title = "Qwen3.6-35B-A3B",
       .about = "MoE, 3B active per token: fast replies and fast reading",
       .brief = "MoE: fast replies, fast reading",
       // 4-bit: no other precision decodes within 10% of it with DFlash2 (6bit: KL 0.024 from bf16 against 0.114,
       // decode -26%: the quality choice). Where it does not fit (16-24 GB Macs): the 2-bit experts of 16gb.
       .default_variant = "4bit",
       .fallbacks = {"16gb"},
       .variants = {
           // Nace quant (#436): a community MTP pack (Youssofal/Qwen3.6-35B-A3B-MTPLX-Optimized-Speed @ 9546051:
           // the public 4-bit with its MTP head) with its
           // quantized weights rebuilt as a Nace quant, every other file the same content, the
           // MTP head included in the repo. KL from bf16 0.059 against 0.096, GSM8K (1319) 0.952 against 0.948,
           // M5 Pro decode on 0.2.35 (T 0.6 and greedy, 2 legs each, the same drafter and MTP head on both) 235
           // against 213 tok/s (bench/results/2026-11-12-m5-pro-kquant-35b-0.2.35); text only
           {.name = "4bit",
            .quant = "MLX affine 4-bit, group 64 (Nace)",
            .repo = "nace-ai/Qwen3.6-35B-A3B-MLX",
            .revision = "37e804f90e368a4de866bc34650b9dde67a78c8e",
            .companions = {dflash35()},
            .download_gb = 22.07},
           // The released Nace Q5 pack (#495): no MTP head in the repo, so it takes mtp35() as the plain packs do.
           {.name = "q5",
            .quant = "MLX affine mixed 4/6/8-bit (Nace Q5)",
            .label = "Nace Q5",
            .repo = "nace-ai/Qwen3.6-35B-A3B-MLX-Q5",
            .revision = "50b3b1c57e2c096e007de22997ff6824224fccde",
            .companions = {mtp35(), dflash35()},
            .download_gb = 24.62},
           {.name = "5bit",
            .quant = "MLX affine 5-bit, group 64",
            .repo = "mlx-community/Qwen3.6-35B-A3B-5bit",
            .revision = "c90c1a8b7e7a6a9e39e549f0361a96eb05bbb499",
            .companions = {mtp35(), dflash35()},
            .download_gb = 26.40},
           {.name = "6bit",
            .quant = "MLX affine 6-bit, group 64",
            // byte for byte lmstudio-community/Qwen3.6-35B-A3B-MLX-6bit
            .repo = "mlx-community/Qwen3.6-35B-A3B-6bit",
            .revision = "cb7e092ef8efe540bc3672c8929c4adbe5f4f759",
            .companions = {mtp35(), dflash35()},
            .download_gb = 30.73},
           {.name = "8bit",
            .quant = "MLX affine 8-bit, group 64",
            .repo = "mlx-community/Qwen3.6-35B-A3B-8bit",
            .revision = "e06a74e6236a60c8367e1a3214e83d8b61b637b0",
            .companions = {mtp35(), dflash35()},
            .download_gb = 39.39},
           {.name = "bf16",
            .quant = "bf16, unquantized",
            .repo = "mlx-community/Qwen3.6-35B-A3B-bf16",
            .revision = "04bbe07c3ed2d93cbf832f523fea344bca1d0fcf",
            .companions = {mtp35(), dflash35()},
            .download_gb = 71.88},
           // a 16 GB Mac's: a community UD-IQ2_XXS GGUF imported (11.0 GB of weights in a 12.2 GB budget; M1 Pro 16 GB:
           // 52.6 tok/s), its routed experts read in the file's own blocks. No MTP head in the file, and a drafter
           // would not fit beside it: plain decoding. Text only (the file has no vision tower).
           {.name = "16gb",
            .quant = "IQ2_XXS / IQ2_S / IQ3_S routed experts (as stored), 6-bit attention and DeltaNet, 8-bit shared "
                     "experts, 4-bit embedding / head",
            .label = "2-bit experts (UD-IQ2_XXS GGUF)",
            .repo = "unsloth/Qwen3.6-35B-A3B-GGUF",
            .revision = "a483e9e6cbd595906af30beda3187c2663a1118c",
            .gguf = {.path = "Qwen3.6-35B-A3B-UD-IQ2_XXS.gguf",
                     .sha256 = "2e8f5f705355c56311432d0a8a5d14a696dbb7e4b197d05c75ba805fc1857bef",
                     .size = 10756586464},
            .companions = {},
            .download_gb = 10.76},
       }},
      // not in by_preference (src/server/main.cpp): never picked without --model
      {.name = "qwen4-35b-a3b",
       .aliases = {"qwen4", "qwen4-35b"},
       .title = "Qwen4-35B-A3B",
       .about = "Qwen 4 MoE, 3B active per token: hyper-connections, sparse attention, an n-gram table read from the SSD",
       .brief = "Qwen 4 MoE: 3B active, image input",
       .default_variant = "4bit",
       .fallbacks = {},
       .variants = {
           // Nace AI's quantization of Qwen/Qwen4-35B-A3B @ c06f0c19 (tools/convert_qwen4_exp.py, recipe
           // "8,experts=4:64"): the MTP head in mtp.safetensors, the n-gram table in ple.safetensors (mapped, outside
           // GPU memory), the vision tower in the shards
           {.name = "4bit",
            .quant = "MLX affine 4-bit experts, 8-bit attention / DeltaNet / hyper-connections / embedding / head, "
                     "4-bit n-gram table",
            .repo = "nace-ai/Qwen4-35B-A3B-MLX-4bit",
            .revision = "cfe6918330af8f80d23b56821e02394efa4f71f4",
            .companions = {},
            .download_gb = 35.35},
       }},
      // a 128 GB Mac's model, not in by_preference (src/server/main.cpp): never picked without --model
      {.name = "qwen3.8-flash-next",
       .aliases = {"flash-next", "flash"},
       .title = "Qwen3.8-Flash-Next 180B-A7B",
       .about = "Qwen's 180B MoE, 7B active: hyper-connections, sparse attention, a 32 GB n-gram table read from the SSD",
       .brief = "Qwen 180B MoE: for 128 GB Macs (64 GB: 2-bit EXL3 experts)",
       .default_variant = "4bit",
       .fallbacks = {"64gb"},
       .variants = {
           // Nace AI's quantization of Qwen/Qwen3.8-Flash-Next @ de4b8e4d (bf16; tools/convert_qwen4_exp.py): the MTP
           // head in mtp.safetensors, the n-gram table in ple.safetensors (mapped, outside GPU memory), vision bf16
           {.name = "4bit",
            .quant = "MLX affine 4-bit experts / DeltaNet / head, 6-bit attention / hyper-connections, 8-bit router / "
                     "indexer / embedding, 4-bit n-gram table",
            .repo = "nace-ai/Qwen3.8-Flash-Next-MLX-4bit",
            .revision = "5d423f9f563c1f1b7ca7945b268e65c0b92b0eae",
            .companions = {},
            .download_gb = 105.86},
           {.name = "q4",
            .quant = "MLX affine Nace 4-bit mix",
            .label = "4-bit Nace",
            .repo = "nace-ai/Qwen3.8-Flash-Next-MLX",
            .revision = "8fda104737236c4bbe1d6fb2784fb499ffd0a4cd",
            .companions = {},
            .download_gb = 105.86},
           // a community pack (beamster/Qwen3.8-Flash-Next-Sushi-2bpw): routed experts and the MTP head's in EXL3 at 2
           // bits a weight (MCG codebook, window 15; src/model/moe_exl3.h), everything else 8-bit affine, the n-gram
           // table 4-bit in ngram_table.bin (mapped, outside GPU memory); 36.7 GB of weights, for 64 GB Macs
           {.name = "64gb",
            .quant = "EXL3 2-bit routed experts (MCG trellis), 8-bit affine attention / DeltaNet / shared "
                     "experts / embedding / head, 4-bit n-gram table",
            .label = "2-bit experts (EXL3)",
            .repo = "beamster/Qwen3.8-Flash-Next-Sushi-2bpw",
            .revision = "cb6c85e4f013ffe994909ac913c64916468292ce",
            .companions = {},
            .download_gb = 69.58},
       }},
      {.name = "nemotron-labs-dory1.0-4b",
       .aliases = {"dory", "dory-4b", "dory1.0-4b"},
       .title = "Nemotron Dory1.0 4B",
       .about = "NVIDIA's looped 4B: a shared block run 1-4 times per token (--loops; 2 by default), small and fast",
       .brief = "NVIDIA looped 4B: small and fast",
       // NVIDIA's checkpoints as they are: NVFP4 (its native pre-training format; W4A16 with BF16 embedding and LM
       // head) and BF16. No drafter: plain decoding.
       .default_variant = "nvfp4",
       .fallbacks = {},
       .variants = {
           {.name = "nvfp4",
            .quant = "NVFP4 linears (ModelOpt W4A16), BF16 embedding / head",
            .label = "NVFP4 (NVIDIA)",
            .repo = "nvidia/NVIDIA-Nemotron-Labs-Dory1.0-4B-NVFP4",
            .revision = "41f02335e1a1ad3289b8b32485e2265cbe97cfdf",
            .companions = {},
            .download_gb = 3.22},
           {.name = "bf16",
            .quant = "bf16, unquantized",
            .repo = "nvidia/NVIDIA-Nemotron-Labs-Dory1.0-4B-BF16",
            .revision = "b366b87f762ea334ba3eb55912031baba1515810",
            .companions = {},
            .download_gb = 7.97},
       }},
      {.name = "nemotron-3-nano-4b",
       .aliases = {"nano-4b", "nemotron-nano-4b"},
       .title = "Nemotron 3 Nano 4B",
       .about = "NVIDIA's small hybrid Mamba-2 model, text only: prompt lookup drafts from the conversation",
       .brief = "NVIDIA hybrid 4B, text only",
       // NVIDIA's checkpoints as they are: ModelOpt FP8 (W8A16; NVIDIA keeps 39 of its projections and the LM head in
       // BF16, the head loading as 8-bit rows) by default, as it decodes 35 against 24 tok/s for BF16 on an M1 Pro
       // 16 GB in 3 GB less memory, and BF16. No drafter: prompt lookup.
       .default_variant = "fp8",
       .fallbacks = {},
       .variants = {
           {.name = "fp8",
            .quant = "FP8 E4M3 linears (ModelOpt W8A16), some projections and the LM head BF16",
            .label = "FP8 (NVIDIA)",
            .repo = "nvidia/NVIDIA-Nemotron-3-Nano-4B-FP8",
            .revision = "3fe6dab75665a93884214ad4b1b95cf02717d081",
            .companions = {},
            .download_gb = 5.29},
           {.name = "bf16",
            .quant = "bf16, unquantized",
            .repo = "nvidia/NVIDIA-Nemotron-3-Nano-4B-BF16",
            .revision = "dfaf35de3e30f1867dd8dbc38a7fc9fb52d3914f",
            .companions = {},
            .download_gb = 7.97},
       }},
      {.name = "nemotron-nano-9b-v2",
       .aliases = {"nano-9b", "nemotron-nano-9b"},
       .title = "Nemotron Nano 9B v2",
       .about = "NVIDIA's hybrid Mamba-2 9B in NVFP4, text only: reasoning switched with /think or enable_thinking",
       .brief = "NVIDIA hybrid 9B (NVFP4), text only",
       // NVIDIA's NVFP4 checkpoint (ModelOpt W4A16, BF16 embedding / head; the head loads as 8-bit rows). No
       // drafter: prompt lookup with --spec.
       .default_variant = "nvfp4",
       .fallbacks = {},
       .variants = {
           {.name = "nvfp4",
            .quant = "NVFP4 linears (ModelOpt W4A16), BF16 embedding / head",
            .label = "NVFP4 (NVIDIA)",
            .repo = "nvidia/NVIDIA-Nemotron-Nano-9B-v2-NVFP4",
            .revision = "8556c9164ddb43fe1f4f4ad730593b3c5e3f7328",
            .companions = {},
            .download_gb = 7.85},
       }},
      {.name = "nemotron-3.5-lightning",
       .aliases = {"nemotron-lightning", "lightning"},
       .title = "Nemotron 3.5 Lightning 30B-A3B",
       .about = "NVIDIA's hybrid Mamba-2 MoE, 3B active, NVFP4 experts: fast replies on 32 GB Macs and up",
       // one variant: NVIDIA's NVFP4 checkpoint, its safetensors as they are (its MTP head is not used)
       .default_variant = "nvfp4",
       .fallbacks = {},
       .variants = {
           {.name = "nvfp4",
            .quant = "NVFP4 experts / shared expert / head, FP8 Mamba, BF16 attention / embedding, F32 router",
            .repo = "nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-NVFP4",
            .revision = "bee7596271d1495f6992ae224aefde4410e816b8",
            .companions = {dspark_lightning()},
            .download_gb = 22.93},
       }},
      {.name = "nemotron-3.5-bolt",
       .aliases = {"nemotron-bolt", "bolt"},
       .title = "Nemotron 3.5 Bolt 74B-A9B",
       .about = "NVIDIA's hybrid Mamba-2 MoE, 9B active, 2-bit experts: an agentic model in 24 GB",
       .brief = "NVIDIA hybrid MoE: agentic, 24 GB",
       // one variant: NVIDIA's own 24 GB checkpoint (quantization-aware distilled), its safetensors as they are
       .default_variant = "24gb",
       .fallbacks = {},
       .variants = {
           {.name = "24gb",
            .quant = "IQ2_XXS experts, NVFP4 Mamba, Q8_0 attention / latent / head, BF16 embedding",
            .label = "NVIDIA 24 GB (2-bit experts, NVFP4, 8-bit)",
            .repo = "nvidia/NVIDIA-Nemotron-3.5-Bolt-74B-A9B-24GB",
            .revision = "c6cc2e8ffa353403213d6b9b18aaf8eb684d705a",
            .companions = {lilicorr_bolt()},
            .download_gb = 25.08},
       }},
      {.name = "nemotron-3.5-super-vl",
       .aliases = {"nemotron-super", "super-vl", "super"},
       .title = "Nemotron 3.5 Super-VL 120B-A12B",
       .about = "NVIDIA's hybrid Mamba-2 MoE, 12B active, NVFP4 experts (96 GB+ Macs, 128 GB for full context)",
       // one variant: NVIDIA's NVFP4 checkpoint, its safetensors as they are
       .default_variant = "nvfp4",
       .fallbacks = {},
       .variants = {
           {.name = "nvfp4",
            .quant = "NVFP4 experts and shared expert, FP8 Mamba / attention / head, BF16 latent / embedding",
            .repo = "nvidia/NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-NVFP4",
            .revision = "59b8721646c38111a242da18218859fb2b454322",
            .companions = {lilicorr_super()},
            .download_gb = 76.38},
       }},
      {.name = "flint",
       .aliases = {"recursive-flint", "flint-40b"},
       .title = "Recursive Flint 40B-A2.5B",
       .about = "Recursive's MoE for coding agents, 2.5B active per token: reasoning and tool calls, prompt lookup drafts",
       .brief = "Recursive coding-agent MoE, 2.5B active",
       // Recursive's MLX export as it is (the weights its own engine, rec, runs): affine 4-bit group-64 projections and
       // experts, 8-bit embedding, bf16 router. No drafter: prompt lookup. Where it does not fit (16-24 GB Macs): the
       // 2-bit experts of 16gb.
       .default_variant = "4bit",
       .fallbacks = {"16gb"},
       .variants = {
           {.name = "4bit",
            .quant = "MLX affine 4-bit, group 64 (8-bit embedding, bf16 router)",
            .label = "4-bit (Recursive)",
            .repo = "RecursiveSI/flint-int4",
            .revision = "3b93f9053b530488405ae9fca51d4900d6ce21f0",
            .companions = {},
            .download_gb = 22.58},
           // a 16 GB Mac's: a community UD-IQ2_XXS GGUF imported (11.73 GB of weights: one slot, 448-row prefill chunks and
           // an 8K default context in a 16 GB Mac's 12.2 GB budget), its routed experts read in the file's own blocks
           {.name = "16gb",
            .quant = "IQ1_S / IQ2_XXS / IQ2_S / IQ3_XXS routed experts (as stored), 4-bit group 64 attention and shared "
                     "expert, 3-bit embedding, 6-bit head, bf16 router",
            .label = "2-bit experts (UD-IQ2_XXS GGUF)",
            .repo = "unsloth/flint-GGUF",
            .revision = "20468edfc38ab43d6914cc88b08cbecb05d0fc62",
            .gguf = {.path = "flint-UD-IQ2_XXS.gguf",
                     .sha256 = "c1fa4a6d5ec67fbeff460c68829984e4aa3eea95dc9d2067691f19e5406deeee",
                     .size = 11855541696},
            .companions = {},
            .download_gb = 11.86},
       }},
      // Ornith's 35B-A3B (ornith-ai; a Qwen3.5 MoE continued-pretrained, 256K context, reasoning by default):
      // Ornith's own MLX 4-bit pack as it is, and jzinno's DFlash2 drafter for it (Apache-2.0, 0.98 GB of weights)
      {.name = "ornith-1.5-35b-a3b",
       .aliases = {"ornith", "ornith-35b"},
       .title = "Ornith-1.5-35B-A3B",
       .about = "Ornith's 35B MoE, 3B active: coding and agent work, reasons by default, DFlash2 drafts",
       .brief = "Ornith MoE, 3B active, DFlash2 drafts",
       // no MTP head in the pack (Ornith's NEXTN head is inherited from Qwen3.5 and untrained in its continued
       // pretraining): the DFlash2 drafter is what drafts. No fallback either: no smaller precision of it is
       // published. download_gb is the pack and its drafter, decimal: 19.531 GB of pack (18.19 GiB) +
       // 1052526157 B of drafter = 20583460681 B, the sum a `pull` writes
       .default_variant = "4bit",
       .fallbacks = {},
       .variants = {
           {.name = "4bit",
            .quant = "MLX affine 4-bit, group 64 (8-bit router and shared-expert gate)",
            .repo = "ornith-ai/Ornith-1.5-35B-A3B-MLX-4bit",
            .revision = "19504d912fa8fc7622bf6b1de3db5d5d890b1f02",
            .companions = {dflash_ornith()},
            .download_gb = 20.58},
       }},
      {.name = "clover-35b-a3b",
       .aliases = {"clover", "clover-35b"},
       .title = "Clover-35B-A3B-Preview",
       .about = "DiffuSpace's block-diffusion MoE tuned from Qwen3.6-35B-A3B, 3B active: decodes with the 35B's drafter",
       .brief = "DiffuSpace block-diffusion MoE, 3B active",
       .default_variant = "4bit",
       .fallbacks = {},
       .variants = {
           // Nace AI's conversion of Diffuspace/Clover-35B-A3B-Preview @ 4b0402b (bf16; tools/convert_clover.py): the
           // 35B's 4-bit recipe, its DeltaNet's own tensors bf16. The 35B's DFlash2 drafter drafts Clover's causal
           // pathway (NI_CLOVER_DECODE=auto).
           {.name = "4bit",
            .quant = "MLX affine 4-bit, group 64 (8-bit router and shared-expert gate)",
            .repo = "kapitsaprime/Clover-35B-A3B-Preview-MLX-4bit",
            .revision = "5eb76824edaad168c420621feb9c6cb6648e47bf",
            .companions = {dflash35()},
            .download_gb = 20.58},
       }},
      // Tencent's Hy4-flash (hy_v4_flash, text only): Hy4Flash runs the pack as it is. The trunk stays in memory; the
      // 512 routed experts per layer stay in memory where the budget holds them (every one on a 128 GB Mac, #1360)
      // and stream from the SSD otherwise (a 48 GB M5 Pro: ~3.5 tok/s); the four Engram tables are read from their
      // mapped files on the CPU. No drafter (its DFly2 head is not wired). download_gb: every file of the revision but
      // .gitattributes, 133,832,178,022 B (the DFly2 and vision files ride along unread). Pinned at 93a1b782, whose
      // weights, config, tokenizer and template are 696b3d0f's, the revision the M5 Max numbers ran on (only the model
      // card and its images changed).
      {.name = "hy4-flash",
       .aliases = {"hy4", "hy4flash"},
       .title = "Hy4-flash",
       .about = "Tencent's 512-expert MoE with Engram memories, text only: every expert in memory on 128 GB, streamed "
                "from the SSD on smaller Macs",
       .brief = "Tencent MoE, 512 experts, Engram",
       .default_variant = "4bit",
       .fallbacks = {},
       .variants = {
           {.name = "4bit",
            .quant = "MLX affine: 8-bit trunk, 4-bit group-64 experts, 4-bit group-32 Engram tables",
            .repo = "nace-ai/Hy4-flash-MLX-4bit",
            .revision = "93a1b782fc871e8f2633f9c61bcc124f11d097c6",
            .companions = {},
            .download_gb = 133.83},
       }},
      // Thinking Machines Lab's Inkling-2-Mini (inkling2_loop, 26.4B MoE / 3.4B active / 5.4B looped, 1M context,
      // text only while vision stays uncoded): the official NVFP4 (L0-19) / MXFP8 (L20-23) / BF16-dense checkpoint as
      // it is, with no companion drafter wired (mtp.safetensors rides along in the repo). download_gb: every file of
      // the revision except .gitattributes, 20,191,641,763 B (20.19 GB).
      {.name = "inkling-2-mini",
       .aliases = {"inkling2", "ink2"},
       .title = "Inkling-2-Mini",
       .about = "Thinking Machines Lab's 26.4B-A3.4B looped MoE (NVFP4/MXFP8, 1M context, text only)",
       .brief = "Thinking Machines looped MoE, 26.4B-A3.4B",
       .default_variant = "nvfp4",
       .fallbacks = {},
       .variants = {
           {.name = "nvfp4",
            .quant = "NVFP4 (L0-19) + MXFP8 (L20-23) + BF16 dense (official)",
            .repo = "thinkingmachines/Inkling-2-Mini",
            .revision = "b85c3cfa615fc413cc9af3379f491b963f3b586a",
            .companions = {},
            .download_gb = 20.19},
       }},
  };
  static const std::vector<CatalogModel> legacy = [] {
    auto models = c;
    for (auto& model : models) {
      if (model.name != "qwen3.5-9b") continue;
      auto& v = model.variants.front();
      v.quant = "MLX affine 4-bit, group 64 (Nace)";
      v.repo = "nace-ai/Qwen3.5-9B-MLX-4bit";
      v.revision = "867adaa1c6d84d1fd9b4f37f43836019c877ba59";
      v.download_gb = 9.05;
    }
    return models;
  }();
  return ni::default_on(ni::Knob::kQwen9bQ4, device, {}) ? c : legacy;
}

const std::vector<CatalogModel>& catalog() { return catalog(ni::catalog_device()); }

// The pinned packs in the combined repos (12 Nov 2026: every folder's safetensors have the LFS sha256 of the pinned
// standalone revision's). The Q4 standalone repos were renamed into the combined ones (#500), so the catalog pins those
// Q4 packs at the combined repo's root, at the revision the standalone repo had; the Q5 packs still have their own
// repos. Flash-Next's row is the combined repo's root at the revision `q4` pins; its Q4/ folder is a later
// checkpoint that no catalog entry names. These repos were renamed on 13 Nov 2026 (#530); the Hub redirects the old
// ids, so the rows marked "redirected old id" keep them accepted, pointing at the new ids.
const std::vector<CombinedPack>& combined_packs() {
  static const std::vector<CombinedPack> packs = {
      {"nace-ai/Qwen3.5-4B-MLX", "Q4", "84168d4d60c807a3c8372ee60f9d2034d5166964", "nace-ai/Qwen3.5-4B-MLX"},
      {"nace-ai/Qwen3.5-9B-MLX", "Q4", "02b8c7669c8dee02a5efa475a478bcca966a24d1", "nace-ai/Qwen3.5-9B-MLX"},
      {"nace-ai/Qwen3.5-9B-MLX", "Q5", "02b8c7669c8dee02a5efa475a478bcca966a24d1", "nace-ai/Qwen3.5-9B-MLX-Q5"},
      {"nace-ai/Qwen3.8-27B-MLX", "Q4", "105530e56743ac3515a34b274b3865965dc83bc6", "nace-ai/Qwen3.8-27B-MLX"},
      {"nace-ai/Qwen3.8-27B-MLX", "Q5", "105530e56743ac3515a34b274b3865965dc83bc6", "nace-ai/Qwen3.8-27B-MLX-Q5"},
      {"nace-ai/Qwen3.6-35B-A3B-MLX", "Q4", "f82ecb7f83f578e2d599e36e27177cc97d02c1f1", "nace-ai/Qwen3.6-35B-A3B-MLX"},
      {"nace-ai/Qwen3.6-35B-A3B-MLX", "Q5", "f82ecb7f83f578e2d599e36e27177cc97d02c1f1", "nace-ai/Qwen3.6-35B-A3B-MLX-Q5"},
      {"nace-ai/Qwen3.8-Flash-Next-MLX", "", "8fda104737236c4bbe1d6fb2784fb499ffd0a4cd", "nace-ai/Qwen3.8-Flash-Next-MLX"},
      {"nace-ai/Qwen3.5-4B-MLX-KQuant", "Q4", "84168d4d60c807a3c8372ee60f9d2034d5166964", "nace-ai/Qwen3.5-4B-MLX"},  // redirected old id
      {"nace-ai/Qwen3.5-9B-MLX-KQuant", "Q4", "02b8c7669c8dee02a5efa475a478bcca966a24d1", "nace-ai/Qwen3.5-9B-MLX"},  // redirected old id
      {"nace-ai/Qwen3.5-9B-MLX-KQuant", "Q5", "02b8c7669c8dee02a5efa475a478bcca966a24d1", "nace-ai/Qwen3.5-9B-MLX-Q5"},  // redirected old id
      {"nace-ai/Qwen3.8-27B-MLX-KQuant", "Q4", "105530e56743ac3515a34b274b3865965dc83bc6", "nace-ai/Qwen3.8-27B-MLX"},  // redirected old id
      {"nace-ai/Qwen3.8-27B-MLX-KQuant", "Q5", "105530e56743ac3515a34b274b3865965dc83bc6", "nace-ai/Qwen3.8-27B-MLX-Q5"},  // redirected old id
      {"nace-ai/Qwen3.6-35B-A3B-MLX-KQuant", "Q4", "f82ecb7f83f578e2d599e36e27177cc97d02c1f1", "nace-ai/Qwen3.6-35B-A3B-MLX"},  // redirected old id
      {"nace-ai/Qwen3.6-35B-A3B-MLX-KQuant", "Q5", "f82ecb7f83f578e2d599e36e27177cc97d02c1f1", "nace-ai/Qwen3.6-35B-A3B-MLX-Q5"},  // redirected old id
      {"nace-ai/Qwen3.8-Flash-Next-MLX-KQuant", "", "8fda104737236c4bbe1d6fb2784fb499ffd0a4cd", "nace-ai/Qwen3.8-Flash-Next-MLX"},  // redirected old id
      {"nace-ai/Qwen3.5-4B-MLX-Q4-KQuant", "", "9f7d3278cdab59ea0d8c23c25f89987b36e8cd89", "nace-ai/Qwen3.5-4B-MLX"},  // redirected old id
      {"nace-ai/Qwen3.5-9B-MLX-Q4-KQuant", "", "ff7b61b8c655186cdd50ddc4f485d3d5b93e1af4", "nace-ai/Qwen3.5-9B-MLX"},  // redirected old id
      {"nace-ai/Qwen3.8-27B-MLX-Q4-KQuant", "", "8e62e9e0d989f71ce2d0ab5c4b8e0249c1e33364", "nace-ai/Qwen3.8-27B-MLX"},  // redirected old id
      {"nace-ai/Qwen3.6-35B-A3B-MLX-Q4-KQuant", "", "37e804f90e368a4de866bc34650b9dde67a78c8e", "nace-ai/Qwen3.6-35B-A3B-MLX"},  // redirected old id
      {"nace-ai/Qwen3.8-Flash-Next-MLX-Q4-KQuant", "", "8fda104737236c4bbe1d6fb2784fb499ffd0a4cd", "nace-ai/Qwen3.8-Flash-Next-MLX"},  // redirected old id
      {"nace-ai/Qwen3.5-9B-MLX-Q5-KQuant", "", "bbddf39f41d3e0f682f2293351c67a9616d5941d", "nace-ai/Qwen3.5-9B-MLX-Q5"},  // redirected old id
      {"nace-ai/Qwen3.8-27B-MLX-Q5-KQuant", "", "9f3187857e1940bf32fe7f23b4df0fb65631a874", "nace-ai/Qwen3.8-27B-MLX-Q5"},  // redirected old id
      {"nace-ai/Qwen3.6-35B-A3B-MLX-Q5-KQuant", "", "50b3b1c57e2c096e007de22997ff6824224fccde", "nace-ai/Qwen3.6-35B-A3B-MLX-Q5"},  // redirected old id
  };
  return packs;
}

}  // namespace ni::hub
