// Qwen 4-family config.json files (a qwen4* model_type) against what Kapitsa's Qwen3.8-Flash-Next path runs
// (model/qwen4_exp.h: model_type qwen4_exp, Qwen's preview of the Qwen 4 architecture). Read from the config alone,
// without the weights or the GPU, so the Hub check refuses before a download what the loader would refuse after it,
// and a Qwen 4 release that changes a setting this path reads, or adds one it does not, says which.
#pragma once
#include <nlohmann/json.hpp>

#include <string>
#include <vector>

namespace ni {

// Which of Kapitsa's two Qwen architectures a config.json is, by its model_type or its text_config's (the table in
// qwen4_config.cpp): the Qwen3.5 layout (Gated DeltaNet + full attention, model/qwen35.h) or Qwen3.8-Flash-Next's
// (model/qwen4_exp.h). none: neither.
enum class QwenLayout { none, qwen35, qwen4exp };
QwenLayout qwen_layout(const nlohmann::json& config);

// config.json's model_type, or its text_config's, starts with qwen4 (qwen4_exp among them), and its layout is not the
// Qwen3.5 one (a qwen4* name in the table with that layout runs as the Qwen3.5 family)
bool qwen4_family(const nlohmann::json& config);

int qwen4_ple_layer(const nlohmann::json& config);  // zero-based, or -1 when disabled
inline constexpr char kPleGguf[] = "ple.gguf";
inline constexpr char kPleShards[] = "ple.safetensors";
inline constexpr char kPleMerged[] = "ngram_table.bin";
inline constexpr const char* kPleTableOrder[] = {kPleGguf, kPleShards, kPleMerged};

// What in a Qwen 4-family config the qwen4_exp path does not run, one line each; empty: it runs. A model_type not
// mapped to QwenLayout::qwen4exp in qwen4_config.cpp (e.g. outside qwen4_exp / qwen4_moe) is such a line, so a new
// Qwen 4 architecture runs only once its differences have been read.
std::vector<std::string> qwen4_unsupported(const nlohmann::json& config);

// What in a Qwen 4-family config the qwen4_exp path does not apply, one line each: RoPE scaling (YaRN; the EXL3
// Flash-Next pack asks for it, and runs, as every Flash-Next folder does, with RoPE unscaled) and the text_config
// settings it does not know (not Flash-Next's, Transformers' Qwen4ExpTextConfig's or a converter's: a new part of the
// architecture, or nothing). A qwen4_exp model loads with them and says so.
std::vector<std::string> qwen4_unapplied(const nlohmann::json& config);

// The refusal of a Qwen 4-family model whose qwen4_unsupported is not empty, for the engine and the Hub check: what
// it is (`what`: a folder or a repo), each line, then its qwen4_unapplied. "" when it runs.
std::string qwen4_refusal(const nlohmann::json& config, const std::string& what);

}  // namespace ni
