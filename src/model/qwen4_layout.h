// Where a Qwen 4 folder (the qwen4_exp path, model/qwen4_exp.h) keeps what the trunk load does not read as plain
// weights: the n-gram table's row shards and the MTP head. Kapitsa's converter writes them to files of their own
// (ple.safetensors, mtp.safetensors); community mixed-precision packs keep both in the model's own safetensors shards.
// Headers only, no GPU: checked by tools/qwen4_layout_test.cpp.
#pragma once
#include "model/ngram.h"

#include <functional>
#include <string>
#include <vector>

namespace ni {

// The tensors the trunk load reads into GPU memory, before a split's share: not the vision tower, not the n-gram
// table (mapped and read on the CPU), not the MTP head when it is left out (no_mtp).
bool qwen4_reads_tensor(const std::string& name, bool no_mtp);
// The files it reads them from: every safetensors shard but ple.safetensors, and mtp.safetensors unless the head is
// left out.
bool qwen4_reads_file(const std::string& file, bool no_mtp);

// The n-gram table's row shards <tp>ngram_embedding.shards.<k> (.weight codes, .scales, .biases; k from 0 until one is
// missing) as NgramTable parts: from ple.safetensors when the folder has it, else from the folder's own safetensors
// shards, where a shard's codes and its scales or biases may be in different files. Empty when neither holds shard 0.
std::vector<NgramTable::Part> qwen4_table_parts(const std::string& dir, const std::string& tp);

// The MTP head among the tensors a load read (has): its prefix, language_model.mtp. (the EXL3 packs) or mtp. (from
// mtp.safetensors or from the model's own shards). "" with the reason in why when there is no head, or its experts
// are not stacked as the trunk's (switch_mlp).
std::string qwen4_mtp_prefix(const std::function<bool(const std::string&)>& has, std::string& why);

}  // namespace ni
