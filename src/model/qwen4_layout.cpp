#include "model/qwen4_layout.h"

#include "loader/safetensors.h"
#include "loader/weight_files.h"
#include "model/qwen4_config.h"

#include <fstream>

namespace ni {

bool qwen4_reads_tensor(const std::string& n, bool no_mtp) {
  return n.find("vision_tower") == std::string::npos && n.find("visual.") == std::string::npos &&
         n.find(".ngram_embedding.") == std::string::npos && !(no_mtp && is_qwen4_mtp_tensor(n));
}

bool qwen4_reads_file(const std::string& f, bool no_mtp) {
  return is_qwen4_trunk_shard(f) || (!no_mtp && f == "mtp.safetensors");
}

std::vector<NgramTable::Part> qwen4_table_parts(const std::string& dir, const std::string& tp) {
  std::vector<NgramTable::Part> parts;
  const std::string shard = tp + "ngram_embedding.shards.";
  if (const std::string ple = dir + "/" + kPleShards; std::ifstream(ple)) {
    // the shard count from the header: the parts are listed until one is missing
    for (int k = 0;; ++k) {
      const std::string n = shard + std::to_string(k);
      NgramTable::Part pt{ple, n + ".weight", n + ".scales", n + ".biases"};
      if (!NgramTable::has_tensor(ple, pt.w)) break;
      parts.push_back(pt);
    }
    return parts;
  }
  // the model's own shards (the headers, the table's tensors only)
  const SafetensorsIndex idx(
      dir, [&](const std::string& n) { return n.rfind(shard, 0) != 0; }, is_qwen4_trunk_shard);
  for (int k = 0;; ++k) {
    const std::string n = shard + std::to_string(k);
    const SafetensorsIndex::Entry* w = idx.find(n + ".weight");
    if (!w) break;
    NgramTable::Part pt{idx.path(*w), n + ".weight", n + ".scales", n + ".biases"};
    if (const SafetensorsIndex::Entry* s = idx.find(pt.s); s && idx.path(*s) != pt.file) pt.s_file = idx.path(*s);
    if (const SafetensorsIndex::Entry* b = idx.find(pt.b); b && idx.path(*b) != pt.file) pt.b_file = idx.path(*b);
    parts.push_back(pt);
  }
  return parts;
}

std::string qwen4_mtp_prefix(const std::function<bool(const std::string&)>& has, std::string& why) {
  for (const std::string mp : {"language_model.mtp.", "mtp."}) {
    if (!has(mp + "fc_embedding.weight")) continue;
    const std::string e = mp + "layers.0.mlp.switch_mlp.gate_proj.";
    if (has(e + "weight") || has(e + "trellis")) return mp;
    why = "its experts are not stacked as the trunk's (no " + e + "weight)";
    return "";
  }
  why = "no MTP head: no mtp.safetensors, and no mtp.* in the model's shards";
  return "";
}

}  // namespace ni
