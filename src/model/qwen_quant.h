#pragma once
#include <nlohmann/json.hpp>

#include <string>

namespace ni {

// Resolve a module the same way when planning from the headers and loading a QLinear. A canonical
// override can refine the full language_model.* entry, which in turn inherits the pack's defaults.
inline void qwen_quant_of(const nlohmann::json& q, const std::string& full, const std::string& name, int& bits,
                          int& gs, std::string& mode) {
  bits = q.value("bits", 4);
  gs = q.value("group_size", 64);
  mode = q.value("mode", std::string("affine"));
  for (const auto& key : {full, name}) {
    const auto it = q.find(key);
    if (it == q.end() || !it->is_object()) continue;
    bits = it->value("bits", bits);
    gs = it->value("group_size", gs);
    mode = it->value("mode", mode);
  }
}

}  // namespace ni
