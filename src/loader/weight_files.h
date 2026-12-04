// Which entries of a model folder are safetensors weight files, by name.
#pragma once

#include <string_view>

namespace ni {

// A `.safetensors` file, by its name (not its path). Not macOS's AppleDouble `._<name>` files: on exFAT, FAT and
// network shares macOS keeps a 4 KB `._model.safetensors` next to each file for its extended attributes, with no
// safetensors header, and a folder scan that took it stopped the load ("is incomplete or not a safetensors file").
inline bool is_safetensors_name(std::string_view name) {
  constexpr std::string_view ext = ".safetensors";
  return name.size() > ext.size() && name.substr(name.size() - ext.size()) == ext && name.substr(0, 2) != "._";
}

}  // namespace ni
