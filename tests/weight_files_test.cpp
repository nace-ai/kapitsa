// Which folder entries count as safetensors weight files (src/loader/weight_files.h). CPU only.
//
// On an exFAT drive macOS writes an AppleDouble `._<name>` file next to every file; a model folder copied or
// downloaded there held `._model-language-model-00001-of-00002.safetensors` (4096 bytes), which the weight store took
// for a shard and stopped on.
#include "loader/weight_files.h"

#include <cstdio>
#include <cstdlib>

#define CHECK(condition) do { if (!(condition)) { \
  std::fprintf(stderr, "CHECK failed at %s:%d: %s\n", __FILE__, __LINE__, #condition); std::abort(); \
} } while (false)

using ni::is_safetensors_name;

int main() {
  CHECK(is_safetensors_name("model.safetensors"));
  CHECK(is_safetensors_name("model-language-model-00001-of-00002.safetensors"));
  CHECK(is_safetensors_name("mtp.safetensors"));
  CHECK(is_safetensors_name("a.safetensors"));

  // macOS's AppleDouble sidecars
  CHECK(!is_safetensors_name("._model.safetensors"));
  CHECK(!is_safetensors_name("._model-language-model-00001-of-00002.safetensors"));

  // other names
  CHECK(!is_safetensors_name(".safetensors"));
  CHECK(!is_safetensors_name("model.safetensors.index.json"));
  CHECK(!is_safetensors_name("model.gguf"));
  CHECK(!is_safetensors_name(""));
  CHECK(!is_safetensors_name("._"));

  // a hidden file that is not an AppleDouble sidecar is still a weight file
  CHECK(is_safetensors_name(".model.safetensors"));

  std::puts("weight_files_test: ok");
  return 0;
}
