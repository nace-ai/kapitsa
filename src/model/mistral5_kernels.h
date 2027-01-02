#pragma once
#include "metal/gpu.h"

namespace ni {
extern const char* const kMistral5KernelSource;

inline void compile_mistral5_kernels() {
  Gpu::get().compile_extra("Mistral 5 Nano", kMistral5KernelSource);
}
}  // namespace ni
