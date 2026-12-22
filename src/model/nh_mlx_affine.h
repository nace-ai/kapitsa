#pragma once

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <span>

namespace ni {

struct NhMlxAffineShape {
  uint32_t experts = 1, rows = 0, columns = 0;
  uint8_t bits = 0;
};

// MLX packs each row's unsigned codes as a little-endian bit stream. Scale and bias have one BF16
// value per 64 codes. Accept a matrix or a stacked [experts, rows, words] expert matrix.
inline bool nh_mlx_affine_shape(std::span<const int64_t> weight, std::span<const int64_t> scale,
                                std::span<const int64_t> bias, NhMlxAffineShape& out) {
  if ((weight.size() != 2 && weight.size() != 3) || scale.size() != weight.size() || bias.size() != weight.size())
    return false;
  const size_t leading = weight.size() - 2;
  for (size_t i = 0; i < leading; ++i)
    if (weight[i] <= 0 || scale[i] != weight[i] || bias[i] != weight[i]) return false;
  const int64_t rows = weight[weight.size() - 2], words = weight.back(), groups = scale.back();
  if (rows <= 0 || words <= 0 || groups <= 0 || bias.back() != groups || rows > UINT32_MAX || groups > UINT32_MAX / 4)
    return false;
  if (groups > INT64_MAX / 64 || words > INT64_MAX / 32) return false;
  const int64_t columns = groups * 64;
  const int64_t bits = words * 32 / columns;
  if ((words * 32) % columns || (bits != 4 && bits != 6 && bits != 8) || words * 32 != columns * bits) return false;
  out.experts = weight.size() == 3 ? uint32_t(weight[0]) : 1;
  out.rows = uint32_t(rows);
  out.columns = uint32_t(columns);
  out.bits = uint8_t(bits);
  return true;
}

inline size_t nh_mlx_affine_row_bytes(uint32_t columns, uint8_t bits) {
  return size_t(columns) * bits / 8;
}

inline uint32_t nh_mlx_affine_code(const uint8_t* row, uint32_t column, uint8_t bits) {
  const uint32_t bit = column * uint32_t(bits), shift = bit & 31u;
  uint32_t value;
  memcpy(&value, row + (bit / 32u) * 4u, 4);
  value >>= shift;
  if (shift + bits > 32) {
    uint32_t next;
    memcpy(&next, row + (bit / 32u + 1u) * 4u, 4);
    value |= next << (32u - shift);
  }
  return value & ((1u << bits) - 1u);
}

// Interleave the BF16 scales and biases, keeping each pair adjacent for the Metal kernels.
inline void nh_mlx_affine_pack_params(const uint8_t* scales, const uint8_t* biases, uint32_t groups,
                                      uint8_t* packed) {
  for (uint32_t i = 0; i < groups; ++i) {
    memcpy(packed + size_t(i) * 4, scales + size_t(i) * 2, 2);
    memcpy(packed + size_t(i) * 4 + 2, biases + size_t(i) * 2, 2);
  }
}

}  // namespace ni
