// MLX-affine routed experts for the Nemotron-H per-token MoE path.
// The packed codes remain in memory and are decoded in the same 8-value chunks as the other matrix-vector formats.

[[kernel]] void nh_moe2_up_mlx(const device uchar* q [[buffer(0)]], const device uchar* s [[buffer(1)]],
                               const device float* x [[buffer(2)]], device float* h [[buffer(3)]],
                               const device int* eid [[buffer(4)]], constant NhMoeParams& p [[buffer(5)]],
                               const device uint* live [[buffer(7)]], uint3 tgp [[threadgroup_position_in_grid]],
                               uint sg [[simdgroup_index_in_threadgroup]], uint nsg [[simdgroups_per_threadgroup]],
                               uint lane [[thread_index_in_simdgroup]]) {
  const uint pair = tgp.y, r = pair / p.k;
  if (r >= live[0]) return;
  const uint e = uint(eid[pair]);
  float acc[4][1] = {};
  nh_mv_dot<6, 4, 1>(q + size_t(e) * p.up_q_stride, s + size_t(e) * p.up_s_stride, x + size_t(r) * p.D,
                     p.D, p.D, 1, (tgp.x * nsg + sg) * 4, p.I, lane, nullptr, acc, p.up_bits);
  nh_mv_store<4, 1, 2>(acc, h + size_t(pair) * p.h_stride, p.I, p.h_stride, 1, 1.0f,
                        (tgp.x * nsg + sg) * 4, lane);
}

[[kernel]] void nh_moe2_dn_mlx(const device uchar* q [[buffer(0)]], const device uchar* s [[buffer(1)]],
                               const device float* h [[buffer(2)]], device float* part [[buffer(3)]],
                               const device int* eid [[buffer(4)]], const device float* ew [[buffer(5)]],
                               constant NhMoeParams& p [[buffer(6)]], const device uint* live [[buffer(8)]],
                               uint3 tgp [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                               uint nsg [[simdgroups_per_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  const uint pair = tgp.y;
  if (pair / p.k >= live[0]) return;
  const uint e = uint(eid[pair]);
  float acc[4][1] = {};
  nh_mv_dot<6, 4, 1>(q + size_t(e) * p.dn_q_stride, s + size_t(e) * p.dn_s_stride,
                     h + size_t(pair) * p.h_stride, p.I, p.I, 1, (tgp.x * nsg + sg) * 4, p.D, lane, nullptr, acc,
                     p.dn_bits);
  nh_mv_store<4, 1, 0>(acc, part + size_t(pair) * p.D, p.D, p.D, 1, ew[pair],
                       (tgp.x * nsg + sg) * 4, lane);
}
