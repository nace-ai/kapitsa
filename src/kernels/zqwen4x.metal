#include "common.h"

// ---- Narrow-lane kernels for GPUs without matrix units (M1 to M4): 1 to 6 token rows ----
// (Sorts after zqwen4v.metal: uses QmvtParams, HcFoldParams, MoeParams and bf_dot4.)
// The kernels of zqwen4v.metal / qwen4.metal / wfmt.metal keep 16 inputs and 16 unpacked weights a lane per token row,
// and some stage their input in threadgroup memory. Before family 9 a pipeline's peak register count fixes how many
// simdgroups a core runs at once (and threadgroup memory how many threadgroups), so those forms leave the core idle
// while a few simdgroups wait for DRAM, and their cost grows with every row. Here a lane holds one word of weights at
// a time (4 codes of 8 bits, 8 of 4), unpacked once for every token row, inputs come from device memory through the
// caches, and nothing is staged or fenced inside a dispatch. Every step first loads the raw words, scales and biases of
// all its weight rows, then dequantizes them (s q + b, once for every token row): with bf16 scales read as numbers
// between the dots, the compiler waits for each row's load in turn (M2 Max, 4 rows: 205 us against 94). The results
// agree with the other kernels' to under 1e-5 of the output's rms (fn_check x-time), not bitwise.
// From family 9 on registers are allocated as a shader runs; there the gain is the one read of the weights for every row.
// 12288 x 2048 8-bit, R = 1 / 2 / 3 / 4 / 5 / 6, us of GPU time: M2 Max (30 cores) 76 / 78 / 82 / 94 / 121 / 138, M4 Pro
// (16 cores) 106 / 108 / 109 / 111 / 168 / 215 (qmvs_multi there: 109 / 117 / 172 / 230 / 321 / 340).

NI_INLINE float nx_bf(ushort v) { return as_type<float>(uint(v) << 16); }  // bf16 -> fp32
struct NxRaw {  // a weight row's word at one place, with its group's scale and bias, as stored
  uint w;
  ushort s, b;
};
NI_INLINE NxRaw nx_load(const device uint32_t* w, const device bfloat* s, const device bfloat* b, uint wo, uint g) {
  return {w[wo], ((const device ushort*)s)[g], ((const device ushort*)b)[g]};
}
NI_INLINE float4 nx_b8(NxRaw r) { return nx_bf(r.s) * float4(as_type<uchar4>(r.w)) + nx_bf(r.b); }
// The same on the unorm unpack instruction: faster in qmvx (3-5%) and moex_gu (5-8%), slower in hcx_up (M2 Max)
NI_INLINE float4 nx_u8(NxRaw r) { return (nx_bf(r.s) * 255.0f) * unpack_unorm4x8_to_float(r.w) + nx_bf(r.b); }

// y[t] (+)= W . x[t] for NT rows, 8-bit group 64: one simdgroup, ROWS weight rows
template <int NT, int ROWS>
NI_INLINE void qmvx_rows(const device uint32_t* w, const device bfloat* s, const device bfloat* b,
                         const device float* x, device float* y, uint x_ld, uint y_ld, uint N, uint K, bool add,
                         uint row0, uint lane) {
  const uint wpr = K / 4, gpr = K / 64;
  uint rows[ROWS];
  float acc[ROWS][NT];
  for (int r = 0; r < ROWS; ++r) {
    rows[r] = min(row0 + r, N - 1);
    for (int t = 0; t < NT; ++t) acc[r][t] = 0.0f;
  }
  for (uint k = lane * 4; k < K; k += 128) {
    NxRaw v[ROWS];
    float4 xv[NT];
    for (int r = 0; r < ROWS; ++r) v[r] = nx_load(w, s, b, rows[r] * wpr + k / 4, rows[r] * gpr + k / 64);
    for (int t = 0; t < NT; ++t) xv[t] = *(const device float4*)(x + t * x_ld + k);
    for (int r = 0; r < ROWS; ++r) {
      const float4 q = nx_u8(v[r]);
      for (int t = 0; t < NT; ++t) acc[r][t] += dot(q, xv[t]);
    }
  }
  for (int r = 0; r < ROWS; ++r)
    for (int t = 0; t < NT; ++t) {
      const float v = simd_sum(acc[r][t]);
      if (lane == 0 && row0 + r < N) {
        device float* d = y + t * y_ld + row0 + r;
        *d = add ? *d + v : v;
      }
    }
}

// Up to four 8-bit matrices sharing x (buffers and params as qmvs_multi; tg_begin in threadgroups of 2 ROWS rows).
// grid: (tg_begin[nseg]), 64 threads.
#define NI_QMVX_MULTI(NAME, NT, ROWS)                                                                     \
  [[kernel]] void NAME(                                                                                  \
      const device uint32_t* w0 [[buffer(0)]], const device bfloat* s0 [[buffer(1)]],                    \
      const device bfloat* b0 [[buffer(2)]], device float* y0 [[buffer(3)]],                             \
      const device uint32_t* w1 [[buffer(4)]], const device bfloat* s1 [[buffer(5)]],                    \
      const device bfloat* b1 [[buffer(6)]], device float* y1 [[buffer(7)]],                             \
      const device uint32_t* w2 [[buffer(8)]], const device bfloat* s2 [[buffer(9)]],                    \
      const device bfloat* b2 [[buffer(10)]], device float* y2 [[buffer(11)]],                           \
      const device uint32_t* w3 [[buffer(12)]], const device bfloat* s3 [[buffer(13)]],                  \
      const device bfloat* b3 [[buffer(14)]], device float* y3 [[buffer(15)]],                           \
      const device float* x [[buffer(16)]], constant QmvtParams& p [[buffer(17)]],                       \
      uint tgp [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],             \
      uint nsg [[simdgroups_per_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {                \
    uint seg = 0;                                                                                        \
    for (uint i = 1; i < p.nseg; ++i)                                                                    \
      if (tgp >= p.tg_begin[i]) seg = i;                                                                 \
    const uint row0 = ((tgp - p.tg_begin[seg]) * nsg + sg) * ROWS;                                       \
    const uint N = p.N[seg];                                                                             \
    if (row0 >= N) return;                                                                               \
    const device uint32_t* W = seg == 0 ? w0 : seg == 1 ? w1 : seg == 2 ? w2 : w3;                       \
    const device bfloat* S = seg == 0 ? s0 : seg == 1 ? s1 : seg == 2 ? s2 : s3;                         \
    const device bfloat* B = seg == 0 ? b0 : seg == 1 ? b1 : seg == 2 ? b2 : b3;                         \
    device float* Y = seg == 0 ? y0 : seg == 1 ? y1 : seg == 2 ? y2 : y3;                                \
    qmvx_rows<NT, ROWS>(W, S, B, x, Y, p.x_ld, p.y_ld[seg], N, p.K, p.add[seg] != 0, row0, lane);        \
  }
NI_QMVX_MULTI(qmvx_multi_t1, 1, 4)
NI_QMVX_MULTI(qmvx_multi_t2, 2, 4)
NI_QMVX_MULTI(qmvx_multi_t3, 3, 4)
NI_QMVX_MULTI(qmvx_multi_t4, 4, 4)
NI_QMVX_MULTI(qmvx_multi_t5, 5, 3)
NI_QMVX_MULTI(qmvx_multi_t6, 6, 3)

// ---- The gated residual (hyper-connection mix) of NT rows, 8-bit group 64, D a multiple of 1024 ----
// hcx_down: the low-rank down projection split over chunks of 1024 inputs, each inside one stream. One simdgroup =
// one unit: ROWS weight rows over one chunk, the lane's inputs v = (X + a y) * w computed on the way, partials to
// part[(c NT + t) rank + n]; the units after the last row block (one a chunk) write X2 = X + a y, the chunk's sum of
// squares and its four injection dots to stat[(t kc + c) 8]. grid: ((rank / ROWS + 1) kc / 2), 64 threads.
template <int NT, int ROWS>
NI_INLINE void hcx_down_impl(const device float* X, const device float* y, const device float* inj_prev,
                             const device float* w, const device bfloat* winj, const device uint32_t* W,
                             const device bfloat* Ws, const device bfloat* Wb, device float* part, device float* X2,
                             device float* stat, constant HcFoldParams& p, uint unit, uint lane) {
  const uint SD = p.S * p.D, nb = p.rank / ROWS;
  const uint blk = unit / p.kc, c = unit % p.kc;
  if (blk > nb) return;
  const uint base = c * 1024, s = base / p.D, c0 = base - s * p.D;
  float a[NT];
  for (int t = 0; t < NT; ++t) a[t] = p.has_y ? inj_prev[t * 4 + s] : 0.0f;
  if (blk == nb) {
    for (int t = 0; t < NT; ++t) {
      float ss = 0.0f;
      float4 dj = 0.0f;
      for (uint k = lane * 4; k < 1024; k += 128) {
        const float4 v = *(const device float4*)(X + t * SD + base + k) +
                         a[t] * *(const device float4*)(y + t * p.D + c0 + k);
        *(device float4*)(X2 + t * SD + base + k) = v;
        ss += dot(v, v);
        if (p.has_inj) {
          const float4 vw = v * *(const device float4*)(w + base + k);
          const device bfloat* wi = winj + base + k;
          dj += float4(bf_dot4(wi, vw), bf_dot4(wi + SD, vw), bf_dot4(wi + 2 * SD, vw), bf_dot4(wi + 3 * SD, vw));
        }
      }
      ss = simd_sum(ss);
      dj = simd_sum(dj);
      if (lane == 0) {
        device float4* st = (device float4*)(stat + (t * p.kc + c) * 8);
        st[0] = float4(ss, 0.0f, 0.0f, 0.0f);
        st[1] = dj;
      }
    }
    return;
  }
  const uint n0 = blk * ROWS, wpr = SD / 4, gpr = SD / 64;
  float acc[ROWS][NT];
  for (int r = 0; r < ROWS; ++r)
    for (int t = 0; t < NT; ++t) acc[r][t] = 0.0f;
  for (uint k = lane * 4; k < 1024; k += 128) {
    NxRaw v[ROWS];
    float4 xv[NT];
    for (int r = 0; r < ROWS; ++r) v[r] = nx_load(W, Ws, Wb, (n0 + r) * wpr + (base + k) / 4, (n0 + r) * gpr + (base + k) / 64);
    const float4 wn = *(const device float4*)(w + base + k);
    for (int t = 0; t < NT; ++t)
      xv[t] = (*(const device float4*)(X + t * SD + base + k) + a[t] * *(const device float4*)(y + t * p.D + c0 + k)) * wn;
    for (int r = 0; r < ROWS; ++r) {
      const float4 q = nx_b8(v[r]);
      for (int t = 0; t < NT; ++t) acc[r][t] += dot(q, xv[t]);
    }
  }
  for (int r = 0; r < ROWS; ++r)
    for (int t = 0; t < NT; ++t) {
      const float v = simd_sum(acc[r][t]);
      if (lane == 0) part[(c * NT + t) * p.rank + n0 + r] = v;
    }
}
#define NI_HCX_DOWN(NAME, NT, ROWS)                                                                            \
  [[kernel]] void NAME(const device float* X [[buffer(0)]], const device float* y [[buffer(1)]],               \
                       const device float* inj_prev [[buffer(2)]], const device float* w [[buffer(3)]],        \
                       const device bfloat* winj [[buffer(4)]], const device uint32_t* W [[buffer(5)]],        \
                       const device bfloat* Ws [[buffer(6)]], const device bfloat* Wb [[buffer(7)]],           \
                       device float* part [[buffer(8)]], device float* X2 [[buffer(9)]],                       \
                       device float* stat [[buffer(10)]], constant HcFoldParams& p [[buffer(11)]],             \
                       uint tgp [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],  \
                       uint nsg [[simdgroups_per_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {     \
    hcx_down_impl<NT, ROWS>(X, y, inj_prev, w, winj, W, Ws, Wb, part, X2, stat, p, tgp * nsg + sg, lane);      \
  }
NI_HCX_DOWN(hcx_down_t1_r4, 1, 4)
NI_HCX_DOWN(hcx_down_t2_r4, 2, 4)
NI_HCX_DOWN(hcx_down_t3_r4, 3, 4)
NI_HCX_DOWN(hcx_down_t4_r4, 4, 4)
NI_HCX_DOWN(hcx_down_t5_r2, 5, 2)
NI_HCX_DOWN(hcx_down_t6_r2, 6, 2)

// hcx_mid: between them, for every row t: the streams' inverse RMS (stat[kc R 8 + 4 t + s]), the injection weights and
// h = silu(sum_c inv part_c / S) (part[kc R rank + t rank + i]), once instead of in every threadgroup of the up
// projection. rank a multiple of 128. grid: (rank / 128, R), 32 threads.
[[kernel]] void hcx_mid(device float* part [[buffer(0)]], device float* stat [[buffer(1)]], device float* inj [[buffer(2)]],
                        constant HcFoldParams& p [[buffer(3)]], uint2 tg [[threadgroup_position_in_grid]],
                        uint lane [[thread_index_in_simdgroup]]) {
  const uint t = tg.y, K = p.rank, cs = p.D / 1024, k = tg.x * 128 + lane * 4;
  const float is = 1.0f / float(p.S);
  const device float* st = stat + t * p.kc * 8;
  float inv[4];
  for (uint q = 0; q < 4; ++q) {
    float ss = 0.0f;
    for (uint c = 0; c < cs; ++c) ss += st[(q * cs + c) * 8];
    inv[q] = metal::precise::rsqrt(ss / float(p.D) + p.eps);
  }
  float4 v = 0.0f;
  for (uint q = 0; q < 4; ++q)
    for (uint c = 0; c < cs; ++c) v += inv[q] * *(const device float4*)(part + ((q * cs + c) * p.R + t) * K + k);
  v *= is;
  *(device float4*)(part + (p.kc * p.R + t) * K + k) = v / (1.0f + exp(-v));
  if (tg.x != 0 || lane >= 4) return;
  stat[p.kc * p.R * 8 + t * 4 + lane] = inv[lane];
  if (!p.has_inj) return;
  float d = 0.0f;
  for (uint q = 0; q < 4; ++q)
    for (uint c = 0; c < cs; ++c) d += inv[q] * st[(q * cs + c) * 8 + 4 + lane];
  inj[t * 4 + lane] = 2.0f * sigmoid(d * is);
}
// hcx_up: rank 128 RUNS. One simdgroup = 8 channels of the 4 streams (32 weight rows, WR at a time); lane 4 ch + s
// finishes weight row (s, ch). grid: (D / 16), 64 threads.
template <int NT, int RUNS, int WR>
NI_INLINE void hcx_up_impl(const device float* part, const device float* X2, const device float* stat,
                           const device float* w, const device uint32_t* W, const device bfloat* Ws,
                           const device bfloat* Wb, device float* u, device float* X, device float* y,
                           constant HcFoldParams& p, uint unit, uint lane) {
  const uint K = p.rank, SD = p.S * p.D, s = lane & 3, ch = lane >> 2, ch0 = unit * 8;
  const device float* hp = part + p.kc * p.R * K;
  float4 h[NT][RUNS];
  float mine[NT];
  for (int t = 0; t < NT; ++t) {
    mine[t] = 0.0f;
    for (int j = 0; j < RUNS; ++j) h[t][j] = *(const device float4*)(hp + t * K + lane * 4 + 128 * j);
  }
  for (uint i = 0; i < 32; i += WR) {
    NxRaw rw[RUNS][WR];
    for (int j = 0; j < RUNS; ++j)
      for (int q = 0; q < WR; ++q) {
        const uint k = lane * 4 + 128 * j, row = ((i + q) & 3) * p.D + ch0 + ((i + q) >> 2);
        rw[j][q] = nx_load(W, Ws, Wb, row * (K / 4) + k / 4, row * (K / 64) + k / 64);
      }
    float m[WR][NT];
    for (int q = 0; q < WR; ++q)
      for (int t = 0; t < NT; ++t) m[q][t] = 0.0f;
    for (int j = 0; j < RUNS; ++j)
      for (int q = 0; q < WR; ++q) {
        const float4 v = nx_b8(rw[j][q]);
        for (int t = 0; t < NT; ++t) m[q][t] += dot(v, h[t][j]);
      }
    for (int q = 0; q < WR; ++q)
      for (int t = 0; t < NT; ++t) {
        const float v = simd_sum(m[q][t]);
        if (lane == i + q) mine[t] = v;
      }
  }
  const uint row = s * p.D + ch0 + ch;
  const float wn = w[row] * (1.0f / float(p.S));
  for (int t = 0; t < NT; ++t) {
    const float x = X2[t * SD + row];
    X[t * SD + row] = x;
    const float v = quad_sum(sigmoid(mine[t]) * x * stat[p.kc * p.R * 8 + t * 4 + s] * wn);
    if (s == 0) {
      u[t * p.u_ld + ch0 + ch] = v;
      if (p.has_y) y[t * p.D + ch0 + ch] = 0.0f;
    }
  }
}
#define NI_HCX_UP(NAME, NT, RUNS, WR)                                                                          \
  [[kernel]] void NAME(const device float* part [[buffer(0)]], const device float* X2 [[buffer(1)]],           \
                       const device float* stat [[buffer(2)]], const device float* w [[buffer(3)]],            \
                       const device uint32_t* W [[buffer(4)]], const device bfloat* Ws [[buffer(5)]],          \
                       const device bfloat* Wb [[buffer(6)]], device float* u [[buffer(7)]],                   \
                       device float* X [[buffer(8)]], device float* y [[buffer(9)]],                           \
                       constant HcFoldParams& p [[buffer(11)]], uint tgp [[threadgroup_position_in_grid]],     \
                       uint sg [[simdgroup_index_in_threadgroup]], uint nsg [[simdgroups_per_threadgroup]],    \
                       uint lane [[thread_index_in_simdgroup]]) {                                              \
    hcx_up_impl<NT, RUNS, WR>(part, X2, stat, w, W, Ws, Wb, u, X, y, p, tgp * nsg + sg, lane);                 \
  }
NI_HCX_UP(hcx_up_t1_w4, 1, 2, 4)
NI_HCX_UP(hcx_up_t2_w4, 2, 2, 4)
NI_HCX_UP(hcx_up_t3_w2, 3, 2, 2)
NI_HCX_UP(hcx_up_t4_w2, 4, 2, 2)
NI_HCX_UP(hcx_up_t5_w2, 5, 2, 2)
NI_HCX_UP(hcx_up_t6_w2, 6, 2, 2)

// ---- The MoE of R rows: 4-bit routed experts, an 8-bit shared one (both group 64), each row reading its own experts ----
// 8 codes of 4 bits: the word's even ones against xe, its odd ones against xo (s q + b, as nx_b8)
NI_INLINE float nx_dot4(NxRaw r, float4 xe, float4 xo) {
  const float s = nx_bf(r.s), b = nx_bf(r.b);
  return dot(s * float4(as_type<uchar4>(r.w & 0x0f0f0f0fu)) + b, xe) +
         dot(s * float4(as_type<uchar4>((r.w >> 4) & 0x0f0f0f0fu)) + b, xo);
}
NI_INLINE float nx_udot4(NxRaw r, float4 xe, float4 xo) {  // on the unorm unpack (see nx_u8)
  const float s = nx_bf(r.s) * 255.0f, b = nx_bf(r.b);
  return dot(s * unpack_unorm4x8_to_float(r.w & 0x0f0f0f0fu) + b, xe) +
         dot(s * unpack_unorm4x8_to_float((r.w >> 4) & 0x0f0f0f0fu) + b, xo);
}
// gate/up: h[(r (k + 1) + slot) Imax + i] = silu(gate . x_r) * (up . x_r); ROWS weight rows of both matrices a
// simdgroup. grid: (Imax / (2 ROWS), k + 1, R), 64 threads.
template <int ROWS>
NI_INLINE void moex_gu_impl(const device uint32_t* gw, const device bfloat* gs, const device bfloat* gb,
                            const device uint32_t* uw, const device bfloat* us, const device bfloat* ub,
                            const device uint32_t* sgw, const device bfloat* sgs, const device bfloat* sgb,
                            const device uint32_t* suw, const device bfloat* sus, const device bfloat* sub,
                            const device float* xn, device float* h, constant MoeParams& p, const device uint* idx,
                            uint3 tgp, uint sg, uint nsg, uint lane) {
  const uint slot = tgp.y, r = tgp.z, row0 = (tgp.x * nsg + sg) * ROWS, D = p.D;
  const bool shared = slot == p.k;
  if (row0 >= (shared ? p.SI : p.I)) return;
  const device float* x = xn + r * D;
  float ag[ROWS], au[ROWS];
  for (int q = 0; q < ROWS; ++q) ag[q] = au[q] = 0.0f;
  if (shared) {
    const uint wpr = D / 4, gpr = D / 64;
    for (uint k = lane * 4; k < D; k += 128) {
      NxRaw vg[ROWS], vu[ROWS];
      for (int q = 0; q < ROWS; ++q) {
        const uint wo = (row0 + q) * wpr + k / 4, g = (row0 + q) * gpr + k / 64;
        vg[q] = nx_load(sgw, sgs, sgb, wo, g), vu[q] = nx_load(suw, sus, sub, wo, g);
      }
      const float4 xv = *(const device float4*)(x + k);
      for (int q = 0; q < ROWS; ++q) ag[q] += dot(nx_u8(vg[q]), xv), au[q] += dot(nx_u8(vu[q]), xv);
    }
  } else {
    const uint wpr = D / 8, gpr = D / 64, e0 = idx[r * p.k + slot] * p.I + row0;
    for (uint k = lane * 8; k < D; k += 256) {
      NxRaw vg[ROWS], vu[ROWS];
      for (int q = 0; q < ROWS; ++q) {
        const uint wo = (e0 + q) * wpr + k / 8, g = (e0 + q) * gpr + k / 64;
        vg[q] = nx_load(gw, gs, gb, wo, g), vu[q] = nx_load(uw, us, ub, wo, g);
      }
      const float4 a = *(const device float4*)(x + k), b = *(const device float4*)(x + k + 4);
      const float4 xe = float4(a.xz, b.xz), xo = float4(a.yw, b.yw);
      for (int q = 0; q < ROWS; ++q) ag[q] += nx_udot4(vg[q], xe, xo), au[q] += nx_udot4(vu[q], xe, xo);
    }
  }
  device float* hr = h + (r * (p.k + 1) + slot) * max(p.I, p.SI) + row0;
  for (int q = 0; q < ROWS; ++q) {
    const float g = simd_sum(ag[q]), u = simd_sum(au[q]);
    if (lane == 0) hr[q] = silu(g) * u;
  }
}
#define NI_MOEX_GU(NAME, ROWS)                                                                                \
  [[kernel]] void NAME(const device uint32_t* gw [[buffer(0)]], const device bfloat* gsc [[buffer(1)]],       \
                       const device bfloat* gbi [[buffer(2)]], const device uint32_t* uw [[buffer(3)]],       \
                       const device bfloat* usc [[buffer(4)]], const device bfloat* ubi [[buffer(5)]],        \
                       const device uint32_t* sgw [[buffer(6)]], const device bfloat* sgs [[buffer(7)]],      \
                       const device bfloat* sgb [[buffer(8)]], const device uint32_t* suw [[buffer(9)]],      \
                       const device bfloat* sus [[buffer(10)]], const device bfloat* sub [[buffer(11)]],      \
                       const device float* xn [[buffer(12)]], device float* h [[buffer(13)]],                 \
                       constant MoeParams& p [[buffer(14)]], const device uint* idx [[buffer(15)]],           \
                       uint3 tgp [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]], \
                       uint nsg [[simdgroups_per_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {     \
    moex_gu_impl<ROWS>(gw, gsc, gbi, uw, usc, ubi, sgw, sgs, sgb, suw, sus, sub, xn, h, p, idx, tgp, sg, nsg, lane); \
  }
NI_MOEX_GU(moex_gu_r4, 4)

// down: x[r] += sum_slot wts[r, slot] (down_slot . h[r, slot]); ROWS weight rows of every slot a simdgroup.
// grid: (D / (2 ROWS), R), 64 threads.
template <int ROWS>
NI_INLINE void moex_down_impl(const device uint32_t* dw, const device bfloat* ds, const device bfloat* db,
                              const device uint32_t* sdw, const device bfloat* sds, const device bfloat* sdb,
                              const device float* h, const device uint* idx, const device float* wts, device float* x,
                              constant MoeRowsDownParams& p, uint2 tgp, uint sg, uint nsg, uint lane) {
  const uint r = tgp.y, row0 = (tgp.x * nsg + sg) * ROWS, Imax = max(p.I, p.SI);
  if (row0 >= p.D) return;
  const device float* hr = h + r * (p.k + 1) * Imax;
  const device float* wt = wts + r * (p.k + 1);
  float tot[ROWS];
  for (int q = 0; q < ROWS; ++q) tot[q] = 0.0f;
  for (uint slot = 0; slot < p.k; ++slot) {
    const uint e0 = idx[r * p.k + slot] * p.D + row0, wpr = p.I / 8, gpr = p.I / 64;
    const float ws = wt[slot];
    for (uint k = lane * 8; k < p.I; k += 256) {
      NxRaw v[ROWS];
      for (int q = 0; q < ROWS; ++q) v[q] = nx_load(dw, ds, db, (e0 + q) * wpr + k / 8, (e0 + q) * gpr + k / 64);
      const float4 a = ws * *(const device float4*)(hr + slot * Imax + k);
      const float4 b = ws * *(const device float4*)(hr + slot * Imax + k + 4);
      const float4 xe = float4(a.xz, b.xz), xo = float4(a.yw, b.yw);
      for (int q = 0; q < ROWS; ++q) tot[q] += nx_dot4(v[q], xe, xo);
    }
  }
  {
    const uint wpr = p.SI / 4, gpr = p.SI / 64;
    const float ws = wt[p.k];
    for (uint k = lane * 4; k < p.SI; k += 128) {
      NxRaw v[ROWS];
      for (int q = 0; q < ROWS; ++q) v[q] = nx_load(sdw, sds, sdb, (row0 + q) * wpr + k / 4, (row0 + q) * gpr + k / 64);
      const float4 xv = ws * *(const device float4*)(hr + p.k * Imax + k);
      for (int q = 0; q < ROWS; ++q) tot[q] += dot(nx_b8(v[q]), xv);
    }
  }
  for (int q = 0; q < ROWS; ++q) {
    const float v = simd_sum(tot[q]);
    if (lane == 0) x[r * p.D + row0 + q] += v;
  }
}
#define NI_MOEX_DOWN(NAME, ROWS)                                                                              \
  [[kernel]] void NAME(const device uint32_t* dw [[buffer(0)]], const device bfloat* dsc [[buffer(1)]],       \
                       const device bfloat* dbi [[buffer(2)]], const device uint32_t* sdw [[buffer(3)]],      \
                       const device bfloat* sds [[buffer(4)]], const device bfloat* sdb [[buffer(5)]],        \
                       const device float* h [[buffer(6)]], const device uint* idx [[buffer(7)]],             \
                       const device float* wts [[buffer(8)]], device float* x [[buffer(9)]],                  \
                       constant MoeRowsDownParams& p [[buffer(10)]], uint2 tgp [[threadgroup_position_in_grid]], \
                       uint sg [[simdgroup_index_in_threadgroup]], uint nsg [[simdgroups_per_threadgroup]],   \
                       uint lane [[thread_index_in_simdgroup]]) {                                             \
    moex_down_impl<ROWS>(dw, dsc, dbi, sdw, sds, sdb, h, idx, wts, x, p, tgp, sg, nsg, lane);                 \
  }
NI_MOEX_DOWN(moex_down_r4, 4)
