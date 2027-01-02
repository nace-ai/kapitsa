// Mistral 5 Nano oQh v2. FITQ FORMAT sections 6-7 (Morrowmake/fitq, CC BY 4.0).
// The checkpoint transposes packets of four words across groups of up to 32 tiles.
#pragma once
#include "loader/safetensors.h"
#include "util/json_file.h"
#include <array>
#include <stdexcept>

namespace ni::mistral5 {

struct Projection {
  std::string prefix;
  int n, k, bits2;
};

inline std::vector<Projection> routed_projections(const SafetensorsIndex& idx, bool mtp = false) {
  auto config = json_file(idx.dir() + "/config.json");
  if (!config || config->at("model_type") != "mistral_large5" || config->at("omlx_oqh").at("version") != 2)
    throw std::invalid_argument("expected Mistral Large 5 oQh v2");
  const auto& c = config->at("text_config");
  if (c.at("num_hidden_layers") != 40 || c.at("hidden_size") != 3072 || c.at("moe_latent_size") != 768 ||
      c.at("moe_intermediate_size") != 4096 || c.at("n_routed_experts") != 512 || c.at("num_experts_per_tok") != 10)
    throw std::invalid_argument("unsupported Nano MoE geometry");
  if (c.at("rms_norm_eps") != 1e-5 || c.at("indexer_norm_eps") != 1e-6 || c.at("activation_tanh_clamp_scale") != 16.0 ||
      c.at("router_bias_space") != "score" || c.at("routed_scaling_factor") != 3.16)
    throw std::invalid_argument("unsupported Nano normalization or routing");
  std::vector<Projection> result;
  auto check = [&](const std::string& path, DType dt, std::vector<int64_t> shape) {
    auto t = idx.find(path);
    if (!t || t->dtype != dt || t->shape != shape || t->len != size_t(t->numel()) * dtype_size(dt))
      throw std::invalid_argument("missing or malformed " + path);
  };
  auto pattern = c.at("hybrid_layer_pattern").get<std::string>();
  if (pattern != "M-M-M*EMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEM*EMEM-M-" ||
      c.at("vocab_size") != 262144 || c.at("index_topk") != 2048 || c.at("num_residual_streams") != 3 ||
      c.at("linear_num_householder") != 3 || c.at("linear_conv_kernel_dim") != 4 ||
      c.at("linear_num_key_heads") != 24 || c.at("linear_num_value_heads") != 24 ||
      c.at("linear_key_head_dim") != 128 || c.at("linear_value_head_dim") != 64 || c.at("num_attention_heads") != 16 ||
      c.at("num_key_value_heads") != 1 || c.at("head_dim") != 256 || c.at("index_head_dim") != 128 ||
      c.at("index_n_heads") != 4 || c.at("max_position_embeddings") < 524288)
    throw std::invalid_argument("unsupported Nano decoder geometry");
  auto dense = [&](const std::string& path, int n, int k, bool require_affine = false) {
    if (!require_affine && idx.find(path + "tq_words")) {
      check(path + "tq_words", DType::U32, {n, k * 3 / 16});
      check(path + "tq_rscale", DType::F32, {n});
      check(path + "tq_osign", DType::U32, {n / 128, 4});
      int block = k & -k;
      check(path + "tq_isign", DType::U32, {k / block, block / 32});
    } else {
      check(path + "weight", DType::U32, {n, k / 4});
      check(path + "scales", DType::BF16, {n, k / 64});
      check(path + "biases", DType::BF16, {n, k / 64});
    }
  };
  if (mtp) {
    auto mc = c.at("mtp_config");
    if (mc.at("n_layers") != 1 || mc.at("norm_strategy") != "megatron" || mc.at("shortcut_moe") != true ||
        mc.at("is_moe") != true || mc.at("dsa").at("topk") != 2048 || mc.at("dsa").at("head_dim") != 128 ||
        mc.at("dsa").at("n_heads") != 4 || mc.at("target_activation_layers") != "-1")
      throw std::invalid_argument("unsupported Nano MTP geometry");
    std::string m = "language_model.mtp.", p = m + "layers.0.", f = p + "mlp.", a = p + "self_attn.",
                ix = a + "indexer.";
    for (auto key : {m + "norm", m + "norm_h", m + "norm_e", p + "input_layernorm", p + "post_attention_layernorm",
                     f + "shortcut_norm"})
      check(key + ".weight", DType::BF16, {3072});
    check(m + "eagle_linear.weight", DType::BF16, {3072, 6144});
    check(f + "gate.weight", DType::BF16, {512, 3072});
    check(f + "router_biases", DType::F32, {512});
    check(f + "routed_expert_norm.weight", DType::BF16, {768});
    check(ix + "wk.weight", DType::BF16, {128, 3072});
    check(ix + "weights_proj.weight", DType::BF16, {4, 3072});
    for (auto suf : {"weight", "bias"}) {
      check(ix + "k_norm." + suf, DType::BF16, {128});
      check(ix + "q_input_norm." + suf, DType::BF16, {3072});
    }
    auto quant = [&](std::string key, bool mx) {
      auto q = config->at("quantization").at(key);
      if (q.at("bits") != (mx ? 4 : 8) || q.at("group_size") != (mx ? 32 : 64) ||
          q.at("mode") != (mx ? "mxfp4" : "affine"))
        throw std::invalid_argument("unsupported MTP quantization: " + key);
    };
    auto affine = [&](std::string key, int n, int k) {
      quant(key, false);
      dense(key + ".", n, k, true);
    };
    affine(a + "qkv_proj", 4608, 3072);
    affine(a + "o_proj", 3072, 4096);
    affine(ix + "wq_b", 512, 3072);
    affine(f + "shared_experts.w1", 4096, 3072);
    affine(f + "shared_experts.w2", 3072, 4096);
    affine(f + "routed_expert_down_proj", 768, 3072);
    affine(f + "routed_expert_up_proj", 3072, 768);
    for (bool up : {true, false}) {
      int n = up ? 4096 : 768, k = up ? 768 : 4096;
      std::string key = f + "switch_mlp." + (up ? "w1" : "w2");
      quant(key, true);
      check(key + ".weight", DType::U32, {512, n, k / 8});
      check(key + ".scales", DType::U8, {512, n, k / 32});
    }
  }
  auto wide = [&](const std::string& p) {
    for (auto v : {"read_logit", "write_logit", "retention_logit"}) check(p + v, DType::F32, {3});
  };
  dense("language_model.model.embed_tokens.", 262144, 3072, true);
  dense("language_model.lm_head.", 262144, 3072, true);
  check("language_model.model.norm.weight", DType::BF16, {3072});
  check("language_model.model.wide_residual_readout.read_logit", DType::F32, {3});
  int layer = 0;
  for (size_t j = 0; j < pattern.size(); j++) {
    auto kind = pattern[j];
    if (kind != 'M' && kind != '*') continue;
    std::string p = "language_model.model.layers." + std::to_string(layer++) + ".";
    std::string base = p + "mlp.", a = p + "self_attn.";
    check(p + "input_layernorm.weight", DType::BF16, {3072});
    wide(p + "attention_wide_residual.");
    if (kind == 'M') {
      dense(a + "wqkv_gate.", 18432, 3072);
      dense(a + "o_proj.", 3072, 1536);
      check(a + "w_decay_beta.weight", DType::BF16, {96, 3072});
      check(a + "conv1d.weight", DType::BF16, {16896, 4, 1});
      check(a + "dt_bias", DType::F32, {24});
      check(a + "A_log", DType::F32, {24});
      check(a + "o_norm.weight", DType::BF16, {1536});
    } else {
      dense(a + "qkv_proj.", 4608, 3072);
      dense(a + "o_proj.", 3072, 4096);
      auto ix = a + "indexer.";
      dense(ix + "wq_b.", 512, 3072);
      for (auto suffix : {"weight", "bias"}) {
        check(ix + "k_norm." + suffix, DType::BF16, {128});
        check(ix + "q_input_norm." + suffix, DType::BF16, {3072});
      }
      check(ix + "wk.weight", DType::BF16, {128, 3072});
      check(ix + "weights_proj.weight", DType::BF16, {4, 3072});
    }
    char ffn = pattern.at(j + 1);
    if (ffn != 'E' && ffn != '-') continue;
    wide(p + "ffn_wide_residual.");
    check(p + "post_attention_layernorm.weight", DType::BF16, {3072});
    if (ffn == '-') {
      dense(base + "w1.", 12288, 3072);
      dense(base + "w2.", 3072, 12288);
      continue;
    }
    check(base + "shortcut_norm.weight", DType::BF16, {3072});
    check(base + "shortcut_wide_residual.read_logit", DType::F32, {3});
    check(base + "routed_expert_norm.weight", DType::BF16, {768});
    check(base + "router_biases", DType::F32, {512});
    dense(base + "routed_expert_down_proj.", 768, 3072);
    dense(base + "routed_expert_up_proj.", 3072, 768);
    dense(base + "shared_experts.w1.", 4096, 3072);
    dense(base + "shared_experts.w2.", 3072, 4096);
    check(base + "gate.weight", DType::BF16, {512, 3072});
    for (bool up : {true, false}) {
      std::string p = base + "switch_mlp." + (up ? "gate_up_proj." : "down_proj.");
      int n = up ? 4096 : 768, k = up ? 768 : 4096;
      auto w = idx.find(p + "tq_words");
      if (!w || w->shape.size() != 3) throw std::invalid_argument("missing trellis weights: " + p);
      int bits2 = w->shape.back() == k * 5 / 64 ? 5 : 6;
      check(p + "tq_words", DType::U32, {512, n, k * bits2 / 64});
      check(p + "tq_rscale", DType::F32, {512, n});
      check(p + "tq_osign", DType::U32, {512, n / 128, 4});
      if (up)
        check(p + "tq_isign", DType::U32, {3, 8});
      else
        check(p + "tq_isign", DType::U32, {512, 1, 128});
      result.push_back({p, n, k, bits2});
    }
  }
  if (layer != 40 || result.size() != 56) throw std::invalid_argument("expected 40 layers and 28 routed blocks");
  return result;
}

}  // namespace ni::mistral5
