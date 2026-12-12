// HTTP route handlers for POST /v1/models/switch and POST /v1/models/unload.
// Kept free of Engine/Metal dependencies so tools/model_routes_test.cpp can exercise the exact production handlers.
#pragma once

#include <httplib/httplib.h>
#include <nlohmann/json.hpp>

#include <functional>
#include <string>

namespace ni::server {

enum class ModelRouteErrorCode { Invalid, NotFound, Busy, LoadFailed };

struct ModelRouteError {
  ModelRouteErrorCode code = ModelRouteErrorCode::Invalid;
  std::string message;
  int retry_s = 30;
};

struct SwitchRequest {
  std::string model;
  bool local_only = false;
};

struct SwitchResult {
  std::string model;
  std::string previous_model;
  int context_length = 0;
  int context_fit = 0;
  int slots = 0;
};

struct ModelSwitchHooks {
  std::function<bool()> allow_switch;
  std::function<bool()> switching;
  std::function<int()> retry_after_s;
  std::function<bool(const std::string& target, bool local_only, SwitchResult* out, ModelRouteError* err)> switch_to;
};

struct ModelUnloadHooks {
  std::function<bool()> allow_switch;
  std::function<bool()> switching;
  std::function<int()> retry_after_s;
  std::function<bool(bool* unloaded_out, std::string* previous_model_out, ModelRouteError* err)> unload;
};

inline bool parse_switch_request(const httplib::Request& req, SwitchRequest* out, std::string* error_out) {
  SwitchRequest parsed;
  if (!req.body.empty()) {
    try {
      const auto j = nlohmann::json::parse(req.body);
      if (j.is_object()) {
        if (j.contains("model")) {
          if (!j["model"].is_string()) {
            if (error_out) *error_out = "'model' must be a string";
            return false;
          }
          parsed.model = j["model"].get<std::string>();
        }
        if (j.contains("local_only")) {
          if (!j["local_only"].is_boolean()) {
            if (error_out) *error_out = "'local_only' must be a boolean";
            return false;
          }
          parsed.local_only = j["local_only"].get<bool>();
        }
      }
    } catch (...) {
      // Non-JSON body falls through to query-param fallback, matching existing behavior.
    }
  }
  if (parsed.model.empty()) parsed.model = req.get_param_value("model");
  if (parsed.model.empty()) {
    if (error_out) *error_out = "Missing 'model' parameter";
    return false;
  }
  if (out) *out = std::move(parsed);
  return true;
}

inline void handle_model_switch(const httplib::Request& req, httplib::Response& res, const ModelSwitchHooks& hooks) {
  if (!hooks.allow_switch()) {
    res.status = 403;
    res.set_content(
        R"j({"error":{"message":"model switching is off (start the server with --allow-switch)","type":"invalid_request_error"}})j",
        "application/json");
    return;
  }
  if (hooks.switching()) {
    res.status = 503;
    res.set_header("Retry-After", std::to_string(hooks.retry_after_s()));
    res.set_content(R"({"error":{"message":"another model switch is in progress","type":"server_error"}})",
                    "application/json");
    return;
  }

  SwitchRequest parsed;
  std::string parse_err;
  if (!parse_switch_request(req, &parsed, &parse_err)) {
    res.status = 400;
    nlohmann::json eb{{"error", {{"message", parse_err}, {"type", "invalid_request_error"}}}};
    res.set_content(eb.dump(), "application/json");
    return;
  }

  SwitchResult result;
  ModelRouteError err;
  if (!hooks.switch_to(parsed.model, parsed.local_only, &result, &err)) {
    const bool busy = err.code == ModelRouteErrorCode::Busy;
    res.status = busy ? 503 : 400;
    if (busy) res.set_header("Retry-After", std::to_string(err.retry_s));
    nlohmann::json eb{{"error",
                       {{"message", err.message.empty() ? "Failed to switch model" : err.message},
                        {"type", busy ? "server_error" : "invalid_request_error"}}}};
    res.set_content(eb.dump(), "application/json");
    return;
  }

  nlohmann::json j{
      {"status", "ok"},
      {"model", result.model},
      {"previous_model", result.previous_model},
      {"context_length", result.context_length},
      {"context_fit", result.context_fit},
      {"slots", result.slots},
  };
  res.set_content(j.dump(), "application/json");
}

inline void handle_model_unload(const httplib::Request&, httplib::Response& res, const ModelUnloadHooks& hooks) {
  if (!hooks.allow_switch()) {
    res.status = 403;
    res.set_content(
        R"j({"error":{"message":"model switching is off (start the server with --allow-switch)","type":"invalid_request_error"}})j",
        "application/json");
    return;
  }
  if (hooks.switching()) {
    res.status = 503;
    res.set_header("Retry-After", std::to_string(hooks.retry_after_s()));
    res.set_content(R"({"error":{"message":"another model load is in progress","type":"server_error"}})",
                    "application/json");
    return;
  }

  bool did_unload = false;
  std::string prev;
  ModelRouteError err;
  if (!hooks.unload(&did_unload, &prev, &err)) {
    const bool busy = err.code == ModelRouteErrorCode::Busy;
    res.status = busy ? 503 : 400;
    if (busy) res.set_header("Retry-After", std::to_string(err.retry_s));
    nlohmann::json eb{{"error",
                       {{"message", err.message.empty() ? "Failed to unload model" : err.message},
                        {"type", busy ? "server_error" : "invalid_request_error"}}}};
    res.set_content(eb.dump(), "application/json");
    return;
  }

  nlohmann::json j{
      {"status", "ok"},
      {"unloaded", did_unload},
      {"previous_model", did_unload ? nlohmann::json(prev) : nlohmann::json(nullptr)},
  };
  res.set_content(j.dump(), "application/json");
}

}  // namespace ni::server
