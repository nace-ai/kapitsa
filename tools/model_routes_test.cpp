// HTTP route tests for POST /v1/models/switch (including local_only) and POST /v1/models/unload.
// Runs the production handlers in src/server/model_routes.h on a stand-in httplib server. No model, no GPU.
//   model_routes_test     exit status 1 if any check fails
#include "server/model_routes.h"

#include <httplib/httplib.h>
#include <nlohmann/json.hpp>

#include <atomic>
#include <cstdio>
#include <set>
#include <string>
#include <thread>

using namespace ni;
using json = nlohmann::json;

namespace {

int fails = 0, passes = 0;

void check(bool ok, const std::string& name, const std::string& detail = "") {
  if (ok) {
    ++passes;
    printf("ok   %s\n", name.c_str());
  } else {
    ++fails;
    printf("FAIL %s%s%s\n", name.c_str(), detail.empty() ? "" : ": ", detail.c_str());
  }
}

std::string describe(const httplib::Result& r) {
  return r ? std::to_string(r->status) + " " + r->body : std::string("no reply");
}

struct FakeState {
  bool allow_switch = false;
  bool switching = false;
  int retry_after = 2;
  bool force_unload_busy = false;
  bool force_switch_busy = false;
  bool loaded = true;
  std::string current_model = "qwen3-4b";
  std::set<std::string> local_models = {"qwen3-4b", "qwen3-9b"};
  bool last_local_only = false;
  int unload_calls = 0;
  int switch_calls = 0;
};

}  // namespace

int main() {
  FakeState st;
  httplib::Server srv;

  srv.Post("/v1/models/switch", [&st](const httplib::Request& req, httplib::Response& res) {
    server::handle_model_switch(req, res, {
      .allow_switch = [&st] { return st.allow_switch; },
      .switching = [&st] { return st.switching; },
      .retry_after_s = [&st] { return st.retry_after; },
      .switch_to = [&st](const std::string& target, bool local_only, server::SwitchResult* out,
                         server::ModelRouteError* err) {
        ++st.switch_calls;
        st.last_local_only = local_only;
        if (st.force_switch_busy) {
          if (err) *err = {server::ModelRouteErrorCode::Busy, "another model switch is in progress", 30};
          return false;
        }
        if (local_only && st.local_models.count(target) == 0) {
          if (err) {
            *err = {server::ModelRouteErrorCode::Invalid,
                    "Model '" + target + "' is not downloaded locally and local_only is true", 30};
          }
          return false;
        }
        const std::string prev = st.current_model;
        st.current_model = target;
        st.loaded = true;
        if (out) *out = {target, prev, 32768, 32768, 2};
        return true;
      },
    });
  });

  srv.Post("/v1/models/unload", [&st](const httplib::Request& req, httplib::Response& res) {
    server::handle_model_unload(req, res, {
      .allow_switch = [&st] { return st.allow_switch; },
      .switching = [&st] { return st.switching; },
      .retry_after_s = [&st] { return st.retry_after; },
      .unload = [&st](bool* unloaded_out, std::string* prev_out, server::ModelRouteError* err) {
        ++st.unload_calls;
        if (st.force_unload_busy) {
          if (err) *err = {server::ModelRouteErrorCode::Busy, "another model load is in progress", 2};
          return false;
        }
        if (!st.loaded) {
          if (unloaded_out) *unloaded_out = false;
          if (prev_out) prev_out->clear();
          return true;
        }
        const std::string prev = st.current_model;
        st.loaded = false;
        if (unloaded_out) *unloaded_out = true;
        if (prev_out) *prev_out = prev;
        return true;
      },
    });
  });

  const int port = srv.bind_to_any_port("127.0.0.1");
  std::thread th([&] { srv.listen_after_bind(); });
  httplib::Client cli("127.0.0.1", port);

  // 1. Gate: --allow-switch off -> 403 on both endpoints
  {
    auto r = cli.Post("/v1/models/unload", "", "application/json");
    check(r && r->status == 403 && st.unload_calls == 0, "unload returns 403 when --allow-switch is off", describe(r));
    auto r2 = cli.Post("/v1/models/switch", R"({"model":"qwen3-9b"})", "application/json");
    check(r2 && r2->status == 403 && st.switch_calls == 0, "switch returns 403 when --allow-switch is off",
          describe(r2));
  }

  st.allow_switch = true;

  // 2. Busy while switching -> 503 with Retry-After on both endpoints
  {
    st.switching = true;
    st.retry_after = 2;
    auto r = cli.Post("/v1/models/unload", "", "application/json");
    check(r && r->status == 503 && r->get_header_value("Retry-After") == "2" && st.unload_calls == 0,
          "unload returns 503 + Retry-After while switching", describe(r));
    auto r2 = cli.Post("/v1/models/switch", R"({"model":"qwen3-9b"})", "application/json");
    check(r2 && r2->status == 503 && r2->get_header_value("Retry-After") == "2" && st.switch_calls == 0,
          "switch returns 503 + Retry-After while switching", describe(r2));
    st.switching = false;
  }

  // 3. Explicit unload releases loaded model and reports previous_model
  {
    auto r = cli.Post("/v1/models/unload", "", "application/json");
    const json j = r ? json::parse(r->body, nullptr, false) : json();
    check(r && r->status == 200 && j.value("status", "") == "ok" && j.value("unloaded", false) == true &&
              j.value("previous_model", "") == "qwen3-4b" && !st.loaded,
          "unload releases loaded model and returns previous_model", describe(r));
  }

  // 4. Repeated unload is idempotent (unloaded: false, previous_model: null)
  {
    auto r = cli.Post("/v1/models/unload", "", "application/json");
    const json j = r ? json::parse(r->body, nullptr, false) : json();
    check(r && r->status == 200 && j.value("status", "") == "ok" && j.contains("unloaded") &&
              j["unloaded"] == false && j.contains("previous_model") && j["previous_model"].is_null(),
          "unload is idempotent when already unloaded", describe(r));
  }

  // 5. Unload returning Busy -> 503 + Retry-After
  {
    st.force_unload_busy = true;
    auto r = cli.Post("/v1/models/unload", "", "application/json");
    check(r && r->status == 503 && r->get_header_value("Retry-After") == "2",
          "unload Busy error maps to 503 + Retry-After", describe(r));
    st.force_unload_busy = false;
  }

  // 6. Switch parameter validation
  {
    auto r1 = cli.Post("/v1/models/switch", "{}", "application/json");
    check(r1 && r1->status == 400, "switch without model returns 400", describe(r1));
    auto r2 = cli.Post("/v1/models/switch", R"({"model":123})", "application/json");
    check(r2 && r2->status == 400, "switch with non-string model returns 400", describe(r2));
    auto r3 = cli.Post("/v1/models/switch", R"({"model":"qwen3-9b","local_only":"yes"})", "application/json");
    check(r3 && r3->status == 400, "switch with string local_only returns 400", describe(r3));
    auto r4 = cli.Post("/v1/models/switch", R"({"model":"qwen3-9b","local_only":1})", "application/json");
    check(r4 && r4->status == 400, "switch with integer local_only returns 400", describe(r4));
  }

  // 7. Switch with local_only: true on a downloaded model succeeds
  {
    auto r = cli.Post("/v1/models/switch", R"({"model":"qwen3-9b","local_only":true})", "application/json");
    const json j = r ? json::parse(r->body, nullptr, false) : json();
    check(r && r->status == 200 && st.last_local_only && j.value("status", "") == "ok" &&
              j.value("model", "") == "qwen3-9b" && j.value("previous_model", "") == "qwen3-4b" && st.loaded,
          "switch with local_only:true succeeds for downloaded model", describe(r));
  }

  // 8. Switch with local_only: true on an undownloaded model returns 400 without disrupting active model
  {
    auto r = cli.Post("/v1/models/switch", R"({"model":"qwen3-72b","local_only":true})", "application/json");
    const json j = r ? json::parse(r->body, nullptr, false) : json();
    check(r && r->status == 400 && st.last_local_only && st.current_model == "qwen3-9b" && st.loaded &&
              j.contains("error") && j["error"].value("type", "") == "invalid_request_error",
          "switch with local_only:true rejects undownloaded model with 400 and keeps active model", describe(r));
  }

  // 9. Switch without local_only defaults to false (allows download/switch)
  {
    auto r = cli.Post("/v1/models/switch", R"({"model":"qwen3-72b"})", "application/json");
    const json j = r ? json::parse(r->body, nullptr, false) : json();
    check(r && r->status == 200 && !st.last_local_only && j.value("model", "") == "qwen3-72b",
          "switch omitting local_only defaults to false", describe(r));
  }

  // 10. Query-param fallback still works with local_only=false
  {
    auto r = cli.Post("/v1/models/switch?model=qwen3-4b", "", "text/plain");
    check(r && r->status == 200 && !st.last_local_only && st.current_model == "qwen3-4b",
          "switch query-param fallback works with local_only=false", describe(r));
  }

  // 11. Switch returning Busy -> 503 + Retry-After
  {
    st.force_switch_busy = true;
    auto r = cli.Post("/v1/models/switch", R"({"model":"qwen3-9b","local_only":true})", "application/json");
    check(r && r->status == 503 && r->get_header_value("Retry-After") == "30",
          "switch Busy error maps to 503 + Retry-After", describe(r));
    st.force_switch_busy = false;
  }

  srv.stop();
  th.join();
  printf("%d passed, %d failed\n", passes, fails);
  return fails ? 1 : 0;
}
