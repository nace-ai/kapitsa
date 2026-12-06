// `kapitsa import` attaches the catalog's drafter to a GGUF import of a known shape (#364, #967).
//   drafter_attach_test        CPU, offline: which shape gets which drafter, and a folder that has one (or an unknown
//                              shape) is left alone
//   drafter_attach_test --net  also fetches the Qwen3.5-4B drafter (1.3 GB) into a temp folder, checks the files and
//                              the manifest, and that a second call fetches nothing
#include "hub/hub.h"
#include "server/picker.h"

#include <fcntl.h>
#include <sys/file.h>
#include <sys/stat.h>
#include <unistd.h>

#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <string>
#include <thread>
#include <vector>

using namespace ni;

static int g_fail = 0;
static void check(bool ok, const std::string& what) {
  std::printf("%s %s\n", ok ? "ok  " : "FAIL", what.c_str());
  if (!ok) ++g_fail;
}
static void write(const std::string& p, const std::string& s) { std::ofstream(p) << s; }
static bool exists(const std::string& p) {
  struct stat st;
  return stat(p.c_str(), &st) == 0;
}

static void check_refresh_guards(const std::string& root) {
  namespace fs = std::filesystem;
  auto throws_hub = [](auto fn) { try { fn(); return false; } catch (const hub::Error&) { return true; } };
  // 1. Pure manifest identity check: only an unpinned Hub manifest for the same repo may refresh.
  const std::string f = R"(,"files":[{"path":"config.json","size":2}]})";
  const std::string valid_m = R"({"repo":"test/resume","revision":"main","commit":"abc")" + f;
  const std::string gguf_m = R"({"repo":"","revision":"","commit":"","variant":"gguf","gguf":{"retained":true})" + f;
  check(hub::manifest_matches_unpinned_repo(valid_m, "test/resume") &&
        hub::manifest_matches_unpinned_repo(R"({"repo":"Test/Resume","revision":"main","commit":"abc")" + f, "test/resume"),
        "manifest_matches_unpinned_repo accepts matching unpinned Hub manifests");
  for (const std::string bad : {gguf_m, R"({"repo":"test/resume","revision":"main","commit":"abc","gguf":{"retained":true})" + f,
                                R"({"repo":"test/resume","revision":"main","commit":"abc","variant":"4bit"})" + f,
                                R"({"repo":"other/resume","revision":"main","commit":"abc")" + f,
                                R"({"repo":"test/resume","revision":"refs/pr/1","commit":"abc")" + f, std::string("{}")})
    check(!hub::manifest_matches_unpinned_repo(bad, "test/resume"), "manifest_matches_unpinned_repo rejects non-matching manifest");
  // 2. Real metadata dirs under resolved store; symlinked models/ works, redirected parents throw before cleanup.
  const fs::path home = fs::path(root) / "guard-home", real_m = fs::path(root) / "guard-real", decoy = fs::path(root) / "guard-empty";
  fs::create_directories(home); fs::create_directories(real_m); fs::create_directories(decoy);
  fs::create_directory_symlink(real_m, home / "models");
  setenv("KAPITSA_HOME", home.c_str(), 1);
  const std::string slot = (home / "models/test--resume").string();
  check(hub::refresh_stage(slot) == (fs::canonical(real_m) / ".kapitsa-hub/stages/test--resume").string() &&
        hub::refresh_lock_path(slot) == (fs::canonical(real_m) / ".kapitsa-hub/locks/test--resume").string(),
        "symlinked models/ resolves metadata under the target volume");
  for (const std::string rel : {".kapitsa-hub", ".kapitsa-hub/stages", ".kapitsa-hub/locks"}) {
    if (rel != ".kapitsa-hub") fs::create_directories(real_m / ".kapitsa-hub");
    fs::create_directory_symlink(decoy, real_m / rel);
    check(throws_hub([&] { (void)hub::refresh_stage(slot); }) && throws_hub([&] { (void)hub::refresh_lock_path(slot); }),
          "redirected " + rel + " symlink is refused before any cleanup");
    fs::remove(real_m / rel);
  }
  // 3. Picker removal delegates to injected remover with strict store filtering and error isolation (recording fake deleter).
  const std::string mdir = hub::models_dir();
  std::vector<std::string> calls, errs, dels;
  const bool any = ui::remove_make_room_targets(
      {{"a", mdir + "/a", 10, true}, {"cur", mdir + "/cur", 20, true}, {"u", mdir + "/u", 30, false},
       {"out", root + "/out", 40, true}, {"nest", mdir + "/.kapitsa-hub/stages", 50, true},
       {"locked", mdir + "/locked", 60, true}, {"b", mdir + "/b", 70, true}},
      mdir, mdir + "/cur",
      [&](const hub::ModelRef& r) -> std::optional<uint64_t> { calls.push_back(r.name); if (r.name == "locked") throw hub::Error("busy"); return 1024; },
      [&](const ui::MakeRoomTarget& r, const std::string& e) { errs.push_back(r.name + ":" + e); },
      [&](const ui::MakeRoomTarget& r, uint64_t freed) { dels.push_back(r.name + ":" + std::to_string(freed)); });
  check(any && calls == std::vector<std::string>{"a", "locked", "b"} && errs == std::vector<std::string>{"locked:busy"} &&
        dels == std::vector<std::string>{"a:1024", "b:1024"}, "remove_make_room_targets routes selected store entries and isolates errors");
  // 4. Harmless RevisionLock shared/exclusive synchronization + ensure() refusal/handoff.
  auto try_ex = [](const std::string& p) { const int fd = open(p.c_str(), O_RDWR | O_CLOEXEC); if (fd < 0) return false; const bool ok = flock(fd, LOCK_EX | LOCK_NB) == 0; close(fd); return ok; };
  hub::RevisionLock r1 = hub::lock_revision(slot);
  bool r2_ok = false;
  std::thread([&] { r2_ok = hub::lock_revision(slot).locked(); }).join();
  const std::string lpath = hub::refresh_lock_path(slot);
  hub::ModelRef rm_ref; rm_ref.kind = hub::ModelRef::kLocal; rm_ref.dir = slot;
  const bool blocked = !try_ex(lpath) && throws_hub([&] { (void)hub::remove_download(rm_ref); });
  r1.release();
  check(r2_ok && blocked && try_ex(lpath), "RevisionLock allows concurrent readers, blocks exclusive writer/rm until released");
  fs::create_directories(fs::path(slot) / ".kapitsa"); write(slot + "/config.json", "{}"); write(slot + "/.kapitsa/manifest.json", gguf_m);
  const hub::ModelRef repo_ref = hub::resolve("test/resume");
  hub::PullOptions po; hub::RevisionLock handoff; po.revision_lock = &handoff; po.progress = false;
  check(!hub::is_current(repo_ref) && throws_hub([&] { (void)hub::ensure(repo_ref, po); }) && !handoff.locked() && exists(slot + "/config.json"),
        "ensure refuses to replace a complete GGUF-format install in an unpinned repo slot");
  write(slot + "/.kapitsa/manifest.json", valid_m);
  check(hub::is_current(repo_ref) && hub::ensure(repo_ref, po) == slot && handoff.locked() && !try_ex(lpath),
        "offline ensure reuses verified unpinned manifest and atomically hands off shared RevisionLock");
  handoff.release();
  check(try_ex(lpath), "releasing handed-off RevisionLock allows exclusive writer again");
  unsetenv("KAPITSA_HOME");
}

int main(int argc, char** argv) {
  const bool net = argc > 1 && !strcmp(argv[1], "--net");
  // Offline mode must never download: a point of the hub's fetch at a dead local address makes any fetch fail at once
  // (a missed case in this file once started a 3.8 GB download). --net leaves the network alone.
  if (!net) {
    setenv("HF_ENDPOINT", "http://127.0.0.1:9", 1);
    setenv("HF_HUB_OFFLINE", "1", 1);
  }
  auto repo = [](int h, int l) -> std::string {
    const hub::Companion* c = hub::drafter_for_shape(h, l);
    return c ? c->repo : "";
  };
  check(repo(5120, 64) == "nace-ai/Qwen3.8-27B-DFlash2-Kapitsa", "27B shape (5120, 64 layers): the 27B DFlash2 drafter");
  check(repo(2048, 40) == "incoai/Qwen3.6-35B-A3B-DFlash2", "35B-A3B shape (2048, 40): the 35B DFlash2 drafter");
  check(repo(2560, 32) == "z-lab/Qwen3.5-4B-DFlash", "4B shape (2560, 32): the 4B DFlash drafter");
  check(repo(4096, 32) == "z-lab/Qwen3.5-9B-DFlash", "9B shape (4096, 32): the 9B DFlash drafter");
  // Ornith-1.5-35B-A3B is 2048-wide with 40 layers, exactly the 35B-A3B's shape: the by-shape table answers one repo
  // for both, so what tells them apart is the catalog entry's own companion. Ornith's names its drafter; the 35B's row
  // still names its own, so neither shape borrows the other's drafter.
  {
    check(repo(2048, 40) == "incoai/Qwen3.6-35B-A3B-DFlash2",
          "the 35B shape keeps its own drafter, not the later entry's for the same shape");
    const hub::CatalogModel* m = hub::find_model("ornith");
    const hub::Variant* v = m ? m->variant() : nullptr;
    std::string d;
    if (v)
      for (const hub::Companion& c : v->companions)
        if (c.drafter()) d = c.repo;
    check(d == "jzinno/Ornith-1.5-35B-A3B-DFlash2", "`--model ornith` names Ornith's DFlash2 drafter");
  }
  check(repo(5120, 62).empty() && repo(1024, 24).empty(), "an unknown shape gets none");

  char tmpl[] = "/tmp/drafter_attach_XXXXXX";
  const std::string root = mkdtemp(tmpl);
  auto folder = [&](const std::string& name, int h, int l) {
    const std::string d = root + "/" + name;
    mkdir(d.c_str(), 0755);
    write(d + "/config.json", "{\"hidden_size\": " + std::to_string(h) + ", \"num_hidden_layers\": " + std::to_string(l) + "}");
    return d;
  };
  const std::string unknown = folder("unknown", 1024, 24);
  check(hub::fetch_drafter(unknown, false).empty() && !exists(unknown + "/dflash2"), "an unknown shape: nothing fetched");
  const std::string has = folder("has", 5120, 64);
  mkdir((has + "/dflash2").c_str(), 0755);
  write(has + "/dflash2/model.safetensors", "x");  // its weights: an installed drafter (a folder without them is resumed)
  check(hub::fetch_drafter(has, false).empty() && !exists(has + "/dflash2/config.json"), "a folder with dflash2/ and weights: left alone");
  // a stopped download leaves config.json in dflash2/: that is not an installed drafter, the next fetch resumes it
  const std::string partial = folder("partial", 5120, 64);
  mkdir((partial + "/dflash2").c_str(), 0755);
  write(partial + "/dflash2/config.json", "{}");
  check(!hub::drafter_installed(partial), "dflash2/ with config.json alone: not an installed drafter (resumes)");
  write(partial + "/dflash2/model.safetensors", "x");
  check(hub::drafter_installed(partial), "dflash2/ with its weights: installed");
  // --no-drafter is remembered in the manifest; a plain import clears it
  const std::string declined = folder("declined", 5120, 64);
  mkdir((declined + "/.kapitsa").c_str(), 0755);
  write(declined + "/.kapitsa/manifest.json", "{\"files\": [], \"companions\": [], \"total_bytes\": 7}");
  check(!hub::drafter_declined(declined), "a fresh manifest: the drafter is not declined");
  hub::set_drafter_declined(declined, true);
  check(hub::drafter_declined(declined), "--no-drafter is remembered");
  hub::set_drafter_declined(declined, false);
  check(!hub::drafter_declined(declined), "a plain import clears it");
  const std::string nocfg = root + "/nocfg";
  mkdir(nocfg.c_str(), 0755);
  check(hub::fetch_drafter(nocfg, false).empty(), "a folder with no config.json: nothing");
  check_refresh_guards(root);

  if (net) {
    const std::string d = folder("four", 2560, 32);
    mkdir((d + "/.kapitsa").c_str(), 0755);
    write(d + "/.kapitsa/manifest.json", "{\"files\": [], \"companions\": [], \"total_bytes\": 100}");
    const std::string got = hub::fetch_drafter(d, true);
    check(got == "Qwen3.5-4B-DFlash", "4B shape: fetched " + got);
    struct stat st;
    check(stat((d + "/dflash2/model.safetensors").c_str(), &st) == 0 && st.st_size > 1000000000, "dflash2/model.safetensors is there");
    check(exists(d + "/dflash2/config.json") && !exists(d + "/.kapitsa/parts/dflash2/model.safetensors.part"), "config.json there, no part left");
    check(hub::fetch_drafter(d, false).empty(), "a second call fetches nothing");
    auto manifest = [&] { std::ifstream f(d + "/.kapitsa/manifest.json"); return std::string((std::istreambuf_iterator<char>(f)), {}); };
    auto count = [](const std::string& h, const std::string& n) { size_t c = 0; for (size_t p = 0; (p = h.find(n, p)) != std::string::npos; p += n.size()) ++c; return c; };
    check(count(manifest(), "\"companions\"") == 1 && count(manifest(), "Qwen3.5-4B-DFlash") == 1, "the manifest lists the drafter once as a companion");
    check(hub::is_complete(d), "the drafter is not in \"files\": is_complete() ignores it");
    // deleting dflash2/ (disk cleanup) and fetching again: still one companion entry, bytes not counted twice
    std::system(("rm -rf '" + d + "/dflash2'").c_str());
    check(hub::is_complete(d), "a folder without its drafter is still a complete import");
    check(hub::fetch_drafter(d, false) == "Qwen3.5-4B-DFlash", "fetched again after the folder was deleted");
    check(count(manifest(), "Qwen3.5-4B-DFlash") == 1, "still one companion entry");
    const std::string tb = manifest().substr(manifest().find("\"total_bytes\":"));
    check(atoll(tb.c_str() + tb.find(':') + 1) > 1000000000 && atoll(tb.c_str() + tb.find(':') + 1) < 2000000000, "total_bytes counts the drafter once (100 + about 1.3 GB, not twice)");
  }
  std::string rm = "rm -rf " + root;
  if (root.rfind("/tmp/drafter_attach_", 0) == 0) std::system(rm.c_str());
  std::printf("%s\n", g_fail ? "FAILED" : "all ok");
  return g_fail ? 1 : 0;
}
