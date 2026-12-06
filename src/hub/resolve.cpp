// What --model names (catalog names with an optional variant, Hugging Face repos, folders) and where models live.
#include "hub/hub.h"
#include "util/json_file.h"

#include <pwd.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <cctype>
#include <cerrno>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <strings.h>

namespace ni::hub {

static std::string lower(std::string s) {
  for (auto& ch : s) ch = char(std::tolower(static_cast<unsigned char>(ch)));
  return s;
}

// Variants renamed on 13 Nov 2026 (#530): the old names still select them, in saved configs and scripts. Not listed.
static const char* const kRenamed[][2] = {{"kquant", "q4"}, {"kquant5", "q5"}};

std::string current_variant_name(const std::string& v) {
  for (const auto& r : kRenamed)
    if (v == r[0]) return r[1];
  return v;
}

std::string legacy_dir_name(const CatalogModel& m, const Variant& v) {
  for (const auto& r : kRenamed)
    if (v.name == r[1]) return m.name + "-" + r[0];
  return "";
}

const Variant* CatalogModel::variant(const std::string& v) const {
  const std::string want = current_variant_name(v.empty() ? default_variant : lower(v));
  for (const auto& x : variants)
    if (x.name == want) return &x;
  return nullptr;
}

const CatalogModel* find_model(const std::string& name) {
  const std::string n = lower(name);
  for (const auto& m : catalog()) {
    if (n == m.name) return &m;
    for (const auto& a : m.aliases)
      if (n == a) return &m;
  }
  return nullptr;
}

const Variant* find_variant_by_repo(const std::string& repo, const std::string& revision, const CatalogModel** model) {
  const std::string r = lower(repo);
  for (const auto& m : catalog())
    for (const auto& v : m.variants)
      if (lower(v.repo) == r && (revision.empty() || revision == v.revision)) {
        if (model) *model = &m;
        return &v;
      }
  return nullptr;
}

std::string short_name(const CatalogModel& m) {
  std::string s = m.name;
  for (const auto& a : m.aliases)
    if (a.size() < s.size()) s = a;
  return s;
}

std::string full_name(const CatalogModel& m, const Variant& v) { return m.name + ":" + v.name; }

std::string short_name(const CatalogModel& m, const Variant& v) {
  return v.name == m.default_variant ? short_name(m) : short_name(m) + ":" + v.name;
}

static std::string user_home() {
  if (const char* h = getenv("HOME"); h && *h) return h;
  if (const passwd* pw = getpwuid(getuid()); pw && pw->pw_dir) return pw->pw_dir;
  return "/tmp";
}

static std::string expand(const std::string& p) {
  if (p == "~") return user_home();
  if (p.rfind("~/", 0) == 0) return user_home() + p.substr(1);
  return p;
}

std::string home_dir() {
  if (const char* h = getenv("KAPITSA_HOME"); h && *h) {
    std::string d = expand(h);
    while (d.size() > 1 && d.back() == '/') d.pop_back();
    return d;
  }
  return user_home() + "/.cache/kapitsa";
}

std::string models_dir() { return home_dir() + "/models"; }

std::string tilde(const std::string& path) {
  const std::string h = user_home();
  if (path.size() >= h.size() && path.compare(0, h.size(), h) == 0 && (path.size() == h.size() || path[h.size()] == '/'))
    return "~" + path.substr(h.size());
  return path;
}

static bool is_dir(const std::string& p) {
  struct stat st;
  return stat(p.c_str(), &st) == 0 && S_ISDIR(st.st_mode);
}

// Older folders flattened a slash to a dash. Use one only when its manifest identifies this revision.
static std::string repo_cache_dir(const std::string& folder, const std::string& repo, const std::string& rev) {
  if (rev.empty()) return folder;
  if (rev.find_first_of("/-") == std::string::npos) return folder + "@" + rev;
  std::string dir = folder + "@";
  for (char c : rev) {
    if (c == '/') dir += "%2F";
    else if (c == '-') dir += "%2D";
    else dir += c;
  }
  if (is_dir(dir)) return dir;
  std::string flat = rev;
  std::replace(flat.begin(), flat.end(), '/', '-');
  const std::string old = folder + "@" + flat;
  const auto m = json_file(old + "/.kapitsa/manifest.json");
  if (m && m->contains("repo") && m->at("repo") == repo && m->contains("revision") && m->at("revision") == rev)
    return old;
  return dir;
}

// "org/name" or "org/name@revision" (also https://huggingface.co/org/name): false if `s` is not that shape.
static bool parse_repo(std::string s, std::string& repo, std::string& rev) {
  for (const char* p : {"https://huggingface.co/", "http://huggingface.co/", "huggingface.co/", "hf.co/"})
    if (s.rfind(p, 0) == 0) s = s.substr(strlen(p));
  const size_t at = s.find('@');
  std::string r = at == std::string::npos ? s : s.substr(0, at);
  rev = at == std::string::npos ? "" : s.substr(at + 1);
  while (!r.empty() && r.back() == '/') r.pop_back();
  const size_t slash = r.find('/');
  if (slash == std::string::npos || slash == 0 || slash + 1 >= r.size() || r.find('/', slash + 1) != std::string::npos)
    return false;
  auto ok = [](char ch) { return std::isalnum(static_cast<unsigned char>(ch)) || ch == '-' || ch == '_' || ch == '.'; };
  for (size_t i = 0; i < r.size(); ++i)
    if (i != slash && !ok(r[i])) return false;
  if (r[0] == '.' || r[slash + 1] == '.') return false;
  if (at != std::string::npos) {
    if (rev.empty()) return false;
    for (char ch : rev)
      if (!ok(ch) && ch != '/') return false;
  }
  repo = r;
  return true;
}

static std::string choices() {
  std::string s;
  for (const auto& m : catalog()) {
    if (!s.empty()) s += ", ";
    s += m.name + " (" + short_name(m) + ")";
  }
  return s;
}

static std::string variants_of(const CatalogModel& m) {
  std::string s;
  for (const auto& v : m.variants) s += (s.empty() ? "" : ", ") + v.name + (v.name == m.default_variant ? " (the default)" : "");
  return s;
}

static ModelRef catalog_ref(const CatalogModel& m, const Variant& v) {
  ModelRef r;
  r.kind = ModelRef::kCatalog;
  r.model = &m;
  r.variant = &v;
  r.repo = v.repo;
  r.revision = v.revision;
  r.name = full_name(m, v);
  r.id = v.name == m.default_variant ? m.name : full_name(m, v);
  r.dir = models_dir() + "/" + m.name + "-" + v.name;
  // a pack downloaded under the old variant name is read where it is (never renamed or moved), so it is not downloaded again
  const std::string was = legacy_dir_name(m, v);
  if (!was.empty() && !is_dir(r.dir) && is_dir(models_dir() + "/" + was)) r.dir = models_dir() + "/" + was;
  return r;
}

// A combined Nace repo, `org/name[/folder][@revision]` (Hugging Face URL prefixes too): the catalog variant pinning
// the same pack, or nullptr when `arg` names no combined repo. A folder or revision it does not pin is refused, so the
// id never becomes a plain download without the variant's drafter and MTP head (#1210).
static const Variant* combined_variant(std::string s, const CatalogModel** model) {
  for (const char* p : {"https://huggingface.co/", "http://huggingface.co/", "huggingface.co/", "hf.co/"})
    if (s.rfind(p, 0) == 0) s = s.substr(strlen(p));
  const size_t at = s.find('@');
  const std::string rev = at == std::string::npos ? "" : s.substr(at + 1);
  std::string path = at == std::string::npos ? s : s.substr(0, at);
  while (!path.empty() && path.back() == '/') path.pop_back();
  const size_t slash = path.find('/');
  if (slash == std::string::npos) return nullptr;
  const size_t second = path.find('/', slash + 1);
  const std::string repo = lower(path.substr(0, second));
  const std::string folder = second == std::string::npos ? "" : path.substr(second + 1);
  const CombinedPack* hit = nullptr;
  bool known = false;
  for (const auto& c : combined_packs()) {
    if (lower(c.repo) != repo) continue;
    known = true;
    // no folder: the repo's root row, else its Q4 pack
    if (!hit && (folder.empty() ? c.folder.empty() || c.folder == "Q4" : lower(c.folder) == lower(folder))) hit = &c;
    if (folder.empty() && c.folder.empty()) hit = &c;
  }
  if (!known) return nullptr;
  if (!hit)
    throw Error(path.substr(0, second) + " has no pack in folder \"" + folder + "\" that Kapitsa pins. Use a catalog name (" +
                choices() + ").");
  const Variant* v = find_variant_by_repo(hit->pinned_repo, "", model);
  if (!v) throw Error("internal: no catalog variant pins " + hit->pinned_repo);
  // the revision the variant downloads is the repo's own too, when the variant's repo is this one
  if (!rev.empty() && rev != hit->revision && !(lower(v->repo) == repo && rev == v->revision))
    throw Error(s + ": Kapitsa pins this pack at " + hit->revision + ". Use the repo without a revision, or a catalog name.");
  return v;
}

std::string refresh_meta_dir() { return models_dir() + "/.kapitsa-hub"; }
std::string refresh_lock_dir() { return refresh_meta_dir() + "/locks"; }
std::string refresh_stages_dir() { return refresh_meta_dir() + "/stages"; }

static bool same_path_or_entry(const std::filesystem::path& a, const std::filesystem::path& b) {
  std::error_code ec, ec1, ec2;
  if (std::filesystem::equivalent(a, b, ec)) return true;
  const auto ca = std::filesystem::weakly_canonical(a, ec1), cb = std::filesystem::weakly_canonical(b, ec2);
  return !ec1 && !ec2 && !ca.empty() && ca == cb;
}

static bool is_under_path(const std::filesystem::path& candidate, const std::filesystem::path& dir) {
  for (auto cur = candidate; !cur.empty(); cur = cur.parent_path()) {
    if (same_path_or_entry(cur, dir)) return true;
    if (cur == cur.parent_path()) break;
  }
  return false;
}

// Resolve models_dir() once (preserving a symlinked models/ root) and verify .kapitsa-hub/{locks,stages} are real dirs.
static std::filesystem::path resolved_store_dir(dev_t* dev_out, bool* have_dev) {
  namespace fs = std::filesystem;
  const fs::path store(models_dir());
  struct stat lst {}, st {};
  std::error_code ec;
  if (lstat(store.c_str(), &lst) == 0) {
    if (stat(store.c_str(), &st) != 0 || !S_ISDIR(st.st_mode))
      throw Error("Refusing to use non-directory model store " + tilde(store.string()) + ".");
    const fs::path real = fs::canonical(store, ec);
    if (ec || real.empty()) throw Error("Can't resolve model store " + tilde(store.string()) + ": " + ec.message() + ".");
    *dev_out = st.st_dev; *have_dev = true;
    return real;
  }
  if (errno != ENOENT) throw Error("Can't inspect model store " + tilde(store.string()) + ": " + strerror(errno) + ".");
  *have_dev = false;
  const fs::path real = fs::weakly_canonical(store, ec);
  if (ec || real.empty()) throw Error("Can't resolve model store " + tilde(store.string()) + ": " + ec.message() + ".");
  return real;
}

static void require_owned_metadata_dir(const std::filesystem::path& dir, dev_t store_dev, bool have_store_dev) {
  struct stat st {};
  if (lstat(dir.c_str(), &st) != 0) {
    if (errno == ENOENT) return;
    throw Error("Refusing to use Kapitsa metadata path " + tilde(dir.string()) + ": " + strerror(errno) + ".");
  }
  std::error_code ec;
  if (!S_ISDIR(st.st_mode) || (have_store_dev && st.st_dev != store_dev) || std::filesystem::canonical(dir, ec) != dir || ec)
    throw Error("Refusing to use redirected or foreign Kapitsa metadata path " + tilde(dir.string()) + ".");
}

static void refuse_reserved_path(const std::filesystem::path& candidate, bool allow_stage_child, bool allow_lock_child) {
  namespace fs = std::filesystem;
  const fs::path home(home_dir()), store(models_dir()), meta(refresh_meta_dir()), locks(refresh_lock_dir()), stages(refresh_stages_dir());
  auto reject = [&]() -> void {
    throw Error("Refusing to use reserved Kapitsa path " + tilde(candidate.string()) + " as a model or refresh stage.");
  };
  auto check_target = [&](const fs::path& t) {
    if (same_path_or_entry(t, home) || same_path_or_entry(t, store) || same_path_or_entry(t, meta) ||
        same_path_or_entry(t, locks) || same_path_or_entry(t, stages)) reject();
    if ((!allow_lock_child && is_under_path(t, locks)) || (!allow_stage_child && is_under_path(t, stages)) ||
        (!allow_stage_child && !allow_lock_child && is_under_path(t, meta))) reject();
  };
  std::error_code ec;
  if ((allow_stage_child || allow_lock_child) &&
      (fs::is_symlink(fs::symlink_status(candidate, ec)) || same_path_or_entry(locks, stages) ||
       same_path_or_entry(locks, meta) || same_path_or_entry(stages, meta) || same_path_or_entry(meta, store) ||
       same_path_or_entry(meta, home))) reject();
  check_target(candidate);
  if (const fs::path resolved = fs::weakly_canonical(candidate, ec); !ec) check_target(resolved);
}

static std::string store_slot_name(const std::string& dir) {
  std::string trimmed = dir;
  while (trimmed.size() > 1 && trimmed.back() == '/') trimmed.pop_back();
  const std::filesystem::path p(trimmed);
  refuse_reserved_path(p, false, false);
  const std::string name = p.filename().string();
  if (name.empty() || name == "." || name == ".." || name.front() == '.') return "";
  return same_path_or_entry(p.parent_path(), std::filesystem::path(models_dir())) ? name : "";
}

static std::filesystem::path verified_metadata_entry(const std::string& dir, const char* kind, bool expect_file) {
  const std::string name = store_slot_name(dir);
  if (name.empty()) return {};
  dev_t store_dev = 0; bool have_dev = false;
  const auto meta = resolved_store_dir(&store_dev, &have_dev) / ".kapitsa-hub";
  require_owned_metadata_dir(meta, store_dev, have_dev);
  require_owned_metadata_dir(meta / "locks", store_dev, have_dev);
  require_owned_metadata_dir(meta / "stages", store_dev, have_dev);
  const auto entry = meta / kind / name;
  struct stat st {};
  if (lstat(entry.c_str(), &st) == 0) {
    if ((expect_file ? !S_ISREG(st.st_mode) : S_ISLNK(st.st_mode)) || (have_dev && st.st_dev != store_dev))
      throw Error("Refusing to use redirected Kapitsa metadata entry " + tilde(entry.string()) + ".");
  } else if (errno != ENOENT) {
    throw Error("Refusing to use Kapitsa metadata entry " + tilde(entry.string()) + ": " + strerror(errno) + ".");
  }
  refuse_reserved_path(entry, !expect_file, expect_file);
  return entry;
}

std::string refresh_lock_path(const std::string& dir) { return verified_metadata_entry(dir, "locks", true).string(); }
std::string refresh_stage(const std::string& dir) { return verified_metadata_entry(dir, "stages", false).string(); }

ModelRef resolve(const std::string& arg0, bool for_removal) {
  std::string arg = arg0;
  while (!arg.empty() && std::isspace(static_cast<unsigned char>(arg.back()))) arg.pop_back();
  while (!arg.empty() && std::isspace(static_cast<unsigned char>(arg.front()))) arg.erase(arg.begin());
  if (arg.empty()) throw Error("No model given: one of " + choices() + ", a Hugging Face repo (org/name) or a folder.");
  ModelRef r;
  auto local = [&](const std::string& path) {
    r.kind = ModelRef::kLocal;
    r.dir = path;
    while (r.dir.size() > 1 && r.dir.back() == '/') r.dir.pop_back();
    r.name = r.dir;
    r.id = r.dir.substr(r.dir.find_last_of('/') + 1);
    return r;
  };
  auto local_exists = [&](const std::string& path) {
    if (is_dir(path)) return true;
    if (!for_removal) return false;
    const std::string stage = refresh_stage(path);
    return !stage.empty() && is_dir(stage);
  };
  const bool path_like = arg[0] == '/' || arg[0] == '~' || arg.rfind("./", 0) == 0 || arg.rfind("../", 0) == 0 ||
                         arg == "." || arg == "..";
  if (path_like) {
    const ModelRef folder = local(expand(arg));
    const std::string& p = folder.dir;
    if (local_exists(p)) return folder;
    if (p.size() > 5 && strcasecmp(p.c_str() + p.size() - 5, ".gguf") == 0 && access(p.c_str(), R_OK) == 0)
      throw Error(arg + " is a GGUF file: `kapitsa import " + arg + "` converts it into a model folder (kapitsa serve "
                  "--model " + arg + " converts it on first use).");
    throw Error("No folder at " + arg + ". A model is a folder, a name (" + choices() +
                ") or a Hugging Face repo (org/name).");
  }
  // <name>[:<variant>]
  const size_t colon = arg.rfind(':');
  const std::string base = colon == std::string::npos ? arg : arg.substr(0, colon);
  if (const CatalogModel* m = find_model(base)) {
    const std::string want = colon == std::string::npos ? "" : arg.substr(colon + 1);
    const Variant* v = m->variant(want);
    if (!v) throw Error(m->name + " has no variant \"" + want + "\". Its variants: " + variants_of(*m) + ".");
    ModelRef c = catalog_ref(*m, *v);
    c.variant_given = !want.empty();
    return c;
  }
  if (arg.find('/') != std::string::npos && is_dir(arg)) return local(arg);
  {
    const CatalogModel* m = nullptr;
    if (const Variant* v = combined_variant(arg, &m)) {  // with its companions
      ModelRef c = catalog_ref(*m, *v);
      c.variant_given = true;
      return c;
    }
  }
  std::string repo, rev;
  if (parse_repo(arg, repo, rev)) {
    const CatalogModel* m = nullptr;
    if (const Variant* v = find_variant_by_repo(repo, rev, &m)) {  // with its companions
      ModelRef c = catalog_ref(*m, *v);
      c.variant_given = true;
      return c;
    }
    r.kind = ModelRef::kRepo;
    r.repo = repo;
    r.revision = rev;
    r.name = rev.empty() ? repo : repo + "@" + rev;
    r.id = repo;
    std::string folder = repo.substr(0, repo.find('/')) + "--" + repo.substr(repo.find('/') + 1);
    r.dir = repo_cache_dir(models_dir() + "/" + folder, repo, rev);
    return r;
  }
  // a folder of the models dir by its name (kapitsa import's conversions)
  if (arg.find('/') == std::string::npos && arg[0] != '.' && local_exists(models_dir() + "/" + arg))
    return local(models_dir() + "/" + arg);
  if (is_dir(arg)) return local(arg);
  throw Error("Unknown model \"" + arg + "\". Choose " + choices() +
              ", a Hugging Face repo of a Qwen3.5-family MLX model (org/name), or a model folder.");
}

}  // namespace ni::hub
