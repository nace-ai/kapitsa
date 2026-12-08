// Model downloads: Hugging Face listing, reuse of files already on the Mac, parallel resumable range downloads,
// size + checksum verification, the MTP sidecar builder, GGUF variants' import, the manifest and the store listing
// (see hub.h).
//
// On disk, per model folder:
//   <dir>/<file>                           finished, verified files (companions in <dir>/<subdir>/)
//   <dir>/.kapitsa/parts/<file>.part       a file being downloaded, written at its byte offsets
//   <dir>/.kapitsa/parts/<file>.part.json  which byte ranges of the part are written (resume)
//   <dir>/.kapitsa/manifest.json           written last: the model is complete
// A GGUF variant's folder holds its .gguf file until the import replaces the folder with the conversion.
#include "gguf/gguf.h"
#include "gguf/import.h"
#include "hub/hub.h"
#include "hub/http.h"
#include "model/qwen4_config.h"
#include "util/fd.h"
#include "util/term.h"

#include <CommonCrypto/CommonDigest.h>
#include <nlohmann/json.hpp>

#include <copyfile.h>
#include <dirent.h>
#include <fcntl.h>
#include <pwd.h>
#include <signal.h>
#include <strings.h>
#include <sys/acl.h>
#include <sys/attr.h>
#include <sys/clonefile.h>
#include <sys/file.h>
#include <sys/mount.h>
#include <sys/stat.h>
#include <sys/xattr.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <deque>
#include <filesystem>
#include <regex>
#include <fstream>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <set>
#include <sstream>
#include <thread>
#include <type_traits>

#ifndef KAPITSA_VERSION
#define KAPITSA_VERSION "0.2.45"
#endif

namespace ni::hub {

using json = nlohmann::json;
using ojson = nlohmann::ordered_json;

namespace {

constexpr uint64_t kChunk = 64ull << 20;  // one range request; workers take the next one when done
constexpr uint64_t kTailChunk = 8ull << 20, kTail = 512ull << 20;  // the last 512 MB in 8 MB ranges: no lone tail
constexpr int kWorkers = 8;               // parallel connections (8 measured ~4x one stream on this network)
constexpr int kAttempts = 8;              // per range, with backoff up to 15 s, resuming where it stopped

std::atomic<bool> g_stop{false};  // Ctrl+C during a download
std::atomic<bool> g_stop_asked{false};  // stop_downloads(): this one stays, and every later download stops too

// ---------------------------------------------------------------- small helpers

std::string env_str(const char* k) {
  const char* v = getenv(k);
  return v && *v ? v : "";
}

std::string user_home() {
  if (const char* h = getenv("HOME"); h && *h) return h;
  if (const passwd* pw = getpwuid(getuid()); pw && pw->pw_dir) return pw->pw_dir;
  return "/tmp";
}

std::string trim(std::string s) {
  while (!s.empty() && std::isspace(static_cast<unsigned char>(s.back()))) s.pop_back();
  while (!s.empty() && std::isspace(static_cast<unsigned char>(s.front()))) s.erase(s.begin());
  return s;
}

std::string read_text(const std::string& p) {
  std::ifstream f(p, std::ios::binary);
  if (!f) return "";
  std::stringstream ss;
  ss << f.rdbuf();
  return ss.str();
}

bool file_size(const std::string& p, uint64_t& size) {
  struct stat st;
  if (stat(p.c_str(), &st) != 0 || !S_ISREG(st.st_mode)) return false;
  size = uint64_t(st.st_size);
  return true;
}

bool is_dir(const std::string& p) {
  struct stat st;
  return stat(p.c_str(), &st) == 0 && S_ISDIR(st.st_mode);
}

std::string dirname_of(const std::string& p) {
  const size_t s = p.find_last_of('/');
  return s == std::string::npos ? "." : s == 0 ? "/" : p.substr(0, s);
}

void mkdirs(const std::string& d) {
  if (d.empty() || is_dir(d)) return;
  mkdirs(dirname_of(d));
  if (mkdir(d.c_str(), 0755) != 0 && errno != EEXIST)
    throw Error("Can't create the folder " + tilde(d) + ": " + strerror(errno) + ".");
}

void write_atomic(const std::string& path, const std::string& data, const std::string& scratch = "") {
  mkdirs(dirname_of(path));
  const std::string tmp = scratch.empty() ? path + ".tmp" : scratch + "/write.tmp";
  {
    std::ofstream f(tmp, std::ios::binary | std::ios::trunc);
    f << data;
    if (!f) throw Error("Can't write " + tilde(path) + ": " + strerror(errno) + ".");
  }
  if (rename(tmp.c_str(), path.c_str()) != 0) throw Error("Can't write " + tilde(path) + ": " + strerror(errno) + ".");
}

}  // namespace

std::string fmt_bytes(uint64_t b) {
  char s[32];
  if (b >= 999500000ull) snprintf(s, sizeof s, "%.2f GB", double(b) / 1e9);
  else if (b >= 999500ull) snprintf(s, sizeof s, "%.0f MB", double(b) / 1e6);
  else snprintf(s, sizeof s, "%.0f KB", std::ceil(double(b) / 1e3));
  return s;
}

namespace {

std::string fmt_duration(double s) {
  char b[32];
  if (s < 0 || !std::isfinite(s)) return "?";
  if (s < 60) snprintf(b, sizeof b, "%.0fs", std::max(1.0, s));
  else if (s < 3600) snprintf(b, sizeof b, "%dm %02ds", int(s) / 60, int(s) % 60);
  else snprintf(b, sizeof b, "%dh %02dm", int(s) / 3600, int(s) % 3600 / 60);
  return b;
}

std::string endpoint() {
  std::string e = env_str("HF_ENDPOINT");
  if (e.empty()) e = "https://huggingface.co";
  while (!e.empty() && e.back() == '/') e.pop_back();
  return e;
}

std::string endpoint_host() {
  const std::string e = endpoint();
  const size_t p = e.find("://");
  return p == std::string::npos ? e : e.substr(p + 3);
}

// HF_TOKEN, else the token `hf auth login` saved
std::string hf_token() {
  for (const char* k : {"HF_TOKEN", "HUGGING_FACE_HUB_TOKEN"})
    if (std::string v = env_str(k); !v.empty()) return trim(v);
  std::string path = env_str("HF_TOKEN_PATH");
  if (path.empty()) {
    const std::string hf_home = env_str("HF_HOME");
    path = (hf_home.empty() ? user_home() + "/.cache/huggingface" : hf_home) + "/token";
  }
  return trim(read_text(path));
}

Headers hub_headers() {
  Headers h{{"User-Agent", "kapitsa/" KAPITSA_VERSION}};
  if (const std::string t = hf_token(); !t.empty()) h.push_back({"Authorization", "Bearer " + t});
  return h;
}

// Shared by the listing, metadata reads and download workers for one operation. A
// public repo may reject a fine-grained token while accepting the same request anonymously.
struct HubAuth {
  const Headers authenticated = hub_headers();
  const Headers anonymous{{"User-Agent", "kapitsa/" KAPITSA_VERSION}};
  std::mutex mu;
  std::map<std::string, bool> public_repos;

  template <class Send>
  HttpResult request(const std::string& repo, Send send) {
    bool use_token;
    {
      std::lock_guard<std::mutex> lock(mu);
      use_token = authenticated.size() > anonymous.size() && !public_repos[repo];
    }
    HttpResult original = send(use_token ? authenticated : anonymous);
    if (!use_token || (original.status != 401 && original.status != 403)) return original;
    HttpResult retry = send(anonymous);
    // A stream's sink also cancels once it has received its complete range.
    if (retry.status >= 200 && retry.status < 300 && retry.error.empty() && !retry.range_ignored) {
      std::lock_guard<std::mutex> lock(mu);
      public_repos[repo] = true;
      return retry;
    }
    return original;
  }
};

std::string url_encode(const std::string& p, bool keep_slashes) {
  static const char* hexd = "0123456789ABCDEF";
  std::string o;
  for (unsigned char c : p) {
    if (std::isalnum(c) || c == '-' || c == '_' || c == '.' || c == '~' || (keep_slashes && c == '/')) {
      o += char(c);
    } else {
      o += '%';
      o += hexd[c >> 4];
      o += hexd[c & 15];
    }
  }
  return o;
}

std::string file_url(const std::string& repo, const std::string& commit, const std::string& path) {
  return endpoint() + "/" + repo + "/resolve/" + url_encode(commit, false) + "/" + url_encode(path, true);
}

std::string hf_cache_root() {
  for (const char* k : {"HF_HUB_CACHE", "HUGGINGFACE_HUB_CACHE"})
    if (std::string v = env_str(k); !v.empty()) return v;
  if (std::string h = env_str("HF_HOME"); !h.empty()) return h + "/hub";
  return user_home() + "/.cache/huggingface/hub";
}

std::string hex(const unsigned char* d, size_t n) {
  static const char* x = "0123456789abcdef";
  std::string s(2 * n, '0');
  for (size_t i = 0; i < n; ++i) {
    s[2 * i] = x[d[i] >> 4];
    s[2 * i + 1] = x[d[i] & 15];
  }
  return s;
}

std::string sha256_of(const std::string& bytes) {
  unsigned char d[CC_SHA256_DIGEST_LENGTH];
  CC_SHA256(bytes.data(), CC_LONG(bytes.size()), d);
  return hex(d, sizeof d);
}

#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
std::string git_blob_of(const std::string& bytes) {
  const std::string blob = "blob " + std::to_string(bytes.size()) + '\0' + bytes;
  unsigned char d[CC_SHA1_DIGEST_LENGTH];
  CC_SHA1(blob.data(), CC_LONG(blob.size()), d);
  return hex(d, sizeof d);
}

// sha256 and/or the git blob id (sha1 of "blob <size>\0" + content, Hugging Face's id of a small file)
bool hash_file(const std::string& path, std::string* sha256, std::string* git_sha1, bool no_follow = false) {
  const int fd = open(path.c_str(), O_RDONLY | O_NONBLOCK | (no_follow ? O_NOFOLLOW : 0));
  if (fd < 0) return false;
  fcntl(fd, F_NOCACHE, 1);
  struct stat st;
  if (fstat(fd, &st) != 0 || !S_ISREG(st.st_mode)) {
    close(fd);
    return false;
  }
  CC_SHA256_CTX s;
  CC_SHA1_CTX g;
  if (sha256) CC_SHA256_Init(&s);
  if (git_sha1) {
    CC_SHA1_Init(&g);
    const std::string h = "blob " + std::to_string(uint64_t(st.st_size));
    CC_SHA1_Update(&g, h.c_str(), CC_LONG(h.size() + 1));  // with its '\0'
  }
  std::vector<unsigned char> buf(8u << 20);
  ssize_t n;
  while ((n = read(fd, buf.data(), buf.size())) > 0) {
    if (sha256) CC_SHA256_Update(&s, buf.data(), CC_LONG(n));
    if (git_sha1) CC_SHA1_Update(&g, buf.data(), CC_LONG(n));
  }
  close(fd);
  if (n < 0) return false;
  if (sha256) {
    unsigned char d[CC_SHA256_DIGEST_LENGTH];
    CC_SHA256_Final(d, &s);
    *sha256 = hex(d, sizeof d);
  }
  if (git_sha1) {
    unsigned char d[CC_SHA1_DIGEST_LENGTH];
    CC_SHA1_Final(d, &g);
    *git_sha1 = hex(d, sizeof d);
  }
  return true;
}
#pragma clang diagnostic pop

bool pwrite_all(int fd, const void* data, size_t n, uint64_t off) {
  const char* p = static_cast<const char*>(data);
  while (n) {
    const ssize_t w = pwrite(fd, p, n, off_t(off));
    if (w < 0) {
      if (errno == EINTR) continue;
      return false;
    }
    p += w;
    n -= size_t(w);
    off += uint64_t(w);
  }
  return true;
}

std::string disk_error(int err, const std::string& path) {
  if (err == ENOSPC) return "The disk is full while writing " + tilde(path) + ". Free some space and run the same command again (finished parts are kept).";
  return "Can't write " + tilde(path) + ": " + strerror(err) + ".";
}

// sleeps `s` seconds unless Ctrl+C
void nap(double s) {
  for (double t = 0; t < s && !g_stop; t += 0.1) std::this_thread::sleep_for(std::chrono::milliseconds(100));
}

// ---------------------------------------------------------------- Hugging Face listing

struct RemoteFile {
  std::string path;
  uint64_t size = 0;
  std::string sha256;  // LFS files
  std::string blob;    // git blob id (the content's id for a non-LFS file)
};

struct Listing {
  std::string repo, revision, commit;
  std::vector<RemoteFile> files;
  const RemoteFile* find(const std::string& p) const {
    for (const auto& f : files)
      if (f.path == p) return &f;
    return nullptr;
  }
};

std::string failure(const HttpResult& r, const std::string& repo, const std::string& rev, const std::string& what) {
  const std::string host = endpoint_host();
  if (r.offline)
    return "Can't reach " + host + ": this Mac looks offline. Connect to the internet and run the same command again "
           "(a download picks up where it stopped).";
  if (!r.error.empty())
    return "Can't download " + what + " from " + host + " (" + r.error + "). Run the same command again; finished files are kept.";
  const bool token = !hf_token().empty();
  std::string body = r.body;
  for (auto& c : body) c = char(std::tolower(static_cast<unsigned char>(c)));
  if (r.status == 401 || r.status == 403) {
    if (body.find("not found") != std::string::npos)
      return repo + " was not found on Hugging Face" + (token ? "" : " (or it is private: then set HF_TOKEN)") + ". Check the name.";
    return "Hugging Face refused access to " + repo + " (HTTP " + std::to_string(r.status) + "). " +
           (token ? "Your token (HF_TOKEN) has no access to it: accept its terms on https://huggingface.co/" + repo + "."
                  : "It is gated or private: accept its terms on https://huggingface.co/" + repo +
                        ", then set HF_TOKEN to a token with access (or run `hf auth login`).");
  }
  if (r.status == 404) {
    if (body.find("revision") != std::string::npos || body.find("invalid rev") != std::string::npos)
      return repo + " has no revision \"" + rev + "\" on Hugging Face.";
    return repo + " was not found on Hugging Face (" + what + "). Check the name.";
  }
  if (r.status == 429)
    return std::string("Hugging Face is rate-limiting this Mac (HTTP 429). Wait a minute and run the same command again") +
           (token ? "." : "; a token (HF_TOKEN) raises the limit.");
  if (r.range_ignored) return "The download server ignored a byte-range request for " + what + ". Run the same command again.";
  return "Hugging Face answered HTTP " + std::to_string(r.status) + " for " + what + ". Try again in a minute.";
}

bool retryable(const HttpResult& r) {
  if (!r.error.empty() || r.range_ignored) return true;  // transport errors (offline included: it may come back)
  return r.status == 429 || r.status >= 500 || r.status == 0 || r.status == 200 || r.status == 206;
}

// A range download that keeps failing.
std::string chunk_failure(const HttpResult& r, const std::string& repo, const std::string& label) {
  if (r.offline || r.status == 401 || r.status == 403 || r.status == 429) return failure(r, repo, "", label);
  if (r.range_ignored) return "The download server ignored a byte-range request for " + label + ". Run the same command again.";
  if (!r.error.empty())
    return "The download of " + label + " keeps failing (" + r.error + "). Run the same command again; it continues where it stopped.";
  if (r.status == 404 || r.status == 410) return label + " is no longer on Hugging Face (HTTP " + std::to_string(r.status) + ").";
  return "Hugging Face answered HTTP " + std::to_string(r.status) + " for " + label +
         ". Run the same command again in a minute; it continues where it stopped.";
}

HttpResult get_retry(HttpClient& c, HubAuth& auth, const std::string& repo, const std::string& url, uint64_t a = 0, uint64_t b = 0, int attempts = 4) {
  for (int i = 1;; ++i) {
    HttpResult r = auth.request(repo, [&](const Headers& h) { return c.get(url, h, a, b); });
    if (r.ok()) {
      if (b <= a || (r.status == 206 && r.body.size() == b - a)) return r;
      r.error = "short read";
    }
    // offline: one more try a second later (Wi-Fi waking up), then say so rather than wait
    if (!retryable(r) || i >= attempts || g_stop || (r.offline && i >= 2)) return r;
    nap(0.5 * (1 << i));
  }
}

bool is_commit(const std::string& id) {
  return id.size() == 40 && id.find_first_not_of("0123456789abcdef") == id.npos;
}

struct ListingUnavailable : Error { using Error::Error; };

Listing list_repo(HttpClient& c, HubAuth& auth, const std::string& repo, const std::string& revision,
                  bool require_commit = false) {
  const std::string rev = revision.empty() ? "main" : revision;
  const std::string url = endpoint() + "/api/models/" + repo + "/revision/" + url_encode(rev, false) + "?blobs=true";
  HttpResult r = get_retry(c, auth, repo, url);
  if (g_stop) throw Stopped("Download stopped. Run the same command again to continue where it stopped.");
  if (!r.ok()) throw ListingUnavailable(failure(r, repo, rev, "the file list of " + repo));
  Listing L;
  L.repo = repo;
  L.revision = rev;
  try {
    const json j = json::parse(r.body);
    L.commit = require_commit ? j.at("sha").get<std::string>() : j.value("sha", rev);
    for (const auto& s : j.at("siblings")) {
      RemoteFile f;
      f.path = s.at("rfilename").get<std::string>();
      if (!s.contains("size")) throw std::runtime_error("no sizes");
      f.size = s.at("size").get<uint64_t>();
      if (s.contains("lfs") && s["lfs"].is_object()) f.sha256 = s["lfs"].value("sha256", "");
      else f.blob = s.value("blobId", "");
      L.files.push_back(f);
    }
  } catch (const std::exception&) {
    throw Error("Unexpected answer from Hugging Face for " + repo + " (its file list). Try again later.");
  }
  return L;
}

// A GGUF variant's one file, as list_repo would give it: pinned, so no request (a revision is a commit in the catalog)
Listing gguf_listing(const ModelRef& ref) {
  const GgufFile& g = ref.variant->gguf;
  Listing L;
  L.repo = ref.repo;
  L.revision = L.commit = ref.revision;
  L.files.push_back(RemoteFile{g.path, g.size, g.sha256, ""});
  return L;
}

// ---------------------------------------------------------------- download engine

struct Ranges {
  std::vector<std::pair<uint64_t, uint64_t>> v;  // sorted, disjoint
  void add(uint64_t a, uint64_t b) {
    if (a >= b) return;
    v.emplace_back(a, b);
    std::sort(v.begin(), v.end());
    std::vector<std::pair<uint64_t, uint64_t>> m;
    for (const auto& r : v) {
      if (!m.empty() && r.first <= m.back().second) m.back().second = std::max(m.back().second, r.second);
      else m.push_back(r);
    }
    v.swap(m);
  }
  uint64_t covered() const {
    uint64_t n = 0;
    for (const auto& r : v) n += r.second - r.first;
    return n;
  }
  std::vector<std::pair<uint64_t, uint64_t>> missing(uint64_t size) const {
    std::vector<std::pair<uint64_t, uint64_t>> out;
    uint64_t c = 0;
    for (const auto& r : v) {
      if (r.first > c) out.emplace_back(c, std::min(r.first, size));
      c = std::max(c, r.second);
    }
    if (c < size) out.emplace_back(c, size);
    return out;
  }
};

// Bytes [dst, dst + len) of a target come from bytes [src, src + len) at `url`.
struct Piece {
  std::string url;
  uint64_t src = 0, dst = 0, len = 0;
  bool plus_one = false;  // bf16 values + 1 (the sidecar's norm weights): fetched whole, converted, written
  std::string repo;
};

// One file to produce.
struct Target {
  std::string label, final_path, part_path, state_path;
  uint64_t size = 0;
  std::string sha256, blob;  // expected content (either; both empty: size only)
  std::string id;            // identifies the content a part file holds (a changed listing restarts it)
  std::string head;          // bytes written at offset 0 before any piece (the sidecar's header)
  std::vector<Piece> pieces;
  std::string hf_cached;     // the same file in the Hugging Face cache, if it is there
  bool defer_publish = false;
  // download state
  int fd = -1;
  std::mutex mu;
  Ranges done;
  uint64_t left = 0;
  bool finished = false;
};

void save_state(Target& t) {
  json j;
  {
    std::lock_guard<std::mutex> l(t.mu);
    if (t.finished) return;
    j = json{{"id", t.id}, {"size", t.size}, {"done", t.done.v}};
  }
  try {
    write_atomic(t.state_path, j.dump());
  } catch (const Error&) {
  }
}

bool resume_ranges(const Target& t, Ranges& done) {
  try {
    const json j = json::parse(read_text(t.state_path));
    const auto unsigned_integer = [](const json& n) {
      return n.is_number_unsigned() || (n.is_number_integer() && n.get<int64_t>() >= 0);
    };
    if (j.at("id") != t.id || !unsigned_integer(j.at("size")) || j.at("size").get<uint64_t>() != t.size) return false;
    const auto& ranges = j.at("done");
    if (!ranges.is_array()) return false;
    Ranges r;
    for (const auto& p : ranges) {
      if (!p.is_array() || p.size() != 2 || !unsigned_integer(p[0]) || !unsigned_integer(p[1])) return false;
      const uint64_t a = p[0].get<uint64_t>(), b = p[1].get<uint64_t>();
      if (a >= b || b > t.size) return false;
      r.add(a, b);
    }
    // Counts and gaps must use the same bounded ranges; discard the whole journal if any entry is invalid.
    done = std::move(r);
    return true;
  } catch (...) {
    return false;
  }
}

uint64_t part_bytes(const Target& t) {  // already downloaded bytes of an unfinished part (no open)
  uint64_t sz;
  if (!file_size(t.part_path, sz) || sz != t.size) return 0;
  Ranges r;
  return resume_ranges(t, r) ? r.covered() : 0;
}

void prepare(Target& t) {
  mkdirs(dirname_of(t.part_path));
  t.done = Ranges();
  uint64_t sz = 0;
  bool keep = file_size(t.part_path, sz) && sz == t.size;
  if (keep) keep = resume_ranges(t, t.done);
  if (!keep) {
    unlink(t.part_path.c_str());
    t.done = Ranges();
  }
  t.fd = open(t.part_path.c_str(), O_RDWR | O_CREAT, 0644);
  if (t.fd < 0) throw Error(disk_error(errno, t.part_path));
  if (ftruncate(t.fd, off_t(t.size)) != 0) throw Error(disk_error(errno, t.part_path));
  if (!t.head.empty() && t.done.covered() < t.head.size()) {
    if (!pwrite_all(t.fd, t.head.data(), t.head.size(), 0)) throw Error(disk_error(errno, t.part_path));
    t.done.add(0, t.head.size());
  }
  t.left = t.size - t.done.covered();
  t.finished = false;
}

// bf16 values + 1, exactly as tools/mtp_sidecar.py's bf16_plus_one: bf16 -> float32, + 1 in double precision, back
// to float32 (round to nearest even), then to bf16 rounding to nearest even.
std::string plus_one(const std::string& raw) {
  std::string out(raw.size(), '\0');
  for (size_t i = 0; i + 1 < raw.size(); i += 2) {
    const uint32_t h = uint32_t(uint8_t(raw[i])) | uint32_t(uint8_t(raw[i + 1])) << 8;
    const uint32_t bits = h << 16;
    float f;
    memcpy(&f, &bits, 4);
    const float g = float(double(f) + 1.0);
    uint32_t u;
    memcpy(&u, &g, 4);
    const uint64_t v = (uint64_t(u) + 0x7FFF + ((u >> 16) & 1)) >> 16;
    out[i] = char(v & 0xFF);
    out[i + 1] = char((v >> 8) & 0xFF);
  }
  return out;
}

class ConfigPart {
  std::string path_;

 public:
  ConfigPart() = default;
  ConfigPart(const ConfigPart&) = delete;
  ConfigPart& operator=(const ConfigPart&) = delete;
  ~ConfigPart() {
    if (!path_.empty()) unlink(path_.c_str());
  }

  void stage(const std::string& dest, const std::string& bytes) {
    const auto status = std::filesystem::symlink_status(dest);
    if (std::filesystem::is_directory(status)) throw Error(disk_error(EISDIR, dest));
    uint64_t size;
    if (file_size(dest, size) && size == bytes.size() && read_text(dest) == bytes) return;
    const std::string parts = dirname_of(dest) + "/.kapitsa/parts";
    mkdirs(parts);
    std::string tmp = parts + "/checked-config.XXXXXX.part";
    const int fd = mkstemps(tmp.data(), 5);
    if (fd < 0) throw Error(disk_error(errno, tmp));
    path_ = std::move(tmp);
    const int write_error = pwrite_all(fd, bytes.data(), bytes.size(), 0) ? 0 : errno;
    const int close_error = close(fd) == 0 ? 0 : errno;
    if (write_error || close_error) throw Error(disk_error(write_error ? write_error : close_error, path_));
  }

  void publish(const std::string& dest) {
    if (path_.empty()) return;
    if (rename(path_.c_str(), dest.c_str()) != 0) throw Error(disk_error(errno, dest));
    path_.clear();
  }
};

bool publish_part(const Target& t, std::string& err) {
  try {
    mkdirs(dirname_of(t.final_path));
  } catch (const Error& e) {
    err = e.what();
    return false;
  }
  if (rename(t.part_path.c_str(), t.final_path.c_str()) != 0) {
    err = disk_error(errno, t.final_path);
    return false;
  }
  unlink(t.state_path.c_str());
  return true;
}

bool finalize(Target& t, std::string& err) {
  if (t.fd >= 0) close(t.fd);
  t.fd = -1;
  uint64_t sz = 0;
  if (!file_size(t.part_path, sz) || sz != t.size) {
    err = t.label + ": size mismatch after download. Run the same command again.";
    return false;
  }
  if (!t.sha256.empty() || !t.blob.empty()) {
    std::string s256, s1;
    const bool ok = hash_file(t.part_path, t.sha256.empty() ? nullptr : &s256, t.sha256.empty() ? &s1 : nullptr);
    if (!ok || (!t.sha256.empty() ? s256 != t.sha256 : s1 != t.blob)) {
      unlink(t.part_path.c_str());
      unlink(t.state_path.c_str());
      err = t.label + " arrived corrupted (checksum mismatch) and was deleted. Run the same command again to download it again.";
      return false;
    }
  }
  return t.defer_publish || publish_part(t, err);
}

struct Progress {
  std::string title;
  uint64_t total = 0;
  std::atomic<uint64_t> done{0};
  bool show = true, tty = false;
  std::chrono::steady_clock::time_point t0 = std::chrono::steady_clock::now();
  std::deque<std::pair<double, uint64_t>> samples;
  double last_line = -1e9;
  double secs() const { return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count(); }
  void print(bool final) {
    if (!show) return;
    if (term::fancy()) return draw(final);
    const double now = secs();
    const uint64_t d = std::min(done.load(), total);
    samples.emplace_back(now, d);
    while (samples.size() > 2 && now - samples.front().first > 8) samples.pop_front();
    const double dt = now - samples.front().first;
    const double rate = dt > 0.5 ? double(d - samples.front().second) / dt : 0;
    const double eta = rate > 0 ? double(total - d) / rate : -1;
    char line[160];
    snprintf(line, sizeof line, "  %s of %s  %3d%%  %5.1f MB/s  %s left", fmt_bytes(d).c_str(),
             fmt_bytes(total).c_str(), total ? int(100.0 * double(d) / double(total)) : 100, rate / 1e6,
             final ? "0s" : fmt_duration(eta).c_str());
    if (tty) {
      fprintf(stderr, "\r\033[K%s", line);
      if (final) fprintf(stderr, "\n");
    } else if (final || now - last_line >= 15) {
      fprintf(stderr, "%s\n", line);
      last_line = now;
    }
    fflush(stderr);
  }
  // In a terminal: a bar with the share done, the bytes, the speed and the time left, on the status line
  void draw(bool final) {
    if (final) return term::status("");
    const double now = secs();
    const uint64_t d = std::min(done.load(), total);
    samples.emplace_back(now, d);
    while (samples.size() > 2 && now - samples.front().first > 8) samples.pop_front();
    const double dt = now - samples.front().first;
    const double rate = dt > 0.5 ? double(d - samples.front().second) / dt : 0;
    const double frac = total ? double(d) / double(total) : 1;
    char pct[16], sp[32];
    snprintf(pct, sizeof pct, "%3d%%", int(100 * frac));
    snprintf(sp, sizeof sp, "%.1f MB/s", rate / 1e6);
    std::string tail = std::string(pct) + "  " + fmt_bytes(d) + term::dim(" of " + fmt_bytes(total));
    const int w = term::columns();
    if (w >= 70) tail += "  " + term::dim(sp) + "  " + term::dim(rate > 0 ? fmt_duration(double(total - d) / rate) + " left" : "");
    const int bw = std::clamp(w - 6 - term::width(tail) - 3, 8, 40);
    term::status("    " + term::bar(frac, bw) + "  " + tail);
  }
};

struct Chunk {
  Target* t;
  const Piece* p;
  uint64_t off, len;  // [off, off + len) of the piece
};

// One range, retried from where it stopped. False with `err` set when it cannot be completed.
bool fetch_chunk(HttpClient& c, HubAuth& auth, const Chunk& k, Progress& prog, const std::atomic<bool>& failed,
                 std::string& err) {
  Target& t = *k.t;
  const Piece& p = *k.p;
  uint64_t got = 0;
  for (int attempt = 1;; ++attempt) {
    if (g_stop || failed) return false;
    const uint64_t a = p.src + k.off + got, b = p.src + k.off + k.len;
    HttpResult r;
    std::string werr;
    if (p.plus_one) {
      r = auth.request(p.repo, [&](const Headers& h) { return c.get(p.url, h, a, b); });
      if (r.ok() && r.status == 206 && r.body.size() == k.len) {
        const std::string v = plus_one(r.body);
        if (!pwrite_all(t.fd, v.data(), v.size(), p.dst + k.off)) {
          err = disk_error(errno, t.final_path);
          return false;
        }
        {
          std::lock_guard<std::mutex> l(t.mu);
          t.done.add(p.dst + k.off, p.dst + k.off + k.len);
          t.left -= k.len;
        }
        prog.done += k.len;
        return true;
      }
    } else {
      uint64_t pos = p.dst + k.off + got;
      const uint64_t end = p.dst + k.off + k.len;
      auto sink = [&](const uint8_t* d, size_t n) -> bool {
        if (g_stop || failed) return false;
        const size_t m = size_t(std::min<uint64_t>(n, end - pos));
        if (m && !pwrite_all(t.fd, d, m, pos)) {
          werr = disk_error(errno, t.final_path);
          return false;
        }
        {
          std::lock_guard<std::mutex> l(t.mu);
          t.done.add(pos, pos + m);
          t.left -= m;
        }
        pos += m;
        got += m;
        prog.done += m;
        return pos < end;
      };
      r = auth.request(p.repo, [&](const Headers& h) { return c.stream(p.url, h, a, b, sink); });
      if (!werr.empty()) {
        err = werr;
        return false;
      }
      if (got == k.len) return true;
    }
    if (g_stop || failed) return false;
    if (!retryable(r) || attempt >= kAttempts) {
      err = chunk_failure(r, p.repo, t.label);
      return false;
    }
    nap(std::min(15.0, 0.5 * double(1 << attempt)));
  }
}

// Downloads every target (8 connections, 64 MB ranges, small files first), verifying each as it completes.
void download(std::vector<Target*>& todo, Progress& prog, HubAuth& auth) {
  std::deque<Chunk> q;
  std::stable_sort(todo.begin(), todo.end(), [](const Target* a, const Target* b) { return a->size < b->size; });
  uint64_t total = 0;
  for (Target* t : todo) {
    prepare(*t);
    total += t->left;
  }
  // In queue order (small files first), 64 MB ranges, then 8 MB ones for the last 512 MB: one connection alone on a
  // big last range would hold the end of the download (a few MB/s per connection on a high-latency link).
  uint64_t queued = 0;
  for (Target* t : todo) {
    const auto miss = t->done.missing(t->size);
    for (const Piece& p : t->pieces) {
      bool whole = false;
      for (const auto& [a, b] : miss) {
        const uint64_t lo = std::max(a, p.dst), hi = std::min(b, p.dst + p.len);
        if (lo >= hi) continue;
        if (p.plus_one) {  // small: always the whole piece, written at once
          whole = true;
          break;
        }
        for (uint64_t x = lo; x < hi;) {
          const uint64_t step = queued + kChunk + kTail > total ? kTailChunk : kChunk;
          const uint64_t n = std::min(step, hi - x);
          q.push_back({t, &p, x - p.dst, n});
          x += n;
          queued += n;
        }
      }
      if (whole) {  // written at once, so never partly done
        q.push_back({t, &p, 0, p.len});
        queued += p.len;
      }
    }
  }
  prog.total = total;  // what is fetched now (a part's header written above and resumed ranges are not)
  std::mutex qm;
  std::atomic<bool> failed{false};
  std::string first_error;
  auto fail = [&](const std::string& e) {
    std::lock_guard<std::mutex> l(qm);
    if (!failed) first_error = e;
    failed = true;
  };
  auto worker = [&] {
    HttpClient c(60);
    for (;;) {
      Chunk k;
      {
        std::lock_guard<std::mutex> l(qm);
        if (q.empty() || failed || g_stop) return;
        k = q.front();
        q.pop_front();
      }
      std::string err;
      if (!fetch_chunk(c, auth, k, prog, failed, err)) {
        if (!err.empty()) fail(err);
        return;
      }
      bool last = false;
      {
        std::lock_guard<std::mutex> l(k.t->mu);
        last = k.t->left == 0 && !k.t->finished;
        if (last) k.t->finished = true;
      }
      if (last && !finalize(*k.t, err)) {
        fail(err);
        return;
      }
    }
  };
  // a target with nothing left to fetch (a resumed part that was complete)
  for (Target* t : todo)
    if (t->left == 0 && !t->finished) {
      t->finished = true;
      std::string err;
      if (!finalize(*t, err)) throw Error(err);
    }
  std::vector<std::thread> th;
  const int n = int(std::min<size_t>(kWorkers, std::max<size_t>(1, q.size())));
  std::atomic<int> running{n};
  for (int i = 0; i < n; ++i)
    th.emplace_back([&] {
      worker();
      --running;
    });
  double last_save = prog.secs();
  while (running > 0) {
    std::this_thread::sleep_for(std::chrono::milliseconds(250));
    prog.print(false);
    if (prog.secs() - last_save > 2) {
      for (Target* t : todo) save_state(*t);
      last_save = prog.secs();
    }
  }
  for (auto& x : th) x.join();
  for (Target* t : todo) {
    save_state(*t);
    if (t->fd >= 0) close(t->fd);
    t->fd = -1;
  }
  if (g_stop) throw Stopped("Download stopped. Run the same command again to continue where it stopped.");
  if (failed) throw Error(first_error);
  prog.print(true);
}

// Ctrl+C stops a download cleanly (parts and their state are kept); a second one quits at once.
struct SignalGuard {
  struct sigaction old_int {}, old_term {};
  SignalGuard() {
    g_stop = false;
    if (g_stop_asked) g_stop = true;  // (stop_downloads() sets g_stop_asked first: a stop during this is not lost)
    struct sigaction sa {};
    sa.sa_handler = [](int) {
      if (g_stop) _exit(130);
      g_stop = true;
    };
    sigemptyset(&sa.sa_mask);
    sigaction(SIGINT, &sa, &old_int);
    sigaction(SIGTERM, &sa, &old_term);
  }
  ~SignalGuard() {
    sigaction(SIGINT, &old_int, nullptr);
    sigaction(SIGTERM, &old_term, nullptr);
  }
};

// One download at a time per model folder.
struct FolderLock {
  int fd = -1;
  explicit FolderLock(const std::string& dir) {
    mkdirs(dir + "/.kapitsa");
    fd = open((dir + "/.kapitsa/lock").c_str(), O_RDWR | O_CREAT, 0644);
    if (fd >= 0 && flock(fd, LOCK_EX | LOCK_NB) != 0)
      throw Error("Another kapitsa is downloading into " + tilde(dir) + ". Wait for it to finish, or stop it first.");
  }
  ~FolderLock() {
    if (fd >= 0) close(fd);
  }
};

// ---------------------------------------------------------------- reuse of files already on this Mac

struct FromIndex {
  std::multimap<uint64_t, std::string> by_size;
  void scan(const std::string& dir, int depth) {
    DIR* d = opendir(dir.c_str());
    if (!d) return;
    while (dirent* e = readdir(d)) {
      if (e->d_name[0] == '.') continue;
      const std::string p = dir + "/" + e->d_name;
      struct stat st;
      if (stat(p.c_str(), &st) != 0) continue;
      if (S_ISDIR(st.st_mode)) {
        if (depth > 0) scan(p, depth - 1);
      } else if (S_ISREG(st.st_mode)) {
        by_size.emplace(uint64_t(st.st_size), p);
      }
    }
    closedir(d);
  }
};

bool matches_digest(const std::string& path, const std::string& sha256, const std::string& git_blob, bool no_follow) {
  if (sha256.empty() && git_blob.empty()) return false;
  std::string sha, blob;
  return hash_file(path, sha256.empty() ? nullptr : &sha, sha256.empty() ? &blob : nullptr, no_follow) &&
         (sha256.empty() ? blob == git_blob : sha == sha256);
}

bool matches_target(const Target& t, const std::string& path, bool no_follow = false) {
  return matches_digest(path, t.sha256, t.blob, no_follow);
}

// The path of a file with the target's content, from the Hugging Face cache or the --from folders; "" if none.
std::string reusable(const Target& t, const FromIndex& from, bool& from_hf, bool verify_cache = false) {
  from_hf = false;
  if (!t.hf_cached.empty()) {
    struct stat st;
    if (lstat(t.hf_cached.c_str(), &st) == 0) {
      uint64_t sz = 0;
      if (file_size(t.hf_cached, sz) && sz == t.size) {
        // the cache names each blob by its sha256 (LFS) or git blob id: the link proves the content
        bool ok = false;
        if (!verify_cache && S_ISLNK(st.st_mode)) {
          char buf[4096];
          const ssize_t n = readlink(t.hf_cached.c_str(), buf, sizeof buf - 1);
          if (n > 0) {
            buf[n] = 0;
            const std::string target = buf, base = target.substr(target.find_last_of('/') + 1);
            ok = base == (t.sha256.empty() ? t.blob : t.sha256);
          }
        }
        if (!ok) ok = matches_target(t, t.hf_cached);
        if (ok) {
          from_hf = true;
          return t.hf_cached;
        }
      }
    }
  }
  if (t.sha256.empty() && t.blob.empty()) return "";  // nothing to check a candidate against
  const auto range = from.by_size.equal_range(t.size);
  for (auto it = range.first; it != range.second; ++it)
    if (matches_target(t, it->second)) return it->second;
  return "";
}

dev_t device_of(const std::string& path) {
  std::string p = path;
  struct stat st;
  while (stat(p.c_str(), &st) != 0) {
    if (p == "/" || p == ".") return 0;
    p = dirname_of(p);
  }
  return st.st_dev;
}

// An APFS clone (no extra disk) of `src` at `dst`, or a copy across volumes.
void place(const std::string& src, const std::string& dst, const std::string& scratch = "") {
  char real[PATH_MAX];
  const std::string from = realpath(src.c_str(), real) ? std::string(real) : src;
  mkdirs(dirname_of(dst));
  const std::string tmp = scratch.empty() ? dst + ".kapitsa-tmp" : scratch + "/reuse.tmp";
  unlink(tmp.c_str());
  if (clonefile(from.c_str(), tmp.c_str(), 0) != 0 && copyfile(from.c_str(), tmp.c_str(), nullptr, COPYFILE_DATA) != 0) {
    const int e = errno;
    unlink(tmp.c_str());
    throw Error(disk_error(e, dst));
  }
  if (rename(tmp.c_str(), dst.c_str()) != 0) throw Error(disk_error(errno, dst));
}

// The bytes of a file no APFS clone shares (getattrlist's ATTR_CMNEXT_PRIVATESIZE), or -1 where the volume does not say
static int64_t private_size(const std::string& path) {
  struct attrlist al {};
  al.bitmapcount = ATTR_BIT_MAP_COUNT;
  al.forkattr = ATTR_CMNEXT_PRIVATESIZE;
  struct __attribute__((packed)) {
    uint32_t length;
    off_t size;
  } buf {};
  if (getattrlist(path.c_str(), &al, &buf, sizeof buf, FSOPT_NOFOLLOW | FSOPT_ATTR_CMN_EXTENDED) != 0) return -1;
  return buf.size;
}

uint64_t free_bytes(const std::string& path) {
  std::string p = path;
  struct statfs s;
  while (statfs(p.c_str(), &s) != 0) {
    if (p == "/" || p == ".") return UINT64_MAX;
    p = dirname_of(p);
  }
  const uint64_t f = uint64_t(s.f_bavail) * uint64_t(s.f_bsize);
  // tests: this many bytes of the free space count as taken, to reach the out-of-space paths without filling a disk
  const char* taken = getenv("KAPITSA_TEST_DISK_TAKEN");
  const uint64_t t = taken && *taken ? strtoull(taken, nullptr, 10) : 0;
  return f > t ? f - t : 0;
}

// ---------------------------------------------------------------- MTP sidecar (tools/mtp_sidecar.py)

uint64_t le64(const std::string& b) {
  uint64_t v = 0;
  for (int i = 7; i >= 0; --i) v = (v << 8) | uint8_t(b[size_t(i)]);
  return v;
}

std::string le64_bytes(uint64_t v) {
  std::string s(8, '\0');
  for (int i = 0; i < 8; ++i) s[size_t(i)] = char((v >> (8 * i)) & 0xFF);
  return s;
}

bool is_norm(const std::string& k) {
  auto ends = [&](const char* s) {
    const size_t n = strlen(s);
    return k.size() >= n && k.compare(k.size() - n, n, s) == 0;
  };
  return ends("norm.weight") || ends("norm_embedding.weight") || ends("norm_hidden.weight");
}

// Where the checkpoint's bytes come from: a Hugging Face repo at a revision, or a local folder.
struct SidecarSource {
  bool local = false;
  std::string src, rev;
  HttpClient* http = nullptr;
  HubAuth* auth = nullptr;
  std::string url(const std::string& file) const {
    return local ? src + "/" + file : file_url(src, rev, file);
  }
  std::string read(const std::string& file, uint64_t a, uint64_t b) const {
    if (local) {
      std::ifstream f(src + "/" + file, std::ios::binary);
      std::string out(b - a, '\0');
      f.seekg(std::streamoff(a));
      if (!f.read(out.data(), std::streamsize(b - a))) throw Error("Can't read " + src + "/" + file + ".");
      return out;
    }
    HttpResult r = get_retry(*http, *auth, src, url(file), a, b);
    if (g_stop) throw Stopped("Download stopped. Run the same command again to continue where it stopped.");
    if (!r.ok() || r.status != 206) throw Error(failure(r, src, rev, file + " of " + src));
    return r.body;
  }
  json header(const std::string& file, uint64_t& data0) const {
    const uint64_t n = le64(read(file, 0, 8));
    if (n > (64u << 20)) throw Error(file + " of " + src + " is not a safetensors file.");
    data0 = 8 + n;
    return json::parse(read(file, 8, 8 + n));
  }
  std::map<std::string, std::string> weight_map() const {
    std::string text;
    if (local) {
      text = read_text(src + "/model.safetensors.index.json");
      if (text.empty()) {  // no index: every *.safetensors file's tensors
        std::map<std::string, std::string> wm;
        if (DIR* d = opendir(src.c_str())) {
          while (dirent* e = readdir(d)) {
            const std::string n = e->d_name;
            if (n.size() > 12 && n.compare(n.size() - 12, 12, ".safetensors") == 0) {
              uint64_t d0;
              const json h = header(n, d0);  // named: a temporary would die before the loop runs
              for (const auto& [k, v] : h.items()) wm[k] = n;
            }
          }
          closedir(d);
        }
        return wm;
      }
    } else {
      HttpResult r = get_retry(*http, *auth, src, url("model.safetensors.index.json"));
      if (g_stop) throw Stopped("Download stopped. Run the same command again to continue where it stopped.");
      if (!r.ok()) throw Error(failure(r, src, rev, "the weight index of " + src));
      text = r.body;
    }
    std::map<std::string, std::string> wm;
    const json index = json::parse(text);
    for (const auto& [k, v] : index.at("weight_map").items()) wm[k] = v.get<std::string>();
    return wm;
  }
};

struct SidecarPlan {
  std::string head;  // 8-byte length + JSON header
  std::vector<Piece> pieces;
  uint64_t size = 0;
};

SidecarPlan plan_sidecar(const SidecarSource& s, const std::string& source_name, const std::string& hidden) {
  std::map<std::string, std::vector<std::string>> shards;  // file -> mtp.* tensors, files in name order
  for (const auto& [k, f] : s.weight_map())
    if (k.rfind("mtp.", 0) == 0) shards[f].push_back(k);
  if (shards.empty()) throw Error(source_name + " has no mtp.* tensors.");
  struct T {
    std::string file;
    json shape;
    uint64_t a, b;
  };
  std::map<std::string, T> tensors;  // by name: the file's order
  for (auto& [file, keys] : shards) {
    uint64_t data0 = 0;
    const json hdr = s.header(file, data0);
    std::sort(keys.begin(), keys.end());
    for (const auto& k : keys) {
      const json& t = hdr.at(k);
      if (t.at("dtype") != "BF16") throw Error(k + ": expected bf16, found " + t.at("dtype").get<std::string>() + ".");
      const uint64_t a = t.at("data_offsets").at(0), b = t.at("data_offsets").at(1);
      tensors[k] = T{file, t.at("shape"), data0 + a, data0 + b};
    }
  }
  ojson meta;
  meta["__metadata__"] = ojson{{"format", "mlx"}, {"source", source_name}, {"norms", "mlx (+1)"}, {"base_hidden_variant", hidden}};
  uint64_t off = 0;
  for (const auto& [k, t] : tensors) {
    meta[k] = ojson{{"dtype", "BF16"}, {"shape", t.shape}, {"data_offsets", ojson::array({off, off + (t.b - t.a)})}};
    off += t.b - t.a;
  }
  std::string h = meta.dump(-1, ' ', true);  // Python's json.dumps(separators=(",", ":")), ASCII
  h.append((8 - h.size() % 8) % 8, ' ');
  SidecarPlan p;
  p.head = le64_bytes(h.size()) + h;
  uint64_t dst = p.head.size();
  for (const auto& [k, t] : tensors) {
    p.pieces.push_back(Piece{s.url(t.file), t.a, dst, t.b - t.a, is_norm(k), s.src});
    dst += t.b - t.a;
  }
  p.size = dst;
  return p;
}

std::string plan_id(const SidecarPlan& p) {
  std::string all = p.head;
  for (const auto& x : p.pieces) all += x.url + ":" + std::to_string(x.src) + ":" + std::to_string(x.len) + (x.plus_one ? "+" : "") + "\n";
  unsigned char d[CC_SHA256_DIGEST_LENGTH];
  CC_SHA256(all.data(), CC_LONG(all.size()), d);
  return hex(d, sizeof d);
}

// ---------------------------------------------------------------- manifest

std::string manifest_path(const std::string& dir) { return dir + "/.kapitsa/manifest.json"; }

std::string now_iso() {
  char b[32];
  const time_t t = time(nullptr);
  struct tm g;
  gmtime_r(&t, &g);
  strftime(b, sizeof b, "%Y-%m-%dT%H:%M:%SZ", &g);
  return b;
}

bool keep_file(const std::string& p);

struct RepoCheck {
  std::string config_bytes;
  const RemoteFile* ple_table = nullptr;
};

const RemoteFile& required_ple_table(const Listing& L, const std::string& dir) {
  for (const char* name : kPleTableOrder) {
    const RemoteFile* selected = nullptr;
    for (const auto& f : L.files) {
      if (!keep_file(f.path) || strcasecmp(f.path.c_str(), name) != 0) continue;
      if (f.path != name || selected) throw Error(L.repo + ": ambiguous n-gram table filename " + f.path + ".");
      selected = &f;
    }
    if (selected) {
      if (selected->size == 0 || (selected->sha256.empty() && selected->blob.empty()))
        throw Error(L.repo + ": the incoming n-gram table " + selected->path + " needs a nonzero size and a checksum.");
      return *selected;
    }
    if (std::filesystem::exists(std::filesystem::symlink_status(dir + "/" + name)))
      throw Error(L.repo + ": local n-gram table " + name + " is not in the incoming download and would take precedence.");
  }
  throw Error(L.repo + ": config.json requires an n-gram table, but the incoming revision does not list " +
              kPleShards + " or " + kPleMerged + ".");
}

// A Hugging Face repo that Kapitsa can run: a Qwen3.5-family hybrid model in MLX format, unquantized (bf16) or MLX
// affine 3/4/5/6/8-bit with groups of 64 (4-bit also 32, 8-bit also 128), one format or mixed per module (the engine's
// format_supported, model/qwen35.cpp); or Recursive's Flint in MLX 4- or 8-bit group 64 (its 4-bit export, 8-bit or mixed
// 4/8-bit packs; model/flint.h, which checks each module's format at load).
RepoCheck check_supported(HttpClient& c, HubAuth& auth, const Listing& L, const std::string& dir,
                          bool refresh = false, bool keep_local_config = false) try {
  const RemoteFile* cfg = L.find("config.json");
  bool st = false;
  for (const auto& f : L.files)
    if ((!refresh || (keep_file(f.path) && f.path != kPleShards)) && f.path.ends_with(".safetensors")) st = true;
  const std::string runs = " Kapitsa runs Qwen3.5-family models (Qwen3.5, 3.6, 3.8) in MLX format: bf16, or MLX affine "
                           "3/4/5/6/8-bit.";
  if (!cfg || !st) throw Error(L.repo + " has no " + (cfg ? "safetensors weights" : "config.json") + "." + runs);
  if (refresh && (!L.find("tokenizer.json") || !L.find("tokenizer.json")->size))
    throw Error(L.repo + ": the incoming revision has no usable tokenizer.json.");
  auto matches = [&](const std::string& data) {
    return cfg->size == data.size() && (!cfg->sha256.empty() ? sha256_of(data) == cfg->sha256
                                                          : cfg->blob.empty() || git_blob_of(data) == cfg->blob);
  };
  std::string config;
  if (refresh && (keep_local_config || !cfg->sha256.empty() || !cfg->blob.empty())) config = read_text(dir + "/config.json");
  if (!keep_local_config && (config.empty() || !matches(config))) {
    HttpResult r = get_retry(c, auth, L.repo, file_url(L.repo, L.commit, "config.json"));
    if (g_stop) throw Stopped("Download stopped. Run the same command again to continue where it stopped.");
    if (!r.ok()) throw Error(failure(r, L.repo, L.revision, "config.json of " + L.repo));
    if (!matches(r.body)) throw Error(L.repo + ": config.json does not match the incoming revision's size or checksum.");
    config = std::move(r.body);
  }
  for (const auto& f : L.files)
    if (&f != cfg && keep_file(f.path) && strcasecmp(f.path.c_str(), cfg->path.c_str()) == 0)
      throw Error(L.repo + ": ambiguous config.json filename " + f.path + ".");
  json j;
  try {
    j = json::parse(config);
  } catch (...) {
    throw Error(L.repo + ": its config.json is not valid JSON.");
  }
  const json t = j.contains("text_config") ? j["text_config"] : j;
  RepoCheck checked{std::move(config)};
  if (qwen4_family(j)) {
    if (const std::string why = qwen4_refusal(j, L.repo); !why.empty()) throw Error(why);
    if (qwen4_ple_layer(j) >= 0) checked.ple_table = &required_ple_table(L, dir);
  }
  if (j.value("model_type", std::string()) == "flint") {
    const json q = j.value("quantization", json::object());
    if (!q.is_object() || (q.value("bits", 0) != 4 && q.value("bits", 0) != 8) || q.value("group_size", 0) != 64)
      throw Error(L.repo + " is a Flint checkpoint Kapitsa does not run: it runs Flint in MLX 4- or 8-bit group 64, "
                           "as Recursive's 4-bit export, RecursiveSI/flint-int4 (`kapitsa pull flint`).");
    return checked;
  }
  if (!t.contains("linear_num_value_heads") || !t.contains("num_hidden_layers"))
    throw Error(L.repo + " is a " + j.value("model_type", std::string("different")) + " model." + runs);
  const json q = j.value("quantization", json::object());
  if (!q.is_object() || q.empty()) return checked;  // unquantized (bf16): runs as is
  // the default format and every per-module one (mixed recipes)
  auto check = [&](const json& e) {
    const int bits = e.value("bits", q.value("bits", 0)), gs = e.value("group_size", q.value("group_size", 64));
    const std::string mode = e.value("mode", q.value("mode", std::string("affine")));
    // (8-bit group 128 loads as group 64: each group's scale and bias twice, exactly)
    const bool ok = mode == "affine" && ((gs == 64 && (bits == 3 || bits == 4 || bits == 5 || bits == 6 || bits == 8)) ||
                                         (gs == 32 && bits == 4) || (gs == 128 && bits == 8));
    if (!ok)
      throw Error(L.repo + " is quantized as " + mode + " " + std::to_string(bits) + "-bit, group " + std::to_string(gs) +
                  "." + runs + " Try its MLX 4-bit, 6-bit, 8-bit or bf16 conversion.");
  };
  check(q);
  for (auto& [k, v] : q.items())
    if (v.is_object()) check(v);
  return checked;
} catch (const json::exception&) {
  throw Error(L.repo + ": its config.json has fields with invalid types or values.");
}

bool keep_file(const std::string& p) {  // files of a generic repo worth fetching: the top level, no other formats
  if (p.find('/') != std::string::npos || p == ".gitattributes") return false;
  if (p == "ngram_table.bin") return true;  // the EXL3 Qwen3.8-Flash-Next packs: the n-gram table (safetensors inside)
  for (const char* x : {".gguf", ".bin", ".pt", ".pth", ".onnx", ".h5", ".msgpack", ".ckpt", ".png", ".jpg", ".jpeg",
                        ".gif", ".webp", ".mp4"}) {
    const size_t n = strlen(x);
    if (p.size() >= n && p.compare(p.size() - n, n, x) == 0) return false;
  }
  return true;
}

}  // namespace

// ---------------------------------------------------------------- public

namespace detail {
ojson catalog_gguf_metadata(const ojson& imported, const GgufFile& g) {
  ojson metadata = imported.value("gguf", ojson::object());
  metadata["path"] = g.path;
  metadata["sha256"] = g.sha256;
  metadata["size"] = g.size;
  if (!metadata.contains("conversions")) metadata["conversions"] = ojson::object();
  return metadata;
}
}  // namespace detail

std::string hf_hub_dir() { return hf_cache_root(); }

std::string sha256_file(const std::string& path) {
  std::string s;
  if (!hash_file(path, &s, nullptr)) throw Error("Can't read " + tilde(path) + ".");
  return s;
}

static uint64_t installed_file_size(const json& file) {
  return file.value("installed_size", file.at("size").get<uint64_t>());
}

bool is_complete(const std::string& dir) {
  try {
    const json m = json::parse(read_text(manifest_path(dir)));
    for (const auto& f : m.at("files")) {
      const auto path = dir + "/" + f.at("path").get<std::string>();
      uint64_t sz;
      if (!file_size(path, sz)) return false;
      if (sz != installed_file_size(f) &&
          (sz != f.at("size").get<uint64_t>() || !matches_digest(path, f.value("sha256", ""), f.value("blob", ""), true)))
        return false;
    }
    return true;
  } catch (...) {
    return false;
  }
}

// What a plan's `.complete` holds: the variant's repo at its revision, a GGUF variant's conversion, its companions
std::string plan_want(const Variant& m) {
  std::string want = m.repo + "@" + m.revision;
  // a GGUF variant's plan is the import's: planned again by another Kapitsa, whose conversion may differ
  if (!m.gguf.path.empty()) want += "\ngguf " + m.gguf.path + " " + m.gguf.sha256 + "\nkapitsa " KAPITSA_VERSION;
  for (const auto& c : m.companions) want += "\n" + c.kind + " " + c.repo + "@" + c.revision;
  return want;
}

bool is_plan(const std::string& dir) { return dir.rfind(home_dir(), 0) == 0 && dir.find("/plans/") != std::string::npos; }

bool plan_is_current(const std::string& dir) {
  if (!is_plan(dir)) return false;
  try {  // a plan has no manifest: its `.complete` holds what it was planned as
    const ModelRef r = resolve(dir.substr(dir.find_last_of('/') + 1));
    if (r.kind == ModelRef::kCatalog) return read_text(dir + "/.complete") == plan_want(*r.variant);
  } catch (const std::exception&) {  // not a catalog name
  }
  return !read_text(dir + "/.complete").empty();  // a plan of a Hugging Face repo, or a folder of its own: complete
}

// Language weights, including MLX's separately sharded language model. A vision tower or MTP head alone is not a model.
static const std::regex kWeightsFile(R"((^|/)((model(-language-model)?-)?\d+-of-\d+|model|weights)\.safetensors$)");
// Bigger than any header in the catalog (a shard's is a few hundred KB, the MTP head's a few KB): the height of a header.
static constexpr uint64_t kHeaderBytes = 1024 * 1024;

// Whether a plan's model is on this Mac: planned, and its folder holding the weights. Planning writes none of them (the
// files a plan lists are config.json and the safetensors headers), so a plan is only planned from its headers until
// the model is downloaded into that folder; a GGUF variant's plan is its conversion, written where it is planned.
bool plan_has_model(const std::string& dir) {
  // planning writes the files the plan lists as their headers, a few hundred KB each: one file that is a weights file
  // and is bigger than a header is the model, and it is here whether or not another file of the plan is still a header.
  // So the first such file answers true, and the order the files come in does not decide the answer: a downloaded
  // model.safetensors stays the model beside a header-sized file of another name, and one written shard of a split
  // file is the model while the rest are still headers.
  for (std::error_code ec; const auto& e : std::filesystem::directory_iterator(dir, ec)) {
    const std::string f = e.path().filename().string();
    if (!e.is_regular_file() || !std::regex_search(f, kWeightsFile)) continue;
    uint64_t size = 0;
    if (file_size(dir + "/" + f, size) && size >= kHeaderBytes) return true;
  }
  // GGUF planning uses a full-logical-size sparse input containing only its header. Only a completed retained import
  // certifies the configured payload: its marker, listed size and every other listed file must agree.
  try {
    const json m = json::parse(read_text(manifest_path(dir)));
    if (!m.at("gguf").value("retained", false)) return false;
    const std::string payload = json::parse(read_text(dir + "/config.json")).at("gguf_file").get<std::string>();
    for (const auto& f : m.at("files"))
      if (f.at("path").get<std::string>() == payload && f.at("size").get<uint64_t>() > 0) return is_complete(dir);
  } catch (const std::exception&) {
  }
  return false;
}

bool is_current(const ModelRef& ref) {
  if (ref.kind == ModelRef::kLocal) return true;
  if (!is_complete(ref.dir)) return false;
  if (ref.kind != ModelRef::kCatalog) return true;
  // a catalog model: the files of the revisions this Kapitsa pins (a newer Kapitsa may pin newer ones)
  try {
    const json m = json::parse(read_text(manifest_path(ref.dir)));
    std::vector<std::string> have, want;
    for (const auto& c : m.at("companions")) have.push_back(c.at("kind").get<std::string>() + " " + c.at("repo").get<std::string>() + "@" + c.at("revision").get<std::string>());
    for (const auto& c : ref.variant->companions) want.push_back(c.kind + " " + c.repo + "@" + c.revision);
    std::sort(have.begin(), have.end());
    std::sort(want.begin(), want.end());
    // a GGUF variant: the conversion of the pinned file
    const std::string& gguf = ref.variant->gguf.sha256;
    if (!gguf.empty() && (!m.contains("gguf") || m["gguf"].value("sha256", "") != gguf)) return false;
    return m.at("revision").get<std::string>() == ref.revision && have == want;
  } catch (...) {
    return false;
  }
}

namespace {

// After a failed first attempt: drop a model folder that holds nothing yet (a mistyped repo leaves no trace).
void remove_if_empty(const std::string& dir) {
  bool content = false;
  std::vector<std::string> stack{dir};
  while (!stack.empty() && !content) {
    const std::string d = stack.back();
    stack.pop_back();
    if (DIR* dd = opendir(d.c_str())) {
      while (dirent* e = readdir(dd)) {
        const std::string n = e->d_name;
        if (n == "." || n == "..") continue;
        const std::string p = d + "/" + n;
        if (is_dir(p)) stack.push_back(p);
        else if (!(d == dir + "/.kapitsa" && n == "lock")) content = true;
      }
      closedir(dd);
    }
  }
  if (!content) {
    unlink((dir + "/.kapitsa/lock").c_str());
    rmdir((dir + "/.kapitsa/parts").c_str());
    rmdir((dir + "/.kapitsa").c_str());
    rmdir(dir.c_str());
  }
}

constexpr std::string_view kRepairPrefix = ".kapitsa-pin-repair.";
constexpr char kRepairOwner[] = "com.naceai.kapitsa.pin-repair.v1";

bool pinned_ref(const ModelRef& ref) { return ref.kind == ModelRef::kRepo && !ref.revision.empty(); }
bool unpinned_ref(const ModelRef& ref) { return ref.kind == ModelRef::kRepo && ref.revision.empty(); }

bool store_slot(const std::string& dir) {
  const auto leaf = std::filesystem::path(dir).filename().native();
  return dirname_of(dir) == models_dir() && !leaf.empty() && leaf.front() != '.';
}

enum class GuardMode { Write, TryWrite, Read, Check, List };

bool pinned_slot(const std::filesystem::path& dir) { return dir.filename().native().find('@') != std::string::npos; }
bool repo_slot(const std::filesystem::path& dir) {
  return pinned_slot(dir) || dir.filename().native().find("--") != std::string::npos;
}

struct SlotLock {
  static std::string path(const std::string& dir, const std::string& root = models_dir()) {
    return root + "/.kapitsa-model-locks/" + std::filesystem::path(dir).filename().native();
  }

  static Fd open_lock(const std::string& dir, GuardMode mode, const std::string& root = models_dir()) {
    const auto p = path(dir, root);
    const bool write = mode == GuardMode::Write || mode == GuardMode::TryWrite;
    const bool create = write || mode == GuardMode::Read;
    if (create) mkdirs(dirname_of(p));
    Fd parent(open(dirname_of(p).c_str(), O_RDONLY | O_DIRECTORY | O_NOFOLLOW | O_CLOEXEC));
    Fd f(parent.get() < 0 ? -1 : openat(parent.get(), std::filesystem::path(p).filename().c_str(),
                                      O_RDONLY | O_NOFOLLOW | O_CLOEXEC | O_NONBLOCK | (create ? O_CREAT : 0), 0600));
    struct stat st;
    int err = 0;
    if (f.get() < 0 || fstat(f.get(), &st) != 0) err = errno;
    else if (!S_ISREG(st.st_mode) || st.st_nlink != 1) err = EINVAL;
    else if (flock(f.get(), (write ? LOCK_EX : LOCK_SH) | LOCK_NB) != 0) err = errno;
    if (!err) return f;
    if (mode == GuardMode::TryWrite && err == EWOULDBLOCK) return Fd();
    if (mode == GuardMode::List || (mode == GuardMode::Check && err == ENOENT)) return Fd();
    if (err == EWOULDBLOCK) throw Error("Another kapitsa is using " + tilde(dir) + ". Try again when it finishes.");
    throw Error("Can't lock " + tilde(dir) + ": " + strerror(err) + ".");
  }

  // Keep the guard beside the model and leave its name in place even after rm.
  explicit SlotLock(const std::string& dir, GuardMode mode = GuardMode::Write) : fd(open_lock(dir, mode)) {}

  bool owns(const std::string& dir) const {
    struct stat a, b;
    return fstat(fd.get(), &a) == 0 && lstat(path(dir).c_str(), &b) == 0 && a.st_dev == b.st_dev && a.st_ino == b.st_ino;
  }
  bool unchanged(const std::string& dir) const {
    return fd.get() >= 0 || SlotLock(dir, GuardMode::Check).fd.get() < 0;
  }
  Fd fd;
};

struct PinLocks {
  PinLocks(const std::string& dir, const ModelRef* pin, GuardMode mode = GuardMode::Write)
      : canonical(pin && !pin->canonical_pin_dir.empty()
                      ? std::optional<SlotLock>(std::in_place, pin->canonical_pin_dir, mode) : std::nullopt),
        physical(dir, mode) {}

  bool owns(const std::string& dir) const { return physical.owns(dir) || (canonical && canonical->owns(dir)); }

  // Losing a legacy manifest changes resolution, not which explicit pin rm and pull must exclude.
  std::optional<SlotLock> canonical;
  SlotLock physical;
};

struct RepairOwner {
  std::string dir, pin;
  uint64_t original = 0, replacement = 0;
  dev_t device = 0;  // read from scratch, not saved across remounts

  static json identity(const struct stat& st) {
    return {uint64_t(st.st_ino), st.st_birthtimespec.tv_sec, st.st_birthtimespec.tv_nsec};
  }

  void mark(const std::string& scratch) const {
    struct stat st;
    if (lstat(scratch.c_str(), &st) != 0) throw Error(disk_error(errno, scratch));
    const auto data = json{{"slot", std::filesystem::path(dir).filename().native()}, {"pin", pin},
                           {"scratch", identity(st)}, {"original", original}, {"replacement", replacement}}.dump();
    if (setxattr(scratch.c_str(), kRepairOwner, data.data(), data.size(), 0, XATTR_NOFOLLOW) != 0)
      throw Error("Can't mark " + tilde(scratch) + ": " + strerror(errno) + ".");
  }

  static RepairOwner read(const std::string& scratch) {
    struct stat st;
    if (lstat(scratch.c_str(), &st) != 0 || !S_ISDIR(st.st_mode)) return {};
    char data[4096];
    const auto n = getxattr(scratch.c_str(), kRepairOwner, data, sizeof(data), 0, XATTR_NOFOLLOW);
    if (n <= 0) return {};
    try {
      const auto j = json::parse(data, data + n);
      const auto slot = j.at("slot").get<std::string>();
      if (slot.empty() || slot.front() == '.' || slot.find('/') != slot.npos || slot.find('\0') != slot.npos ||
          j.at("scratch") != identity(st)) return {};
      return {models_dir() + "/" + slot, j.at("pin").get<std::string>(), j.at("original").get<uint64_t>(),
              j.at("replacement").get<uint64_t>(), st.st_dev};
    } catch (const json::exception&) {
      return {};
    }
  }
};

std::vector<std::string> repair_stages() {
  std::vector<std::string> stages;
  if (DIR* d = opendir(models_dir().c_str())) {
    while (dirent* e = readdir(d))
      if (std::string_view(e->d_name).starts_with(kRepairPrefix)) stages.push_back(models_dir() + "/" + e->d_name);
    closedir(d);
  }
  return stages;
}

void remove_tree(const std::string& path) {
  std::error_code ec;
  std::filesystem::remove_all(path, ec);
  if (ec) throw Error("Can't delete " + tilde(path) + ": " + ec.message() + ".");
}

bool same_slot(const std::string& a, const std::string& b) {
  struct stat x, y;
  return a == b || (lstat(a.c_str(), &x) == 0 && lstat(b.c_str(), &y) == 0 && S_ISDIR(x.st_mode) &&
                    S_ISDIR(y.st_mode) && x.st_dev == y.st_dev && x.st_ino == y.st_ino);
}

bool owned_repair(const RepairOwner& owner, const std::string& dir, const ModelRef* pin) {
  if (owner.dir.empty()) return false;
  if (same_slot(dir, owner.dir)) return true;
  if (!pin) return false;
  if (owner.pin == pin->name || same_slot(pin->canonical_pin_dir, owner.dir)) return true;
  // Slash and dash revisions can flatten to the same legacy slot. Require the original revision too.
  const auto at = owner.pin.find('@');
  return at != std::string::npos && std::string_view(owner.pin).substr(at + 1) == pin->revision &&
         same_slot(pin->legacy_pin_dir, owner.dir);
}

CacheRemoval reclaim_repairs(const PinLocks& lock, const std::string& dir, const ModelRef* pin, bool measure = false) {
  CacheRemoval result;
  for (const auto& scratch : repair_stages()) {
    const auto owner = RepairOwner::read(scratch);
    if (!owned_repair(owner, dir, pin)) continue;
    std::optional<SlotLock> legacy;
    if (!lock.owns(owner.dir)) {
      legacy.emplace(owner.dir);
      const auto current = RepairOwner::read(scratch);
      if (!owned_repair(current, dir, pin) || !legacy->owns(current.dir)) continue;
    }
    if (measure) result.bytes += freeable_bytes(scratch);
    remove_tree(scratch);
    result.removed = true;
  }
  return result;
}

[[noreturn]] void repair_metadata_error(const std::string& path, int error = errno) {
  throw Error("Can't preserve pinned repair metadata at " + tilde(path) + ": " + strerror(error) + ".");
}

std::map<std::string, std::string> repair_xattrs(const std::string& path) {
  const ssize_t size = listxattr(path.c_str(), nullptr, 0, XATTR_NOFOLLOW);
  if (size < 0) repair_metadata_error(path);
  std::vector<char> names(size);
  const ssize_t listed = listxattr(path.c_str(), names.data(), names.size(), XATTR_NOFOLLOW);
  if (listed < 0) repair_metadata_error(path);
  if (listed != size) repair_metadata_error(path, EBUSY);
  std::map<std::string, std::string> attrs;
  for (size_t pos = 0; pos < names.size();) {
    const std::string name(names.data() + pos);
    pos += name.size() + 1;
    const ssize_t length = getxattr(path.c_str(), name.c_str(), nullptr, 0, 0, XATTR_NOFOLLOW);
    if (length < 0) repair_metadata_error(path);
    std::string value(length, '\0');
    const ssize_t got = getxattr(path.c_str(), name.c_str(), value.data(), value.size(), 0, XATTR_NOFOLLOW);
    if (got < 0) repair_metadata_error(path);
    if (got != length) repair_metadata_error(path, EBUSY);
    attrs.emplace(name, std::move(value));
  }
  return attrs;
}

using RepairAcl = std::unique_ptr<std::remove_pointer_t<acl_t>, decltype(&acl_free)>;

RepairAcl repair_acl(const std::string& path) {
  RepairAcl acl(acl_get_link_np(path.c_str(), ACL_TYPE_EXTENDED), acl_free);
  if (!acl && errno != ENOENT) repair_metadata_error(path);
  return acl;
}

std::vector<char> acl_bytes(const std::string& path, acl_t acl) {
  if (!acl) return {};
  const ssize_t size = acl_size(acl);
  if (size < 0) repair_metadata_error(path);
  std::vector<char> bytes(size);
  if (acl_copy_ext(bytes.data(), acl, size) < 0) repair_metadata_error(path);
  return bytes;
}

void preserve_repair_metadata(const std::string& installed, const std::string& staged) {
  struct stat src, dst;
  if (lstat(staged.c_str(), &dst) != 0) repair_metadata_error(staged);
  if (lstat(installed.c_str(), &src) != 0) {
    if (errno == ENOENT) return;
    repair_metadata_error(installed);
  }
  if ((src.st_mode & S_IFMT) != (dst.st_mode & S_IFMT) || (src.st_dev == dst.st_dev && src.st_ino == dst.st_ino)) return;

  if (S_ISDIR(src.st_mode)) {
    for (const auto& e : std::filesystem::directory_iterator(staged))
      preserve_repair_metadata(installed + "/" + e.path().filename().native(), e.path().native());
  }

  const auto old_attrs = repair_xattrs(installed), new_attrs = repair_xattrs(staged);
  const auto old_acl = repair_acl(installed);
  const auto new_acl = repair_acl(staged);
  const bool replace_acl = acl_bytes(installed, old_acl.get()) != acl_bytes(staged, new_acl.get());
  if (replace_acl && new_acl) {
    const RepairAcl empty(acl_init(0), acl_free);
    if (!empty || acl_set_link_np(staged.c_str(), ACL_TYPE_EXTENDED, empty.get()) != 0) repair_metadata_error(staged);
  }

  const mode_t mode = src.st_mode & ALLPERMS;
  mode_t staged_mode = dst.st_mode & ALLPERMS;
  if (old_attrs != new_attrs && !S_ISLNK(src.st_mode) && !(staged_mode & S_IWUSR)) {
    staged_mode |= S_IWUSR;
    if (lchmod(staged.c_str(), staged_mode) != 0) repair_metadata_error(staged);
  }
  for (const auto& [name, value] : new_attrs)
    if (!old_attrs.contains(name) && removexattr(staged.c_str(), name.c_str(), XATTR_NOFOLLOW) != 0)
      repair_metadata_error(staged);
  for (const auto& [name, value] : old_attrs) {
    const auto it = new_attrs.find(name);
    if ((it == new_attrs.end() || it->second != value) &&
        setxattr(staged.c_str(), name.c_str(), value.data(), value.size(), 0, XATTR_NOFOLLOW) != 0)
      repair_metadata_error(staged);
  }
  if (mode != staged_mode && lchmod(staged.c_str(), mode) != 0) repair_metadata_error(staged);
  if (replace_acl && old_acl && acl_set_link_np(staged.c_str(), ACL_TYPE_EXTENDED, old_acl.get()) != 0)
    repair_metadata_error(staged);
  if (mode != staged_mode || replace_acl) {
    if (lstat(staged.c_str(), &dst) != 0) repair_metadata_error(staged);
    if ((dst.st_mode & ALLPERMS) != mode) repair_metadata_error(staged, EPERM);
  }
}

struct PinnedRepair {
  std::string scratch;
  RepairOwner owner;

  std::string stage(const ModelRef& ref) {
    const auto& dir = ref.dir;
    namespace fs = std::filesystem;
    const auto meta = dir + "/.kapitsa";
    const auto parts = meta + "/parts";
    const auto lock = meta + "/lock";
    struct stat root;
    if (lstat(dir.c_str(), &root) != 0 || !S_ISDIR(root.st_mode) ||
        !fs::is_directory(fs::symlink_status(meta)) || !fs::is_regular_file(fs::symlink_status(lock)))
      throw Error("Can't stage a pinned repair for " + tilde(dir) + ".");
    for (const auto& entry : fs::recursive_directory_iterator(dir)) {
      const auto& p = entry.path().native();
      struct stat st;
      if (lstat(p.c_str(), &st) != 0 || st.st_dev != root.st_dev ||
          (!S_ISREG(st.st_mode) && !S_ISDIR(st.st_mode) &&
           (!S_ISLNK(st.st_mode) || p == parts || p.starts_with(parts + "/"))))
        throw Error("Can't stage a pinned repair with " + tilde(p) + ".");
    }
    std::string tmp = dirname_of(dir) + "/.kapitsa-pin-repair.XXXXXX";
    if (!mkdtemp(tmp.data())) throw Error(disk_error(errno, tmp));
    scratch = std::move(tmp);
    owner = {dir, ref.name, uint64_t(root.st_ino)};
    // Mark the scratch root before any payload exists. Its xattr survives partial deletion of the tree.
    owner.mark(scratch);
    const auto dst = scratch + "/model";
    if (copyfile(dir.c_str(), dst.c_str(), nullptr, COPYFILE_CLONE | COPYFILE_ACL | COPYFILE_RECURSIVE) != 0)
      throw Error(disk_error(errno, dst));
    const auto staged_lock = dst + "/.kapitsa/lock";
    // The existing download lock must still name the same inode after the exchange.
    if (unlink(staged_lock.c_str()) != 0 || link(lock.c_str(), staged_lock.c_str()) != 0)
      throw Error(disk_error(errno, staged_lock));
    return dst;
  }

  void before_swap(const std::string& staged) {
    struct stat st;
    if (lstat(staged.c_str(), &st) != 0) throw Error(disk_error(errno, staged));
    // The inode in the installed slot tells which side of RENAME_SWAP won, even after an immediate kill.
    owner.replacement = st.st_ino;
    owner.mark(scratch);
  }

  ~PinnedRepair() {
    if (scratch.empty()) return;
    try {
      remove_tree(scratch);
    } catch (const Error& e) {
      fprintf(stderr, "%s\n", e.what());
    }
  }
};

struct ManagedFile : RemoteFile {
  uint64_t installed_size;
};
using ManagedFiles = std::map<std::string, ManagedFile>;

bool same_upstream_bytes(const RemoteFile& old, const RemoteFile& incoming) {
  if (old.size != incoming.size) return false;
  if (!old.sha256.empty() && !incoming.sha256.empty()) return old.sha256 == incoming.sha256;
  return !old.blob.empty() && !incoming.blob.empty() && old.blob == incoming.blob;
}

struct RefreshFiles {
  std::set<std::string> removed;
  std::map<std::string, uint64_t> retained;
};

bool safe_repo_filename(const std::string& name) {
  return !name.empty() && name != "." && name != ".." && name.find('/') == name.npos &&
         name.find('\0') == name.npos && strcasecmp(name.c_str(), ".kapitsa") != 0;
}

ManagedFiles managed_files(const json& receipt) {
  ManagedFiles managed;
  for (const auto& f : receipt.at("files")) {
    ManagedFile file{{f.at("path").get<std::string>(), f.at("size").get<uint64_t>(),
                      f.value("sha256", ""), f.value("blob", "")}, installed_file_size(f)};
    const auto name = file.path;
    if (!safe_repo_filename(name) || !managed.emplace(name, std::move(file)).second)
      throw Error("Invalid or duplicate installed filename: " + name + ".");
  }
  return managed;
}

std::set<std::string> entries(const std::string& dir) {
  std::set<std::string> names;
  for (const auto& e : std::filesystem::directory_iterator(dir)) names.insert(e.path().filename().native());
  return names;
}

bool can_keep_local_edit(std::string name) {
  for (auto& c : name) c = char(std::tolower(static_cast<unsigned char>(c)));
  return !name.ends_with(".safetensors") && !name.ends_with(".safetensors.index.json") &&
         name != "tokenizer.json" && name != kPleMerged;
}

// Plan with exact directory entries, and let the destination filesystem detect aliasing between incoming names.
RefreshFiles prepare_refresh(const Listing& main, const ManagedFiles& managed,
                             const std::string& stage, const std::string& scratch, bool keep_local_edits) {
  const auto probe = scratch + "/names";
  mkdirs(probe + "/.kapitsa");
  std::set<std::string> incoming;
  for (const auto& f : main.files) {
    if (!keep_file(f.path)) continue;
    if (!safe_repo_filename(f.path) || mkdir((probe + "/" + f.path).c_str(), 0700) != 0)
      throw Error(main.repo + ": invalid or colliding incoming filename " + f.path + ".");
    incoming.insert(f.path);
  }
  const auto names = entries(stage);
  RefreshFiles plan;
  for (const auto& [name, _] : managed) {
    if (incoming.contains(name)) continue;
    plan.removed.insert(name);
    if (!names.contains(name)) continue;  // never prune an alternate spelling or an unmanaged entry
    const auto path = stage + "/" + name;
    if (!std::filesystem::is_regular_file(std::filesystem::symlink_status(path)))
      throw Error("Can't remove " + name + ": not a regular file from the installed revision.");
    if (unlink(path.c_str()) != 0) throw Error(disk_error(errno, path));
  }
  for (const auto& name : incoming) {
    const auto status = std::filesystem::symlink_status(stage + "/" + name);
    if (std::filesystem::exists(status) &&
        (!std::filesystem::is_regular_file(status) || !names.contains(name) || !managed.contains(name)))
      throw Error("Can't replace " + name + ": not a regular file from the installed revision. Move it aside and try again.");
  }
  if (keep_local_edits) {
    for (const auto& f : main.files) {
      if (!incoming.contains(f.path) || !names.contains(f.path) || !can_keep_local_edit(f.path)) continue;
      const auto old = managed.find(f.path);
      uint64_t size;
      if (old != managed.end() && same_upstream_bytes(old->second, f) && file_size(stage + "/" + f.path, size))
        plan.retained.emplace(f.path, size);
    }
  }
  return plan;
}

// Fingerprint the live tree that was cloned, including untracked files. Linking the download guard changes its ctime.
using TreeStamp = std::map<std::string, struct stat>;
TreeStamp snapshot_tree(const std::string& dir) {
  TreeStamp stamp;
  auto add = [&](const std::string& p) {
    if (p == dir + "/.kapitsa/lock") return;
    auto& st = stamp[p];
    if (lstat(p.c_str(), &st) != 0) throw Error(disk_error(errno, p));
    if (!S_ISDIR(st.st_mode) && st.st_nlink > 1)
      throw Error("Can't refresh with the hard-linked file " + tilde(p) + ". The installed copy was kept.");
  };
  add(dir);
  for (const auto& e : std::filesystem::recursive_directory_iterator(dir)) add(e.path().native());
  return stamp;
}

void require_same_tree(const TreeStamp& before, const std::string& dir) {
  const auto after = snapshot_tree(dir);
  for (const auto& [path, a] : before) {
    const auto it = after.find(path);
    if (it != after.end()) {
      const auto& b = it->second;
      if (a.st_dev == b.st_dev && a.st_ino == b.st_ino && a.st_size == b.st_size && a.st_mode == b.st_mode &&
          a.st_ctimespec.tv_sec == b.st_ctimespec.tv_sec && a.st_ctimespec.tv_nsec == b.st_ctimespec.tv_nsec) continue;
    }
    throw Error(tilde(path) + " changed during refresh. The installed copy was kept; try again.");
  }
  if (before.size() != after.size()) throw Error(tilde(dir) + " changed during refresh. The installed copy was kept; try again.");
}

// Compare anything the exchange would replace or remove to the installed revision, not to the incoming listing.
void check_replacement(HttpClient& api, HubAuth& auth, const ModelRef& ref, const json& old,
                       const ManagedFiles& managed, const std::string& stage, const ojson& files,
                       const RefreshFiles& plan, bool force, bool refresh) {
  const auto names = entries(ref.dir);
  const auto old_commit = old.value("commit", "");
  std::optional<Listing> legacy;
  bool tried_legacy = false;
  std::string conflicts;
  auto check = [&](const std::string& name, bool remove) {
    if (g_stop) throw Stopped("Refresh stopped. The installed copy is unchanged.");
    if (refresh && !names.contains(name)) return;  // new target, missing file, or a checked case-only rename
    const std::string action = remove ? "remove" : "replace";
    const auto path = ref.dir + "/" + name;
    struct stat st;
    if (lstat(path.c_str(), &st) != 0) {
      if (errno != ENOENT) throw Error(disk_error(errno, path));
      return;
    }
    const auto named = tilde(path);
    if (!S_ISREG(st.st_mode)) throw Error("Can't " + action + " " + named + ": not a regular file.");
    const auto it = managed.find(name);
    if (it == managed.end() || !names.contains(name))
      throw Error("Can't " + action + " " + named + ": not a file from the installed revision. Move it aside and try again.");
    if (force) return;
    const auto& f = it->second;
    std::string local, blob;
    if (!hash_file(path, &local, f.sha256.empty() ? &blob : nullptr, true)) throw Error("Can't verify " + named + ".");
    if ((!f.sha256.empty() && local == f.sha256) || (!f.blob.empty() && blob == f.blob)) return;
    if (!remove) {
      std::string staged;
      if (!hash_file(stage + "/" + name, &staged, nullptr, true)) throw Error("Can't verify the staged copy of " + named + ".");
      if (local == staged) return;  // the swap would keep these bytes, even if the old digest is unknown
    }
    if (f.sha256.empty() && f.blob.empty() && uint64_t(st.st_size) == f.size && is_commit(old_commit)) {
      if (!tried_legacy) {
        tried_legacy = true;
        try {
          auto listing = list_repo(api, auth, ref.repo, old_commit, true);
          if (listing.commit == old_commit) legacy = std::move(listing);
        } catch (const Stopped&) {
          throw;
        } catch (const Error&) {  // no old digest is available; refuse unless explicitly forced
        }
      }
      if (legacy) {
        const auto prev = std::find_if(legacy->files.begin(), legacy->files.end(),
                                       [&](const RemoteFile& e) { return e.path == f.path && e.size == f.size; });
        if (prev != legacy->files.end() && (!prev->sha256.empty() ? local == prev->sha256
                                                                 : !prev->blob.empty() && blob == prev->blob))
          return;
      }
    }
    conflicts += "Can't " + action + " " + named + ": its bytes have changed or can't be verified against the installed revision.\n";
  };
  for (const auto& name : plan.removed) check(name, true);
  for (const auto& f : files) {
    const auto& name = f.at("path").get_ref<const std::string&>();
    if (!plan.retained.contains(name)) check(name, false);
  }
  if (!conflicts.empty())
    throw Error(conflicts + "Back up all local edits before retrying with kapitsa pull --force " + ref.name + ".");
}

void ensure_impl(const ModelRef& ref, const PullOptions& opt, PinnedRepair& repair, bool cached_unpinned = false) {
  for (const auto& d : opt.from) {
    uint64_t sz;
    if (!is_dir(d) && !file_size(d, sz)) throw Error("--from " + d + ": no such folder or file.");
  }
  SignalGuard sig;
  // A folder Kapitsa did not download (no .kapitsa/: put there by hand or by another tool, e.g. a bundle that carries
  // the same weights): its files are checked against the pinned checksums and kept where they match, so only the files
  // that differ are fetched.
  const bool adopt = is_dir(ref.dir) && !is_dir(ref.dir + "/.kapitsa");
  mkdirs(ref.dir);
  FolderLock lock(ref.dir);
  const bool unpinned = unpinned_ref(ref);
  const bool complete = cached_unpinned || is_current(ref);
  if (complete && (!unpinned || opt.refresh == Refresh::None)) return;
  HubAuth auth;
  HttpClient api(30);
  // a GGUF variant: its pinned file, then the import (no file list to fetch)
  const bool gguf = ref.kind == ModelRef::kCatalog && !ref.variant->gguf.path.empty();
  if (gguf && !ref.variant->companions.empty()) throw Error("internal: " + ref.name + " is a GGUF variant with companions");
  // in a terminal: a spinner while the file lists come and files already here are checked
  std::unique_ptr<term::Spinner> spin;
  if (opt.progress && term::fancy())
    spin = std::make_unique<term::Spinner>(gguf ? "Preparing " + term::bold(ref.name) + term::dim(" (" + ref.variant->gguf.path + ")")
                                                : "Fetching the file list of " + term::bold(ref.name) + term::dim(" from " + endpoint_host()));
  else if (opt.progress && !gguf) fprintf(stderr, "Fetching the file list of %s from %s...\n", ref.name.c_str(), endpoint_host().c_str());

  const auto receipt = manifest_path(ref.dir);
  const auto receipt_status = ref.kind == ModelRef::kRepo ? std::filesystem::symlink_status(receipt) : std::filesystem::file_status{};
  const bool replace = std::filesystem::exists(receipt_status);
  const bool refresh = unpinned && replace;
  std::optional<json> previous;
  if (replace) {
    if (!std::filesystem::is_regular_file(receipt_status)) throw Error("Can't read the installed manifest at " + tilde(receipt) + ".");
    try {
      previous = json::parse(read_text(receipt));
      if (strcasecmp(previous->at("repo").get_ref<const std::string&>().c_str(), ref.repo.c_str()) != 0 ||
          previous->at("revision").get_ref<const std::string&>() != (unpinned ? "main" : ref.revision) ||
          !previous->at("files").is_array() || (refresh && !previous->at("commit").is_string()))
        throw Error("The installed manifest does not match " + ref.name + ".");
    } catch (const json::exception&) {
      throw Error("Can't read the installed manifest at " + tilde(receipt) + ".");
    }
  }
  const Listing main = gguf ? gguf_listing(ref) : list_repo(api, auth, ref.repo, ref.revision, replace);
  if (replace && !is_commit(main.commit))
    throw Error("Hugging Face did not identify the commit for " + ref.name + ".");
  const bool moved = replace && previous->value("commit", "") != main.commit;
  if (refresh && complete && !moved) return;

  const auto tree = refresh ? snapshot_tree(ref.dir) : TreeStamp{};
  const std::string dir = replace ? repair.stage(ref) : ref.dir;
  ManagedFiles managed;
  RefreshFiles plan;
  if (refresh || moved) {
    try {
      managed = managed_files(*previous);
    } catch (const json::exception&) {
      throw Error("Can't read the installed manifest at " + tilde(receipt) + ".");
    }
  }
  if (refresh) plan = prepare_refresh(main, managed, dir, repair.scratch, !opt.replace_local_edits);
  const bool keep_config = plan.retained.contains("config.json");
  const RepoCheck checked = ref.kind == ModelRef::kRepo ? check_supported(api, auth, main, refresh ? dir : ref.dir, refresh,
                                                                        keep_config)
                                                      : RepoCheck{};
  std::vector<std::unique_ptr<Target>> targets;
  ojson mfiles = ojson::array(), mcomp = ojson::array();
  uint64_t weights_bytes = 0;
  Target* ple_table = nullptr;
  auto add = [&](const Listing& L, const RemoteFile& f, const std::string& subdir) {
    auto t = std::make_unique<Target>();
    const std::string rel = subdir.empty() ? f.path : subdir + "/" + f.path;
    t->label = rel;
    t->size = f.size;
    t->sha256 = f.sha256;
    t->blob = f.sha256.empty() ? f.blob : "";
    t->id = !f.sha256.empty() ? f.sha256 : f.blob;
    if (refresh && t->id.empty()) t->id = L.commit + ":" + rel;
    if (replace && (rel.empty() || rel == "." || rel == ".." || rel.find('\0') != std::string::npos))
      throw Error(ref.repo + " lists an invalid filename.");
    t->final_path = dir + "/" + rel;
    const bool checked_config = !checked.config_bytes.empty() && rel == "config.json";
    const bool checked_table = &f == checked.ple_table;
    if ((replace || checked_config || checked_table) &&
        std::filesystem::is_symlink(std::filesystem::symlink_status(t->final_path)))
      throw Error((replace ? "Can't stage a replacement" : "Can't pull " + ref.name) +
                  " with the linked file " + tilde(ref.dir + "/" + rel) + ".");
    t->part_path = dir + "/.kapitsa/parts/" + rel + ".part";
    t->state_path = t->part_path + ".json";
    t->pieces.push_back(Piece{file_url(L.repo, L.commit, f.path), 0, 0, f.size, false, L.repo});
    std::string cache_repo = L.repo;
    for (size_t p; (p = cache_repo.find('/')) != std::string::npos;) cache_repo.replace(p, 1, "--");
    t->hf_cached = hf_cache_root() + "/models--" + cache_repo + "/snapshots/" + L.commit + "/" + f.path;
    ojson e{{"path", rel}, {"size", f.size}};
    if (!f.sha256.empty()) e["sha256"] = f.sha256;
    else if (!f.blob.empty()) e["blob"] = f.blob;
    const auto retained = plan.retained.find(rel);
    if (retained != plan.retained.end() && retained->second != f.size) e["installed_size"] = retained->second;
    mfiles.push_back(e);
    if (checked_config || retained != plan.retained.end()) return;
    if (checked_table) ple_table = t.get();
    targets.push_back(std::move(t));
  };
  for (const auto& f : main.files) {
    if (ref.kind == ModelRef::kCatalog ? f.path == ".gitattributes" : !keep_file(f.path)) continue;
    add(main, f, "");
    weights_bytes += f.size;
  }
  std::vector<std::string> extras;
  if (ref.kind == ModelRef::kCatalog) {
    for (const Companion& c : ref.variant->companions) {
      if (c.kind == "mtp-sidecar") {
        SidecarSource s;
        s.src = c.repo;
        s.rev = c.revision;
        s.http = &api;
        s.auth = &auth;
        const SidecarPlan p = plan_sidecar(s, c.repo, "post_norm");
        auto t = std::make_unique<Target>();
        const std::string rel = c.subdir.empty() ? "mtp.safetensors" : c.subdir + "/mtp.safetensors";
        t->label = rel + " (MTP head built from " + c.repo + ")";
        t->size = p.size;
        t->sha256 = c.sha256;
        t->id = c.sha256.empty() ? plan_id(p) : c.sha256;
        t->head = p.head;
        t->pieces = p.pieces;
        t->final_path = ref.dir + "/" + rel;
        t->part_path = ref.dir + "/.kapitsa/parts/" + rel + ".part";
        t->state_path = t->part_path + ".json";
        if (c.size && c.size != p.size)
          throw Error("The MTP head of " + ref.name + " would be " + std::to_string(p.size) + " bytes, not the expected " +
                      std::to_string(c.size) + ": " + c.repo + " changed. Please report this.");
        ojson e{{"path", rel}, {"size", p.size}};
        if (!c.sha256.empty()) e["sha256"] = c.sha256;
        mfiles.push_back(e);
        mcomp.push_back(ojson{{"kind", c.kind}, {"repo", c.repo}, {"revision", c.revision}, {"files", ojson::array({rel})}});
        targets.push_back(std::move(t));
        extras.push_back("MTP head " + fmt_bytes(p.size));
        continue;
      }
      const Listing L = list_repo(api, auth, c.repo, c.revision);
      ojson cf = ojson::array();
      uint64_t cbytes = 0;
      for (const auto& name : c.files) {
        const RemoteFile* f = L.find(name);
        if (!f) throw Error(c.repo + " has no " + name + " at " + c.revision.substr(0, 7) + ". Please report this.");
        add(L, *f, c.subdir);
        cf.push_back(c.subdir.empty() ? name : c.subdir + "/" + name);
        cbytes += f->size;
      }
      mcomp.push_back(ojson{{"kind", c.kind}, {"repo", c.repo}, {"revision", c.revision}, {"commit", L.commit}, {"files", cf}});
      extras.push_back((c.kind == "dflash2"    ? "DFlash2 drafter "
                        : c.kind == "dflash"   ? "DFlash drafter "
                        : c.kind == "lilicorr" ? "LiLiCorr drafter "
                        : c.kind == "dspark"   ? "DSpark drafter "
                                               : "MTP head ") +
                       fmt_bytes(cbytes));
    }
  }

  // what is already here: finished files, the Hugging Face cache, --from folders (or files), and the Nace Agent
  // app's copy of a catalog model (~/.nace/models/<key>, companions included): exact checksum matches only
  FromIndex from;
  for (const auto& d : opt.from) {
    uint64_t sz;
    if (is_dir(d)) from.scan(d, 3);
    else if (file_size(d, sz)) from.by_size.emplace(sz, d);
  }
  if (ref.kind == ModelRef::kCatalog) {
    std::string app = user_home() + "/.nace/models/" + ref.model->name + "-" + ref.variant->name;
    const std::string was = legacy_dir_name(*ref.model, *ref.variant);
    if (!is_dir(app) && !was.empty()) app = user_home() + "/.nace/models/" + was;
    if (is_dir(app)) {
      from.scan(app, 3);
      if (spin) spin->label("Checking Nace Agent's copy in " + tilde(app));
      else if (opt.progress) fprintf(stderr, "Checking Nace Agent's copy in %s...\n", tilde(app).c_str());
    }
  }
  if (spin && !opt.from.empty())
    spin->label("Checking the files in " + (opt.from.size() == 1 ? tilde(opt.from[0]) : std::string("the --from folders")) +
                " against the pinned checksums");
  else if (opt.progress && !opt.from.empty()) fprintf(stderr, "Checking the files in %s against the pinned checksums...\n",
                                                  opt.from.size() == 1 ? tilde(opt.from[0]).c_str() : "the --from folders");
  const dev_t dest_dev = device_of(ref.dir);
  std::vector<Target*> todo;
  std::vector<std::pair<std::string, Target*>> reuse;
  const std::string config_path = dir + "/config.json";
  ConfigPart config_part;
  if (!keep_config && !checked.config_bytes.empty()) config_part.stage(config_path, checked.config_bytes);
  uint64_t need = 0, total = checked.config_bytes.size();
  for (const auto& [name, size] : plan.retained)
    if (name != "config.json") total += size;
  uint64_t have = total;
  int n_hf = 0, n_from = 0;
  // A manifest that is no longer current is replaced once the files match the new listing. Check existing
  // files on every incomplete pull: a failed adoption or update can leave .kapitsa/ without a manifest, so neither
  // its presence nor a matching length proves the content. Checks run in parallel (8 files at a time).
  const auto manifest = manifest_path(dir);
  const bool recheck = ple_table ? std::filesystem::exists(std::filesystem::symlink_status(manifest))
                                 : unlink(manifest.c_str()) == 0;
  if (replace && !recheck) throw Error(disk_error(errno, manifest));
  std::vector<Target*> replace_after_ple, empty_after_ple;
  std::vector<char> matches(targets.size(), !refresh);
  {
    std::vector<size_t> check;
    uint64_t check_bytes = 0;
    for (size_t i = 0; i < targets.size(); ++i) {
      const Target& t = *targets[i];
      uint64_t sz;
      if (file_size(t.final_path, sz) && sz == t.size && (!t.sha256.empty() || !t.blob.empty())) {
        check.push_back(i);
        check_bytes += t.size;
      }
    }
    if (spin && !check.empty())
      spin->label("Checking the " + std::to_string(check.size()) + " files already in " + tilde(ref.dir) + term::dim(" (" + fmt_bytes(check_bytes) + ")") +
                  " against the pinned checksums");
    else if (opt.progress && !check.empty())
      fprintf(stderr, "Checking the %zu files already in %s (%s) against the pinned checksums...\n", check.size(),
              tilde(ref.dir).c_str(), fmt_bytes(check_bytes).c_str());
    std::atomic<size_t> next{0};
    std::vector<std::thread> th;
    for (int w = 0; w < kWorkers; ++w)
      th.emplace_back([&] {
        for (size_t k; (k = next.fetch_add(1)) < check.size();) {
          const Target& t = *targets[check[k]];
          std::string s256, s1;
          matches[check[k]] = hash_file(t.final_path, t.sha256.empty() ? nullptr : &s256, t.sha256.empty() ? &s1 : nullptr) &&
                              (t.sha256.empty() ? s1 == t.blob : s256 == t.sha256);
        }
      });
    for (auto& x : th) x.join();
  }
  int n_differ = 0;
  for (size_t i = 0; i < targets.size(); ++i) {
    auto& t = targets[i];
    total += t->size;
    uint64_t sz;
    if (file_size(t->final_path, sz) && sz == t->size) {
      if (matches[i]) {
        have += t->size;
        continue;
      }
      if (recheck && !ple_table) unlink(t->final_path.c_str());
      if (recheck && ple_table && t.get() != ple_table) replace_after_ple.push_back(t.get());
      ++n_differ;
    } else if (adopt && file_size(t->final_path, sz)) {
      ++n_differ;
    }
    if (t->size == 0) {
      if (ple_table) empty_after_ple.push_back(t.get());
      else write_atomic(t->final_path, "", repair.scratch);
      continue;
    }
    bool hf = false;
    const std::string src = reusable(*t, from, hf, refresh || t.get() == ple_table);
    if (!src.empty()) {
      reuse.emplace_back(src, t.get());
      (hf ? n_hf : n_from)++;
      if (device_of(src) != dest_dev) need += t->size;
      continue;
    }
    const uint64_t part = part_bytes(*t);
    have += part;
    need += t->size - part;
    todo.push_back(t.get());
  }
  // a GGUF variant: its import then writes the trunk beside the file (the experts are an APFS clone of it) and, as
  // `kapitsa import` does, leaves 6 GB free
  uint64_t margin = 1ull << 30;
  if (gguf) {
    if (spin) spin->label("Planning the import of " + term::bold(ref.variant->gguf.path) + term::dim(" (its header)"));
    ImportSize is;
    if (import_size(ref, &is)) need += is.write;
    margin = 6ull << 30;
  }
  uint64_t free = free_bytes(ref.dir);
  if (need + margin > free && opt.make_room) {  // a person at a terminal: which models to delete, asked
    if (spin) spin->done();
    spin.reset();
    if (opt.make_room(SpaceShort{ref.name, ref.dir, need, free > margin ? free - margin : 0})) free = free_bytes(ref.dir);
  }
  if (need + margin > free) {
    // the downloaded models that would make room, by what deleting each gives back
    std::vector<std::pair<uint64_t, std::string>> rm;
    for (const auto& m : installed())
      if (m.dir != ref.dir)
        if (const uint64_t b = freeable_bytes(m.dir); b >= (100ull << 20)) rm.emplace_back(b, m.name);
    std::sort(rm.rbegin(), rm.rend());
    std::string hint;
    for (size_t i = 0; i < rm.size() && i < 3; ++i)
      hint += std::string(i ? ", " : "") + "kapitsa rm " + rm[i].second + " (" + fmt_bytes(rm[i].first) + ")";
    throw Error("Not enough disk space for " + ref.name + ": it needs " + fmt_bytes(need) + " more and " +
                fmt_bytes(free > margin ? free - margin : 0) + " is free (keeping " + (gguf ? "6" : "1") +
                " GB spare) on the disk of " +
                tilde(models_dir()) + "." + (hint.empty() ? " Free some space," : " Deleting a model frees space: " + hint + ";") +
                " or set KAPITSA_HOME to a folder on a bigger disk.");
  }
  const bool tui = opt.progress && term::fancy();
  if (spin) spin->done();
  auto place_reuse = [&](const std::string& src, const Target& target, const std::string& dst) {
    place(src, dst, repair.scratch);
    if (refresh && !matches_target(target, dst, true))
      throw Error(tilde(src) + " changed while reusing " + target.label + ". The installed copy was kept; try again.");
  };
  if (ple_table) {
    const auto pending = std::find(todo.begin(), todo.end(), ple_table);
    const auto copy = std::find_if(reuse.begin(), reuse.end(), [&](const auto& entry) { return entry.second == ple_table; });
    if (copy != reuse.end()) place_reuse(copy->first, *ple_table, ple_table->part_path);
    if (pending != todo.end()) {
      Progress prog;
      prog.show = opt.progress;
      prog.tty = isatty(2);
      if (opt.progress) fprintf(stderr, "Downloading the required n-gram table (%s)...\n", ple_table->label.c_str());
      ple_table->defer_publish = true;
      std::vector<Target*> first{ple_table};
      download(first, prog, auth);
    }
    if (recheck && unlink(manifest.c_str()) != 0) throw Error(disk_error(errno, manifest));
    if (pending != todo.end() || copy != reuse.end()) {
      std::string err;
      if (!publish_part(*ple_table, err)) throw Error(err);
      if (pending != todo.end()) todo.erase(pending);
      if (copy != reuse.end()) reuse.erase(copy);
    }
    for (const auto* t : replace_after_ple) unlink(t->final_path.c_str());
    for (const auto* t : empty_after_ple) write_atomic(t->final_path, "", repair.scratch);
  }
  config_part.publish(config_path);
  for (auto& [src, t] : reuse) place_reuse(src, *t, t->final_path);
  if (tui && adopt && n_differ)
    term::line("  " + term::warn(term::kWarn) + " " + std::to_string(n_differ) + (n_differ == 1 ? " file here differs" : " files here differ") +
                   " from the pinned ones and will be replaced", stderr);
  else if (opt.progress && adopt && n_differ)
    fprintf(stderr, "%d file%s here differ%s from the pinned ones and will be replaced.\n", n_differ, n_differ == 1 ? "" : "s",
            n_differ == 1 ? "s" : "");
  if (tui && (n_hf || n_from))
    term::line("  " + term::accent(term::kOk) + " Reused " + std::to_string(n_hf + n_from) + (n_hf + n_from == 1 ? " file" : " files") +
                   " already on this Mac" +
                   term::dim(std::string(n_hf ? (n_from ? " (the Hugging Face cache and other folders" : " (the Hugging Face cache")
                                              : " (other folders") +
                             "; APFS clones take no extra space)"),
               stderr);
  else if (opt.progress && (n_hf || n_from))
    fprintf(stderr, "Reused %d file%s already on this Mac (%schecksums match; APFS clones take no extra space).\n",
            n_hf + n_from, n_hf + n_from == 1 ? "" : "s",
            n_hf ? (n_from ? "from the Hugging Face cache and other folders; " : "from the Hugging Face cache; ") : "");
  if (!todo.empty()) {
    Progress prog;  // its total is set by download(): what is fetched now
    prog.show = opt.progress;
    prog.tty = isatty(2);
    std::string what = (gguf ? ref.variant->gguf.path + " " : "weights ") + fmt_bytes(weights_bytes);
    if (tui) {
      for (const auto& e : extras) what += std::string(" ") + term::kDot + " " + e;
      term::line("  " + term::accent("↓") + " Downloading " + term::bold(ref.name) + "  " + term::dim(what), stderr);
      term::line("    " + term::dim(term::clip("into " + tilde(ref.dir) + (have ? " (" + fmt_bytes(have) + " already here)" : ""),
                                         term::columns() - 5)),
                 stderr);
    } else if (opt.progress) {
      for (const auto& e : extras) what += ", " + e;
      fprintf(stderr, "Downloading %s (%s) into %s%s\n", ref.name.c_str(), what.c_str(), tilde(ref.dir).c_str(),
              have ? (", " + fmt_bytes(have) + " already here").c_str() : "");
    }
    download(todo, prog, auth);
    if (tui)
      term::line("  " + term::accent(term::kOk) + " Downloaded " + fmt_bytes(prog.total) +
                     term::dim(" in " + fmt_duration(prog.secs()) + " (" +
                               std::to_string(int(double(prog.total) / 1e6 / std::max(0.001, prog.secs()))) + " MB/s)"),
                 stderr);
    else if (opt.progress)
      fprintf(stderr, "Downloaded %s in %s (%.0f MB/s).\n", fmt_bytes(prog.total).c_str(), fmt_duration(prog.secs()).c_str(),
              double(prog.total) / 1e6 / std::max(0.001, prog.secs()));
  }
  ojson m = refresh ? ojson(*previous) : ojson::object();
  m.update(ojson{{"name", ref.name}, {"repo", main.repo}, {"revision", main.revision}, {"commit", main.commit}});
  if (refresh)
    for (auto& f : mfiles)
      if (!f.contains("sha256") && !f.contains("blob")) f["sha256"] = sha256_file(dir + "/" + f.at("path").get<std::string>());
  if (ref.variant) {
    m["variant"] = ref.variant->name;
    m["quant"] = ref.variant->quant;
  }
  if (gguf) {
    // `kapitsa import` over the folder (--force): the conversion replaces it, the downloaded file and the parts
    // folder with it (the experts' clone keeps the file's blocks); its manifest lists the files, ours replaces it
    const GgufFile& g = ref.variant->gguf;
    gguf::ImportOptions io;
    io.file = ref.dir + "/" + g.path;
    io.name = ref.dir.substr(ref.dir.find_last_of('/') + 1);
    io.force = true;
    io.progress = opt.progress;
    io.drafter = false;  // the catalog variant lists its own companions
    if (models_dir() + "/" + io.name != ref.dir) throw Error("internal: " + tilde(ref.dir) + " is not in " + tilde(models_dir()));
    try {
      gguf::import_model(io);
    } catch (const gguf::Error& e) {
      // Ctrl+C: the downloaded file stays, and the same command imports it again
      if (strncmp(e.what(), "Stopped", 7) == 0)
        throw Stopped("Import stopped. The download is kept: run the same command again to import it.");
      throw Error(e.what());
    } catch (const std::exception& e) {
      throw Error("The import of " + g.path + " failed: " + e.what());
    }
    try {
      const ojson im = ojson::parse(read_text(manifest_path(ref.dir)));
      mfiles = im.at("files");
      total = im.at("total_bytes").get<uint64_t>();
      m["gguf"] = detail::catalog_gguf_metadata(im, g);
    } catch (const std::exception&) {
      throw Error("The import of " + g.path + " left no manifest in " + tilde(ref.dir) + ". Please report this.");
    }
  }
  m["files"] = mfiles;
  if (!refresh || !m.contains("companions")) m["companions"] = mcomp;
  m["total_bytes"] = total;
  m["completed_at"] = now_iso();
  m["kapitsa"] = KAPITSA_VERSION;
  write_atomic(manifest_path(dir), m.dump(2) + "\n", repair.scratch);
  for (const auto& t : targets)  // the companions' part folders (dflash/ ...), then the parts folder: empty now
    for (std::string d = dirname_of(t->part_path); d.size() > dir.size() + 15 && rmdir(d.c_str()) == 0;) d = dirname_of(d);
  rmdir((dir + "/.kapitsa/parts").c_str());  // (fails harmlessly if something is left)
  if (replace) {
    if (refresh || moved) check_replacement(api, auth, ref, *previous, managed, dir, mfiles, plan,
                                             opt.replace_local_edits, refresh);
    preserve_repair_metadata(ref.dir, dir);
    if (!is_complete(dir)) throw Error(ref.name + ": staged repair is incomplete; keeping the installed copy.");
    if (refresh && opt.reject_staged) {
      try {
        const auto why = opt.reject_staged(dir);
        if (!why.empty()) throw Error("Keeping the installed revision of " + ref.name + ": " + why);
      } catch (const json::exception&) {
        throw Error(ref.name + ": the staged config.json has fields with invalid types or values.");
      }
    }
    if (g_stop) throw Stopped("Repair stopped. The installed copy is unchanged; run the same command again to retry.");
    repair.before_swap(dir);
    if (refresh) require_same_tree(tree, ref.dir);
    if (renamex_np(dir.c_str(), ref.dir.c_str(), RENAME_SWAP) != 0) throw Error(disk_error(errno, ref.dir));
    if (refresh && moved && opt.refreshed) *opt.refreshed = true;
  }
}

void check_repo_slot(const std::string& dir) {
  for (const auto& path : {dir, dir + "/.kapitsa"}) {
    const auto st = std::filesystem::symlink_status(path);
    if (std::filesystem::exists(st) && !std::filesystem::is_directory(st))
      throw Error("Can't use " + tilde(path) + ": not a regular model directory.");
  }
}

bool cached_repo(const ModelRef& ref, bool allow_local_edits) {
  check_repo_slot(ref.dir);
  const auto path = manifest_path(ref.dir);
  const auto status = std::filesystem::symlink_status(path);
  if (!std::filesystem::exists(status)) return false;
  if (!std::filesystem::is_regular_file(status)) throw Error("Can't read the installed manifest at " + tilde(path) + ".");
  try {
    const auto m = json::parse(read_text(path));
    if (strcasecmp(m.at("repo").get_ref<const std::string&>().c_str(), ref.repo.c_str()) != 0 ||
        m.at("revision") != "main" || !m.at("commit").is_string() || !m.at("files").is_array() || m.at("files").empty())
      throw Error("The installed manifest does not match " + ref.name + ".");
    for (const auto& [name, file] : managed_files(m)) {
      const auto entry = ref.dir + "/" + name;
      struct stat st;
      if (lstat(entry.c_str(), &st) != 0 || !S_ISREG(st.st_mode)) return false;
      if (allow_local_edits && can_keep_local_edit(name)) continue;
      const auto sz = uint64_t(st.st_size);
      if (sz != file.installed_size && (sz != file.size || !matches_digest(entry, file.sha256, file.blob, true)))
        return false;
    }
    return true;
  } catch (const json::exception&) {
    throw Error("Can't read the installed manifest at " + tilde(path) + ".");
  }
}

// Keep cache-only readers on the shared lease. Only pull and named serve try to move a complete revision.
Fd ensure_unpinned(const ModelRef& ref, const PullOptions& opt, bool load) {
  if (opt.refreshed) *opt.refreshed = false;
  const bool serve = opt.refresh == Refresh::Serve;
  if (opt.refresh == Refresh::None) {
    auto read = SlotLock::open_lock(ref.dir, GuardMode::Read);
    if (cached_repo(ref, false)) return read;
  }
  auto lock = PinLocks(ref.dir, nullptr, serve ? GuardMode::TryWrite : GuardMode::Write);
  if (lock.physical.fd.get() < 0) {
    auto read = SlotLock::open_lock(ref.dir, GuardMode::Read);
    if (cached_repo(ref, serve)) {
      if (opt.progress) fprintf(stderr, "%s is in use; keeping its installed revision.\n", ref.name.c_str());
      return read;
    }
    throw Error("Another kapitsa is using " + tilde(ref.dir) + ". Try again when it finishes.");
  }
  const bool complete = cached_repo(ref, serve);
  reclaim_repairs(lock, ref.dir, nullptr);
  if (!complete || opt.refresh != Refresh::None) {
    const bool existed = is_dir(ref.dir);
    PinnedRepair repair;
    try {
      ensure_impl(ref, opt, repair, complete);
    } catch (const ListingUnavailable& e) {
      if (!complete) {
        if (!existed) remove_if_empty(ref.dir);
        throw;
      }
      fprintf(stderr, "Using the installed copy of %s (could not check for updates: %s)\n", ref.name.c_str(), e.what());
    } catch (const Stopped&) {
      if (!existed) remove_if_empty(ref.dir);
      throw;
    } catch (const Error& e) {
      if (!existed) remove_if_empty(ref.dir);
      if (!complete || !serve) throw;
      fprintf(stderr, "Warning: using the installed copy of %s because refresh failed.\n%s\n", ref.name.c_str(), e.what());
    } catch (...) {
      if (!existed) remove_if_empty(ref.dir);
      throw;
    }
  }
  if (!load) return Fd();
  // flock conversion can release EX before taking SH. Check the directory generation after taking SH.
  struct stat before, after;
  if (lstat(ref.dir.c_str(), &before) != 0) throw Error(disk_error(errno, ref.dir));
  lock.physical.fd = Fd();
  auto read = SlotLock::open_lock(ref.dir, GuardMode::Read);
  if (lstat(ref.dir.c_str(), &after) != 0 || before.st_dev != after.st_dev ||
      RepairOwner::identity(before) != RepairOwner::identity(after) || !cached_repo(ref, serve))
    throw Error(tilde(ref.dir) + " changed before it could be opened. Try again.");
  return read;
}

}  // namespace

void stop_downloads() {
  g_stop_asked = true;
  g_stop = true;
}

std::string ensure(const ModelRef& ref, const PullOptions& opt) {
  if (ref.kind == ModelRef::kLocal) return ref.dir;
  if (unpinned_ref(ref)) {
    ensure_unpinned(ref, opt, false);
    return ref.dir;
  }
  std::optional<PinLocks> lock;
  if (pinned_ref(ref)) {
    if (is_current(ref)) {
      PinLocks check(ref.dir, &ref, GuardMode::Check);
      const auto stages = repair_stages();
      // A writer creates a missing guard before touching the model and never unlinks it.
      if (is_current(ref) && std::none_of(stages.begin(), stages.end(), [&](const auto& scratch) {
            return owned_repair(RepairOwner::read(scratch), ref.dir, &ref);
          }) && check.physical.unchanged(ref.dir) &&
          (!check.canonical || check.canonical->unchanged(ref.canonical_pin_dir))) return ref.dir;
    }
    lock.emplace(ref.dir, &ref);
    reclaim_repairs(*lock, ref.dir, &ref);
  }
  if (is_current(ref)) return ref.dir;
  const bool existed = is_dir(ref.dir);
  PinnedRepair repair;
  try {
    ensure_impl(ref, opt, repair);
  } catch (const Stopped&) {
    throw;
  } catch (const Error& e) {
    // a finished download of older pinned revisions still runs: better than nothing while offline
    if (is_complete(ref.dir)) {
      if (term::fancy())
        term::line("  " + term::warn(term::kWarn) + " Using the copy of " + term::bold(ref.name) + " already here " +
                       term::dim(std::string("(it could not be updated: ") + e.what() + ")"),
                   stderr);
      else
        fprintf(stderr, "Using the copy of %s already here (it could not be updated: %s)\n", ref.name.c_str(), e.what());
      return ref.dir;
    }
    if (!existed) remove_if_empty(ref.dir);
    throw;
  } catch (...) {
    if (!existed) remove_if_empty(ref.dir);
    throw;
  }
  if (!repair.scratch.empty()) {
    remove_tree(repair.scratch);
    repair.scratch.clear();
  }
  return ref.dir;
}

void build_mtp_sidecar(const std::string& src, const std::string& revision, const std::string& out,
                       const std::string& hidden) {
  SignalGuard sig;
  HubAuth auth;
  HttpClient http(30);
  SidecarSource s;
  s.local = is_dir(src);
  s.src = src;
  s.rev = revision.empty() ? "main" : revision;
  s.http = &http;
  s.auth = &auth;
  if (!s.local) {  // pin the revision's commit, like a download
    const Listing L = list_repo(http, auth, src, s.rev);
    s.rev = L.commit;
  }
  const SidecarPlan p = plan_sidecar(s, src, hidden);
  if (s.local) {  // straight from the files
    std::string data = p.head;
    for (const Piece& x : p.pieces) {
      std::ifstream f(x.url, std::ios::binary);
      std::string b(x.len, '\0');
      f.seekg(std::streamoff(x.src));
      if (!f.read(b.data(), std::streamsize(x.len))) throw Error("Can't read " + x.url + ".");
      data += x.plus_one ? plus_one(b) : b;
    }
    write_atomic(out, data);
  } else {
    Target t;
    t.label = out;
    t.size = p.size;
    t.id = plan_id(p);
    t.head = p.head;
    t.pieces = p.pieces;
    t.final_path = out;
    t.part_path = out + ".part";
    t.state_path = out + ".part.json";
    Progress prog;
    prog.tty = isatty(2);
    std::vector<Target*> todo{&t};
    download(todo, prog, auth);
  }
  fprintf(stderr, "wrote %s: %zu tensors, %.1f MB, base_hidden_variant %s\n", out.c_str(), p.pieces.size(),
          double(p.size - p.head.size()) / 1e6, hidden.c_str());
}

// Offline visits (hub.h): per thread a nesting count, and the number of threads with a visit open, which is what a
// thread that was started inside a visit reads: a worker thread of plan_dir starts inside the caller's visit, and before
// this every caller's plans fetched even with set_offline(true) set (issue #1187). Two threads count separately and
// neither's end removes the other's count, so the count is the number of threads with a visit open, never negative.
static thread_local int tl_visits = 0;

// One locked step: every change of a thread's nesting count changes the count of threads with a visit open with it, so
// two threads with a visit open count 2, one thread's end leaves 1, and the count is never negative.
static std::mutex g_visits_mu;
static std::atomic<int> g_visits{0};

// Whether a fetch from this thread is refused: its own visits, or a visit open on another thread
static bool no_fetch() { return tl_visits > 0 || g_visits.load() > 0; }

static std::atomic<int> g_offline_misses{0};

bool fetch_refused() { return no_fetch(); }

void set_offline(bool on) {
  {
    const std::lock_guard<std::mutex> lock(g_visits_mu);
    if (on) {
      if (tl_visits++ == 0) ++g_visits;  // this thread's outermost visit: one more thread inside
    } else if (tl_visits > 0 && --tl_visits == 0) {
      --g_visits;  // its outermost visit's end: one thread fewer inside
    }
  }
  if (g_visits.load() == 0) g_offline_misses = 0;
}

void leave_offline() {
  {
    const std::lock_guard<std::mutex> lock(g_visits_mu);
    if (tl_visits > 0) {
      tl_visits = 0;
      --g_visits;  // every visit on this thread ends at once, and this thread is inside once, not tl_visits times
    }
  }
  if (g_visits.load() == 0) g_offline_misses = 0;
}

int offline_misses() { return g_offline_misses; }

// A GGUF variant's plan (plan_dir): `kapitsa import` plans the conversion from the file's header into `dir`, with
// `mark` last. The header is read from the downloaded file when that is complete, else fetched: the file's first 16 MB
// (64 MB if its header is longer) by a range request, written into a sparse file of the file's size, which the import
// reads as the file (it reads no tensor data to plan). That file sits in the plan's folder, on the models' disk where
// it is APFS (so that the import plans the clone it will make there), else in the temporary folder; it goes after.
// The plan is written beside `dir` and renamed into place.
static bool plan_gguf(const ModelRef& ref, const std::string& dir, const std::string& mark_text) {
  const GgufFile& g = ref.variant->gguf;
  const std::string out = dir + ".planning-" + std::to_string(getpid());
  std::error_code ec;
  std::filesystem::remove_all(out, ec);
  try {
    mkdirs(out);
  } catch (const Error&) {
    return false;
  }
  std::string src = ref.dir + "/" + g.path, tmp, tmp_dir;
  uint64_t sz = 0;
  if (!file_size(src, sz) || sz != g.size) {
    struct statfs s;
    std::string where = out;
    if (statfs(where.c_str(), &s) != 0 || strcmp(s.f_fstypename, "apfs") != 0) {
      std::string t = std::filesystem::temp_directory_path(ec).string() + "/kapitsa-plan-XXXXXX";
      if (ec || !mkdtemp(t.data()) || statfs(t.c_str(), &s) != 0 || strcmp(s.f_fstypename, "apfs") != 0) {
        if (!ec) rmdir(t.c_str());
        std::filesystem::remove_all(out, ec);
        return false;  // no sparse files there: not planned
      }
      where = tmp_dir = t;
    }
    tmp = src = where + "/" + g.path.substr(g.path.find_last_of('/') + 1);
    HubAuth auth;
    HttpClient http(30);
    const std::string url = file_url(ref.repo, ref.revision, g.path);
    std::string head;
    bool whole = false;  // the header, all of it
    for (uint64_t n = 16ull << 20; !whole; n *= 4) {
      n = std::min(n, g.size);
      HttpResult r = get_retry(http, auth, ref.repo, url, head.size(), n);
      if (!r.ok() || r.status != 206) break;
      head += r.body;
      const int fd = open(tmp.c_str(), O_RDWR | O_CREAT | O_TRUNC, 0644);
      if (fd < 0) break;
      const bool wrote = ftruncate(fd, off_t(g.size)) == 0 && pwrite_all(fd, head.data(), head.size(), 0);
      close(fd);
      if (!wrote) break;
      try {  // a header cut short reads as zeros past its end, which the parser refuses, or as tensor data after it
        const gguf::File f(tmp);
        uint64_t data0 = UINT64_MAX;
        for (const auto& t : f.tensors()) data0 = std::min(data0, t.offset);
        whole = data0 <= head.size();
      } catch (const gguf::Error&) {
      }
      if (n >= g.size || n >= (64ull << 20)) break;
    }
    if (!whole) src.clear();
  }
  bool planned = false;
  if (!src.empty()) {
    try {
      gguf::ImportOptions io;
      io.file = src;
      io.name = ref.dir.substr(ref.dir.find_last_of('/') + 1);
      io.force = true;  // (it writes nothing in the models dir)
      io.progress = false;
      io.plan_dir = out;
      gguf::import_model(io);
      planned = true;
    } catch (const std::exception&) {
    }
  }
  if (!tmp.empty()) unlink(tmp.c_str());
  if (!tmp_dir.empty()) rmdir(tmp_dir.c_str());
  bool ok = false;
  if (planned) {
    try {
      write_atomic(out + "/.complete", mark_text);
      std::filesystem::remove_all(dir, ec);
      ok = rename(out.c_str(), dir.c_str()) == 0;
    } catch (const Error&) {
    }
  }
  if (!ok) std::filesystem::remove_all(out, ec);
  return ok;
}

std::string plan_dir(const ModelRef& ref) {
  if (ref.kind == ModelRef::kLocal || is_current(ref)) return ref.dir;
  if (ref.kind != ModelRef::kCatalog) return "";
  const Variant& m = *ref.variant;
  const std::string dir = home_dir() + "/plans/" + ref.model->name + "-" + m.name, mark = dir + "/.complete";
  const std::string want = plan_want(m);
  if (read_text(mark) == want) return dir;
  if (no_fetch()) {
    ++g_offline_misses;
    return "";
  }
  unlink(mark.c_str());
  if (!m.gguf.path.empty()) return plan_gguf(ref, dir, want) ? dir : "";
  // the repos' file lists, then config.json whole and each safetensors file's header, all in parallel (a few hundred
  // small requests' worth of latency otherwise)
  struct Repo {
    std::string repo, revision, sub;
    std::vector<std::string> only;
    Listing L;
  };
  std::vector<Repo> repos{{m.repo, m.revision, "", {}, {}}};
  const Companion* sidecar = nullptr;
  for (const Companion& c : m.companions) {
    if (c.kind == "mtp-sidecar") sidecar = &c;
    else repos.push_back({c.repo, c.revision, c.subdir.empty() ? "" : c.subdir + "/", c.files, {}});
  }
  HubAuth auth;
  std::atomic<bool> bad{false};
  auto parallel = [&](size_t n, const std::function<void(size_t, HttpClient&)>& job) {
    std::atomic<size_t> next{0};
    std::vector<std::thread> th;
    for (size_t t = 0; t < std::min<size_t>(n, 8); ++t)
      th.emplace_back([&] {
        HttpClient http(20);
        for (size_t i; !bad && (i = next++) < n;) {
          try {
            job(i, http);
          } catch (...) {
            bad = true;
          }
        }
      });
    for (auto& x : th) x.join();
  };
  std::string head4b;
  parallel(repos.size() + (sidecar ? 1 : 0), [&](size_t i, HttpClient& http) {
    if (i < repos.size()) {
      repos[i].L = list_repo(http, auth, repos[i].repo, repos[i].revision);
      return;
    }
    SidecarSource s;
    s.src = sidecar->repo;
    s.rev = sidecar->revision;
    s.http = &http;
    s.auth = &auth;
    head4b = plan_sidecar(s, sidecar->repo, "post_norm").head;
  });
  if (bad) return "";
  struct Job {
    std::string url, dest;
    bool header;
    std::string repo;
  };
  std::vector<Job> jobs;
  for (const Repo& r : repos)
    for (const auto& f : r.L.files) {
      if (!r.only.empty() && std::find(r.only.begin(), r.only.end(), f.path) == r.only.end()) continue;
      const bool st = f.path.size() > 12 && f.path.compare(f.path.size() - 12, 12, ".safetensors") == 0;
      if (st || f.path == "config.json") jobs.push_back({file_url(r.repo, r.L.commit, f.path), dir + "/" + r.sub + f.path, st, r.repo});
    }
  parallel(jobs.size(), [&](size_t i, HttpClient& http) {
    const Job& j = jobs[i];
    if (!j.header) {
      HttpResult r = get_retry(http, auth, j.repo, j.url);
      if (!r.ok()) throw Error(r.error);
      write_atomic(j.dest, r.body);
      return;
    }
    HttpResult r = get_retry(http, auth, j.repo, j.url, 0, 8);
    if (!r.ok() || r.status != 206) throw Error(r.error);
    const uint64_t n = le64(r.body);
    if (n > (64u << 20)) throw Error("not a safetensors file");
    HttpResult h = get_retry(http, auth, j.repo, j.url, 8, 8 + n);
    if (!h.ok() || h.status != 206) throw Error(h.error);
    write_atomic(j.dest, r.body + h.body);
  });
  if (bad) return "";
  try {
    if (sidecar) write_atomic(dir + "/" + (sidecar->subdir.empty() ? "" : sidecar->subdir + "/") + "mtp.safetensors", head4b);
    write_atomic(mark, want);
  } catch (const Error&) {
    return "";
  }
  return dir;
}

bool import_size(const ModelRef& ref, ImportSize* out) {
  if (ref.kind != ModelRef::kCatalog || ref.variant->gguf.path.empty()) return false;
  const std::string d = plan_dir(ref);
  if (d.empty()) return false;
  try {
    if (d == ref.dir) {  // imported already: the folder as its manifest counts it
      *out = ImportSize{0, json::parse(read_text(manifest_path(d))).at("total_bytes").get<uint64_t>()};
      return true;
    }
    const json j = json::parse(read_text(d + "/import.json"));
    *out = ImportSize{j.at("write").get<uint64_t>(), j.at("disk").get<uint64_t>()};
    return true;
  } catch (...) {
    return false;
  }
}

uint64_t freeable_bytes(const std::string& dir) {
  uint64_t total = 0;
  std::vector<std::string> stack{dir};
  while (!stack.empty()) {
    const std::string d = stack.back();
    stack.pop_back();
    DIR* dd = opendir(d.c_str());
    if (!dd) continue;
    while (dirent* e = readdir(dd)) {
      const std::string fn = e->d_name;
      if (fn == "." || fn == "..") continue;
      const std::string p = d + "/" + fn;
      struct stat st;
      if (lstat(p.c_str(), &st) != 0) continue;
      if (S_ISDIR(st.st_mode)) stack.push_back(p);
      else if (S_ISREG(st.st_mode)) {
        const int64_t own = private_size(p);
        total += own >= 0 ? uint64_t(own) : uint64_t(st.st_blocks) * 512;
      }
    }
    closedir(dd);
  }
  return total;
}

OpenedModel open_for_load(const std::string& dir) {
  namespace fs = std::filesystem;
  std::error_code ec;
  const fs::path target = fs::canonical(dir, ec);
  if (ec) throw Error("Can't resolve " + tilde(dir) + ": " + ec.message() + ".");
  OpenedModel opened{target.string(), Fd()};
  if (repo_slot(target) && target.filename().native().front() != '.') {
    const fs::path root = fs::canonical(models_dir(), ec);
    if (!ec && target.parent_path() == root)
      opened.lease = SlotLock::open_lock(opened.dir, GuardMode::Read, root.string());
  }
  // A writer may have removed the folder between canonical() and the lock.
  struct stat st;
  if (lstat(opened.dir.c_str(), &st) != 0 || !S_ISDIR(st.st_mode))
    throw Error(tilde(opened.dir) + " is not a model folder.");
  return opened;
}

OpenedModel open_for_load(const ModelRef& ref, const PullOptions& opt) {
  if (!unpinned_ref(ref)) return open_for_load(ensure(ref, opt));
  auto lease = ensure_unpinned(ref, opt, true);
  std::error_code ec;
  auto target = std::filesystem::canonical(ref.dir, ec);
  if (ec) throw Error("Can't resolve " + tilde(ref.dir) + ": " + ec.message() + ".");
  return {target.string(), std::move(lease)};
}

CacheRemoval remove_cached_model(const std::string& dir, const ModelRef* pin) {
  if (!store_slot(dir)) throw Error("Refusing to delete " + tilde(dir) + ": not a model folder in " + tilde(models_dir()) + ".");
  std::optional<PinLocks> lock;
  CacheRemoval result;
  if (repo_slot(dir)) {
    lock.emplace(dir, pin);
    result = reclaim_repairs(*lock, dir, pin, true);
  }
  struct stat st;
  if (lstat(dir.c_str(), &st) != 0) {
    if (errno == ENOENT) return result;
    throw Error(disk_error(errno, dir));
  }
  if (S_ISLNK(st.st_mode)) {
    if (stat(dir.c_str(), &st) != 0) return result;
  } else if (S_ISDIR(st.st_mode)) {
    result.bytes += freeable_bytes(dir);
  }
  remove_tree(dir);
  result.removed = true;
  return result;
}

std::vector<Installed> installed(bool report_repairs) {
  std::vector<Installed> out;
  DIR* d = opendir(models_dir().c_str());
  if (!d) return out;
  std::vector<std::string> names;
  while (dirent* e = readdir(d))
    if (e->d_name[0] != '.' && is_dir(models_dir() + "/" + e->d_name)) names.push_back(e->d_name);
  closedir(d);
  std::sort(names.begin(), names.end());
  for (const auto& n : names) {
    Installed m;
    m.dir = models_dir() + "/" + n;
    SlotLock guard(m.dir, repo_slot(n) ? GuardMode::List : GuardMode::Check);
    if (repo_slot(n) && guard.fd.get() < 0 && std::filesystem::exists(SlotLock::path(m.dir))) continue;
    m.name = n;
    if (!is_dir(m.dir + "/.kapitsa") && !is_dir(m.dir + "/dflash2")) {  // a folder put here by hand
      uint64_t sz;
      if (!file_size(m.dir + "/config.json", sz)) continue;
    }
    try {
      const json j = json::parse(read_text(manifest_path(m.dir)));
      m.name = j.value("name", n);
      m.variant = j.value("variant", "");
      // a pack pulled before the rename names its old variant: it is the catalog's current one, so it lists once
      const std::string now_variant = current_variant_name(m.variant);
      if (now_variant != m.variant) {
        const std::string tail = ":" + m.variant;
        if (m.name.size() > tail.size() && m.name.compare(m.name.size() - tail.size(), tail.size(), tail) == 0)
          m.name = m.name.substr(0, m.name.size() - tail.size()) + ":" + now_variant;
        m.variant = now_variant;
      }
      m.repo = j.value("repo", "");
      m.commit = j.value("commit", "");
      m.total = j.value("total_bytes", uint64_t(0));
    } catch (...) {
    }
    m.complete = is_complete(m.dir);
    // bytes on disk: finished files and the written ranges of parts
    std::vector<std::string> stack{m.dir};
    while (!stack.empty()) {
      const std::string dir = stack.back();
      stack.pop_back();
      if (DIR* dd = opendir(dir.c_str())) {
        while (dirent* e = readdir(dd)) {
          const std::string fn = e->d_name;
          if (fn == "." || fn == "..") continue;
          const std::string p = dir + "/" + fn;
          struct stat st;
          if (lstat(p.c_str(), &st) != 0) continue;
          if (S_ISDIR(st.st_mode)) {
            stack.push_back(p);
          } else if (fn.size() > 10 && fn.compare(fn.size() - 10, 10, ".part.json") == 0) {
            try {
              Ranges r;
              const json state = json::parse(read_text(p));
              for (const auto& x : state.at("done")) r.add(x.at(0).get<uint64_t>(), x.at(1).get<uint64_t>());
              m.bytes += r.covered();
            } catch (...) {
            }
          } else if (S_ISREG(st.st_mode) && !(fn.size() > 5 && fn.compare(fn.size() - 5, 5, ".part") == 0) &&
                     fn != "manifest.json" && fn != "lock") {
            m.bytes += uint64_t(st.st_size);
          } else if (S_ISLNK(st.st_mode)) {
            uint64_t sz;
            if (file_size(p, sz)) m.bytes += sz;
          }
        }
        closedir(dd);
      }
    }
    uint64_t sz;
    if (file_size(m.dir + "/mtp.safetensors", sz)) m.extras.push_back("MTP head");
    if (file_size(m.dir + "/dflash2/model.safetensors", sz)) {
      bool v1 = false;  // a DFlash (v1) drafter in the same folder (Qwen3.5-4B's)
      try {
        v1 = json::parse(read_text(m.dir + "/dflash2/config.json")).value("architectures", json::array()) ==
             json::array({"DFlashDraftModel"});
      } catch (...) {
      }
      m.extras.push_back(v1 ? "DFlash drafter" : "DFlash2 drafter");
    }
    if (file_size(m.dir + "/dflash/model.safetensors", sz)) {
      // Nemotron 3.5's block drafters: DSpark (Lightning) or LiLiCorr (Bolt, Super-VL)
      std::ifstream f(m.dir + "/dflash/config.json");
      const std::string c((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
      m.extras.push_back(c.find("\"dspark_fixup_head_type\"") != std::string::npos ? "DSpark drafter" : "LiLiCorr drafter");
    }
    out.push_back(m);
  }
  if (report_repairs) {
    for (const auto& scratch : repair_stages()) {
      auto owner = RepairOwner::read(scratch);
      if (owner.dir.empty()) continue;
      SlotLock guard(owner.dir, GuardMode::List);
      if (guard.fd.get() < 0) continue;
      owner = RepairOwner::read(scratch);
      if (owner.dir.empty() || !guard.owns(owner.dir)) continue;
      const uint64_t bytes = freeable_bytes(scratch);
      if (!bytes) continue;
      auto row = std::find_if(out.begin(), out.end(), [&](const Installed& m) {
        if (m.repair_only) return m.dir == owner.dir;
        struct stat st;
        return lstat(m.dir.c_str(), &st) == 0 && S_ISDIR(st.st_mode) && st.st_dev == owner.device &&
               (st.st_ino == owner.original || st.st_ino == owner.replacement);
      });
      if (row != out.end()) row->reclaimable_bytes += bytes;
      else {
        Installed repair;
        repair.name = owner.pin;
        repair.dir = owner.dir;
        repair.reclaimable_bytes = bytes;
        repair.repair_only = true;
        out.push_back(std::move(repair));
      }
    }
  }
  return out;
}

// A drafter folder whose weights are there. download() renames model.safetensors into place last (it is the biggest file
// and only a verified one is renamed), so a folder that a stopped or failed download left with config.json alone is not
// an installed drafter and the next fetch resumes it.
bool drafter_installed(const std::string& dir) {
  for (const char* sub : {"/dflash2", "/drafter"}) {
    DIR* d = opendir((dir + sub).c_str());
    if (!d) continue;
    bool found = false;
    while (const dirent* e = readdir(d)) {
      const std::string n = e->d_name;
      if (n.size() > 12 && n.compare(n.size() - 12, 12, ".safetensors") == 0) found = true;
    }
    closedir(d);
    if (found) return true;
  }
  return false;
}

bool drafter_declined(const std::string& dir) {
  try {
    return ojson::parse(read_text(manifest_path(dir))).value("no_drafter", false);
  } catch (...) {
    return false;
  }
}

void set_drafter_declined(const std::string& dir, bool declined) {
  try {
    ojson m = ojson::parse(read_text(manifest_path(dir)));
    if (m.value("no_drafter", false) == declined) return;
    if (declined) m["no_drafter"] = true;
    else m.erase("no_drafter");
    write_atomic(manifest_path(dir), m.dump(2) + "\n");
  } catch (const std::exception&) {
    // a folder without a manifest (hand-made): nothing to remember it in
  }
}

std::string fetch_drafter(const std::string& dir, bool progress) {
  if (drafter_installed(dir)) return "";
  json cfg;
  try {
    cfg = json::parse(read_text(dir + "/config.json"));
  } catch (...) {
    return "";
  }
  const json t = cfg.contains("text_config") ? cfg["text_config"] : cfg;
  if (!t.contains("hidden_size") || !t.contains("num_hidden_layers")) return "";
  const Companion* c = drafter_for_shape(t["hidden_size"].get<int>(), t["num_hidden_layers"].get<int>());
  if (!c) return "";
  SignalGuard sig;
  FolderLock lock(dir);
  HubAuth auth;
  HttpClient api(30);
  const Listing L = list_repo(api, auth, c->repo, c->revision);
  std::vector<std::unique_ptr<Target>> targets;
  std::vector<Target*> todo;
  ojson added = ojson::array();
  uint64_t need = 0, bytes = 0;
  for (const auto& name : c->files) {
    const RemoteFile* f = L.find(name);
    if (!f) throw Error(c->repo + " has no " + name + " at " + c->revision.substr(0, 7) + ". Please report this.");
    auto tg = std::make_unique<Target>();
    const std::string rel = c->subdir + "/" + name;
    tg->label = rel;
    tg->size = f->size;
    tg->sha256 = f->sha256;
    tg->blob = f->sha256.empty() ? f->blob : "";
    tg->id = !f->sha256.empty() ? f->sha256 : f->blob;
    tg->final_path = dir + "/" + rel;
    tg->part_path = dir + "/.kapitsa/parts/" + rel + ".part";
    tg->state_path = tg->part_path + ".json";
    tg->pieces.push_back(Piece{file_url(L.repo, L.commit, f->path), 0, 0, f->size, false, L.repo});
    std::string cache_repo = L.repo;
    for (size_t q; (q = cache_repo.find('/')) != std::string::npos;) cache_repo.replace(q, 1, "--");
    tg->hf_cached = hf_cache_root() + "/models--" + cache_repo + "/snapshots/" + L.commit + "/" + f->path;
    ojson e{{"path", rel}, {"size", f->size}};
    if (!f->sha256.empty()) e["sha256"] = f->sha256;
    added.push_back(e);
    bytes += f->size;
    uint64_t sz;
    if (file_size(tg->final_path, sz) && sz == tg->size) {
      targets.push_back(std::move(tg));
      continue;
    }
    const FromIndex none;
    bool hf = false;
    const std::string src = reusable(*tg, none, hf);
    Target* raw = tg.get();
    targets.push_back(std::move(tg));
    if (!src.empty()) {
      if (device_of(src) != device_of(dir)) need += raw->size;
      place(src, raw->final_path);
      continue;
    }
    const uint64_t part = part_bytes(*raw);
    need += raw->size - part;
    todo.push_back(raw);
  }
  if (need + (1ull << 30) > free_bytes(dir))
    throw Error("Not enough disk space for the " + fmt_bytes(bytes) + " drafter of " + tilde(dir) + ": " + fmt_bytes(need) +
                " needed, " + fmt_bytes(free_bytes(dir)) + " free (keeping 1 GB spare).");
  if (!todo.empty()) {
    Progress prog;
    prog.show = progress;
    prog.tty = isatty(2);
    if (progress) fprintf(stderr, "Fetching the %s drafter (%s) into %s/%s...\n", c->repo.c_str(), fmt_bytes(bytes).c_str(), tilde(dir).c_str(), c->subdir.c_str());
    try {
      download(todo, prog, auth);
    } catch (...) {
      // a stopped or failed download leaves the small files (config.json, LICENSE) in dflash2/ and the weights as a .part:
      // without the weights `--dflash auto` must not find the folder (DFlash2::find accepts it on config.json alone)
      if (!drafter_installed(dir))
        for (const auto& name : c->files) std::remove((dir + "/" + c->subdir + "/" + name).c_str());
      rmdir((dir + "/" + c->subdir).c_str());
      throw;
    }
  }
  // `kapitsa list` shows it: a companions entry (one per kind, so a drafter deleted and fetched again is not listed twice)
  // and its bytes. Not in "files": is_complete() decides whether an import is reused, and a drafter deleted to save disk
  // must not make the whole conversion look unfinished (`serve --model FILE.gguf` would then ask for --force)
  try {
    ojson m = ojson::parse(read_text(manifest_path(dir)));
    ojson comps = ojson::array();
    bool counted = false;
    for (const auto& e : m.value("companions", ojson::array())) {
      if (e.value("kind", "") == c->kind) counted = true;
      else comps.push_back(e);
    }
    comps.push_back(ojson{{"kind", c->kind}, {"repo", c->repo}, {"revision", c->revision}, {"commit", L.commit}, {"files", ojson::array()}});
    m["companions"] = comps;
    if (!counted) m["total_bytes"] = m.value("total_bytes", uint64_t(0)) + bytes;
    write_atomic(manifest_path(dir), m.dump(2) + "\n");
  } catch (const std::exception&) {
    // a folder without a manifest (hand-made): the files stand on their own
  }
  for (const auto& tg : targets)
    for (std::string d = dirname_of(tg->part_path); d.size() > dir.size() + 15 && rmdir(d.c_str()) == 0;) d = dirname_of(d);
  rmdir((dir + "/.kapitsa/parts").c_str());
  return c->repo.substr(c->repo.find('/') + 1);
}

}  // namespace ni::hub
