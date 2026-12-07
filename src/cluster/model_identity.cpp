#include "cluster/model_identity.h"

#include "loader/weight_files.h"
#include "util/fd.h"

#include <CommonCrypto/CommonDigest.h>
#include <dirent.h>
#include <fcntl.h>

#include <algorithm>
#include <cerrno>
#include <cstring>

namespace ni::cluster {

ModelIdentity::File ModelIdentity::File::from_stat(const std::string& name, const struct stat& st) {
  return {name, uint64_t(st.st_dev), uint64_t(st.st_ino), uint64_t(st.st_size),
          {st.st_mtimespec.tv_sec, st.st_mtimespec.tv_nsec, st.st_ctimespec.tv_sec, st.st_ctimespec.tv_nsec}};
}

std::vector<ModelIdentity::File> ModelIdentity::inventory(const std::string& dir, std::string* why) {
  std::unique_ptr<DIR, decltype(&closedir)> d(opendir(dir.c_str()), closedir);
  if (!d) {
    *why = "Can't list split model files in " + dir + ": " + strerror(errno);
    return {};
  }
  std::vector<std::string> names;
  for (;;) {
    errno = 0;
    const dirent* e = readdir(d.get());
    if (!e) {
      if (!errno) break;
      *why = "Can't list split model files in " + dir + ": " + strerror(errno);
      return {};
    }
    const std::string name = e->d_name;
    // These two companions stay on the head; the stage need not have them.
    if (is_safetensors_name(name) && name != "ple.safetensors" && name != "mtp.safetensors") names.push_back(name);
  }
  if (names.empty()) {
    *why = "No split model weight shards in " + dir;
    return {};
  }
  names.push_back("config.json");
  std::sort(names.begin(), names.end());
  std::vector<File> files;
  for (const auto& name : names) {
    struct stat st;
    if (fstatat(dirfd(d.get()), name.c_str(), &st, 0) != 0 || !S_ISREG(st.st_mode) || st.st_size <= 0) {
      *why = "Can't identify split model file " + dir + "/" + name + " (expected a nonempty regular file)";
      return {};
    }
    files.push_back(File::from_stat(name, st));
  }
  return files;
}

#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
std::shared_ptr<const ModelIdentity> ModelIdentity::read(const std::string& dir, std::string* why) {
  auto id = std::shared_ptr<ModelIdentity>(new ModelIdentity());
  id->files_ = inventory(dir, why);
  if (id->files_.empty()) return nullptr;
  CC_SHA256_CTX ctx;
  CC_SHA256_Init(&ctx);
  std::vector<unsigned char> buf(1 << 20);
  for (const File& f : id->files_) {
    const std::string path = dir + "/" + f.name;
    Fd fd(open(path.c_str(), O_RDONLY | O_NONBLOCK | O_CLOEXEC));
    auto same_file = [&] {
      struct stat st;
      return fd.get() >= 0 && fstat(fd.get(), &st) == 0 && S_ISREG(st.st_mode) && File::from_stat(f.name, st) == f;
    };
    if (!same_file()) {
      *why = "Can't read split model file " + path + " (unreadable or changed)";
      return nullptr;
    }
    (void)fcntl(fd.get(), F_NOCACHE, 1);
    // NUL-terminated name and decimal length, then exactly that many bytes. Different file splits cannot alias.
    const std::string size = std::to_string(f.size);
    CC_SHA256_Update(&ctx, f.name.c_str(), CC_LONG(f.name.size() + 1));
    CC_SHA256_Update(&ctx, size.c_str(), CC_LONG(size.size() + 1));
    for (uint64_t left = f.size; left > 0;) {
      const ssize_t n = ::read(fd.get(), buf.data(), std::min<uint64_t>(buf.size(), left));
      if (n < 0 && errno == EINTR) continue;
      if (n <= 0) {
        *why = "Can't read all bytes of split model file " + path;
        return nullptr;
      }
      CC_SHA256_Update(&ctx, buf.data(), CC_LONG(n));
      left -= uint64_t(n);
    }
    if (!same_file()) {
      *why = "Split model file changed while hashing: " + path;
      return nullptr;
    }
  }
  if (!id->unchanged(dir)) {
    *why = "Split model files changed while hashing: " + dir;
    return nullptr;
  }
  unsigned char hash[CC_SHA256_DIGEST_LENGTH];
  CC_SHA256_Final(hash, &ctx);
  constexpr char hex[] = "0123456789abcdef";
  for (unsigned char b : hash) {
    id->digest_ += hex[b >> 4];
    id->digest_ += hex[b & 15];
  }
  return id;
}
#pragma clang diagnostic pop

bool ModelIdentity::unchanged(const std::string& dir) const {
  std::string ignored;
  return files_ == inventory(dir, &ignored);
}

}  // namespace ni::cluster
