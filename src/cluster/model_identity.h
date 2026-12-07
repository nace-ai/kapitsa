#pragma once

#include <array>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include <sys/stat.h>

namespace ni::cluster {

// SHA-256 of config.json and the named trunk shards, independent of their directory and timestamps. The file
// stamps are local only: they bind the digest to the files we read and let us recheck them without hashing again.
class ModelIdentity {
 public:
  static std::shared_ptr<const ModelIdentity> read(const std::string& dir, std::string* why);
  const std::string& digest() const { return digest_; }
  bool unchanged(const std::string& dir) const;

 private:
  struct File {
    std::string name;
    uint64_t dev, inode, size;
    std::array<int64_t, 4> times;
    bool operator==(const File&) const = default;

    static File from_stat(const std::string& name, const struct stat& st);
  };
  static std::vector<File> inventory(const std::string& dir, std::string* why);

  ModelIdentity() = default;
  std::vector<File> files_;
  std::string digest_;
};

}  // namespace ni::cluster
