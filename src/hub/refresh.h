#pragma once

#include "hub/hub.h"
#include "loader/weight_files.h"
#include <nlohmann/json.hpp>

#include <cerrno>
#include <charconv>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <map>
#include <regex>
#include <set>
#include <utility>

#include <copyfile.h>
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

namespace ni::hub::refresh {
namespace fs = std::filesystem;

class Plan {
  using Path = fs::path;
  using Json = nlohmann::json;
  static constexpr const char *meta = ".kapitsa", *parts = ".kapitsa/parts", *manifest = ".kapitsa/manifest.json",
                              *index = "model.safetensors.index.json", *tok_config = "tokenizer_config.json";
  Path installed_, staged_, shadow_;
  std::map<std::string, uint64_t> incoming_;
  std::set<std::string> weights_;
  bool indexed_ = false, tok_config_listed_ = false;

  [[noreturn]] static void fail(const std::string& why, const Path& p) {
    throw Error("Can't refresh: " + why + " " + p.string() + ". The installed copy is unchanged.");
  }
  static struct stat inspect(const Path& p, dev_t volume = 0) {
    struct stat s{};
    if (lstat(p.c_str(), &s) != 0) fail(std::strerror(errno), p);
    if (volume && (s.st_dev != volume || !(S_ISREG(s.st_mode) || S_ISDIR(s.st_mode) || S_ISLNK(s.st_mode))))
      fail("unsupported local entry", p);
    return s;
  }
  static bool exists(const Path& p) { return fs::exists(fs::symlink_status(p)); }
  static void reserve(const Path& shadow, const Path& name) {
    const int fd = open((shadow / name).c_str(), O_WRONLY | O_CREAT | O_EXCL, 0600);
    if (fd < 0) fail(errno == EEXIST ? "filename collision at" : std::strerror(errno), name);
    close(fd);
  }
  static void require_flat(const std::string& name) {
    if (name.empty() || name == "." || name == ".." || name.find_first_of("/\0", 0, 2) != name.npos)
      fail("invalid filename", name);
  }
  static Json read_json(const Path& p) {
    std::ifstream in(p);
    return in ? Json::parse(in, nullptr, false) : Json{};
  }
  static bool has_template(const Path& dir, bool follow) {
    const auto regular = [follow](const Path& p) { return fs::is_regular_file(follow ? fs::status(p) : fs::symlink_status(p)); };
    const auto jinja = dir / "chat_template.jinja";
    if (regular(jinja) && std::ifstream(jinja).peek() != std::char_traits<char>::eof()) return true;
    const auto cfg = dir / tok_config;
    if (!regular(cfg)) return false;
    const auto j = read_json(cfg);
    const auto t = j.find("chat_template");
    return t != j.end() && t->is_string() && !t->get_ref<const std::string&>().empty();
  }

public:
  using Files = std::vector<std::pair<std::string, uint64_t>>;

  Plan(const Path& installed, Path staged, const std::vector<std::string>& managed, const Files& incoming)
      : installed_(installed), staged_(std::move(staged)), shadow_(staged_.parent_path() / "names") {
    const auto old = inspect(installed_), stage = inspect(staged_);
    if (!S_ISDIR(old.st_mode) || !S_ISDIR(stage.st_mode) || old.st_dev != stage.st_dev || !fs::is_empty(staged_))
      fail("expected an empty stage on the model's volume at", staged_);

    const auto owned = shadow_ / "old", names = shadow_ / "new", journals = shadow_ / "journals";
    fs::create_directories(owned / parts);
    fs::create_directories(names / parts);
    fs::create_directory(journals);
    reserve(owned, manifest);
    reserve(owned, ".kapitsa/lock");
    reserve(names, manifest);
    reserve(names, ".kapitsa/lock");
    reserve(names, ".kapitsa/manifest.json.tmp");
    for (const auto& name : managed) {
      require_flat(name);
      reserve(owned, name);
    }

    static const std::regex numbered(R"(([^/]*)-([0-9]+)-of-([0-9]+)\.safetensors)");
    std::map<std::string, std::pair<uint64_t, std::set<uint64_t>>> groups;
    const auto number = [](const std::string& s) {
      uint64_t n = 0;
      return std::from_chars(s.data(), s.data() + s.size(), n).ec == std::errc{} ? n : 0;
    };
    uint64_t room = std::numeric_limits<off_t>::max();
    for (const auto& [name, size] : incoming) {
      require_flat(name);
      reserve(names, name);
      if (size > room) fail("invalid listed size for", name);
      room -= size;
      incoming_.emplace(name, size);
      if (!ni::is_safetensors_name(name)) continue;
      if (!size) fail("empty weight file", name);
      weights_.insert(name);
      std::smatch m;
      if (!std::regex_match(name, m, numbered)) continue;
      const auto i = number(m[2].str()), n = number(m[3].str());
      auto& [count, seen] = groups[m[1].str()];
      if (!i || i > n || (count && count != n) || !seen.insert(i).second) fail("invalid numbered shard", name);
      count = n;
    }
    indexed_ = exists(names / index);
    tok_config_listed_ = exists(names / tok_config);
    for (const auto& [name, size] : incoming) {
      reserve(names, name + ".kapitsa-tmp");
      if (size) for (const char* suffix : {".part", ".part.json", ".part.json.tmp"}) reserve(journals, name + suffix);
    }
    for (const char* name : {"config.json", "tokenizer.json"})
      if (!incoming_.contains(name) || !incoming_.at(name)) fail("missing or empty input", name);
    if (weights_.empty()) fail("listing has no weights for", installed);
    if (!groups.empty() && !indexed_) fail("numbered shards need an index at", index);
    for (const auto& [prefix, group] : groups)
      if (group.first != group.second.size()) fail("incomplete numbered shard set for", prefix);

  }

  // Enumerate local files after download so additions made during transfer survive the swap.
  void preserve_and_validate() const {
    if (!fs::is_directory(fs::symlink_status(staged_ / meta)) ||
        (exists(staged_ / parts) && !fs::is_directory(fs::symlink_status(staged_ / parts))) ||
        !fs::is_regular_file(fs::symlink_status(staged_ / manifest))) fail("invalid installer metadata in", staged_);
    const auto volume = inspect(installed_).st_dev;
    for (fs::recursive_directory_iterator it(installed_), end; it != end; ++it) {
      const auto& src = it->path();
      const auto name = src.lexically_relative(installed_);
      const auto mode = inspect(src, volume).st_mode;
      const auto type = fs::symlink_status(shadow_ / "old" / name).type();
      if (type == fs::file_type::directory) {
        if (!S_ISDIR(mode)) fail("redirected installer directory", src);
      } else if (type == fs::file_type::regular) {
        if (!S_ISREG(mode)) fail("managed file has an unexpected type at", src);
      } else {
        if (!name.has_parent_path() && ni::is_safetensors_name(name.string())) fail("unowned safetensors entry", src);
        reserve(shadow_ / "new", name);
        if (S_ISDIR(mode))
          for (const auto& child : fs::recursive_directory_iterator(src)) inspect(child.path(), volume);
        const auto dst = staged_ / name;
        fs::create_directories(dst.parent_path());
        constexpr auto flags = COPYFILE_CLONE | COPYFILE_ACL | COPYFILE_RECURSIVE | COPYFILE_NOFOLLOW;
        if (exists(dst) || copyfile(src.c_str(), dst.c_str(), nullptr, flags) != 0)
          fail("could not preserve local entry", src);
        it.disable_recursion_pending();
      }
    }
    for (const auto& [name, size] : incoming_) {
      const auto s = inspect(staged_ / name);
      if (!S_ISREG(s.st_mode) || uint64_t(s.st_size) != size) fail("incomplete staged file", name);
    }
    size_t shards = 0;
    for (const auto& entry : fs::directory_iterator(staged_)) shards += ni::is_safetensors_name(entry.path().filename().string());
    if (shards != weights_.size()) fail("unexpected safetensors entries in", staged_);
    if (!read_json(staged_ / "config.json").is_object()) fail("invalid model config in", staged_);
    const auto tok = read_json(staged_ / "tokenizer.json");
    if (!tok.contains("model") || !tok["model"].is_object()) fail("invalid tokenizer in", staged_);
    if (tok_config_listed_ && !read_json(staged_ / tok_config).is_object()) fail("invalid tokenizer config in", staged_);
    if (has_template(installed_, true) && !has_template(staged_, false)) fail("the new revision has no effective chat template in", staged_);
    if (!indexed_) return;
    const auto j = read_json(staged_ / index);
    const auto map = j.find("weight_map");
    if (map == j.end() || !map->is_object() || map->empty()) fail("invalid weight index in", staged_);
    std::set<std::string> seen;
    for (const auto& [tensor, shard] : map->items()) {
      if (tensor.empty() || !shard.is_string() || !weights_.contains(shard.get_ref<const std::string&>()))
        fail("index names a missing or invalid weight shard in", staged_);
      seen.insert(shard.get_ref<const std::string&>());
    }
    for (const auto& name : weights_)
      if (name != "ple.safetensors" && name != "mtp.safetensors" && !seen.contains(name))
        fail("weight shard is not in the index", name);
  }
};

}  // namespace ni::hub::refresh
