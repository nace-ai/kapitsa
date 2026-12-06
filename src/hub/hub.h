// Models by name: the built-in catalog, the local model store (~/.cache/kapitsa/models; KAPITSA_HOME moves the
// base), Hugging Face downloads (parallel ranges, resumable, size- and checksum-verified, reusing the Hugging Face
// cache and folders the user names), the companions that make a model faster (MTP head, DFlash2 drafter), and
// the MTP sidecar builder (a port of tools/mtp_sidecar.py with byte-identical output).
#pragma once
#include <cstddef>
#include <cstdint>
#include <functional>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

namespace ni { struct DeviceProfile; }

namespace ni::hub {

// A failure to report to the user as is (offline, not found, out of disk ...): what() is one or two sentences.
struct Error : std::runtime_error {
  using std::runtime_error::runtime_error;
};
// Ctrl+C during a download: the parts are kept, the same command continues it.
struct Stopped : Error {
  using Error::Error;
};

// Files fetched with a model to make it faster. The repos and revisions match the Nace Agent app's model catalog, so
// the app and the CLI download the same bytes.
struct Companion {
  std::string kind;                // "mtp": an MTP head's files; "dflash2": a DFlash2 drafter ("dflash": a DFlash v1
                                   // drafter, in the same dflash2/ folder); "lilicorr": a LiLiCorr drafter (Nemotron
                                   // 3.5 Bolt, Super-VL); "dspark": a DSpark drafter (Nemotron 3.5 Lightning);
                                   // "mtp-sidecar": mtp.safetensors built from an official checkpoint's mtp.* tensors
  std::string repo, revision;
  std::vector<std::string> files;  // the files taken from the repo ("mtp-sidecar": none)
  std::string subdir;              // where they go in the model's folder ("" = beside the weights)
  std::string sha256;              // "mtp-sidecar": sha256 of the result (a pinned revision always builds the same file)
  uint64_t size = 0;               // "mtp-sidecar": its size in bytes
  // a draft model (DFlash2, DFlash v1, LiLiCorr, DSpark), not an MTP head's files
  bool drafter() const { return kind == "dflash2" || kind == "dflash" || kind == "lilicorr" || kind == "dspark"; }
};

// The catalog's drafter for a target of this shape (hidden size, layer count): the companion of the catalog model
// whose drafter was trained on it, or nullptr. A model of the same shape (a fine-tune, an imported GGUF) runs it; the
// engine's load-time checks (DFlash2::find) are what decide whether it fits.
const Companion* drafter_for_shape(int hidden, int layers);

// A GGUF file of a repo, pinned: a variant's weights as llama.cpp's format ships them, converted after the download by
// `kapitsa import` (src/gguf/import.h) into the variant's folder, which then holds the conversion and not the file
// (its routed experts kept in the file's blocks are an APFS clone of it).
struct GgufFile {
  std::string path;    // in the repo: "Qwen3.6-35B-A3B-UD-IQ2_XXS.gguf"
  std::string sha256;
  uint64_t size = 0;
};

// One way to run a model: its weights at one precision, with the companions that speed them up. `--model
// <model>:<variant>` picks one, `--model <model>` the model's default.
struct Variant {
  std::string name;                   // "4bit", "8bit", "6bit", "bf16" (lower case): what follows the ':'
  std::string quant;                  // what the weights are: "MLX affine 4-bit, group 64"
  std::string label;                  // how the home screen names it ("": from the name, 4bit -> 4-bit)
  std::string repo, revision;         // the weights (every file but .gitattributes; with `gguf`, that file alone)
  GgufFile gguf;                      // path "": the repo's own files (MLX); else that file, imported (no companions)
  std::vector<Companion> companions;
  double download_gb = 0;             // weights + companions
};

// The models of the catalog (src/hub/catalog.cpp): Qwen from small to large, then Nemotron from small to large.
struct CatalogModel {
  std::string name;                  // "qwen3.6-35b-a3b"; with the variant, the folder (qwen3.6-35b-a3b-4bit)
  std::vector<std::string> aliases;  // "qwen3.6-35b", "35b"
  std::string title;                 // "Qwen3.6-35B-A3B"
  std::string about;                 // one line for --help
  std::string brief;                 // a few words for the models table of `kapitsa` in a terminal ("": about)
  std::string default_variant;       // the variant `--model <name>` takes where it fits (the API names it <name>)
  // On a Mac the default does not fit (the engine's memory plan of its headers: one --ctx conversation with its
  // drafter), `--model <name>` takes the first of these that fits, else the last: smaller variants, best first.
  std::vector<std::string> fallbacks;
  std::vector<Variant> variants;
  // The variant named `v` (case-insensitive; "" = the default), nullptr if the model has none of that name.
  const Variant* variant(const std::string& v = "") const;
};

const std::vector<CatalogModel>& catalog();
// Pure device selection; the no-argument form uses the current device profile.
const std::vector<CatalogModel>& catalog(const ni::DeviceProfile&);
const CatalogModel* find_model(const std::string& name_or_alias);  // case-insensitive; nullptr if unknown
// A variant's current name: the hidden old names (kquant, kquant5) give q4, q5; any other name comes back unchanged.
std::string current_variant_name(const std::string& variant);
// The folder name (under models_dir()) a variant had before it was renamed (`<model>-kquant` for q4), or "" if it kept its name.
std::string legacy_dir_name(const CatalogModel&, const Variant&);
// Nace AI's combined repos hold one model's packs, a folder each (Q4/, Q5/). Each row is a pack the catalog pins
// in its standalone repo: the combined repo, its folder ("": the repo's root), the combined revision whose folder holds
// the same safetensors, and the standalone repo the catalog downloads. `--model <combined repo>[/<folder>][@<revision>]`
// takes that catalog variant, with its drafter and MTP head; without a folder, the repo's Q4 pack (or its root row).
struct CombinedPack {
  std::string repo, folder, revision, pinned_repo;
};
const std::vector<CombinedPack>& combined_packs();
// The catalog variant whose weights are `repo` (case-insensitive) at `revision` ("" = any), or nullptr.
const Variant* find_variant_by_repo(const std::string& repo, const std::string& revision, const CatalogModel** model);
std::string short_name(const CatalogModel& m);                     // its shortest alias: "35b"
// "qwen3.5-4b:4bit", and "4b" / "4b:8bit" (a variant other than the default is always named)
std::string full_name(const CatalogModel& m, const Variant& v);
std::string short_name(const CatalogModel& m, const Variant& v);


std::string home_dir();     // $KAPITSA_HOME, else ~/.cache/kapitsa
std::string models_dir();   // home_dir() + "/models"
std::string tilde(const std::string& path);  // $HOME/x -> ~/x, for messages

// What --model names.
struct ModelRef {
  enum Kind { kCatalog, kRepo, kLocal } kind = kLocal;
  const CatalogModel* model = nullptr;  // kCatalog
  const Variant* variant = nullptr;     // kCatalog
  std::string repo, revision;           // kCatalog, kRepo ("" revision: the repo's main branch)
  std::string name;                     // for messages and `list`: "qwen3.5-4b:4bit", "org/name[@rev]" or the folder
  std::string id;                       // the API's model id: "qwen3.5-4b" (default variant), "qwen3.5-4b:8bit", ...
  std::string dir;                      // the model's folder
  bool variant_given = false;           // kCatalog: named by <name>:<variant> or by its repo (not the default)
};
// A catalog name or alias with an optional variant ("35b", "qwen3.6-35b", "27b:8bit" ...), a Hugging Face repo id
// "org/name[@revision]", or a local folder. Throws Error with the choices when `arg` is none of them.
ModelRef resolve(const std::string& arg, bool for_removal = false);
// Reserved per-store metadata under models_dir() (.kapitsa-hub/{locks,stages}), kept on the model volume so lock
// names inherit the store's filesystem rules. Reserved paths and redirected metadata parents are errors.
std::string refresh_meta_dir();
std::string refresh_lock_dir();
std::string refresh_stages_dir();
std::string refresh_lock_path(const std::string& dir);
std::string refresh_stage(const std::string& dir);
// True only when `manifest_json` proves an unpinned Hub download of `repo` (never a GGUF import, catalog variant,
// pinned revision, or different repo).
bool manifest_matches_unpinned_repo(const std::string& manifest_json, const std::string& repo);

// Shared per-slot revision lock (LOCK_SH): concurrent readers coexist while refreshes and removals (LOCK_EX) wait off.
class RevisionLock {
 public:
  RevisionLock() = default;
  ~RevisionLock();
  RevisionLock(const RevisionLock&) = delete;
  RevisionLock& operator=(const RevisionLock&) = delete;
  RevisionLock(RevisionLock&& o) noexcept;
  RevisionLock& operator=(RevisionLock&& o) noexcept;
  bool locked() const { return fd_ >= 0; }
  void release() noexcept;
 private:
  friend RevisionLock adopt_revision_lock(int fd) noexcept;
  explicit RevisionLock(int fd) noexcept : fd_(fd) {}
  int fd_ = -1;
};
RevisionLock lock_revision(const std::string& dir);  // shared slot lock (no-op outside models_dir())

// A download that does not fit the disk: what it needs and what is free beyond the 1 GB ensure() keeps spare
struct SpaceShort {
  std::string model;  // "qwen3.6-35b-a3b:4bit"
  std::string dir;    // its folder (not one to delete to make room)
  uint64_t need = 0;  // bytes left to download
  uint64_t free = 0;  // bytes free beyond the spare
};

struct PullOptions {
  std::vector<std::string> from;  // folders to take files from that match the pinned files' checksums
  bool progress = true;           // progress line on stderr
  // Asked when the download does not fit the disk (in a terminal, ui::make_room offers to delete other downloaded
  // models); true when it freed space, and the check runs again
  std::function<bool(const SpaceShort&)> make_room;
  bool* updated = nullptr;               // set when a new or refreshed copy is installed
  bool fail_on_refresh_transfer = false;  // explicit pull reports errors after finding a changed Hub head
  RevisionLock* revision_lock = nullptr;  // if set, keep a shared slot lock across return (downgraded from LOCK_EX)
};

// Makes sure everything the model needs is in ref.dir and returns it. A finished catalog or pinned repo download
// is reused without checking the network. For an unpinned repo, check the Hub head and publish changed revisions
// with an atomic directory exchange; a Hub listing failure leaves the installed copy usable offline.
// Otherwise: list the repos, take what is already there (finished
// files, and in a folder Kapitsa did not download only those that match the pinned checksums; the Hugging Face cache;
// `from` folders; checksums verified, APFS clones so no extra disk), check the free disk space, download the rest in
// parallel ranges (resumable: run again after an interruption), build the MTP
// sidecar if the model has one, verify sizes and sha256, and write the manifest. A GGUF variant (Variant::gguf) takes
// its one pinned file the same way (no listing: offline once the file is here), then imports it over the folder (the
// file goes, its blocks stay in the experts' clone; a stopped import starts again from the downloaded file) before the
// manifest. Throws Error.
std::string ensure(const ModelRef& ref, const PullOptions& opt);
// As Ctrl+C does: the download in progress stops (its parts kept) and ensure() throws Stopped, and so does every
// download started after it. Safe from any thread.
void stop_downloads();
// A model folder that was not downloaded from the catalog (a GGUF import): fetches the catalog drafter that matches its
// shape (drafter_for_shape) into <dir>/dflash2/, unless the folder has one, and lists it in the manifest. Returns what
// happened in a few words ("" when the folder's shape has no catalog drafter or already has one). Throws Error
// (offline, disk full); the model runs without a drafter, only slower.
std::string fetch_drafter(const std::string& dir, bool progress);
// A drafter folder (dflash2/ or drafter/) with its weights in it: what fetch_drafter leaves alone. A folder with only a
// config.json (a download that stopped) does not count, and the next fetch resumes it.
bool drafter_installed(const std::string& dir);
// `kapitsa import --no-drafter` is remembered in the folder's manifest, so `serve --model FILE.gguf` later does not fetch
// the drafter the user declined; a plain `kapitsa import` (no flag) clears it and fetches.
bool drafter_declined(const std::string& dir);
void set_drafter_declined(const std::string& dir, bool declined);
// Every file the manifest lists is there (a finished download).
bool is_complete(const std::string& dir);
// Finished, and (catalog models) at the revisions this Kapitsa pins: ensure() needs no network.
bool is_current(const ModelRef& ref);
// Whether `dir` is a plan folder (plan_dir's: ~/.cache/kapitsa/plans/<model>-<variant>), and whether that plan holds
// this Kapitsa's variant of the model: a plan's files are the model, so it is as present as a download, but it is not
// in the store and has no manifest (a store copy does), so its `.complete` is its only record.
bool is_plan(const std::string& dir);
bool plan_is_current(const std::string& dir);
// Whether a plan's model is on this Mac: planned and holding its weights, not only planned from its headers.
bool plan_has_model(const std::string& dir);

// What a memory plan reads for a model, without its weights: config.json and each safetensors file's header (the
// 8-byte length and the JSON, no tensor data), the companions' too (the MTP head's, the drafter's in dflash2/). For a
// downloaded model, a local folder: the model's own folder. For a catalog model not downloaded yet: fetched once into
// ~/.cache/kapitsa/plans/<name> (a few hundred KB; pinned revisions, so it never changes). A GGUF variant's: what its
// import would write, planned by `kapitsa import` from the file's header (the file's first 16 MB, fetched by a range
// request, or the file itself once its download is complete; planned again by another Kapitsa version). "" when that
// fails (offline) or for a repo outside the catalog.
std::string plan_dir(const ModelRef& ref);
// A GGUF variant's import as its plan sizes it: the bytes it writes beside the downloaded file, and the folder's size
// once done (the file's blocks then belong to the experts' clone). False when it cannot be planned (offline).
struct ImportSize {
  uint64_t write = 0, disk = 0;
};
bool import_size(const ModelRef& ref, ImportSize* out);
// While set, plan_dir() fetches nothing: a plan not already on this Mac is "" (and counted). For answers that must
// be instant and offline, like the help screen's best model for this Mac: exact when offline_misses() stays 0.
// A visit nests, and it is per thread plus a process-wide count, so a worker thread started inside one is inside it
// too; a nested visit's end leaves the outer one open (set_offline(false) and leave_offline).
void set_offline(bool on);
// Ends every visit open on this thread (a plan's own worker threads end with their plan).
void leave_offline();
int offline_misses();
// Whether a fetch from the calling thread is refused now (what plan_dir asks before it fetches).
bool fetch_refused();

// A model in the store, for `kapitsa list`.
struct Installed {
  std::string name, variant, dir, repo, commit;  // name: "qwen3.5-4b:4bit" (catalog), "org/name" or the folder
  bool complete = false;
  uint64_t bytes = 0;                // on disk (finished files + downloaded parts)
  uint64_t total = 0;                // when complete or known
  std::vector<std::string> extras;   // "MTP head", "DFlash2 drafter"
};
std::vector<Installed> installed();
// What deleting `dir` gives back to the disk: each file's data that no APFS clone shares (ATTR_CMNEXT_PRIVATESIZE),
// else its allocated size. A model cloned from another copy (Nace Agent's, a --from folder, the Hugging Face cache)
// frees little or nothing.
uint64_t freeable_bytes(const std::string& dir);
// Remove the model and any pending refresh. No value if neither exists.
std::optional<uint64_t> remove_download(const ModelRef& ref);

// tools/mtp_sidecar.py: mtp.safetensors from an official Qwen3.5 checkpoint's 15 bf16 mtp.* tensors (a Hugging
// Face repo, fetched by range requests at `revision`, or a local folder of HF safetensors). Norm weights get + 1
// (MLX convention), the header records base_hidden_variant. `source` is what the header names (the repo id).
void build_mtp_sidecar(const std::string& src, const std::string& revision, const std::string& out,
                       const std::string& hidden = "post_norm");

// Hex sha256 of a file (CommonCrypto).
std::string sha256_file(const std::string& path);
// "3.30 GB", "241 MB", "12 KB"
std::string fmt_bytes(uint64_t bytes);

}  // namespace ni::hub
