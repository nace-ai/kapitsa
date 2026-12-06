// Which model to run, asked in the terminal: `kapitsa serve` and `kapitsa claude|codex|opencode|pi` without --model.
// The model first (arrow keys or j/k, Enter; Esc or Ctrl+C cancels), then its precision (Esc goes back; a model with
// one precision skips it). Each choice shows its download size, whether it is downloaded, the context it would run with
// and whether it fits this Mac with its draft model (the engine's own plan, offline, as the home screen's ★). Tab
// (Shift+Tab back) changes the context on both screens: the default (the model's limit, less where memory is tight), 32K, 128K,
// 256K or max, the model's own limit. The last choice comes first, so Enter twice repeats the last run: it is kept,
// with its context, in state.json in Kapitsa's home (~/.cache/kapitsa, KAPITSA_HOME moves it), and a --model naming a
// catalog model updates it too; with no history, the best model for this Mac at the default context.
//
// Never asked where it could block a program: stdin, stdout or stderr not a terminal (the app, scripts, a brew
// service), TERM=dumb, CI, KAPITSA_NO_PROMPT, --yes, a background job. Those start the last choice when it is
// downloaded (last_pick_here; not with --yes), else the best model for this Mac.
#pragma once
#include "engine/engine.h"
#include "hub/hub.h"

#include <functional>
#include <optional>
#include <string>

namespace ni::ui {

// Whether the picker may ask (see above); `yes`: --yes was given
bool can_prompt(bool yes);

// What was picked: the model as --model takes it ("qwen3.6-35b-a3b:6bit") and the context as --context does (0 the
// default, kContextMax, or tokens)
struct Pick {
  std::string model;
  int context = 0;
};
// Asks, with the terminal in raw mode until the answer (restored on Esc, Ctrl+C and signals). The choice, after a line
// that confirms it (and the download it needs), or nullopt when cancelled. `opt` and `budget`: what the fit marks are
// planned for; `command`: the command that runs it ("kapitsa serve"), for the hint that names the choice with --model;
// `context`: the --context given (0 none: the last one picked, else the default); ask_context false (kapitsa bench, which
// runs its own): no context to choose, the fits planned at opt.context. `elsewhere`, if given: where a model runs whole
// on the network ("Studio, 58 tok/s", "" nowhere), asked again as the screen redraws; a model too big for this Mac that
// runs whole elsewhere says so instead, and picking it sends its requests there (route.h).
std::optional<Pick> pick_model(const EngineOptions& opt, size_t budget, const std::string& command, int context = 0,
                               bool ask_context = true,
                               std::function<std::string(const hub::CatalogModel&)> elsewhere = nullptr);

// A download that does not fit the disk (hub::PullOptions::make_room): the other downloaded models, each with what
// deleting it gives back (one that is an APFS clone of another copy frees nothing), to select (space) and delete
// (Enter, once the selection frees enough). True when it deleted some; false when cancelled or nobody could answer.
bool make_room(const hub::SpaceShort& s);

struct MakeRoomTarget { std::string name, dir; uint64_t frees = 0; bool sel = false; };
// Remove selected direct-child store models through a locked remover (production passes hub::remove_download).
template <class RemoveFn, class OnError, class OnDeleted>
inline bool remove_make_room_targets(const std::vector<MakeRoomTarget>& rows, const std::string& store_dir,
                                     const std::string& exclude_dir, RemoveFn&& remove_fn, OnError&& on_error,
                                     OnDeleted&& on_deleted) {
  bool any = false;
  const std::string root = store_dir + "/";
  for (const auto& r : rows) {
    if (!r.sel || r.dir == exclude_dir || r.dir.compare(0, root.size(), root) != 0 || r.dir.size() <= root.size() ||
        r.dir.find('/', root.size()) != std::string::npos) continue;
    hub::ModelRef ref; ref.kind = hub::ModelRef::kLocal; ref.dir = r.dir; ref.name = r.name;
    try {
      if (const auto freed = remove_fn(ref)) { on_deleted(r, *freed); any = true; }
    } catch (const std::exception& e) { on_error(r, e.what()); }
  }
  return any;
}

// Keeps a catalog model named with --model (or picked) as the next picker's first choice, when a person runs the
// command in a terminal (the app's and scripts' runs leave it alone); other models are not kept
void remember(const hub::ModelRef& r);

// The model picked last (or named with --model in a terminal), for a run nobody is asked in (a brew service, a script):
// when it is downloaded at this Kapitsa's pinned revisions, so that it starts without the network, and this kapitsa is
// not an app's, which names its own model. Else nullopt: the best model for this Mac, as before (issue 653: the Homebrew
// service downloaded the 35B again whenever it was deleted, while the models the user picked sat unused).
std::optional<hub::ModelRef> last_pick_here();

// "qwen3.6-35b-a3b · 4-bit": a model id as a server reports it, for a line about the running server
std::string model_label(const std::string& id);

}  // namespace ni::ui
