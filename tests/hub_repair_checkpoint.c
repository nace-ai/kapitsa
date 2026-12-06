#include <copyfile.h>
#include <fcntl.h>
#include <signal.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/param.h>
#include <unistd.h>

static int stage(const char *p) { return strstr(p, "/.kapitsa-pin-repair.") != NULL; }
static int ends(const char *p, const char *tail) {
  size_t n = strlen(p), t = strlen(tail);
  return n >= t && !strcmp(p + n - t, tail);
}
static void checkpoint(const char *name) {
  const char *cut = getenv("KAPITSA_REPAIR_CUT");
  if (cut && !strcmp(cut, name)) {
    dprintf(2, "repair-cut=%s\n", name);
    kill(getpid(), SIGKILL);
  }
}
static int copy_hook(const char *a, const char *b, copyfile_state_t s, copyfile_flags_t flags) {
  int r = copyfile(a, b, s, flags);
  if (!r && stage(b) && ends(b, "/model")) checkpoint("clone");
  return r;
}
static int link_hook(const char *a, const char *b) {
  int r = link(a, b);
  if (!r && stage(b) && ends(b, "/.kapitsa/lock")) checkpoint("lock-link");
  return r;
}
static int contains(const char *path, const char *text) {
  char buf[512];
  int fd = open(path, O_RDONLY);
  if (fd < 0) return 0;
  ssize_t n = read(fd, buf, sizeof(buf) - 1);
  close(fd);
  if (n <= 0) return 0;
  buf[n] = '\0';
  return strstr(buf, text) != NULL;
}
static int rename_hook(const char *a, const char *b) {
  if (stage(b) && ends(b, "/model.safetensors")) checkpoint("before-weights-publish");
  int r = rename(a, b);
  if (!r && stage(b)) {
    if (ends(b, "/.kapitsa/manifest.json")) checkpoint("manifest-publish");
    else if (ends(b, "/model.safetensors")) checkpoint("weights-publish");
    else if (ends(b, "/EMPTY")) checkpoint("empty-file-publish");
    else if (ends(b, "/model.safetensors.part.json") && contains(b, "\"done\":[[")) checkpoint("journal-publish");
    else if (ends(b, "/owner.json") && contains(b, "\"phase\":\"discarding\"")) checkpoint("discard-marked");
  }
  return r;
}
static int swap_hook(const char *a, const char *b, unsigned int flags) {
  int watched = stage(a) && (flags & RENAME_SWAP);
  if (watched) checkpoint("before-swap");
  int r = renamex_np(a, b, flags);
  if (!r && watched) checkpoint("after-swap");
  return r;
}
static int weight_part(int fd) {
  char path[MAXPATHLEN];
  return fcntl(fd, F_GETPATH, path) == 0 && stage(path) && ends(path, "/model.safetensors.part");
}
static ssize_t write_hook(int fd, const void *p, size_t n, off_t off) {
  ssize_t r = pwrite(fd, p, n, off);
  if (r > 0 && weight_part(fd)) checkpoint("part-write");
  return r;
}
static int truncate_hook(int fd, off_t n) {
  int r = ftruncate(fd, n);
  if (!r && weight_part(fd)) checkpoint("part-size");
  return r;
}
#define HOOK(name, replacement) __attribute__((used,section("__DATA,__interpose"))) \
  static const struct { const void *replacement_fn, *original_fn; } hook_##name = {replacement, name}
HOOK(copyfile, copy_hook);
HOOK(link, link_hook);
HOOK(rename, rename_hook);
HOOK(renamex_np, swap_hook);
HOOK(pwrite, write_hook);
HOOK(ftruncate, truncate_hook);
