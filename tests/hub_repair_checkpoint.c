#include <copyfile.h>
#include <errno.h>
#include <fcntl.h>
#include <signal.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/param.h>
#include <sys/xattr.h>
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
static int has_range(const char *path) {
  char buf[512];
  int fd = open(path, O_RDONLY);
  if (fd < 0) return 0;
  ssize_t n = read(fd, buf, sizeof(buf) - 1);
  close(fd);
  if (n <= 0) return 0;
  buf[n] = '\0';
  return strstr(buf, "\"done\":[[") != NULL;
}
static int rename_hook(const char *a, const char *b) {
  int r = rename(a, b);
  if (!r && stage(b)) {
    if (ends(b, "/.kapitsa/manifest.json")) checkpoint("manifest-publish");
    else if (ends(b, "/model.safetensors")) checkpoint("weights-publish");
    else if (ends(b, "/EMPTY")) checkpoint("empty-file-publish");
    else if (ends(b, "/model.safetensors.part.json") && has_range(b)) checkpoint("journal-publish");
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
static void pause_removed(const char *p) {
  const char *target = getenv("KAPITSA_RM_PAUSE_PATH");
  if (!target || (strcmp(p, target) && strcmp(p, strrchr(target, '/') + 1))) return;
  int ready = atoi(getenv("KAPITSA_RM_READY_FD"));
  int release = atoi(getenv("KAPITSA_RM_RELEASE_FD"));
  char byte = 'R';
  if (write(ready, &byte, 1) != 1 || read(release, &byte, 1) != 1) _exit(3);
}
static void removed_dir(int fd, const char *p) {
  char parent[MAXPATHLEN];
  if ((stage(p) && ends(p, "/model")) ||
      (!strcmp(p, "model") && fcntl(fd, F_GETPATH, parent) == 0 && stage(parent)))
    checkpoint("during-cleanup");
  pause_removed(p);
}
static int rmdir_hook(const char *p) {
  int r = rmdir(p);
  if (!r) removed_dir(AT_FDCWD, p);
  return r;
}
static int unlinkat_hook(int fd, const char *p, int flags) {
  int r = unlinkat(fd, p, flags);
  if (!r && (flags & AT_REMOVEDIR)) removed_dir(fd, p);
  return r;
}
static int remove_hook(const char *p) {
  int r = remove(p);
  if (!r) removed_dir(AT_FDCWD, p);
  return r;
}
static int setxattr_hook(const char *path, const char *name, const void *value, size_t size,
                         uint32_t position, int options) {
  if (getenv("KAPITSA_REPAIR_FAIL_METADATA") && stage(path) && ends(path, "/model.safetensors") &&
      !strcmp(name, "com.naceai.test.pin-metadata")) {
    dprintf(2, "repair-test: metadata write denied\n");
    errno = EACCES;
    return -1;
  }
  return setxattr(path, name, value, size, position, options);
}
#define HOOK(name, replacement) __attribute__((used,section("__DATA,__interpose"))) \
  static const struct { const void *replacement_fn, *original_fn; } hook_##name = {replacement, name}
HOOK(copyfile, copy_hook);
HOOK(link, link_hook);
HOOK(rename, rename_hook);
HOOK(renamex_np, swap_hook);
HOOK(pwrite, write_hook);
HOOK(ftruncate, truncate_hook);
HOOK(rmdir, rmdir_hook);
HOOK(unlinkat, unlinkat_hook);
HOOK(remove, remove_hook);
HOOK(setxattr, setxattr_hook);
