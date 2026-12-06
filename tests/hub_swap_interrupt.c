#include <fcntl.h>
#include <signal.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/param.h>
#include <unistd.h>

static int staged(const char *p) { return strstr(p, "/.kapitsa-hub/stages/test--resume/") != NULL; }
static int ends(const char *p, const char *s) {
  size_t n = strlen(p), m = strlen(s);
  return n >= m && strcmp(p + n - m, s) == 0;
}
static void hit(const char *name) {
  const char *stop = getenv("REVIEW_CRASH_AT");
  if (stop && strcmp(stop, name) == 0) { dprintf(2, "review-crash-at=%s\n", name); kill(getpid(), SIGKILL); }
}
static int hooked_rename(const char *a, const char *b) {
  int rc = rename(a, b);
  if (!rc && staged(b)) {
    const char *rel = strstr(b, "/stages/test--resume/") + strlen("/stages/test--resume/");
    if (ends(b, "/refresh-commit")) hit("marker-publish");
    else if (ends(b, "/manifest.json")) hit("manifest-publish");
    else if (ends(b, ".part.json")) hit("parts-journal-publish");
    else if (!strchr(rel, '/')) hit(rel);
  }
  return rc;
}
static int hooked_unlink(const char *p) {
  int rc = unlink(p);
  if (!rc && staged(p) && ends(p, "/refresh-commit")) hit("marker-remove");
  return rc;
}
static int hooked_swap(const char *a, const char *b, unsigned int flags) {
  if (flags & RENAME_SWAP) hit("before-swap");
  int rc = renamex_np(a, b, flags);
  if (!rc && (flags & RENAME_SWAP)) hit("after-swap");
  return rc;
}
static int hooked_link(const char *a, const char *b) {
  int rc = link(a,b);
  if (!rc && staged(b) && ends(b, "/review-local.txt")) hit("local-file-preserve");
  return rc;
}
static ssize_t hooked_pwrite(int fd, const void *p, size_t n, off_t off) {
  ssize_t rc = pwrite(fd,p,n,off);
  char path[MAXPATHLEN];
  if (rc > 0 && fcntl(fd, F_GETPATH, path) == 0 && staged(path) && ends(path,".part")) hit("part-write");
  return rc;
}
static int hooked_truncate(int fd, off_t n) {
  int rc = ftruncate(fd,n);
  char path[MAXPATHLEN];
  if (rc == 0 && fcntl(fd, F_GETPATH, path) == 0 && staged(path) && ends(path,".part")) hit("part-size");
  return rc;
}
#define HOOK(name, replacement) __attribute__((used,section("__DATA,__interpose"))) \
static const struct { const void *new_fn, *old_fn; } hook_##name = {replacement,name}
HOOK(rename,hooked_rename);
HOOK(unlink,hooked_unlink);
HOOK(renamex_np,hooked_swap);
HOOK(link,hooked_link);
HOOK(pwrite,hooked_pwrite);
HOOK(ftruncate,hooked_truncate);
