// Kill the real pull immediately before or after the directory exchange.
#include <signal.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

static int interrupt_swap(const char *from, const char *to, unsigned int flags) {
  const char *when = getenv("TEST_HUB_SWAP_INTERRUPT");
  if (when && (flags & RENAME_SWAP) && strcmp(when, "before") == 0) kill(getpid(), SIGKILL);
  const int rc = renamex_np(from, to, flags);
  if (when && (flags & RENAME_SWAP) && rc == 0 && strcmp(when, "after") == 0) kill(getpid(), SIGKILL);
  return rc;
}

__attribute__((used, section("__DATA,__interpose")))
static const struct { const void *replacement, *original; } swap_hook = {interrupt_swap, renamex_np};
