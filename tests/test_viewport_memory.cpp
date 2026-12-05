/* SPDX-FileCopyrightText: 2026 Blender Foundation / Moldavite
 *
 * SPDX-License-Identifier: Apache-2.0
 *
 * Standalone unit tests for util/viewport_memory.h (the viewport session's concurrent-states cap,
 * texture cache settings and the limit on concurrent .tx generation). The header needs only the standard library; it lives in
 * hdcycles-viewport.patch (tests/test_mem_viewport.py extracts it and runs this file). By hand,
 * with C = the patched Cycles source:
 *   clang++ -std=c++20 -O1 -Wall -Wextra -fsanitize=address,undefined \
 *     '-DCCL_NAMESPACE_BEGIN=namespace ccl {' '-DCCL_NAMESPACE_END=}' -I$C/src \
 *     tests/test_viewport_memory.cpp -o /tmp/test_viewport_memory && /tmp/test_viewport_memory
 */

#include <atomic>
#include <chrono>
#include <cstdio>
#include <string>
#include <thread>
#include <vector>

#include "util/viewport_memory.h"

using namespace ccl;

static int failures = 0;
#define CHECK(cond) \
  do { \
    if (!(cond)) { \
      std::printf("FAIL line %d: %s\n", __LINE__, #cond); \
      ++failures; \
    } \
  } while (0)

/* Metal's ConcurrentStatesParams on an M2-or-later: baseline 4194304, up to 4x. */
struct Params {
  int baseline = 4194304;
  int min = 65536;
  int max = 4194304 * 4;
};
/* An M1: the count is fixed. */
static Params m1()
{
  Params p;
  p.min = p.max = p.baseline;
  return p;
}

static void test_parse_states_cap()
{
  int cap = 99;
  CHECK(viewport_states_cap_parse("", cap) && cap == 0);       // unset: the baseline
  CHECK(viewport_states_cap_parse("0", cap) && cap == -1);     // 0: Cycles' adaptive behaviour
  CHECK(viewport_states_cap_parse("2097152", cap) && cap == 2097152);
  CHECK(viewport_states_cap_parse("16777216", cap) && cap == 16777216);
  CHECK(!viewport_states_cap_parse("abc", cap) && cap == 0);   // invalid: the baseline
  CHECK(!viewport_states_cap_parse("12x", cap) && cap == 0);
  CHECK(!viewport_states_cap_parse("-5", cap) && cap == 0);
  CHECK(viewport_states_cap_parse(" 7", cap) && cap == 7);     // strtol skips leading blanks
  CHECK(!viewport_states_cap_parse("99999999999999999999", cap) && cap == 0);
  CHECK(!viewport_states_cap_parse("4294967296", cap) && cap == 0);  // above INT_MAX
}

static void test_default_cap_is_the_baseline()
{
  Params p;
  CHECK(viewport_states_cap_apply(p, 0, false));
  CHECK(p.baseline == 4194304 && p.max == 4194304 && p.min == 65536);
  /* Still adaptive downwards: min < max. */
  CHECK(p.min < p.max);
}

static void test_explicit_cap()
{
  Params p;
  CHECK(viewport_states_cap_apply(p, 8388608, false));  // 2x baseline: below the 4x maximum
  CHECK(p.baseline == 4194304 && p.max == 8388608);

  Params q;
  CHECK(viewport_states_cap_apply(q, 1048576, false));  // below the baseline lowers it too
  CHECK(q.baseline == 1048576 && q.max == 1048576 && q.min == 65536);

  Params r;
  CHECK(viewport_states_cap_apply(r, 100, false));  // below the minimum lowers that as well
  CHECK(r.baseline == 100 && r.min == 100 && r.max == 100);
}

static void test_no_cap_and_user_override()
{
  Params p;
  CHECK(!viewport_states_cap_apply(p, -1, false));  // 0 in the environment: Cycles' behaviour
  CHECK(p.baseline == 4194304 && p.max == 4194304 * 4);

  Params q;
  CHECK(!viewport_states_cap_apply(q, 0, true));  // the user's CYCLES_CONCURRENT_STATES_MAX wins
  CHECK(!viewport_states_cap_apply(q, 1000, true));
  CHECK(q.baseline == 4194304 && q.max == 4194304 * 4 && q.min == 65536);
}

static void test_cap_that_changes_nothing()
{
  Params p;
  CHECK(!viewport_states_cap_apply(p, 4194304 * 4, false));  // already the maximum
  CHECK(!viewport_states_cap_apply(p, 4194304 * 8, false));  // above it
  CHECK(p.max == 4194304 * 4);

  Params fixed = m1();
  CHECK(!viewport_states_cap_apply(fixed, 0, false));  // M1: baseline == max, nothing to cap
  CHECK(fixed.baseline == 4194304 && fixed.max == 4194304);
  CHECK(viewport_states_cap_apply(fixed, 1048576, false));  // an explicit lower value still applies
  CHECK(fixed.baseline == 1048576 && fixed.min == 1048576 && fixed.max == 1048576);
}

static void test_tx_cache()
{
  const std::string home = "/Users/someone";

  /* Unset: one central folder under the user's caches, never next to the textures. */
  ViewportTxCache c = viewport_tx_cache_parse("", home);
  CHECK(c.generate && c.path == "/Users/someone/Library/Caches/Silica/cycles-tx");
  CHECK(c.path == viewport_tx_cache_default_path(home));

  /* Unset without HOME (or a relative one): off, not a folder in the working directory. */
  c = viewport_tx_cache_parse("", "");
  CHECK(!c.generate && c.path.empty());
  c = viewport_tx_cache_parse("", "relative/home");
  CHECK(!c.generate && c.path.empty());

  for (const char *off : {"off", "OFF", "Off", "0", "false", "False", "no", "none", "None"}) {
    c = viewport_tx_cache_parse(off, home);
    CHECK(!c.generate && c.path.empty());
    c = viewport_tx_cache_parse(off, "");
    CHECK(!c.generate && c.path.empty());
  }

  c = viewport_tx_cache_parse("/Volumes/Cache/tx-cache", home);
  CHECK(c.generate && c.path == "/Volumes/Cache/tx-cache");
  c = viewport_tx_cache_parse("/Volumes/Cache/tx-cache", "");  // an explicit path needs no HOME
  CHECK(c.generate && c.path == "/Volumes/Cache/tx-cache");

  c = viewport_tx_cache_parse("blender_tx", home);  // relative: Cycles' semantics, kept verbatim
  CHECK(c.generate && c.path == "blender_tx");

  c = viewport_tx_cache_parse("/tmp/Off", home);  // only the bare word switches it off
  CHECK(c.generate && c.path == "/tmp/Off");
}

static void test_tx_jobs_parse()
{
  int jobs = 0;
  CHECK(viewport_tx_jobs_parse("", jobs) && jobs == 2);  // default
  CHECK(kViewportTxJobsDefault == 2);
  CHECK(viewport_tx_jobs_parse("1", jobs) && jobs == 1);
  CHECK(viewport_tx_jobs_parse("8", jobs) && jobs == 8);
  CHECK(!viewport_tx_jobs_parse("0", jobs) && jobs == 2);
  CHECK(!viewport_tx_jobs_parse("-3", jobs) && jobs == 2);
  CHECK(!viewport_tx_jobs_parse("two", jobs) && jobs == 2);
  CHECK(!viewport_tx_jobs_parse("4x", jobs) && jobs == 2);
  CHECK(!viewport_tx_jobs_parse("2000", jobs) && jobs == 2);
  CHECK(!viewport_tx_jobs_parse("99999999999999999999", jobs) && jobs == 2);
}

static void test_limiter_basics()
{
  TxJobLimiter limiter(2);
  const std::function<bool()> never = [] { return false; };
  CHECK(limiter.acquire(never));
  CHECK(limiter.acquire(never));
  CHECK(limiter.running() == 2 && limiter.peak() == 2);
  limiter.release();
  CHECK(limiter.running() == 1);
  CHECK(limiter.acquire(never));
  limiter.release();
  limiter.release();
  CHECK(limiter.running() == 0);
  limiter.release();  // a stray release never goes below zero
  CHECK(limiter.running() == 0);

  TxJobLimiter clamped(0);  // a limit below 1 is 1
  CHECK(clamped.acquire(never));
  const std::function<bool()> always = [] { return true; };
  CHECK(!clamped.acquire(always));
}

static void test_a_full_limiter_does_not_block_a_cancel()
{
  TxJobLimiter limiter(1);
  const std::function<bool()> never = [] { return false; };
  CHECK(limiter.acquire(never));  // the only slot is taken and stays taken

  /* A waiter whose cancel turns true after a while returns false soon, without a slot. */
  std::atomic<bool> cancelled{false};
  std::atomic<bool> returned{false};
  bool got = true;
  std::thread waiter([&] {
    got = limiter.acquire([&] { return cancelled.load(); }, std::chrono::milliseconds(5));
    returned = true;
  });
  std::this_thread::sleep_for(std::chrono::milliseconds(40));
  CHECK(!returned.load());  // still waiting
  const auto t0 = std::chrono::steady_clock::now();
  cancelled = true;
  waiter.join();
  const auto waited = std::chrono::steady_clock::now() - t0;
  CHECK(returned.load() && !got);
  CHECK(waited < std::chrono::milliseconds(1000));
  CHECK(limiter.running() == 1);  // the cancelled waiter took nothing

  /* Already cancelled: returns false at once even though a slot is free. */
  limiter.release();
  const std::function<bool()> always = [] { return true; };
  CHECK(!limiter.acquire(always));
  CHECK(limiter.running() == 0);
}

static void test_a_release_wakes_a_waiter()
{
  TxJobLimiter limiter(1);
  const std::function<bool()> never = [] { return false; };
  CHECK(limiter.acquire(never));
  std::atomic<bool> got{false};
  std::thread waiter([&] {
    /* A long poll: only the release's notification can wake it in time. */
    got = limiter.acquire(never, std::chrono::milliseconds(5000));
  });
  std::this_thread::sleep_for(std::chrono::milliseconds(30));
  CHECK(!got.load());
  const auto t0 = std::chrono::steady_clock::now();
  limiter.release();
  waiter.join();
  CHECK(got.load());
  CHECK(std::chrono::steady_clock::now() - t0 < std::chrono::milliseconds(2000));
  limiter.release();
}

static void test_many_jobs_never_exceed_the_limit()
{
  for (const int limit : {1, 2, 3}) {
    TxJobLimiter limiter(limit);
    std::atomic<int> inside{0};
    std::atomic<int> max_inside{0};
    std::atomic<int> done{0};
    const std::function<bool()> never = [] { return false; };
    std::vector<std::thread> threads;
    for (int i = 0; i < 24; ++i) {  // 24 "images" at once, as a parallel_for starts them
      threads.emplace_back([&] {
        const TxJobSlot slot(limiter, never);
        CHECK(slot.acquired());
        const int now = ++inside;
        int seen = max_inside.load();
        while (now > seen && !max_inside.compare_exchange_weak(seen, now)) {
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(3));
        --inside;
        ++done;
      });
    }
    for (std::thread &t : threads) {
      t.join();
    }
    CHECK(done == 24);
    CHECK(max_inside.load() <= limit);
    CHECK(limiter.peak() == limit);  // and the slots were used
    CHECK(limiter.running() == 0);   // every slot came back
  }
}

static void test_slot_is_released_at_scope_end_and_when_cancelled()
{
  TxJobLimiter limiter(1);
  const std::function<bool()> never = [] { return false; };
  const std::function<bool()> always = [] { return true; };
  {
    const TxJobSlot slot(limiter, never);
    CHECK(slot.acquired() && limiter.running() == 1);
  }
  CHECK(limiter.running() == 0);
  {
    const TxJobSlot slot(limiter, always);
    CHECK(!slot.acquired() && limiter.running() == 0);
  }
  CHECK(limiter.running() == 0);
}

int main()
{
  test_parse_states_cap();
  test_default_cap_is_the_baseline();
  test_explicit_cap();
  test_no_cap_and_user_override();
  test_cap_that_changes_nothing();
  test_tx_cache();
  test_tx_jobs_parse();
  test_limiter_basics();
  test_a_full_limiter_does_not_block_a_cancel();
  test_a_release_wakes_a_waiter();
  test_many_jobs_never_exceed_the_limit();
  test_slot_is_released_at_scope_end_and_when_cancelled();
  if (failures) {
    std::printf("%d failure(s)\n", failures);
    return 1;
  }
  std::printf("test_viewport_memory: all tests passed\n");
  return 0;
}
