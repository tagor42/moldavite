/* SPDX-FileCopyrightText: 2026 Blender Foundation / Moldavite
 *
 * SPDX-License-Identifier: Apache-2.0
 *
 * Standalone unit tests for hydra/present_ring.h (the Metal present path's ring-slot and texture
 * generation bookkeeping). The header needs only the standard library; compile it from the
 * patched Cycles tree (C = the Cycles source):
 *   clang++ -std=c++20 -O2 -Wall '-DCCL_NAMESPACE_BEGIN=namespace ccl {' '-DCCL_NAMESPACE_END=}' \
 *     -I$C/src tests/test_present_ring.cpp -o /tmp/test_present_ring && /tmp/test_present_ring
 */

#include <cstdio>
#include <cstdlib>
#include <atomic>
#include <mutex>
#include <thread>
#include <vector>

#include "hydra/present_ring.h"

using namespace ccl;
using State = PresentRing::State;

static int failures = 0;
#define CHECK(cond) \
  do { \
    if (!(cond)) { \
      std::printf("FAIL line %d: %s\n", __LINE__, #cond); \
      ++failures; \
    } \
  } while (0)

static void test_ring_basic_cycle()
{
  PresentRing ring(3);
  const int a = ring.acquire_for_write();
  CHECK(a == 0 && ring.state(a) == State::Writing);
  CHECK(ring.take_for_blit() == -1);  // nothing Ready while the only frame is being written
  const uint64_t seq = ring.finish_write(a, true);
  CHECK(seq == 1 && ring.state(a) == State::Ready);
  const int b = ring.take_for_blit();
  CHECK(b == a && ring.state(b) == State::InFlight);
  CHECK(!ring.idle());
  ring.blit_done(b);
  CHECK(ring.state(b) == State::Free && ring.idle());
}

static void test_never_writes_an_in_flight_slot()
{
  PresentRing ring(3);
  /* Three frames, each taken by the host and not yet completed: no slot is writable. */
  for (int i = 0; i < 3; ++i) {
    const int s = ring.acquire_for_write();
    CHECK(s >= 0);
    ring.finish_write(s, true);
    CHECK(ring.take_for_blit() == s);
  }
  CHECK(ring.count_in(State::InFlight) == 3);
  CHECK(ring.acquire_for_write() == -1);  // the caller waits (bounded) or skips the frame
  ring.blit_done(1);
  CHECK(ring.acquire_for_write() == 1);
  CHECK(ring.state(0) == State::InFlight && ring.state(2) == State::InFlight);
}

static void test_ready_slot_is_superseded_latest_wins()
{
  PresentRing ring(3);
  /* The host does not draw: the writer keeps producing, never running out of slots. */
  int last = -1;
  for (int i = 0; i < 20; ++i) {
    const int s = ring.acquire_for_write();
    CHECK(s >= 0);
    CHECK(ring.finish_write(s, true) == uint64_t(i + 1));
    last = s;
  }
  CHECK(ring.count_in(State::InFlight) == 0);
  CHECK(ring.take_for_blit() == last);  // the newest frame
  CHECK(ring.count_in(State::Ready) == 0);  // older ready frames were freed
}

static void test_failed_write_frees_the_slot()
{
  PresentRing ring(2);
  const int a = ring.acquire_for_write();
  CHECK(ring.finish_write(a, false) == 0);
  CHECK(ring.state(a) == State::Free);
  CHECK(ring.take_for_blit() == -1);
  CHECK(ring.finish_write(a, true) == 0);  // not Writing any more
}

static void test_blit_done_ignores_a_slot_not_in_flight()
{
  PresentRing ring(3);
  const int a = ring.acquire_for_write();
  ring.blit_done(a);  // a stale or duplicate completion must not free a slot being written
  CHECK(ring.state(a) == State::Writing);
  ring.blit_done(-1);
  ring.blit_done(99);
}

static void test_in_flight_slot_survives_new_frames()
{
  PresentRing ring(3);
  int s = ring.acquire_for_write();
  ring.finish_write(s, true);
  const int flying = ring.take_for_blit();
  for (int i = 0; i < 10; ++i) {
    const int w = ring.acquire_for_write();
    CHECK(w >= 0 && w != flying);
    ring.finish_write(w, true);
  }
  CHECK(ring.state(flying) == State::InFlight);
}

static void test_generations_publish_and_retire()
{
  PresentGenerations gens;
  const PresentGenerations::Ns t0 = 1000;
  const uint64_t g1 = gens.add_pending();
  CHECK(g1 == 1 && !gens.ready_to_publish(g1));
  gens.blit_begin(g1);
  CHECK(!gens.ready_to_publish(g1) && !gens.idle());
  gens.blit_done(g1);
  CHECK(gens.ready_to_publish(g1) && gens.idle());
  gens.publish(g1, t0);
  CHECK(gens.published() == g1 && gens.pending() == 0);

  /* A resize: g2 is filled while the host still shows g1. */
  const uint64_t g2 = gens.add_pending();
  gens.blit_begin(g2);
  CHECK(gens.published() == g1);
  gens.blit_done(g2);
  gens.publish(g2, t0 + 10);
  CHECK(gens.published() == g2 && gens.retired_count() == 1);

  /* The host has not fetched g2 yet: g1 stays alive. */
  CHECK(gens.collect_releasable(t0 + 20).empty());
  gens.host_fetched(g1);  // fetching the old handle does not count
  CHECK(gens.collect_releasable(t0 + 30).empty());
  gens.host_fetched(g2);
  /* The host fetched the successor, but g1 (retired at t0 + 10) is still inside the grace period:
   * a host thread may hold its handle between GetResource and encoding. */
  const PresentGenerations::Ns grace = PresentGenerations::Params().grace_ns;
  CHECK(gens.collect_releasable(t0 + 40).empty());
  CHECK(gens.collect_releasable(t0 + 10 + grace - 1).empty());
  const std::vector<uint64_t> freed = gens.collect_releasable(t0 + 10 + grace);
  CHECK(freed.size() == 1 && freed[0] == g1);
  CHECK(gens.size() == 1 && gens.published() == g2);
}

static void test_fetched_successor_is_not_enough_before_the_grace()
{
  PresentGenerations::Params p;
  p.grace_ns = 1000;
  PresentGenerations gens(p);
  const uint64_t g1 = gens.add_pending();
  gens.blit_begin(g1);
  gens.blit_done(g1);
  gens.publish(g1, 0);
  const uint64_t g2 = gens.add_pending();
  gens.blit_begin(g2);
  gens.blit_done(g2);
  gens.publish(g2, 100);  // g1 retired at 100
  gens.host_fetched(g2);
  CHECK(gens.collect_releasable(100).empty());
  CHECK(gens.collect_releasable(1099).empty());
  CHECK(gens.retired_count() == 1);
  const std::vector<uint64_t> freed = gens.collect_releasable(1100);
  CHECK(freed.size() == 1 && freed[0] == g1);
}

static void test_grace_alone_is_not_enough()
{
  /* Past the grace, but the host did not fetch the successor and too few newer ones exist. */
  PresentGenerations::Params p;
  p.grace_ns = 100;
  p.min_newer = 2;
  p.max_retired = 4;
  PresentGenerations gens(p);
  const uint64_t g1 = gens.add_pending();
  gens.blit_begin(g1);
  gens.blit_done(g1);
  gens.publish(g1, 0);
  const uint64_t g2 = gens.add_pending();
  gens.blit_begin(g2);
  gens.blit_done(g2);
  gens.publish(g2, 10);
  CHECK(gens.collect_releasable(1'000'000).empty());
  CHECK(gens.retired_count() == 1);
}

static void test_failed_blit_never_publishes_a_pending_texture()
{
  PresentGenerations gens;
  const uint64_t g1 = gens.add_pending();
  gens.blit_begin(g1);
  gens.blit_failed(g1);
  CHECK(!gens.ready_to_publish(g1) && gens.idle() && gens.pending() == 0);
  gens.publish(g1, 0);  // an abandoned texture cannot be published
  CHECK(gens.published() == 0);
  const std::vector<uint64_t> freed = gens.collect_releasable(0);  // at once: never shown
  CHECK(freed.size() == 1 && freed[0] == g1 && gens.size() == 0);

  /* A blit that completed before a later one failed: the texture may hold a partial frame. */
  const uint64_t g2 = gens.add_pending();
  gens.blit_begin(g2);
  gens.blit_done(g2);
  gens.blit_begin(g2);
  CHECK(gens.ready_to_publish(g2));
  gens.blit_failed(g2);
  CHECK(!gens.ready_to_publish(g2));
  gens.publish(g2, 0);
  CHECK(gens.published() == 0);

  /* While it is still being written it is not released. */
  const uint64_t g3 = gens.add_pending();
  gens.blit_begin(g3);
  gens.abandon(g3);
  CHECK(gens.collect_releasable(0).size() == 1);  // only g2: g3's blit is in flight
  gens.blit_failed(g3);
  CHECK(gens.collect_releasable(0).size() == 1 && gens.size() == 0);
}

static void test_failed_blit_keeps_a_published_texture()
{
  PresentGenerations gens;
  const uint64_t g1 = gens.add_pending();
  gens.blit_begin(g1);
  gens.blit_done(g1);
  gens.publish(g1, 0);
  gens.blit_begin(g1);  // a later frame's blit into the published texture
  CHECK(!gens.idle());
  gens.blit_failed(g1);
  CHECK(gens.published() == g1 && gens.idle());  // still shown, previous contents stay
  CHECK(gens.collect_releasable(1'000'000'000'000).empty());
  CHECK(!gens.ready_to_publish(g1));  // not Pending

  /* A retired texture whose last blit failed is released by the normal rule only. */
  const uint64_t g2 = gens.add_pending();
  gens.blit_begin(g2);
  gens.blit_done(g2);
  gens.publish(g2, 5);
  gens.host_fetched(g2);
  gens.blit_failed(g1);  // stale failure for the retired one: no underflow, state unchanged
  CHECK(gens.retired_count() == 1);
  CHECK(gens.collect_releasable(6).empty());
  CHECK(gens.collect_releasable(5 + PresentGenerations::Params().grace_ns).size() == 1);

  gens.blit_failed(12345);  // unknown generation: ignored
}

static void test_retired_texture_waits_for_gpu_writes()
{
  PresentGenerations gens;
  const uint64_t g1 = gens.add_pending();
  gens.blit_begin(g1);
  gens.blit_done(g1);
  gens.publish(g1, 0);
  gens.blit_begin(g1);  // a per-frame blit into the published texture, still running
  const uint64_t g2 = gens.add_pending();
  gens.blit_begin(g2);
  gens.blit_done(g2);
  gens.publish(g2, 5);
  gens.host_fetched(g2);
  CHECK(gens.collect_releasable(1'000'000'000'000).empty());  // a blit still writes g1
  gens.blit_done(g1);
  CHECK(gens.collect_releasable(1'000'000'000'000).size() == 1);
}

static void test_host_never_asks_again_grace_and_newer_generations()
{
  PresentGenerations::Params p;
  p.grace_ns = 100;
  p.min_newer = 2;
  p.max_retired = 4;
  PresentGenerations gens(p);
  uint64_t g[4];
  for (int i = 0; i < 4; ++i) {
    g[i] = gens.add_pending();
    gens.blit_begin(g[i]);
    gens.blit_done(g[i]);
    gens.publish(g[i], 1000 * (i + 1));
  }
  /* g[0] was retired at t=2000 (3 newer generations), g[1] at 3000 (2 newer), g[2] at 4000 (1
   * newer). At t=2050 the grace period (100) has not passed for any of them. */
  CHECK(gens.collect_releasable(2050).empty());
  /* At t=3200 it has for g[0] and g[1], which have at least min_newer newer generations. */
  std::vector<uint64_t> freed = gens.collect_releasable(3200);
  CHECK(freed.size() == 2 && freed[0] == g[0] && freed[1] == g[1]);  // g[2] has only 1 newer
  CHECK(gens.published() == g[3] && gens.retired_count() == 1);
}

static void test_abandoned_pending_texture_is_released_after_its_blit()
{
  PresentGenerations gens;
  const uint64_t g1 = gens.add_pending();
  gens.blit_begin(g1);
  gens.abandon(g1);
  CHECK(gens.collect_releasable(0).empty());  // the GPU still writes it
  gens.blit_done(g1);
  const std::vector<uint64_t> freed = gens.collect_releasable(0);
  CHECK(freed.size() == 1 && freed[0] == g1 && gens.size() == 0);
  gens.publish(g1, 0);  // forgotten generations cannot be published
  CHECK(gens.published() == 0);
}

static void test_drain_returns_everything()
{
  PresentGenerations gens;
  const uint64_t a = gens.add_pending();
  const uint64_t b = gens.add_pending();
  const std::vector<uint64_t> all = gens.drain();
  CHECK(all.size() == 2 && all[0] == a && all[1] == b && gens.size() == 0);
}

static void test_generation_numbers_can_start_after_a_base()
{
  PresentGenerations a(PresentGenerations::Params(), 0);
  PresentGenerations b(PresentGenerations::Params(), uint64_t(1) << 32);
  CHECK(a.add_pending() == 1);
  CHECK(b.add_pending() == (uint64_t(1) << 32) + 1);
  CHECK(b.published() == 0);  // 0 always means "none"
}

static void test_ring_with_a_blit_completion_thread()
{
  /* The owner's mutex is replaced by a plain lock here: the classes themselves do not lock. */
  PresentRing ring(3);
  std::vector<int> pending_done;
  std::atomic<bool> stop{false};
  std::mutex mutex;
  std::atomic<int> written{0}, blitted{0};
  std::thread gpu([&] {
    while (!stop.load()) {
      int s = -1;
      {
        const std::lock_guard<std::mutex> lock(mutex);
        if (!pending_done.empty()) {
          s = pending_done.back();
          pending_done.pop_back();
          ring.blit_done(s);
        }
      }
      std::this_thread::yield();
    }
  });
  std::thread host([&] {
    while (!stop.load()) {
      const std::lock_guard<std::mutex> lock(mutex);
      const int s = ring.take_for_blit();
      if (s >= 0) {
        pending_done.push_back(s);
        ++blitted;
      }
    }
  });
  for (int i = 0; i < 20000; ++i) {
    int s = -1;
    while (s < 0) {
      const std::lock_guard<std::mutex> lock(mutex);
      s = ring.acquire_for_write();
      /* The slot a blit may read is never handed out. */
      for (const int p : pending_done) {
        CHECK(p != s);
      }
    }
    {
      const std::lock_guard<std::mutex> lock(mutex);
      ring.finish_write(s, true);
    }
    ++written;
  }
  stop = true;
  gpu.join();
  host.join();
  CHECK(written == 20000 && blitted > 0);
}

int main()
{
  test_ring_basic_cycle();
  test_never_writes_an_in_flight_slot();
  test_ready_slot_is_superseded_latest_wins();
  test_failed_write_frees_the_slot();
  test_blit_done_ignores_a_slot_not_in_flight();
  test_in_flight_slot_survives_new_frames();
  test_generations_publish_and_retire();
  test_retired_texture_waits_for_gpu_writes();
  test_fetched_successor_is_not_enough_before_the_grace();
  test_grace_alone_is_not_enough();
  test_failed_blit_never_publishes_a_pending_texture();
  test_failed_blit_keeps_a_published_texture();
  test_host_never_asks_again_grace_and_newer_generations();
  test_abandoned_pending_texture_is_released_after_its_blit();
  test_drain_returns_everything();
  test_generation_numbers_can_start_after_a_base();
  test_ring_with_a_blit_completion_thread();
  if (failures) {
    std::printf("%d failure(s)\n", failures);
    return 1;
  }
  std::printf("test_present_ring: all passed\n");
  return 0;
}
