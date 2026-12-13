// Link against the same FlashGPU-Sim runtime as the replay.
#include "local_interconnect.h"

#include <cassert>
#include <cstdlib>
#include <string>

#ifdef NDEBUG
#error These tests require assertions
#endif

// The VOQ statistics path inspects non-null payloads as mem_fetch objects
// even without a trace. Use empty payloads and observe the grant counters.
static void replies(const inct_config &config, bool corrected) {
  xbar_router router(REPLY_NET, REPLY_NET, 170, 128, config);
  for (unsigned i = 0; i < 4; ++i) {
    router.Push(170, 0, nullptr, 40);
    router.Push(171, 0, nullptr, 40);
  }
  // FIFO advances from global ID 170 to local offset 43, then wraps to
  // 170 before considering 171. A relative pointer alternates the inputs.
  std::cout << "reply inputs";
  for (unsigned tick = 0; tick < 8; ++tick) {
    const auto before = router.input_grants[170];
    router.Advance();
    assert(router.output_grants[0] == tick + 1);
    const unsigned winner = router.input_grants[170] > before ? 170 : 171;
    assert(winner == 170 + (corrected ? tick % 2 : tick / 4));
    std::cout << ' ' << winner;
    router.Pop(0);
  }
  assert(!router.Busy());
  std::cout << '\n';
}

static void requests(inct_config config, const std::string &network,
                     bool multi, bool descending) {
  config.multi_grant_request = multi;
  xbar_router router(REQ_NET, REQ_NET, 170, 128, config);
  router.Push(0, descending ? 171 : 170, nullptr, 8);
  router.Push(0, descending ? 170 : 171, nullptr, 8);
  router.Advance();
  // The traversal visits 170 before 171. A FIFO can expose 171 in time
  // for a second grant, but cannot go back to 170 in the same pass.
  const bool first_low = network == "request-voq" || !descending;
  const bool both = multi && network != "single" && first_low;
  assert(router.output_grants[170] == first_low);
  assert(router.output_grants[171] == (!first_low || both));
  if (!both) router.Advance();
  assert(router.input_grants[0] == 2);
  assert(router.output_grants[170] == 1 && router.output_grants[171] == 1);
  router.Pop(170);
  router.Pop(171);
  assert(!router.Busy());
  std::cout << "request config_multi=" << multi << " descending=" << descending
            << " ticks=" << router.cycles << '\n';
}

int main() {
  unsetenv("FLASHGPU_REQ_NOC_TRACE_CSV");
  unsetenv("ANDANTE_METRICS");
  const char *mode = std::getenv("ANDANTE_NETWORK");
  const std::string network = mode ? mode : "publication";
  assert(!mode || network == "request-voq" || network == "reply-rr" ||
         network == "single");
  const inct_config config{512, 512, 2, iSLIP, 0, 1, 0, 1, 1};
  replies(config, network == "reply-rr");
  for (bool multi : {false, true})
    for (bool descending : {false, true})
      requests(config, network, multi, descending);
  std::cout << "PASS " << network << '\n';
}
