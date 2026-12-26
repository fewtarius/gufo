#include <gufo/ext/generated/laguna_constants.hpp>
#include <gufo/ext/registry.hpp>
#include <gufo/ext/text.hpp>

#include "src/models/laguna/drivers.hpp"
#include "src/models/laguna/probe.hpp"
#include "src/models/laguna/runner.hpp"

namespace gufo::models::laguna {}  // namespace gufo::models::laguna

void laguna_provider_register(gufo::ext::Registry& registry) {
  registry.AddProvider(
      gufo::ext::generated::extension_laguna::kProvider_laguna);
#if defined(ENGINE_ENABLE_HIP)
  registry.AddTextProvider({
      .id = "laguna",
      .probe = &gufo::models::laguna::ProbeLaguna,
      .probe_gguf = &gufo::models::laguna::ProbeLagunaGguf,
      .create = &gufo::models::laguna::CreateLagunaTextRunner,
      .bench_driver = &gufo::models::laguna::RunLagunaBenchmark,
      .prompt_driver = &gufo::models::laguna::RunLagunaPrompt,
      .chat_driver = &gufo::models::laguna::RunLagunaChat,
      // Laguna proposed far too long a block once --draft-tokens stopped
      // being honoured: the shared default is 7, which laguna-port-state.md
      // measures as its worst setting. Same 60-token output, same 29 accepted
      // drafts, different denominator: -d 2 17.8 tok/s, -d 3 21.3, -d 4 19.9,
      // -d 5 18.5, -d 7 13.7. Three was confirmed twice (n=60 at 21.3 and
      // n=100 at 20.8, 49/156 accepted). Declaring it here is the supported
      // route: f4bc1adb made --draft-tokens a no-op at every call site, so
      // this is the only thing that still sets the length. Laguna's runner
      // reads max_draft_tokens directly and ignores draft_policy.
      .speculative_defaults = {{.backend = "dflash2",
                                .max_draft_tokens = 3,
                                .min_draft_tokens = 1,
                                .draft_policy = "",
                                .draft_policies = {}}},
  });
#endif
}
