#include <gufo/ext/generated/nemochonk_constants.hpp>
#include <gufo/ext/registry.hpp>
#include <gufo/ext/text.hpp>

#include "engine.hpp"
#include "runner.hpp"
#include "text.hpp"

void nemochonk_provider_register(gufo::ext::Registry& registry) {
  namespace n = gufo::models::nemochonk;
  registry.AddProvider(
      gufo::ext::generated::extension_nemochonk::kProvider_nemochonk);
  gufo::ext::RegisterToolDialect(n::MakeToolDialect());
  registry.AddTextProvider(
      {.id = "nemochonk",
       .probe = &n::Probe,
       .probe_gguf = &n::ProbeGguf,
       .create = &n::CreateRunner,
       // MXFP4 experts (ggml type 39) are unsized to core; the extension
       // reads them from the tensor's own bytes.
       .accepts_unsized_tensors = true,
       .speculative_defaults = {{.backend = "mtp",
                                 .max_draft_tokens = n::kServeDrafts,
                                 .min_draft_tokens = 1}}});
}
