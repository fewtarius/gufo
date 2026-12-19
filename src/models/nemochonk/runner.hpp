#pragma once
#include <gufo/ext/text.hpp>
#include <memory>
#include <string>
#include <string_view>

namespace gufo::models::nemochonk {

// The hooks of ext::TextProvider.
bool Probe(std::string_view model_root);  // a directory with Mistral's
                                          // consolidated safetensors
/// A llama.cpp GGUF of the model, from its general.architecture.
bool ProbeGguf(const core::GgufReader& reader);
std::shared_ptr<ext::TextModelRunner> CreateRunner(
    const ext::TextRunnerOptions& options, std::string* error);

}  // namespace gufo::models::nemochonk
