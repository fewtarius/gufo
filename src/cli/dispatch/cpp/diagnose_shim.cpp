#include <cstdint>
#include <iostream>
#include <string>
#include <string_view>

#include "gufo/cli.h"
#include "src/cli/cli_host.hpp"
#include "src/cli/command_failure.hpp"
#include "src/cli/diagnose/diagnose.h"

namespace {

GufoCliBytes Bytes(std::string_view text) {
  return {reinterpret_cast<const std::uint8_t*>(text.data()), text.size()};
}

// A diagnose failure that reached the shim: print it as the command does and
// report the failure, so the Rust command exits 1.
void DiagnoseFailed(void* context, GufoCliDiagnoseCollectResultFn result,
                    std::string_view message) noexcept {
  gufo::cli::FlushOutput();
  std::cerr << "Error: " << message << '\n';
  result(context, {}, 1);
}

}  // namespace

void DiagnoseCollect(void* context, const GufoCliDiagnoseRequest* request,
                     GufoCliDiagnoseCollectResultFn result) noexcept try {
  if (request == nullptr || result == nullptr)
    return;

  gufo::cli::DiagnoseOptions options{
      .json = request->json,
      .validate_artifact = gufo::cli::Native(request->validate_artifact),
      .benchmark = gufo::cli::Native(request->benchmark),
      .backends = gufo::cli::Native(request->backends),
      .warmup = request->warmup,
      .repetitions = request->repetitions,
      .duration_ms = request->duration_ms,
      .working_set_mib = gufo::cli::Native(request->working_set_mib),
  };
  std::string content;
  const int status = gufo::cli::RunDiagnose(options, &content);
  gufo::cli::FlushOutput();
  // The result callback copies content before this string is destroyed.
  result(context, Bytes(content), status);
} catch (const std::exception& error) {
  DiagnoseFailed(context, result, gufo::cli::FailureMessage(error));
} catch (...) {
  DiagnoseFailed(context, result, gufo::cli::kUnknownFailure);
}

void DiagnoseMachine(GufoCliBytes section, bool json, void* context,
                     GufoCliMachineResultFn result) noexcept {
  gufo::cli::CollectMachine(gufo::diagnostics::LinuxSysfs(),
                            gufo::cli::View(section), json, context, result);
  gufo::cli::FlushOutput();
}
