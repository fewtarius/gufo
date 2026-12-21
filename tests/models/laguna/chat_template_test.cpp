// Renders conversations through the Laguna chat template and compares them
// byte for byte with the output of the artifact's Jinja template
// (fixtures/chat_cases.json, produced with jinja2 and llama.cpp's tojson
// spelling).
#include "src/models/laguna/chat_template.hpp"

#include <cstdio>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

#include "src/formats/json/cpp/json.hpp"

namespace {

namespace laguna = gufo::models::laguna;
namespace json = gufo::json;

laguna::ChatMessage ToMessage(const json::Value& value) {
  laguna::ChatMessage message;
  message.role = value.member_str("role");
  message.content = value.member_str("content");
  message.reasoning_content = value.member_str("reasoning_content");
  if (const auto* calls = value.find("tool_calls")) {
    for (const auto& call : calls->items()) {
      laguna::ChatToolCall native;
      const auto& function = *call.find("function");
      native.name = function.member_str("name");
      for (const auto& [key, argument] :
           function.find("arguments")->members()) {
        native.arguments.push_back(
            {key, argument.is_string() ? argument.str() : argument.tojson(),
             argument.is_string()});
      }
      message.tool_calls.push_back(std::move(native));
    }
  }
  return message;
}

laguna::ChatTool ToTool(const json::Value& value) {
  laguna::ChatTool tool;
  const auto& function = *value.find("function");
  tool.name = function.member_str("name");
  tool.description = function.member_str("description");
  tool.parameters_json = function.find("parameters")->dump();
  return tool;
}

}  // namespace

int main() {
  std::ifstream in(GUFO_LAGUNA_CHAT_CASES);
  std::stringstream buffer;
  buffer << in.rdbuf();
  const auto cases = json::parse(buffer.str());
  int failures = 0;
  for (const auto& entry : cases.items()) {
    std::vector<laguna::ChatMessage> messages;
    for (const auto& message : entry.find("messages")->items())
      messages.push_back(ToMessage(message));
    std::vector<laguna::ChatTool> tools;
    if (const auto* list = entry.find("tools");
        list != nullptr && list->is_array()) {
      for (const auto& tool : list->items())
        tools.push_back(ToTool(tool));
    }
    laguna::ChatTemplateOptions options;
    // A case that omits a control keeps the artifact template's default.
    if (const auto* thinking = entry.find("thinking"))
      options.enable_thinking = thinking->as_bool();
    if (const auto* preserve = entry.find("preserve_thinking"))
      options.preserve_thinking = preserve->as_bool();
    options.tools = tools;
    const auto actual = laguna::RenderPrompt(messages, options);
    const auto expected = entry.member_str("expected");
    const bool ok = actual == expected;
    std::printf("%-28s %s\n", entry.member_str("name").c_str(),
                ok ? "OK" : "FAIL");
    if (!ok) {
      ++failures;
      std::printf("  expected: %s\n  actual:   %s\n",
                  json::Value(expected).dump().c_str(),
                  json::Value(actual).dump().c_str());
    }
  }

  // A tool the client sent without a description renders without one. The
  // artifact's template writes `tool | tojson`, so an invented
  // `"description": ""` is a function the model reads as uncallable and never
  // calls. Both the request's own tool JSON and the rebuilt fallback are
  // checked, because the prompt path uses whichever one the host filled in.
  {
    const std::string parameters =
        R"({"type":"object","properties":{"value":{"type":"string"}},)"
        R"("required":["value"],"additionalProperties":false})";
    laguna::ChatMessage message;
    message.role = "user";
    message.content = "Call record_0.";
    for (const bool defined : {true, false}) {
      laguna::ChatTool tool;
      tool.name = "record_0";
      tool.parameters_json = parameters;
      if (defined) {
        tool.definition_json =
            R"({"type":"function","function":{"name":"record_0",)"
            R"("parameters":)" +
            parameters + "}}";
      }
      laguna::ChatTemplateOptions options;
      options.tools.push_back(tool);
      const auto actual = laguna::RenderPrompt({message}, options);
      const bool named =
          actual.find("\"name\": \"record_0\"") != std::string::npos;
      const bool invented =
          actual.find("\"description\": \"\"") != std::string::npos;
      const bool ok = named && !invented;
      std::printf("%-28s %s\n",
                  defined ? "tool: request JSON" : "tool: rebuilt fallback",
                  ok ? "OK" : "FAIL");
      if (!ok) {
        ++failures;
        std::printf("  actual: %s\n", json::Value(actual).dump().c_str());
      }
    }
  }

  // A request's reasoning controls resolve against the template's defaults:
  // nothing set is thinking on, and an effort level with no wire slot cannot
  // select anything but thinking on. The runner keys its output state off the
  // same resolution.
  {
    const auto defaults = laguna::ResolveChatOptions({});
    gufo::ReasoningOptions off;
    off.enabled = false;
    off.preserve_thinking = true;
    const auto off_options = laguna::ResolveChatOptions(off);
    gufo::ReasoningOptions effort;
    effort.enabled = true;
    effort.effort = gufo::ReasoningEffort::kLow;
    const auto effort_options = laguna::ResolveChatOptions(effort);
    const bool ok =
        defaults.enable_thinking && !defaults.preserve_thinking &&
        !off_options.enable_thinking && off_options.preserve_thinking &&
        effort_options.enable_thinking && !effort_options.preserve_thinking;
    std::printf("%-28s %s\n", "resolve: defaults", ok ? "OK" : "FAIL");
    if (!ok)
      ++failures;
  }
  return failures == 0 ? 0 : 1;
}
