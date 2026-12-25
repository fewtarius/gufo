// The Laguna dialect names the function directly after the opener and spells
// each argument as a key/value pair. The dialect reaches the parser through
// the runtime registry, so the suite registers it the way the model extension
// does and drives the same scanner the model ships. The extension is
// Linux-only, so a Windows build drops the case.
#ifdef GUFO_LAGUNA_DIALECT
namespace gufo::models::laguna {
void RegisterToolDialect();
}

#include "tests/support/chat_decode_support.hpp"
#include "tests/support/doctest.hpp"
#include "tests/support/openai_chat_test_support.hpp"

namespace {

const gufo::test::Setup kLagunaDialect([] {
  gufo::models::laguna::RegisterToolDialect();
});

TEST_CASE("TestLagunaToolCallsAreStructured") {
  const auto call =
      "<tool_call>read<arg_key>path</arg_key>"
      "<arg_value>/etc/hostname</arg_value></tool_call>";
  for (const bool stream : {false, true}) {
    FakeBackend backend;
    backend.tool_dialect = "laguna";
    backend.pieces = {call};
    auto body = gufo::json::parse(R"({
        "model":"test-model",
        "messages":[{"role":"user","content":"read the hostname"}],
        "tools":[{
          "type":"function",
          "function":{
            "name":"read",
            "description":"Read a file",
            "parameters":{
              "type":"object",
              "properties":{"path":{"type":"string"}},
              "required":["path"]
            }
          }
        }]
      })");
    body["stream"] = stream;
    const auto response =
        gufo::test::HandleOpenAiChat(Request(body.dump()), backend);
    Expect(response.status == 200, "Laguna tool request is accepted");
    std::string content;
    std::vector<std::string> arguments;
    const auto collect = [&](const gufo::json::Value& event) {
      for (const auto& choice : event.find("choices")->items()) {
        const auto* message = choice.find(stream ? "delta" : "message");
        content += message->member_str("content");
        if (const auto* found = message->find("tool_calls"))
          for (const auto& item : found->items())
            arguments.push_back(item.find("function")->member_str("arguments"));
      }
    };
    if (stream) {
      response.streaming_body([&](std::string_view chunk) {
        const auto payload = chunk.substr(chunk.find("data: ") + 6);
        if (!payload.starts_with("[DONE]"))
          collect(gufo::json::parse(payload));
        return true;
      });
    } else {
      collect(gufo::json::parse(response.body));
    }
    Expect(arguments == std::vector<std::string>{R"({"path":"/etc/hostname"})"},
           "the Laguna call is translated to an OpenAI tool call");
    Expect(content.find("arg_value") == std::string::npos,
           "the Laguna markup is not visible content");
  }
}

}  // namespace
#endif
