# Laguna chat template and tool-call dialect checks. The golden cases come
# from the artifact's own Jinja template, so they need no model artifact.
# The extension is Linux-only, so a Windows build has no targets to test.
if(TARGET gufo_laguna)
  add_executable(laguna_chat_template_test chat_template_test.cpp)
  target_link_libraries(laguna_chat_template_test PRIVATE gufo_laguna)
  target_compile_definitions(laguna_chat_template_test PRIVATE
    GUFO_LAGUNA_CHAT_CASES="${CMAKE_CURRENT_SOURCE_DIR}/fixtures/chat_cases.json")
  add_test(NAME laguna.chat_template COMMAND laguna_chat_template_test)
  set_tests_properties(laguna.chat_template PROPERTIES LABELS "cpu;laguna;tokenization")

  add_executable(laguna_tool_calls_test
    tool_calls_test.cpp
    ${PROJECT_SOURCE_DIR}/src/models/laguna/tool_calls.cpp)
  target_link_libraries(laguna_tool_calls_test PRIVATE gufo_laguna)
  add_test(NAME laguna.tool_calls COMMAND laguna_tool_calls_test)
  set_tests_properties(laguna.tool_calls PROPERTIES LABELS "cpu;laguna;tokenization")

  # The device-settle predicate decides whether a retry is worth the wait. It
  # is pure, so a CPU test pins the behaviour that took a device investigation
  # to establish: sleeping only helps while the pool is still growing.
  add_executable(laguna_settle_test settle_test.cpp)
  target_include_directories(laguna_settle_test PRIVATE ${PROJECT_SOURCE_DIR})
  add_test(NAME laguna.settle COMMAND laguna_settle_test)
  set_tests_properties(laguna.settle PROPERTIES LABELS "cpu;laguna")

  # The pooled-key snapshot layout is arithmetic, so it is checkable without a
  # device. A doubled head stride used to put the deeper segments past the
  # payload's region, which only showed up once a checkpoint was deep enough
  # for the overrun to leave the reserved bytes.
  add_executable(laguna_pooled_layout_test pooled_layout_test.cpp)
  target_include_directories(laguna_pooled_layout_test
    PRIVATE ${PROJECT_SOURCE_DIR})
  add_test(NAME laguna.pooled_layout COMMAND laguna_pooled_layout_test)
  set_tests_properties(laguna.pooled_layout PROPERTIES LABELS "cpu;laguna")

  # The DFlash2 acceptance gate is arithmetic too. Its window has to be wide
  # enough that a drafter running at the documented acceptance is not suspended
  # by sampling noise, and a suspension has to be probeable: a suspended
  # drafter makes no proposals, so a latch can never observe a recovery.
  add_executable(laguna_dflash_gate_test dflash_gate_test.cpp)
  target_include_directories(laguna_dflash_gate_test
    PRIVATE ${PROJECT_SOURCE_DIR})
  add_test(NAME laguna.dflash_gate COMMAND laguna_dflash_gate_test)
  set_tests_properties(laguna.dflash_gate PROPERTIES LABELS "cpu;laguna")
endif()

if(ENGINE_ENABLE_HIP AND TARGET gufo_laguna_hip)
  # The device q8_0 KV path has to agree with the host codec byte for byte.
  # The extension's HIP tier already carries the device kernels, so the test
  # links it rather than compiling them again.
  add_executable(laguna_kv_q8_test kv_q8_test.cpp)
  target_compile_definitions(laguna_kv_q8_test PRIVATE ENGINE_ENABLE_HIP=1)
  target_link_libraries(laguna_kv_q8_test PRIVATE
    gufo_laguna_hip hip::host)
  add_test(NAME laguna.kv_q8 COMMAND laguna_kv_q8_test)
  set_tests_properties(laguna.kv_q8 PROPERTIES LABELS "hip;laguna;kv;quant")
endif()
