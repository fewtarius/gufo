# NemoChonk Nano (Mistral 5 Nano Preview) model extension.
#
# The host half carries the tokenizer, the chat format and the tool dialect.
# The HIP half carries the GPU engine, its kernels and the text runner.

gufo_extension_target(
  NAME gufo_nemochonk
  SOURCES
    extension.cpp
    text.cpp
    weights.cpp
    third_party/inkling2/json.cpp
    third_party/inkling2/pretokenizer.cpp
    third_party/inkling2/unicode.cpp
    third_party/inkling2/unicode_tables.cpp
  LINK_LIBRARIES
    gufo_ext_runtime
    gufo_core
)

if(TARGET gufo_nemochonk)
  target_include_directories(gufo_nemochonk PUBLIC
    ${PROJECT_SOURCE_DIR}
    ${GUFO_EXTENSION_BUILD_ROOT}
  )
endif()

gufo_extension_target(
  NAME gufo_nemochonk_text
  SOURCES
    provider.cpp
    runner.cpp
  LINK_LIBRARIES
    gufo_nemochonk
    gufo_ext_runtime
    gufo_core
    gufo_ext_cache
    gufo_ext_hip
    hip::host
)

if(TARGET gufo_nemochonk_text)
  gufo_extension_hip_sources(gufo_nemochonk_text
    SOURCES
      engine.hip
  )
  target_include_directories(gufo_nemochonk_text PUBLIC
    ${PROJECT_SOURCE_DIR}
    ${GUFO_EXTENSION_BUILD_ROOT}
  )
endif()

install(FILES "${GUFO_EXTENSION_BUILD_ROOT}/LICENSE"
  DESTINATION share/licenses/gufo/third-party
  RENAME nemochonk-LICENSE)
install(FILES "${GUFO_EXTENSION_BUILD_ROOT}/third_party/inkling2/LICENSE"
  DESTINATION share/licenses/gufo/third-party
  RENAME nemochonk-inkling2-LICENSE)
install(FILES "${GUFO_EXTENSION_BUILD_ROOT}/third_party/mimo_v26/LICENSE"
  DESTINATION share/licenses/gufo/third-party
  RENAME nemochonk-mimo_v26-LICENSE)

gufo_extension_target(
  NAME nemochonk_options_test
  SOURCES
    tests/options_test.cpp
  LINK_LIBRARIES
    gufo_nemochonk
)

gufo_extension_target(
  NAME nemochonk_text_test
  SOURCES
    tests/text_test.cpp
  LINK_LIBRARIES
    gufo_nemochonk
)

gufo_extension_target(
  NAME nemochonk_weights_test
  SOURCES
    tests/weights_test.cpp
  LINK_LIBRARIES
    gufo_nemochonk
    gufo_core
)

gufo_extension_target(
  NAME nemochonk_oracle
  SOURCES
    tests/oracle.cpp
  LINK_LIBRARIES
    gufo_nemochonk_text
)

if(TARGET nemochonk_options_test)
  add_test(NAME nemochonk.options COMMAND nemochonk_options_test)
  set_tests_properties(nemochonk.options PROPERTIES LABELS nemochonk)
endif()
