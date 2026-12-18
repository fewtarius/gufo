#!/usr/bin/env bash
# Builds tests/oracle without gufo's build system, for quick engine work. Usage: build_oracle.sh OUT
# Expects this folder next to a gufo checkout (../gufo) and its build tree (../build); ROCM_PATH defaults to /opt/rocm.
set -e; cd "$(dirname "$0")/.."; [ -f ../env.sh ] && . ../env.sh; R=${ROCM_PATH:-/opt/rocm}; mkdir -p "$(dirname "$1")"; C="$R/lib/llvm/bin/clang++ -O3 -march=native -std=c++23 -I../gufo/include -I../gufo --rocm-path=$R"
$C -x hip --offload-arch=gfx1151 -Wall -Wno-unused-function -c src/engine.hip -o "$1.engine.o" & a=$!
$C -Wall -c tests/oracle.cpp -o "$1.oracle.o" & b=$!; wait $a; wait $b
$C --hip-link "$1.engine.o" "$1.oracle.o" ../build/libgufo_safetensors.a ../build/libgufo_json.a ../build/src/platform/ffi/rust_bundle/cargo/release/libgufo_rust.a -L$R/lib -lamdhip64 -Wl,-rpath,$R/lib -lpthread -o "$1"
