#!/usr/bin/env bash
# Builds DRAMsim3 (pinned commit) and the simulator into simulator/build. Linux only; needs git, cmake and g++.
set -euo pipefail
cd "$(dirname "$0")"
COMMIT=29817593b3389f1337235d63cac515024ab8fd6e
mkdir -p build
if [ ! -d build/DRAMsim3 ]; then
  git clone https://github.com/umd-memsys/DRAMsim3 build/DRAMsim3
  git -C build/DRAMsim3 checkout -q "$COMMIT"
fi
cmake -S build/DRAMsim3 -B build/dramsim3-build -DCMAKE_BUILD_TYPE=Release -DCMAKE_POLICY_VERSION_MINIMUM=3.5
cmake --build build/dramsim3-build --target dramsim3 -j"$(nproc)"
LIB=$(dirname "$(find "$PWD/build" -name 'libdramsim3.so' | head -1)")
g++ -O3 -std=c++17 -Ibuild/DRAMsim3/src -o build/sim sim.cpp -L"$LIB" -ldramsim3 -Wl,-rpath,"$LIB"
g++ -O3 -std=c++17 -o build/exhaustive exhaustive.cpp
echo "Built $PWD/build/sim"
