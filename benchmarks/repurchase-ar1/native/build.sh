#!/bin/bash
set -eu
cd "$(dirname "$0")"
test "$(uname -s)" = Darwin && test "$(uname -m)" = arm64 || { echo "This example requires macOS arm64 with Accelerate and Dispatch.";exit 1; }
/usr/bin/clang++ -O3 -std=c++17 -arch arm64 -mcpu=native -ffp-contract=fast -fassociative-math -fno-signed-zeros -fno-trapping-math -Wall -Wextra -dynamiclib panel.cpp -o "${1:-panel.dylib}" -framework Accelerate
