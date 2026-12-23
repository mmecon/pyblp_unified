#!/bin/bash
set -eu
cd "$(dirname "$0")"
flags=(-O3 -std=c++17 -arch arm64 -mcpu=native -DACCELERATE_NEW_LAPACK -ffp-contract=fast -dynamiclib -framework Accelerate)
panel=(-fassociative-math -fno-signed-zeros -fno-trapping-math)
if [[ ! -e tileC/panel.dylib ]]; then
 /usr/bin/clang++ "${flags[@]}" "${panel[@]}" tileC/panel.cpp -o tileC/panel.dylib
fi
if [[ ! -e light3/panel.dylib ]]; then
 /usr/bin/clang++ "${flags[@]}" "${panel[@]}" '-DPERTURB_PANEL="panel.cpp"' light3/directions.cpp -o light3/panel.dylib
fi
if [[ ! -e rev1/paired.dylib ]]; then
 /usr/bin/clang++ "${flags[@]}" -I ../petrin/engine/optimized/paired7 rev1/reverse.cpp -o rev1/paired.dylib
fi
