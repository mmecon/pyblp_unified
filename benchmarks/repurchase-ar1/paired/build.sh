#!/bin/bash
# Build the two panel implementations with the same compiler settings.
set -euC
cd "$(dirname "$0")"
[[ $(uname -sm) == 'Darwin arm64' ]] || { echo "Apple Silicon macOS required";exit 2; }
compile() {
    local dir=$1 out=$2 fp=$3
    shift 3
    local flags=(-O3 -std=c++17 -arch arm64 -mcpu=native -Wall -Wextra -DACCELERATE_NEW_LAPACK)
    case "$fp" in
      panel) flags+=(-ffp-contract=fast -fassociative-math -fno-signed-zeros -fno-trapping-math);;
      fast) flags+=(-ffp-contract=fast);;
      separate) flags+=(-ffp-contract=off);;
      default) ;;
      *) exit 2;;
    esac
    if [[ "$out" == *.dylib ]];then flags+=(-dynamiclib);fi
    if [[ ! -e "$dir/$out" ]];then
        (cd "$dir" && /usr/bin/clang++ "${flags[@]}" "$@" -o "$out" -framework Accelerate)
    else echo "Existing build retained: $dir/$out";fi
}
e=petrin/engine
compile petrin panel13.dylib panel panel13.cpp
compile "$e/compact" sense.dylib fast adjoint.cpp
compile "$e/compact" math.dylib fast schur.cpp
compile "$e/directions" low.dylib fast low.cpp reconstruct.cpp
compile "$e/directions" lu.dylib default lu.cpp
compile "$e/optimized" project.dylib fast project.cpp
compile "$e/optimized" concurrent.dylib fast concurrent.cpp
compile "$e/optimized" changes.dylib separate changes.cpp
compile "$e/optimized/paired7" paired.dylib fast reverse.cpp
compile "$e/paired/reuse4" panel.dylib panel panel.cpp
compile "$e/paired" check_system panel check_system.cpp
"$e/paired/check_system"
compile german panel.dylib panel previous/panel.cpp
compile german/paired panel.dylib panel panel.cpp
