#!/bin/bash
set -eu
cd "$(dirname "$0")"
export PKG="$(cd .. && pwd)"
e=$PKG/petrin/engine
export PYTHONPATH="$PKG/../../..:$PKG/petrin:$e:$e/optimized:$e/paired"
export MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=6 OPENBLAS_NUM_THREADS=6
export KMP_BLOCKTIME=0 OMP_WAIT_POLICY=PASSIVE PETRIN_LU_THREADS=5 PETRIN_GEMM_THREADS=5
unset PYTHONOPTIMIZE PAIRED
case "$1" in
  test) exec "${PYTHON:-python3}" -B test_optimizer.py -v;;
  audit) shift; exec "${PYTHON:-python3}" -B audit.py "$@";;
  *) exec "${PYTHON:-python3}" -B -u driver.py "$@";;
esac
