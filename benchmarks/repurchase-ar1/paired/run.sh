#!/bin/bash
set -euC
cd "$(dirname "$0")"
tag=$1
mode=$2
[[ "$tag" =~ ^[[:alnum:]_]+$ && ! -e "petrin/engine/$tag" && ! -e "petrin/engine/${tag}_final" ]] || { echo 'Choose a new tag.';exit 1; }
export PYTHONPATH="${PYBLP_ROOT:-$PWD/../../..}" PYTHONDONTWRITEBYTECODE=1
export MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=6 OPENBLAS_NUM_THREADS=6
export KMP_BLOCKTIME=0 OMP_WAIT_POLICY=PASSIVE PETRIN_LU_THREADS=5 PETRIN_GEMM_THREADS=5
unset PYTHONOPTIMIZE PAIRED
"${PYTHON:-python3}" -B -u petrin/fit.py "$tag" "$mode"
