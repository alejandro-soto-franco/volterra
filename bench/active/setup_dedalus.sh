#!/usr/bin/env bash
# Builds the Python environment of the active nematic comparison: numpy for
# the driver and Dedalus 3.0.4 built from source against the system FFTW and
# Open MPI. Idempotent: an environment that already imports dedalus is kept.
#
#     setup_dedalus.sh VENV_DIR
#
# Environment: MPI_PATH (default /usr/lib64/openmpi), FFTW_PATH (default /usr),
# FFTW_INCLUDE_PATH and FFTW_LIBRARY_PATH (defaults: the Open MPI FFTW
# locations on Fedora). Takes about two minutes on first use.
set -eu
venv="$1"
if [ -x "$venv/bin/python" ] && "$venv/bin/python" -I -c "import dedalus.public" 2>/dev/null; then
  echo "dedalus already present in $venv"; exit 0
fi
export MPI_PATH="${MPI_PATH:-/usr/lib64/openmpi}"
export FFTW_PATH="${FFTW_PATH:-/usr}"
export FFTW_INCLUDE_PATH="${FFTW_INCLUDE_PATH:-/usr/include/openmpi-x86_64}"
export FFTW_LIBRARY_PATH="${FFTW_LIBRARY_PATH:-$MPI_PATH/lib}"
export PATH="$MPI_PATH/bin:$PATH" CC="${CC:-mpicc}"
[ -x "$venv/bin/python" ] || uv venv --python 3.12 "$venv"
uv pip install --python "$venv/bin/python" cython numpy setuptools wheel mpi4py
uv pip install --python "$venv/bin/python" --no-build-isolation "dedalus==3.0.4"
"$venv/bin/python" -I -c "import dedalus; print('dedalus', dedalus.__version__)"
