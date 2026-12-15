#!/bin/bash
# Run one pipeline step in a Condor job: condor/python.sh pipeline/<step>.py <arguments>.
# Set ACOUSTICS_ENV to the conda environment and ACOUSTICS_REPO to this repository.
# The GPU is hidden in every job except the training (condor/train.sub sets ACOUSTICS_GPU=1).
source "${ACOUSTICS_CONDA:-$HOME/miniforge}/bin/activate" "${ACOUSTICS_ENV:?set ACOUSTICS_ENV}"
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-4} MKL_NUM_THREADS=${OMP_NUM_THREADS:-4}
if [ "${ACOUSTICS_GPU:-0}" = 1 ]; then
  # CUDA libraries of the container on the Stoomboot GPU nodes
  if [ -d /.singularity.d/libs ]; then
    export LD_LIBRARY_PATH="/.singularity.d/libs${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
  fi
else
  export CUDA_VISIBLE_DEVICES=
fi
cd "${ACOUSTICS_REPO:?set ACOUSTICS_REPO}"
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
exec python -u "$@"
