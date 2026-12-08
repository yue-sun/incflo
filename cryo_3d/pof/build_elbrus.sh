#!/usr/bin/env bash
#
# Build the executables for the PoF results runs on elbrus. This replaces the executables built
# on 2026-10-20; without the new inputs the new code gives the same results (bit-identical in
# the regression runs), so earlier runs can still be continued with them.
#
#   ./build_elbrus.sh            # both (elbrus has no GPU: no CUDA build)
#   ./build_elbrus.sh cup        # only the cup (EB) build
#
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
INCFLO="$(cd "${SCRIPT_DIR}/../.." && pwd)"
JOBS="${JOBS:-32}"
what="${1:-all}"
echo "incflo at $(git -C "${INCFLO}" log -1 --format='%h %s')"

if [[ "${what}" == all || "${what}" == cup ]]; then
    # every PoF cup run: incflo3d.gnu.TPROF.MPI.OMP.EB.ex
    ( cd "${INCFLO}/cryo_3d" && make -j"${JOBS}" USE_MPI=TRUE USE_OMP=TRUE USE_CUDA=FALSE TINY_PROFILE=TRUE )
fi
if [[ "${what}" == all || "${what}" == box ]]; then
    # the face-k check (check_face_k.sh): incflo3d.gnu.MPI.ex
    ( cd "${INCFLO}/cryo_no_eb_3d" && make -j"${JOBS}" GPU=FALSE )
fi
