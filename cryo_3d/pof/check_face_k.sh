#!/usr/bin/env bash
#
# Face-averaged conductivity: the box build averages k to the faces harmonically, the EB build
# arithmetically (EB_interp_CellCentroid_to_FaceCentroid). The same box run (pof_check_facek:
# set 3 gold at 1 m/s, 0-2 ms, half domain without the cup) with both executables; compare the layer's
# mean temperature (cell_type 0 in temperature_stats_pof_check_facek.dat) between the two run dirs.
#
#   NRANKS=32 ./check_face_k.sh
#
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CUP_DIR="$(dirname "${SCRIPT_DIR}")"
BOX_EXE="${BOX_EXE:-${CUP_DIR}/../cryo_no_eb_3d/incflo3d.gnu.MPI.ex}"
EB_EXE="${EB_EXE:-${CUP_DIR}/incflo3d.gnu.TPROF.MPI.OMP.EB.ex}"
export NRANKS="${NRANKS:-32}"
EXECUTABLE="${BOX_EXE}" "${SCRIPT_DIR}/run_pof.sh" check_facek
EXECUTABLE="${EB_EXE}"  "${SCRIPT_DIR}/run_pof.sh" check_facek
echo "compare: awk '\$3 == 0' <run dir>/temperature_stats_pof_check_facek.dat in the two newest pof/runs/pof_check_facek_cpu_* dirs"
