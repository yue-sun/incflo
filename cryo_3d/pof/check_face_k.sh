#!/usr/bin/env bash
#
# Face-averaged conductivity (incflo.scalar_face_average): the same box run (pof_check_facek: set 3
# gold at 1 m/s, 0-2 ms, half domain without the cup) with the arithmetic and the harmonic mean;
# compare the layer's mean temperature (cell_type 0 in temperature_stats_pof_check_facek.dat).
# The box build (harmonic) with incflo.use_ppm=0 matches the EB build's harmonic run digit for digit
# (0-0.15 ms, 2026-12-08); its default PPM overshoots T_entry by ~20 K at the solid/fluid jump.
#
#   NRANKS=32 ./check_face_k.sh
#
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CUP_DIR="$(dirname "${SCRIPT_DIR}")"
EB_EXE="${EB_EXE:-${CUP_DIR}/incflo3d.gnu.TPROF.MPI.OMP.EB.ex}"
export NRANKS="${NRANKS:-32}"
EXECUTABLE="${EB_EXE}" "${SCRIPT_DIR}/run_pof.sh" check_facek incflo.scalar_face_average=arithmetic
EXECUTABLE="${EB_EXE}" "${SCRIPT_DIR}/run_pof.sh" check_facek incflo.scalar_face_average=harmonic
echo "compare: awk '\$3 == 0' <run dir>/temperature_stats_pof_check_facek.dat in the two newest pof/runs/pof_check_facek_cpu_* dirs"
