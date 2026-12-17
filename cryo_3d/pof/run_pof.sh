#!/usr/bin/env bash
#
# One PoF results run on elbrus CPU (inputs in pof/inputs, from make_inputs.py).
# Output goes to DATA_DIR/pof_<case>_cpu_<date> on /data, with a symlink in pof/runs/.
#
#   ./run_pof.sh <case> [extra incflo args]          e.g. ./run_pof.sh check_res_L7
#   NRANKS=64 EXECUTABLE=/abs/path/to.ex ./run_pof.sh <case>
#   On the department Slurm cluster (job run -H slurm -n 2*NRANKS), output on the shared home:
#   OMPI_MCA_rmaps_base_oversubscribe=1 OMPI_MCA_mpi_yield_when_idle=0 MPI_MAP=core \
#   CRYO_DATA_ROOT=$HOME/cryoflo_data/incflo NRANKS=16 ./run_pof.sh <case>
# For runs left alone, use run_pof_queue.sh (memory guard, one run after another).
#
# Build first (build_elbrus.sh). Writes run.log, host_usage.csv, disk_usage.csv,
# step_times.csv, cells.csv, summary.txt in the run dir (results/diag/run_time_usage_diag.py).
#
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CUP_DIR="$(dirname "${SCRIPT_DIR}")"
REPO_ROOT="$(cd "${CUP_DIR}/../.." && pwd)"
DATA_DIR="${CRYO_DATA_ROOT:-/data/$(id -un)/cryoflo/incflo}/$(basename "${CUP_DIR}")"
EXECUTABLE="${EXECUTABLE:-${CUP_DIR}/incflo3d.gnu.TPROF.MPI.OMP.EB.ex}"
NRANKS="${NRANKS:-64}"
RUN_TAG="${RUN_TAG:-cpu}"     # in the run dir name: pof_<case>_<tag>_<date>
MPI_MAP="${MPI_MAP:-numa}"   # core inside a Slurm allocation, whose cores may sit unevenly on the sockets

(( $# >= 1 )) || { echo "usage: $0 <case> [incflo args]   (cases: pof/runs.txt)" >&2; exit 1; }
case_name="$1"; shift
input_name="inputs.pof_${case_name}"
input_path="${SCRIPT_DIR}/inputs/${input_name}"

export OMP_NUM_THREADS=1
# Machine forbids CMA single-copy (kernel.yama.ptrace_scope = 3).
export OMPI_MCA_btl_vader_single_copy_mechanism=none

[[ -x "${EXECUTABLE}" ]] || { echo "Executable not found: ${EXECUTABLE} (run build_elbrus.sh)" >&2; exit 1; }
[[ -f "${input_path}" ]] || { echo "Missing input: ${input_path} (run make_inputs.py)" >&2; exit 1; }

run_dir="${DATA_DIR}/pof_${case_name}_${RUN_TAG}_$(date +%m%d_%H%M%S)"
mkdir -p "${run_dir}" "${SCRIPT_DIR}/runs"
ln -s "${run_dir}" "${SCRIPT_DIR}/runs/"
sed "s#@REPO@#${REPO_ROOT}#g" "${input_path}" > "${run_dir}/${input_name}"
cd "${run_dir}"
echo "run dir: ${run_dir}"
echo "executable: ${EXECUTABLE} ($(git -C "${REPO_ROOT}/incflo" log -1 --format='%h %s')$(git -C "${REPO_ROOT}/incflo" diff --quiet HEAD -- src || echo ', uncommitted src changes'))" | tee build_info.txt
echo "args: $*" | tee -a build_info.txt

# --- background monitors: per-rank memory/CPU every 30 s, disk every 5 min ---
exe_name="$(basename "${EXECUTABLE}")"
( echo "timestamp,pid,rss_mb,pcpu"
  while sleep 30; do
      ps -u "$(id -u)" -o pid=,rss=,pcpu=,comm= | awk -v ts="$(date +%FT%T)" -v exe="${exe_name:0:15}" \
          '$4 == exe { printf "%s,%s,%.0f,%s\n", ts, $1, $2/1024, $3 }'
  done ) > host_usage.csv &
mon1=$!
( echo "timestamp,bytes,plotfiles,checkpoints"
  while :; do
      echo "$(date +%FT%T),$(du -sb . | cut -f1),$(ls -d plt* 2>/dev/null | wc -l),$(ls -d chk* 2>/dev/null | wc -l)"
      sleep 300
  done ) > disk_usage.csv &
mon2=$!
trap 'kill ${mon1} ${mon2} 2>/dev/null || true' EXIT

# --- run: one rank per physical core, spread over both sockets --------------
set +e
mpirun -np "${NRANKS}" --map-by "${MPI_MAP}" --bind-to core --report-bindings \
    -x OMP_NUM_THREADS -x OMPI_MCA_btl_vader_single_copy_mechanism \
    "${EXECUTABLE}" "${input_name}" \
    incflo.cryo_temp_stats_file="${run_dir}/temperature_stats_pof_${case_name}.dat" \
    "$@" \
    2>&1 | tee -i run.log
status=${PIPESTATUS[0]}
set -e

# --- post-run diagnostics -----------------------------------------------------
awk 'BEGIN            { print "step,new_time_ms,dt_ms,wall_s" }
     /^Step [0-9]+:/  { step = $2; sub(":", "", step); t = $9; dt = $NF; sub(/\.$/, "", dt) }
     /^Time per step/ { if (step != "") print step "," t "," dt "," $NF }' run.log > step_times.csv

awk 'BEGIN            { print "step,level,grids,cells"; step = 0 }
     /^Step [0-9]+:/  { step = $2; sub(":", "", step) }
     /^  Level [0-9]+ +[0-9]+ grids +[0-9]+ cells/ { print step "," $2 "," $3 "," $5 }' run.log > cells.csv

{
    echo "exit status   ${status}"
    grep -E "Time spent in (InitData|Evolve)" run.log || true
    awk -F, 'NR > 1 { n++; s += $4; if ($4 > m) m = $4 }
             END { if (n) printf "steps         %d   wall s/step mean %.3f max %.3f\n", n, s/n, m }' step_times.csv
    awk -F, 'NR > 1 { if ($3 > p) p = $3; t[$1] += $3 } END { for (k in t) if (t[k] > q) q = t[k];
             printf "peak RSS      %d MB per rank, %d MB all ranks\n", p, q }' host_usage.csv
    if grep -q "^dt terms" run.log; then
        awk '/^dt terms/ { n++; c += $9; f += $12 } END { printf "dt terms      advective Courant mean %.3f, forcing share mean %.3f\n", c/n, f/n }' run.log
    fi
    echo "output size   $(du -sh . | cut -f1)"
} | tee summary.txt

exit "${status}"
