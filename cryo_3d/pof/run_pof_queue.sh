#!/usr/bin/env bash
#
# PoF results runs one after another, each with a memory guard: if the node's MemAvailable
# drops below MEM_MIN_GB the run is stopped (continue it from its last checkpoint with
# ./run_pof.sh <case> amr.restart=<run dir>/chkNNNNN) and the queue moves on.
# Start it so it survives logging out:
#
#   tmux new -s pof 'NRANKS=64 ./run_pof_queue.sh set1'                   # a set: checks, set1 .. set4
#   tmux new -s pof 'NRANKS=64 ./run_pof_queue.sh set3_gold set4_wiper'   # or any prefix of case names
#   tmux new -s pof 'NRANKS=64 ./run_pof_queue.sh check_res_L7'           # or single cases
# (from the Mac: launch_elbrus.sh <the same arguments>). With no argument it runs all of runs.txt;
# --list first prints the selection without running it.
#
# The log goes to DATA_DIR/pof_queue_<date>.log, with each run's summary.txt.
#
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CUP_DIR="$(dirname "${SCRIPT_DIR}")"
DATA_DIR="${CRYO_DATA_ROOT:-/data/$(id -un)/cryoflo/incflo}/$(basename "${CUP_DIR}")"
MEM_MIN_GB="${MEM_MIN_GB:-24}"

list_only=0
[[ "${1:-}" == --list ]] && { list_only=1; shift; }
all=()
while read -r c; do all+=("${c}"); done < <(grep -v '^\s*#' "${SCRIPT_DIR}/runs.txt" | awk 'NF { print $1 }')
cases=()
if (( $# )); then
    for sel in "$@"; do
        [[ "${sel}" == checks ]] && sel=check
        found=0
        for c in "${all[@]}"; do
            if [[ "${c}" == "${sel}" || "${c}" == "${sel}"_* ]]; then cases+=("${c}"); found=1; fi
        done
        (( found )) || { echo "no case matches '${sel}' (see runs.txt)" >&2; exit 1; }
    done
else
    cases=("${all[@]}")
fi

if (( list_only )); then printf '%s\n' "${cases[@]}"; exit 0; fi

if ps -u "$(id -u)" -o comm= | grep -q '^incflo3d'; then
    echo "An incflo3d run is already active; it would share cores with these runs (--bind-to core)." >&2
    exit 1
fi

mkdir -p "${DATA_DIR}"
qlog="${DATA_DIR}/pof_queue_$(date +%m%d_%H%M%S).log"
log() { echo "$(date '+%F %T')  $*" | tee -a "${qlog}"; }
mem_avail_gb() { awk '/^MemAvailable:/ { printf "%d", $2 / 1048576 }' /proc/meminfo; }

log "queue: ${cases[*]} | NRANKS=${NRANKS:-64} MEM_MIN_GB=${MEM_MIN_GB} | $(hostname)"
BOX_EXE="${CUP_DIR}/../cryo_no_eb_3d/incflo3d.gnu.MPI.ex"     # check_facek runs with both builds
for c in "${cases[@]}"; do
  exes=("")
  [[ "${c}" == check_facek ]] && exes=("${BOX_EXE}" "")
  for exe in "${exes[@]}"; do
    log "start ${c} ${exe:+(box build)} | MemAvailable $(mem_avail_gb) GB"
    EXECUTABLE="${exe}" "${SCRIPT_DIR}/run_pof.sh" "${c}" > /dev/null 2>&1 &
    launcher=$!
    while kill -0 "${launcher}" 2>/dev/null; do
        if (( $(mem_avail_gb) < MEM_MIN_GB )); then
            log "MemAvailable $(mem_avail_gb) GB < ${MEM_MIN_GB} GB, stopping ${c}"
            pkill -TERM -u "$(id -u)" -f "\.ex inputs\.pof_${c}( |$)" || true
            sleep 60
            pkill -KILL -u "$(id -u)" -f "\.ex inputs\.pof_${c}( |$)" || true
            break
        fi
        sleep 30
    done
    set +e
    wait "${launcher}"
    status=$?
    set -e
    run_dir="$(ls -dt "${DATA_DIR}/pof_${c}_cpu_"* 2>/dev/null | head -n 1)" || true
    log "end ${c}: exit ${status}, ${run_dir##*/}"
    [[ -f "${run_dir}/summary.txt" ]] && sed 's/^/        /' "${run_dir}/summary.txt" >> "${qlog}"
  done
done
log "queue done"
