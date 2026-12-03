#!/usr/bin/env bash
#
# Run one launcher (run_prod_cup_cpu.sh, run_tc_cup_cpu.sh) unattended with the
# memory guard of run_tc_cup_all.sh: if the node's MemAvailable drops below
# MEM_MIN_GB, the run is stopped (continue it from its last checkpoint).
# Progress goes to guard_<case>_<date>.log in DATA_DIR (as the launchers' run dirs).
# Start it so it survives logging out:
#     tmux new -s prod 'INPUT=inputs.cryo_prod_run_cup_dirichlet NRANKS=64 ./run_guarded.sh ./run_prod_cup_cpu.sh'
#
# Environment: INPUT (required, passed on to the launcher), NRANKS, MEM_MIN_GB=24.
# Extra arguments after the launcher are passed through to it.
#
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
DATA_DIR="${CRYO_DATA_ROOT:-/data/$(id -un)/cryoflo/incflo}/$(basename "${SCRIPT_DIR}")"
export INPUT="${INPUT:?set INPUT, e.g. INPUT=inputs.cryo_prod_run_cup_dirichlet}"
MEM_MIN_GB="${MEM_MIN_GB:-24}"
case_name="${INPUT#inputs.cryo_}"
mkdir -p "${DATA_DIR}"
guard_log="${DATA_DIR}/guard_${case_name}_$(date +%m%d_%H%M%S).log"

log() { echo "$(date '+%F %T')  $*" | tee -a "${guard_log}"; }
mem_avail_gb() { awk '/^MemAvailable:/ { printf "%d", $2 / 1048576 }' /proc/meminfo; }
stop_run() { pkill "-$1" -u "$(id -u)" -f "\.ex ${INPUT//./\\.}( |$)" || true; }

(( $# >= 1 )) || { echo "usage: INPUT=... $0 <launcher> [args...]" >&2; exit 1; }
if ps -u "$(id -u)" -o comm= | grep -q '^incflo3d'; then
    echo "An incflo3d run is already active; it would share cores with this run (--bind-to core)." >&2
    exit 1
fi

log "start: $* | INPUT=${INPUT} NRANKS=${NRANKS:-default} MEM_MIN_GB=${MEM_MIN_GB} | MemAvailable $(mem_avail_gb) GB | $(hostname)"
"$@" > /dev/null 2>&1 &
launcher=$!

while kill -0 "${launcher}" 2>/dev/null; do
    if (( $(mem_avail_gb) < MEM_MIN_GB )); then
        log "MemAvailable $(mem_avail_gb) GB < ${MEM_MIN_GB} GB, stopping the run"
        stop_run TERM
        sleep 60
        stop_run KILL
        break
    fi
    sleep 30
done

set +e
wait "${launcher}"
status=$?
set -e
run_dir="$(ls -dt "${DATA_DIR}/${case_name}_cpu_"* 2>/dev/null | head -n 1)" || true
log "exit ${status}, ${run_dir##*/}"
if [[ -f "${run_dir}/summary.txt" ]]; then
    sed 's/^/        /' "${run_dir}/summary.txt" >> "${guard_log}"
fi
