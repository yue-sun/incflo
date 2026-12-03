#!/usr/bin/env bash
#
# Unattended TC benchmark production on elbrus: runs the cases one after another
# with run_tc_cup_cpu.sh (full stop_time from each input file) and logs progress
# to tc_queue_<date>.log.  Start it so it survives logging out:
#     tmux new -s tcq ./run_tc_cup_all.sh
#     nohup ./run_tc_cup_all.sh > /dev/null 2>&1 &
#
# Environment:
#   CASES="tc1 tc2 tc3"   cases in order (each needs inputs.cryo_<case>_cup)
#   NRANKS=64             MPI ranks per run
#   MEM_MIN_GB=24         stop the running case if the node's MemAvailable drops below this
#   DISK_MIN_GB=300       do not start a case with less free disk than this
#
# A failed case is logged and the queue moves on.  A case stopped by the memory
# guard ends the queue, since the later cases are larger.  Every case writes a
# checkpoint every 1000 steps; continue a stopped one with
#     NRANKS=64 INPUT=inputs.cryo_<case>_cup ./run_tc_cup_cpu.sh amr.restart=<abs path>/chkNNNNN
#
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CASES="${CASES:-tc1 tc2 tc3}"
NRANKS="${NRANKS:-64}"
MEM_MIN_GB="${MEM_MIN_GB:-24}"
DISK_MIN_GB="${DISK_MIN_GB:-300}"
DATA_DIR="${CRYO_DATA_ROOT:-/data/$(id -un)/cryoflo/incflo}/$(basename "${SCRIPT_DIR}")"
mkdir -p "${DATA_DIR}"
queue_log="${DATA_DIR}/tc_queue_$(date +%m%d_%H%M%S).log"

log() { echo "$(date '+%F %T')  $*" | tee -a "${queue_log}"; }
mem_avail_gb() { awk '/^MemAvailable:/ { printf "%d", $2 / 1048576 }' /proc/meminfo; }
disk_free_gb() { df -Pk "${DATA_DIR}" | awk 'NR == 2 { printf "%d", $4 / 1048576 }'; }
# The case's mpirun and ranks: their command lines hold "<exe>.ex inputs.cryo_<case>_cup".
stop_case() { pkill "-$1" -u "$(id -u)" -f "\.ex inputs\.cryo_$2_cup( |$)" || true; }

if ps -u "$(id -u)" -o comm= | grep -q '^incflo3d'; then
    echo "An incflo3d run is already active; it would share cores with this queue (--bind-to core)." >&2
    exit 1
fi
for c in ${CASES}; do
    [[ -f "${SCRIPT_DIR}/inputs.cryo_${c}_cup" ]] || { echo "Missing input: inputs.cryo_${c}_cup" >&2; exit 1; }
done

log "queue: ${CASES} | NRANKS=${NRANKS} MEM_MIN_GB=${MEM_MIN_GB} DISK_MIN_GB=${DISK_MIN_GB} | $(hostname)"

for c in ${CASES}; do
    free=$(disk_free_gb)
    if (( free < DISK_MIN_GB )); then
        log "${c}: not started, ${free} GB free on disk (< ${DISK_MIN_GB})"
        break
    fi
    log "${c}: start (MemAvailable $(mem_avail_gb) GB, disk free ${free} GB)"
    NRANKS="${NRANKS}" INPUT="inputs.cryo_${c}_cup" "${SCRIPT_DIR}/run_tc_cup_cpu.sh" > /dev/null 2>&1 &
    launcher=$!

    guard_hit=0
    while kill -0 "${launcher}" 2>/dev/null; do
        if (( $(mem_avail_gb) < MEM_MIN_GB )); then
            log "${c}: MemAvailable $(mem_avail_gb) GB < ${MEM_MIN_GB} GB, stopping the run"
            stop_case TERM "${c}"
            sleep 60
            stop_case KILL "${c}"
            guard_hit=1
            break
        fi
        sleep 30
    done

    set +e
    wait "${launcher}"
    status=$?
    set -e
    run_dir="$(ls -dt "${DATA_DIR}/${c}_cup_cpu_"* 2>/dev/null | head -n 1)" || true
    log "${c}: exit ${status}, ${run_dir##*/}"
    if [[ -f "${run_dir}/summary.txt" ]]; then
        sed 's/^/        /' "${run_dir}/summary.txt" >> "${queue_log}"
    fi
    if (( guard_hit )); then
        log "queue stopped by the memory guard"
        break
    fi
done
log "queue done"
