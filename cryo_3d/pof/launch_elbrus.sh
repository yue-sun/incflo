#!/usr/bin/env bash
#
# From the Mac: start PoF runs on elbrus in a detached tmux session (they survive logging out).
# Arguments as run_pof_queue.sh: a set (checks, set1 .. set4), a prefix (set3_gold) or cases.
# Output on elbrus under /data/<user>/cryoflo/incflo/cryo_3d; the queue log there too.
#
#   ./launch_elbrus.sh set1
#   ./launch_elbrus.sh check_res_L6 check_res_L7 check_res_L8
#   ssh elbrus tmux ls                         # sessions; attach with: ssh -t elbrus tmux attach -t <name>
#
set -euo pipefail
(( $# >= 1 )) || { echo "usage: $0 <set|prefix|case> ..." >&2; exit 1; }
HOST="${HOST:-elbrus}"
REMOTE_POF="${REMOTE_POF:-code/cryoflo/incflo/cryo_3d/pof}"
NRANKS="${NRANKS:-64}"
name="pof_$(echo "$*" | tr ' ' '_' | cut -c1-40)_$(date +%m%d_%H%M)"
ssh "${HOST}" "cd ${REMOTE_POF} && tmux new-session -d -s '${name}' 'NRANKS=${NRANKS} ./run_pof_queue.sh $*' && echo started tmux session ${name} on \$(hostname)"
