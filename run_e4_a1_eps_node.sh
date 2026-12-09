#!/bin/bash
#SBATCH --job-name=e4_a1_enode
#SBATCH --mail-type=FAIL
#SBATCH --mail-user=s234633@dtu.dk
#SBATCH --partition=xeon56el9
#SBATCH --nodes=1
#SBATCH --ntasks=56
#SBATCH --cpus-per-task=1
#SBATCH --mem=400G
#SBATCH --time=16:00:00
#SBATCH --output=logs/e4_a1_enode_%A_%a.out
#SBATCH --error=logs_error/e4_a1_enode_%A_%a.err

# Phase A, A1, WP5 (Vadic, 9 Dec): four ε_∞ cells side by side on one whole xeon56el9 node, as the cells' node lane of
# 8 Dec (run_e4_a1_cells_node.sh). xeon56el9 takes only whole nodes, so 4 cells x 14 ranks, each pinned to its own
# cores, two cells a socket. A0's ε_∞ run peaked at 68.1 GiB on 12 ranks, so 400G for four (the node's MaxMemPerCPU
# allows 497 GiB); 16 h, WP5's limit. Array task K runs cells K, K+1, K+2, K+3 (all < 20), whose tasks in the main
# array (A1_MAIN_ARRAY) are held; each cell is run_e4_a1_eps.sh with A1_CELL, A1_RANKS and A1_PIN, logged in
# logs/e4_a1_enode_<job>_eps_<K>.out. A node job counts as 4 of WP5's 12 at once; the budget counts its hours x 56 / 12.
# One test job first.
#   sbatch --array=K --export=ALL,A1_MAIN_ARRAY=<main array id> run_e4_a1_eps_node.sh

set -uo pipefail
cd "$SLURM_SUBMIT_DIR"
K0=${SLURM_ARRAY_TASK_ID:?an array task: the first of its four cells}
N=4
[ $(( K0 + N - 1 )) -lt 20 ] || { echo "== WP5 has cells 0-19; $K0-$(( K0 + N - 1 )) is outside"; exit 1; }
CPUS=${SLURM_CPUS_ON_NODE:?}
R=$(( CPUS / N ))
echo "Node: $(hostname)  Date: $(date)  Git commit: $(git rev-parse HEAD)  eps cells: $K0-$(( K0 + N - 1 ))" \
     "$N x $R ranks of $CPUS  $(grep -m1 'model name' /proc/cpuinfo | sed 's/^[^:]*: *//')"
# the cores this job may use, by socket then number, in N runs of R: two cells a socket
ALLOWED=$(awk '/^Cpus_allowed_list/ {print $2}' /proc/self/status)
mapfile -t LISTS < <(lscpu -p=CPU,CORE,SOCKET | grep -v '^#' | awk -F, '!seen[$2]++' | sort -t, -k3,3n -k1,1n \
    | awk -F, -v r="$R" -v n="$N" '{c[NR] = $1} END {for (i = 0; i < n; i++) {s = ""
                                     for (j = 1; j <= r; j++) s = s (j > 1 ? "," : "") c[i * r + j]; print s}}')
echo "allowed $ALLOWED; cells' cores: ${LISTS[*]}"
[ "${#LISTS[@]}" -eq "$N" ] || { echo "== could not split the node's cores"; exit 1; }

pids=()
for i in $(seq 0 $(( N - 1 ))); do
    K=$(( K0 + i ))
    A1_CELL=$K A1_RANKS=$R A1_PIN=${LISTS[$i]} bash run_e4_a1_eps.sh \
        > "logs/e4_a1_enode_${SLURM_ARRAY_JOB_ID}_eps_${K}.out" 2>&1 &
    pids+=($!)
    echo "== eps $K: started on cores ${LISTS[$i]}, pid ${pids[$i]}, $(date)"
    sleep 10
done
rc=0
for i in "${!pids[@]}"; do
    wait "${pids[$i]}"
    s=$?
    echo "== eps $(( K0 + i )): exit $s, $(date)"
    [ "$s" -eq 0 ] || rc=1
done
echo "== done: $(date), exit $rc"
exit $rc
