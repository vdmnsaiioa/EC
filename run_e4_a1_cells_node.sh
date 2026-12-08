#!/bin/bash
#SBATCH --job-name=e4_a1_cnode
#SBATCH --mail-type=FAIL
#SBATCH --mail-user=s234633@dtu.dk
#SBATCH --partition=xeon56el9
#SBATCH --nodes=1
#SBATCH --ntasks=56
#SBATCH --cpus-per-task=1
#SBATCH --mem=300G
#SBATCH --time=04:00:00
#SBATCH --output=logs/e4_a1_cnode_%A_%a.out
#SBATCH --error=logs_error/e4_a1_cnode_%A_%a.err

# Phase A, A1, WP2 (Vadic, 8 Dec): four cells side by side on one whole node. xeon56el9 and xeon40el9 take only whole
# nodes (tasks x CPUs a multiple of 56 or 40), so a node runs 4 cells x 14 ranks (xeon56el9) or 4 x 10 (xeon40el9,
# submitted with --partition=xeon40el9 --ntasks=40), each pinned to its own cores, two cells a socket. Peak about
# 59 GB a cell, so 300 GB asked. Array task K runs cells K, K+1, K+2, K+3, a block held in the first array
# (A1_MAIN_ARRAY); each cell is run_e4_a1_cells.sh with A1_CELL, A1_RANKS and A1_PIN (Intel MPI's local launcher and
# its processor list), logged in logs/e4_a1_cnode_<job>_cell_<K>.out. The budget counts the job's hours x cores / 12.
#   sbatch --array=K --export=ALL,A1_MAIN_ARRAY=<first array id> run_e4_a1_cells_node.sh

set -uo pipefail
cd "$SLURM_SUBMIT_DIR"
K0=${SLURM_ARRAY_TASK_ID:?an array task: the first of its four cells}
N=4
CPUS=${SLURM_CPUS_ON_NODE:?}
R=$(( CPUS / N ))
echo "Node: $(hostname)  Date: $(date)  Git commit: $(git rev-parse HEAD)  Cells: $K0-$(( K0 + N - 1 ))  $N x $R ranks" \
     "of $CPUS  $(grep -m1 'model name' /proc/cpuinfo | sed 's/^[^:]*: *//')"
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
    A1_CELL=$K A1_RANKS=$R A1_PIN=${LISTS[$i]} bash run_e4_a1_cells.sh \
        > "logs/e4_a1_cnode_${SLURM_ARRAY_JOB_ID}_cell_${K}.out" 2>&1 &
    pids+=($!)
    echo "== cell $K: started on cores ${LISTS[$i]}, pid ${pids[$i]}, $(date)"
    sleep 10
done
rc=0
for i in "${!pids[@]}"; do
    wait "${pids[$i]}"
    s=$?
    echo "== cell $(( K0 + i )): exit $s, $(date)"
    [ "$s" -eq 0 ] || rc=1
done
echo "== done: $(date), exit $rc"
exit $rc
