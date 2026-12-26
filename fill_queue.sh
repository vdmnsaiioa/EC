#!/bin/bash
# the first tasks of run_gpu_queue.sh (25 Dec 2026): bash fill_queue.sh, from ~/EC
set -eu
mkdir -p queue/todo queue/new
add() { printf '%s\n' "$2" > "queue/new/$1.sh"; mv "queue/new/$1.sh" "queue/todo/$1.sh"; }
for s in 1 2; do                                             # uiu and neutral uiu, trained on clusters and bulk
    add 10_uiu_r6_s$s  "UIU_SEED=$s SLURM_ARRAY_TASK_ID=1 bash run_flex_uiu.sh"
    add 10_uiun_r6_s$s "UIU_SEED=$s SLURM_ARRAY_TASK_ID=3 bash run_flex_uiu.sh"
done
for t in 0 1 2 4 5 6; do                                     # mace, uiu, uiun on bulk alone (0-2), on clusters alone (4-6)
    add 20_transfer_${t}_s0 "TRANSFER_SEED=0 SLURM_ARRAY_TASK_ID=$t bash run_transfer.sh"
done
for s in 1 2; do                                             # the published uiu backbone (1 layer, 4.5 A)
    add 30_uiu_r45_s$s "UIU_SEED=$s SLURM_ARRAY_TASK_ID=0 bash run_flex_uiu.sh"
done
if [ -f data/e4/ions/clusters.npz ]; then                    # ion-water DFT labels, 10 shards
    for t in 0 1 2 3 4 5 6 7 8 9; do add 40_ions_$t "SLURM_ARRAY_TASK_ID=$t bash run_e4_ions_label.sh"; done
fi
for s in 1 2; do for t in 0 1 2 4 5 6; do
    add 50_transfer_${t}_s$s "TRANSFER_SEED=$s SLURM_ARRAY_TASK_ID=$t bash run_transfer.sh"
done; done
ls queue/todo | wc -l
