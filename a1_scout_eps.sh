#!/bin/bash
# A1 scout, WP5 (Vadic, 9 Dec 2026: "constantly scout if there are cpu openings where we can squeeze in our pending
# jobs"). Runs on the login node, detached from any terminal so that a killed tmux does not stop it:
#     setsid nohup bash a1_scout_eps.sh > logs/a1_scout_eps.nohup 2>&1 < /dev/null &
# Stop it with `touch logs/a1_scout_eps.stop`. Every 3 min it writes one line to logs/a1_scout_eps.log, and:
#   1. WP5's cap (Vadic, 9 Dec: at most 12 ε_∞ jobs at once). Slurm itself starts a pending task in any opening on
#      the tasks' partitions (xeon24el9, xeon24el9_512); the cap is kept through the main array's throttle, set to
#          12 - (cell 0's rerun, if not finished) - 4 x (node jobs running or waiting, not held)
#      so that whatever Slurm starts next, the sum stays within 12. Never set to 0 (Slurm reads 0 as no limit).
#   2. Logs every CPU node with room for one ε_∞ job (12 cores, 90 GB) and every idle whole node of the whole-node
#      partitions, so the node lane's use can be judged.
#   3. A0's slab_f1 (Vadic, 9 Dec: "move it if it's sooner"): while its job is pending on xeon24el9_512, if
#      `sbatch --test-only --partition=xeon24el9` says it would start within 10 min, submit run_e4_a0_slab3.sh again
#      held on xeon24el9_512,xeon24el9, cancel the old job only if still pending, then release the new one; else cancel
#      the new one. Once at most.
# It touches nothing else. It exits when no WP5 job is left and the slab is no longer pending.
set -u
cd /home/energy/s234633/EC-a1 || exit 1
LOG=logs/a1_scout_eps.log
STATE=logs/a1_scout_eps.state
CAP=17                           # Vadic 10 Dec 00:50: every cell left (was 12)
MAIN=11429915                    # the main ε_∞ array
RERUN=11438293                   # cell 0's one rerun
SLAB0=11438296                   # A0's slab_f1 as first submitted
EC=/home/energy/s234633/EC
echo $$ > logs/a1_scout_eps.pid
log() { echo "$(date +%FT%T) $*" >> "$LOG"; }
get() { grep -s "^$1=" "$STATE" | tail -1 | cut -d= -f2-; }
[ -n "$(get slab)" ] || echo "slab=$SLAB0" >> "$STATE"
log "start on $(hostname), pid $$; cap $CAP; main $MAIN, rerun $RERUN, slab $(get slab)"

while true; do
    if [ -f logs/a1_scout_eps.stop ]; then log "stop file found, exiting"; rm -f logs/a1_scout_eps.pid; exit 0; fi
    if ! q=$(squeue -h -u "$USER" -r -n e4_a1_eps,e4_a1_enode -o "%i %j %T %r" 2>/dev/null); then
        log "squeue failed"; sleep 180; continue
    fi
    cnt() { awk "$1" <<< "$q" | wc -l; }
    main_run=$(cnt "index(\$1, \"${MAIN}_\") == 1 && \$3 == \"RUNNING\"")
    main_wait=$(cnt "index(\$1, \"${MAIN}_\") == 1 && \$3 == \"PENDING\" && \$4 != \"JobHeldUser\"")
    rerun_alive=$(cnt "index(\$1, \"${RERUN}_\") == 1 && \$4 != \"JobHeldUser\"")
    rerun_run=$(cnt "index(\$1, \"${RERUN}_\") == 1 && \$3 == \"RUNNING\"")
    node_alive=$(cnt "\$2 == \"e4_a1_enode\" && \$4 != \"JobHeldUser\"")
    node_run=$(cnt "\$2 == \"e4_a1_enode\" && \$3 == \"RUNNING\"")
    running=$(( main_run + rerun_run + 4 * node_run ))
    msg="eps running $running of $CAP (main $main_run, rerun $rerun_run, node jobs $node_run), main waiting $main_wait"
    [ "$running" -gt "$CAP" ] && log "WARN over the cap: $running running"

    # 1. the main array's throttle
    cur=$(scontrol show job "$MAIN" 2>/dev/null | grep -o 'ArrayTaskThrottle=[0-9]*' | head -1 | cut -d= -f2)
    target=$(( CAP - rerun_alive - 4 * node_alive ))
    if [ -n "$cur" ] && [ "$main_wait" -gt 0 ] && [ "$target" -ne "$cur" ]; then
        if [ "$target" -lt 1 ]; then
            log "WARN throttle target $target < 1, left at $cur"
        elif scontrol update JobId="$MAIN" ArrayTaskThrottle="$target" 2>> "$LOG"; then
            log "ACTION throttle $MAIN $cur -> $target"
            cur=$target
        fi
    fi
    msg="$msg, throttle ${cur:-none}"

    # 2. openings
    open=$(scontrol show node -o 2>/dev/null | awk '{
        delete v; for (i = 1; i <= NF; i++) { k = $i; sub(/=.*/, "", k); x = $i; sub(/^[^=]*=/, "", x); v[k] = x }
        if (v["State"] ~ /DRAIN|MAINT|DOWN|RESERV|REBOOT|NOT_RESPONDING/ || v["Partitions"] !~ /^(xeon|epyc)/ \
            || v["Partitions"] ~ /_test/) next
        c = v["CPUTot"] - v["CPUAlloc"]; m = (v["RealMemory"] - v["AllocMem"]) / 1024
        if (v["Partitions"] ~ /^(xeon56el9|xeon40el9|epyc96el9)/) { if (v["CPUAlloc"] == 0) printf "%s:%s:whole ", v["NodeName"], v["Partitions"] }
        else if (c >= 12 && m >= 90) printf "%s:%s:%dc:%dG ", v["NodeName"], v["Partitions"], c, m }')
    msg="$msg, openings [${open% }]"

    # 3. A0's slab
    sid=$(get slab)
    sst=$(squeue -h -j "$sid" -o %T 2>/dev/null)
    msg="$msg, slab $sid ${sst:-gone}"
    if [ "$sst" = "PENDING" ] && [ -z "$(get moved)" ]; then
        est=$(cd "$EC" && sbatch --test-only --partition=xeon24el9 run_e4_a0_slab3.sh 2>&1 \
              | grep -o 'to start at [0-9T:-]*' | awk '{print $4}')
        if [ -n "$est" ] && [ "$(date -d "$est" +%s)" -le $(( $(date +%s) + 600 )) ]; then
            new=$(cd "$EC" && sbatch --parsable --hold --partition=xeon24el9_512,xeon24el9 run_e4_a0_slab3.sh 2>> "$LOG")
            if [ -n "$new" ]; then
                if [ "$(squeue -h -j "$sid" -o %T 2>/dev/null)" = "PENDING" ] && scancel "$sid" 2>> "$LOG"; then
                    scontrol release "$new" 2>> "$LOG"
                    echo "slab=$new" >> "$STATE"
                    echo "moved=$(date +%FT%T) $sid -> $new" >> "$STATE"
                    log "ACTION slab moved: $sid cancelled, $new released on xeon24el9_512,xeon24el9 (xeon24el9 estimate $est)"
                else
                    scancel "$new" 2>> "$LOG"
                    log "slab move abandoned: $sid no longer pending; the held $new cancelled"
                fi
            else
                log "WARN slab move: sbatch failed, nothing cancelled"
            fi
        fi
    fi

    log "$msg"
    if [ -z "$q" ] && [ "$sst" != "PENDING" ]; then log "no WP5 job left and the slab not pending, exiting"; rm -f logs/a1_scout_eps.pid; exit 0; fi
    sleep 180
done
