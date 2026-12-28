#!/usr/bin/env bash
# kim-explore (EXPLORATORY) setting-ALL training queue, one GPU job at a time, in the pre-registered order:
# kira_nbmin_all_s1..3 -> kim_all_s1..3. A run that exits non-zero is resumed once by the trainer's own resume.
# Guards: stop if D: < 20 GB free or C: free drops by > 0.5 GB from the start. Logs: <KIRA_ROOT>/logs/kim_explore/<run>.out
WT="D:/fiinal year project/s8 work/kira_net_kim_wt"
LOG="/d/fiinal year project/s8 work/kira_net/logs/kim_explore"; mkdir -p "$LOG"
CK="/d/fiinal year project/s8 work/kira_net/checkpoints"
free_gb() { df -BG --output=avail "$1" | tail -1 | tr -dc 0-9; }
C0=$(df -BM --output=avail /c | tail -1 | tr -dc 0-9)
cd "$WT"
for run in kira_nbmin_all_s1 kira_nbmin_all_s2 kira_nbmin_all_s3 kim_all_s1 kim_all_s2 kim_all_s3; do
  [ -f "$CK/$run/FINISHED" ] && { echo "$(date '+%F %T') skip $run (FINISHED)"; continue; }
  d=$(free_gb /d); c=$(df -BM --output=avail /c | tail -1 | tr -dc 0-9)
  if [ "$d" -lt 20 ] || [ $((C0 - c)) -gt 512 ]; then echo "$(date '+%F %T') GUARD STOP d=${d}G c_drop=$((C0 - c))M"; exit 2; fi
  case $run in kira*) tr=code/kim_compare/train_nbs.py;; *) tr=code/kim_compare/train_kim.py;; esac
  for attempt in 1 2; do
    echo "$(date '+%F %T') start $run attempt $attempt ($tr)"
    python "$tr" "$WT/configs/kim_explore/$run.yaml" >> "$LOG/$run.out" 2>&1 && break
    echo "$(date '+%F %T') $run exited non-zero (attempt $attempt)"
    [ $attempt -eq 2 ] && { echo "QUEUE STOP after $run failed twice"; exit 1; }
  done
  echo "$(date '+%F %T') done $run"
done
echo "$(date '+%F %T') ALL TRAINING QUEUE DONE"
