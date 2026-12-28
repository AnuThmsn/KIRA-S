#!/usr/bin/env bash
# kim-explore (EXPLORATORY) setting ALL, phase 2 (after run_all_train.sh): DNN-H-ALL x3 -> health (9 runs) -> freeze ->
# final-set subset -> test evaluation (9 runs) -> Exp 1 (calibrate, PT-A/B/C +cal) -> NLLS-ALL -> Bayes-ALL -> tables.
# One GPU job at a time; a failed step is logged and the queue continues (failed steps are re-run by hand).
WT="D:/fiinal year project/s8 work/kira_net_kim_wt"
LQ="/d/fiinal year project/s8 work/kira_net/logs/kim_explore_queue.out"
LOG="/d/fiinal year project/s8 work/kira_net/logs/kim_explore"
cd "$WT"
export PYTHONIOENCODING=utf-8
until grep -q "ALL TRAINING QUEUE DONE\|QUEUE STOP\|GUARD STOP" "$LQ"; do sleep 60; done
grep -q "QUEUE STOP\|GUARD STOP" "$LQ" && { echo "$(date '+%F %T') training queue stopped: phase 2 not started"; exit 1; }
C0=$(df -BM --output=avail /c | tail -1 | tr -dc 0-9)
step() {
  d=$(df -BG --output=avail /d | tail -1 | tr -dc 0-9); c=$(df -BM --output=avail /c | tail -1 | tr -dc 0-9)
  if [ "$d" -lt 20 ] || [ $((C0 - c)) -gt 512 ]; then echo "$(date '+%F %T') GUARD STOP d=${d}G c_drop=$((C0 - c))M"; exit 2; fi
  name=$1; shift
  echo "$(date '+%F %T') start $name"
  if python "$@" >> "$LOG/phase2_$name.out" 2>&1; then echo "$(date '+%F %T') done $name"; else echo "$(date '+%F %T') FAILED $name"; fi
}
for k in 1 2 3; do step dnnh_all_s$k code/kim_explore/dnnh_x.py dnnh_all_s$k; done
RUNS="kira_nbmin_all_s1 kira_nbmin_all_s2 kira_nbmin_all_s3 kim_all_s1 kim_all_s2 kim_all_s3 dnnh_all_s1 dnnh_all_s2 dnnh_all_s3"
for r in $RUNS; do step health_$r code/kim_explore/kx_health.py $r; done
step freeze_ALL code/kim_explore/kx_freeze.py $RUNS
step subset code/kim_explore/kx_eval.py subset
for r in $RUNS; do step eval_$r code/kim_explore/kx_eval.py trained $r; done
step calibrate_ALL code/kim_explore/kx_eval.py calibrate ALL
for v in pta ptb ptc pta_cal ptb_cal ptc_cal; do step official_${v}_ALL code/kim_explore/kx_eval.py official $v ALL; done
step nlls_ALL code/kim_explore/kx_eval.py nlls ALL
step bayes_ALL code/kim_explore/kx_eval.py bayes ALL
step analyze_ALL code/kim_explore/kx_analyze.py ALL
echo "$(date '+%F %T') PHASE2 ALL DONE"
