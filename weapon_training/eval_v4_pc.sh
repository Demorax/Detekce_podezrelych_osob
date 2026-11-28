#!/bin/bash
# Vyhodnocení v2 vs v4a vs v4b na stejném stroji (RTX 3090). Testy: MED 005, MED negativa, weapons_merged test,
# Sohas test, RWF-2000 val. Výběr mezi v4a/v4b jen podle validace (eval_v4.py -> val).
set -uo pipefail
cd "$(dirname "$0")"
export PYTHONUTF8=1
V2=../models/weapon_detection_yolo11l_med_v2/best.pt
A=runs/weapons/med_domain_adapt_frozen_v4a/weights/last.pt
B=runs/weapons/med_domain_adapt_frozen_v4b/weights/last.pt
log() { echo "[$(date +%H:%M:%S)] $*"; }
log "eval_test005"; python eval_test005.py --add v4a=$A v4b=$B > v4_eval_test005.txt 2>&1
for T in v4a v4b; do W=$A; [ $T = v4b ] && W=$B
  log "calibrate $T"; python calibrate_melee_threshold.py --weights $W > ${T}_calibrate_melee.txt 2>&1; done
log "eval_v4"; python eval_v4.py --models v2=$V2 v4a=$A v4b=$B > v4_eval.log 2>&1
log "HOTOVO"
