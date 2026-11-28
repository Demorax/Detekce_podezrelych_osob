#!/bin/bash
# Windows PC (RTX 3090): fine-tune v4a (v2 + RWF/Sohas negativa + Sohas zbraně) a v4b (+ MED melee 4x).
# Hyperparametry IDENTICKÉ s v2/v3 (spark_setup_and_train_v2.sh, train_v3_pc.sh), mění se jen data.
set -euo pipefail
cd "$(dirname "$0")"
export PYTHONUTF8=1
log() { echo "[$(date +%H:%M:%S)] $*"; }
for V in v4a v4b; do
  log "trénink $V"
  python train_weapon_yolo.py --data datasets/med_finetune_$V/data.yaml \
    --model base_best.pt --imgsz 960 --epochs 30 --batch 16 --workers 4 \
    --optimizer SGD --lr0 0.0005 --lrf 0.1 --warmup-epochs 1 \
    --patience 0 --freeze 11 --name med_domain_adapt_frozen_$V
done
log "HOTOVO"
