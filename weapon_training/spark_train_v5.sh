#!/bin/bash
# DGX Spark (spark3): fine-tune v5 (v4a + zkontrolované snímky RWF train/Fight, build_v5_dataset.py).
# Varianty zvolené předem, výběr jen podle validace (MED val + RWF val), nikdy podle testu:
#   v5       hyperparametry IDENTICKÉ s v2/v3/v4 (train_v4_pc.sh) – čisté srovnání s v4a, mění se jen data
#   v5_e60   totéž, 60 epoch
#   v5_1280  totéž, rozlišení 1280
# Spouštět: nohup bash spark_train_v5.sh > v5_train.log 2>&1 &
set -uo pipefail
cd "$(dirname "$0")"
PY=~/yolo-train-venv/bin/python
D=datasets/med_finetune_v5
log() { echo "[$(date +%H:%M:%S)] $*"; }
# data.yaml má cestu z Windows, přepsat na místní
sed -i "s#^path:.*#path: $(pwd)/$D#" $D/data.yaml
run() {  # jméno, imgsz, epochy
  if [ -f runs/weapons/$1/weights/last.pt ] && [ -f runs/weapons/$1/DONE ]; then log "$1 už hotovo"; return; fi
  log "trénink $1"
  $PY train_weapon_yolo.py --data $D/data.yaml \
    --model base_best.pt --imgsz $2 --epochs $3 --batch 16 --workers 4 \
    --optimizer SGD --lr0 0.0005 --lrf 0.1 --warmup-epochs 1 \
    --patience 0 --freeze 11 --name $1 && touch runs/weapons/$1/DONE || log "CHYBA $1"
}
run med_domain_adapt_frozen_v5 960 30
run med_domain_adapt_frozen_v5_e60 960 60
run med_domain_adapt_frozen_v5_1280 1280 30
log "HOTOVO"
