#!/bin/bash
# DGX Spark (spark3): noční pokračování po spark_train_v5.sh. Varianty zvolené předem, výběr jen podle validace.
#   v5_s1, v5_s2          totéž co v5, jiný seed  -> rozptyl mezi běhy
#   v4a_spark_s0..s2      kontrola: dataset v4a (v5 bez snímků RWF Fight) trénovaný na stejném stroji a verzích
#                         -> rozdíl v5 - v4a očištěný o vliv stroje/knihoven a porovnaný s rozptylem seedů
#   v5_unfrozen           v5 bez zmrazení páteře (u v2 vyšlo zmrazení lépe; ověření na v5)
# Paměť: Spark má 121 GB sdílených CPU+GPU. Před každým během se čeká na >= 30 GB volných,
# hlídač během tréninku běh ukončí, když volná paměť klesne pod 8 GB (ostatní úlohy na stroji mají přednost).
# Spouštět: nohup bash spark_train_v5_night.sh > v5_night.log 2>&1 &
set -uo pipefail
cd "$(dirname "$0")"
PY=~/yolo-train-venv/bin/python
log() { echo "[$(date +%H:%M:%S)] $*"; }
avail() { awk '/MemAvailable/{print int($2/1048576)}' /proc/meminfo; }

until grep -qa "HOTOVO" v5_train.log; do sleep 60; done

V5=datasets/med_finetune_v5
V4=datasets/med_finetune_v4a
if [ ! -f $V4/data.yaml ]; then
  log "stavím $V4 (v5 bez snímků z fight_stems.txt)"
  cp -r $V5 $V4
  find $V4 -name '*.cache' -delete
  while read -r f; do s="${f%.*}"; rm -f $V4/*/images/"$f" $V4/*/labels/"$s.txt"; done < fight_stems.txt
  sed -i "s#^path:.*#path: $(pwd)/$V4#" $V4/data.yaml
  log "v4a: train $(ls $V4/train/images | wc -l), val $(ls $V4/val/images | wc -l) (má být 2554 / 710)"
fi

run() {  # jméno, dataset, seed, freeze
  if [ -f runs/weapons/$1/DONE ]; then log "$1 už hotovo"; return; fi
  until [ "$(avail)" -ge 30 ]; do log "čekám na paměť (volných $(avail) GB)"; sleep 300; done
  log "trénink $1 (volných $(avail) GB)"
  $PY train_weapon_yolo.py --data $2/data.yaml \
    --model base_best.pt --imgsz 960 --epochs 30 --batch 16 --workers 4 \
    --optimizer SGD --lr0 0.0005 --lrf 0.1 --warmup-epochs 1 \
    --patience 0 --freeze $4 --seed $3 --name $1 &
  pid=$!
  while kill -0 $pid 2>/dev/null; do
    if [ "$(avail)" -lt 8 ]; then log "MÁLO PAMĚTI ($(avail) GB), ukončuji $1"; pkill -P $pid; kill $pid; fi
    sleep 20
  done
  wait $pid && touch runs/weapons/$1/DONE || log "CHYBA $1"
}
run med_domain_adapt_frozen_v5_s1 $V5 1 11
run med_domain_adapt_frozen_v4a_spark_s0 $V4 0 11
run med_domain_adapt_frozen_v5_s2 $V5 2 11
run med_domain_adapt_frozen_v4a_spark_s1 $V4 1 11
run med_domain_adapt_frozen_v4a_spark_s2 $V4 2 11
run med_domain_adapt_unfrozen_v5 $V5 0 0
log "NOC HOTOVO"
