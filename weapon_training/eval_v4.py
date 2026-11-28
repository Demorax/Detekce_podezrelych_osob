#!/usr/bin/env python3
"""Vyhodnocení detektoru zbraní v4 proti v2 na sadách, na kterých se netrénovalo ani nevybíralo.

  val    : validace v4 (výběr mezi v4a a v4b, mAP50 po třídách) – NENÍ test
  wm_test: weapons_merged/test (913 obrázků, gun/knife/melee) – hlídá zapomínání původních tříd
  sohas  : Sohas TEST (Pérez-Hernández a kol. 2020), pistol->gun, knife->knife:
             AP50 gun/knife na obrázcích se zbraní a podíl obrázků jen s mobilem/peněženkou/bankovkou/kartou,
             na kterých model hlásí zbraň nad nasazeným prahem (falešné poplachy)
  rwf    : RWF-2000 VAL (200 Fight + 200 NonFight, 5 snímků/s): podíl videí s falešnou detekcí v NonFight
           (≥1 snímek a ≥5 snímků nad prahem) a pro informaci totéž ve Fight (tam bývají i skutečné zbraně)
Test MED 005 (melee) a MED negativa: eval_test005.py a calibrate_melee_threshold.py.

Prahy = nasazené v pipeline (suspicious_detector.WEAPON_CONF_PER_CLASS).
Použití:
    python eval_v4.py --models v2=../models/weapon_detection_yolo11l_med_v2/best.pt v4a=runs/weapons/.../last.pt
"""
from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import cv2

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
SOHAS = ROOT / "data/Sohas_repo/Weapons and similar handled objects/Sohas_weapon-Detection-YOLOv5/obj_train_data"
SOHAS_T = HERE / "datasets/sohas_test_mapped"
RWF_VAL = ROOT / "data/RWF-2000/videos/val"
THR = {0: 0.35, 1: 0.30, 2: 0.20}
NAMES = ["gun", "knife", "melee"]
NL = chr(10)


def build_sohas_test() -> None:
    if (SOHAS_T / "data.yaml").exists():
        return
    for sub in ("images", "labels"):
        (SOHAS_T / sub).mkdir(parents=True, exist_ok=True)
    neg = []
    for lbl in sorted((SOHAS / "labels/test").glob("*.txt")):
        rows = [l.split() for l in lbl.read_text().splitlines() if l.strip()]
        img = next((SOHAS / "images/test" / (lbl.stem + e) for e in (".jpg", ".JPG", ".jpeg", ".png")
                    if (SOHAS / "images/test" / (lbl.stem + e)).exists()), None)
        if img is None:
            continue
        keep = [" ".join([{"0": "0", "2": "1"}[r[0]]] + r[1:5]) for r in rows if r[0] in ("0", "2")]
        shutil.copy2(img, SOHAS_T / "images" / (lbl.stem + img.suffix.lower()))
        (SOHAS_T / "labels" / f"{lbl.stem}.txt").write_text(NL.join(keep) + (NL if keep else ""))
        if not keep and rows:
            neg.append(lbl.stem + img.suffix.lower())
    (SOHAS_T / "negatives.txt").write_text(NL.join(neg) + NL)
    (SOHAS_T / "data.yaml").write_text(f"path: {SOHAS_T.as_posix()}{NL}train: images{NL}val: images{NL}"
                                       f"nc: 3{NL}names: [gun, knife, melee]{NL}")


def val_ap(model, yaml: Path, split: str) -> dict:
    r = model.val(data=str(yaml), split=split, imgsz=960, batch=8, verbose=False, plots=False, workers=0, conf=0.001)
    out = {"mAP50_all": float(r.box.map50)}
    for k, c in enumerate(r.box.ap_class_index):
        out[f"AP50_{NAMES[int(c)]}"] = float(r.box.ap50[k])
    return out


def fires(model, img) -> set:
    r = model.predict(img, conf=min(THR.values()), imgsz=960, device=0, verbose=False)[0]
    return {int(b.cls[0]) for b in r.boxes if float(b.conf[0]) >= THR[int(b.cls[0])]}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", required=True, metavar="TAG=CESTA")
    ap.add_argument("--val-yaml", default=str(HERE / "datasets/med_finetune_v4a/data.yaml"))
    ap.add_argument("--out", default=str(HERE / "v4_eval.json"))
    a = ap.parse_args()
    from ultralytics import YOLO
    build_sohas_test()
    wm_yaml = HERE / "datasets/weapons_merged/data_local.yaml"
    wm_yaml.write_text(f"path: {(HERE / 'datasets/weapons_merged').as_posix()}{NL}train: train/images{NL}"
                       f"val: val/images{NL}test: test/images{NL}nc: 3{NL}names: [gun, knife, melee]{NL}")
    neg = [l for l in (SOHAS_T / "negatives.txt").read_text().split() if l]
    res = json.loads(Path(a.out).read_text()) if Path(a.out).exists() else {}
    for spec in a.models:
        tag, w = spec.split("=", 1)
        m = YOLO(w)
        r = {"weights": w}
        r["val"] = val_ap(m, Path(a.val_yaml), "val")
        r["wm_test"] = val_ap(m, wm_yaml, "test")
        r["sohas_test"] = val_ap(m, SOHAS_T / "data.yaml", "val")
        hit = {c: 0 for c in NAMES}
        anyhit = 0
        for f in neg:
            s = fires(m, str(SOHAS_T / "images" / f))
            anyhit += bool(s)
            for c in s:
                hit[NAMES[c]] += 1
        r["sohas_neg_fp"] = {"n": len(neg), "any": anyhit / len(neg), **{k: v / len(neg) for k, v in hit.items()}}
        for split in ("NonFight", "Fight"):
            vids = sorted((RWF_VAL / split).glob("*.avi"))
            v1 = v5 = 0
            cls_v = {c: 0 for c in NAMES}
            for vp in vids:
                cap = cv2.VideoCapture(str(vp))
                step = max(1, int(round((cap.get(cv2.CAP_PROP_FPS) or 30) / 5)))
                i = n = 0
                seen = set()
                while True:
                    ok, img = cap.read()
                    if not ok:
                        break
                    if i % step == 0:
                        s = fires(m, img)
                        n += bool(s)
                        seen |= s
                    i += 1
                cap.release()
                v1 += n >= 1
                v5 += n >= 5
                for c in seen:
                    cls_v[NAMES[c]] += 1
            r[f"rwf_val_{split}"] = {"videos": len(vids), "ge1_frame": v1 / len(vids), "ge5_frames": v5 / len(vids),
                                     **{f"videos_{k}": v / len(vids) for k, v in cls_v.items()}}
        res[tag] = r
        print(tag, json.dumps(r, indent=1), flush=True)
        Path(a.out).write_text(json.dumps(res, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
