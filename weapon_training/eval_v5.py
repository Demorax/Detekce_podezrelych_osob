#!/usr/bin/env python3
"""Vyhodnocení modelů v5 – stejné metriky a funkce jako eval_v4.py, jen v jiném pořadí.

eval_v4.py se u vah trénovaných na Sparku (Ultralytics 8.4.225, vyhodnocení na PC s 8.3.197) zasekával ve fázi
predikce po třech bězích model.val(). Tady se proto nejdřív počítají falešné poplachy (Sohas negativa, RWF val)
a až potom mAP; každý model ve vlastním procesu. Výsledky jsou ve stejném formátu jako v4_eval.json.

    python eval_v5.py --tag v5 --weights runs/weapons/med_domain_adapt_frozen_v5/weights/last.pt
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import cv2

import eval_v4 as E

HERE = Path(__file__).resolve().parent


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    ap.add_argument("--weights", required=True)
    ap.add_argument("--val-yaml", default=str(HERE / "datasets/med_finetune_v4a/data.yaml"))
    ap.add_argument("--val5-yaml", default=str(HERE / "datasets/med_finetune_v5/data.yaml"))
    ap.add_argument("--out", default=str(HERE / "v5_eval.json"))
    a = ap.parse_args()
    from ultralytics import YOLO
    t0 = time.time()
    m = YOLO(a.weights)
    r = {"weights": a.weights}
    neg = [l for l in (E.SOHAS_T / "negatives.txt").read_text().split() if l]
    hit = {c: 0 for c in E.NAMES}
    anyhit = 0
    for f in neg:
        s = E.fires(m, str(E.SOHAS_T / "images" / f))
        anyhit += bool(s)
        for c in s:
            hit[E.NAMES[c]] += 1
    r["sohas_neg_fp"] = {"n": len(neg), "any": anyhit / len(neg), **{k: v / len(neg) for k, v in hit.items()}}
    print(f"sohas neg {time.time() - t0:.0f} s", flush=True)
    for split in ("NonFight", "Fight"):
        vids = sorted((E.RWF_VAL / split).glob("*.avi"))
        v1 = v5 = 0
        cls_v = {c: 0 for c in E.NAMES}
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
                    s = E.fires(m, img)
                    n += bool(s)
                    seen |= s
                i += 1
            cap.release()
            v1 += n >= 1
            v5 += n >= 5
            for c in seen:
                cls_v[E.NAMES[c]] += 1
        r[f"rwf_val_{split}"] = {"videos": len(vids), "ge1_frame": v1 / len(vids), "ge5_frames": v5 / len(vids),
                                 **{f"videos_{k}": v / len(vids) for k, v in cls_v.items()}}
        print(f"rwf {split} {time.time() - t0:.0f} s", flush=True)
    m = YOLO(a.weights)
    r["val"] = E.val_ap(m, Path(a.val_yaml), "val")
    r["val_v5"] = E.val_ap(m, Path(a.val5_yaml), "val")
    r["wm_test"] = E.val_ap(m, HERE / "datasets/weapons_merged/data_local.yaml", "test")
    r["sohas_test"] = E.val_ap(m, E.SOHAS_T / "data.yaml", "val")
    out = Path(a.out)
    res = json.loads(out.read_text()) if out.exists() else {}
    res[a.tag] = r
    out.write_text(json.dumps(res, indent=1))
    print(a.tag, json.dumps(r, indent=1), f"{time.time() - t0:.0f} s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
