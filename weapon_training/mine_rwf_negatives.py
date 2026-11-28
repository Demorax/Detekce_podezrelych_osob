#!/usr/bin/env python3
"""Těžká negativa z RWF-2000 (train): framy, kde nasazený detektor zbraní v2 hlásí zbraň, ač tam žádná není.

Motivace: na videích RWF-2000 (blízké kamery) dává v2 falešné poplachy, které v datech z MED nebyly:
mobil / peněženka v ruce -> gun, tankovací pistole -> gun, končetiny ve rvačce -> melee.
Na rozdíl od mine_hard_negatives.py (jen MED, jen melee) se tu hledají všechny tři třídy,
s prahy nasazenými v pipeline (suspicious_detector.WEAPON_CONF_PER_CLASS).

Zdroj: jen TRAIN split RWF-2000. Val split zůstává nedotčený pro vyhodnocení (demo test rwf_eval20).
  * NonFight: bez rvačky, zbraně se v nich prakticky nevyskytují -> kandidáti na negativa,
  * Fight: rvačky (končetiny -> melee); ve rvačkách se zbraň vyskytnout MŮŽE, proto se ukládají
    zvlášť a před použitím se musí zkontrolovat (náhled crops/).
Frame se bere v nativním rozlišení (RWF 320x240 až 1280x720; detektor si ho škáluje na imgsz 960
stejně jako v pipeline), bez 4x zvětšení používaného u MED.

Z každého videa nejvýš --per-video framů, od sebe aspoň --min-gap s (nejjistější chyby první).

Výstup <out>/<split>/{images,labels,crops}/ + manifest.json (zdroj, frame, třída, conf, box).
Použití:
    python weapon_training/mine_rwf_negatives.py --out weapon_training/annotate_neg_rwf
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
RWF = ROOT / "data/RWF-2000/videos/train"
WEIGHTS = ROOT / "models/weapon_detection_yolo11l_med_v2/best.pt"
NAMES = {0: "gun", 1: "knife", 2: "melee"}
THR = {"gun": 0.35, "knife": 0.30, "melee": 0.20}   # = suspicious_detector.WEAPON_CONF_PER_CLASS
SAMPLE_FPS = 5


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(HERE / "annotate_neg_rwf"))
    ap.add_argument("--splits", nargs="+", default=["NonFight", "Fight"])
    ap.add_argument("--per-video", type=int, default=2)
    ap.add_argument("--min-gap", type=float, default=1.5)
    ap.add_argument("--device", default="0")
    a = ap.parse_args()

    from ultralytics import YOLO
    model = YOLO(str(WEIGHTS))
    out = Path(a.out)
    manifest, stats = [], {}
    for split in a.splits:
        for sub in ("images", "labels", "crops"):
            (out / split / sub).mkdir(parents=True, exist_ok=True)
        vids = sorted(RWF.joinpath(split).glob("*.avi"))
        n_fp_videos = 0
        for k, vp in enumerate(vids):
            cap = cv2.VideoCapture(str(vp))
            fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
            step = max(1, int(round(fps / SAMPLE_FPS)))
            cands, idx = [], 0
            while True:
                ok, img = cap.read()
                if not ok:
                    break
                if idx % step == 0:
                    r = model.predict(img, conf=min(THR.values()), imgsz=960, device=a.device, verbose=False)[0]
                    dets = [(NAMES[int(b.cls[0])], float(b.conf[0]), b.xyxy[0].tolist()) for b in r.boxes]
                    dets = [d for d in dets if d[1] >= THR[d[0]]]
                    if dets:
                        cands.append((max(d[1] for d in dets), idx, img, dets))
                idx += 1
            cap.release()
            picked = []
            for c in sorted(cands, key=lambda x: -x[0]):
                if len(picked) >= a.per_video:
                    break
                if all(abs(c[1] - p[1]) / fps >= a.min_gap for p in picked):
                    picked.append(c)
            n_fp_videos += bool(cands)
            for conf, i, img, dets in picked:
                stem = f"rwf_{split}_{vp.stem}_{i:04d}"
                cv2.imwrite(str(out / split / "images" / f"{stem}.jpg"), img, [cv2.IMWRITE_JPEG_QUALITY, 95])
                (out / split / "labels" / f"{stem}.txt").write_text("")
                lab, cf, (x1, y1, x2, y2) = max(dets, key=lambda d: d[1])
                h, w = img.shape[:2]
                pad = 40
                crop = img[max(0, int(y1) - pad):min(h, int(y2) + pad), max(0, int(x1) - pad):min(w, int(x2) + pad)].copy()
                cv2.imwrite(str(out / split / "crops" / f"{stem}_{lab}_{cf:.2f}.jpg"), crop)
                manifest.append({"stem": stem, "split": split, "video": vp.name, "src_frame": i,
                                 "dets": [{"label": l, "conf": round(c, 3), "box": [round(v, 1) for v in b]}
                                          for l, c, b in dets]})
            if (k + 1) % 100 == 0:
                print(f"  {split}: {k + 1}/{len(vids)} videí, s falešnou detekcí {n_fp_videos}", flush=True)
        stats[split] = {"videos": len(vids), "videos_with_fp": n_fp_videos,
                        "frames_saved": sum(m["split"] == split for m in manifest)}
        print(f"{split}: {stats[split]}", flush=True)
    by_label = {}
    for m in manifest:
        l = max(m["dets"], key=lambda d: d["conf"])["label"]
        by_label[f'{m["split"]}/{l}'] = by_label.get(f'{m["split"]}/{l}', 0) + 1
    (out / "classes.txt").write_text("gun\nknife\nmelee\n")
    (out / "manifest.json").write_text(json.dumps({"weights": str(WEIGHTS.relative_to(ROOT)), "thresholds": THR,
                                                   "stats": stats, "by_label": by_label, "frames": manifest}, indent=1))
    print("podle třídy:", by_label)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
