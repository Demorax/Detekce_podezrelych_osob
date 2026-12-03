#!/usr/bin/env python3
"""Dataset v5 = dataset v4a + zkontrolované snímky z RWF-2000 train/Fight.

Detekce v2 na snímcích Fight (mine_rwf_negatives.py, 785 detekcí na 731 snímcích) prošla dvoukolovou kontrolou
(annotate_neg_rwf/review_fight/): 1. kolo Claude Opus nad výřezy (verdicts_claude.txt), 2. kolo Claude Fable nad
231 spornými s celým snímkem a sousedními snímky t-4 / t+4 a kontrola úplnosti pozitivních snímků
(verdicts_fable.txt). Výsledek verdicts_final.json: F = není zbraň, gun/knife/melee = zbraň,
X = nelze rozhodnout nebo jsou ve snímku další neoznačené zbraně (snímek se vyřadí), D = duplicitní box.

Do tréninku / validace (20 % videí, po videích) jdou:
  * snímky, kde jsou všechny detekce F  -> prázdný label (těžké negativum z rvačky),
  * snímky se zbraní a bez X            -> boxy detektoru s opravenou třídou.
Anotace jsou strojové (AI), ne lidské – v práci to uvádět; ruční kontrolní vzorek: review_fight_crops.py.

    python build_v5_dataset.py --out datasets/med_finetune_v5
"""
from __future__ import annotations

import argparse
import json
import random
import shutil
from collections import Counter
from pathlib import Path

import cv2

HERE = Path(__file__).resolve().parent
V4 = HERE / "datasets/med_finetune_v4a"
D = HERE / "annotate_neg_rwf"
R = D / "review_fight"
CLS = {"gun": 0, "knife": 1, "melee": 2}
VAL_FRAC = 0.2
SEED = 2
NL = chr(10)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(HERE / "datasets/med_finetune_v5"))
    a = ap.parse_args()
    out = Path(a.out)
    if out.exists():
        raise SystemExit(f"{out} už existuje")
    shutil.copytree(V4, out, ignore=shutil.ignore_patterns("*.cache"))
    items = json.loads((R / "items.json").read_text())
    final = {int(k): v for k, v in json.loads((R / "verdicts_final.json").read_text()).items()}
    video = {m["stem"]: m["video"] for m in json.loads((D / "manifest.json").read_text())["frames"]}
    frames: dict[str, list[int]] = {}
    for i, it in enumerate(items):
        frames.setdefault(it["stem"], []).append(i)
    vids = sorted({video[s] for s in frames})
    val_v = set(random.Random(SEED).sample(vids, int(len(vids) * VAL_FRAC)))
    st = Counter()
    for stem, ids in sorted(frames.items()):
        v = [final[i] for i in ids]
        if "X" in v:
            st["vyrazeno"] += 1
            continue
        img_p = D / "Fight/images" / f"{stem}.jpg"
        h, w = cv2.imread(str(img_p)).shape[:2]
        rows = []
        for i in ids:
            if final[i] in CLS:
                x1, y1, x2, y2 = items[i]["det"]["box"]
                rows.append(f"{CLS[final[i]]} {(x1 + x2) / 2 / w:.6f} {(y1 + y2) / 2 / h:.6f} "
                            f"{(x2 - x1) / w:.6f} {(y2 - y1) / h:.6f}")
                st[f"box_{final[i]}"] += 1
        sp = "val" if video[stem] in val_v else "train"
        shutil.copy2(img_p, out / sp / "images" / f"{stem}.jpg")
        (out / sp / "labels" / f"{stem}.txt").write_text(NL.join(rows) + (NL if rows else ""))
        st[f"{sp}_{'pos' if rows else 'neg'}"] += 1
    (out / "data.yaml").write_text(f"path: {out.resolve().as_posix()}{NL}train: train/images{NL}val: val/images{NL}"
                                   f"nc: 3{NL}names:{NL}- gun{NL}- knife{NL}- melee{NL}")
    st["train_total"] = len(list((out / "train/images").iterdir()))
    st["val_total"] = len(list((out / "val/images").iterdir()))
    (out / "build_stats_v5.json").write_text(json.dumps(dict(st), indent=1))
    for k, n in sorted(st.items()):
        print(f"{k:16s} {n}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
