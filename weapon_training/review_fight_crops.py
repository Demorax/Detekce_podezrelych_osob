#!/usr/bin/env python3
"""Ruční kontrola detekcí zbraní ze snímků RWF-2000 train/Fight (annotate_neg_rwf/Fight).

Claude prošel všech 785 detekcí (review_fight/verdicts_claude.txt): 554 označil jako jasně falešné,
231 jako skutečnou nebo možnou zbraň / nejisté. Tento nástroj ukáže člověku
  1) všech 231 nejistých / zbraní a
  2) náhodný kontrolní vzorek 40 detekcí, které Claude označil jako falešné (míra shody Claude vs. člověk).

Klávesy:  g = gun   k = knife   m = melee   f = falešná (není zbraň)   x = nevím (vyřadit snímek)
          r = překreslit box myší (Enter potvrdí) a pak zvolit třídu   b = zpět   q = uložit a konec
Ukládá průběžně do annotate_neg_rwf/review_fight/verdicts_user.json, lze kdykoli přerušit a pokračovat.

    python review_fight_crops.py
"""
from __future__ import annotations

import json
import random
import unicodedata
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
D = HERE / "annotate_neg_rwf"
R = D / "review_fight"
OUT = R / "verdicts_user.json"
N_CHECK = 40
KEYS = {ord("g"): "gun", ord("k"): "knife", ord("m"): "melee", ord("f"): "F", ord("x"): "X"}


def load_claude() -> dict[int, str]:
    v = {}
    for line in (R / "verdicts_claude.txt").read_text(encoding="utf8").splitlines():
        if line.strip() and not line.startswith("#"):
            p = line.split(maxsplit=2)
            v[int(p[0])] = p[1] + ("  " + p[2] if len(p) > 2 else "")
    return v


def main() -> int:
    items = json.loads((R / "items.json").read_text())
    claude = load_claude()
    false_ids = [i for i in range(len(items)) if i not in claude]
    check = sorted(random.Random(7).sample(false_ids, N_CHECK))
    queue = sorted(claude) + check
    res = json.loads(OUT.read_text()) if OUT.exists() else {}
    k = next((j for j, i in enumerate(queue) if str(i) not in res), len(queue))
    win = "kontrola zbrani (g/k/m/f/x, r=box, b=zpet, q=konec)"
    cv2.namedWindow(win, cv2.WINDOW_NORMAL)
    while 0 <= k < len(queue):
        i = queue[k]
        it = items[i]
        img = cv2.imread(str(D / "Fight/images" / f"{it['stem']}.jpg"))
        box = res.get(str(i), {}).get("box") or it["det"]["box"]
        S = 2.0
        big = cv2.resize(img, None, fx=S, fy=S, interpolation=cv2.INTER_CUBIC)
        x1, y1, x2, y2 = [int(c * S) for c in box]
        cv2.rectangle(big, (x1, y1), (x2, y2), (0, 255, 0), 2)
        x1, y1, x2, y2 = map(int, box)
        p = max(x2 - x1, y2 - y1, 30)
        crop = img[max(0, y1 - p):y2 + p, max(0, x1 - p):x2 + p]
        crop = cv2.resize(crop, (big.shape[0], big.shape[0]), interpolation=cv2.INTER_CUBIC)
        canvas = np.hstack([big, crop])
        sug = claude.get(i, "F (kontrolni vzorek)")
        done = res.get(str(i), {}).get("label", "-")
        txt = [f"{k + 1}/{len(queue)}  id {i}  detektor: {it['det']['label']} {it['det']['conf']:.2f}  "
               f"tvoje volba: {done}", unicodedata.normalize("NFKD", f"Claude: {sug}").encode("ascii", "ignore").decode()]
        bar = np.zeros((60, canvas.shape[1], 3), np.uint8)
        for j, t in enumerate(txt):
            cv2.putText(bar, t, (8, 24 + 28 * j), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 255), 2)
        cv2.imshow(win, np.vstack([bar, canvas]))
        key = cv2.waitKey(0) & 0xFF
        if key == ord("q"):
            break
        if key == ord("b"):
            k = max(0, k - 1)
            continue
        if key == ord("r"):
            sel = cv2.selectROI(win, cv2.resize(img, None, fx=S, fy=S), showCrosshair=False)
            if sel[2] > 0 and sel[3] > 0:
                bx, by, bw, bh = [c / S for c in sel]
                res.setdefault(str(i), {})["box"] = [bx, by, bx + bw, by + bh]
            continue
        if key in KEYS:
            e = res.setdefault(str(i), {})
            e["label"] = KEYS[key]
            e.setdefault("box", it["det"]["box"])
            e["claude"] = sug.split()[0]
            e["check_sample"] = i in check
            OUT.write_text(json.dumps(res, indent=0))
            k += 1
    cv2.destroyAllWindows()
    OUT.write_text(json.dumps(res, indent=0))
    n = sum(1 for i in queue if str(i) in res)
    chk = [res[str(i)]["label"] for i in check if str(i) in res]
    print(f"hotovo {n}/{len(queue)}; kontrolní vzorek: {sum(l == 'F' for l in chk)}/{len(chk)} souhlasí s Claude (F)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
