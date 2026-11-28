#!/usr/bin/env python3
"""Dataset v4 = dataset v2 (med_finetune_v2) + těžká negativa z RWF-2000 + Sohas (negativa i zbraně).

Motivace: v2 na blízkých kamerách (RWF-2000) hlásí `gun` na autech, stolech, rukou, mobilech a peněženkách
(mine_rwf_negatives.py: falešná detekce v 38 % normálních trénovacích videí RWF). v3 ukázal, že samotná
negativa snižují jistotu i na skutečných zbraních, proto se k negativům přidávají i skutečné pistole a nože.

Přidává se do TRAIN:
  * RWF-2000 train/NonFight: snímky, kde v2 hlásil gun nebo knife (prázdné labely).
    Snímky s melee a celý Fight split se NEpoužívají – obsahují i skutečné tyče a nože (kontrola výřezů).
  * Sohas train (Pérez-Hernández a kol. 2020, CC BY-SA 4.0):
      - --sohas-neg obrázků jen s mobilem / peněženkou / bankovkou / kartou, prázdné labely
        (rovnoměrně z těchto 4 tříd),
      - --sohas-pos obrázků se zbraní: pistol -> gun, knife -> knife; boxy ostatních tříd se vynechají
        (mobil apod. v témže obrázku je pak pozadí, což je správně).
  * --med-oversample N: pozitivní MED framy (melee, v v2 jen 26) se zopakují N× – v3 ukázal, že přidaná
    negativa snižují jistotu na melee, a v4 má negativ ještě víc.

Validace (výběr varianty, NE test): validace v2 (MED 001/002/004) + VAL_ORIG obrázků z weapons_merged/val
(hlídá zapomínání gun/knife/melee) + 20 % RWF negativ (po videích) + VAL_SOHAS negativ a VAL_SOHAS zbraní
ze Sohas train, které nejsou v tréninku. Testy (MED 005, Sohas test, RWF val, weapons_merged test) se nepoužijí.

Použití:
    python build_v4_dataset.py --out datasets/med_finetune_v4a
    python build_v4_dataset.py --out datasets/med_finetune_v4b --med-oversample 4
"""
from __future__ import annotations

import argparse
import json
import random
import shutil
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
V2 = HERE / "datasets/med_finetune_v2"
WM = HERE / "datasets/weapons_merged"
RWF_NEG = HERE / "annotate_neg_rwf"
SOHAS = ROOT / "data/Sohas_repo/Weapons and similar handled objects/Sohas_weapon-Detection-YOLOv5/obj_train_data"
SOHAS_NAMES = ["pistol", "smartphone", "knife", "monedero", "billete", "tarjeta"]
SOHAS_MAP = {0: 0, 2: 1}            # pistol -> gun, knife -> knife
SOHAS_NEG = {1, 3, 4, 5}
SEED = 0
VAL_ORIG = 300
VAL_SOHAS = 150
RWF_VAL_FRAC = 0.2
NL = chr(10)


def find_image(lbl: Path, img_dir: Path) -> Path | None:
    for ext in (".jpg", ".JPG", ".jpeg", ".png"):
        p = img_dir / (lbl.stem + ext)
        if p.exists():
            return p
    return None


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(HERE / "datasets/med_finetune_v4a"))
    ap.add_argument("--sohas-neg", type=int, default=600)
    ap.add_argument("--sohas-pos", type=int, default=600)
    ap.add_argument("--med-oversample", type=int, default=1)
    a = ap.parse_args()
    out = Path(a.out)
    if out.exists():
        raise SystemExit(f"{out} už existuje")
    rng = random.Random(SEED)
    stats = Counter()

    # 1) kopie v2 (train i val)
    for sp in ("train", "val"):
        for sub in ("images", "labels"):
            (out / sp / sub).mkdir(parents=True)
            for f in (V2 / sp / sub).iterdir():
                if f.suffix != ".cache":
                    shutil.copy2(f, out / sp / sub / f.name)
        stats[f"v2_{sp}"] = len(list((out / sp / "images").iterdir()))
    ti, tl = out / "train/images", out / "train/labels"
    vi, vl = out / "val/images", out / "val/labels"

    def put(img: Path, stem: str, label: str, val: bool) -> None:
        shutil.copy2(img, (vi if val else ti) / f"{stem}{img.suffix.lower()}")
        ((vl if val else tl) / f"{stem}.txt").write_text(label)

    # 1b) opakování pozitivních MED framů
    for k in range(1, a.med_oversample):
        for lab in sorted((V2 / "train/labels").glob("med_*.txt")):
            if lab.read_text().strip():
                put(find_image(lab, V2 / "train/images"), f"{lab.stem}_rep{k}", lab.read_text(), False)
                stats["med_pos_repeat"] += 1

    # 1c) validace: vzorek weapons_merged/val
    for lab in rng.sample(sorted((WM / "val/labels").glob("*.txt")), VAL_ORIG):
        img = find_image(lab, WM / "val/images")
        if img is not None:
            put(img, f"wmval_{lab.stem}", lab.read_text(), True)
            stats["val_orig"] += 1

    # 2) RWF NonFight gun/knife negativa, 20 % videí do validace
    man = json.loads((RWF_NEG / "manifest.json").read_text())
    nf = [m for m in man["frames"] if m["split"] == "NonFight"
          and max(m["dets"], key=lambda d: d["conf"])["label"] in ("gun", "knife")]
    vids = sorted({m["video"] for m in nf})
    rwf_val = set(random.Random(SEED + 1).sample(vids, int(len(vids) * RWF_VAL_FRAC)))
    for m in nf:
        v = m["video"] in rwf_val
        put(RWF_NEG / "NonFight/images" / f"{m['stem']}.jpg", m["stem"], "", v)
        stats["val_rwf_neg" if v else "rwf_neg"] += 1

    # 3) Sohas train
    neg_by_cls, pos = {c: [] for c in SOHAS_NEG}, []
    for lbl in sorted((SOHAS / "labels/train").glob("*.txt")):
        rows = [l.split() for l in lbl.read_text().splitlines() if l.strip()]
        cls = {int(r[0]) for r in rows}
        if cls & set(SOHAS_MAP):
            pos.append((lbl, rows))
        elif len(cls) == 1 and cls <= SOHAS_NEG:
            neg_by_cls[next(iter(cls))].append(lbl)
    per, vper = a.sohas_neg // len(SOHAS_NEG), VAL_SOHAS // len(SOHAS_NEG)
    for c, lst in neg_by_cls.items():
        for j, lbl in enumerate(rng.sample(lst, min(per + vper, len(lst)))):
            img = find_image(lbl, SOHAS / "images/train")
            if img is None:
                stats["sohas_missing_img"] += 1
                continue
            v = j < vper
            put(img, f"sohas_neg_{lbl.stem}", "", v)
            stats["val_sohas_neg" if v else f"sohas_neg_{SOHAS_NAMES[c]}"] += 1
    for j, (lbl, rows) in enumerate(rng.sample(pos, min(a.sohas_pos + VAL_SOHAS, len(pos)))):
        img = find_image(lbl, SOHAS / "images/train")
        if img is None:
            stats["sohas_missing_img"] += 1
            continue
        v = j < VAL_SOHAS
        keep = [" ".join([str(SOHAS_MAP[int(r[0])])] + r[1:5]) for r in rows if int(r[0]) in SOHAS_MAP]
        put(img, f"sohas_pos_{lbl.stem}", NL.join(keep) + NL, v)
        stats["val_sohas_pos" if v else "sohas_pos"] += 1
        if not v:
            for k in keep:
                stats[f"sohas_box_{['gun', 'knife'][int(k.split()[0])]}"] += 1

    (out / "data.yaml").write_text(f"path: {out.resolve().as_posix()}{NL}train: train/images{NL}val: val/images{NL}"
                                   f"nc: 3{NL}names:{NL}- gun{NL}- knife{NL}- melee{NL}")
    stats["train_total"] = len(list(ti.iterdir()))
    stats["val_total"] = len(list(vi.iterdir()))
    stats["train_empty_labels"] = sum(1 for f in tl.iterdir() if not f.read_text().strip())
    (out / "build_stats.json").write_text(json.dumps(dict(stats), indent=1))
    for k, v in sorted(stats.items()):
        print(f"{k:28s} {v}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
