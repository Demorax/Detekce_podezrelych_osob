"""
Úloha 2 (ShanghaiTech): dodatečné zpracování našich skeletů po 2 snímcích (data/ShanghaiTech/skeletons_step2).

Při 5 snímcích/s byly naše skelety stejně dobré jako referenční AlphaPose skelety STG-NF (0,787 vs 0,788),
při 12 snímcích/s zůstává rozdíl 0,826 vs 0,844. Hypotéza: hustší vzorkování odhalí šum bodů mezi sousedními
snímky a přerušované stopy (tracker po 1–2 vynechaných vzorcích stopu nepřeruší, ale okno T=12 vyžaduje
souvislé vzorky, takže díra zahodí až 12 oken). Varianty pevně předem, vyhodnocení beze změny
(shanghai_stgnf.py, tok, hodnocení STG-NF, 3 seedy):
  P1  body s jistotou < 0,3 nahrazeny lineární interpolací v čase z jistých bodů téže stopy (souvislé úseky),
      pak x, y vyhlazeny gaussem sigma 1 vzorek v rámci souvislých úseků.
  P2  P1 + díry uvnitř stopy (<= 6 vzorků = 0,5 s) doplněny lineární interpolací (body i boxy) a spojení stop:
      stopa B začíná 1..6 vzorků po konci stopy A a střed prvního boxu B je od středu posledního boxu A dál
      nejvýš 0,5 × výška boxu A; párování hladově podle vzdálenosti, každá stopa nejvýš jeden předchůdce a následník.
Interpolované body dostanou jistotu 0 (tok i AE jistotu nepoužívají, jen x, y).

Použití:
    python shanghai_skeleton_postproc.py      # -> data/ShanghaiTech/skeletons_step2_P1, skeletons_step2_P2
"""
import pickle
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter1d

SRC = Path('data/ShanghaiTech/skeletons_step2')
CONF, SIGMA, MAX_GAP, DIST = 0.3, 1.0, 6, 0.5


def runs(fi):
    """Souvislé úseky indexů (start, end) v poli frame_indices."""
    br = np.where(np.diff(fi) != 1)[0]
    return list(zip(np.r_[0, br + 1], np.r_[br + 1, len(fi)]))


def clean(fi, sk):
    """P1 nad stopou: interpolace nejistých bodů a vyhlazení, po souvislých úsecích."""
    sk = sk.copy()
    for a, b in runs(fi):
        seg = sk[a:b]
        t = np.arange(b - a)
        for j in range(seg.shape[1]):
            ok = seg[:, j, 2] >= CONF
            if ok.sum() >= 2 and (~ok).any():
                for c in (0, 1):
                    seg[~ok, j, c] = np.interp(t[~ok], t[ok], seg[ok, j, c])
                seg[~ok, j, 2] = 0.0
        if b - a >= 3:
            seg[..., :2] = gaussian_filter1d(seg[..., :2], SIGMA, axis=0, mode='nearest')
        sk[a:b] = seg
    return sk


def fill(fi, sk, bb):
    """Doplní díry <= MAX_GAP lineární interpolací."""
    nf, ns, nb = [fi[0]], [sk[0]], [bb[0]]
    for i in range(1, len(fi)):
        g = fi[i] - fi[i - 1]
        if 1 < g <= MAX_GAP + 1:
            for s in range(1, g):
                w = s / g
                k = (1 - w) * sk[i - 1] + w * sk[i]
                k[:, 2] = 0.0
                nf.append(fi[i - 1] + s); ns.append(k); nb.append((1 - w) * bb[i - 1] + w * bb[i])
        nf.append(fi[i]); ns.append(sk[i]); nb.append(bb[i])
    return np.array(nf), np.array(ns, np.float32), np.array(nb, np.float32)


def stitch(tracks):
    """Spojí navazující stopy (viz P2), vrátí nový seznam stop."""
    cand = []
    for ia, A in enumerate(tracks):
        ea, ba = A['frame_indices'][-1], A['bboxes'][-1]
        ca, ha = (ba[:2] + ba[2:4]) / 2, ba[3] - ba[1]
        for ib, B in enumerate(tracks):
            g = B['frame_indices'][0] - ea
            if ia == ib or not 1 <= g <= MAX_GAP + 1:
                continue
            bb = B['bboxes'][0]
            d = np.linalg.norm((bb[:2] + bb[2:4]) / 2 - ca)
            if d <= DIST * ha:
                cand.append((d / max(ha, 1e-6), ia, ib))
    nxt, prv = {}, {}
    for _, ia, ib in sorted(cand):
        if ia not in nxt and ib not in prv:
            nxt[ia], prv[ib] = ib, ia
    out = []
    for i in range(len(tracks)):
        if i in prv:
            continue
        chain = [i]
        while chain[-1] in nxt:
            chain.append(nxt[chain[-1]])
        t = {k: tracks[chain[0]][k] for k in ('person_id',)}
        for k in ('frame_indices', 'skeletons', 'bboxes'):
            t[k] = np.concatenate([tracks[c][k] for c in chain])
        out.append(t)
    return out


def process(r, variant):
    tracks = []
    for tr in r['person_tracks']:
        fi = np.asarray(tr['frame_indices'])
        sk = np.asarray(tr['skeletons'], np.float32)
        bb = np.asarray(tr['bboxes'], np.float32)
        tracks.append({'person_id': tr['person_id'], 'frame_indices': fi, 'skeletons': sk, 'bboxes': bb})
    if variant == 'P2':
        tracks = stitch(tracks)
    for t in tracks:
        if variant == 'P2':
            t['frame_indices'], t['skeletons'], t['bboxes'] = fill(t['frame_indices'], t['skeletons'], t['bboxes'])
        t['skeletons'] = clean(t['frame_indices'], t['skeletons'])
        t['frame_indices'] = t['frame_indices'].tolist()
    return {**r, 'person_tracks': tracks}


def main():
    for variant in ('P1', 'P2'):
        dst = SRC.parent / f'{SRC.name}_{variant}'
        n_tr = n_in = 0
        for split in ('training', 'testing'):
            (dst / split).mkdir(parents=True, exist_ok=True)
            for p in sorted((SRC / split).glob('*.pkl')):
                with open(p, 'rb') as f:
                    r = pickle.load(f)
                o = process(r, variant)
                n_in += len(r['person_tracks']); n_tr += len(o['person_tracks'])
                with open(dst / split / p.name, 'wb') as f:
                    pickle.dump(o, f)
        print(f'{variant}: stop {n_in} -> {n_tr} -> {dst}', flush=True)


if __name__ == '__main__':
    main()
