"""
Úloha 2: pokrytí osob – naše skelety po 2 snímcích vs. referenční AlphaPose (STG-NF), testovací sada ShanghaiTech.
Diagnostika k rozdílu 0,826 vs. 0,851 (viz STAV_PRACE.md): na snímcích s krokem 2 počítá osoby se skeletem a
osoby pokryté oknem T=12 (souvislá stopa 12 vzorků obsahující snímek), zvlášť normální/anomální snímky.
Použití:  python shanghai_coverage.py
"""
import json
import pickle
from pathlib import Path

import numpy as np

OUR, REF, T = Path('data/ShanghaiTech/skeletons_step2/testing'), Path('data/STG-NF/ShanghaiTech'), 12


def windows_cover(s, n):
    """s: seřazené indexy vzorků stopy; vrátí bool (n,) – vzorek pokryt aspoň jedním souvislým oknem T."""
    c = np.zeros(n, bool)
    for i in range(len(s) - T + 1):
        if s[i + T - 1] - s[i] == T - 1:
            c[s[i]:s[i] + T] = True
    return c


def main():
    rows = {'our': [], 'ref': []}
    for p in sorted(OUR.glob('*.pkl')):
        seq = p.stem
        gt = np.load(REF / 'gt' / 'test_frame_mask' / f'{seq}.npy')
        idx = np.arange(0, len(gt), 2)
        n = len(idx)
        lab = gt[idx]
        r = pickle.load(open(p, 'rb'))
        assert list(r['sampled_frame_indices']) == list(idx), seq
        persons = json.load(open(REF / 'pose' / 'test' / f'{seq}_alphapose_tracked_person.json', encoding='utf-8'))
        tracks = {'our': [np.asarray(t['frame_indices']) for t in r['person_tracks']],
                  'ref': [np.array(sorted(int(k) // 2 for k in pp if int(k) % 2 == 0)) for pp in persons.values()]}
        for src, trs in tracks.items():
            cnt, cov = np.zeros(n), np.zeros(n)
            for s in trs:
                s = s.astype(np.int64); s = s[s < n]
                cnt[s] += 1
                cov += windows_cover(s, n)
            rows[src].append((lab, cnt, cov))
    for src in ('our', 'ref'):
        lab = np.concatenate([a for a, _, _ in rows[src]])
        cnt = np.concatenate([b for _, b, _ in rows[src]])
        cov = np.concatenate([c for _, _, c in rows[src]])
        for name, m in (('normální', lab == 0), ('anomální', lab == 1)):
            print(f'{src} {name:9s}: osob/snímek {cnt[m].mean():.2f}, snímků bez osoby {np.mean(cnt[m] == 0):.3f}, '
                  f'osob v okně T=12 {cov[m].mean():.2f}, snímků bez okna {np.mean(cov[m] == 0):.3f}')


if __name__ == '__main__':
    main()
