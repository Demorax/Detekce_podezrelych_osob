"""
Úloha 1 (MED): dodatečné zpracování predikcí obrazového modelu (med_video.py) bez nového tréninku.

Vstup: predikce z křížové validace podle videí (5 foldů) pro seedy 0, 1, 2 (med_video_results.json,
med_video_results_s12.json), každý vzorek (5 snímků/s) s labelem. Nastavení pevně předem:
  - vyhlazení v čase: průměr pravděpodobností přes vzorky téhož videa v okně 2 s (±5 vzorků, středové).
    2 s = délka nejkratších anotovaných úseků (10. percentil délky úseku 3,8 s), takže vyhlazení nepřeteče
    přes typický úsek. Hlavní varianta; 1 s, 4 s a kauzální 2 s (jen minulost, pro online běh / demo) jen pro citlivost.
  - soubor modelů: průměr pravděpodobností tří seedů.
Metriky med_train.evaluate na všech 31 videích, jako dosud.

Použití:
    python med_postprocess.py        # -> med_postprocess_results.json
"""
import json

import numpy as np

import med_train as MT

FILES = ['med_video_results.json', 'med_video_results_s12.json']
MAIN = ('center', 5)
SENS = [('center', 2), ('center', 10), ('causal', 10)]


def load():
    runs = [r for f in FILES for r in json.load(open(f, encoding='utf-8'))['runs']]
    ids = [tuple(i) for i in runs[0]['pred']['ids']]
    assert all([tuple(i) for i in r['pred']['ids']] == ids for r in runs)
    return ids, {r['seed']: np.array(r['pred']['prob']) for r in runs}


def smooth(ids, prob, mode, w):
    """Průměr přes vzorky téhož videa s indexem k' v [k-w, k+w] (center) nebo [k-2w, k] (causal)."""
    out = np.empty_like(prob)
    by_v = {}
    for n, (v, k) in enumerate(ids):
        by_v.setdefault(v, []).append((k, n))
    for v, lst in by_v.items():
        ks = np.array([k for k, _ in lst]); ns = np.array([n for _, n in lst])
        for k, n in lst:
            lo, hi = (k - w, k + w) if mode == 'center' else (k - 2 * w, k)
            out[n] = prob[ns[(ks >= lo) & (ks <= hi)]].mean(0)
    return out


def summ(rs):
    keys = ['mean_class_acc', 'macro_f1', 'acc', 'abnormal_auc']
    return {k: {'mean': float(np.mean([r[k] for r in rs])), 'std': float(np.std([r[k] for r in rs]))} for k in keys}


def main():
    ids, P = load()
    # labely z med_features (stejně jako med_video.load)
    lab = {}
    for v in {v for v, _ in ids}:
        lab[v] = np.array([MT.MED_TO_CLS.get(int(l), -1) for l in np.load(f'med_features/{v:03d}.npz')['label']])
    y = np.array([lab[v][k] for v, k in ids])
    res = {'settings': {'main': MAIN, 'sensitivity': SENS}, 'variants': {}}

    def report(name, rs):
        s = summ(rs)
        f1 = ', '.join(f'{c[:4]} {np.mean([r["f1"][c] for r in rs]):.3f}' for c in MT.CLASSES)
        res['variants'][name] = {'summary': s, 'runs': rs}
        print(f'{name:34s} tř.acc {s["mean_class_acc"]["mean"]:.3f} ± {s["mean_class_acc"]["std"]:.3f}  '
              f'macro-F1 {s["macro_f1"]["mean"]:.3f}  acc {s["acc"]["mean"]:.3f}  AUC {s["abnormal_auc"]["mean"]:.3f}  '
              f'F1 {f1}')

    ens = np.mean([P[s] for s in sorted(P)], 0)
    report('jednotlivé modely (dosud)', [MT.evaluate(y, P[s]) for s in sorted(P)])
    report('soubor 3 seedů', [MT.evaluate(y, ens)])
    report(f'vyhlazení {MAIN[0]} ±{MAIN[1]} (2 s)', [MT.evaluate(y, smooth(ids, P[s], *MAIN)) for s in sorted(P)])
    report('soubor + vyhlazení 2 s', [MT.evaluate(y, smooth(ids, ens, *MAIN))])
    print('citlivost (nevybírá se):')
    for m, w in SENS:
        report(f'  vyhlazení {m} w={w}', [MT.evaluate(y, smooth(ids, P[s], m, w)) for s in sorted(P)])
    fold5 = set(MT.FOLDS[4])
    m = np.array([v in fold5 for v, _ in ids])
    for name, pr in [('fold 5 dosud', [P[s] for s in sorted(P)]),
                     ('fold 5 soubor + vyhlazení', [smooth(ids, ens, *MAIN)])]:
        print(f'{name}: tř.acc {np.mean([MT.evaluate(y[m], p[m])["mean_class_acc"] for p in pr]):.3f}')
    with open('med_postprocess_results.json', 'w', encoding='utf-8') as f:
        json.dump(res, f, indent=1, ensure_ascii=False)


if __name__ == '__main__':
    main()
