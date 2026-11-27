"""
Úloha 1 (MED): vliv zrcadlení obrazu při testu (TTA) – stejné vyhodnocení jako med_postprocess.py.

Vstup: nový běh med_video.py --tta (seedy 0, 1 v med_video_results_tta.json, seed 2 v med_video_results_tta_s2.json).
Modely jsou přetrénované znovu (jiný běh než med_video_results*.json), proto se TTA srovnává jen uvnitř tohoto běhu:
prob = původní klip, prob_flip = vodorovně zrcadlený klip, TTA = průměr obou.
Varianty pevně předem (hlavní = soubor 3 seedů + TTA + vyhlazení 2 s, středové ±5 vzorků):
  jednotlivé modely, jednotlivé + TTA, soubor, soubor + TTA, soubor + vyhlazení, soubor + TTA + vyhlazení.
Pro citlivost (nevybírá se): soubor všech 6 modelů (3 staré + 3 nové, bez TTA i s TTA u nových) + vyhlazení.

Použití:
    python med_postprocess_tta.py      # -> med_postprocess_tta_results.json
"""
import json

import numpy as np

import med_postprocess as PP
import med_train as MT

FILES = ['med_video_results_tta.json', 'med_video_results_tta_s2.json']


def main():
    runs = [r for f in FILES for r in json.load(open(f, encoding='utf-8'))['runs']]
    ids = [tuple(i) for i in runs[0]['pred']['ids']]
    assert all([tuple(i) for i in r['pred']['ids']] == ids for r in runs)
    P = {r['seed']: np.array(r['pred']['prob']) for r in runs}
    F = {r['seed']: np.array(r['pred']['prob_flip']) for r in runs}
    T = {s: (P[s] + F[s]) / 2 for s in P}
    seeds = sorted(P)
    lab = {v: np.array([MT.MED_TO_CLS.get(int(l), -1) for l in np.load(f'med_features/{v:03d}.npz')['label']])
           for v in {v for v, _ in ids}}
    y = np.array([lab[v][k] for v, k in ids])
    res = {'seeds': seeds, 'variants': {}}

    def report(name, probs):
        rs = [MT.evaluate(y, p) for p in probs]
        s = PP.summ(rs)
        f1 = ', '.join(f'{c[:4]} {np.mean([r["f1"][c] for r in rs]):.3f}' for c in MT.CLASSES)
        res['variants'][name] = {'summary': s, 'f1': {c: float(np.mean([r['f1'][c] for r in rs])) for c in MT.CLASSES}}
        print(f'{name:36s} tř.acc {s["mean_class_acc"]["mean"]:.3f} ± {s["mean_class_acc"]["std"]:.3f}  '
              f'macro-F1 {s["macro_f1"]["mean"]:.3f}  acc {s["acc"]["mean"]:.3f}  AUC {s["abnormal_auc"]["mean"]:.3f}  '
              f'F1 {f1}', flush=True)

    sm = lambda p: PP.smooth(ids, p, *PP.MAIN)
    ens, ens_t = np.mean([P[s] for s in seeds], 0), np.mean([T[s] for s in seeds], 0)
    report('jednotlivé modely', [P[s] for s in seeds])
    report('jednotlivé + TTA', [T[s] for s in seeds])
    report('jednotlivé + vyhlazení', [sm(P[s]) for s in seeds])
    report('jednotlivé + TTA + vyhlazení', [sm(T[s]) for s in seeds])
    report('soubor 3 seedů', [ens])
    report('soubor + TTA', [ens_t])
    report('soubor + vyhlazení 2 s', [sm(ens)])
    report('soubor + TTA + vyhlazení 2 s (hlavní)', [sm(ens_t)])

    print('citlivost (nevybírá se): 6 modelů (3 z původního běhu + 3 nové)')
    _, P0 = PP.load()
    old = np.mean([P0[s] for s in sorted(P0)], 0)
    report('  6 modelů + vyhlazení', [sm((old + ens) / 2)])
    report('  6 modelů (nové s TTA) + vyhlazení', [sm((old + ens_t) / 2)])
    fold5 = set(MT.FOLDS[4])
    m = np.array([v in fold5 for v, _ in ids])
    print(f'fold 5: jednotlivé {np.mean([MT.evaluate(y[m], P[s][m])["mean_class_acc"] for s in seeds]):.3f}, '
          f'hlavní {MT.evaluate(y[m], sm(ens_t)[m])["mean_class_acc"]:.3f}')
    with open('med_postprocess_tta_results.json', 'w', encoding='utf-8') as f:
        json.dump(res, f, indent=1, ensure_ascii=False)


if __name__ == '__main__':
    main()
