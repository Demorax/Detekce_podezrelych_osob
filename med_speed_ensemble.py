"""
Úloha 1 (MED): rychlost hlavní varianty (soubor 3 modelů MViT-v2-S + zrcadlení) proti jednomu modelu.

Stejné podmínky jako dřívější měření MViT (bod 6 v STAV_PRACE.md): volná RTX 3090, vstup 16 x 224 x 224,
bf16 autocast, dávka 1 klip; váhy crowd_video.pt (pro čas na váhách nezáleží, 3 kopie = 3 modely souboru).
Varianty: 1 model; 1 model + zrcadlení (originál a zrcadlený klip v jedné dávce 2); 3 modely; 3 modely +
zrcadlení (každý model dávka 2). Vyhlazení v čase (průměr ±5 vzorků) je zanedbatelné a neměří se.
20 zahřívacích průchodů, pak 100 měřených; uvádí se medián a 90. percentil.

Použití:
    python med_speed_ensemble.py      # -> med_speed_ensemble.json
"""
import json
import time

import numpy as np
import torch
from torchvision.models.video import mvit_v2_s

DEV = 'cuda'
WARM, N = 20, 100


def load():
    c = torch.load('models/behavior/crowd_video.pt', map_location=DEV, weights_only=False)
    m = mvit_v2_s()
    m.head[-1] = torch.nn.Linear(m.head[-1].in_features, len(c['classes']))
    m.load_state_dict(c['state_dict'])
    return m.eval().to(DEV)


@torch.no_grad()
def run(models, x, flip):
    xb = torch.cat([x, x.flip(-1)]) if flip else x
    with torch.autocast('cuda', dtype=torch.bfloat16):
        p = [torch.softmax(m(xb).float(), 1).mean(0) for m in models]
    return torch.stack(p).mean(0)


def bench(models, flip):
    x = torch.randn(1, 3, 16, 224, 224, device=DEV)
    for _ in range(WARM):
        run(models, x, flip)
    torch.cuda.synchronize()
    t = []
    for _ in range(N):
        t0 = time.perf_counter()
        run(models, x, flip)
        torch.cuda.synchronize()
        t.append((time.perf_counter() - t0) * 1000)
    return {'median_ms': float(np.median(t)), 'p90_ms': float(np.percentile(t, 90))}


def main():
    models = [load() for _ in range(3)]
    res = {'gpu': torch.cuda.get_device_name(0), 'input': [1, 3, 16, 224, 224], 'dtype': 'bf16', 'variants': {}}
    for name, k, flip in [('1 model', 1, False), ('1 model + zrcadlení', 1, True),
                          ('soubor 3', 3, False), ('soubor 3 + zrcadlení', 3, True)]:
        r = bench(models[:k], flip)
        res['variants'][name] = r
        print(f'{name:24s} medián {r["median_ms"]:.1f} ms/klip, p90 {r["p90_ms"]:.1f} ms', flush=True)
    with open('med_speed_ensemble.json', 'w', encoding='utf-8') as f:
        json.dump(res, f, indent=1, ensure_ascii=False)


if __name__ == '__main__':
    main()
