import json, cv2, numpy as np
from pathlib import Path
R = Path('review_fight'); VID = Path('../../data/RWF-2000/videos/train/Fight')
items = json.loads((R/'items.json').read_text())
man = {x['stem']: x for x in json.loads(Path('manifest.json').read_text())['frames']}
ids = [int(l.split()[0]) for l in (R/'verdicts_claude.txt').read_text(encoding='utf8').splitlines() if l.strip() and not l.startswith('#')]
T = 300
def crop(img, box):
    H, W = img.shape[:2]; x1, y1, x2, y2 = map(int, box); p = max(x2-x1, y2-y1, 36)
    a, b = max(0, x1-p), max(0, y1-p); c = img[b:min(H, y2+p), a:min(W, x2+p)].copy()
    return cv2.resize(c, (T, T), interpolation=cv2.INTER_CUBIC)
rows = []
for i in ids:
    it = items[i]; m = man[it['stem']]; box = it['det']['box']
    img = cv2.imread(str(Path('Fight/images')/(it['stem']+'.jpg')))
    cap = cv2.VideoCapture(str(VID/m['video'])); nb = []
    for d in (-4, 4):
        cap.set(cv2.CAP_PROP_POS_FRAMES, max(0, m['src_frame']+d)); ok, f = cap.read()
        nb.append(crop(f, box) if ok else np.zeros((T, T, 3), np.uint8))
    cap.release()
    fr = img.copy(); x1, y1, x2, y2 = map(int, box); cv2.rectangle(fr, (x1, y1), (x2, y2), (0, 255, 0), 1)
    fr = cv2.resize(fr, (int(fr.shape[1]*T/fr.shape[0]), T))
    if fr.shape[1] > 440: fr = cv2.resize(fr, (440, T))
    fr = cv2.copyMakeBorder(fr, 0, 0, 0, 440-fr.shape[1], cv2.BORDER_CONSTANT)
    row = np.hstack([fr, nb[0], crop(img, box), nb[1]])
    cv2.rectangle(row, (0, 0), (170, 24), (0, 0, 0), -1)
    cv2.putText(row, f"{i} {it['det']['label'][0]} {it['det']['conf']:.2f}", (4, 18), 0, 0.6, (0, 255, 255), 2)
    for k, t in enumerate(('t-4', 't', 't+4')): cv2.putText(row, t, (440+k*T+4, T-8), 0, 0.5, (0, 255, 255), 1)
    rows.append(row)
for s in range(0, len(rows), 5):
    cv2.imwrite(str(R/'sheets2'/f'u{s//5:02d}.jpg'), np.vstack(rows[s:s+5]), [cv2.IMWRITE_JPEG_QUALITY, 88])
print(len(rows))
