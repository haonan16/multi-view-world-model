"""Compact annotation sheet: view 0 at keyframe 0 (the real input) with a 50 px grid, 2 samples per row.
python pool_grid0.py <export dir> <out prefix> <names...>   (8 samples per image)"""
import json, sys
from pathlib import Path
import numpy as np, imageio.v3 as iio, cv2
E_, out = Path(sys.argv[1]), sys.argv[2]
tiles = []
for n in sys.argv[3:]:
    d = E_ / n; m = json.load(open(d / "meta.json"))
    im = iio.imread(d / "pred" / "view0_key0.png")[..., :3].copy()
    for x in range(0, 576, 50):
        cv2.line(im, (x, 0), (x, 319), (255, 255, 255), 1); cv2.putText(im, str(x), (x + 2, 10), 0, 0.3, (255, 255, 0), 1)
    for y in range(0, 320, 50):
        cv2.line(im, (0, y), (575, y), (255, 255, 255), 1); cv2.putText(im, str(y), (2, y + 10), 0, 0.3, (255, 255, 0), 1)
    lab = np.full((20, 576, 3), 255, np.uint8)
    cv2.putText(lab, f"{n}: {m['instruction'].split('  [')[0][:70]}", (3, 14), 0, 0.42, (0, 0, 0), 1)
    tiles.append(np.concatenate([lab, im], 0))
for i in range(0, len(tiles), 8):
    t = tiles[i:i + 8]; t += [np.full_like(tiles[0], 255)] * (-len(t) % 2)
    iio.imwrite(f"{out}_{i // 8}.jpg", np.concatenate([np.concatenate(t[j:j + 2], 1) for j in range(0, len(t), 2)], 0), quality=85)
