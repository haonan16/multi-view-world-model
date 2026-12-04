"""Gridded input frames for agent annotation (the real view 0 at keyframe 0, plus views 1-3 of the prediction at
keyframe 0 for targets not visible in view 0).   python pool_grid.py <export dir> <out.jpg> <names...>"""
import json, sys
from pathlib import Path
import numpy as np, imageio.v3 as iio, cv2
E_, out = Path(sys.argv[1]), sys.argv[2]
rows = []
for n in sys.argv[3:]:
    d = E_ / n; m = json.load(open(d / "meta.json")); V = m["n_views"]
    ims = []
    for v in range(V):
        im = iio.imread(d / "pred" / f"view{v}_key0.png")[..., :3].copy()
        for x in range(0, 576, 50):
            cv2.line(im, (x, 0), (x, 319), (255, 255, 255), 1); cv2.putText(im, str(x), (x + 2, 10), 0, 0.3, (255, 255, 0), 1)
        for y in range(0, 320, 50):
            cv2.line(im, (0, y), (575, y), (255, 255, 255), 1); cv2.putText(im, str(y), (2, y + 10), 0, 0.3, (255, 255, 0), 1)
        cv2.putText(im, f"v{v}", (530, 310), 0, 0.6, (255, 0, 0), 2)
        ims.append(im)
    while len(ims) < 4:
        ims.append(np.full_like(ims[0], 255))
    g = np.concatenate([np.concatenate(ims[:2], 1), np.concatenate(ims[2:], 1)], 0)
    lab = np.full((22, g.shape[1], 3), 255, np.uint8)
    cv2.putText(lab, f"{n}: {m['instruction'].split('  [')[0]}", (4, 16), 0, 0.5, (0, 0, 0), 1)
    rows.append(np.concatenate([lab, g], 0))
iio.imwrite(out, np.concatenate(rows, 0), quality=85)
