"""Contact sheets for cherry-picking: per sample one row = prediction view 0 at keyframes 0,2,4,6 + views 1-3 at the
last keyframe, instruction on top.   python pool_sheet.py <export dir> <out prefix> [names...]"""
import json, sys
from pathlib import Path
import numpy as np, imageio.v3 as iio, cv2
E_, out = Path(sys.argv[1]), sys.argv[2]
names = sys.argv[3:] or sorted([d.name for d in E_.iterdir() if (d / "meta.json").exists()], key=lambda s: int(s.rsplit("_", 1)[1]))
rows = []
for n in names:
    d = E_ / n; m = json.load(open(d / "meta.json")); K = m["n_keyframes"]; V = m["n_views"]
    ims = [iio.imread(d / "pred" / f"view0_key{k}.png")[..., :3] for k in (0, 2, 4, K - 1)] + \
          [iio.imread(d / "pred" / f"view{v}_key{K - 1}.png")[..., :3] for v in range(1, V)]
    r = np.concatenate([cv2.resize(x, (192, 107)) for x in ims], 1)
    lab = np.full((18, r.shape[1], 3), 255, np.uint8)
    cv2.putText(lab, f"{n} | {m['episode'][-32:]} | {m['instruction'].split('  [')[0][:80]}", (3, 13), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 0, 0), 1)
    row = np.concatenate([lab, r], 0); pad = np.full((row.shape[0], 1344 - row.shape[1], 3), 255, np.uint8)
    rows.append(np.concatenate([row, pad], 1) if row.shape[1] < 1344 else row)
for i in range(0, len(rows), 6):
    iio.imwrite(f"{out}_{i // 6}.jpg", np.concatenate(rows[i:i + 6], 0), quality=82)
print(len(rows), "rows")
