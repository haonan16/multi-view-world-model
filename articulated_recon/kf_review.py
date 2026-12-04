"""Review sheet: per scene, the overlay row (view 0 and view 1) at keyframes 2, 4, 6 of the completed 3D video.
python kf_review.py <out.jpg> <names...>"""
import sys
from pathlib import Path
import numpy as np, imageio.v3 as iio, cv2
R = Path(__file__).resolve().parent / "results/real_v2"
rows = []
for n in sys.argv[2:]:
    v = iio.imread(R / f"kf_p_{n}_pred_s1.0r24" / "overlay3_interp_complete.mp4"); H = v.shape[1] // 3; W = v.shape[2]
    V = max(1, round(W / (H * 1.8)))
    tiles = [cv2.resize(v[k][H:2 * H, :W // V * 2], (2 * 200, 111)) for k in (24, 48, 72)]
    r = np.concatenate(tiles, 1); cv2.putText(r, n, (4, 14), 0, 0.45, (255, 255, 0), 1)
    rows.append(r)
iio.imwrite(sys.argv[1], np.concatenate(rows, 0), quality=80)
