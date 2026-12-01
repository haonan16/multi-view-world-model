"""write ann.json (SAM 3 prompts) for every results/kf work dir from results/kf/annotation.json:
end effector ('hand' for human demos, 'robot arm' otherwise) + target + destination; list the dirs needing SAM 3."""
import json
from pathlib import Path
import numpy as np
R = Path(__file__).resolve().parent / "results/kf"
A = json.load(open(R / "annotation.json"))
L = []
for d in sorted(R.glob("*_pred")) + sorted(R.glob("*_gt")):
    n = d.name.rsplit("_", 1)[0]
    if n not in A:
        continue
    m = json.load(open(d / "meta.json")); a = A[n]
    ee = "hand" if "human" in m["episode"] else "robot arm"
    pr = [ee, a["target"]] + ([a["dest"]] if a.get("dest") else [])
    json.dump({"prompts": pr, **a}, open(d / "ann.json", "w"))
    if (d / "sam3.npz").exists() and list(np.load(d / "sam3.npz")["prompts"]) != pr:
        (d / "sam3.npz").unlink()
    if not (d / "sam3.npz").exists():
        L.append(str(d))
(R.parent.parent / "logs/kf_sam_all.txt").write_text("\n".join(L) + "\n")
print(len(L), "dirs need SAM 3")
