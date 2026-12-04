"""Rank planner predictions for cherry-picking: task-completion judge (local Qwen2.5-VL-32B, same prompt as
scripts/rh20t/vlm_judge.py) on the prediction's first vs last keyframe, per camera view; plus the same score for the
ground truth (to drop episodes whose real final frame does not show the task clearly either).
python pool_judge.py <pool export dir> [...] --out ranking.json"""
import argparse, glob, json, sys
from pathlib import Path
import numpy as np, torch
from PIL import Image

sys.path.insert(0, "/n/lab_storage/ydu_lab/Lab/akiruga/ego_world_model/ego_world_model_clean")
from scripts.rh20t.vlm_judge import MODEL, PROMPT                            # noqa: E402

ap = argparse.ArgumentParser(); ap.add_argument("dirs", nargs="+"); ap.add_argument("--out", required=True)
a = ap.parse_args()
from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration
proc = AutoProcessor.from_pretrained(MODEL)
model = Qwen2_5_VLForConditionalGeneration.from_pretrained(MODEL, torch_dtype=torch.bfloat16, device_map="cuda").eval()
tok = proc.tokenizer
YES = [tok.encode(w, add_special_tokens=False)[0] for w in ("Yes", " Yes", "yes")]
NO = [tok.encode(w, add_special_tokens=False)[0] for w in ("No", " No", "no")]


@torch.no_grad()
def p_yes(first, last, task):
    msgs = [{"role": "user", "content": [{"type": "image"}, {"type": "image"}, {"type": "text", "text": PROMPT.format(task=task)}]}]
    text = proc.apply_chat_template(msgs, add_generation_prompt=True)
    inp = proc(text=[text], images=[first, last], return_tensors="pt").to("cuda")
    lg = model(**inp).logits[0, -1].float()
    return float(torch.sigmoid(torch.logsumexp(lg[YES], 0) - torch.logsumexp(lg[NO], 0)))
out = json.load(open(a.out)) if Path(a.out).exists() else {}
for root in a.dirs:
    for d in sorted(Path(root).glob("*")):
        if not (d / "meta.json").exists() or d.name in out:
            continue
        m = json.load(open(d / "meta.json")); task = m["instruction"].split("  [")[0]
        K = m["n_keyframes"]; V = m["n_views"]; r = {"episode": m["episode"], "task": task}
        for src in ("pred", "gt"):
            sc = []
            for v in range(V):
                f0 = Image.open(d / src / f"view{v}_key0.png").convert("RGB"); f1 = Image.open(d / src / f"view{v}_key{K - 1}.png").convert("RGB")
                sc.append(p_yes(f0, f1, task))
            r[src] = [round(float(x), 3) for x in sc]; r[src + "_mean"] = round(float(np.mean(sc)), 3)
        out[d.name] = r
        print(d.name, r["pred_mean"], r["gt_mean"], task[:60], flush=True)
        json.dump(out, open(a.out, "w"), indent=1)
