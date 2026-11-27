"""Measure the REAL accuracy of the skin-type step on YOUR labelled photos, and pick the best W_FULL.

Put clear front-face photos (the more the better, 20+ per class) in:
    eval/oily/   eval/dry/   eval/normal/
Run:   python evaluate.py
"""
from pathlib import Path

import numpy as np

from core.analyzer import Analyzer, load_image, quality_check, skin_mask

CLASSES = ["oily", "dry", "normal"]
rows = []                                    # (truth, full, zone_avg or None)
an = Analyzer()
for truth in CLASSES:
    for f in sorted(Path("eval", truth).glob("*")):
        if f.suffix.lower() not in (".jpg", ".jpeg", ".png"):
            continue
        img = load_image(f)
        face, origin, box = an.detect_face(img)
        if face is None or not quality_check(face)[0]:
            print("skipped (no face / bad quality):", f.name)
            continue
        rel = (box[0] - origin[0], box[1] - origin[1], box[2], box[3])
        mask = skin_mask(face)
        if mask[rel[1]:rel[1] + rel[3], rel[0]:rel[0] + rel[2]].mean() < 0.30:
            mask = None
        sk = an.skin_analysis(face, rel, mask)
        rows.append((truth, sk["full"], sk["zavg"]))

if not rows:
    raise SystemExit("No images found in eval/oily, eval/dry, eval/normal")


def predict(full, zavg, w):
    d = {k: w * full[k] + (1 - w) * zavg[k] for k in full} if zavg else full
    return max(d, key=d.get)


print(f"\nImages used: {len(rows)}")
best = (0, 0.5)
for w in (0.0, 0.25, 0.5, 0.75, 1.0):
    acc = np.mean([predict(f, z, w) == t for t, f, z in rows]) * 100
    tag = "whole face only" if w == 1 else "zones only" if w == 0 else ""
    print(f"W_FULL={w:<4} accuracy {acc:5.1f}%  {tag}")
    if acc > best[0]:
        best = (acc, w)
print(f"\nBest: W_FULL = {best[1]}  ({best[0]:.1f}%)  -> set it in core/analyzer.py")

w = best[1]
print("\nConfusion (rows = truth, cols = predicted):", CLASSES)
for t in CLASSES:
    preds = [predict(f, z, w) for tt, f, z in rows if tt == t]
    print(t.ljust(7), [preds.count(c) for c in CLASSES])
