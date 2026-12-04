"""Quick proxy: whole-string accuracy on the validation ground-truth crops."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, "src")

import numpy as np

from ccr.rec.data import load_crops
from ccr.rec.infer import SlotRecognizerRunner

BASE = Path("data/derived/rec")
images, texts = load_crops(BASE / "manifest_val.jsonl", BASE, apply_rotation=False)

for checkpoint in sys.argv[1:]:
    runner = SlotRecognizerRunner(checkpoint, "cuda")
    upright = tta = 0
    for index in range(len(images)):
        crop = images[index, 0]
        first = runner.recognize(crop)
        second = runner.recognize(np.rot90(crop, 2))
        chosen = second.text if second.score > first.score else first.text
        upright += int(first.text == texts[index])
        tta += int(chosen == texts[index])
    n = len(images)
    print(f"{checkpoint}: val GT-crop accuracy upright={upright / n:.3f} tta={tta / n:.3f}")
