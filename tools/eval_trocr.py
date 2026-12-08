"""Score the fine-tuned TrOCR checkpoint on the validation crops."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, "src")
sys.path.insert(0, "tools")

import torch  # noqa: E402
import sentencepiece as spm  # noqa: E402
from transformers import VisionEncoderDecoderModel  # noqa: E402
from transformers import LogitsProcessor, LogitsProcessorList  # noqa: E402

from train_trocr import _load_manifest_crops  # noqa: E402

BASE = Path("data/derived/rec")
MODEL_DIR = Path(sys.argv[1] if len(sys.argv) > 1 else "models/trocr_v4")
SPM = MODEL_DIR / "sentencepiece.bpe.model"

sp = spm.SentencePieceProcessor(model_file=str(SPM))
model = VisionEncoderDecoderModel.from_pretrained(str(MODEL_DIR)).to("cuda").eval()
# TrOCR is a RoBERTa decoder: generation must start from </s> (id 2), not from <s>.
model.config.decoder_start_token_id = 2
model.generation_config.decoder_start_token_id = 2
model.generation_config.eos_token_id = 2
model.generation_config.pad_token_id = 2
alphabet = [sp.encode(ch, out_type=int)[0] for ch in "ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789"]
allowed = torch.tensor(alphabet + [sp.eos_id()], dtype=torch.long, device="cuda")


class AlphabetMask(LogitsProcessor):
    """Restrict generation to the alphabet."""

    def __call__(self, input_ids: torch.Tensor, scores: torch.Tensor) -> torch.Tensor:
        """Apply the mask."""
        masked = torch.full_like(scores, float("-inf"))
        masked[:, allowed] = scores[:, allowed]
        return masked


processors = LogitsProcessorList([AlphabetMask()])


def prepare(rows: np.ndarray) -> torch.Tensor:
    """Convert grayscale strips into the encoder input."""
    batch = []
    for row in rows:
        array = row[0] if row.ndim == 3 else row
        if array.ndim == 2:
            array = np.repeat(array[:, :, None], 3, axis=2)
        tensor = torch.from_numpy(np.ascontiguousarray(array.transpose(2, 0, 1), dtype=np.float32))
        tensor = torch.nn.functional.interpolate(
            tensor[None], size=(384, 384), mode="bilinear", align_corners=False
        )[0]
        batch.append((tensor / 255.0 - 0.5) / 0.5)
    return torch.stack(batch).to("cuda")


images, texts = _load_manifest_crops(BASE / "manifest_val_det.jsonl", BASE)
print(f"val crops {len(images)}")
correct = 0
samples: list[tuple[str, str]] = []
with torch.no_grad():
    for start in range(0, len(images), 16):
        chunk = images[start : start + 16]
        generated = model.generate(
            prepare(chunk), max_length=14, num_beams=1, logits_processor=processors
        )
        for offset, sequence in enumerate(generated):
            predicted = sp.decode(
                [int(t) for t in sequence if int(t) not in (sp.bos_id(), sp.eos_id(), 0)]
            ).replace(" ", "")
            expected = texts[start + offset]
            correct += int(predicted == expected)
            if len(samples) < 8:
                samples.append((expected, predicted))
print(f"trocr recognition accuracy {correct / len(images):.4f} ({correct}/{len(images)})")
for expected, predicted in samples:
    print(f"  gt={expected} pred={predicted}")
Path("reports/trocr_eval.json").write_text(
    json.dumps({"recognition_accuracy": round(correct / len(images), 4), "n": len(images)}),
    encoding="utf-8",
)
