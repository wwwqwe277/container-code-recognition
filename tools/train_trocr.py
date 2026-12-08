#!/usr/bin/env python
"""Fine-tune TrOCR (printed) on the container-code crops.

The from-scratch eleven-slot recogniser plateaus around 86.8% on unseen container
numbers; a model pre-trained on millions of printed text lines should carry much
better glyph features into this small dataset.  TrOCR is used directly with its
sentencepiece vocabulary (the transformers tokenizer wrapper cannot load this
checkpoint under transformers 5.x, so the sub-word model is driven by sentencepiece
itself).

Usage::

    python tools/train_trocr.py --epochs 12 --batch-size 8 --lr 5e-5
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

BASE = PROJECT_ROOT / "data/derived/rec"
SPM_PATH = Path(
    "_hf_home/hub/models--microsoft--trocr-small-printed/snapshots/04e994ab854b0089d4929f48c2b4dbe2ce78a340/sentencepiece.bpe.model"
)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", default=str(BASE / "manifest_train_aug.jsonl"))
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--lr", type=float, default=5e-5)
    parser.add_argument("--out", default=str(PROJECT_ROOT / "models/trocr_container"))
    parser.add_argument("--max-crops", type=int, default=0)
    return parser.parse_args(argv)


def _load_manifest_crops(manifest: Path, base: Path) -> tuple[np.ndarray, list[str]]:
    """Read the crops referenced by a manifest without enforcing a fixed geometry."""
    import cv2

    pictures: list[np.ndarray] = []
    labels: list[str] = []
    for line in manifest.open(encoding="utf-8"):
        row = json.loads(line)
        gray = cv2.imread(str(base / row["crop"]), cv2.IMREAD_GRAYSCALE)
        if gray is None:
            continue
        rotation = int(row.get("rotation", 0) or 0)
        if rotation < 0:
            # Orientation unknown: feeding an upside-down strip with an upright label
            # teaches the wrong thing, so those rows are dropped.
            continue
        if rotation == 2:
            gray = np.rot90(gray, 2)
        elif rotation == 1:
            gray = np.rot90(gray, 3)
        elif rotation == 3:
            gray = np.rot90(gray, 1)
        pictures.append(gray)
        labels.append(str(row["text"]))
    return np.array(pictures, dtype=np.uint8)[:, None], labels


def main(argv: list[str] | None = None) -> int:
    """Fine-tune and save the model."""
    args = parse_args(argv)
    import sentencepiece as spm
    import torch
    from transformers import VisionEncoderDecoderModel

    sp = spm.SentencePieceProcessor(model_file=str(SPM_PATH))
    images, texts = _load_manifest_crops(Path(args.manifest), BASE)
    if args.max_crops:
        images, texts = images[: args.max_crops], texts[: args.max_crops]

    # Deterministic split: every seventh crop is held out for monitoring.  The
    # reported numbers all come from the separate validation split.
    # Restrict the decoder to the container-code alphabet.  A free-form 50k
    # sentencepiece vocabulary spends its probability mass on irrelevant tokens and
    # converges far too slowly on 2k crops; masking it to 36 characters plus the
    # end-of-sequence token turns the task into a pure glyph reading problem.
    alphabet_ids = sorted(
        {int(i) for i in sp.encode("ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789", out_type=int)}
    )
    allowed_ids = torch.tensor(
        alphabet_ids + [sp.eos_id()],
        dtype=torch.long,
        device="cuda" if torch.cuda.is_available() else "cpu",
    )

    index = np.arange(len(images))
    holdout = index % 7 == 0
    train_idx, hold_idx = index[~holdout], index[holdout]

    model = VisionEncoderDecoderModel.from_pretrained("microsoft/trocr-small-printed")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(device)
    model.config.decoder_start_token_id = sp.bos_id()
    model.config.eos_token_id = sp.eos_id()
    model.config.pad_token_id = sp.eos_id()
    model.generation_config.max_length = 24
    model.generation_config.num_beams = 1
    model.generation_config.early_stopping = False

    def prepare(rows: np.ndarray) -> torch.Tensor:
        batch = []
        for row in rows:
            array = row[0] if row.ndim == 3 else row
            if array.ndim == 2:
                array = np.repeat(array[:, :, None], 3, axis=2)
            tensor = torch.from_numpy(
                np.ascontiguousarray(array.transpose(2, 0, 1), dtype=np.float32)
            )
            tensor = torch.nn.functional.interpolate(
                tensor[None], size=(384, 384), mode="bilinear", align_corners=False
            )[0]
            batch.append((tensor / 255.0 - 0.5) / 0.5)
        return torch.stack(batch).to(device)

    # Use the same tokenisation for the labels and for the generation mask:
    # ``piece_to_id`` returns the bare character id while ``encode`` returns the
    # word-initial ``▁`` form, and mixing the two makes every label fall outside
    # the allowed set.
    char_ids = {
        ch: sp.encode(ch, out_type=int)[0] for ch in "ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789"
    }
    unknown = {ch for ch, idx in char_ids.items() if idx in (0, 1, 2, sp.unk_id())}
    if unknown:
        print(f"warning: characters without a dedicated token: {sorted(unknown)}")

    def encode_targets(batch_texts: list[str]) -> torch.Tensor:
        # One token per character: the sentencepiece model merges characters into
        # multi-character pieces, which would put ids outside the masked alphabet.
        sequences = [[char_ids[ch] for ch in text] + [sp.eos_id()] for text in batch_texts]
        width = max(len(seq) for seq in sequences)
        padded = [seq + [-100] * (width - len(seq)) for seq in sequences]
        return torch.tensor(padded, dtype=torch.long, device=device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    batch_size = args.batch_size
    history: list[dict[str, float]] = []

    from transformers import LogitsProcessor, LogitsProcessorList

    class AlphabetMask(LogitsProcessor):
        """Zero out every token outside the container-code alphabet."""

        def __call__(self, input_ids: torch.Tensor, scores: torch.Tensor) -> torch.Tensor:
            """Apply the mask."""
            masked = torch.full_like(scores, float("-inf"))
            masked[:, allowed_ids] = scores[:, allowed_ids]
            return masked

    processors = LogitsProcessorList([AlphabetMask()])

    def evaluate(rows: np.ndarray) -> float:
        model.eval()
        correct = 0
        with torch.no_grad():
            for start in range(0, len(rows), batch_size):
                chunk = images[rows[start : start + batch_size]]
                pixels = prepare(chunk)
                generated = model.generate(
                    pixels, max_length=14, num_beams=1, logits_processor=processors
                )
                for offset, sequence in enumerate(generated):
                    predicted = sp.decode(
                        [int(t) for t in sequence if int(t) not in (sp.bos_id(), sp.eos_id(), 0)]
                    )
                    expected = texts[int(rows[start + offset])]
                    correct += int(predicted.strip() == expected)
        model.train()
        return correct / max(1, len(rows))

    model.train()
    started = time.perf_counter()
    for epoch in range(1, args.epochs + 1):
        order = np.random.default_rng(epoch).permutation(train_idx)
        total = 0.0
        batches = 0
        for start in range(0, len(order), batch_size):
            chunk = images[order[start : start + batch_size]]
            pixel_values = prepare(chunk)
            labels = encode_targets([texts[i] for i in order[start : start + batch_size]])
            outputs = model(pixel_values=pixel_values, labels=labels)
            # The decoder is shifted internally, so logits[:, t] predicts
            # labels[:, t + 1].  Compare them on the same footing.
            logits = outputs.logits[:, :-1]
            shifted = labels[:, 1:]
            restricted = logits[..., allowed_ids]
            target = torch.where(
                shifted >= 0,
                torch.searchsorted(allowed_ids, shifted.clamp(min=0)),
                torch.full_like(shifted, -100),
            )
            loss = torch.nn.functional.cross_entropy(
                restricted.reshape(-1, restricted.shape[-1]), target.reshape(-1), ignore_index=-100
            )
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            total += float(loss.detach())
            batches += 1
        accuracy = evaluate(hold_idx[:120])
        history.append(
            {
                "epoch": epoch,
                "loss": round(total / max(1, batches), 4),
                "holdout": round(accuracy, 4),
            }
        )
        print(
            f"epoch {epoch:3d} loss {total / max(1, batches):.4f} holdout {accuracy:.4f} "
            f"({time.perf_counter() - started:.0f}s)",
            flush=True,
        )

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(out)
    (out / "training_history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
    shutil_copy = Path(
        "_hf_home/hub/models--microsoft--trocr-small-printed/snapshots/04e994ab854b0089d4929f48c2b4dbe2ce78a340/sentencepiece.bpe.model"
    )
    (out / "sentencepiece.bpe.model").write_bytes(shutil_copy.read_bytes())
    print(f"saved {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
