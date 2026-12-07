#!/usr/bin/env python
"""Train the eleven-slot recogniser on rectified ground-truth crops.

Usage::

    python tools/train_recognizer.py --epochs 200 --device cuda

The script holds out a small slice of the *training* split for monitoring and
never touches the validation split, which stays purely for reporting.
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

from ccr.charset import N_SLOTS  # noqa: E402
from ccr.config import MODEL_DIR, RECOGNIZER, RecognizerConfig, resolve_device  # noqa: E402
from ccr.rec.data import augment, load_crops  # noqa: E402
from ccr.rec.model import build_model, parameter_count  # noqa: E402


class CropDataset:
    """In-memory dataset of rectified crops with on-the-fly augmentation."""

    def __init__(
        self,
        images: np.ndarray,
        labels: np.ndarray,
        indices: np.ndarray,
        training: bool,
        seed: int = 0,
    ) -> None:
        self.images = images
        self.labels = labels
        self.indices = indices
        self.training = training
        self.seed = seed
        self.epoch = 0

    def __len__(self) -> int:
        """Return the number of samples."""
        return int(len(self.indices))

    def __getitem__(self, position: int) -> tuple[np.ndarray, np.ndarray]:
        """Return a ``(1, H, W)`` float32 crop and its 11 class indices."""
        index = int(self.indices[position])
        image = self.images[index, 0]
        if self.training:
            entropy = (self.seed + self.epoch * 1_000_003 + position * 7919) % (2**32)
            image = augment(image, np.random.default_rng(entropy))
        array = (image.astype(np.float32) - 127.5) / 64.0
        return array[None, :, :], self.labels[index]


class SynthDataset:
    """Synthetic strips rendered on demand, used to warm-start the recogniser."""

    def __init__(self, count: int, seed: int, width: int, height: int) -> None:
        self.count = int(count)
        self.seed = seed
        self.width = width
        self.height = height

    def __len__(self) -> int:
        """Return the number of synthetic samples."""
        return self.count

    def __getitem__(self, position: int) -> tuple[np.ndarray, np.ndarray]:
        """Render sample number ``position`` deterministically."""
        from ccr.charset import encode
        from ccr.synth import random_code, render_code

        rng = np.random.default_rng((self.seed * 7919 + position) % (2**32))
        code = random_code(rng)
        image = render_code(code, rng, self.width, self.height)
        array = (image.astype(np.float32) - 127.5) / 64.0
        return array[None, :, :], np.asarray(encode(code), dtype=np.int64)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--manifest", default=str(PROJECT_ROOT / "data/derived/rec/manifest_train.jsonl")
    )
    parser.add_argument("--derived", default=str(PROJECT_ROOT / "data/derived/rec"))
    parser.add_argument("--epochs", type=int, default=RECOGNIZER.epochs)
    parser.add_argument("--batch-size", type=int, default=RECOGNIZER.batch_size)
    parser.add_argument("--lr", type=float, default=RECOGNIZER.learning_rate)
    parser.add_argument("--weight-decay", type=float, default=RECOGNIZER.weight_decay)
    parser.add_argument("--holdout", type=float, default=0.12)
    parser.add_argument(
        "--group-holdout",
        action="store_true",
        help="keep every variant of the same target in the same split",
    )
    parser.add_argument(
        "--only-known",
        action="store_true",
        help="train only on crops whose orientation is already resolved",
    )
    parser.add_argument(
        "--synth",
        type=int,
        default=0,
        help="number of synthetic strips mixed into every epoch",
    )
    parser.add_argument(
        "--synth-only",
        action="store_true",
        help="stage 0: train on synthetic strips only",
    )
    parser.add_argument("--init-from", default=None, help="checkpoint to warm-start from")
    parser.add_argument(
        "--glyph-mix",
        type=int,
        default=0,
        help="composed-from-real-glyphs samples mixed into every epoch",
    )
    parser.add_argument("--glyph-bank", default=None, help="path to glyph_bank.npz")
    parser.add_argument(
        "--save-last",
        action="store_true",
        help=(
            "save the final epoch instead of the best holdout (use when the holdout "
            "cannot be trusted, e.g. when warm-starting from a model that already saw "
            "every training container number)"
        ),
    )
    parser.add_argument(
        "--backbone",
        choices=["slot", "pretrained", "resnet34"],
        default="slot",
        help="slot = from-scratch stem, pretrained = ImageNet ResNet-18 stem",
    )
    parser.add_argument("--device", default=None)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", default=str(MODEL_DIR / "recognizer.pt"))
    parser.add_argument("--tag", default="")
    return parser.parse_args(argv)


def split_indices(n: int, holdout: float, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(train_idx, holdout_idx)`` with a deterministic shuffle."""
    rng = np.random.default_rng(seed)
    order = rng.permutation(n)
    n_holdout = max(1, int(round(n * holdout)))
    return np.sort(order[n_holdout:]), np.sort(order[:n_holdout])


def grouped_split(groups: list[str], holdout: float, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Split by *group* so that no target appears in both halves.

    The doubled/tripled manifests contain several crops of the same container
    number region (ground-truth quad, detector quad, jittered variants).  A plain
    random split would put siblings in both halves and make the holdout score
    meaningless, which in turn makes "keep the best holdout" select a model that
    has simply memorised the training targets.
    """
    unique = sorted(set(groups))
    rng = np.random.default_rng(seed)
    shuffled = [unique[i] for i in rng.permutation(len(unique))]
    n_holdout = max(1, int(round(len(shuffled) * holdout)))
    holdout_groups = set(shuffled[:n_holdout])
    train_idx = [i for i, g in enumerate(groups) if g not in holdout_groups]
    holdout_idx = [i for i, g in enumerate(groups) if g in holdout_groups]
    return np.asarray(train_idx, dtype=np.int64), np.asarray(holdout_idx, dtype=np.int64)


def target_groups(rows: list[dict[str, object]]) -> list[str]:
    """Return one group id per manifest row, keyed by the container number.

    Grouping by the *string* rather than by target is what makes the holdout
    comparable to the validation split: the course protocol guarantees that no
    container number appears in two splits, and the same number shows up in many
    frames of a video.  Grouping by target would leak the number across the split
    and the holdout score would be meaningless.
    """
    return [str(row.get("text", "")) or str(row["crop"]) for row in rows]


def _manifest_rows(path: str | Path) -> list[dict[str, object]]:
    """Read the manifest rows in the same order as :func:`load_crops`."""
    rows: list[dict[str, object]] = []
    with Path(path).open(encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def _write_checkpoint(
    args: argparse.Namespace,
    model: object,
    model_config: dict[str, object],
    images: np.ndarray,
    best_accuracy: float,
    history: list[dict[str, float]],
) -> None:
    """Write the current weights so an interrupted run is never wasted."""
    import torch

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "state_dict": {
                key: value.detach().cpu().clone()
                for key, value in model.state_dict().items()  # type: ignore[attr-defined]
            },
            "model_config": model_config,
            "architecture": args.backbone,
            "height": int(images.shape[2]),
            "width": int(images.shape[3]),
            "mean": 127.5,
            "std": 64.0,
            "holdout_accuracy": best_accuracy,
            "history": history,
            "tag": args.tag + "-partial",
        },
        out_path,
    )


def main(argv: list[str] | None = None) -> int:
    """Train the recogniser and save the best checkpoint."""
    args = parse_args(argv)
    import torch
    from torch import nn
    from torch.utils.data import ConcatDataset, DataLoader

    device = resolve_device(args.device)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    config = RecognizerConfig()
    if args.synth_only:
        synth = SynthDataset(args.synth or 12000, args.seed, config.width, config.height)
        holdout_set = SynthDataset(
            max(256, len(synth) // 12), args.seed + 1, config.width, config.height
        )
        train_set = synth
        train_loader = DataLoader(
            train_set, batch_size=args.batch_size, shuffle=True, drop_last=False
        )
        print(f"synthetic warm-up: {len(synth)} strips, device={device}")
    else:
        images, texts = load_crops(args.manifest, args.derived)
        from ccr.rec.data import encode_labels

        labels = encode_labels(texts)
        if args.only_known:
            total = len(labels)
            keep = np.array(
                [
                    index
                    for index, row in enumerate(_manifest_rows(args.manifest))
                    if int(row.get("rotation", 0)) >= 0
                ],
                dtype=np.int64,
            )
            images = images[keep]
            labels = labels[keep]
            print(f"real training keeps {len(labels)}/{total} crops with a known orientation")
        print(f"loaded {len(images)} crops, device={device}")
        if args.group_holdout:
            groups = target_groups(_manifest_rows(args.manifest))
            train_idx, holdout_idx = grouped_split(groups, args.holdout, args.seed)
        else:
            train_idx, holdout_idx = split_indices(len(images), args.holdout, args.seed)
        real_train = CropDataset(images, labels, train_idx, training=True, seed=args.seed)
        holdout_set = CropDataset(images, labels, holdout_idx, training=False)
        extras: list[object] = []
        if args.synth:
            extras.append(SynthDataset(args.synth, args.seed + 1, config.width, config.height))
        if args.glyph_mix:
            bank_path = args.glyph_bank or (Path(args.derived) / "glyph_bank.npz")
            from ccr.rec.glyphmix import GlyphBank, GlyphMixDataset, GlyphMixer

            mixer = GlyphMixer(GlyphBank(bank_path), images)
            extras.append(GlyphMixDataset(mixer, args.glyph_mix, args.seed + 2))
            print(
                f"glyph bank coverage {mixer.bank.coverage:.1%}, "
                f"mixing {args.glyph_mix} composed codes per epoch"
            )
        train_set = ConcatDataset([real_train, *extras]) if extras else real_train
        train_loader = DataLoader(
            train_set, batch_size=args.batch_size, shuffle=True, drop_last=False
        )
    holdout_loader = DataLoader(holdout_set, batch_size=256, shuffle=False)

    if args.backbone in ("pretrained", "resnet34"):
        from ccr.rec.pretrained import build_pretrained_model

        model = build_pretrained_model(
            model_dim=128,
            encoder_layers=config.encoder_layers,
            decoder_layers=config.decoder_layers,
            heads=config.heads,
            dropout=config.dropout,
        ).to(device)
        model_config = dict(model.config)
    else:
        model = build_model(
            channels=config.channels,
            model_dim=128,
            encoder_layers=config.encoder_layers,
            decoder_layers=config.decoder_layers,
            heads=config.heads,
            dropout=config.dropout,
        ).to(device)
        model_config = {
            "channels": config.channels,
            "model_dim": 128,
            "encoder_layers": config.encoder_layers,
            "decoder_layers": config.decoder_layers,
            "heads": config.heads,
            "dropout": config.dropout,
        }
    if args.init_from:
        payload = torch.load(args.init_from, map_location=device, weights_only=False)
        model.load_state_dict(payload["state_dict"])
        print(f"warm-started from {args.init_from}")
    print(f"parameters: {parameter_count(model):,}")

    criterion = nn.CrossEntropyLoss(label_smoothing=config.label_smoothing)
    optimiser = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    total_steps = max(1, args.epochs * len(train_loader))
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimiser, max_lr=args.lr, total_steps=total_steps, pct_start=0.25
    )
    scaler = torch.amp.GradScaler(enabled=device == "cuda")

    best_accuracy = -1.0
    best_state: dict[str, object] | None = None
    started = time.time()
    history: list[dict[str, float]] = []
    epoch = 0
    for epoch in range(1, args.epochs + 1):
        if isinstance(train_set, CropDataset):
            train_set.epoch = epoch
        model.train()
        running = 0.0
        seen = 0
        for batch_images, batch_labels in train_loader:
            batch_images = batch_images.to(device, non_blocking=True)
            batch_labels = batch_labels.to(device, non_blocking=True)
            optimiser.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type="cuda", enabled=device == "cuda"):
                logits = model(batch_images)
                loss = (
                    sum(criterion(logits[slot], batch_labels[:, slot]) for slot in range(N_SLOTS))
                    / N_SLOTS
                )
            scaler.scale(loss).backward()
            scaler.unscale_(optimiser)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            scaler.step(optimiser)
            scaler.update()
            scheduler.step()
            running += float(loss.item()) * batch_images.shape[0]
            seen += int(batch_images.shape[0])
        accuracy = evaluate_model(model, holdout_loader, device, tta=True)
        history.append({"epoch": epoch, "loss": running / max(1, seen), "holdout_acc": accuracy})
        if accuracy > best_accuracy or args.save_last:
            best_accuracy = accuracy
            best_state = {
                key: value.detach().cpu().clone() for key, value in model.state_dict().items()
            }
        if args.save_last and (epoch % 10 == 0 or epoch == args.epochs):
            _write_checkpoint(args, model, model_config, images, best_accuracy, history)
        if epoch % 5 == 0 or epoch == 1:
            elapsed = time.time() - started
            print(
                f"epoch {epoch:3d}  loss {running / max(1, seen):.4f}  "
                f"holdout_acc {accuracy:.4f}  best {best_accuracy:.4f}  {elapsed:.0f}s"
            )

    if best_state is None:
        raise RuntimeError("training produced no checkpoint")
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "state_dict": best_state,
            "model_config": model_config,
            "architecture": args.backbone,
            "height": int(images.shape[2]),
            "width": int(images.shape[3]),
            "mean": 127.5,
            "std": 64.0,
            "holdout_accuracy": best_accuracy,
            "history": history,
            "tag": args.tag,
        },
        out_path,
    )
    print(f"saved {out_path}  best holdout whole-string accuracy {best_accuracy:.4f}")
    return 0


def predict_batch(model: object, batch: object) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(indices, scores)`` for a batch, one row per sample."""
    probabilities = model.predict_proba(batch)
    indices = np.stack([p.argmax(dim=-1).cpu().numpy() for p in probabilities], axis=1)
    maxima = np.stack([p.max(dim=-1).values.cpu().numpy() for p in probabilities], axis=1)
    scores = np.exp(np.mean(np.log(np.clip(maxima, 1e-6, 1.0)), axis=1))
    return indices, scores


def evaluate_model(model: object, loader: object, device: str, tta: bool = False) -> float:
    """Return whole-string accuracy on *loader*, optionally with 180-degree TTA.

    The TTA mirrors the deployment path in :meth:`ccr.pipeline.ContainerCodePipeline.read_region`:
    decode both orientations and keep the one the model is more confident about.
    """
    import torch

    model.eval()
    correct = 0
    total = 0
    with torch.no_grad():
        for batch_images, batch_labels in loader:
            batch_images = batch_images.to(device)
            indices, scores = predict_batch(model, batch_images)
            if tta:
                flipped_indices, flipped_scores = predict_batch(
                    model, torch.flip(batch_images, dims=[3])
                )
                take_flipped = flipped_scores > scores
                indices[take_flipped] = flipped_indices[take_flipped]
            labels = batch_labels.numpy()
            correct += int(np.all(indices == labels, axis=1).sum())
            total += int(labels.shape[0])
    return correct / max(1, total)


if __name__ == "__main__":
    raise SystemExit(main())
