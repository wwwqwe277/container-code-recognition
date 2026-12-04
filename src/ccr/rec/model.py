"""The eleven-slot positional recogniser.

Container numbers are fixed-length: four letters followed by seven digits.  The
ISO 6346 alphabet therefore splits into eleven independent classification
problems with tiny label spaces (26 classes for the owner code, 10 for the
serial and the check digit).  Modelling that structure directly is the main
source of accuracy over a generic 36-way OCR head:

* the model cannot emit an illegal character such as ``O`` at a digit slot;
* each slot is trained on its own, so the effective sample count per parameter
  is much larger;
* per-slot soft-max probabilities give a calibrated rejection signal.

Architecture: a small convolutional feature extractor produces a sequence of
column descriptors, a transformer encoder mixes them, and eleven learned slot
queries attend to the sequence, each with its own classifier head.
"""

from __future__ import annotations

import math

import torch
from torch import Tensor, nn

from ..charset import N_SLOTS, SLOT_SIZES


class ConvColumnEncoder(nn.Module):
    """Turn a grayscale strip into a sequence of column descriptors.

    The height is collapsed aggressively (a text line has no useful vertical
    structure beyond the glyph shape) while the width is only reduced by four,
    leaving roughly seven column tokens per character.  Keeping the token count
    near 80 instead of 320 makes the transformer four times cheaper without
    losing horizontal resolution.
    """

    def __init__(self, channels: int = 64) -> None:
        super().__init__()
        self.body = nn.Sequential(
            _block(1, channels, stride=2, width_stride=2),
            _block(channels, channels, stride=2, width_stride=2),
            _block(channels, channels),
            _block(channels, channels * 2, stride=2),
            _block(channels * 2, channels * 2),
            _block(channels * 2, channels * 3, stride=2),
            _block(channels * 3, channels * 3),
        )
        self.out_channels = channels * 3

    def forward(self, inputs: Tensor) -> Tensor:
        """Return ``(batch, columns, channels)`` features."""
        features = self.body(inputs)
        return features.mean(dim=2).transpose(1, 2)


def _block(in_ch: int, out_ch: int, stride: int = 1, width_stride: int = 1) -> nn.Sequential:
    """Return a two-conv block; ``stride`` affects height, ``width_stride`` width."""
    layers: list[nn.Module] = [
        nn.Conv2d(
            in_ch, out_ch, kernel_size=3, stride=(stride, width_stride), padding=1, bias=False
        ),
        nn.BatchNorm2d(out_ch),
        nn.ReLU(inplace=True),
        nn.Conv2d(out_ch, out_ch, kernel_size=3, stride=1, padding=1, bias=False),
        nn.BatchNorm2d(out_ch),
    ]
    return nn.Sequential(*layers)


class PositionalEncoding(nn.Module):
    """Standard sinusoidal positional encoding for a 1-D token sequence."""

    def __init__(self, dim: int, max_len: int = 512) -> None:
        super().__init__()
        position = torch.arange(max_len).unsqueeze(1)
        div = torch.exp(torch.arange(0, dim, 2) * (-math.log(10000.0) / dim))
        table = torch.zeros(1, max_len, dim)
        table[0, :, 0::2] = torch.sin(position * div)
        table[0, :, 1::2] = torch.cos(position * div)
        self.register_buffer("table", table, persistent=False)

    def forward(self, inputs: Tensor) -> Tensor:
        """Add positional information to ``(batch, tokens, dim)`` features."""
        return inputs + self.table[:, : inputs.shape[1]]


class SlotRecognizer(nn.Module):
    """Predict eleven characters with per-position restricted alphabets."""

    def __init__(
        self,
        channels: int = 64,
        model_dim: int = 128,
        encoder_layers: int = 2,
        decoder_layers: int = 2,
        heads: int = 4,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.config = {
            "channels": channels,
            "model_dim": model_dim,
            "encoder_layers": encoder_layers,
            "decoder_layers": decoder_layers,
            "heads": heads,
            "dropout": dropout,
        }
        self.backbone = ConvColumnEncoder(channels)
        self.input_projection = nn.Linear(self.backbone.out_channels, model_dim)
        self.positional = PositionalEncoding(model_dim)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=model_dim,
            nhead=heads,
            dim_feedforward=model_dim * 2,
            dropout=dropout,
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=encoder_layers)
        decoder_layer = nn.TransformerDecoderLayer(
            d_model=model_dim,
            nhead=heads,
            dim_feedforward=model_dim * 2,
            dropout=dropout,
            batch_first=True,
            norm_first=True,
        )
        self.decoder = nn.TransformerDecoder(decoder_layer, num_layers=decoder_layers)
        self.queries = nn.Parameter(torch.randn(N_SLOTS, model_dim) * 0.02)
        self.heads = nn.ModuleList([nn.Linear(model_dim, size) for size in SLOT_SIZES])
        self.norm = nn.LayerNorm(model_dim)

    def forward(self, images: Tensor) -> list[Tensor]:
        """Return one ``(batch, vocab_size)`` logit tensor per slot."""
        features = self.backbone(images)
        memory = self.encoder(self.positional(self.input_projection(features)))
        queries = self.queries.unsqueeze(0).expand(images.shape[0], -1, -1)
        decoded = self.decoder(queries, memory)
        decoded = self.norm(decoded)
        return [head(decoded[:, i]) for i, head in enumerate(self.heads)]

    @torch.no_grad()
    def predict_proba(self, images: Tensor) -> list[Tensor]:
        """Return one ``(batch, vocab_size)`` probability tensor per slot."""
        self.eval()
        return [torch.softmax(logits, dim=-1) for logits in self.forward(images)]


def build_model(**overrides: object) -> SlotRecognizer:
    """Instantiate the recogniser, optionally overriding constructor arguments."""
    allowed = {
        "channels",
        "model_dim",
        "encoder_layers",
        "decoder_layers",
        "heads",
        "dropout",
    }
    kwargs = {key: value for key, value in overrides.items() if key in allowed}
    return SlotRecognizer(**kwargs)  # type: ignore[arg-type]


def parameter_count(model: nn.Module) -> int:
    """Return the number of trainable parameters."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
