"""An eleven-slot recogniser with an ImageNet-pretrained convolutional stem.

The from-scratch stem in :mod:`ccr.rec.model` has to learn edge and stroke
detectors from roughly three thousand crops, which is exactly the regime where
transfer learning pays off.  This module keeps the successful eleven-slot
position-constrained head but swaps the stem for a torchvision ResNet truncated at
stride 8, initialised from ImageNet weights.

Why ResNet-18 up to ``layer2``: the strip is only 48 px tall and 320 px wide, and
eleven characters need horizontal resolution, so the stem must not downsample the
width below about 40 columns.  Stride 8 gives 6x40 feature columns, which the
transformer then compresses into eleven slot descriptors.
"""

from __future__ import annotations

import math

from torch import Tensor, nn

from ..charset import N_SLOTS, SLOT_SIZES


class PretrainedEncoder(nn.Module):
    """ResNet-18 up to ``layer2`` (stride 8) as a column-sequence encoder."""

    def __init__(
        self, pretrained: bool = True, model_dim: int = 128, depth: int = 18
    ) -> None:
        super().__init__()
        from torchvision import models

        if depth == 34:
            weights = models.ResNet34_Weights.IMAGENET1K_V1 if pretrained else None
            source = models.resnet34(weights=weights)
        else:
            weights = models.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
            source = models.resnet18(weights=weights)
        # Keep conv1 (stride 2) + layer1 (stride 4) + layer2 (stride 8).
        self.stem = nn.Sequential(
            source.conv1,
            source.bn1,
            source.relu,
            source.maxpool,
            source.layer1,
            source.layer2,
        )
        self.out_channels = 128
        self.project = nn.Linear(self.out_channels, model_dim)
        self.embed_dim = model_dim

    def forward(self, inputs: Tensor) -> Tensor:
        """Return ``(batch, columns, model_dim)`` features."""
        if inputs.shape[1] == 1:
            inputs = inputs.repeat(1, 3, 1, 1)
        features = self.stem(inputs)
        columns = features.mean(dim=2).transpose(1, 2)
        return self.project(columns)


class SlotRecognizerBackbone(nn.Module):
    """Identical decode head to :class:`ccr.rec.model.SlotRecognizer`."""

    def __init__(
        self,
        model_dim: int = 128,
        encoder_layers: int = 2,
        decoder_layers: int = 2,
        heads: int = 4,
        dropout: float = 0.1,
        pretrained: bool = True,
        depth: int = 18,
    ) -> None:
        super().__init__()
        self.config = {
            "model_dim": model_dim,
            "encoder_layers": encoder_layers,
            "decoder_layers": decoder_layers,
            "heads": heads,
            "dropout": dropout,
            "pretrained": pretrained,
            "depth": depth,
        }
        self.backbone = PretrainedEncoder(pretrained=pretrained, model_dim=model_dim, depth=depth)
        from .model import PositionalEncoding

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
        self.queries = nn.Parameter(torch_randn(N_SLOTS, model_dim))
        self.heads = nn.ModuleList([nn.Linear(model_dim, size) for size in SLOT_SIZES])
        self.norm = nn.LayerNorm(model_dim)

    def forward(self, images: Tensor) -> list[Tensor]:
        """Return one ``(batch, vocab_size)`` logit tensor per slot."""
        memory = self.encoder(self.positional(self.backbone(images)))
        queries = self.queries.unsqueeze(0).expand(images.shape[0], -1, -1)
        decoded = self.norm(self.decoder(queries, memory))
        return [head(decoded[:, i]) for i, head in enumerate(self.heads)]

    def predict_proba(self, images: Tensor) -> list[Tensor]:
        """Return one ``(batch, vocab_size)`` probability tensor per slot."""
        self.eval()
        import torch

        with torch.no_grad():
            return [torch.softmax(logits, dim=-1) for logits in self.forward(images)]


def torch_randn(rows: int, cols: int) -> Tensor:
    """Return a scaled parameter initialiser."""
    import torch

    return torch.randn(rows, cols) * 0.02


def build_pretrained_model(**overrides: object) -> SlotRecognizerBackbone:
    """Instantiate the pretrained-stem recogniser."""
    allowed = {
        "model_dim",
        "encoder_layers",
        "decoder_layers",
        "heads",
        "dropout",
        "pretrained",
        "depth",
    }
    kwargs = {key: value for key, value in overrides.items() if key in allowed}
    return SlotRecognizerBackbone(**kwargs)  # type: ignore[arg-type]


def parameter_count(model: nn.Module) -> int:
    """Return the number of trainable parameters."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


_ = math
