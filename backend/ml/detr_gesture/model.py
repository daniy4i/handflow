# Adapted from nicknochnack/SignDETR under MIT License.
# https://github.com/nicknochnack/SignDETR -- workflow and pipeline
# structure follow SignDETR; the implementation itself was written
# independently for this project (no SignDETR source was copied).
# See THIRD_PARTY_NOTICES.md at the repo root.
"""DETR-style gesture detector.

Architecture follows Carion et al. 2020 ("End-to-End Object Detection
with Transformers"): ResNet-50 backbone, transformer encoder-decoder over
flattened feature-map tokens with learned 2D positional embeddings,
learned object queries, a class head (num_classes + 1 for "no object"),
and a 3-layer MLP box head predicting normalized cxcywh via sigmoid.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch
from torch import nn
from torchvision.models import ResNet50_Weights, resnet50

from ml.detr_gesture.config import ModelConfig

# Positional-embedding table size; feature maps up to 50x50 tokens are
# supported (224px input through ResNet-50 yields 7x7).
MAX_FEATURE_GRID = 50


class MLP(nn.Module):
    """Simple multi-layer perceptron (the DETR box-head shape)."""

    def __init__(self, in_dim: int, hidden_dim: int, out_dim: int, num_layers: int) -> None:
        super().__init__()
        dims = [in_dim] + [hidden_dim] * (num_layers - 1) + [out_dim]
        self.layers = nn.ModuleList(
            nn.Linear(a, b) for a, b in zip(dims[:-1], dims[1:])
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for i, layer in enumerate(self.layers):
            x = layer(x)
            if i < len(self.layers) - 1:
                x = torch.relu(x)
        return x


class DetrGestureNet(nn.Module):
    def __init__(self, cfg: ModelConfig, pretrained_backbone: bool = True) -> None:
        super().__init__()
        if cfg.hidden_dim % 2 != 0:
            raise ValueError("hidden_dim must be even (split across row/col position embeddings)")
        self.cfg = cfg

        weights = ResNet50_Weights.IMAGENET1K_V2 if pretrained_backbone else None
        resnet = resnet50(weights=weights)
        # Drop avgpool + fc; keep the convolutional trunk (output: B, 2048, H/32, W/32).
        self.backbone = nn.Sequential(*list(resnet.children())[:-2])
        self.input_proj = nn.Conv2d(2048, cfg.hidden_dim, kernel_size=1)

        self.transformer = nn.Transformer(
            d_model=cfg.hidden_dim,
            nhead=cfg.nheads,
            num_encoder_layers=cfg.num_encoder_layers,
            num_decoder_layers=cfg.num_decoder_layers,
            dim_feedforward=cfg.dim_feedforward,
            dropout=cfg.dropout,
            batch_first=True,
        )

        half = cfg.hidden_dim // 2
        self.row_embed = nn.Parameter(torch.randn(MAX_FEATURE_GRID, half) * 0.02)
        self.col_embed = nn.Parameter(torch.randn(MAX_FEATURE_GRID, half) * 0.02)
        self.query_embed = nn.Parameter(torch.randn(cfg.num_queries, cfg.hidden_dim) * 0.02)

        self.class_head = nn.Linear(cfg.hidden_dim, cfg.num_classes + 1)
        self.bbox_head = MLP(cfg.hidden_dim, cfg.hidden_dim, 4, num_layers=3)

    def forward(self, images: torch.Tensor) -> Dict[str, torch.Tensor]:
        feats = self.backbone(images)
        src = self.input_proj(feats)  # B, hidden, H, W
        batch, channels, height, width = src.shape
        if height > MAX_FEATURE_GRID or width > MAX_FEATURE_GRID:
            raise ValueError(
                f"feature grid {height}x{width} exceeds positional table {MAX_FEATURE_GRID}"
            )

        pos = torch.cat(
            [
                self.col_embed[:width].unsqueeze(0).expand(height, width, -1),
                self.row_embed[:height].unsqueeze(1).expand(height, width, -1),
            ],
            dim=-1,
        ).reshape(height * width, channels).unsqueeze(0)  # 1, HW, hidden

        src_seq = src.flatten(2).permute(0, 2, 1) + pos  # B, HW, hidden
        queries = self.query_embed.unsqueeze(0).expand(batch, -1, -1)  # B, Q, hidden
        hs = self.transformer(src_seq, queries)  # B, Q, hidden

        return {
            "pred_logits": self.class_head(hs),          # B, Q, num_classes + 1
            "pred_boxes": self.bbox_head(hs).sigmoid(),  # B, Q, 4 (cxcywh, normalized)
        }


def decode_predictions(
    outputs: Dict[str, torch.Tensor], confidence_threshold: float
) -> List[List[Dict[str, Any]]]:
    """Turn raw outputs into per-image detections above the threshold.

    Each detection: {"label_id", "score", "box_cxcywh"} with the box still
    normalized to [0, 1]; callers scale to pixels for their own frame size.
    """
    probs = outputs["pred_logits"].softmax(-1)[..., :-1]  # drop "no object"
    scores, label_ids = probs.max(-1)  # B, Q

    detections: List[List[Dict[str, Any]]] = []
    for image_scores, image_labels, image_boxes in zip(
        scores, label_ids, outputs["pred_boxes"]
    ):
        keep = image_scores > confidence_threshold
        image_dets = [
            {
                "label_id": int(label),
                "score": float(score),
                "box_cxcywh": [float(v) for v in box],
            }
            for score, label, box in zip(
                image_scores[keep], image_labels[keep], image_boxes[keep]
            )
        ]
        image_dets.sort(key=lambda d: d["score"], reverse=True)
        detections.append(image_dets)
    return detections


def save_checkpoint(
    path: Path,
    model: DetrGestureNet,
    classes: List[str],
    epoch: int,
    default_confidence_threshold: float,
    optimizer: Optional[torch.optim.Optimizer] = None,
    extra: Optional[Dict[str, Any]] = None,
) -> None:
    payload: Dict[str, Any] = {
        "format": "signify-detr-gesture-checkpoint-v1",
        "model_state_dict": model.state_dict(),
        "model_config": model.cfg.to_dict(),
        "classes": list(classes),
        "epoch": epoch,
        "default_confidence_threshold": default_confidence_threshold,
        # plain str, NOT torch.__version__ directly: TorchVersion is a str
        # subclass whose pickle breaks weights_only=True loading.
        "torch_version": str(torch.__version__),
    }
    if optimizer is not None:
        payload["optimizer_state_dict"] = optimizer.state_dict()
    if extra:
        payload.update(extra)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, path)


def load_checkpoint(
    path: Path, device: torch.device
) -> Tuple[DetrGestureNet, List[str], Dict[str, Any]]:
    """Rebuild the exact trained model from a checkpoint.

    weights_only=True is safe here because checkpoints contain only
    tensors and plain containers -- and it refuses pickled code, so a
    third-party .pt (e.g. SignDETR's pretrained files) cannot execute
    anything if someone points this at one by mistake.
    """
    payload = torch.load(path, map_location=device, weights_only=True)
    cfg = ModelConfig.from_dict(payload["model_config"])
    classes = list(payload["classes"])
    if cfg.num_classes != len(classes):
        raise ValueError(
            f"checkpoint corrupt: num_classes={cfg.num_classes} but {len(classes)} class names"
        )
    model = DetrGestureNet(cfg, pretrained_backbone=False)
    model.load_state_dict(payload["model_state_dict"])
    model.to(device)
    model.eval()
    return model, classes, payload
