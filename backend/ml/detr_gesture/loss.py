# Adapted from nicknochnack/SignDETR under MIT License.
# https://github.com/nicknochnack/SignDETR -- workflow and pipeline
# structure follow SignDETR; the implementation itself was written
# independently for this project (no SignDETR source was copied).
# See THIRD_PARTY_NOTICES.md at the repo root.
"""Set-based DETR loss: Hungarian matching + CE / L1 / generalized IoU.

Follows Carion et al. 2020. Each ground-truth box is assigned to exactly
one query by minimizing a combined matching cost; matched queries learn
the box and class, unmatched queries learn "no object" (down-weighted by
eos_coef so the abundant background class doesn't dominate).
"""
from __future__ import annotations

from typing import Dict, List, Tuple

import torch
import torch.nn.functional as F
from scipy.optimize import linear_sum_assignment
from torch import nn
from torchvision.ops import generalized_box_iou

from ml.detr_gesture.config import LossWeights


def box_cxcywh_to_xyxy(boxes: torch.Tensor) -> torch.Tensor:
    cx, cy, w, h = boxes.unbind(-1)
    return torch.stack(
        [cx - 0.5 * w, cy - 0.5 * h, cx + 0.5 * w, cy + 0.5 * h], dim=-1
    )


class HungarianMatcher:
    """Optimal one-to-one assignment between queries and ground truth."""

    def __init__(self, weights: LossWeights) -> None:
        self.weights = weights

    @torch.no_grad()
    def __call__(
        self,
        outputs: Dict[str, torch.Tensor],
        targets: List[Dict[str, torch.Tensor]],
    ) -> List[Tuple[torch.Tensor, torch.Tensor]]:
        """Returns per-image (query_indices, target_indices) tensor pairs."""
        indices: List[Tuple[torch.Tensor, torch.Tensor]] = []
        for b, target in enumerate(targets):
            tgt_labels = target["labels"]
            if tgt_labels.numel() == 0:
                empty = torch.empty(0, dtype=torch.int64)
                indices.append((empty, empty))
                continue

            device = outputs["pred_logits"].device
            out_prob = outputs["pred_logits"][b].softmax(-1)  # Q, C+1
            out_bbox = outputs["pred_boxes"][b]  # Q, 4
            tgt_labels = tgt_labels.to(device)
            tgt_boxes = target["boxes"].to(device)

            cost_class = -out_prob[:, tgt_labels]  # Q, N
            cost_bbox = torch.cdist(out_bbox, tgt_boxes, p=1)  # Q, N
            cost_giou = -generalized_box_iou(
                box_cxcywh_to_xyxy(out_bbox), box_cxcywh_to_xyxy(tgt_boxes)
            )  # Q, N

            cost = (
                self.weights.class_weight * cost_class
                + self.weights.bbox_weight * cost_bbox
                + self.weights.giou_weight * cost_giou
            )
            # scipy runs on CPU; float32 numpy is plenty for a QxN cost.
            query_idx, target_idx = linear_sum_assignment(cost.cpu().numpy())
            indices.append(
                (
                    torch.as_tensor(query_idx, dtype=torch.int64),
                    torch.as_tensor(target_idx, dtype=torch.int64),
                )
            )
        return indices


class SetCriterion(nn.Module):
    def __init__(self, num_classes: int, weights: LossWeights) -> None:
        super().__init__()
        self.num_classes = num_classes
        self.weights = weights
        self.matcher = HungarianMatcher(weights)
        class_weights = torch.ones(num_classes + 1)
        class_weights[-1] = weights.eos_coef  # "no object" is the last index
        self.register_buffer("class_weights", class_weights)

    def forward(
        self,
        outputs: Dict[str, torch.Tensor],
        targets: List[Dict[str, torch.Tensor]],
    ) -> Dict[str, torch.Tensor]:
        indices = self.matcher(outputs, targets)
        logits = outputs["pred_logits"]
        batch, num_queries, _ = logits.shape
        device = logits.device

        target_classes = torch.full(
            (batch, num_queries), self.num_classes, dtype=torch.int64, device=device
        )
        matched_pred: List[torch.Tensor] = []
        matched_tgt: List[torch.Tensor] = []
        num_boxes = 0
        for b, (query_idx, target_idx) in enumerate(indices):
            if query_idx.numel() == 0:
                continue
            target_classes[b, query_idx] = targets[b]["labels"].to(device)[target_idx]
            matched_pred.append(outputs["pred_boxes"][b, query_idx])
            matched_tgt.append(targets[b]["boxes"].to(device)[target_idx])
            num_boxes += int(query_idx.numel())

        # Flattened rather than transpose(1, 2): the transposed 3-D view is
        # non-contiguous, and MPS's cross-entropy backward rejects it with
        # "view size is not compatible with input tensor's size and stride"
        # (fine on CPU/CUDA, crashes Apple-silicon training). reshape() is
        # stride-safe and the mean over B*Q elements is identical.
        loss_ce = F.cross_entropy(
            logits.reshape(-1, logits.shape[-1]),
            target_classes.reshape(-1),
            weight=self.class_weights,
        )

        if num_boxes:
            pred_cat = torch.cat(matched_pred)
            tgt_cat = torch.cat(matched_tgt)
            loss_bbox = F.l1_loss(pred_cat, tgt_cat, reduction="sum") / num_boxes
            giou = torch.diagonal(
                generalized_box_iou(
                    box_cxcywh_to_xyxy(pred_cat), box_cxcywh_to_xyxy(tgt_cat)
                )
            )
            loss_giou = (1.0 - giou).sum() / num_boxes
        else:
            # All-background batch: keep zero losses attached to the graph
            # so .backward() and device placement stay uniform.
            zero = logits.sum() * 0.0
            loss_bbox = zero
            loss_giou = zero

        loss_total = (
            self.weights.class_weight * loss_ce
            + self.weights.bbox_weight * loss_bbox
            + self.weights.giou_weight * loss_giou
        )
        return {
            "loss_ce": loss_ce,
            "loss_bbox": loss_bbox,
            "loss_giou": loss_giou,
            "loss_total": loss_total,
        }
