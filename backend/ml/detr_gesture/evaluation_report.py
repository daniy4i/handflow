# Part of the SignDETR-inspired DETR gesture sandbox (see
# THIRD_PARTY_NOTICES.md at the repo root). Original helper for this
# project -- SignDETR has no direct equivalent.
"""Production-readiness report for a DETR gesture evaluation run.

Consumes the raw ``detections.json`` that evaluate.py writes into
``runs/{run_id}/`` and, entirely offline (no torch, no model, no GPU):

  1. sweeps confidence thresholds and recommends one (best micro-F1
     subject to the negative false-positive gate),
  2. recomputes per-class metrics + the confusion matrix at that
     recommended threshold,
  3. applies the acceptance gates and classifies every class as SHIP or
     EXPERIMENTAL -- per class, never averaged away,
  4. derives known failure modes,
  5. writes ``report.json`` next to the detections and prints the full
     report. Exit code 0 = production-ready, 1 = not.

Acceptance gates (defaults, all overridable by CLI):
  precision >= 0.90 per shipped class
  recall    >= 0.80 per shipped class
  confusion with any other single class <= 10% of that class's support
  negative-image false-positive rate <= 5% ("very low")
  a class with zero test support is never shippable (unmeasured != good)

Usage (from backend/ml/detr_gesture/, backend venv active):

    python evaluation_report.py --run-dir runs/eval_20260707_120000
"""
from __future__ import annotations

import sys
from pathlib import Path

if __package__ in (None, ""):  # running as a plain script
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import argparse
import json
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Sequence, Tuple

from ml.detr_gesture.config import save_json

MISSED = "(missed)"   # confusion-matrix column: GT box no prediction reached
NONE_GT = "(none)"    # confusion-matrix row: prediction with no GT anywhere


# ── plain-float box math (torch-free so this module runs anywhere) ──────


def iou_cxcywh(a: Sequence[float], b: Sequence[float]) -> float:
    ax1, ay1, ax2, ay2 = a[0] - a[2] / 2, a[1] - a[3] / 2, a[0] + a[2] / 2, a[1] + a[3] / 2
    bx1, by1, bx2, by2 = b[0] - b[2] / 2, b[1] - b[3] / 2, b[0] + b[2] / 2, b[1] + b[3] / 2
    inter_w = min(ax2, bx2) - max(ax1, bx1)
    inter_h = min(ay2, by2) - max(ay1, by1)
    if inter_w <= 0 or inter_h <= 0:
        return 0.0
    inter = inter_w * inter_h
    union = a[2] * a[3] + b[2] * b[3] - inter
    return inter / union if union > 0 else 0.0


def percentile(values: Sequence[float], q: float) -> float:
    """Linear-interpolated percentile; 0.0 for empty input."""
    if not values:
        return 0.0
    ordered = sorted(values)
    if len(ordered) == 1:
        return float(ordered[0])
    pos = (len(ordered) - 1) * q / 100.0
    lower = int(pos)
    frac = pos - lower
    upper = min(lower + 1, len(ordered) - 1)
    return float(ordered[lower] * (1 - frac) + ordered[upper] * frac)


def latency_summary(seconds: Sequence[float]) -> Dict[str, float]:
    ms = [s * 1000.0 for s in seconds]
    return {
        "count": len(ms),
        "mean_ms": round(sum(ms) / len(ms), 3) if ms else 0.0,
        "median_ms": round(percentile(ms, 50), 3),
        "p95_ms": round(percentile(ms, 95), 3),
        "min_ms": round(min(ms), 3) if ms else 0.0,
        "max_ms": round(max(ms), 3) if ms else 0.0,
    }


# ── per-image matching ───────────────────────────────────────────────────


def match_image(
    preds: List[Dict[str, Any]],
    gts: List[Dict[str, Any]],
    iou_threshold: float,
) -> Dict[str, Any]:
    """Two greedy matchings (both score-descending) for one image.

    class-aware  -> tp / fp / fn used for per-class precision & recall
    class-agnostic -> confusion pairs: which class fired on each GT box,
                      regardless of whether it was the right one

    Returns index-based results so callers can map back to the original
    pred/gt entries (e.g. for failure-case rendering).
    """
    order = sorted(range(len(preds)), key=lambda i: preds[i]["score"], reverse=True)

    # class-aware
    matched_gt: set = set()
    tp: List[Tuple[int, int, float]] = []  # (pred_idx, gt_idx, iou)
    fp: List[int] = []
    for pi in order:
        pred = preds[pi]
        best_iou, best_gt = 0.0, None
        for gi, gt in enumerate(gts):
            if gi in matched_gt or gt["label_id"] != pred["label_id"]:
                continue
            iou = iou_cxcywh(pred["box_cxcywh"], gt["box_cxcywh"])
            if iou > best_iou:
                best_iou, best_gt = iou, gi
        if best_gt is not None and best_iou >= iou_threshold:
            tp.append((pi, best_gt, best_iou))
            matched_gt.add(best_gt)
        else:
            fp.append(pi)
    fn = [gi for gi in range(len(gts)) if gi not in matched_gt]

    # class-agnostic (confusion)
    agn_matched: set = set()
    confusion_pairs: List[Tuple[int, int, float]] = []  # (gt_idx, pred_idx, iou)
    background_preds: List[int] = []
    for pi in order:
        pred = preds[pi]
        best_iou, best_gt = 0.0, None
        for gi, gt in enumerate(gts):
            if gi in agn_matched:
                continue
            iou = iou_cxcywh(pred["box_cxcywh"], gt["box_cxcywh"])
            if iou > best_iou:
                best_iou, best_gt = iou, gi
        if best_gt is not None and best_iou >= iou_threshold:
            confusion_pairs.append((best_gt, pi, best_iou))
            agn_matched.add(best_gt)
        else:
            background_preds.append(pi)
    missed_gts = [gi for gi in range(len(gts)) if gi not in agn_matched]

    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "confusion_pairs": confusion_pairs,
        "background_preds": background_preds,
        "missed_gts": missed_gts,
    }


# ── metrics at one confidence threshold ─────────────────────────────────


def _prf(tp: int, fp: int, fn: int) -> Dict[str, float]:
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {"precision": round(precision, 4), "recall": round(recall, 4), "f1": round(f1, 4)}


def compute_metrics_at_threshold(
    detections: Dict[str, Any], confidence_threshold: float
) -> Dict[str, Any]:
    classes: List[str] = detections["classes"]
    iou_threshold: float = detections["iou_threshold"]

    tally = {name: {"tp": 0, "fp": 0, "fn": 0, "support": 0} for name in classes}
    tp_ious: Dict[str, List[float]] = {name: [] for name in classes}
    tp_scores: List[float] = []
    fp_scores: List[float] = []

    matrix_rows = classes + [NONE_GT]
    matrix_cols = classes + [MISSED]
    matrix = {row: {col: 0 for col in matrix_cols} for row in matrix_rows}

    for entry in detections["test_images"]:
        preds = [p for p in entry["preds"] if p["score"] >= confidence_threshold]
        gts = entry["gt"]
        for gt in gts:
            tally[classes[gt["label_id"]]]["support"] += 1
        result = match_image(preds, gts, iou_threshold)
        for pi, _gi, iou in result["tp"]:
            name = classes[preds[pi]["label_id"]]
            tally[name]["tp"] += 1
            tp_ious[name].append(iou)
            tp_scores.append(preds[pi]["score"])
        for pi in result["fp"]:
            tally[classes[preds[pi]["label_id"]]]["fp"] += 1
            fp_scores.append(preds[pi]["score"])
        for gi in result["fn"]:
            tally[classes[gts[gi]["label_id"]]]["fn"] += 1
        for gi, pi, _iou in result["confusion_pairs"]:
            matrix[classes[gts[gi]["label_id"]]][classes[preds[pi]["label_id"]]] += 1
        for pi in result["background_preds"]:
            matrix[NONE_GT][classes[preds[pi]["label_id"]]] += 1
        for gi in result["missed_gts"]:
            matrix[classes[gts[gi]["label_id"]]][MISSED] += 1

    per_class: Dict[str, Any] = {}
    for name, counts in tally.items():
        ious = tp_ious[name]
        per_class[name] = {
            **counts,
            **_prf(counts["tp"], counts["fp"], counts["fn"]),
            "tp_iou_mean": round(sum(ious) / len(ious), 4) if ious else None,
            "tp_iou_median": round(percentile(ious, 50), 4) if ious else None,
        }

    total_tp = sum(c["tp"] for c in tally.values())
    total_fp = sum(c["fp"] for c in tally.values())
    total_fn = sum(c["fn"] for c in tally.values())
    micro = {"tp": total_tp, "fp": total_fp, "fn": total_fn, **_prf(total_tp, total_fp, total_fn)}

    # Row-normalized cross-class confusion: fraction of class A's GT boxes
    # on which the model fired class B (B != A).
    confusion_rates: Dict[str, Dict[str, float]] = {}
    for name in classes:
        support = tally[name]["support"]
        if not support:
            continue
        rates = {
            other: round(matrix[name][other] / support, 4)
            for other in classes
            if other != name and matrix[name][other] > 0
        }
        if rates:
            confusion_rates[name] = rates

    negative_images = detections.get("negative_images", [])
    neg_fp_images = []
    neg_fp_pred_count = 0
    neg_by_category: Dict[str, int] = {}
    neg_sources: Dict[str, int] = {}
    neg_limitations = set()
    proxy_image_count = 0
    for entry in negative_images:
        source = entry.get("source") or "unknown"
        neg_sources[source] = neg_sources.get(source, 0) + 1
        limitation = entry.get("limitation")
        if limitation:
            neg_limitations.add(str(limitation))
        if entry.get("generated") is True or source == "proxy_generated":
            proxy_image_count += 1
        firing = [p for p in entry["preds"] if p["score"] >= confidence_threshold]
        if firing:
            neg_fp_images.append(entry["image"])
            neg_fp_pred_count += len(firing)
            category = entry.get("category") or "unknown"
            neg_by_category[category] = neg_by_category.get(category, 0) + 1

    negatives = {
        "num_images": len(negative_images),
        "fp_image_count": len(neg_fp_images),
        "fp_image_rate": round(len(neg_fp_images) / len(negative_images), 4)
        if negative_images
        else None,
        "fp_pred_count": neg_fp_pred_count,
        "fp_images_by_category": neg_by_category,
        "sources": dict(sorted(neg_sources.items())),
        "proxy_image_count": proxy_image_count,
        "real_image_count": len(negative_images) - proxy_image_count,
        "proxy_only": bool(negative_images) and proxy_image_count == len(negative_images),
        "limitations": sorted(neg_limitations),
    }

    return {
        "confidence_threshold": confidence_threshold,
        "iou_threshold": iou_threshold,
        "per_class": per_class,
        "micro": micro,
        "confusion_matrix": {"rows": matrix_rows, "cols": matrix_cols, "matrix": matrix},
        "confusion_rates": confusion_rates,
        "negatives": negatives,
        "tp_score_summary": {
            "count": len(tp_scores),
            "median": round(percentile(tp_scores, 50), 4),
            "p5": round(percentile(tp_scores, 5), 4),
        },
        "fp_score_summary": {
            "count": len(fp_scores),
            "median": round(percentile(fp_scores, 50), 4),
            "p95": round(percentile(fp_scores, 95), 4),
        },
    }


def confidence_distribution(detections: Dict[str, Any], num_bins: int = 20) -> Dict[str, Any]:
    """Histogram of raw prediction confidences (above the collection floor)."""
    classes: List[str] = detections["classes"]
    edges = [round(i / num_bins, 4) for i in range(num_bins + 1)]

    def hist(scores: List[float]) -> Dict[str, Any]:
        counts = [0] * num_bins
        for s in scores:
            idx = min(int(s * num_bins), num_bins - 1)
            counts[idx] += 1
        return {
            "count": len(scores),
            "mean": round(sum(scores) / len(scores), 4) if scores else 0.0,
            "median": round(percentile(scores, 50), 4),
            "p95": round(percentile(scores, 95), 4),
            "bin_edges": edges,
            "counts": counts,
        }

    per_class_scores: Dict[str, List[float]] = {name: [] for name in classes}
    all_scores: List[float] = []
    for entry in detections["test_images"]:
        for p in entry["preds"]:
            per_class_scores[classes[p["label_id"]]].append(p["score"])
            all_scores.append(p["score"])
    negative_scores = [
        p["score"] for entry in detections.get("negative_images", []) for p in entry["preds"]
    ]

    return {
        "score_floor": detections.get("score_floor"),
        "test_overall": hist(all_scores),
        "test_per_class": {name: hist(scores) for name, scores in per_class_scores.items()},
        "negative_overall": hist(negative_scores),
    }


# ── threshold sweep + recommendation ─────────────────────────────────────


def sweep_thresholds(
    detections: Dict[str, Any], thresholds: Sequence[float]
) -> List[Dict[str, Any]]:
    rows = []
    for threshold in thresholds:
        metrics = compute_metrics_at_threshold(detections, threshold)
        rows.append(
            {
                "threshold": round(threshold, 4),
                "micro_precision": metrics["micro"]["precision"],
                "micro_recall": metrics["micro"]["recall"],
                "micro_f1": metrics["micro"]["f1"],
                "negative_fp_rate": metrics["negatives"]["fp_image_rate"],
            }
        )
    return rows


def recommend_threshold(
    sweep: List[Dict[str, Any]], max_negative_fp_rate: float
) -> Tuple[float, bool]:
    """Best micro-F1 subject to the negative gate; ties break toward the
    HIGHER threshold (safer for a gesture UI: silence beats false fires).
    Missing negatives do not satisfy the gate: unmeasured false-positive
    behavior cannot produce a production-ready report.
    Returns (threshold, gate_satisfiable)."""

    def gate_ok(row: Dict[str, Any]) -> bool:
        rate = row["negative_fp_rate"]
        return rate is not None and rate <= max_negative_fp_rate

    candidates = [row for row in sweep if gate_ok(row)]
    satisfiable = bool(candidates)
    pool = candidates if candidates else sweep
    best = max(pool, key=lambda row: (row["micro_f1"], row["threshold"]))
    return best["threshold"], satisfiable


# ── acceptance gates + verdict ───────────────────────────────────────────


@dataclass
class GateConfig:
    min_precision: float = 0.90
    min_recall: float = 0.80
    max_confusion_rate: float = 0.10
    max_negative_fp_rate: float = 0.05


def classify_classes(metrics: Dict[str, Any], gates: GateConfig) -> Dict[str, Any]:
    """Per-class SHIP / EXPERIMENTAL verdicts. Never averages away a weak
    class: every gate failure is listed as an explicit reason."""
    ship: List[str] = []
    experimental: List[Dict[str, Any]] = []
    for name, row in metrics["per_class"].items():
        reasons: List[str] = []
        if row["support"] == 0:
            reasons.append("no labeled test examples -- unmeasured, cannot ship")
        else:
            if row["precision"] < gates.min_precision:
                reasons.append(
                    f"precision {row['precision']:.2f} < {gates.min_precision:.2f}"
                )
            if row["recall"] < gates.min_recall:
                reasons.append(f"recall {row['recall']:.2f} < {gates.min_recall:.2f}")
            for other, rate in metrics["confusion_rates"].get(name, {}).items():
                if rate > gates.max_confusion_rate:
                    reasons.append(
                        f"confused with '{other}' on {rate:.0%} of examples "
                        f"(> {gates.max_confusion_rate:.0%})"
                    )
        if reasons:
            experimental.append({"class": name, "reasons": reasons})
        else:
            ship.append(name)
    return {"ship": ship, "experimental": experimental}


def build_failure_modes(metrics: Dict[str, Any]) -> List[str]:
    modes: List[str] = []
    for name, row in metrics["per_class"].items():
        if row["support"] and row["recall"] < 0.8:
            modes.append(
                f"'{name}': model misses {1 - row['recall']:.0%} of examples "
                f"(fn={row['fn']}/{row['support']})"
            )
    for name, rates in metrics["confusion_rates"].items():
        for other, rate in sorted(rates.items(), key=lambda kv: -kv[1]):
            modes.append(f"'{name}' fires as '{other}' on {rate:.0%} of its examples")
    negatives = metrics["negatives"]
    if negatives["num_images"] == 0:
        modes.append("negative split missing: false-positive behavior is UNMEASURED")
    elif negatives["fp_image_count"]:
        by_cat = ", ".join(f"{k}: {v}" for k, v in sorted(negatives["fp_images_by_category"].items()))
        modes.append(
            f"fires on {negatives['fp_image_count']}/{negatives['num_images']} "
            f"negative images ({by_cat})"
        )
    tp_med = metrics["tp_score_summary"]["median"]
    fp_summary = metrics["fp_score_summary"]
    if fp_summary["count"] and tp_med and fp_summary["p95"] >= tp_med:
        modes.append(
            "confidence does not separate hits from false alarms "
            f"(FP p95 {fp_summary['p95']:.2f} >= TP median {tp_med:.2f}) -- "
            "no threshold can fully fix this; needs more/better data"
        )
    return modes


def build_report(
    detections: Dict[str, Any],
    gates: GateConfig,
    thresholds: Optional[Sequence[float]] = None,
) -> Dict[str, Any]:
    if thresholds is None:
        thresholds = [round(0.05 * i, 2) for i in range(1, 20)]  # 0.05 .. 0.95

    sweep = sweep_thresholds(detections, thresholds)
    recommended, gate_satisfiable = recommend_threshold(sweep, gates.max_negative_fp_rate)
    metrics = compute_metrics_at_threshold(detections, recommended)
    verdicts = classify_classes(metrics, gates)
    failure_modes = build_failure_modes(metrics)

    negatives = metrics["negatives"]
    blockers: List[str] = []
    if not verdicts["ship"]:
        blockers.append("no class meets the ship gates")
    if negatives["num_images"] == 0:
        blockers.append(
            "negative split missing (data/detr/negative/images) -- "
            "false-positive behavior unmeasured"
        )
    elif negatives.get("proxy_only"):
        blockers.append(
            "negative split contains only proxy/synthetic images -- "
            "real-world false-positive behavior remains unmeasured"
        )
    elif not gate_satisfiable:
        blockers.append(
            f"no threshold keeps negative FP rate <= {gates.max_negative_fp_rate:.0%} "
            f"(best effort at {recommended:.2f} still fails)"
        )
    elif negatives["fp_image_rate"] is not None and negatives["fp_image_rate"] > gates.max_negative_fp_rate:
        blockers.append(
            f"negative FP rate {negatives['fp_image_rate']:.1%} > {gates.max_negative_fp_rate:.0%}"
        )

    return {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "checkpoint": detections.get("checkpoint"),
        "gates": asdict(gates),
        "recommended_confidence_threshold": recommended,
        "negative_gate_satisfiable": gate_satisfiable,
        "threshold_sweep": sweep,
        "metrics_at_recommended": metrics,
        "production_readiness": "pass" if not blockers else "fail",
        "blockers": blockers,
        "classes_safe_to_ship": verdicts["ship"],
        "classes_experimental": verdicts["experimental"],
        "known_failure_modes": failure_modes,
    }


# ── human-readable rendering ─────────────────────────────────────────────


def format_report_text(report: Dict[str, Any]) -> str:
    metrics = report["metrics_at_recommended"]
    lines: List[str] = []
    lines.append("=" * 72)
    lines.append("DETR GESTURE ENGINE -- PRODUCTION READINESS REPORT")
    lines.append(f"checkpoint: {report.get('checkpoint')}")
    lines.append(
        f"recommended confidence threshold: {report['recommended_confidence_threshold']:.2f} "
        f"(IoU >= {metrics['iou_threshold']})"
    )
    lines.append("=" * 72)

    lines.append("\nper-class results (worst F1 first -- weak classes are not averaged away):")
    lines.append(
        f"{'class':>14}  {'sup':>4} {'tp':>4} {'fp':>4} {'fn':>4}  {'prec':>6} {'rec':>6} {'f1':>6}  {'IoU med':>7}  verdict"
    )
    ship = set(report["classes_safe_to_ship"])
    rows = sorted(metrics["per_class"].items(), key=lambda kv: kv[1]["f1"])
    for name, row in rows:
        iou_med = f"{row['tp_iou_median']:.3f}" if row["tp_iou_median"] is not None else "  --"
        verdict = "SHIP" if name in ship else "EXPERIMENTAL"
        lines.append(
            f"{name:>14}  {row['support']:>4} {row['tp']:>4} {row['fp']:>4} {row['fn']:>4}  "
            f"{row['precision']:>6.3f} {row['recall']:>6.3f} {row['f1']:>6.3f}  {iou_med:>7}  {verdict}"
        )
    micro = metrics["micro"]
    lines.append(
        f"{'micro':>14}  {'-':>4} {micro['tp']:>4} {micro['fp']:>4} {micro['fn']:>4}  "
        f"{micro['precision']:>6.3f} {micro['recall']:>6.3f} {micro['f1']:>6.3f}   (informational only, never gates)"
    )

    negatives = metrics["negatives"]
    lines.append("\nnegative images (must stay quiet):")
    if negatives["num_images"] == 0:
        lines.append("  NONE COLLECTED -- false-positive behavior is unmeasured")
    else:
        lines.append(
            f"  fires on {negatives['fp_image_count']}/{negatives['num_images']} images "
            f"({negatives['fp_image_rate']:.1%}), {negatives['fp_pred_count']} boxes total"
        )
        if negatives.get("sources"):
            sources = ", ".join(f"{k}: {v}" for k, v in sorted(negatives["sources"].items()))
            lines.append(f"  sources: {sources}")
        if negatives.get("proxy_only"):
            lines.append(
                "  PROXY ONLY -- useful for pipeline testing, not real-world production readiness"
            )
        for limitation in negatives.get("limitations", []):
            lines.append(f"  limitation: {limitation}")
        for category, count in sorted(negatives["fp_images_by_category"].items()):
            lines.append(f"    {category}: {count}")

    if report["classes_experimental"]:
        lines.append("\nexperimental classes (excluded from default ship set):")
        for item in report["classes_experimental"]:
            lines.append(f"  {item['class']}:")
            for reason in item["reasons"]:
                lines.append(f"    - {reason}")

    if report["known_failure_modes"]:
        lines.append("\nknown failure modes:")
        for mode in report["known_failure_modes"]:
            lines.append(f"  - {mode}")

    lines.append(f"\nclasses safe to ship: {report['classes_safe_to_ship'] or 'NONE'}")
    lines.append(f"PRODUCTION READINESS: {report['production_readiness'].upper()}")
    for blocker in report["blockers"]:
        lines.append(f"  blocker: {blocker}")
    lines.append("=" * 72)
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--run-dir", type=Path, required=True, help="evaluation run dir containing detections.json"
    )
    parser.add_argument("--min-precision", type=float, default=0.90)
    parser.add_argument("--min-recall", type=float, default=0.80)
    parser.add_argument("--max-confusion", type=float, default=0.10)
    parser.add_argument("--max-negative-fp-rate", type=float, default=0.05)
    args = parser.parse_args()

    detections_path = args.run_dir / "detections.json"
    if not detections_path.exists():
        print(f"no detections.json in {args.run_dir} -- run evaluate.py first")
        return 2
    with open(detections_path, "r", encoding="utf-8") as fh:
        detections = json.load(fh)

    gates = GateConfig(
        min_precision=args.min_precision,
        min_recall=args.min_recall,
        max_confusion_rate=args.max_confusion,
        max_negative_fp_rate=args.max_negative_fp_rate,
    )
    report = build_report(detections, gates)
    save_json(args.run_dir / "report.json", report)
    print(format_report_text(report))
    print(f"\nreport written to {args.run_dir / 'report.json'}")
    return 0 if report["production_readiness"] == "pass" else 1


if __name__ == "__main__":
    raise SystemExit(main())
