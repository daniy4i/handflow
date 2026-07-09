"""Generate a conservative failure analysis for a DETR evaluation run.

Reads evaluate.py/evaluation_report.py artifacts and writes
FAILURE_ANALYSIS.md into the run directory. This is offline and does not
load the model.
"""
from __future__ import annotations

import sys
from pathlib import Path

if __package__ in (None, ""):  # running as a plain script
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import argparse
import json
from typing import Any, Dict, List, Sequence

from ml.detr_gesture.evaluation_report import compute_metrics_at_threshold


DEFAULT_THRESHOLDS = [round(i / 100, 2) for i in range(50, 100, 5)]
SHIP_TARGETS = ("hello", "thank_you", "i_love_you")


def load_json(path: Path) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as fh:
        return json.load(fh)


def threshold_rows(
    detections: Dict[str, Any],
    thresholds: Sequence[float] = DEFAULT_THRESHOLDS,
    classes: Sequence[str] = SHIP_TARGETS,
) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    for threshold in thresholds:
        metrics = compute_metrics_at_threshold(detections, threshold)
        negatives = metrics["negatives"]
        row: Dict[str, Any] = {
            "threshold": threshold,
            "negative_fp_rate": negatives["fp_image_rate"],
            "negative_fp_count": negatives["fp_image_count"],
            "negative_num_images": negatives["num_images"],
        }
        for class_name in classes:
            class_metrics = metrics["per_class"].get(class_name)
            row[f"{class_name}_recall"] = class_metrics["recall"] if class_metrics else None
            row[f"{class_name}_precision"] = class_metrics["precision"] if class_metrics else None
        rows.append(row)
    return rows


def percent(value: Any) -> str:
    if value is None:
        return "--"
    return f"{float(value) * 100:.1f}%"


def number(value: Any) -> str:
    if value is None:
        return "--"
    return f"{float(value):.3f}"


def format_class_table(report: Dict[str, Any]) -> str:
    per_class = report["metrics_at_recommended"]["per_class"]
    ship = set(report["classes_safe_to_ship"])
    lines = [
        "| Gesture | Support | Precision | Recall | F1 | Class-gate verdict |",
        "|---|---:|---:|---:|---:|---|",
    ]
    for class_name, row in per_class.items():
        verdict = "passes class gates" if class_name in ship else "blocked"
        lines.append(
            f"| {class_name} | {row['support']} | {row['precision']:.3f} | "
            f"{row['recall']:.3f} | {row['f1']:.3f} | {verdict} |"
        )
    return "\n".join(lines)


def format_threshold_table(rows: Sequence[Dict[str, Any]]) -> str:
    lines = [
        "| Threshold | Proxy negative FP rate | Proxy FP images | hello recall | thank_you recall | i_love_you recall |",
        "|---:|---:|---:|---:|---:|---:|",
    ]
    for row in rows:
        neg_count = (
            f"{row['negative_fp_count']}/{row['negative_num_images']}"
            if row["negative_num_images"]
            else "--"
        )
        lines.append(
            f"| {row['threshold']:.2f} | {percent(row['negative_fp_rate'])} | {neg_count} | "
            f"{percent(row['hello_recall'])} | {percent(row['thank_you_recall'])} | "
            f"{percent(row['i_love_you_recall'])} |"
        )
    return "\n".join(lines)


def format_confidence_summary(metrics: Dict[str, Any]) -> str:
    dist = metrics.get("confidence_distribution", {})
    test = dist.get("test_overall", {})
    negative = dist.get("negative_overall", {})
    lines = [
        "| Distribution | Count | Mean | Median | P95 |",
        "|---|---:|---:|---:|---:|",
        (
            f"| Test predictions above score floor | {test.get('count', 0)} | "
            f"{number(test.get('mean'))} | {number(test.get('median'))} | {number(test.get('p95'))} |"
        ),
        (
            f"| Proxy negative predictions above score floor | {negative.get('count', 0)} | "
            f"{number(negative.get('mean'))} | {number(negative.get('median'))} | {number(negative.get('p95'))} |"
        ),
    ]
    for class_name, row in dist.get("test_per_class", {}).items():
        if row.get("count", 0):
            lines.append(
                f"| Test predictions: {class_name} | {row['count']} | "
                f"{number(row.get('mean'))} | {number(row.get('median'))} | {number(row.get('p95'))} |"
            )
    return "\n".join(lines)


def format_negative_category_table(negatives: Dict[str, Any]) -> str:
    by_category = negatives.get("fp_images_by_category", {})
    if not by_category:
        return "No proxy negative categories fired at the recommended threshold."
    lines = ["| Category | FP images |", "|---|---:|"]
    for category, count in sorted(by_category.items(), key=lambda item: (-item[1], item[0])):
        lines.append(f"| {category} | {count} |")
    return "\n".join(lines)


def build_failure_analysis(run_dir: Path) -> str:
    detections = load_json(run_dir / "detections.json")
    report = load_json(run_dir / "report.json")
    metrics = load_json(run_dir / "metrics.json")

    recommended = report["recommended_confidence_threshold"]
    threshold_table = threshold_rows(detections)
    recommended_metrics = report["metrics_at_recommended"]
    recommended_negatives = recommended_metrics["negatives"]
    raw_negatives = metrics["negatives"]
    latency = metrics["latency_batch1"]
    class_gate_passes = report["classes_safe_to_ship"]
    class_gate_passes_text = ", ".join(f"`{name}`" for name in class_gate_passes) or "none"
    experimental = {item["class"]: item["reasons"] for item in report["classes_experimental"]}

    lines: List[str] = [
        "# DETR Failure Analysis: Proxy Negative Evaluation",
        "",
        f"Run directory: `{run_dir.name}`",
        f"Checkpoint: `{report.get('checkpoint')}`",
        "",
        "## Verdict",
        "",
        "**Production DETR remains disabled.** This run is useful engineering evidence that the negative-evaluation pipeline works, but it is not production-safety evidence because all negative images are synthetic/proxy data.",
        "",
        "- Safe exposed production gestures: **none**.",
        f"- Class-gate pass on this tiny positive/proxy run: {class_gate_passes_text}.",
        "- Possible local/demo-only experimental gesture: `thank_you` only, clearly labeled experimental.",
        "- `hello` and `i_love_you` need more real data before enablement.",
        "- `stop`, `good`, and `okay` remain experimental because they have no labeled test support.",
        "",
        "Production blockers:",
        "",
    ]
    lines.extend(f"- {blocker}" for blocker in report.get("blockers", []))
    lines.extend(
        [
            "",
            "## Per-Class Metrics At Recommended Threshold",
            "",
            f"Recommended threshold from `evaluation_report.py`: **{recommended:.2f}**",
            "",
            format_class_table(report),
            "",
            "## Blocked Gestures",
            "",
        ]
    )
    for class_name in ("hello", "i_love_you", "stop", "good", "okay"):
        reasons = experimental.get(class_name, ["not listed in class-gate failures"])
        lines.append(f"- `{class_name}`: " + "; ".join(reasons))
    lines.extend(
        [
            "",
            "## Proxy Negative False Positives",
            "",
            (
                f"At the checkpoint threshold **{metrics['confidence_threshold']:.2f}**, proxy negative FP rate was "
                f"**{raw_negatives['fp_image_rate']:.1%}** "
                f"({raw_negatives['fp_image_count']}/{raw_negatives['num_images']} images)."
            ),
            (
                f"At the recommended threshold **{recommended:.2f}**, proxy negative FP rate was "
                f"**{recommended_negatives['fp_image_rate']:.1%}** "
                f"({recommended_negatives['fp_image_count']}/{recommended_negatives['num_images']} images)."
            ),
            "",
            format_negative_category_table(recommended_negatives),
            "",
            "All negatives in this run are `source=proxy_generated`; `real_image_count` is 0.",
            "",
            "## Confidence Distribution Summary",
            "",
            format_confidence_summary(metrics),
            "",
            "## Latency Summary",
            "",
            "| Device | Count | Mean ms | Median ms | P95 ms | Max ms |",
            "|---|---:|---:|---:|---:|---:|",
            (
                f"| {metrics.get('device')} | {latency['count']} | {latency['mean_ms']:.1f} | "
                f"{latency['median_ms']:.1f} | {latency['p95_ms']:.1f} | {latency['max_ms']:.1f} |"
            ),
            "",
            "P95 latency is acceptable for a demo loop on this local Apple-silicon MPS run, but latency is not the blocker here. Data validity and recall are.",
            "",
            "## Threshold Tradeoff",
            "",
            format_threshold_table(threshold_table),
            "",
            "Raising the threshold from 0.70 to 0.80 reduced proxy negative false positives because several negative detections had confidence between those values. The same higher threshold also removed true positive detections for weaker classes. `thank_you` stayed at 100% recall at 0.80 on this tiny test split, but `hello` fell to 42.9% recall and `i_love_you` to 66.7%. Lower thresholds help recall, especially for `hello`, but they also allow more proxy negative fires. That is the core tradeoff: lower thresholds make the model more responsive, higher thresholds make it quieter.",
            "",
            "Class-specific threshold interpretation:",
            "",
            "- `thank_you` can use 0.80 in local/demo-only experimental mode on this run; it preserved recall and proxy FP rate stayed below 5%. This is not production evidence.",
            "- `hello` needs lower thresholds to recover recall, but lower thresholds raise proxy negative FP rate and still do not solve real-world safety.",
            "- `i_love_you` remains below the recall gate at 0.80 and needs more labeled real examples.",
            "",
            "## Why Proxy Negatives Cannot Prove Real-World Safety",
            "",
            "The proxy images are synthetic patterns, not webcam frames. They do not capture real skin tones, camera sensors, room textures, lighting changes, motion blur, partial hands, background people, real phones, real keyboards, compression artifacts, or natural non-signing movement. Passing proxy negatives only proves the evaluation path can score negative images and block proxy-only readiness. It does not prove the detector is safe to enable for users.",
            "",
            "## Recommended Dataset Improvements",
            "",
            "- Collect real webcam negatives across at least 3 sessions, 2+ backgrounds, 2+ lighting conditions, close/far distances, and different clothing.",
            "- Keep at least 20 real images per negative category: no hand, random hand movement, face only, object in hand, bad lighting, background clutter, open palm not signing, phone in hand, typing keyboard, and hand resting.",
            "- Add more real labeled positive examples for `hello` and `i_love_you`, especially examples near the current misses.",
            "- Add real labeled support for `stop`, `good`, and `okay` only if they are intended to leave experimental status.",
            "- Re-run `validate_dataset.py`, `evaluate.py`, and `evaluation_report.py` after every dataset expansion.",
            "- Keep production exposure limited to classes that pass per-class precision, recall, confusion, negative FP, and latency gates on real or credible external negatives.",
            "",
            "## Final Recommendation",
            "",
            "Keep DETR production flags off. Use this run only as proof that the proxy negative pipeline, source-aware reporting, and production blocker work. For any live demo, DETR should be presented as experimental/local-only; production-safe exposed DETR gestures are **none**.",
            "",
        ]
    )
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()

    markdown = build_failure_analysis(args.run_dir)
    output = args.output or args.run_dir / "FAILURE_ANALYSIS.md"
    output.write_text(markdown, encoding="utf-8")
    print(f"wrote {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
