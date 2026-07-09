"""Tests for the DETR gesture evaluation suite's pure logic
(backend/ml/detr_gesture/evaluation_report.py): box math, the two
matchings, threshold-dependent metrics, the sweep + recommendation, and
the ship/experimental gate verdicts. All torch-free by design -- the
report module must stay runnable without a model so verdicts can be
recomputed offline from a saved detections.json.
"""
from __future__ import annotations

import json

import pytest

from ml.detr_gesture.evaluation_report import (
    GateConfig,
    build_report,
    classify_classes,
    compute_metrics_at_threshold,
    confidence_distribution,
    iou_cxcywh,
    latency_summary,
    match_image,
    percentile,
    recommend_threshold,
    sweep_thresholds,
)
from ml.detr_gesture.failure_analysis import build_failure_analysis, threshold_rows

CLASSES = ["hello", "thank_you", "i_love_you", "stop", "good", "okay"]


def pred(label_id, score, box):
    return {"label_id": label_id, "score": score, "box_cxcywh": list(box)}


def gt(label_id, box):
    return {"label_id": label_id, "box_cxcywh": list(box)}


# ── box math ─────────────────────────────────────────────────────────────


def test_iou_cxcywh_identical_disjoint_partial():
    box = (0.5, 0.5, 0.2, 0.2)
    assert iou_cxcywh(box, box) == pytest.approx(1.0)
    assert iou_cxcywh(box, (0.1, 0.1, 0.05, 0.05)) == 0.0
    # shifted by half a width: intersection 0.1x0.2, union 0.06
    assert iou_cxcywh(box, (0.6, 0.5, 0.2, 0.2)) == pytest.approx(1 / 3, abs=1e-6)


def test_percentile_and_latency_summary():
    assert percentile([], 50) == 0.0
    assert percentile([1, 2, 3, 4], 50) == pytest.approx(2.5)
    assert percentile([1, 2, 3, 4], 100) == pytest.approx(4.0)
    summary = latency_summary([0.010, 0.020, 0.030])
    assert summary["count"] == 3
    assert summary["median_ms"] == pytest.approx(20.0)
    assert summary["p95_ms"] <= summary["max_ms"] == pytest.approx(30.0)


# ── matching ─────────────────────────────────────────────────────────────


def test_match_image_tp_fp_fn_and_confusion():
    gts = [gt(0, (0.3, 0.3, 0.2, 0.2)), gt(2, (0.7, 0.7, 0.2, 0.2))]
    preds = [
        pred(0, 0.9, (0.3, 0.3, 0.2, 0.2)),  # correct class, correct place -> TP
        pred(1, 0.8, (0.7, 0.7, 0.2, 0.2)),  # wrong class on gt[1] -> FP + confusion
        pred(3, 0.7, (0.1, 0.9, 0.06, 0.06)),  # fires on nothing -> background FP
    ]
    result = match_image(preds, gts, iou_threshold=0.5)

    assert [(p, g) for p, g, _ in result["tp"]] == [(0, 0)]
    assert sorted(result["fp"]) == [1, 2]
    assert result["fn"] == [1]  # gt[1] never got a same-class prediction

    confusion = {(g, p) for g, p, _ in result["confusion_pairs"]}
    assert confusion == {(0, 0), (1, 1)}  # gt[1] WAS localized, just as the wrong class
    assert result["background_preds"] == [2]
    assert result["missed_gts"] == []


def make_detections(test_images, negative_images=(), classes=CLASSES):
    return {
        "checkpoint": "test.pt",
        "classes": list(classes),
        "iou_threshold": 0.5,
        "score_floor": 0.05,
        "test_images": list(test_images),
        "negative_images": list(negative_images),
    }


def test_compute_metrics_counts_confusion_and_negatives():
    box = (0.5, 0.5, 0.2, 0.2)
    detections = make_detections(
        test_images=[
            {"image": "a.jpg", "gt": [gt(0, box)], "preds": [pred(0, 0.9, box)]},   # TP
            {"image": "b.jpg", "gt": [gt(0, box)], "preds": [pred(3, 0.8, box)]},   # confused 0->3
        ],
        negative_images=[
            {"image": "n1.jpg", "category": "no_hand", "preds": [pred(2, 0.7, box)]},
            {"image": "n2.jpg", "category": "face_only", "preds": []},
        ],
    )
    metrics = compute_metrics_at_threshold(detections, 0.5)

    hello = metrics["per_class"]["hello"]
    assert (hello["tp"], hello["fp"], hello["fn"], hello["support"]) == (1, 0, 1, 2)
    assert hello["precision"] == 1.0 and hello["recall"] == 0.5
    stop = metrics["per_class"]["stop"]
    assert stop["fp"] == 1  # the wrong-class fire is stop's false positive

    assert metrics["confusion_matrix"]["matrix"]["hello"]["stop"] == 1
    assert metrics["confusion_rates"]["hello"]["stop"] == pytest.approx(0.5)

    negatives = metrics["negatives"]
    assert negatives["num_images"] == 2
    assert negatives["fp_image_count"] == 1
    assert negatives["fp_image_rate"] == pytest.approx(0.5)
    assert negatives["fp_images_by_category"] == {"no_hand": 1}


def test_threshold_hides_low_confidence_preds():
    box = (0.5, 0.5, 0.2, 0.2)
    detections = make_detections(
        [{"image": "a.jpg", "gt": [gt(0, box)], "preds": [pred(0, 0.3, box)]}]
    )
    low = compute_metrics_at_threshold(detections, 0.2)
    high = compute_metrics_at_threshold(detections, 0.5)
    assert low["per_class"]["hello"]["tp"] == 1
    assert high["per_class"]["hello"]["tp"] == 0
    assert high["per_class"]["hello"]["fn"] == 1


# ── sweep + recommendation ───────────────────────────────────────────────


def test_recommend_threshold_respects_negative_gate_and_prefers_higher():
    box = (0.5, 0.5, 0.2, 0.2)
    detections = make_detections(
        # real gesture always detected with high confidence
        [{"image": "a.jpg", "gt": [gt(0, box)], "preds": [pred(0, 0.9, box)]}],
        # negative image fires, but only below 0.4
        [{"image": "n.jpg", "category": "clutter", "preds": [pred(1, 0.35, box)]}],
    )
    sweep = sweep_thresholds(detections, [0.2, 0.5, 0.8])
    recommended, satisfiable = recommend_threshold(sweep, max_negative_fp_rate=0.0)
    assert satisfiable
    # 0.5 and 0.8 both give perfect F1 and a quiet negative; tie breaks HIGH
    assert recommended == pytest.approx(0.8)

    # impossible gate: negative fires at every threshold below TP score
    detections["negative_images"][0]["preds"] = [pred(1, 0.95, box)]
    sweep = sweep_thresholds(detections, [0.2, 0.5, 0.8])
    _, satisfiable = recommend_threshold(sweep, max_negative_fp_rate=0.0)
    assert not satisfiable

    # no negative split means the false-positive gate is unmeasured, not passed
    no_negative_sweep = sweep_thresholds(make_detections(detections["test_images"], []), [0.2, 0.5])
    _, satisfiable = recommend_threshold(no_negative_sweep, max_negative_fp_rate=0.0)
    assert not satisfiable


# ── gates + verdicts ─────────────────────────────────────────────────────


def stub_metrics(per_class, confusion_rates=None):
    return {"per_class": per_class, "confusion_rates": confusion_rates or {}}


def row(support, precision, recall):
    return {"support": support, "tp": 0, "fp": 0, "fn": 0,
            "precision": precision, "recall": recall, "f1": 0.0,
            "tp_iou_mean": None, "tp_iou_median": None}


def test_classify_classes_ship_vs_experimental():
    metrics = stub_metrics(
        {
            "hello": row(10, 0.95, 0.90),          # ships
            "stop": row(10, 0.50, 0.90),           # precision fail
            "good": row(10, 0.95, 0.95),           # confusion fail (below)
            "okay": row(0, 0.0, 0.0),              # unmeasured
        },
        confusion_rates={"good": {"okay": 0.20}},
    )
    verdicts = classify_classes(metrics, GateConfig())
    assert verdicts["ship"] == ["hello"]
    by_name = {item["class"]: item["reasons"] for item in verdicts["experimental"]}
    assert any("precision" in reason for reason in by_name["stop"])
    assert any("confused with 'okay'" in reason for reason in by_name["good"])
    assert any("unmeasured" in reason for reason in by_name["okay"])


def test_build_report_pass_and_fail():
    box = (0.5, 0.5, 0.2, 0.2)
    classes = ["hello", "stop"]
    good = make_detections(
        [
            {"image": f"{i}.jpg", "gt": [gt(0, box)], "preds": [pred(0, 0.9, box)]}
            for i in range(5)
        ],
        [{"image": "n.jpg", "category": "no_hand", "preds": []}],
        classes=classes,
    )
    report = build_report(good, GateConfig())
    assert report["production_readiness"] == "pass"
    assert report["classes_safe_to_ship"] == ["hello"]
    # 'stop' has no test examples: experimental, never silently shipped
    assert report["classes_experimental"][0]["class"] == "stop"
    assert 0.05 <= report["recommended_confidence_threshold"] <= 0.9

    # same detections but no negative split at all -> blocked by default
    no_negatives = make_detections(good["test_images"], [], classes=classes)
    blocked = build_report(no_negatives, GateConfig())
    assert blocked["production_readiness"] == "fail"
    assert blocked["negative_gate_satisfiable"] is False
    assert any("negative split missing" in b for b in blocked["blockers"])


def test_build_report_blocks_proxy_only_negatives_even_when_quiet():
    box = (0.5, 0.5, 0.2, 0.2)
    detections = make_detections(
        [
            {"image": f"{i}.jpg", "gt": [gt(0, box)], "preds": [pred(0, 0.9, box)]}
            for i in range(5)
        ],
        [
            {
                "image": "proxy_no_hand.jpg",
                "category": "no_hand",
                "source": "proxy_generated",
                "generated": True,
                "limitation": "synthetic/proxy negative image, not real-world webcam validation",
                "preds": [],
            }
        ],
        classes=["hello"],
    )

    report = build_report(detections, GateConfig())
    negatives = report["metrics_at_recommended"]["negatives"]

    assert negatives["proxy_only"] is True
    assert negatives["sources"] == {"proxy_generated": 1}
    assert negatives["proxy_image_count"] == 1
    assert negatives["real_image_count"] == 0
    assert report["production_readiness"] == "fail"
    assert any("proxy/synthetic" in blocker for blocker in report["blockers"])


def test_failure_analysis_threshold_rows_include_proxy_negative_tradeoffs():
    box = (0.5, 0.5, 0.2, 0.2)
    detections = make_detections(
        [{"image": "hello.jpg", "gt": [gt(0, box)], "preds": [pred(0, 0.75, box)]}],
        [
            {
                "image": "proxy.jpg",
                "category": "random_hand_movement",
                "source": "proxy_generated",
                "generated": True,
                "preds": [pred(0, 0.65, box)],
            }
        ],
        classes=["hello", "thank_you", "i_love_you"],
    )

    rows = threshold_rows(detections, thresholds=[0.6, 0.8])

    assert rows[0]["negative_fp_rate"] == pytest.approx(1.0)
    assert rows[0]["hello_recall"] == pytest.approx(1.0)
    assert rows[1]["negative_fp_rate"] == pytest.approx(0.0)
    assert rows[1]["hello_recall"] == pytest.approx(0.0)


def test_failure_analysis_markdown_blocks_proxy_only_production(tmp_path):
    box = (0.5, 0.5, 0.2, 0.2)
    detections = make_detections(
        [
            {"image": "hello.jpg", "gt": [gt(0, box)], "preds": [pred(0, 0.9, box)]},
            {"image": "thank_you.jpg", "gt": [gt(1, box)], "preds": [pred(1, 0.9, box)]},
            {"image": "i_love_you.jpg", "gt": [gt(2, box)], "preds": [pred(2, 0.9, box)]},
        ],
        [
            {
                "image": "proxy.jpg",
                "category": "no_hand",
                "source": "proxy_generated",
                "generated": True,
                "limitation": "synthetic/proxy negative image, not real-world webcam validation",
                "preds": [],
            }
        ],
    )
    report = build_report(detections, GateConfig(), thresholds=[0.8])
    metrics = {
        "confidence_threshold": 0.7,
        "device": "cpu",
        "latency_batch1": {
            "count": 3,
            "mean_ms": 10.0,
            "median_ms": 9.0,
            "p95_ms": 12.0,
            "max_ms": 13.0,
        },
        "negatives": {
            "num_images": 1,
            "fp_image_count": 0,
            "fp_image_rate": 0.0,
            "fp_images_by_category": {},
        },
        "confidence_distribution": {
            "test_overall": {"count": 3, "mean": 0.9, "median": 0.9, "p95": 0.9},
            "negative_overall": {"count": 0, "mean": 0.0, "median": 0.0, "p95": 0.0},
            "test_per_class": {},
        },
    }
    (tmp_path / "detections.json").write_text(json.dumps(detections), encoding="utf-8")
    (tmp_path / "report.json").write_text(json.dumps(report), encoding="utf-8")
    (tmp_path / "metrics.json").write_text(json.dumps(metrics), encoding="utf-8")

    markdown = build_failure_analysis(tmp_path)

    assert "Production DETR remains disabled" in markdown
    assert "Safe exposed production gestures: **none**" in markdown
    assert "proxy/synthetic" in markdown


def test_confidence_distribution_counts():
    box = (0.5, 0.5, 0.2, 0.2)
    detections = make_detections(
        [{"image": "a.jpg", "gt": [gt(0, box)],
          "preds": [pred(0, 0.9, box), pred(1, 0.2, box)]}],
        [{"image": "n.jpg", "category": None, "preds": [pred(2, 0.6, box)]}],
    )
    dist = confidence_distribution(detections)
    assert dist["test_overall"]["count"] == 2
    assert sum(dist["test_overall"]["counts"]) == 2
    assert dist["test_per_class"]["hello"]["count"] == 1
    assert dist["negative_overall"]["count"] == 1
