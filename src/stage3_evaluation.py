"""Evaluate Stage 3 language predictions against human gold labels."""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from typing import Any


VALID_GOLD_LABELS = ("hi", "en", "other", "uncertain")
VALID_CONFIDENCE = {"high", "medium", "low"}
EVALUATION_LABELS = ("hi", "en", "other", "uncertain")
CLEAR_LABELS = ("hi", "en", "other")


def load_json(path: str | Path) -> Any:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_json(path: str | Path, payload: Any) -> Path:
    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    return output_path


def flatten_tokens(annotation_doc: dict[str, Any]) -> list[dict[str, Any]]:
    if isinstance(annotation_doc.get("tokens"), list):
        return list(annotation_doc["tokens"])

    tokens: list[dict[str, Any]] = []
    for segment in annotation_doc.get("segments", []):
        for token in segment.get("tokens", []):
            item = dict(token)
            item.setdefault("segment_id", segment.get("segment_id") or segment.get("utt_id"))
            item.setdefault("utt_id", segment.get("utt_id"))
            item.setdefault("reference", segment.get("reference"))
            item.setdefault("prediction", segment.get("prediction"))
            item.setdefault("segment_categories", segment.get("categories", []))
            tokens.append(item)
    return tokens


def validate_gold_annotations(annotation_doc: dict[str, Any], *, expected_tokens: int = 200) -> dict[str, Any]:
    tokens = flatten_tokens(annotation_doc)
    errors: list[str] = []
    warnings: list[str] = []
    if len(tokens) != expected_tokens:
        errors.append(f"Expected {expected_tokens} tokens, found {len(tokens)}.")

    ids = [token.get("token_id") for token in tokens]
    for token_id, count in Counter(ids).items():
        if token_id is None:
            errors.append("One or more tokens are missing token_id.")
        elif count > 1:
            errors.append(f"Duplicate token_id: {token_id}")

    for index, token in enumerate(tokens):
        token_id = token.get("token_id", f"index_{index}")
        label = token.get("gold_language")
        confidence = token.get("annotator_confidence")
        status = token.get("status")
        if label is None:
            errors.append(f"{token_id}: missing gold_language.")
        elif label not in VALID_GOLD_LABELS:
            errors.append(f"{token_id}: invalid gold_language {label!r}.")
        if confidence is not None and confidence not in VALID_CONFIDENCE:
            errors.append(f"{token_id}: invalid annotator_confidence {confidence!r}.")
        if status != "complete":
            errors.append(f"{token_id}: status is {status!r}, expected 'complete'.")
        for field in ("stage3_1_prediction", "stage3_2_prediction"):
            if token.get(field) is None:
                errors.append(f"{token_id}: missing {field}.")

    distribution = Counter(token.get("gold_language") for token in tokens)
    status_distribution = Counter(token.get("status") for token in tokens)
    confidence_distribution = Counter(token.get("annotator_confidence") for token in tokens)
    return {
        "valid": not errors,
        "errors": errors,
        "warnings": warnings,
        "total_tokens": len(tokens),
        "gold_label_distribution": {label: distribution.get(label, 0) for label in VALID_GOLD_LABELS},
        "status_distribution": dict(status_distribution),
        "confidence_distribution": dict(confidence_distribution),
    }


def safe_divide(numerator: float, denominator: float) -> float:
    return numerator / denominator if denominator else 0.0


def confusion_matrix(tokens: list[dict[str, Any]], prediction_field: str, labels: tuple[str, ...]) -> dict[str, dict[str, int]]:
    matrix = {gold: {prediction: 0 for prediction in labels} for gold in labels}
    for token in tokens:
        gold = token.get("gold_language")
        prediction = token.get(prediction_field)
        if gold not in matrix:
            continue
        if prediction not in matrix[gold]:
            matrix[gold][prediction] = 0
        matrix[gold][prediction] += 1
    return matrix


def classification_metrics(tokens: list[dict[str, Any]], prediction_field: str, labels: tuple[str, ...]) -> dict[str, Any]:
    matrix = confusion_matrix(tokens, prediction_field, labels)
    total = len(tokens)
    correct = sum(1 for token in tokens if token.get("gold_language") == token.get(prediction_field))
    per_class: dict[str, dict[str, float | int]] = {}
    weighted_f1_total = 0.0
    macro_precision_total = 0.0
    macro_recall_total = 0.0
    macro_f1_total = 0.0

    for label in labels:
        tp = matrix.get(label, {}).get(label, 0)
        fp = sum(matrix.get(gold, {}).get(label, 0) for gold in labels if gold != label)
        fn = sum(count for pred, count in matrix.get(label, {}).items() if pred != label)
        support = sum(matrix.get(label, {}).values())
        precision = safe_divide(tp, tp + fp)
        recall = safe_divide(tp, tp + fn)
        f1 = safe_divide(2 * precision * recall, precision + recall)
        per_class[label] = {
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "support": support,
            "true_positive": tp,
            "false_positive": fp,
            "false_negative": fn,
        }
        macro_precision_total += precision
        macro_recall_total += recall
        macro_f1_total += f1
        weighted_f1_total += f1 * support

    accuracy = safe_divide(correct, total)
    return {
        "total_tokens": total,
        "correct": correct,
        "accuracy": accuracy,
        "precision": accuracy,
        "recall": accuracy,
        "f1": accuracy,
        "macro_precision": safe_divide(macro_precision_total, len(labels)),
        "macro_recall": safe_divide(macro_recall_total, len(labels)),
        "macro_f1": safe_divide(macro_f1_total, len(labels)),
        "weighted_f1": safe_divide(weighted_f1_total, total),
        "labels": list(labels),
        "per_class": per_class,
        "confusion_matrix": matrix,
    }


def evaluate_prediction_field(tokens: list[dict[str, Any]], prediction_field: str) -> dict[str, Any]:
    strict_tokens = [token for token in tokens if token.get("gold_language") in EVALUATION_LABELS]
    clear_tokens = [token for token in tokens if token.get("gold_language") in CLEAR_LABELS]
    return {
        "strict": classification_metrics(strict_tokens, prediction_field, EVALUATION_LABELS),
        "clear_label": classification_metrics(clear_tokens, prediction_field, CLEAR_LABELS),
    }


def compare_metrics(stage3_1: dict[str, Any], stage3_2: dict[str, Any]) -> dict[str, Any]:
    comparison: dict[str, Any] = {}
    for mode in ("strict", "clear_label"):
        comparison[mode] = {}
        for metric in ("accuracy", "macro_f1", "weighted_f1"):
            left = stage3_1[mode][metric]
            right = stage3_2[mode][metric]
            comparison[mode][metric] = {
                "stage3_1": left,
                "stage3_2": right,
                "stage3_2_minus_stage3_1": right - left,
            }
    return comparison


def error_bucket(token: dict[str, Any]) -> str:
    gold = token.get("gold_language")
    stage3_1 = token.get("stage3_1_prediction")
    stage3_2 = token.get("stage3_2_prediction")
    s31_correct = stage3_1 == gold
    s32_correct = stage3_2 == gold
    if not s31_correct and s32_correct:
        return "stage3_1_wrong_stage3_2_correct"
    if s31_correct and not s32_correct:
        return "stage3_1_correct_stage3_2_wrong"
    if not s31_correct and not s32_correct:
        return "both_wrong"
    return "both_correct"


def compact_token(token: dict[str, Any]) -> dict[str, Any]:
    return {
        "token_id": token.get("token_id"),
        "segment_id": token.get("segment_id") or token.get("utt_id"),
        "token": token.get("token"),
        "gold_language": token.get("gold_language"),
        "stage3_1_prediction": token.get("stage3_1_prediction"),
        "stage3_2_prediction": token.get("stage3_2_prediction"),
        "script": token.get("script"),
        "stage3_2_confidence": token.get("stage3_2_confidence"),
        "lexical_normalization": token.get("lexical_normalization", []),
        "context": token.get("context"),
    }


def error_analysis(tokens: list[dict[str, Any]]) -> dict[str, Any]:
    buckets = {
        "stage3_1_wrong_stage3_2_correct": [],
        "stage3_1_correct_stage3_2_wrong": [],
        "both_wrong": [],
        "both_correct": [],
    }
    for token in tokens:
        buckets[error_bucket(token)].append(compact_token(token))
    return {
        "counts": {bucket: len(items) for bucket, items in buckets.items()},
        "examples": buckets,
    }


def representative_examples(analysis: dict[str, Any], limit: int = 15) -> dict[str, list[dict[str, Any]]]:
    result: dict[str, list[dict[str, Any]]] = {}
    priority_terms = {"लिनक्स", "ट्यूटोरियल", "डिजाइन", "linux", "tutorial", "design"}
    for bucket, items in analysis["examples"].items():
        sorted_items = sorted(
            items,
            key=lambda item: (
                item.get("token") not in priority_terms,
                not item.get("lexical_normalization"),
                item.get("segment_id") or "",
                item.get("token_id") or "",
            ),
        )
        result[bucket] = sorted_items[:limit]
    return result


def format_percent(value: float) -> str:
    return f"{value:.4f}"


def summary_text(
    gold_validation: dict[str, Any],
    stage3_1: dict[str, Any],
    stage3_2: dict[str, Any],
    comparison: dict[str, Any],
    analysis: dict[str, Any],
    *,
    gold_file: str | Path,
) -> str:
    lines = [
        "Stage 3 Language Attribution Evaluation",
        "=======================================",
        "",
        f"Gold file: {gold_file}",
        "Scope: 200-token human-verified evaluation subset only; not dataset-wide MUCS performance.",
        "",
        "Gold validation: PASSED" if gold_validation["valid"] else "Gold validation: FAILED",
        f"Gold label distribution: {gold_validation['gold_label_distribution']}",
        "",
        "Strict evaluation (uncertain included as a class):",
        f"Stage 3.1 accuracy={format_percent(stage3_1['strict']['accuracy'])} macro_f1={format_percent(stage3_1['strict']['macro_f1'])} weighted_f1={format_percent(stage3_1['strict']['weighted_f1'])}",
        f"Stage 3.2 accuracy={format_percent(stage3_2['strict']['accuracy'])} macro_f1={format_percent(stage3_2['strict']['macro_f1'])} weighted_f1={format_percent(stage3_2['strict']['weighted_f1'])}",
        f"Stage 3.2 - Stage 3.1 accuracy={format_percent(comparison['strict']['accuracy']['stage3_2_minus_stage3_1'])} macro_f1={format_percent(comparison['strict']['macro_f1']['stage3_2_minus_stage3_1'])} weighted_f1={format_percent(comparison['strict']['weighted_f1']['stage3_2_minus_stage3_1'])}",
        "",
        "Clear-label evaluation (gold uncertain excluded):",
        f"Stage 3.1 accuracy={format_percent(stage3_1['clear_label']['accuracy'])} macro_f1={format_percent(stage3_1['clear_label']['macro_f1'])} weighted_f1={format_percent(stage3_1['clear_label']['weighted_f1'])}",
        f"Stage 3.2 accuracy={format_percent(stage3_2['clear_label']['accuracy'])} macro_f1={format_percent(stage3_2['clear_label']['macro_f1'])} weighted_f1={format_percent(stage3_2['clear_label']['weighted_f1'])}",
        f"Stage 3.2 - Stage 3.1 accuracy={format_percent(comparison['clear_label']['accuracy']['stage3_2_minus_stage3_1'])} macro_f1={format_percent(comparison['clear_label']['macro_f1']['stage3_2_minus_stage3_1'])} weighted_f1={format_percent(comparison['clear_label']['weighted_f1']['stage3_2_minus_stage3_1'])}",
        "",
        f"Error bucket counts: {analysis['counts']}",
    ]
    return "\n".join(lines) + "\n"


def run_evaluation(gold_file: str | Path, output_dir: str | Path = "outputs/stage3_evaluation") -> dict[str, Any]:
    annotation_doc = load_json(gold_file)
    gold_validation = validate_gold_annotations(annotation_doc)
    if not gold_validation["valid"]:
        raise ValueError("Gold validation failed: " + "; ".join(gold_validation["errors"][:10]))

    tokens = flatten_tokens(annotation_doc)
    stage3_1 = evaluate_prediction_field(tokens, "stage3_1_prediction")
    stage3_2 = evaluate_prediction_field(tokens, "stage3_2_prediction")
    comparison = compare_metrics(stage3_1, stage3_2)
    analysis = error_analysis(tokens)
    reps = representative_examples(analysis)

    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    write_json(output_path / "gold_validation.json", gold_validation)
    write_json(output_path / "stage3_1_metrics.json", stage3_1)
    write_json(output_path / "stage3_2_metrics.json", stage3_2)
    write_json(output_path / "comparison.json", comparison)
    write_json(output_path / "confusion_matrix_stage3_1.json", stage3_1["strict"]["confusion_matrix"])
    write_json(output_path / "confusion_matrix_stage3_2.json", stage3_2["strict"]["confusion_matrix"])
    write_json(output_path / "error_analysis.json", analysis)
    write_json(output_path / "representative_examples.json", reps)
    (output_path / "summary.txt").write_text(
        summary_text(gold_validation, stage3_1, stage3_2, comparison, analysis, gold_file=gold_file),
        encoding="utf-8",
    )
    return {
        "gold_validation": gold_validation,
        "stage3_1": stage3_1,
        "stage3_2": stage3_2,
        "comparison": comparison,
        "error_analysis": analysis,
        "representative_examples": reps,
    }
