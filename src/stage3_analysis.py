"""Stage 3.1 Qwen script-analysis utilities.

This module analyzes Unicode script behavior in MUCS references and Qwen ASR
predictions. Labels such as ``hi`` and ``en`` are script classes only; they are
not asserted to be true word-level language labels.
"""

from __future__ import annotations

import json
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Optional


ANALYSIS_VERSION = "stage3.1-qwen-script-analysis-v1"
SCRIPT_LABELS = ["hi", "en", "other", "mixed"]
PRIMARY_SCRIPT_LABELS = ["hi", "en", "other"]
TRANSLITERATION_EQUIVALENTS = {
    ("slide", "स्लाइड"),
    ("slide", "सलाईड"),
    ("slide", "सलाईड़"),
    ("insert", "इन्सर्ट"),
    ("insert", "इंसर्ट"),
    ("font", "फॉन्ट"),
    ("design", "डिजाइन"),
    ("copy", "कॉपी"),
    ("tutorial", "ट्यूटोरियल"),
    ("spoken", "स्पोकन"),
    ("background", "बैकग्राउंड"),
    ("layout", "लेआउट"),
}


def tokenize(text: str) -> list[str]:
    """Whitespace tokenizer with light punctuation splitting for diagnostics."""

    if not text:
        return []
    return re.findall(r"[\w\u0900-\u097F]+|[^\w\s]", text, flags=re.UNICODE)


def classify_script(token: str) -> str:
    has_devanagari = any("\u0900" <= char <= "\u097f" for char in token)
    has_latin = any(("a" <= char <= "z") or ("A" <= char <= "Z") for char in token)
    if has_devanagari and has_latin:
        return "mixed"
    if has_devanagari:
        return "hi"
    if has_latin:
        return "en"
    return "other"


def script_counts(tokens: list[str]) -> dict[str, int]:
    counts = Counter(classify_script(token) for token in tokens)
    return {label: counts[label] for label in SCRIPT_LABELS}


def script_transitions(tokens: list[str]) -> int:
    scripts = [classify_script(token) for token in tokens]
    comparable = [script for script in scripts if script in {"hi", "en"}]
    return sum(1 for left, right in zip(comparable, comparable[1:]) if left != right)


def has_code_switch(tokens: list[str]) -> bool:
    scripts = {classify_script(token) for token in tokens}
    return "hi" in scripts and "en" in scripts


def analyze_script(text: str) -> dict[str, Any]:
    tokens = tokenize(text)
    counts = script_counts(tokens)
    return {
        "tokens": tokens,
        "counts": counts,
        "script_transitions": script_transitions(tokens),
        "has_code_switch": has_code_switch(tokens),
    }


def align_tokens(reference_tokens: list[str], prediction_tokens: list[str]) -> list[dict[str, Any]]:
    costs = [[0] * (len(prediction_tokens) + 1) for _ in range(len(reference_tokens) + 1)]
    ops = [[""] * (len(prediction_tokens) + 1) for _ in range(len(reference_tokens) + 1)]
    for i in range(1, len(reference_tokens) + 1):
        costs[i][0] = i
        ops[i][0] = "deletion"
    for j in range(1, len(prediction_tokens) + 1):
        costs[0][j] = j
        ops[0][j] = "insertion"

    for i, ref in enumerate(reference_tokens, start=1):
        for j, pred in enumerate(prediction_tokens, start=1):
            choices = [
                (costs[i - 1][j] + 1, "deletion"),
                (costs[i][j - 1] + 1, "insertion"),
                (costs[i - 1][j - 1] + (0 if ref == pred else 1), "equal" if ref == pred else "substitution"),
            ]
            costs[i][j], ops[i][j] = min(choices, key=lambda item: item[0])

    aligned = []
    i = len(reference_tokens)
    j = len(prediction_tokens)
    while i > 0 or j > 0:
        op = ops[i][j]
        if op in {"equal", "substitution"}:
            ref = reference_tokens[i - 1]
            pred = prediction_tokens[j - 1]
            aligned.append(make_alignment_item(ref, pred, op))
            i -= 1
            j -= 1
        elif op == "deletion":
            ref = reference_tokens[i - 1]
            aligned.append(make_alignment_item(ref, None, op))
            i -= 1
        elif op == "insertion":
            pred = prediction_tokens[j - 1]
            aligned.append(make_alignment_item(None, pred, op))
            j -= 1
        else:
            break
    return list(reversed(aligned))


def make_alignment_item(reference_token: Optional[str], prediction_token: Optional[str], operation: str) -> dict[str, Any]:
    reference_script = classify_script(reference_token) if reference_token is not None else None
    prediction_script = classify_script(prediction_token) if prediction_token is not None else None
    return {
        "reference_token": reference_token,
        "prediction_token": prediction_token,
        "operation": operation,
        "reference_script": reference_script,
        "prediction_script": prediction_script,
        "cross_script_substitution": operation == "substitution" and reference_script != prediction_script,
        "same_script_substitution": operation == "substitution" and reference_script == prediction_script,
        "script_change_same_lexical_item": is_transliteration_equivalent(reference_token, prediction_token),
    }


def is_transliteration_equivalent(reference_token: Optional[str], prediction_token: Optional[str]) -> bool:
    if reference_token is None or prediction_token is None:
        return False
    ref = reference_token.casefold()
    pred = prediction_token.casefold()
    return (ref, pred) in TRANSLITERATION_EQUIVALENTS or (pred, ref) in TRANSLITERATION_EQUIVALENTS


def classify_alignment_item(item: dict[str, Any]) -> list[str]:
    categories = []
    op = item["operation"]
    ref_script = item.get("reference_script")
    pred_script = item.get("prediction_script")
    if op == "substitution":
        if ref_script != pred_script:
            categories.append("cross_script_substitution")
        else:
            categories.append("same_script_substitution")
        if item.get("script_change_same_lexical_item"):
            categories.append("possible_transliteration_equivalent")
    elif op == "deletion":
        if ref_script == "hi":
            categories.append("Hindi_token_deletion")
        elif ref_script == "en":
            categories.append("English_token_deletion")
        else:
            categories.append("Other_token_deletion")
    elif op == "insertion":
        if pred_script == "hi":
            categories.append("Hindi_token_insertion")
        elif pred_script == "en":
            categories.append("English_token_insertion")
        else:
            categories.append("Other_token_insertion")
    return categories


def analyze_segment(segment: dict[str, Any]) -> dict[str, Any]:
    reference = segment.get("reference", "")
    prediction = segment.get("prediction", "")
    reference_analysis = analyze_script(reference)
    prediction_analysis = analyze_script(prediction)
    alignment = align_tokens(reference_analysis["tokens"], prediction_analysis["tokens"])
    operation_counts = Counter(item["operation"] for item in alignment)
    category_counts = Counter(category for item in alignment for category in classify_alignment_item(item))

    return {
        "utt_id": segment.get("utt_id"),
        "reference": reference,
        "prediction": prediction,
        "reference_script_counts": reference_analysis["counts"],
        "prediction_script_counts": prediction_analysis["counts"],
        "reference_script_transitions": reference_analysis["script_transitions"],
        "prediction_script_transitions": prediction_analysis["script_transitions"],
        "reference_has_code_switch": reference_analysis["has_code_switch"],
        "prediction_has_code_switch": prediction_analysis["has_code_switch"],
        "alignment_statistics": {label: operation_counts[label] for label in ["equal", "substitution", "deletion", "insertion"]},
        "cross_script_substitutions": category_counts["cross_script_substitution"],
        "same_script_substitutions": category_counts["same_script_substitution"],
        "reference_hi_deletions": category_counts["Hindi_token_deletion"],
        "reference_en_deletions": category_counts["English_token_deletion"],
        "prediction_hi_insertions": category_counts["Hindi_token_insertion"],
        "prediction_en_insertions": category_counts["English_token_insertion"],
        "possible_transliteration_equivalents": category_counts["possible_transliteration_equivalent"],
        "alignment": alignment,
    }


def aggregate_analysis(segment_analyses: list[dict[str, Any]], input_file: str, model_name: str = "") -> dict[str, Any]:
    aggregate = {
        "analysis_version": ANALYSIS_VERSION,
        "input_file": input_file,
        "model_name": model_name,
        "segments_analyzed": len(segment_analyses),
        "reference_tokens": 0,
        "prediction_tokens": 0,
        "reference_script_distribution": Counter(),
        "prediction_script_distribution": Counter(),
        "reference_code_switch_segments": 0,
        "prediction_code_switch_segments": 0,
        "reference_total_script_transitions": 0,
        "prediction_total_script_transitions": 0,
        "alignment": Counter(),
        "cross_script": Counter(),
        "same_script": Counter(),
        "deletion_insertion": Counter(),
        "possible_transliteration_equivalents": 0,
    }
    comparable_total = 0
    comparable_match = 0
    ref_script_totals = Counter()
    pred_script_totals = Counter()
    true_positive_scripts = Counter()

    for segment in segment_analyses:
        ref_counts = segment["reference_script_counts"]
        pred_counts = segment["prediction_script_counts"]
        aggregate["reference_tokens"] += sum(ref_counts.values())
        aggregate["prediction_tokens"] += sum(pred_counts.values())
        aggregate["reference_script_distribution"].update(ref_counts)
        aggregate["prediction_script_distribution"].update(pred_counts)
        aggregate["reference_code_switch_segments"] += int(segment["reference_has_code_switch"])
        aggregate["prediction_code_switch_segments"] += int(segment["prediction_has_code_switch"])
        aggregate["reference_total_script_transitions"] += segment["reference_script_transitions"]
        aggregate["prediction_total_script_transitions"] += segment["prediction_script_transitions"]
        aggregate["alignment"].update(segment["alignment_statistics"])
        aggregate["possible_transliteration_equivalents"] += segment["possible_transliteration_equivalents"]

        for item in segment["alignment"]:
            op = item["operation"]
            ref_script = item.get("reference_script")
            pred_script = item.get("prediction_script")
            if op in {"equal", "substitution"} and ref_script is not None and pred_script is not None:
                comparable_total += 1
                ref_script_totals[ref_script] += 1
                pred_script_totals[pred_script] += 1
                if ref_script == pred_script:
                    comparable_match += 1
                    true_positive_scripts[ref_script] += 1
                if op == "substitution":
                    if ref_script != pred_script:
                        aggregate["cross_script"][f"{ref_script}_to_{pred_script}"] += 1
                    else:
                        aggregate["same_script"][f"{ref_script}_to_{pred_script}"] += 1
            elif op == "deletion":
                aggregate["deletion_insertion"][f"{ref_script}_deletions"] += 1
            elif op == "insertion":
                aggregate["deletion_insertion"][f"{pred_script}_insertions"] += 1

    metrics = script_only_metrics(comparable_match, comparable_total, ref_script_totals, pred_script_totals, true_positive_scripts)
    return normalize_aggregate(aggregate, metrics)


def script_only_metrics(
    comparable_match: int,
    comparable_total: int,
    ref_totals: Counter[str],
    pred_totals: Counter[str],
    true_positive: Counter[str],
) -> dict[str, Any]:
    metrics = {
        "script_accuracy": comparable_match / comparable_total if comparable_total else None,
        "note": "Script metrics compare Unicode script classes, not true language labels.",
    }
    for label, name in [("hi", "devanagari"), ("en", "latin")]:
        precision = true_positive[label] / pred_totals[label] if pred_totals[label] else None
        recall = true_positive[label] / ref_totals[label] if ref_totals[label] else None
        f1 = (
            2 * precision * recall / (precision + recall)
            if precision is not None and recall is not None and (precision + recall) > 0
            else None
        )
        metrics[f"{name}_script_precision"] = precision
        metrics[f"{name}_script_recall"] = recall
        metrics[f"{name}_script_f1"] = f1
    return metrics


def normalize_aggregate(aggregate: dict[str, Any], script_metrics: dict[str, Any]) -> dict[str, Any]:
    return {
        "analysis_version": aggregate["analysis_version"],
        "input_file": aggregate["input_file"],
        "model_name": aggregate["model_name"],
        "segments_analyzed": aggregate["segments_analyzed"],
        "dataset": {
            "reference_tokens": aggregate["reference_tokens"],
            "prediction_tokens": aggregate["prediction_tokens"],
        },
        "script_distributions": {
            "reference": counter_to_labeled_dict(aggregate["reference_script_distribution"]),
            "prediction": counter_to_labeled_dict(aggregate["prediction_script_distribution"]),
        },
        "script_transitions": {
            "reference_code_switch_segments": aggregate["reference_code_switch_segments"],
            "prediction_code_switch_segments": aggregate["prediction_code_switch_segments"],
            "reference_total_script_transitions": aggregate["reference_total_script_transitions"],
            "prediction_total_script_transitions": aggregate["prediction_total_script_transitions"],
        },
        "alignment": counter_to_labeled_dict(aggregate["alignment"], ["equal", "substitution", "deletion", "insertion"]),
        "cross_script": counter_to_labeled_dict(
            aggregate["cross_script"],
            ["hi_to_en", "en_to_hi", "hi_to_other", "en_to_other", "other_to_hi", "other_to_en", "mixed_to_hi", "mixed_to_en", "hi_to_mixed", "en_to_mixed"],
        ),
        "same_script": counter_to_labeled_dict(aggregate["same_script"], ["hi_to_hi", "en_to_en", "other_to_other", "mixed_to_mixed"]),
        "deletion_insertion": counter_to_labeled_dict(
            aggregate["deletion_insertion"],
            ["hi_deletions", "en_deletions", "other_deletions", "mixed_deletions", "hi_insertions", "en_insertions", "other_insertions", "mixed_insertions"],
        ),
        "possible_transliteration_equivalents": aggregate["possible_transliteration_equivalents"],
        "script_only_metrics": script_metrics,
    }


def counter_to_labeled_dict(counter: Counter[str], labels: Optional[list[str]] = None) -> dict[str, int]:
    labels = labels or SCRIPT_LABELS
    return {label: counter[label] for label in labels}


def confusion_matrix(segment_analyses: list[dict[str, Any]]) -> dict[str, dict[str, int]]:
    matrix = {ref: {pred: 0 for pred in SCRIPT_LABELS} for ref in SCRIPT_LABELS}
    for segment in segment_analyses:
        for item in segment["alignment"]:
            if item["operation"] in {"equal", "substitution"}:
                matrix[item["reference_script"]][item["prediction_script"]] += 1
    return matrix


def representative_examples(segment_analyses: list[dict[str, Any]], limit_per_category: int = 5) -> dict[str, list[dict[str, Any]]]:
    examples: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for segment in segment_analyses:
        for item in segment["alignment"]:
            for category in classify_alignment_item(item):
                if len(examples[category]) < limit_per_category:
                    examples[category].append(
                        {
                            "utt_id": segment["utt_id"],
                            "reference": segment["reference"],
                            "prediction": segment["prediction"],
                            "reference_token": item["reference_token"],
                            "prediction_token": item["prediction_token"],
                            "operation": item["operation"],
                            "reference_script": item["reference_script"],
                            "prediction_script": item["prediction_script"],
                        }
                    )
    return dict(examples)


def run_analysis(input_file: str | Path, output_dir: str | Path, model_name: str = "") -> dict[str, Any]:
    input_path = Path(input_file)
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    segment_results = json.loads(input_path.read_text(encoding="utf-8"))
    successful_segments = [segment for segment in segment_results if segment.get("status") == "success"]
    segment_analyses = [analyze_segment(segment) for segment in successful_segments]
    aggregate = aggregate_analysis(segment_analyses, str(input_path), model_name)
    matrix = confusion_matrix(segment_analyses)
    examples = representative_examples(segment_analyses)

    write_json(output_path / "segment_analysis.json", strip_alignment_for_segments(segment_analyses))
    write_json(output_path / "aggregate_metrics.json", aggregate)
    write_json(output_path / "confusion_matrix.json", matrix)
    write_json(output_path / "representative_examples.json", examples)
    (output_path / "summary.txt").write_text(create_summary(aggregate, matrix, examples), encoding="utf-8")
    return aggregate


def strip_alignment_for_segments(segment_analyses: list[dict[str, Any]]) -> list[dict[str, Any]]:
    stripped = []
    for segment in segment_analyses:
        copy = dict(segment)
        copy["alignment_preview"] = copy.pop("alignment")[:50]
        stripped.append(copy)
    return stripped


def create_summary(aggregate: dict[str, Any], matrix: dict[str, dict[str, int]], examples: dict[str, list[dict[str, Any]]]) -> str:
    metrics = aggregate["script_only_metrics"]
    lines = [
        "Stage 3.1 - Qwen Script Analysis",
        "================================",
        "",
        "Input:",
        "MUCS references + Qwen validation predictions",
        "",
        f"Segments analyzed: {aggregate['segments_analyzed']}",
        "",
        "Important distinction:",
        "Script labels are not language labels.",
        "",
        f"Reference script distribution: {aggregate['script_distributions']['reference']}",
        f"Prediction script distribution: {aggregate['script_distributions']['prediction']}",
        "",
        f"Reference code-switch segments: {aggregate['script_transitions']['reference_code_switch_segments']}",
        f"Prediction code-switch segments: {aggregate['script_transitions']['prediction_code_switch_segments']}",
        f"Reference script transitions: {aggregate['script_transitions']['reference_total_script_transitions']}",
        f"Prediction script transitions: {aggregate['script_transitions']['prediction_total_script_transitions']}",
        "",
        f"Script alignment: {aggregate['alignment']}",
        f"Cross-script substitutions: {aggregate['cross_script']}",
        f"Same-script substitutions: {aggregate['same_script']}",
        f"Deletion/insertion: {aggregate['deletion_insertion']}",
        "",
        f"Devanagari-script precision: {metrics['devanagari_script_precision']}",
        f"Devanagari-script recall: {metrics['devanagari_script_recall']}",
        f"Devanagari-script F1: {metrics['devanagari_script_f1']}",
        f"Latin-script precision: {metrics['latin_script_precision']}",
        f"Latin-script recall: {metrics['latin_script_recall']}",
        f"Latin-script F1: {metrics['latin_script_f1']}",
        f"Script accuracy: {metrics['script_accuracy']}",
        "",
        f"Potential transliteration-equivalent cases: {aggregate['possible_transliteration_equivalents']}",
        "",
        "Reference-vs-Predicted Script Confusion:",
        json.dumps(matrix, ensure_ascii=False, indent=2),
        "",
        "Major observed patterns:",
    ]
    for category, category_examples in sorted(examples.items()):
        lines.append(f"- {category}: {len(category_examples)} stored examples")
    lines.extend(
        [
            "",
            "Limitations:",
            "- Unicode script classes are not ground-truth language labels.",
            "- MUCS does not provide explicit word-level language labels.",
            "- Edit-distance token alignment is useful for diagnostics but not linguistic alignment.",
            "- The transliteration-equivalent dictionary is intentionally tiny and diagnostic only.",
            "- This analysis does not implement Stage 3.2 or language attribution.",
        ]
    )
    return "\n".join(lines) + "\n"


def write_json(path: str | Path, payload: Any) -> Path:
    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    return output_path

