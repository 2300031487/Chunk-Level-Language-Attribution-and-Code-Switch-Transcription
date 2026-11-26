"""Objective 2 (O2) Transcription Evaluation Metrics: WER and CER.

Normalization and Tokenization Specification:
1. Unicode NFC Normalization: Canonical composition to unify precomposed and decomposed forms.
2. Case Normalization: str.casefold() to lower-case Latin characters while leaving Devanagari unaffected.
3. Punctuation Handling: Punctuation and symbols removed/spaced; Devanagari characters (\u0900-\u097F)
   and alphanumeric characters preserved.
4. Whitespace: Collapsed to single spaces and stripped.
5. Devanagari and Romanized Hindi:
   Both Devanagari characters and Latin Romanized Hindi words are strictly preserved.
   No phonetic folding or cross-script transliteration is applied during raw WER calculation
   to avoid hiding script-level speech recognition errors.
"""

from __future__ import annotations

import re
import unicodedata
from typing import Any, Dict, List, Optional, Tuple


DEVANAGARI_RANGE = r"\u0900-\u097F"
PUNCT_REGEX = re.compile(rf"[^\w\s{DEVANAGARI_RANGE}]", flags=re.UNICODE)
WHITESPACE_REGEX = re.compile(r"\s+")


def normalize_text(text: str) -> str:
    """Normalize text while preserving Devanagari and Latin letters."""
    if not text:
        return ""
    text = unicodedata.normalize("NFC", text)
    text = text.casefold()
    text = PUNCT_REGEX.sub(" ", text)
    text = WHITESPACE_REGEX.sub(" ", text).strip()
    return text


def tokenize_words(text: str) -> List[str]:
    """Tokenize normalized text into words."""
    norm = normalize_text(text)
    return norm.split() if norm else []


def tokenize_characters(text: str) -> List[str]:
    """Tokenize normalized text into non-space characters for CER."""
    norm = normalize_text(text)
    return [c for c in norm if not c.isspace()]


def compute_levenshtein_operations(reference: List[str], hypothesis: List[str]) -> Dict[str, int]:
    """Compute exact Levenshtein alignment returning substitutions, deletions, and insertions."""
    n = len(reference)
    m = len(hypothesis)

    dp = [[0] * (m + 1) for _ in range(n + 1)]
    ops = [[""] * (m + 1) for _ in range(n + 1)]

    for i in range(1, n + 1):
        dp[i][0] = i
        ops[i][0] = "delete"
    for j in range(1, m + 1):
        dp[0][j] = j
        ops[0][j] = "insert"

    for i in range(1, n + 1):
        ref_tok = reference[i - 1]
        for j in range(1, m + 1):
            hyp_tok = hypothesis[j - 1]
            cost_sub = 0 if ref_tok == hyp_tok else 1
            cand_del = (dp[i - 1][j] + 1, "delete")
            cand_ins = (dp[i][j - 1] + 1, "insert")
            cand_sub = (dp[i - 1][j - 1] + cost_sub, "match" if cost_sub == 0 else "substitute")

            best_cost, best_op = min([cand_del, cand_ins, cand_sub], key=lambda x: x[0])
            dp[i][j] = best_cost
            ops[i][j] = best_op

    # Backtrace
    i, j = n, m
    substitutions = deletions = insertions = matches = 0
    while i > 0 or j > 0:
        op = ops[i][j]
        if op == "match":
            matches += 1
            i -= 1
            j -= 1
        elif op == "substitute":
            substitutions += 1
            i -= 1
            j -= 1
        elif op == "delete":
            deletions += 1
            i -= 1
        elif op == "insert":
            insertions += 1
            j -= 1
        else:
            break

    return {
        "distance": dp[n][m],
        "substitutions": substitutions,
        "deletions": deletions,
        "insertions": insertions,
        "matches": matches,
        "ref_length": n,
        "hyp_length": m,
    }


def compute_wer(reference_text: str, hypothesis_text: str) -> Dict[str, Any]:
    """Calculate Word Error Rate (WER) and edit operations."""
    ref_words = tokenize_words(reference_text)
    hyp_words = tokenize_words(hypothesis_text)

    if not ref_words:
        return {
            "wer": 0.0 if not hyp_words else 1.0,
            "substitutions": 0,
            "deletions": 0,
            "insertions": len(hyp_words),
            "ref_words": 0,
            "hyp_words": len(hyp_words),
        }

    ops = compute_levenshtein_operations(ref_words, hyp_words)
    wer = ops["distance"] / ops["ref_length"]
    return {
        "wer": round(wer, 4),
        "substitutions": ops["substitutions"],
        "deletions": ops["deletions"],
        "insertions": ops["insertions"],
        "distance": ops["distance"],
        "ref_words": ops["ref_length"],
        "hyp_words": ops["hyp_length"],
    }


def compute_cer(reference_text: str, hypothesis_text: str) -> Dict[str, Any]:
    """Calculate Character Error Rate (CER) and edit operations."""
    ref_chars = tokenize_characters(reference_text)
    hyp_chars = tokenize_characters(hypothesis_text)

    if not ref_chars:
        return {
            "cer": 0.0 if not hyp_chars else 1.0,
            "substitutions": 0,
            "deletions": 0,
            "insertions": len(hyp_chars),
            "ref_chars": 0,
            "hyp_chars": len(hyp_chars),
        }

    ops = compute_levenshtein_operations(ref_chars, hyp_chars)
    cer = ops["distance"] / ops["ref_length"]
    return {
        "cer": round(cer, 4),
        "substitutions": ops["substitutions"],
        "deletions": ops["deletions"],
        "insertions": ops["insertions"],
        "distance": ops["distance"],
        "ref_chars": ops["ref_length"],
        "hyp_chars": ops["hyp_length"],
    }
