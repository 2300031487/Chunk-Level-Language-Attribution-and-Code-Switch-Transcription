# Objective 1 (O1) — Ground-Truth Annotation Protocol

**Project**: Chunk-Level Language Attribution and Code-Switch Transcription Platform  
**Component**: Objective 1 (O1) — Human Annotation Methodology & Quality Protocol  
**Date**: November 23, 2026  
**Status**: Frozen Protocol (v1.0)  

---

## 1. Foundational Ground-Truth Integrity Principles

To prevent circular evaluation and data leakage, all annotation within this platform adheres to the following inviolable principles:

1. **Audio is the Ultimate Source of Truth**:
   The spoken audio signal governs transcription, word boundaries, and language attribution. Written transcripts, whether from challenge organizers or model outputs, are fallible reference aids.
2. **MUCS Reference Transcripts Are Not Infallible Ground Truth**:
   Challenge transcripts contain typographical repetitions, omissions, and spelling inconsistencies. Annotators must correct or mark discrepancies rather than forcing alignment with erroneous text.
3. **Model Predictions Are Never Ground Truth**:
   Whisper ASR, Qwen ASR, regex script rules, and classifier predictions must never be copied, seeded, or automatically accepted as human ground truth.
4. **Proposed Timestamps Are Not Ground Truth**:
   Acoustic DTW or CTC alignment timestamps are algorithmic proposals that require human verification or correction.
5. **No Problematic Sample Discarding**:
   Utterances with severe audio distortion, unintelligibility, or irreconcilable audio-transcript mismatch must not be deleted; they must be explicitly labeled `unusable` with documented reasons.
6. **Uncertainty Quantification**:
   When linguistic evidence or audio acoustics are genuinely ambiguous, the token or sample must be marked `needs_review` or confidence set to `low`.

---

## 2. Valid Annotation Schemas and Categories

### A. Spoken Language Labels
| Label | Category | Linguistic Definition | Examples |
| :--- | :--- | :--- | :--- |
| **`hi`** | Hindi | Spoken lexical Hindi in Devanagari or Romanized form. | `में`, `हम`, `सीखेंगे`, `बनाया`, `यह`, *hai*, *mera* |
| **`en`** | English | Spoken lexical English in Latin script or Devanagari transliteration. | `slide`, `format`, `open`, `box`, `बॉक्स`, `बटन`, `प्रिव्यू` |
| **`other`** | Non-linguistic / Neutral | Standalone numerals, symbols, punctuation, non-verbal vocalizations. | `1`, `2`, `334`, `?`, `!`, `[cough]` |

> **The Script $\ne$ Language Principle**: The orthographic script (Devanagari vs. Latin) does not dictate linguistic identity. English technical terms transliterated into Devanagari script (e.g., `बॉक्स`, `प्रिव्यू`, `टैब`, `लेआउट`) must be labeled **`en`**.

### B. Utterance Statuses
| Status | Meaning | Criteria |
| :--- | :--- | :--- |
| **`pending`** | Awaiting annotation | Default initial state. No annotator has processed this utterance. |
| **`annotated`** | Fully verified | All words in utterance have verified text, timestamps, language labels, and confidence. |
| **`needs_review`** | Flagged for senior adjudication | Annotator encountered phonetic ambiguity, rapid overlap, or homograph difficulty. |
| **`unusable`** | Unusable / Invalid audio | Severe audio corruption, missing audio, or massive transcript mismatch preventing reliable evaluation. |

### C. Annotation Confidence Labels
- **`high`**: Clear, unambiguous acoustic and linguistic evidence.
- **`medium`**: Understandable but slight noise, dialectal ambiguity, or minor boundary blur.
- **`low`**: Weak acoustic evidence; best defensible judgment under uncertainty.

---

## 3. Word Timestamp Protocol

- **Start Time ($t_{start}$)**: The precise onset of audible acoustic energy for the word (in seconds).
- **End Time ($t_{end}$)**: The offset of audible acoustic energy for the word (in seconds).
- **Temporal Consistency Constraints**:
  - $t_{start} \ge 0.0$
  - $t_{end} > t_{start}$ (Zero or negative duration words are strictly prohibited)
  - $t_{end} \le \text{Duration}_{\text{utterance}} + \epsilon$
  - Consecutive word monotonicity: $t_{start, i+1} \ge t_{start, i}$

---

## 4. Code-Switch Boundary Protocol

A code-switch boundary occurs at the temporal junction between two consecutive spoken words where the spoken language transitions:
- Transitions:
  - **`hi_to_en`**: Hindi lexical word followed immediately by English lexical word.
  - **`en_to_hi`**: English lexical word followed immediately by Hindi lexical word.
  - **`no_switch`**: Adjacent words share the same language (`hi $\to$ hi`, `en $\to$ en`).
  - **`other_switch`**: Transitions involving `other` tokens (e.g., digit or non-lexical symbol).
  - **`uncertain`**: Borderline cases requiring review.
- **Boundary Timestamp ($t_{boundary}$)**:
  Defined as the midpoint or acoustic transition point between $t_{end, i}$ and $t_{start, i+1}$:
  $$t_{boundary} = \frac{t_{end, i} + t_{start, i+1}}{2}$$
- **Boundary Tolerance**: In evaluation, predicted boundaries are matched within a tolerance window (default $\pm 0.25$s, with parametric sweeps at $\pm 0.5$s and $\pm 1.0$s).

---

## 5. Rater Independence and Adjudication

1. **Independent Dual Annotation**: Two raters (`rater_A` and `rater_B`) annotate the designated subset independently.
2. **Model Blinding**: Raters do not see Whisper/Qwen language predictions during initial annotation.
3. **Disagreement Adjudication**: When rater labels disagree:
   - If one rater marked `uncertain`, senior reviewer listens to the audio excerpt.
   - If raters disagree on `hi` vs. `en` (e.g. on loanwords), guideline criteria for technical borrowings vs. naturalized vocabulary are applied.
   - Both original raw rater sheets and the adjudicated consensus sheet are permanently retained.
