# Objective 2 (O2) — Baseline Experiment Design & Architecture

**Project**: Chunk-Level Language Attribution and Code-Switch Transcription Platform  
**Component**: Objective 2 (O2) — Baseline Architecture and Controlled Experiment Design  
**Date**: November 23, 2026  
**Status**: Implemented & Reproducible  

---

## 1. Purpose and Scope

Objective 2 establishes a reproducible reference transcription baseline and comparative framework. The platform builds upon OpenAI Whisper (multilingual `base` model) and implements four controlled baseline configurations to rigorously benchmark speech transcription, chunking strategies, forced-language behavior, and word-level acoustic timestamp alignment.

---

## 2. Investigated Baseline Configurations

### Baseline A — File-Level Transcription (No Chunking)
- **Mechanism**: Ingests full audio clip (or excerpt up to maximum test duration) directly into Whisper.
- **Language Mode**: Automatic Language Identification (`language=None`).
- **Characteristics**: Allows Whisper's cross-attention mechanisms to observe long-range acoustic and linguistic context.
- **Hypothesis**: Provides natural script transitions between Hindi and English words, but is vulnerable to degenerative repetition loops if cross-segment conditioning is not constrained (`condition_on_previous_text=False`).

### Baseline B — Fixed-Chunk Transcription
- **Mechanism**: Segments audio into uniform, fixed-duration time slices (investigated: 15.0s and 30.0s chunks) with configurable overlap (default 0.0s).
- **Language Mode**: Independent automatic detection per chunk.
- **Post-processing**: Concatenates chunk transcripts, detects and eliminates word repetitions at chunk boundaries, and preserves global timestamps.
- **Hypothesis**: Prevents runaway context drift, but introduces acoustic truncation errors when chunk boundaries intersect a word mid-phoneme.

### Baseline C — Forced-Language Transcription
- **Mechanism**: Passes an explicit language token (`language="hi"` or `language="en"`) to the Whisper decoder.
- **Tested Configurations**:
  - `Baseline_C_Forced_hi`: Forces Hindi decoding.
  - `Baseline_C_Forced_en`: Forces English decoding.
- **Hypothesis**: Forcing Hindi pushes English technical words into Devanagari transliteration; forcing English induces severe phonetic hallucination and nonsensical English orthography when encountering Hindi speech.

### Baseline D — Word-Level Transcription (Stage 2 Integration)
- **Mechanism**: Uses Whisper cross-attention Dynamic Time Warping (DTW) and acoustic alignment to generate precise start and end timestamps ($start < end$) for every transcribed token.
- **Output**: Structured list of words with word text, start time, end time, duration, and segment associations.
- **Hypothesis**: Provides the granular temporal substrate required by Stage 3 (language attribution) and Stage 4 (code-switch boundary detection).

---

## 3. Centralized Configuration and Reproducibility

Every experiment is driven by a deterministic configuration file located in `experiments/configs/`:
- `experiments/configs/baseline_a_file_level.json`
- `experiments/configs/baseline_b_fixed_chunk_15s.json`
- `experiments/configs/baseline_b_fixed_chunk_30s.json`
- `experiments/configs/baseline_c_forced_hi.json`
- `experiments/configs/baseline_c_forced_en.json`
- `experiments/configs/baseline_d_word_level.json`

### Mandatory Provenance Logging
Every run automatically outputs a structured JSON file to `experiments/results/<experiment_id>.json` containing:
- `experiment_id`: Unique timestamped identifier
- `timestamp`: ISO-8601 execution time
- `model_name`: Whisper model architecture (`base`)
- `device`: Execution compute device (`cpu` or `cuda`)
- `audio_file`: Input audio path
- `audio_duration_seconds`: Verified duration of processed audio
- `runtime_seconds`: Wall-clock execution time
- `real_time_factor`: Processing time / audio duration
- `configuration`: Full configuration parameters
- `transcription`: Reconstructed text
- `reference_text`: Gold reference transcript (if available)
- `metrics`: WER, CER, substitutions, deletions, insertions
- `errors`: Explicit error message or `null`

---

## 4. Evaluation Framework (`src/evaluation/`)

The evaluation harness implements four metric suites:
1. **Transcription Metrics (`transcription_metrics.py`)**:
   - Word Error Rate (WER) and Character Error Rate (CER) via dynamic programming Levenshtein alignment.
   - Text Normalization: NFC composition, casefold, punctuation removal, whitespace collapsing.
   - Script Preservation: Both Devanagari and Latin letters are preserved to accurately capture cross-script errors.
2. **Language Attribution Metrics (`language_metrics.py`)**:
   - Class-specific Precision, Recall, and F1 for `hi`, `en`, and `other`.
   - Macro-F1 and Weighted-F1.
   - Confusion Matrix.
3. **Code-Switch Boundary Metrics (`boundary_metrics.py`)**:
   - Boundary Precision, Recall, F1 with configurable temporal tolerance ($\pm 0.25$s, $\pm 0.5$s, $\pm 1.0$s).
   - Mean and median absolute timing errors on true positive matches.
4. **Timestamp Evaluation Metrics (`timestamp_metrics.py`)**:
   - Start-time error, end-time error, Mean Absolute Error (MAE), median timing error.
   - Proportion of words within $0.10$s, $0.25$s, and $0.50$s of ground truth.
