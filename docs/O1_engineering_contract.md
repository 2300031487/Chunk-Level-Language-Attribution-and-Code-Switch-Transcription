# Objective 1 (O1) — Engineering Contract: Requirements, Boundaries, & Acceptance Criteria

**Project**: Chunk-Level Language Attribution and Code-Switch Transcription Platform  
**Component**: Objective 1 (O1) — Engineering Specification & Contract  
**Version**: 1.0 (Frozen)  
**Date**: November 23, 2026  

---

## 1. Input Requirements & Audio Ingestion

| Parameter | Specification | Validation / Enforcement |
| :--- | :--- | :--- |
| **Supported Container Formats** | WAV, MP3, M4A, FLAC, OGG, AAC | Enforced via `audio_loader.py` and `soundfile`/`ffmpeg` |
| **Sampling Rate Ingestion** | Any standard rate ($8 \text{ kHz} \dots 48 \text{ kHz}$) | Automatically resampled to `16,000 Hz` mono |
| **Channel Handling** | Mono or Stereo | Multi-channel audio is averaged to single-channel mono |
| **Audio Bit Depth** | 16-bit, 24-bit, or 32-bit float | Normalized to floating point range $[-1.0, +1.0]$ |
| **Duration Bounds** | Minimum: $0.5\text{ s}$; Maximum per batch: $300\text{ s}$ | Short clips $<0.5\text{s}$ rejected with descriptive error; long clips chunked |

---

## 2. Audio Preprocessing Pipeline

1. **Decoding**: Ingested via `soundfile` with fallback to `ffmpeg` for compressed streams.
2. **Resampling**: Linear / band-limited polyphase interpolation to $16,000 \text{ Hz}$.
3. **Monophonic Downmixing**: $x_{mono}[n] = \frac{1}{C}\sum_{c=1}^C x_c[n]$.
4. **Amplitude Normalization**: Peak normalization to prevent clipping while preserving dynamic range.

---

## 3. Linguistic Target Definitions

The platform targets code-switched Hindi-English speech with three mutually exclusive language classes:
1. **`hi` (Hindi)**: Spoken lexical Hindi terms (regardless of Devanagari or Romanized script representation).
2. **`en` (English)**: Spoken lexical English terms (including technical terminology written in Devanagari script).
3. **`other` (Non-lexical)**: Numeric digits, mathematical operators, interjections, punctuation, non-verbal acoustic events.

---

## 4. Output Data Structure & Schema Contract

Every pipeline transcription run must produce both a structured JSON file (`.json`) and a readable timestamped text transcript (`.txt`).

### JSON Output Schema Contract:
```json
{
  "metadata": {
    "audio_file": "string (filepath)",
    "duration_seconds": 12.5,
    "sample_rate": 16000,
    "model_name": "string",
    "engine": "whisper | qwen",
    "timestamp": "ISO-8601 string"
  },
  "transcript": "string (full reconstructed text)",
  "words": [
    {
      "word": "string",
      "start": 0.0,
      "end": 0.85,
      "duration": 0.85,
      "language": "hi | en | other",
      "confidence": 0.94,
      "segment_id": 0
    }
  ],
  "boundaries": [
    {
      "boundary_index": 0,
      "left_word": "में",
      "right_word": "presentation",
      "transition": "hi_to_en",
      "boundary_time": 2.45,
      "confidence": 0.92
    }
  ],
  "chunks": [
    {
      "chunk_id": 0,
      "start": 0.0,
      "end": 2.45,
      "language": "hi",
      "text": "इस ट्यूटोरियल में"
    }
  ]
}
```

---

## 5. Timestamp and Numerical Precision Contract

- All timestamps are non-negative floating-point numbers in units of seconds.
- Precision: Minimum 2 decimal places ($0.01\text{ s}$ resolution).
- Invariant: For every word $w_i$, $start_i < end_i$. Zero-duration and inverted timestamps are strictly prohibited in verified outputs.

---

## 6. Code-Switch Boundary Definition

A code-switch boundary occurs when consecutive lexical words possess differing language labels ($L(w_i) \ne L(w_{i+1})$ where $L \in \{hi, en\}$).
- $t_{boundary} = \frac{end(w_i) + start(w_{i+1})}{2}$
- Intervening `other` tokens (punctuation, numbers) do not constitute separate language boundaries.

---

## 7. Known System Limitations

1. **Transliterated Borrowing Ambiguity**: Words like *"school"*, *"station"*, *"bus"* have entered everyday colloquial Hindi. The platform adheres to technical borrowing rules: standard computing terminology (`slide`, `box`, `click`) is English (`en`); naturalized centuries-old loanwords follow local grammatical integration.
2. **Severe Acoustic Noise / Clipping**: Speech signals with SNR $< 5 \text{ dB}$ may degrade word alignment timestamps.
3. **Overlapping Speech**: Multi-speaker overlap is beyond current single-channel capabilities; overlapping speech must be flagged `needs_review`.

---

## 8. Objectively Testable Acceptance Criteria

| ID | Criterion | Quantitative Threshold | Test Procedure |
| :--- | :--- | :--- | :--- |
| **AC-1** | Audio Format Ingestion | $100\%$ pass on WAV, MP3, FLAC, M4A | Unit test with synthetic & real multi-format files |
| **AC-2** | Monotonic Timestamps | $100\%$ of words have $start < end$ | Automated assertion check across all outputs |
| **AC-3** | Ground Truth Integrity | Zero model predictions copied to gold labels | Automated check comparing gold with raw predictions |
| **AC-4** | Deterministic Reproducibility | $100\%$ identical output with fixed seed & temperature 0.0 | Duplicate experiment runs produce matching hashes |
| **AC-5** | Unusable Audio Handling | Explicit `unusable` flag; zero silent crashes | Error injection test with zero-byte and corrupt audio |
| **AC-6** | Baseline Comparison | Real-time factor (RTF) and WER quantified on baseline set | Baseline execution across configurations A, B, C, D |
| **AC-7** | Boundary Metric Verification | Boundary Precision/Recall/F1 verified on known test cases | Synthetic test suite with ground-truth boundaries |

---

## 9. Failure Handling Contract

- **Missing Audio File**: Returns `FileNotFoundError` with clear message; never hangs.
- **Corrupted Audio / Zero Bytes**: Returns `AudioFormatError` with status code 400 in API.
- **ASR Decoding Loop / Repetition**: Guarded by `condition_on_previous_text=False` and `compression_ratio_threshold=2.4`.
- **Alignment Mismatch**: DP aligner marks mismatched tokens as `failed` rather than fabricating synthetic timestamps.
