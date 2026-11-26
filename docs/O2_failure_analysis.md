# Objective 2 (O2) — Structured Failure Taxonomy & Analysis

**Project**: Chunk-Level Language Attribution and Code-Switch Transcription Platform  
**Component**: Objective 2 (O2) — Failure Analysis & Error Categorization  
**Date**: November 23, 2026  
**Status**: Comprehensive Taxonomy Established  

---

## 1. Overview of Failure Taxonomy

ASR models and language attribution pipelines evaluated on code-switched Hindi-English speech exhibit distinct failure modes. To systematically diagnose and trace these errors, we establish a 15-category failure taxonomy.

All occurrences can be tracked programmatically using `src/evaluation/failure_recorder.py`, with persistent storage in `experiments/logs/failure_cases.json`.

---

## 2. Taxonomy of Failure Modes

### Category 1: Hindi Translated into English (`hindi_translated_to_english`)
- **Description**: The speaker utters Hindi lexical words, but the ASR model translates them into English text instead of transcribing the spoken words.
- **Example**: Spoken *"यह एक प्रस्तुति है"* $\to$ Transcribed as *"This is a presentation"*.
- **Acoustic / Modeling Cause**: Model decoder biased by cross-lingual sequence-to-sequence training data where translation was rewarded over verbatim code-switch transcription.

### Category 2: English Translated into Hindi (`english_translated_to_hindi`)
- **Description**: The speaker utters English technical terms, but the model outputs a pure Hindi semantic translation.
- **Example**: Spoken *"click the insert button"* $\to$ Transcribed as *"सम्मिलित बटन पर क्लिक करें"*.
- **Impact**: Distorts the true linguistic boundary and word count.

### Category 3: Romanized Hindi Recognition Errors (`romanized_hindi_error`)
- **Description**: The speaker speaks colloquial Hindi, which the model outputs in Latin/Romanized characters (*"hum seekhenge"*) instead of standard Devanagari script (*"हम सीखेंगे"*), or corrupts English-like phonetic spelling.
- **Impact**: Artificially inflates raw WER unless cross-script normalization is applied.

### Category 4: Hindi-English Code-Switch Boundary Errors (`code_switch_error`)
- **Description**: Failure to detect a language switch at the exact word junction, or hallucinating a language switch where none occurred.
- **Example**: Spoken *"Impress window के"* labeled wholly as Hindi without isolating *"Impress window"* as English.

### Category 5: Language Identification Errors (`language_id_error`)
- **Description**: Misattributing the spoken language of a word (e.g. labeling Devanagari transliteration `बॉक्स` as `hi` rather than `en`).
- **Impact**: Violates the "Script is not Language" foundational principle.

### Category 6: Word Deletion (`word_deletion`)
- **Description**: Omission of spoken lexical words from the hypothesis transcript.
- **Acoustic Cause**: Fast conversational speech, unstressed function words, or trailing word ends during pause transitions.

### Category 7: Word Insertion (`word_insertion`)
- **Description**: ASR generates phantom words that were not spoken in the audio.
- **Acoustic Cause**: Hallucinatory repetition loops, breathing sounds misrecognized as words, background hum.

### Category 8: Word Substitution (`word_substitution`)
- **Description**: A spoken word is substituted with an acoustically similar word in the target language.
- **Example**: Spoken *"handout"* $\to$ Transcribed as *"hangout"*; *"outline"* $\to$ Transcribed as *"online"*.

### Category 9: Chunk-Boundary Errors (`chunk_boundary_error`)
- **Description**: Fixed-duration chunking cuts across an acoustic word, causing word duplication (repeated word at beginning of next chunk) or phonetic truncation.
- **Example**: Chunk 1 ends with *"presen-"*, Chunk 2 begins with *"-tation"*, yielding two garbled tokens.

### Category 10: Timestamp Drift & Misalignment (`timestamp_drift_error`)
- **Description**: Word start or end timestamps deviate by $>0.5$s from true acoustic phoneme boundaries.
- **Cause**: Cross-attention alignment degradation in long audio clips or non-linear speech pacing.

### Category 11: Short Utterance Errors (`short_utterance_error`)
- **Description**: Utterances shorter than 1.5s experiencing decoding failure or blank output due to lack of acoustic context.

### Category 12: Noise-Related Degradation (`noise_degradation_error`)
- **Description**: Background microphone hum, breath pops, or mouse clicks being transcribed as spurious syllables.

### Category 13: Speaker Coarticulation & Accent Issues (`speaker_coarticulation_issue`)
- **Description**: Severe vowel reduction or elision in regional Indian English accents (e.g. dropping unstressed syllables).

### Category 14: Proper Noun Recognition Errors (`proper_noun_error`)
- **Description**: Misrecognition of open-source software names and technical terms (*LibreOffice*, *GNU/Linux*, *Ubuntu*, *typedef*).

### Category 15: Audio / Reference Transcript Mismatch (`audio_transcript_mismatch`)
- **Description**: Discrepancies between what the speaker actually uttered and the official MUCS challenge reference text.
- **Example**: Challenge reference text contains duplicate phrases not present in the audio (e.g., TC_001 in `x8iijxWeCf26KNpC.wav`).

---

## 3. Systematic Recording Mechanism

Every failure encountered during benchmark runs is recorded via `FailureRecorder`:
```python
from src.evaluation.failure_recorder import FailureRecorder

recorder = FailureRecorder()
recorder.record_failure(
    category="hindi_translated_to_english",
    audio_file="dataset/Hindi-English_test/test/406yMKxIdSDHRf8H.wav",
    utterance_id="100780_406yMKxIdSDHRf8H_0000",
    timestamp_interval=(0.0, 8.0),
    reference_text="लिबर ऑफिस impress में एक प्रस्तुति document बनाना",
    hypothesis_text="Creating a presentation document in LibreOffice Impress",
    model_name="base",
    configuration="Baseline_A_FileLevel",
    description="Model translated Hindi function words into English syntax.",
    severity="high",
)
```
This structured failure log ensures full traceability and reproducibility across Capstone evaluation stages.
