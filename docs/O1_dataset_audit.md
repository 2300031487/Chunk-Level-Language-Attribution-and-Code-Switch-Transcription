# Objective 1 (O1) — Dataset Audit Report: MUCS Hindi-English Dataset

**Project**: Chunk-Level Language Attribution and Code-Switch Transcription Platform  
**Component**: Objective 1 (O1) — Dataset Audit and Benchmark Establishment  
**Date**: November 23, 2026  
**Status**: Completed (Empirical Audit from Local Dataset Files)  

---

## 1. Dataset Name and Source

- **Dataset Name**: MUCS (Multilingual and Code-Switching) Hindi-English Test Set
- **Challenge / Provenance**: Interspeech 2021 Multilingual and Code-Switching ASR Challenge for Low Resource Indian Languages (MUCS 2021)
- **Domain**: Spoken Tutorials (educational spoken software screencasts covering open-source software such as LibreOffice Impress, C/C++ programming, Linux desktop environments, and digital literacy)
- **Language Pair**: Hindi-English (intra-sentential and inter-sentential code-switching with technical vocabulary)
- **Dataset Partition in Workspace**: `dataset/Hindi-English_test/test/`

---

## 2. Dataset Directory Structure

```text
dataset/
└── Hindi-English_test/
    └── test/
        ├── 406yMKxIdSDHRf8H.wav
        ├── 4oLp3bc9OSJbDrwM.wav
        ├── 4xyIm2P6Xzlin341.wav
        ├── ... (30 WAV audio files total)
        ├── ZQC2TFqLsvNDq9bP.wav
        └── transcripts/
            ├── segments        (Segment bounds: utterance_id, recording_id, start_sec, end_sec)
            ├── spk2utt         (Speaker to utterances mapping)
            ├── spkr_list       (List of speaker identifiers)
            ├── text            (Kaldi-formatted utterance reference transcripts)
            ├── utt2spk         (Utterance to speaker mapping)
            └── wav.scp         (Recording ID to WAV file path mapping)
```

---

## 3. Empirical Dataset Statistics

All values below were computed directly from the local files in `dataset/Hindi-English_test/test/`:

| Metric | Measured Value | Verification Method |
| :--- | :--- | :--- |
| **Number of Audio Recordings** | **30** | Verified via `wav.scp` and disk file count |
| **Missing Audio Files** | **0** | Every entry in `wav.scp` exists on disk |
| **Number of Utterances / Segments** | **3,136** | Counted in `segments` and `text` |
| **Number of Unique Speakers** | **30** | Counted in `spkr_list` and `utt2spk` |
| **Speaker-to-Recording Mapping** | **1 : 1** | Exactly 1 unique speaker per recording |
| **Total Audio Duration** | **18,682.62 s (5.19 hours)** | Sum of audio lengths via `soundfile.info` |
| **Total Segmented Duration** | **18,641.55 s (5.18 hours)** | Sum of `(end - start)` across all 3,136 segments |
| **Shortest Recording Duration** | **343.04 s (5.72 min)** | `UO5ZLDtkc8QMi9Hk.wav` |
| **Longest Recording Duration** | **919.50 s (15.33 min)** | `swLUjPHatcTk0wf8.wav` |
| **Mean Recording Duration** | **622.75 s (10.38 min)** | Arithmetic mean across 30 recordings |
| **Shortest Segment Duration** | **0.80 s** | Verified ($> 0$, no negative durations) |
| **Longest Segment Duration** | **23.00 s** | Verified within recording boundaries |
| **Total Words in Transcripts** | **37,611 words** | Whitespace-tokenized across 3,136 utterances |
| **Devanagari Characters** | **104,887** | Unicode range `\u0900`–`\u097F` |
| **Latin (English) Characters** | **52,156** | ASCII letters `A-Z`, `a-z` |
| **Numeric Digits** | **459** | ASCII digits `0-9` |
| **Punctuation / Symbols** | **333** | Non-alphanumeric symbols |

---

## 4. Audio Format and Acoustic Specifications

- **Container / Encoding**: Microsoft WAV format, PCM 16-bit signed integer (`PCM_16`, `RIFF (little-endian)`)
- **Sampling Rate**: `16,000 Hz` (16 kHz uniform across all 30 recordings)
- **Channels**: `1` (Mono channel audio uniform across all 30 recordings)
- **Acoustic Environment**: Near-field headset microphones from spoken screencast recordings; minimal reverberation, but exhibits occasional breathing noise, plosives, and rapid conversational coarticulation.

---

## 5. Transcript and Timestamp Formats

### Transcript Format
Transcripts follow standard Kaldi speech recognition format:
```text
<utterance_id> <spoken text in mixed Devanagari and Latin scripts>
```
Example:
```text
103085_w5Jyq3XMbb3WwiKQ_0000 लिबर ऑफिस impress में एक प्रस्तुति document बनाना और बुनियादी formatting के इस spoken tutorial में आपका स्वागत है
```

### Segment Timestamp Format
Segment timing is defined in `transcripts/segments`:
```text
<utterance_id> <recording_id> <start_time_seconds> <end_time_seconds>
```
Timestamps are expressed as floating-point seconds with 1–2 decimal digits of precision (e.g., `0.0 8.0`).

---

## 6. Dataset Limitations and Edge Cases Discovered

During deep audit of audio and reference transcript files, several limitations were identified:

1. **Absence of Word-Level Ground Truth**:
   The raw MUCS challenge dataset provides only utterance-level text transcripts. **No word-level timestamps, no word-level language labels (`hi`/`en`), and no code-switch boundary markers exist in the dataset.** This makes human annotation or acoustic alignment indispensable for word-level evaluation.

2. **Orthographic vs. Linguistic Discrepancies (Transliteration)**:
   - English technical terms are frequently written in Devanagari script:
     - `ऑपरेटिंग सिस्टम` (*operating system*)
     - `फॉन्ट` (*font*)
     - `फॉर्मेट` (*format*)
     - `टैब` (*tab*)
     - `थम्बनेल` (*thumbnail*)
     - `स्लाइड` (*slide*)
   - English technical terms are also written in Latin script:
     - `impress`, `document`, `workspace`, `normal view`, `gnu/linux`
   - *Rule*: Script does not equal language. English technical terms written in Devanagari represent spoken English lexical items (`en`).

3. **Audio-Transcript Alignment Discrepancies**:
   Auditing acoustic audio against reference transcripts revealed three specific discrepancies (documented in `outputs/language_attribution/phase_LA3/transcript_corrections.json`):
   - **TC_001 (Repetition Discrepancy)**: In recording `x8iijxWeCf26KNpC.wav`, utterance `124478_x8iijxWeCf26KNpC_0000`, the reference transcript contains *"custom animation custom animation पर spoken tutorial"*, whereas the acoustic audio contains only a single utterance of *"custom animation"*.
   - **TC_002 (Rapid Coarticulation / Word Omission)**: In `406yMKxIdSDHRf8H.wav`, utterance `100780_406yMKxIdSDHRf8H_0003`, the reference transcript includes *"हम यह सीखेंगे कि"*, but rapid speaker coarticulation phonetically drops *"यह"*.
   - **TC_003 (Compound Word Tokenization)**: In `4oLp3bc9OSJbDrwM.wav`, utterance `101684_4oLp3bc9OSJbDrwM_0000`, the reference tokenizes `typedef` as a single token, whereas the speaker articulates *"type def"*.

4. **Segment Boundary Slacks**:
   Utterance boundaries in `segments` are approximate screencast segmentations with 0.2s–0.8s leading and trailing silences or breath sounds, rather than tightly clipped phonetic boundaries.

---

## 7. Audit Conclusion

The MUCS Hindi-English test set is structurally intact (all 30 audio files exist, zero corrupted WAV headers, zero negative segment durations, uniform 16kHz mono). However, because MUCS reference transcripts:
- are utterance-level only,
- contain occasional transcription omissions/duplications, and
- lack word-level language and boundary annotations,
they **cannot be treated as infallible ground truth**. Objective 1 quality controls and human annotation protocols are required.
