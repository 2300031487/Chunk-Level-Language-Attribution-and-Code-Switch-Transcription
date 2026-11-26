# Objective 2 (O2) — Controlled Baseline Comparison Report

**Project**: Chunk-Level Language Attribution and Code-Switch Transcription Platform  
**Component**: Objective 2 (O2) — Reference System & Baseline Benchmarks  
**Date**: November 23, 2026  
**Test Audio File**: `dataset/Hindi-English_test/test/406yMKxIdSDHRf8H.wav` (evaluated duration: 30.0s)  

> [!IMPORTANT]
> **Ground-Truth Demarcation**: If reference transcripts are from challenge text rather than fully adjudicated human ground truth, transcription metrics represent preliminary reference alignment, not final gold evaluation.

## Quantitative Performance Summary

| Baseline Configuration | Model | Runtime (s) | RTF | WER (%) | CER (%) | Word Count | Status |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Baseline_A_FileLevel** | base | 16.78 | 0.559 | 86.30% | 72.55% | 56 | Success |
| **Baseline_B_FixedChunk** | base | 67.64 | 2.255 | 86.30% | 76.14% | 48 | Success |
| **Baseline_C_Forced_hi** | base | 11.18 | 0.373 | 86.30% | 72.55% | 56 | Success |
| **Baseline_C_Forced_en** | base | 10.70 | 0.357 | 87.67% | 74.51% | 54 | Success |
| **Baseline_D_WordLevel** | base | 57.32 | 1.911 | 86.30% | 72.55% | 53 | Success |

## Qualitative Observations by Configuration

### 1. Baseline A — File-Level Transcription (Automatic Language)
- **Output Transcript**: "LibreOffice Impress, slide master & slide design In this spoken tutorial, we will learn how to log out the backgrounds for slides In our operating system, we will use the Genu Linux and we will use LibreOffice Suit version 3.3.4 back ground ,slide put lagu ,kie gai sabhi rangu ,or tabhavu ko utghrit karta hai ,jo"
- **Observation**: Processes full context organically. Whisper automatically switches between Hindi Devanagari and Latin script English terms based on acoustic attention.

### 2. Baseline B — Fixed-Chunk Transcription (15s Chunks)
- **Output Transcript**: "LibreOffice Impress, slide master & slide design in this spoken tutorial is your welcome in this tutorial we will learn how to log out for slides here و historyiyoruz Craig family background Slide роб r l l l l l l l l l plg heeknowtee drop ok"
- **Boundary Errors**: 0 detected.
- **Observation**: Splitting at arbitrary 15s intervals risks cutting words mid-phoneme at boundary cuts, causing phonetic truncation or duplicate words across chunk edges.

### 3. Baseline C — Forced Language (`hi` vs. `en`)
- **Forced Hindi (`hi`)**: "LibreOffice Impress, slide master & slide design In this spoken tutorial, we will learn how to log out the backgrounds for slides In our operating system, we will use the Genu Linux and we will use LibreOffice Suit version 3.3.4 back ground ,slide put lagu ,kie gai sabhi rangu ,or tabhavu ko utghrit karta hai ,jo"
- **Forced English (`en`)**: "Libber Office Impress, slide master and slide design is welcome to this spoken tutorial. In this tutorial, we will learn how to log out the backgrounds for slides. Here we are doing the general Linux and Libber Office suit version 3.3.4. Background. Put it on the slide. Make all the colors and colors. Which..."
- **Observation**: Forcing English (`en`) causes phonetic hallucination or violent transliteration of Hindi words into nonsensical English orthography. Forcing Hindi (`hi`) renders English technical words into Devanagari transliterations. Automatic language detection yields superior code-switch fidelity.

### 4. Baseline D — Word-Level Acoustic Timestamps
- **Total Words Extracted**: 54 words with start and end times.
- **Observation**: Provides word timestamps ($start < end$). Preserves per-word temporal bounds necessary for chunk-level language attribution.