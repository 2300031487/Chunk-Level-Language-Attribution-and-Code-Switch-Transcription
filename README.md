# Chunk-Level Language Attribution and Code-Switch Transcription Platform

**KLEF College of Engineering | Cluster A – Software Systems Engineering | Team 17 (`LANG-25`)**

A modular, reproducible software platform for verbatim Hindi-English (Hinglish) code-switched speech transcription, word-level timestamp alignment, multi-tier lexical language attribution, Platt confidence calibration, and code-switch boundary detection.

---

## Project Scope & Status

- **Current-Semester Objectives (O1–O2)**:
  - **O1**: Empirical audit of the MUCS 2021 Hindi-English test corpus (30 WAVs, 3,136 utterances, 18,682.62 s) and audio-first ground-truth annotation tooling (`annotation_app.py`).
  - **O2**: Reproducible ASR baseline evaluation (`Whisper Base` diagnostics and full-manifest fixed-chunk `Qwen Hinglish 0.6B` benchmark: WER `34.39%`, CER `32.48%`, RTF `1.43`).
- **Subsequent-Semester / Prototype Objectives (O3–O5)**:
  - **O3**: Word alignment (`src/word_alignment.py`), multi-tier script + lexical attribution (`src/language_attribution_v2.py`), sequence smoothing, Platt calibration, and code-switch boundary detection.
  - **O4**: FastAPI asynchronous REST backend (`src/api.py`) and React 19 / Vite 8 interactive UI (`frontend/src/App.jsx`).
  - **O5**: Held-out evaluation partitioning (`src/create_partition.py`) and independent two-rater evaluation protocol (pilot metrics available; full two-rater gold adjudication pending).

---

## Repository Structure

```text
├── src/                        # Core pipeline, ASR wrappers, alignment, attribution, API
├── frontend/                   # React 19 + Vite 8 interactive UI
├── tests/                      # 30 pytest test modules; full-suite execution not yet verified
├── docs/                       # Dataset audits, engineering contracts, baseline design
├── experiments/                # Frozen experiment configs and evaluation scripts
├── outputs/                    # Local benchmark outputs (not tracked in Git)
├── annotations/                # Local annotation data (not tracked in Git)
├── annotation_app.py           # Audio-first human annotation tool
├── run_server.py               # Unified backend launcher (FastAPI/Uvicorn + FFmpeg check)
├── run_o2_baselines.py         # Reproducible O2 ASR baseline runner
└── requirements.txt            # Python dependencies
```

---

## Setup & Installation

### Prerequisites
- Python 3.10+
- Node.js 18+ and npm
- `ffmpeg` and `ffprobe` available on system `PATH`

### Backend Setup
```bash
python -m venv .venv
# Windows PowerShell:
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

### Frontend Setup
```bash
cd frontend
npm install
cd ..
```

---

## Running the Platform

1. **Start Backend API** (`http://127.0.0.1:8000`):
   ```bash
   python run_server.py
   ```
2. **Start Frontend UI** (`http://localhost:5173`):
   ```bash
   cd frontend
   npm run dev
   ```

---

## Running Tests

Install `pytest` in your active environment and run:
```bash
pip install pytest pytest-cov
python -m pytest tests/ -v
```

---

## Licences & Data Attribution

- **MUCS 2021 Hindi-English Dataset** (OpenSLR SLR104, Sub-task 2): Licensed under **CC BY-SA 4.0** (`https://www.openslr.org/104/`). Dataset audio files are excluded from this repository via `.gitignore`.
- **Qwen Hinglish ASR (`moorlee/qwen3-asr-0.6b-hinglish-openslr104-v2`)**: Licensed under **Apache-2.0**.
- **OpenAI Whisper (`openai/whisper`)**: Licensed under **MIT License**.
