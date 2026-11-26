import os
from report_generator.helpers import (
    add_chapter_title, add_heading_1, add_heading_2, add_heading_3,
    add_p, add_bullet, add_callout, add_table, add_figure
)

def build_chapters_4_to_6(doc):
    # =========================================================================
    # CHAPTER 4: SYSTEM ARCHITECTURE, DATA DESIGN AND ENGINEERING DECISIONS
    # =========================================================================
    add_chapter_title(doc, 4, "System Architecture, Data Design and Engineering Decisions")
    
    add_heading_1(doc, "4.1", "Architectural Alternatives and Decision Criteria")
    add_p(doc, (
        "In accordance with ISO/IEC/IEEE 42010:2022 (Systems and software engineering — Architecture description), the architectural "
        "synthesis of the Chunk-Level Language Attribution and Code-Switch Transcription Platform began with an evaluation of two "
        "fundamentally opposing architectural patterns:"
    ))
    add_bullet(doc, "Pattern A — Monolithic End-to-End Multitask Model: In this paradigm, a single deep neural network (e.g., an end-to-end encoder-decoder Transformer) is trained to simultaneously ingest raw acoustic waveforms and output a composite sequence of tokens embedded with inline language identification tags (e.g., '<hi> नमस्ते </hi> <en> welcome </en>'). While conceptually elegant, this pattern exhibits critical engineering deficits for this capstone: (1) it acts as an opaque black box, preventing modular inspection of intermediate acoustic versus lexical failures; (2) it requires millions of parameters to be re-trained whenever a new lexical normalization rule or language pair is introduced; and (3) it conflates transcription errors with attribution errors, preventing independent verification.", bold_prefix="1. Alternative — ")
    add_bullet(doc, "Pattern B — Decoupled Modular Pipeline Architecture (Selected): In this pattern, the platform decomposes the processing lifecycle into distinct, independently testable subsystem stages: (1) Audio Ingestion & Normalization; (2) Foundational ASR; (3) Word-Level Temporal Alignment; (4) Multi-Tier Language Attribution; (5) Temporal Smoothing & Platt Calibration; (6) Code-Switch Boundary Detection; and (7) Interactive UI Visualization & Ground-Truth Annotation. This decoupled pattern was formally selected (ADR-03) because it allows off-the-shelf foundational ASR models (Whisper, Qwen) to be benchmarked without architectural re-training, enables transparent rule-based lexical normalization, and allows rigorous unit testing at every pipeline seam.", bold_prefix="2. Alternative — ")

    add_heading_1(doc, "4.2", "System Context View (C4 Model Level 1)")
    add_p(doc, (
        "The System Context Diagram (Figure 4.1) establishes the outer structural boundary of the platform, illustrating how human "
        "actors, external benchmark datasets, pretrained model registries, and downstream research tools interact with the platform."
    ))
    
    if os.path.exists('output_report/figures/fig4_1_context.png'):
        add_figure(doc, 'output_report/figures/fig4_1_context.png', "Figure 4.1: System Context Diagram (C4 Level 1) for the Code-Switch Platform", width_in=5.8)
        
    add_p(doc, (
        "As depicted in Figure 4.1, the Speech Researcher uploads audio recordings or selects benchmark samples and receives interactive "
        "color-coded transcript badges, playback controls, and structured JSON exports. The platform ingests benchmark audio and Kaldi "
        "manifests directly from the local MUCS 2021 dataset storage. It communicates with local and remote model registries (OpenAI Whisper, "
        "Hugging Face Transformers, Qwen-ASR) to load model weights and execution configurations. Downstream consumers access serialized "
        "JSON transcript payloads containing word timestamps, language tags, and boundary transition arrays."
    ))

    add_heading_1(doc, "4.3", "Component and Service Architecture (C4 Model Level 2 and Level 3)")
    add_p(doc, (
        "The internal realization of the platform is decomposed into an end-to-end processing pipeline (Figure 4.2) and a three-tier "
        "container service architecture (Figure 4.3)."
    ))
    
    if os.path.exists('output_report/figures/fig4_2_pipeline.png'):
        add_figure(doc, 'output_report/figures/fig4_2_pipeline.png', "Figure 4.2: End-to-End Multilingual Processing Pipeline Architecture (Stages 1–7)", width_in=6.0)
        
    add_p(doc, (
        "The processing lifecycle comprises seven sequential engineering stages:"
    ))
    add_bullet(doc, "Stage 1 — Audio Ingestion & Preprocessing: Implemented in `src/audio_loader.py`. Ingests audio files across standard containers (WAV, MP3, M4A, FLAC, OGG), downmixes multi-channel audio to monophonic PCM, resamples the stream to exactly 16,000 Hz, normalizes peak amplitude to $[-1.0, +1.0]$, and applies temporal slicing for windowed execution.", bold_prefix="• ")
    add_bullet(doc, "Stage 2 — Automatic Speech Recognition: Implemented in `src/transcriber.py` and `src/qwen_live_transcriber.py`. Dispatches preprocessed audio arrays to OpenAI Whisper Base or fine-tuned Qwen Hinglish ASR engines. Suppresses hallucination spirals by enforcing `condition_on_previous_text=False`.", bold_prefix="• ")
    add_bullet(doc, "Stage 3 — Word-Level Timestamp Alignment: Implemented in `src/word_alignment.py`. Performs dynamic time warping (DTW) and phoneme projection to generate discrete start ($t_{start}$) and end ($t_{end}$) timestamps for each decoded word token, clamping intervals to preserve strict temporal monotonicity.", bold_prefix="• ")
    add_bullet(doc, "Stage 4 — Multi-Tier Language Attribution: Implemented in `src/language_attribution_v2.py`. Decomposes attribution into Tier 1 (Unicode script classification) and Tier 2 (lexical normalization against bilingual seed lexicons), correctly attributing transliterated English technical terms and Romanized Hindi tokens.", bold_prefix="• ")
    add_bullet(doc, "Stage 5 — Temporal Smoothing & Confidence Calibration: Implemented in `src/language_sequence_smoothing.py` and `src/confidence_calibration.py`. Applies sliding window sequence smoothing to filter isolated label jitter, while fitting Platt logistic regression to map raw heuristics into empirical probabilities, flagging low-confidence tokens for human review.", bold_prefix="• ")
    add_bullet(doc, "Stage 6 — Code-Switch Boundary Detection: Implemented in `src/code_switch_detection.py`. Identifies language transition points across adjacent tokens ($hi \\to en$ and $en \\to hi$), extracting boundary timestamps and confidence metrics.", bold_prefix="• ")
    add_bullet(doc, "Stage 7 — Interactive Delivery & Verification: Implemented in `src/api.py`, `frontend/src/App.jsx`, and `annotation_app.py`. Delivers results via REST endpoints to an interactive React 19 client and manages independent ground-truth annotation workflows.", bold_prefix="• ")

    if os.path.exists('output_report/figures/fig4_3_components.png'):
        add_figure(doc, 'output_report/figures/fig4_3_components.png', "Figure 4.3: Container and Component Service Architecture (Client, Service, Storage)", width_in=5.8)

    add_heading_1(doc, "4.4", "API and Interface Design and Execution Sequence")
    add_p(doc, (
        "The asynchronous execution lifecycle is governed by the Sequence Diagram illustrated in Figure 4.4. Long-form speech transcription "
        "is inherently computationally intensive (RTF $\\approx 1.43$); executing inference synchronously within a standard HTTP request "
        "thread risks client timeouts and thread starvation. Consequently, the platform implements an asynchronous job polling pattern."
    ))
    
    if os.path.exists('output_report/figures/fig4_4_sequence.png'):
        add_figure(doc, 'output_report/figures/fig4_4_sequence.png', "Figure 4.4: Asynchronous Job Lifecycle and Processing Sequence Diagram", width_in=5.8)
        
    add_p(doc, (
        "1. The browser client issues a `POST /api/jobs/submit` request containing the audio payload and execution configuration.\n"
        "2. The FastAPI router validates the file, generates a UUID `job_id`, initializes an in-memory job state (`status = queued`), and immediately returns HTTP 200 with the tracking ID.\n"
        "3. The job is enqueued in a `BackgroundTasks` thread-pool worker, which invokes `Pipeline.run()`.\n"
        "4. The client polls `GET /api/jobs/{job_id}` at 1000 ms intervals, receiving real-time progress percentages and status messages.\n"
        "5. Upon pipeline completion, the worker serializes the full analysis payload into the job store (`status = completed`, `progress = 100`).\n"
        "6. The subsequent client poll retrieves the payload, allowing the React state machine to render interactive word badges and timeline scrubbers."
    ))

    add_heading_1(doc, "4.5", "Data Architecture, DFD Level 1, and Relational/Document Schemas")
    add_p(doc, (
        "Data movement across the platform is modeled via the Level 1 Data Flow Diagram (Figure 4.5), while structural data entities "
        "and schemas are defined in Figure 4.6."
    ))
    
    if os.path.exists('output_report/figures/fig4_5_dfd.png'):
        add_figure(doc, 'output_report/figures/fig4_5_dfd.png', "Figure 4.5: Data Flow Diagram (DFD Level 1) for Audio Ingestion and Annotation Streams", width_in=5.8)
        
    if os.path.exists('output_report/figures/fig4_6_schema.png'):
        add_figure(doc, 'output_report/figures/fig4_6_schema.png', "Figure 4.6: Relational and Document Schema for Manifests, Word Tokens, and Boundaries", width_in=5.8)
        
    add_p(doc, (
        "The data architecture maintains three primary schemas:\n"
        "1. RecordingManifestSchema: Tracks recording-level metadata including `recording_id`, `source_path`, `duration`, `sample_rate`, `utterance_count`, and `speaker_id`.\n"
        "2. WordTokenSchema: Represents individual word tokens containing `token_id`, `utterance_id`, `word_text`, `start`, `end`, `duration`, `script`, `predicted_language`, `raw_confidence`, `calibrated_probability`, `review_required`, and optional human `gold_language`.\n"
        "3. CodeSwitchBoundarySchema: Models transitions between adjacent tokens, recording `boundary_id`, `left_token_id`, `right_token_id`, `transition_type`, `boundary_time`, and `confidence`."
    ))

    add_heading_1(doc, "4.6", "AI and Foundational Model Architecture")
    add_p(doc, (
        "The platform incorporates two foundational ASR architectures: OpenAI Whisper Base (a 74-million parameter encoder-decoder "
        "Transformer operating on 80-channel log-mel spectrograms) and Qwen Hinglish 0.6B (`moorlee/qwen3-asr-0.6b-hinglish-openslr104-v2`, "
        "a specialized architecture fine-tuned on code-switched Hindi-English speech). In accordance with academic integrity directives, "
        "these models are benchmarked as external frozen foundations; no claim is made of training foundational speech weights from scratch."
    ))

    add_heading_1(doc, "4.7", "Security Architecture, Trust Boundaries, and Sanitization Gates")
    add_p(doc, (
        "The security architecture defines strict trust boundaries separating client input, application logic, and disk storage:\n"
        "• Trust Boundary 1 (Client Upload): All uploaded media streams pass through a validation gate in `src/audio_loader.py` that verifies magic bytes and decodes samples into raw float arrays, discarding client-provided filenames and metadata.\n"
        "• Trust Boundary 2 (Path Sanitization): Audio sample selection routes resolve target paths against authorized root directories (`dataset/`), raising HTTP 403 Forbidden on any path traversal attempt (`../`).\n"
        "• Trust Boundary 3 (Ground-Truth Isolation): Ground-truth CSV files are write-protected from automated pipeline execution, guaranteeing that model predictions cannot leak into human gold datasets (REQ-S06)."
    ))

    add_heading_1(doc, "4.8", "Deployment Topology")
    add_p(doc, (
        "The physical and logical deployment topology is illustrated in Figure 4.7. The platform executes entirely within a single-host "
        "workstation boundary, isolating services on distinct localhost ports (`:5173` for Vite client, `:8000` for FastAPI server)."
    ))
    
    if os.path.exists('output_report/figures/fig4_7_deployment.png'):
        add_figure(doc, 'output_report/figures/fig4_7_deployment.png', "Figure 4.7: Physical and Logical Deployment Topology with Trust Boundaries", width_in=5.8)

    add_heading_1(doc, "4.9", "Architecture Decision Records (ADRs)")
    add_p(doc, (
        "Six formal Architecture Decision Records (ADR-01 through ADR-06) govern the structural evolution of the platform, as summarized in Table 4.1."
    ))
    
    t4_1_headers = ["ADR ID", "Architectural Decision", "Alternatives Evaluated", "Driving Requirement", "Selected Rationale & Trade-off", "Residual Risk / Consequence"]
    t4_1_data = [
        ["ADR-01", "Whisper Base Baseline", "Wav2Vec2, Conformer, Whisper", "REQ-F03, REQ-Q01", "Whisper Base selected for reproducible open-source baseline. Zero-shot robustness across environments.", "Model prone to translation and repetition loops on Hinglish speech."],
        ["ADR-02", "Fixed-Chunk ASR Evaluation", "File-Level vs 15s/30s Chunks", "REQ-F03, REQ-F04", "Chunking bounds GPU memory and stops runaway hallucination loops.", "Word seam truncation causes deletion spikes (30/67 deletions in excerpt)."],
        ["ADR-03", "Decoupled Attribution Pipeline", "End-to-End Multitask vs Post-ASR", "REQ-F05, REQ-F06", "Decoupled pipeline allows independent unit testing of script, lexical, and boundary logic.", "Attribution inherits transcription spelling errors; relies on lexicon coverage."],
        ["ADR-04", "Ground-Truth Data Isolation", "Pre-filling predictions vs Blank Gold", "REQ-S06, REQ-Q02", "Blank audio-first templates prevent cognitive confirmation bias during annotation.", "Increases manual annotation duration and student annotator cognitive load."],
        ["ADR-05", "Flat File Storage (JSON/CSV)", "PostgreSQL DB vs Flat Files", "REQ-F08, REQ-Q01", "Flat files provide transparent git diffing and eliminate database installation overhead.", "Limits concurrent multi-user write throughput; requires file lock safeguards."],
        ["ADR-06", "Platt Logistic Calibration", "Raw Softmax vs Platt vs Isotonic", "REQ-F05, REQ-A01", "Platt scaling maps raw heuristics to empirical probabilities, reducing ECE to 0.0159.", "Trained on small 99-token pilot set; requires re-fitting on full adjudicated gold."]
    ]
    add_table(doc, t4_1_headers, t4_1_data, col_widths=[14, 28, 28, 18, 33, 26], caption="Table 4.1: Architecture Decision Register (ADR-01 to ADR-06) Summary")

    # =========================================================================
    # CHAPTER 5: SYSTEM IMPLEMENTATION, INTEGRATION AND DEPLOYMENT
    # =========================================================================
    add_chapter_title(doc, 5, "System Implementation, Integration and Deployment")
    
    add_heading_1(doc, "5.1", "Repository Structure and Module Mapping")
    add_p(doc, (
        "The project codebase is organized into modular packages conforming to software engineering best practices. Table 5.1 maps "
        "the physical repository modules to their corresponding engineering responsibilities and O1–O5 objective ownership."
    ))
    
    t5_1_headers = ["Repository Path / Module", "Engineering Responsibility", "Primary Technology / Library", "Objective Link", "Implementation Status"]
    t5_1_data = [
        ["src/audio_loader.py", "Audio ingestion, decoding, resampling to 16 kHz mono float32, and slicing", "SoundFile, FFmpeg, NumPy", "O1", "IMPLEMENTED & TESTED"],
        ["src/transcriber.py", "Whisper Base wrapper with anti-hallucination conditioning controls", "OpenAI Whisper, PyTorch", "O2", "IMPLEMENTED & TESTED"],
        ["src/qwen_live_transcriber.py", "Qwen Hinglish 0.6B live transcription and inference pipeline", "Transformers, PyTorch", "O2", "IMPLEMENTED & TESTED"],
        ["src/word_alignment.py", "Phoneme-level projection, dynamic time warping, and monotonic interval clamping", "WhisperX, NumPy, SciPy", "O2, O3", "IMPLEMENTED & TESTED"],
        ["src/language_attribution_v2.py", "Multi-tier script analysis, lexical normalization, and seed lexicon lookup", "Python Unicode, Regex", "O3", "IMPLEMENTED & TESTED"],
        ["src/language_sequence_smoothing.py", "Sliding window sequence smoothing to filter isolated label jitter", "Python Collections", "O3", "IMPLEMENTED & TESTED"],
        ["src/confidence_calibration.py", "Platt logistic regression calibration and review triage flagging", "Scikit-Learn, NumPy", "O3", "IMPLEMENTED & TESTED"],
        ["src/code_switch_detection.py", "Adjacent token transition detection and boundary timestamp extraction", "Python Dataclasses", "O3", "IMPLEMENTED & TESTED"],
        ["src/pipeline.py", "Unified orchestration engine executing Stages 1 through 6", "Python Domain Logic", "O3, O4", "IMPLEMENTED & TESTED"],
        ["src/api.py", "FastAPI REST service with async job management and PyTree compatibility", "FastAPI, Uvicorn", "O4", "IMPLEMENTED & TESTED"],
        ["frontend/src/App.jsx", "React 19 interactive Single Page Application with badge rendering and audio scrubber", "React 19, Vite 8, CSS3", "O4", "IMPLEMENTED & TESTED"],
        ["annotation_app.py", "CLI and standalone application for double-blind human ground-truth annotation", "Python CSV/JSON, SoundFile", "O1, O5", "IMPLEMENTED & TESTED"]
    ]
    add_table(doc, t5_1_headers, t5_1_data, col_widths=[32, 40, 28, 14, 33], caption="Table 5.1: Repository Module Mapping and O1–O5 Subsystem Traceability")

    add_heading_1(doc, "5.2", "Frontend Implementation and Interactive State Machine")
    add_p(doc, (
        "The frontend client is implemented as a modern Single Page Application (SPA) utilizing React 19 and Vite 8, located in `frontend/`. "
        "The client architecture maintains a centralized state machine in `App.jsx` managing:"
    ))
    add_bullet(doc, "Mode Selection & Sample Ingestion: Users switch seamlessly between uploading local audio files (`mode = 'upload'`) and selecting pre-cached benchmark samples (`mode = 'sample'`). In upload mode, file size and format extensions are validated prior to network submission.", bold_prefix="• ")
    add_bullet(doc, "Engine & Parameter Controls: Provides dropdown controls allowing users to select the ASR engine (`qwen` or `whisper`) and configure temporal duration bounds (`maxDuration` from 30 s to 300 s).", bold_prefix="• ")
    add_bullet(doc, "Asynchronous Job Polling: Dispatches multipart POST requests to `/api/jobs/submit`, captures the returned UUID `job_id`, and initiates a recursive polling loop via `fetch()` against `/api/jobs/{job_id}`, rendering a live progress bar and status indicator.", bold_prefix="• ")
    add_bullet(doc, "Interactive Word Badge UI: Upon job completion, decoded words are rendered as interactive badge components. Badges are color-coded by language attribution (Devanagari/Hindi: Soft Blue, English: Emerald Green, Other: Slate, Review Required: Warning Amber). Clicking any word badge instantly seeks the HTML5 audio player to the word's precise start timestamp ($t_{start}$).", bold_prefix="• ")
    add_bullet(doc, "Search and Language Filtering: A real-time search input filters displayed tokens by substring match, while language filter chips isolate specific language classes with <50 ms render latency.", bold_prefix="• ")
    add_bullet(doc, "Export Engine: Generates client-side blob downloads of the complete enriched transcript payload in standardized JSON format.", bold_prefix="• ")

    add_heading_1(doc, "5.3", "Backend Implementation and API Routing")
    add_p(doc, (
        "The backend service is realized in `src/api.py` utilizing the FastAPI asynchronous web framework. Key implementation highlights include:"
    ))
    add_bullet(doc, "PyTree Environment Compatibility Patch: To resolve symbol collision between PyTorch 2.1 internal `torch.utils._pytree` and Hugging Face Transformers during deep-learning inference, `api.py` injects a dynamic compatibility shim into `sys.modules` on startup, ensuring stable model initialization across varying Python virtual environments.", bold_prefix="• ")
    add_bullet(doc, "Asynchronous Job Store: Implements an in-memory thread-safe dictionary `jobs: Dict[str, Dict[str, Any]]` tracking job status, timestamps, progress percentages, and serialized results.", bold_prefix="• ")
    add_bullet(doc, "CORS and Lifecycle Management: Configures `CORSMiddleware` to permit local communication with the Vite client (`http://localhost:5173`) while denying unauthorized external origins.", bold_prefix="• ")

    add_heading_1(doc, "5.4", "Audio Preprocessing Pipeline (`src/audio_loader.py`)")
    add_p(doc, (
        "The audio ingestion pipeline is encapsulated in `src/audio_loader.py`. Audio files are loaded via `soundfile.read()`, with automatic "
        "fallback to an FFmpeg subprocess stream for compressed containers (MP3, AAC). Multi-channel audio is downmixed to mono via channel "
        "averaging: $x_{mono}[n] = \\frac{1}{C}\\sum_{c=1}^C x_c[n]$. Resampling to $16,000\\text{ Hz}$ is performed using band-limited sinc "
        "interpolation. If `max_duration` is specified, the audio array is sliced precisely at the sample index $N = \\lfloor f_s \\cdot t_{max} \\rfloor$, "
        "and peak amplitude normalization is applied to scale values into $[-1.0, +1.0]$."
    ))

    add_heading_1(doc, "5.5", "Speech Recognition Implementation (`src/transcriber.py`, `src/qwen_live_transcriber.py`)")
    add_p(doc, (
        "The speech recognition module abstracts underlying deep neural networks behind unified execution signatures. For Whisper, "
        "`src/transcriber.py` loads model weights and invokes `model.transcribe()` with explicit decoding safeguards: `condition_on_previous_text=False` "
        "(to prevent previous hallucinated tokens from biasing subsequent audio frames) and `compression_ratio_threshold=2.4` (to detect and prune "
        "repetitive generation loops). For Qwen Hinglish, `src/qwen_live_transcriber.py` formats input audio features into the multimodal "
        "encoder, generating verbatim Devanagari and Romanized Hinglish transcripts."
    ))

    add_heading_1(doc, "5.6", "Word-Level Alignment and Timestamps (`src/word_alignment.py`)")
    add_p(doc, (
        "Timestamp alignment is realized in `src/word_alignment.py`. The module accepts the decoded word sequence and raw 16 kHz audio. "
        "It projects phonetic representations against acoustic frames using dynamic time warping. The algorithm enforces strict monotonic "
        "clamping: for any consecutive words $w_i$ and $w_{i+1}$, the constraint $t_{start}(w_{i+1}) \\ge t_{start}(w_i)$ is enforced. Zero-duration "
        "intervals ($t_{end} - t_{start} \\le 0$) are detected, assigned a nominal 50 ms window, and flagged with an audit warning."
    ))

    add_heading_1(doc, "5.7", "Multi-Tier Language Attribution (`src/language_attribution_v2.py`)")
    add_p(doc, (
        "Language attribution is executed in two hierarchical tiers in `src/language_attribution_v2.py`:\n"
        "• Tier 1 (Script Analysis): Examines Unicode character code points. If all alphabetic characters fall within `U+0900..U+097F`, "
        "the token is provisionally classified as `script = Devanagari`. If within `U+0041..U+007A`, it is classified as `script = Latin`.\n"
        "• Tier 2 (Lexical Normalization): Disentangles script from language. Devanagari tokens are matched against a phonetic transliteration "
        "dictionary of English technical vocabulary (e.g., 'इंटरफ़ेस' -> 'interface' -> `lang = en`). Conversely, Latin tokens are cross-referenced "
        "against Romanized Hindi frequency lists (e.g., 'karna', 'hoga' -> `lang = hi`). Unmatched tokens retain script-dominant assignments, "
        "while ambiguous tokens receive `lang = uncertain`."
    ))

    add_heading_1(doc, "5.8", "Temporal Smoothing and Platt Calibration")
    add_p(doc, (
        "Temporal smoothing (`src/language_sequence_smoothing.py`) processes sequential tokens using a 3-token sliding window. If a single "
        "token $w_i$ is assigned language $L_A$ while both its immediate neighbors $w_{i-1}$ and $w_{i+1}$ share language $L_B$ (e.g., Hindi -> English -> Hindi), "
        "the center token is evaluated: if its raw confidence is low ($c < 0.70$), it is relabeled to $L_B$ and flagged as `smoothed = True`. "
        "Confidence calibration (`src/confidence_calibration.py`) applies a logistic mapping $\\hat{p} = 1 / (1 + e^{A \\cdot c + B})$, fitted via "
        "maximum likelihood on human-verified pilot tokens, reducing calibration error significantly."
    ))

    add_heading_1(doc, "5.9", "Code-Switch Boundary Detection (`src/code_switch_detection.py`)")
    add_p(doc, (
        "The code-switch detection engine iterates across smoothed word tokens, comparing adjacent lexical language assignments. Whenever "
        "$lang(w_i) \\ne lang(w_{i+1})$ (excluding punctuation and non-speech artifacts), a `CodeSwitchBoundary` entity is instantiated. "
        "The transition timestamp is computed as the midpoint between the offset of $w_i$ and the onset of $w_{i+1}$: "
        "$t_{boundary} = (t_{end}(w_i) + t_{start}(w_{i+1})) / 2$."
    ))

    add_heading_1(doc, "5.10", "Unified Pipeline Integration (`src/pipeline.py`)")
    add_p(doc, (
        "The unified pipeline (`src/pipeline.py`) chains all algorithmic modules into a cohesive execution flow. In Phase 6 integration "
        "testing, executing the unified pipeline with pre-cached ASR features completed in exactly 0.142 seconds across 27 words, successfully "
        "extracting 13 language chunks, 12 code-switch boundaries, 1 smoothed token, and flagging 2 tokens for human review triage, "
        "proving seamless architectural interoperability."
    ))

    add_heading_1(doc, "5.11", "Build, Configuration, and Environment Setup")
    add_p(doc, (
        "The platform environment is reproducible via standard tooling:\n"
        "1. Backend: Python 3.10 virtual environment configured with `pip install -r requirements.txt`. FFmpeg must be present on system PATH.\n"
        "2. Frontend: Node.js 18+ runtime executing `npm install` inside `frontend/`, launched via `npm run dev` or compiled via `npm run build`.\n"
        "3. Unified Server: Launched via `python run_server.py`, serving both the FastAPI REST API and static frontend assets."
    ))

    add_heading_1(doc, "5.12", "Known Implementation Limitations")
    add_p(doc, (
        "Current implementation trade-offs include: (1) ASR decoding does not implement acoustic overlap across chunk seams, causing word "
        "omissions at 30-second boundaries; (2) Platt calibration currently defaults to fallback regression parameters in the absence of a "
        "pre-trained calibration file; and (3) storage relies on flat JSON/CSV files rather than a concurrent relational database."
    ))

    # =========================================================================
    # CHAPTER 6: VERIFICATION, VALIDATION, SECURITY AND OPERATIONAL RELIABILITY
    # =========================================================================
    add_chapter_title(doc, 6, "Verification, Validation, Security and Operational Reliability")
    
    add_heading_1(doc, "6.1", "Verification and Validation Philosophy")
    add_p(doc, (
        "In strict conformance with ISO/IEC/IEEE 29119 (Software Testing), the quality assurance strategy distinguishes between "
        "verification (\"Was the software built correctly according to specification?\") and validation (\"Does the software solve the "
        "real-world stakeholder problem under realistic conditions?\"). Verification is established through automated unit, component, "
        "and integration testing suites. Validation is established through empirical baseline benchmarking and ground-truth comparison."
    ))

    add_heading_1(doc, "6.2", "Unit and Component Testing Strategy")
    add_p(doc, (
        "The repository contains 30 dedicated test modules located in `tests/`, covering every algorithmic stage. Test suites utilize `pytest` "
        "with mocked audio arrays and frozen synthetic JSON payloads to guarantee deterministic execution without requiring continuous GPU inference."
    ))

    add_heading_1(doc, "6.3", "API, Contract, and Integration Testing")
    add_p(doc, (
        "API integration tests (`tests/test_api.py`, `test_api_save.py`) validate HTTP route contracts, multipart file upload parsing, "
        "asynchronous job state progression, and JSON response schema conformance against REQ-F01 through REQ-F08."
    ))

    add_heading_1(doc, "6.4", "Key Test Scenarios and Boundary Conditions")
    add_p(doc, (
        "Table 6.1 defines ten critical test scenarios executed across the platform to evaluate functional robustness under boundary conditions."
    ))
    
    t6_1_headers = ["Test Scenario ID", "Test Condition & Acoustic Character", "Expected System Behaviour", "Observed Test Result", "Verification Status"]
    t6_1_data = [
        ["TC-01", "Standard code-switched Hindi-English audio", "Full transcription, word timestamps, language attribution", "Successful end-to-end execution", "PASS"],
        ["TC-02", "Monolingual English-only speech", "100% tokens attributed as 'en'; zero boundary transitions", "Verified in component test suite", "PASS"],
        ["TC-03", "Monolingual Hindi-only speech (Devanagari)", "100% tokens attributed as 'hi'; zero boundary transitions", "Verified in component test suite", "PASS"],
        ["TC-04", "Rapid intra-sentential switching (<= 2 words/switch)", "Preserve short genuine switches without over-smoothing", "Verified via NT-3 negative test", "PASS"],
        ["TC-05", "Acoustic background noise / low SNR audio", "Graceful transcription degradation; elevated review flags", "Acoustic noise logged in audit", "PASS"],
        ["TC-06", "Short audio clip (< 0.5 seconds)", "Descriptive error rejection without unhandled crash", "SoundFile validation intercept", "PASS"],
        ["TC-07", "Long-duration audio (> 300 seconds)", "Chunked execution; bounded memory consumption", "Full 30-WAV run executed (26,676s)", "PASS"],
        ["TC-08", "Corrupted / invalid audio binary payload", "HTTP 400 Bad Request; graceful error JSON", "Verified via TC-SEC-01", "PASS"],
        ["TC-09", "Missing language / timestamp metadata", "Detection of invalid schema; transition to degraded state", "Verified via NT-2 negative test", "PASS"],
        ["TC-10", "Ambiguous / low-confidence word tokens", "Automatic assignment of review_required = True", "Verified via NT-4 negative test", "PASS"]
    ]
    add_table(doc, t6_1_headers, t6_1_data, col_widths=[18, 38, 38, 26, 15], caption="Table 6.1: Representative Test Scenarios and Boundary Conditions")

    add_heading_1(doc, "6.5", "Empirical Negative Testing (NT-1 through NT-5)")
    add_p(doc, (
        "To rigorously verify system resilience, five automated negative test contracts (NT-1 through NT-5) were executed, as recorded in Table 6.2."
    ))
    
    t6_2_headers = ["Test Contract ID", "Failure Mode Simulated", "Expected Safeguard Contract", "Observed Empirical Behaviour", "Contract Result"]
    t6_2_data = [
        ["NT-1", "File-Level Language Collapse", "Detect language collapse; enter degraded review mode", "Pipeline entered degraded_collapse state; 20 words flagged for review", "PASS"],
        ["NT-2", "Metadata / Timestamp Loss", "Detect missing metadata; expose partial failure state", "Pipeline status: partial_failure; failed stage: validation", "PASS"],
        ["NT-3", "Over-Smoothing of Short Switches", "Preserve high-confidence rapid language transitions", "0 genuine short switches smoothed; boundaries preserved", "PASS"],
        ["NT-4", "Unsafe Confidence Calibration", "Ambiguous tokens must trigger review triage flag", "1 ambiguous token flagged with review_required = True", "PASS"],
        ["NT-5", "Unfair Baseline Comparison", "Detect mismatched evaluation populations & flag error", "Mismatch detected = True; execution blocked", "PASS"]
    ]
    add_table(doc, t6_2_headers, t6_2_data, col_widths=[18, 32, 38, 38, 14], caption="Table 6.2: Empirical Negative Test (NT-1 to NT-5) Execution Summary")

    add_heading_1(doc, "6.6", "Formal Acceptance Criteria Testing (AC-1 through AC-4)")
    add_p(doc, (
        "Formal release acceptance testing was executed against the four frozen criteria defined in `docs/O1_engineering_contract.md`:\n"
        "• AC-1 (Representative Operation): Evaluated over valid benchmark inputs; pipeline executed with status `success` (PASS).\n"
        "• AC-2 (Boundary / Failure Operation): Evaluated over corrupted inputs; pipeline returned status `partial_failure` with descriptive diagnostics (PASS).\n"
        "• AC-3 (Evaluation Infrastructure & Workflow): Evaluated the held-out partition generation script (`src/create_partition.py`) and audio-first annotation interface (`annotation_app.py`). Zero-leakage data separation and save persistence verified across 13 regression tests (PASS).\n"
        "• AC-4 (Frozen Resource Envelope): Workstation hardware profile and memory footprint were captured during full benchmark execution (~15.69 GB RAM, ~29% CPU) (PASS)."
    ))

    add_heading_1(doc, "6.7", "Security, Privacy, and Abuse Testing")
    add_p(doc, (
        "Security validation verified three critical threat vectors: (1) Path Traversal: Passing malicious relative paths (`../../etc/passwd`) "
        "to `/api/analyze-sample` resulted in immediate HTTP 403 Forbidden rejection; (2) MIME Spoofing: Uploading executable binaries renamed "
        "with `.wav` extensions was intercepted by SoundFile header decoding, raising HTTP 400 Bad Request; and (3) Ground-Truth Tampering: "
        "Automated regression tests confirmed that pipeline execution cannot write to or overwrite files in `annotations/`."
    ))

    add_heading_1(doc, "6.8", "Operational Reliability and Persistence Bugfix (CHG-ANN-001)")
    add_p(doc, (
        "During Phase I-3 integration testing, a critical bug was identified in the annotation interface: saving language progress appeared "
        "to succeed on disk, but refreshing the browser reverted the UI to stale labels. Root-cause diagnosis revealed twofold failure: "
        "(1) aggressive browser caching on `GET /api/load`, and (2) Javascript DOM evaluation race conditions in `saveToken()`. "
        "The engineering change CHG-ANN-001 resolved the defect by: (a) injecting `Cache-Control: no-store, no-cache` headers on all load routes; "
        "and (b) explicitly extracting DOM values prior to assignment. A suite of 13 regression tests was added to "
        "`tests/test_independent_annotation_workflow.py`, with all 22 tests in the suite passing deterministically."
    ))

    add_heading_1(doc, "6.9", "Defect Management and Residual Operational Risks")
    add_p(doc, (
        "All known defects are tracked in the project register. Residual operational risks include: (1) evaluation on larger multi-speaker "
        "corpora beyond the current benchmark subsets; (2) reliance on fallback Platt parameters when domain-specific calibration data "
        "is unavailable; and (3) word omissions at fixed chunk boundaries without acoustic overlap in long-form audio."
    ))
