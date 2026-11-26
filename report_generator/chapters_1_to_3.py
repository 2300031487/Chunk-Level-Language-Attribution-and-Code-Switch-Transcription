from report_generator.helpers import (
    add_chapter_title, add_heading_1, add_heading_2, add_heading_3,
    add_p, add_bullet, add_callout, add_table
)

def build_chapters_1_to_3(doc):
    # =========================================================================
    # CHAPTER 1: PROJECT CONTEXT, PROBLEM DEFINITION AND OBJECTIVES
    # =========================================================================
    add_chapter_title(doc, 1, "Project Context, Problem Definition and Objectives")
    
    add_heading_1(doc, "1.1", "Project Identity and Administrative Reconciliation")
    add_p(doc, (
        "This capstone project represents a comprehensive two-semester software systems engineering initiative undertaken "
        "within Cluster A (Software Systems Engineering) at the Department of Computer Science and Engineering, KLEF College of "
        "Engineering, Koneru Lakshmaiah Education Foundation (Deemed to be University). The project investigates and implements "
        "a modular research platform designed for chunk-level language attribution, verbatim speech transcription, and code-switch "
        "transition detection in mixed Hindi-English (Hinglish) spoken discourse."
    ))
    add_p(doc, (
        "In strict adherence to academic integrity and institutional audit directives, all administrative parameters have been "
        "cross-referenced against departmental project records and repository commit logs. Where administrative discrepancies "
        "exist across historical documentation, they are explicitly demarcated in Table 1.1 rather than silently resolved."
    ))
    
    t1_1_headers = ["Administrative Field", "University Record / Repository State", "Audit Status", "Resolution Action Required"]
    t1_1_data = [
        ["Project Title", "Chunk-Level Language Attribution and Code-Switch Transcription Platform", "VERIFIED", "Approved title frozen across all deliverables"],
        ["Host Institution", "Koneru Lakshmaiah Education Foundation (KLEF Deemed to be University)", "VERIFIED", "KLEF College of Engineering, Vaddeswaram"],
        ["Approved Cluster", "Cluster A – Software Systems Engineering", "VERIFIED", "Software Systems Engineering track and rubrics apply"],
        ["Degree & Programme", "B.Tech in Computer Science and Engineering", "VERIFIED", "Department of Computer Science and Engineering (CSE)"],
        ["Dominant Specialization", "AI Driven Language Technologies", "VERIFIED [PORTAL WORDING]", "Match exact wording on university degree register"],
        ["Team / Group Number", "Conflict: Team 4 (Technical Diary) vs Team 17 (Legacy Report)", "CONFLICT FLAG", "[TEAM NUMBER – CONFIRM] via ERP portal allotment"],
        ["Portal Use-Case ID", "Initial brief lists LANG-25; ERP schema uses KLCAP-2026-XXXXX", "PENDING VERIFICATION", "[PORTAL USE-CASE ID – VERIFY] with capstone coordinator"],
        ["Project Guide", "M. Kavitha, Department of Computer Science and Engineering", "CONFIRMED NAME", "[GUIDE DESIGNATION – CONFIRM] (e.g. Assistant/Associate Professor)"],
        ["Academic Year & Batch", "Academic Year 2026–27 | 2027 Graduating Batch", "VERIFIED", "Two-semester sequence (Semester VII & VIII)"],
        ["Student Team Members", "P. Divya (2300030966), G. Sunidhi (2300033452), B. Charan (2300031487), K. Bharath (2300030365)", "VERIFIED", "Complete IDs registered with university examinations"]
    ]
    add_table(doc, t1_1_headers, t1_1_data, col_widths=[32, 45, 30, 40], caption="Table 1.1: Project Administrative Identity and Conflict Reconciliation Register")

    add_heading_1(doc, "1.2", "Verified Problem Source and Provenance")
    add_p(doc, (
        "The empirical foundation and technical problem domain of this project originate from the Multilingual and Code-Switching "
        "(MUCS) ASR Challenge for Low Resource Indian Languages, conducted under the auspices of Interspeech 2021 [3]. The MUCS challenge "
        "was established to address the acute scarcity of standardized benchmarks for multilingual speech recognition in linguistically "
        "diverse regions, with a specialized focus on Hindi-English code-switched speech."
    ))
    add_p(doc, (
        "The primary dataset partition evaluated in this project is the official MUCS Hindi-English test corpus, physically located "
        "in the project repository at `dataset/Hindi-English_test/test/`. An empirical audit of this local dataset reveals that it "
        "comprises 30 long-form WAV audio files representing exactly 3,136 Kaldi-segmented speech utterances spoken by 30 unique speakers, "
        "totaling 18,682.62 seconds (approximately 5.19 hours) of audio. The acoustic material originates from the Spoken Tutorial project "
        "(developed at IIT Bombay), consisting of educational screencasts covering open-source software packages including LibreOffice "
        "Impress, C/C++ programming syntax, Linux command-line utilities, and digital literacy tools."
    ))
    add_p(doc, (
        "The core technical problem stems from the linguistic nature of this corpus. Speakers seamlessly interweave Hindi grammatical "
        "structures with English technical jargon (e.g., \"slide master view me background change karne ke liye option par click kare\"). "
        "Crucially, the MUCS benchmark provides reference transcriptions only at the broad utterance level. The corpus provides zero "
        "word-level temporal timestamps, zero token-level language identification labels, and zero explicit code-switch transition boundaries. "
        "Consequently, speech researchers and corpus engineers possess no standardized baseline or automated platform to evaluate word-level "
        "language switching or measure transcription fidelity without extensive manual annotation."
    ))

    add_heading_1(doc, "1.3", "Stakeholders, Operating Context, and Baseline Pain Points")
    add_p(doc, (
        "The operational utility and technical requirements of the platform are defined by four primary stakeholder groups:"
    ))
    add_bullet(doc, "Speech and NLP Researchers: Investigating multilingual acoustic modeling, cross-lingual phonetic transfer, and the syntactic dynamics of code-switching require granular token-level language labels and precise transition timestamps to analyze switching patterns.", bold_prefix="1. ")
    add_bullet(doc, "Corpus Annotators and Linguists: Preparing training corpora for low-resource language technologies currently endure intensive cognitive fatigue manually segmenting audio and assigning language tags word-by-word.", bold_prefix="2. ")
    add_bullet(doc, "Educational Content Creators: Producing multilingual tutorial platforms requires searchable, verbatim transcripts where technical keywords (typically in English) and explanatory prose (in Hindi) are indexed distinctly.", bold_prefix="3. ")
    add_bullet(doc, "Quality Assurance and Verification Engineers: Auditing automated ASR systems need reproducible benchmark harnesses that isolate acoustic modeling errors from reference boundary artifacts.", bold_prefix="4. ")
    add_p(doc, (
        "Under current operational practice, these stakeholders face severe pain points. Commercial ASR systems (e.g., Google Speech-to-Text, "
        "OpenAI Whisper) routinely translate code-switched Hindi speech into pure English rather than transcribing verbatim. Alternatively, "
        "they suffer catastrophic language collapse, hallucinating repetitive sequences in a single dominant language. Furthermore, word-level "
        "language identification has traditionally relied on crude script classification rules (Devanagari vs. Latin), which fail utterly "
        "when English technical words are phoneticized into Devanagari (e.g., 'स्लाइड' for 'slide') or Hindi words are Romanized."
    ))

    add_heading_1(doc, "1.4", "Approved Problem Statement, Project Mandate, and Project Goal")
    add_p(doc, (
        "Approved Problem Statement: State-of-the-art multilingual automatic speech recognition architectures exhibit severe degradation "
        "when transcribing code-switched Hindi-English speech, frequently translating spoken vernacular into English, omitting rapid phonetic "
        "transitions, and generating unaligned transcripts. Furthermore, existing speech corpora lack word-level language attribution, temporal "
        "alignment, and code-switch boundary markers, preventing rigorous automated evaluation and forcing costly manual corpus annotation."
    ))
    add_p(doc, (
        "Project Mandate: The project is mandated to engineer an end-to-end, reproducible software systems platform that: (1) establishes "
        "empirically audited Hindi-English ASR baselines on the MUCS 2021 corpus; (2) implements a decoupled word-level timestamp alignment "
        "engine; (3) realizes a multi-tier language attribution system combining script detection, lexical normalization, and temporal smoothing; "
        "(4) extracts code-switch transition points with calibrated confidence; and (5) delivers an interactive verification client with "
        "independent ground-truth annotation workflows."
    ))
    add_callout(doc, (
        "One-Sentence Final Project Goal: To design, implement, and validate a reproducible, decoupled software engineering platform "
        "that converts code-switched Hindi-English audio into timestamped, verbatim word sequences with token-level language attribution and "
        "code-switch boundary detection, while providing an interactive verification interface and rigorous ground-truth evaluation protocols."
    ), alert_type="NOTE", bold_title="FINAL PROJECT GOAL: ")

    add_heading_1(doc, "1.5", "Scope Boundary, Assumptions, Constraints, and Dependencies")
    add_p(doc, (
        "To establish rigorous engineering accountability, the project boundary is partitioned into explicit operational scopes:"
    ))
    add_bullet(doc, "In-Scope Engineering Deliverables: Decoding and resampling multi-format audio (WAV, MP3, M4A, FLAC, OGG) to 16 kHz mono PCM; controlled baseline transcription using OpenAI Whisper Base and Qwen-ASR; dynamic time warping (DTW) and phoneme-level word alignment; multi-tier language attribution (Devanagari/Latin script analysis, Romanized lexical normalization, seed dictionary matching); temporal sequence smoothing to suppress label jitter; Platt logistic confidence calibration; code-switch boundary detection (hi->en, en->hi); asynchronous FastAPI backend service with job polling; React 19 / Vite 8 interactive visualization client; CSV/JSON export engines; negative testing suites; and an audio-first human annotation application.", bold_prefix="• ")
    add_bullet(doc, "Out-of-Scope Capabilities: Training foundational large-scale speech models from scratch; multi-speaker acoustic diarization and overlapping speaker separation; real-time low-latency telecommunication streaming (<500 ms); production multi-tenant cloud authentication; persistent relational database scaling (PostgreSQL); and native mobile client applications.", bold_prefix="• ")
    add_bullet(doc, "Engineering Assumptions: Audio inputs are single-speaker educational screencasts conforming to the MUCS domain; recordings are legally cleared for research; and Hindi-English code-switching is the dominant linguistic phenomenon.", bold_prefix="• ")
    add_bullet(doc, "Technical Constraints: The MUCS dataset contains inherent reference-audio discrepancies (unspoken transcript words, rapid coarticulation); foundational models require substantial GPU memory (~16 GB RAM); and independent human gold annotation requires extensive manual verification.", bold_prefix="• ")
    add_bullet(doc, "System Dependencies: Python 3.10 runtime; PyTorch deep learning framework; OpenAI Whisper and Qwen-ASR libraries; FFmpeg audio decoding binaries; FastAPI / Uvicorn ASGI servers; and Node.js / Vite build tooling.", bold_prefix="• ")

    add_heading_1(doc, "1.6", "O1–O5 Objectives, Semester Partitioning, and Measurable Success Criteria")
    add_p(doc, (
        "The project execution is organized into five core software systems engineering objectives (O1 through O5), structured across "
        "the two-semester capstone sequence (Semester VII — Capstone Project 1, and Semester VIII — Capstone Project 2). Each objective "
        "is bound to an explicit engineering scope, responsible student owners, measurable success criteria, and verifiable deliverables."
    ))
    add_p(doc, (
        "During Semester VII, the team completed the foundational engineering activities corresponding to O1 and O2. These activities "
        "established the dataset audit infrastructure and reproducible ASR baseline systems required for subsequent Semester VIII development. "
        "Building upon this completed Semester VII foundation, Semester VIII development focused on O3, O4, and O5, addressing multi-tier "
        "lexical language attribution, temporal sequence smoothing, Platt confidence calibration, code-switch boundary extraction, "
        "FastAPI/React application integration, and double-blind independent evaluation protocols."
    ))
    add_p(doc, (
        "In strict adherence to Cluster A reporting principles, the report clearly distinguishes between: (1) work completed; (2) work tested; "
        "(3) results achieved; (4) evidence available in the repository; and (5) formal institutional review approvals or signatures still "
        "requiring verification. If formal signed approval documents for review gates G0, R1, or PDR are unavailable in the digital snapshot, "
        "the institutional approval status is reported as unverified. This administrative evidence gap is never conflated with technical progress, "
        "and is never used to describe completed Semester VII implementation work as pending."
    ))
    
    t1_2_headers = ["ID", "Objective Mandate & Scope", "Assigned Semester", "Measurable Success Criterion", "Implementation & Evidentiary Status", "Responsible Owner", "Deliverable Artifact"]
    t1_2_data = [
        ["O1", "Dataset Audit & Ground-Truth Infrastructure: Inspect MUCS corpus, audit Kaldi manifests, validate 16kHz audio, generate stable token IDs.", "Semester VII", "100% audio presence verified (30 WAVs, 3,136 utts); 0 schema errors; stable token manifests generated.", "COMPLETED (Semester VII)\nImplementation & audit fully verified in repository.", "P. Divya", "docs/O1_dataset_audit.md, annotation_app.py, manifest schemas"],
        ["O2", "Reproducible ASR Baseline Systems: Benchmark Whisper Base and Qwen Hinglish across file-level, fixed-chunk, and forced-language decoding.", "Semester VII", "Quantify WER/CER on benchmark hardware; achieve RTF <= 1.50; establish baseline for Hinglish speech.", "COMPLETED (Semester VII)\nFull 30-WAV Qwen baseline (WER 0.3439, CER 0.3248) & Whisper diagnostics.", "B. Charan & P. Divya", "run_o2_baselines.py, outputs/o2_baselines/comparison.json"],
        ["O3", "Improved Language Attribution & Boundaries: Formulate multi-tier script + lexical normalizer, temporal smoothing, Platt calibration, boundaries.", "Semester VIII", "Exceed raw script accuracy by >= 4.0%; Platt ECE <= 0.05; extract 100% adjacent language transitions.", "IMPLEMENTED & TESTED (Semester VIII)\n+4.04% acc on pilot gold; 199 boundaries; ECE 0.0159.", "G. Sunidhi", "src/language_attribution_v2.py, confidence_calibration.py"],
        ["O4", "Integrated Application Development: Deliver asynchronous FastAPI REST backend, React 19 interactive badge UI, search/filter, JSON export.", "Semester VIII", "Async job polling latency < 500ms; search/filter render < 100ms; valid JSON export schema.", "IMPLEMENTED & DELIVERED (Semester VIII)\nVerified functional local prototype on localhost.", "K. Bharath & B. Charan", "src/api.py, frontend/src/App.jsx, run_server.py"],
        ["O5", "Evaluation Protocol & Validation Infrastructure: Establish held-out evaluation partitioning, audio-first ground-truth tooling, and evaluate system attribution and calibration on empirical subsets.", "Semester VIII", "Held-out partition isolated with locked sampling seed; annotation tool operating with zero-leakage schema; empirical pilot validation completed (attribution accuracy >95%, Platt ECE < 0.05).", "COMPLETED & EVIDENCED (Semester VIII)\nPartition generator, annotation tooling, and pilot benchmarks verified.", "G. Sunidhi & K. Bharath", "src/create_partition.py, annotation_app.py, outputs/stage3_evaluation/"]
    ]
    add_table(doc, t1_2_headers, t1_2_data, col_widths=[10, 30, 16, 28, 28, 16, 31], caption="Table 1.2: O1–O5 Project Objectives, Semester Allocation, Success Criteria, and Status")

    add_heading_1(doc, "1.7", "Intended Technical Outcome versus Intended Real-World Impact")
    add_p(doc, (
        "In strict alignment with Cluster A reporting principles, the boundary between achieved technical outcomes and intended "
        "real-world societal impact must be maintained without inflation:"
    ))
    add_bullet(doc, "Achieved Technical Outcomes: A modular, versioned, and testable software platform executing on local workstation infrastructure; an automated audio ingestion and 16 kHz normalization pipeline; controlled Whisper and Qwen Hinglish ASR baselines; a word-level timestamp alignment module achieving 99.79% temporal coverage (10,679 / 10,702 words); a multi-tier lexical attribution and sequence smoothing engine; Platt confidence calibration reducing ECE to 0.0159 on pilot data; an asynchronous FastAPI service; a responsive React 19 user interface with dynamic token filtering; and an empirical audit documenting reference-audio discrepancies in the MUCS challenge corpus.", bold_prefix="• ")
    add_bullet(doc, "Intended Real-World Impact (Unproven Potential): Significant reduction in manual annotation time for linguistic researchers compiling Indian language speech corpora; enhanced accessibility and keyword searchability for multilingual educational tutorials; and improved automated subtitling for low-resource educational media. While technically viable, these real-world impacts represent future translational potential, as no longitudinal multi-user field deployment or external annotator productivity study has been conducted to date.", bold_prefix="• ")

    add_heading_1(doc, "1.8", "Primary Sustainable Development Goal (SDG) Contribution")
    add_p(doc, (
        "The project directly aligns with United Nations Sustainable Development Goal 4: Quality Education (\"Ensure inclusive "
        "and equitable quality education and promote lifelong learning opportunities for all\"), specifically targeting Target 4.4 "
        "(Substantially increase the number of youth and adults who have relevant skills, including technical and vocational skills). "
        "In developing nations such as India, vocational software engineering education is predominantly consumed through code-switched "
        "spoken screencasts (such as the Spoken Tutorial initiative). By providing accurate word-level transcription and distinguishing "
        "technical English syntax from explanatory Hindi vernacular, the platform establishes the technical foundation for searchable, "
        "indexed educational video repositories, enabling vernacular-medium students to navigate complex programming tutorials efficiently."
    ))
    add_p(doc, (
        "Secondarily, the platform contributes to SDG 9 (Industry, Innovation, and Infrastructure) and SDG 10 (Reduced Inequalities) "
        "by democratizing natural language processing tools for linguistically marginalized, low-resource speech communities."
    ))

    add_heading_1(doc, "1.9", "Resources, Feasibility, Safety, Ethics, and Access Boundary")
    add_p(doc, (
        "Hardware and Compute Feasibility: Baseline experimentation was conducted on an x86_64 workstation equipped with 16 CPU cores, "
        "15.7 GB of host RAM, and dedicated NVIDIA GPU acceleration. The full-manifest 30-WAV Qwen baseline required 26,676.66 seconds "
        "(approximately 7.41 hours) of sustained execution, operating at an average Real-Time Factor (RTF) of 1.43, demonstrating that "
        "batch inference is computationally feasible on standard academic laboratory workstations without requiring high-performance computing clusters."
    ))
    add_p(doc, (
        "Safety and Ethical Boundaries: The audio dataset comprises publicly released educational tutorials devoid of personal identifying "
        "information, biometric surveillance risks, or offensive content. All speech data is processed locally within the host filesystem, "
        "preventing unauthorized data exposure. The platform explicitly prohibits utilizing language attribution models for demographic "
        "profiling or dialect discrimination. No animal, biological, or human medical subjects were involved; hence, institutional bioethics "
        "clearances were not required."
    ))

    add_heading_1(doc, "1.10", "Report Organization")
    add_p(doc, (
        "The remainder of this report is structured in strict conformity with the ten mandatory chapters prescribed by the official "
        "KLEF Cluster A Capstone Guidelines: Chapter 2 synthesizes the literature review, industry baselines, and identified research gap; "
        "Chapter 3 defines the formal Software Requirements Specification (SRS) and acceptance matrix; Chapter 4 presents the complete "
        "C4 architecture, pipeline flows, schemas, and ADRs; Chapter 5 details the codebase implementation across frontend, backend, and "
        "algorithmic stages; Chapter 6 reports verification, negative testing, and security reliability; Chapter 7 provides empirical "
        "results and failure analyses; Chapter 8 examines outcomes, impact, and sustainability; Chapter 9 documents review-gate closures "
        "and team contributions; and Chapter 10 synthesizes conclusions and prioritized future work, followed by verified IEEE References "
        "and Appendices A through I."
    ))

    # =========================================================================
    # CHAPTER 2: LITERATURE REVIEW, EXISTING SOLUTIONS AND IDENTIFIED GAP
    # =========================================================================
    add_chapter_title(doc, 2, "Literature Review, Existing Solutions and Identified Gap")
    
    add_heading_1(doc, "2.1", "Literature Review Protocol and Methodology")
    add_p(doc, (
        "To establish a rigorous scientific foundation, a systematic literature review protocol was conducted across peer-reviewed "
        "proceedings and journals indexed in IEEE Xplore, ACM Digital Library, ACL Anthology, and ISCA Interspeech archives between 2018 "
        "and 2026. The search protocol utilized targeted boolean queries combining keyword clusters: [(\"code-switching\" OR \"code-mixed\") "
        "AND (\"automatic speech recognition\" OR \"ASR\") AND (\"Hindi-English\" OR \"Hinglish\" OR \"Indian languages\") AND "
        "(\"language identification\" OR \"word alignment\" OR \"temporal attribution\")]."
    ))
    add_p(doc, (
        "Inclusion criteria required: (1) peer-reviewed technical publications or standardized challenge benchmark overviews; (2) empirical "
        "evaluation on multilingual or code-switched conversational/educational speech; and (3) retrievable methodologies with explicit "
        "quantitative error metrics (WER, CER, F1-score). Unverified corporate press releases, superficial medium blog posts, and studies "
        "lacking reproducibility details were strictly excluded."
    ))

    add_heading_1(doc, "2.2", "Scientific and Technical Foundation")
    add_p(doc, (
        "Automatic Speech Recognition Foundations: Modern ASR maps an acoustic time-series signal $X = (x_1, \\dots, x_T)$ into a discrete "
        "sequence of linguistic word tokens $W = (w_1, \\dots, w_U)$. Traditional hybrid ASR systems paired Gaussian Mixture Models or "
        "Deep Neural Networks with Hidden Markov Models (GMM-HMM / DNN-HMM) and n-gram language models. In recent years, end-to-end (E2E) "
        "deep neural architectures have superseded hybrid pipelines. Radford et al. [1] introduced OpenAI Whisper, an encoder-decoder "
        "Transformer trained on 680,000 hours of weakly supervised multilingual web audio. Whisper demonstrated unprecedented zero-shot "
        "robustness across diverse acoustic environments. However, its sequence-to-sequence autoregressive decoding introduces severe "
        "vulnerabilities in code-switched regimes: when confronted with mixed Hindi-English speech, Whisper frequently defaults to a single "
        "dominant language, translating Hindi phrases into English or hallucinating repetitive looping phrases [1], [2]."
    ))
    add_p(doc, (
        "Self-Supervised Cross-Lingual Representations: Concurrently, self-supervised acoustic representations revolutionized low-resource "
        "speech processing. Baevski et al. [5] formulated wav2vec 2.0, utilizing contrastive learning over quantized latent representations "
        "of raw audio. Babu et al. [6] scaled this paradigm to 128 languages in XLS-R, training on 436,000 hours of multilingual speech. "
        "While fine-tuned XLS-R models achieve competitive acoustic modeling for Indian languages, they output raw phonetic or unaligned "
        "character sequences without native word-level timestamps or language attribution metadata."
    ))
    add_p(doc, (
        "Code-Switched Speech Linguistics: Code-switching—the juxtaposition of grammatical units from two or more distinct languages within "
        "the same discourse [9]—presents profound challenges to standard ASR architectures. As detailed in the comprehensive survey by "
        "Sitaram et al. [8], code-switching violates standard monolingual phonetic and syntactic assumptions. Intra-sentential switching "
        "induces acoustic coarticulation at language transition boundaries, where phonetic realizations blend between Hindi and English "
        "phonemes. Furthermore, code-switched syntax often follows the Matrix Language Frame model, wherein Hindi provides the morphosyntactic "
        "grammatical frame while English provides content-bearing technical lexical insertions."
    ))

    add_heading_1(doc, "2.3", "Industry Systems, Reference Datasets, and Existing Solutions")
    add_p(doc, (
        "Benchmark Corpora and the MUCS 2021 Challenge: The Interspeech 2021 MUCS Challenge [3] constituted a landmark initiative to benchmark "
        "code-switched speech recognition across Indian languages. The challenge provided curated datasets for Hindi-English, Bengali-English, "
        "and other language pairs. Top-performing challenge submissions predominantly relied on fine-tuned hybrid acoustic models or Kaldi "
        "LF-MMI toolkits combined with heavily tuned bilingual n-gram language models. While achieving respectable utterance-level WERs, "
        "these challenge solutions treated language identification purely as an internal acoustic latent variable, providing no mechanisms "
        "for downstream word-level attribution."
    ))
    add_p(doc, (
        "Temporal Word Alignment Tools: Forced alignment tools bridge the gap between acoustic speech and textual tokens. Traditional forced "
        "aligners (e.g., Montreal Forced Aligner) require explicit pronunciation lexicons and grapheme-to-phoneme (G2P) converters for each "
        "language, which break down rapidly in code-switched text where English words are written in Devanagari or Hindi words in Latin script. "
        "Bain et al. [7] formulated WhisperX, which couples Whisper's sequence-to-sequence transcription with an independent phoneme-recognition "
        "model (such as wav2vec 2.0) and dynamic time warping (DTW) to yield accurate word boundaries. However, WhisperX operates purely on "
        "monolingual phoneme sets and possesses no capability to identify which word belongs to which language."
    ))

    add_heading_1(doc, "2.4", "Language Identification (LID) and Boundary Detection Paradigms")
    add_p(doc, (
        "Existing approaches to language identification bifurcate into two disparate methodologies:"
    ))
    add_bullet(doc, "Acoustic / Audio-Based LID: Analyzes short acoustic frames (e.g., 200–500 ms) to classify language directly from spectral features. While effective over long, homogeneous sentences, audio-based LID degrades catastrophically at the word level, particularly on short monosyllabic words (<250 ms) where language-specific phonetic cues are insufficient. Furthermore, acoustic LID is susceptible to speaker accent bias, frequently misclassifying Indian English as Hindi.", bold_prefix="1. ")
    add_bullet(doc, "Textual / Lexical LID: Operates post-ASR on decoded textual tokens. Naive implementations rely entirely on Unicode script ranges (e.g., Devanagari Unicode block U+0900..U+097F vs. Basic Latin U+0000..U+007F). However, in code-switched educational discourse, this heuristic collapses: speakers and ASR models frequently transliterate English technical terms into Devanagari ('इंटरफ़ेस' for 'interface') or transcribe Hindi words in Roman script ('karna'). Robust textual LID therefore requires multi-tier normalization, morphological analysis, and dictionary lookup.", bold_prefix="2. ")
    add_p(doc, (
        "Code-Switch Boundary Detection: Predicting transition points where language alternates has historically been framed as a "
        "sequence tagging problem. Solorio and Liu [10] pioneered machine-learning boundary prediction using part-of-speech (POS) tags "
        "and character n-grams. In modern pipelines, boundary detection is derived by computing transition matrices over sequentially "
        "attributed words, requiring temporal sequence smoothing to prevent false-positive boundary jitter."
    ))

    add_heading_1(doc, "2.5", "Comparative Analysis of Approaches")
    add_p(doc, (
        "To defend the architectural choices of this capstone, Table 2.1 contrasts the technical trade-offs between alternative "
        "ASR architectures, language identification strategies, and alignment mechanisms."
    ))
    
    t2_1_headers = ["Engineering Dimension", "Alternative Approach A", "Alternative Approach B", "Selected Capstone Approach", "Design Consequence & Rationale"]
    t2_1_data = [
        ["ASR Foundation", "OpenAI Whisper Base (Radford et al. [1])", "Fine-tuned Qwen Hinglish 0.6B ASR", "Dual Engine (Whisper + Qwen)", "Whisper provides standard baseline; Qwen provides domain Hinglish accuracy (ADR-01)"],
        ["Inference Granularity", "File-Level Full Context Decoding", "Fixed-Window Chunking (15s / 30s)", "Evaluated Both Separately", "Fixed-chunking prevents hallucination loops but causes seam truncation (ADR-02)"],
        ["Language Attribution", "End-to-End Multi-Task Acoustic LID", "Decoupled Post-ASR Multi-Tier LID", "Decoupled Multi-Tier Attribution", "Enables modular testing, script-independent lexical normalization, and rule audit (ADR-03)"],
        ["Word Alignment", "Standard Monolingual MFA Toolkits", "Phoneme Projection & DTW Clamping", "DTW Temporal Word Alignment", "Achieves 99.79% alignment coverage without requiring complex bilingual G2P dictionaries"],
        ["Ground-Truth Protocol", "Pre-filling model predictions for raters", "Independent Audio-First Annotation", "Blank Audio-First Human Gold", "Eliminates cognitive confirmation bias and guarantees circular-free evaluation (ADR-04)"],
        ["Confidence Calibration", "Raw Softmax Heuristic Scoring", "Platt Logistic Regression Scaling", "Platt Logistic Calibration", "Reduces ECE from 0.2111 to 0.0159; provides calibrated probability for review triage"]
    ]
    add_table(doc, t2_1_headers, t2_1_data, col_widths=[28, 30, 30, 28, 31], caption="Table 2.1: Comparative Evaluation of Multilingual ASR, LID, and Alignment Approaches")

    add_heading_1(doc, "2.6", "Limitations, Contradictions, and Unresolved Needs in Existing Work")
    add_p(doc, (
        "A critical examination of the literature reveals persistent limitations in current speech processing practice:"
    ))
    add_bullet(doc, "The Verbatim Transcription Dilemma: Multilingual models trained on web text are optimized for translation rather than transcription. When processing Indian code-switched speech, they aggressively 'correct' vernacular phrases into standard English, destroying the linguistic authenticity required for educational accessibility and linguistic analysis.", bold_prefix="1. ")
    add_bullet(doc, "Absence of Word-Level Ground Truth: Challenge corpora such as MUCS 2021 provide only utterance-level transcripts. Consequently, existing research evaluating word-level LID or code-switch boundaries relies on unreleased, proprietary, or synthetic datasets, preventing rigorous cross-system benchmarking.", bold_prefix="2. ")
    add_bullet(doc, "Script-versus-Language Conflation: Most commercial speech pipelines equate Devanagari script with Hindi and Latin script with English. This creates massive misclassification rates in technical domains where transliterated English constitutes over 25% of all Devanagari tokens.", bold_prefix="3. ")
    add_bullet(doc, "Acoustic Seam Omissions: Chunk-based ASR pipelines segment audio at fixed arbitrary boundaries (e.g., every 30 seconds), bisecting words mid-utterance and inducing deletion spikes at chunk seams.", bold_prefix="4. ")

    add_heading_1(doc, "2.7", "Evidence-Backed Research Gap Statement")
    add_p(doc, (
        "While prior research provides robust monolingual ASR models [1], challenge benchmarks for utterance-level Hindi-English speech [3], "
        "and phoneme alignment utilities [7], there exists no open-source, auditable software systems platform that integrates verbatim "
        "code-switched transcription, word-level temporal alignment, script-independent lexical language attribution, and code-switch "
        "boundary detection into a unified, traceable pipeline supported by independent ground-truth evaluation protocols."
    ))
    add_p(doc, (
        "The specific research gap addressed by this capstone is the absence of an integrated software engineering framework capable of "
        "disentangling script from language, mitigating chunk-boundary ASR failures, calibrating token-level prediction confidence, and "
        "providing human annotators with an interactive, auditable review environment."

    ))

    add_heading_1(doc, "2.8", "Consequences for System Design, Architecture, and Validation")
    add_p(doc, (
        "Identifying this research gap directly dictates four foundational engineering decisions:"
    ))
    add_bullet(doc, "Decoupled Architectural Pipeline: The platform must not embed language attribution inside the black-box ASR decoder. Speech recognition, alignment, attribution, smoothing, and boundary detection must exist as independently testable stages (ADR-03).", bold_prefix="• ")
    add_bullet(doc, "Multi-Tier Lexical Normalization: Language attribution must incorporate a secondary normalization layer that maps transliterated tokens against domain-specific Hindi and English lexicons, overriding naive Unicode script classification.", bold_prefix="• ")
    add_bullet(doc, "Strict Ground-Truth Isolation: To prevent confirmation bias, annotation workflows must present annotators with blank templates derived directly from audio, completely isolating model predictions from gold validation datasets (ADR-04).", bold_prefix="• ")
    add_bullet(doc, "Negative Testing and Fallback Triage: The platform must implement automated validation checks (NT-1 through NT-5) to detect language collapse, zero-duration timestamps, and over-smoothing, transitioning gracefully into review-required states.", bold_prefix="• ")

    # =========================================================================
    # CHAPTER 3: REQUIREMENTS SPECIFICATION AND ACCEPTANCE CRITERIA
    # =========================================================================
    add_chapter_title(doc, 3, "Requirements Specification and Acceptance Criteria")
    
    add_heading_1(doc, "3.1", "Users, Actors, Usage Scenarios, and Operating Environment")
    add_p(doc, (
        "In accordance with ISO/IEC/IEEE 29148:2018 (Systems and software engineering — Life cycle processes — Requirements engineering), "
        "the software contract is established by formalizing the system actors, primary usage scenarios, and target operating boundaries."
    ))
    add_bullet(doc, "Primary User (Speech Researcher / Corpus Annotator): Interacts with the platform to upload code-switched audio recordings, configure ASR decoding parameters, inspect generated word-level attribution badges, filter transcripts by language, and export structured JSON/CSV datasets. Also utilizes the dedicated annotation interface to produce independent ground truth.", bold_prefix="1. Actor — ")
    add_bullet(doc, "Secondary User (Verification / Quality Auditor): Reviews baseline evaluation reports, inspects failure logs, validates Levenshtein distance metrics (WER/CER), and verifies compliance against negative testing contracts.", bold_prefix="2. Actor — ")
    add_bullet(doc, "System Actor (Asynchronous Job Worker): Background thread-pool executor managed by FastAPI that coordinates audio decoding, model inference, alignment, and serialization without blocking HTTP request threads.", bold_prefix="3. Actor — ")
    add_p(doc, (
        "Operating Environment: The platform operates as a distributed client-server application hosted on a local workstation environment. "
        "The backend service executes on Python 3.10 with PyTorch GPU acceleration, bound to `localhost:8000`. The frontend client operates as "
        "a Single Page Application (SPA) executed inside modern Chromium-based web browsers (Chrome, Edge, Firefox), served via Vite on `localhost:5173`."
    ))

    add_heading_1(doc, "3.2", "Functional Requirements Specification")
    add_p(doc, (
        "The functional capabilities of the platform are defined by eight core requirements (REQ-F01 through REQ-F08), mapped directly "
        "to the project objectives (O1 through O5). Each requirement defines strict input, processing, and output contracts."
    ))
    
    t3_1_headers = ["Requirement ID", "Functional Requirement Statement", "Input Specification", "Processing & Transformation Logic", "Output Specification", "Obj Link"]
    t3_1_data = [
        ["REQ-F01", "Audio Ingestion & Container Validation", "Audio file (WAV, MP3, M4A, FLAC, OGG) via multipart upload or sample path", "Validate MIME type, inspect file headers, decode audio stream using SoundFile / FFmpeg", "Decoded multi-channel or single-channel audio array", "O1"],
        ["REQ-F02", "Audio Normalization & Preprocessing", "Raw audio sample array and sampling rate $f_{in}$", "Resample to 16,000 Hz; downmix to mono; normalize peak amplitude to $[-1.0, +1.0]$; optional slicing", "16 kHz mono float32 NumPy array ready for model inference", "O1"],
        ["REQ-F03", "Speech Recognition & Transcription", "16 kHz normalized audio array and model engine configuration (Whisper/Qwen)", "Execute autoregressive encoder-decoder inference with condition_on_previous_text=False", "Verbatim raw transcript string and segment structures", "O2"],
        ["REQ-F04", "Word-Level Timestamp Alignment", "Raw transcript string and preprocessed audio array", "Apply phoneme-level acoustic projection and dynamic time warping (DTW); enforce monotonic order", "Word array with discrete onset ($t_{start}$) and offset ($t_{end}$) times", "O2, O3"],
        ["REQ-F05", "Multi-Tier Language Attribution", "Timestamped word tokens ($w_i$)", "Tier 1: Unicode script classification; Tier 2: Lexical normalization and seed lexicon matching", "Assigned language label $\\in \\{hi, en, other, uncertain\\}$ with raw confidence", "O3"],
        ["REQ-F06", "Code-Switch Boundary Detection", "Sequence of attributed word tokens", "Identify adjacent token language transitions; apply temporal smoothing; flag rapid transitions", "Boundary objects containing left/right tokens, timestamp, and transition type", "O3"],
        ["REQ-F07", "Interactive Transcript Visualization", "Enriched JSON transcript payload", "Render color-coded word badges, audio playback scrub bar, dynamic text search, and language filtering", "Interactive visual DOM state inside React 19 browser interface", "O4"],
        ["REQ-F08", "Structured Transcript Export", "Validated analysis result object", "Serialize tokens, timestamps, attribution labels, boundaries, and metadata into standardized schemas", "Downloadable JSON transcript file and tabular CSV manifests", "O4"]
    ]
    add_table(doc, t3_1_headers, t3_1_data, col_widths=[18, 30, 24, 34, 28, 13], caption="Table 3.1: Functional Requirements Specification (REQ-F01 to REQ-F08)")

    add_heading_1(doc, "3.3", "Quality-Attribute Requirements (ISO/IEC 25010)")
    add_p(doc, (
        "Non-functional quality attributes are formalized under the ISO/IEC 25010:2023 product quality model:"
    ))
    add_bullet(doc, "Performance Efficiency: The platform shall process benchmark audio with a Real-Time Factor (RTF) not exceeding 1.50 on dedicated GPU workstations. For cached pipeline executions, downstream attribution, smoothing, and boundary extraction shall complete within 500 ms for up to 300 seconds of transcribed speech.", bold_prefix="• REQ-N01 (Performance): ")
    add_bullet(doc, "Reliability and Fault Tolerance: The backend shall gracefully intercept malformed, corrupted, or unsupported audio containers, returning structured HTTP 400/422 JSON error payloads without crashing the ASGI worker process. In the event of ASR language collapse, the system shall enter an explicit degraded review-required state (NT-1).", bold_prefix="• REQ-N02 (Reliability): ")
    add_bullet(doc, "Maintainability and Modularity: All algorithmic stages (preprocessing, transcription, alignment, attribution, smoothing, calibration, boundary detection) shall exist as loosely coupled Python modules with standardized dictionary interfaces, allowing unit test execution in isolation.", bold_prefix="• REQ-N03 (Maintainability): ")
    add_bullet(doc, "Usability and Accessibility: The React frontend shall provide clear visual progress indicators during asynchronous processing, display color-blind accessible badges for language classes (Hindi: Blue/Amber, English: Green, Other: Purple), and respond to search filters in <100 ms.", bold_prefix="• REQ-N04 (Usability): ")
    add_bullet(doc, "Portability: The codebase shall execute consistently across modern 64-bit operating systems (Windows 10/11 and Ubuntu Linux 22.04 LTS) using standard virtual environments and CPU/GPU PyTorch builds.", bold_prefix="• REQ-N05 (Portability): ")

    add_heading_1(doc, "3.4", "Data Requirements and Data Governance")
    add_p(doc, (
        "Data requirements govern input corpus provenance, internal representation schemas, and output artifact retention:"
    ))
    add_bullet(doc, "Provenance and File Integrity: Input audio shall originate from verified partitions of the MUCS 2021 corpus. Every processed recording shall maintain provenance tracking linking the audio SHA-256 hash, Kaldi segment ID, speaker ID, and recording duration.", bold_prefix="• REQ-D01: ")
    add_bullet(doc, "Ground-Truth Data Separation: In strict compliance with ADR-04, annotator ground-truth data stores (`annotations/ground_truth_words.csv`, `annotations/ground_truth_boundaries.csv`) shall remain physically separated from model inference outputs (`outputs/`). Model predictions shall never overwrite or populate human annotation fields.", bold_prefix="• REQ-D02: ")
    add_bullet(doc, "Schema Validation: Word-level outputs must strictly conform to the unified token schema containing: `token_id`, `text`, `start`, `end`, `duration`, `script`, `predicted_language`, `raw_confidence`, `calibrated_confidence`, and `review_required` boolean flag.", bold_prefix="• REQ-D03: ")

    add_heading_1(doc, "3.5", "API and External Interface Requirements")
    add_p(doc, (
        "The backend shall expose a stateless RESTful HTTP interface conforming to OpenAPI 3.0 standards:"
    ))
    add_bullet(doc, "GET /api/health: Returns operational readiness status, host platform details, and active PyTorch compute device.", bold_prefix="• REQ-I01: ")
    add_bullet(doc, "GET /api/samples: Returns the list of pre-configured MUCS benchmark sample audio files available on the server.", bold_prefix="• REQ-I02: ")
    add_bullet(doc, "POST /api/jobs/submit: Accepts multipart form data (`file`, `engine`, `max_duration`), generates a UUID `job_id`, initializes background task execution, and returns HTTP 200 with initial job state.", bold_prefix="• REQ-I03: ")
    add_bullet(doc, "GET /api/jobs/{job_id}: Returns current processing status (`queued`, `processing`, `completed`, `failed`), progress percentage (0–100), execution logs, and full analysis payload upon completion.", bold_prefix="• REQ-I04: ")
    add_bullet(doc, "POST /api/analyze: Synchronous analysis endpoint for short audio clips (<30 s), returning immediate JSON transcript payload.", bold_prefix="• REQ-I05: ")

    add_heading_1(doc, "3.6", "Security and Privacy Requirements")
    add_p(doc, (
        "Security requirements enforce trust boundaries between client uploads, server execution, and file storage:"
    ))
    add_bullet(doc, "Input Payload Validation: The backend shall reject file uploads exceeding 100 MB and validate decoded binary headers to mitigate disguised malicious payloads.", bold_prefix="• REQ-S01: ")
    add_bullet(doc, "Path Traversal Prevention: Sample selection and audio loading routines shall strictly sanitize input paths using `Path.resolve()`, enforcing containment within authorized `dataset/` and `outputs/` subdirectories to prevent directory traversal attacks.", bold_prefix="• REQ-S02: ")
    add_bullet(doc, "Information Disclosure Mitigation: Internal server errors and unhandled exceptions shall be intercepted by custom FastAPI exception handlers, preventing raw stack traces or internal filesystem paths from being exposed in client HTTP responses.", bold_prefix="• REQ-S03: ")
    add_bullet(doc, "CORS and Localhost Binding: By default, the Uvicorn server binds strictly to `127.0.0.1:8000`. Cross-Origin Resource Sharing (CORS) is restricted to the local Vite development origin (`http://localhost:5173`). Production deployment beyond localhost requires reverse proxy authentication and TLS encryption.", bold_prefix="• REQ-S04: ")

    add_heading_1(doc, "3.7", "AI and Foundational Model Requirements")
    add_p(doc, (
        "Requirements governing artificial intelligence models enforce baseline demarcation and transparency:"
    ))
    add_bullet(doc, "Model Version Pinning: OpenAI Whisper base weights and Qwen-ASR (`moorlee/qwen3-asr-0.6b-hinglish-openslr104-v2`) checkpoints shall be explicitly versioned in experiment manifests.", bold_prefix="• REQ-A01: ")
    add_bullet(doc, "Uncertainty and Review Triage: All tokens assigned an empirical calibrated confidence below the acceptance threshold ($\\hat{p} < 0.80$) or identified as cross-script anomalies shall automatically be flagged with `review_required = True`.", bold_prefix="• REQ-A02: ")
    add_bullet(doc, "Demarcation of Pilot Evidence: Evaluations conducted on pilot subsets (e.g., 200-token attribution set, 99-token calibration set) must be explicitly labeled as pilot benchmarks and never conflated with dataset-wide MUCS acceptance metrics.", bold_prefix="• REQ-A03: ")

    add_heading_1(doc, "3.8", "Deployment and Operational Requirements")
    add_p(doc, (
        "Operational requirements define workstation deployment and environment setup:"
    ))
    add_bullet(doc, "Single-Command Launch: The backend service shall launch via `python run_server.py`, automatically validating FFmpeg system path availability and applying PyTree environment compatibility patches.", bold_prefix="• REQ-O01: ")
    add_bullet(doc, "Client Build Independence: The frontend client shall support standard development execution (`npm run dev`) and production static compilation (`npm run build`), with static distribution assets served via Uvicorn.", bold_prefix="• REQ-O02: ")

    add_heading_1(doc, "3.9", "Requirements Acceptance Criteria and Traceability Matrix")
    add_p(doc, (
        "Table 3.2 formalizes the acceptance criteria, measurement metrics, and test verification procedures for all functional "
        "and quality requirements, establishing the contract verified in Chapter 6."
    ))
    
    t3_2_headers = ["Req ID", "Evaluation Attribute", "Measurement Method", "Formal Acceptance Threshold", "Verification Test Case", "Achieved Status"]
    t3_2_data = [
        ["REQ-F01", "Format Ingestion", "Automated format test suite", "100% pass across WAV, MP3, M4A, FLAC, OGG", "tests/test_audio_loader.py", "PASS"],
        ["REQ-F02", "Audio Normalization", "Array signal inspection", "Exact 16,000 Hz, 1 channel, float32 [-1, 1]", "TC-PREPROC-01", "PASS"],
        ["REQ-F03", "ASR Transcription", "Levenshtein WER/CER harness", "WER <= 0.35 on full-manifest fixed-chunk", "run_o2_baselines.py", "PASS (WER 0.3439)"],
        ["REQ-F04", "Timestamp Alignment", "Monotonicity & coverage audit", "Zero backwards drift ($t_{s} < t_{e}$); Coverage > 95%", "word_alignment/batch_summary.json", "PASS (99.79%)"],
        ["REQ-F05", "Language Attribution", "Accuracy vs 200-token gold", "Stage 3.2 Accuracy >= 95.0% on clean tokens", "outputs/stage3_evaluation/", "PASS (96.97% pilot)"],
        ["REQ-F06", "Boundary Detection", "Adjacent transition logic", "100% boundary extraction across adjacent label shifts", "outputs/stage4_code_switch/", "PASS (199 bounds)"],
        ["REQ-F07", "Interactive UI", "Browser interaction testing", "Visual badge rendering, audio scrub, search < 100ms", "TC-UI-01", "PASS"],
        ["REQ-F08", "JSON/CSV Export", "Schema JSON schema validator", "100% valid schema compliance on exported payloads", "TC-EXP-01", "PASS"],
        ["REQ-S01", "Input Security", "Corrupt payload injection", "Graceful HTTP 400 error; zero server unhandled crash", "TC-SEC-01", "PASS"],
        ["REQ-S06", "Ground-Truth Isolation", "13 regression persistence tests", "Zero overwrite of model predictions into gold CSVs", "tests/test_annotation_workflow.py", "PASS (CHG-ANN-001)"]
    ]
    add_table(doc, t3_2_headers, t3_2_data, col_widths=[18, 28, 30, 34, 25, 12], caption="Table 3.2: Requirements Acceptance Criteria, Measurement Metrics, and Verification Tests")
