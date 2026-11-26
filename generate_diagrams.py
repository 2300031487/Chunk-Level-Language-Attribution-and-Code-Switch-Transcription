import matplotlib.pyplot as plt
import matplotlib.patches as patches
import os

os.makedirs('output_report/figures', exist_ok=True)
plt.rcParams['font.sans-serif'] = 'Arial'
plt.rcParams['font.family'] = 'sans-serif'

# ==========================================
# FIG 4.2: END-TO-END PROCESSING PIPELINE
# ==========================================
fig, ax = plt.subplots(figsize=(12, 6.5), dpi=300)
ax.set_xlim(0, 120)
ax.set_ylim(0, 100)
ax.axis('off')

ax.text(60, 95, 'Figure 4.2: End-to-End Multilingual Processing Pipeline Architecture', fontsize=13, fontweight='bold', ha='center', va='center')

stages = [
    ('Stage 1:\nAudio Ingestion &\nPreprocessing', '16 kHz Mono Float32\nPeak Normalization\nTemporal Chunking\n[audio_loader.py]', '#E1F5FE', '#0288D1', 12, 55),
    ('Stage 2:\nAutomatic Speech\nRecognition (ASR)', 'Whisper Base Engine\nQwen Hinglish 0.6B\nConditioning Control\n[transcriber.py]', '#E8F5E9', '#388E3C', 36, 55),
    ('Stage 3:\nWord-Level\nTimestamp Alignment', 'Phoneme/DTW Alignment\nMonotonic Clamping\n10,679/10,702 (99.79%)\n[word_alignment.py]', '#FFF9C4', '#FBC02D', 60, 55),
    ('Stage 4:\nMulti-Tier Language\nAttribution', 'Script Detection\nLexical Normalization\nCross-Script Resolution\n[language_attribution_v2.py]', '#FFF3E0', '#F57C00', 84, 55),
    ('Stage 5:\nTemporal Smoothing\n& Calibration', 'Window Smoothing\nPlatt Calibration (ECE)\nReview Triage Flagging\n[confidence_calibration.py]', '#F3E5F5', '#7B1FA2', 108, 55),
]

for title, desc, fc, ec, x, y in stages:
    box = patches.FancyBboxPatch((x-10, y-18), 20, 36, boxstyle='round,pad=1', facecolor=fc, edgecolor=ec, linewidth=1.8)
    ax.add_patch(box)
    ax.text(x, y+10, title, fontsize=9, fontweight='bold', ha='center', va='center', color='#1A237E')
    ax.text(x, y-4, desc, fontsize=7.5, ha='center', va='center', color='#263238')

for i in range(4):
    ax.annotate('', xy=(stages[i+1][4]-10, 55), xytext=(stages[i][4]+10, 55), arrowprops=dict(arrowstyle='->', lw=1.8, color='#37474F'))

stages_lower = [
    ('Stage 6:\nCode-Switch Boundary Detection', 'Adjacent Token Transition Matrix (hi->en, en->hi)\nTransition Timestamping & Boundary Duration\n[code_switch_detection.py]', '#E0F2F1', '#00897B', 36, 18),
    ('Stage 7:\nInteractive Delivery & Verification', 'FastAPI REST Endpoints (/api/jobs/*, /api/analyze)\nReact/Vite Visual Badge Interface & JSON Export\n[api.py, App.jsx, annotation_app.py]', '#EDE7F6', '#5E35B1', 84, 18)
]

for title, desc, fc, ec, x, y in stages_lower:
    box = patches.FancyBboxPatch((x-22, y-14), 44, 28, boxstyle='round,pad=1', facecolor=fc, edgecolor=ec, linewidth=1.8)
    ax.add_patch(box)
    ax.text(x, y+7, title, fontsize=9.5, fontweight='bold', ha='center', va='center', color='#1A237E')
    ax.text(x, y-4, desc, fontsize=8, ha='center', va='center', color='#263238')

ax.annotate('', xy=(59, 18), xytext=(108, 36), arrowprops=dict(arrowstyle='->', lw=1.8, color='#37474F', connectionstyle='arc3,rad=-0.2'))
ax.annotate('', xy=(62, 18), xytext=(58, 18), arrowprops=dict(arrowstyle='->', lw=1.8, color='#37474F'))

plt.tight_layout()
plt.savefig('output_report/figures/fig4_2_pipeline.png', dpi=300, bbox_inches='tight')
plt.close()

# ==========================================
# FIG 4.3: COMPONENT & SERVICE ARCHITECTURE
# ==========================================
fig, ax = plt.subplots(figsize=(11, 7), dpi=300)
ax.set_xlim(0, 110)
ax.set_ylim(0, 100)
ax.axis('off')
ax.text(55, 96, 'Figure 4.3: Container and Component Service Architecture', fontsize=13, fontweight='bold', ha='center', va='center')

box_fe = patches.FancyBboxPatch((5, 52), 45, 38, boxstyle='round,pad=1.2', facecolor='#E3F2FD', edgecolor='#1976D2', linewidth=2)
ax.add_patch(box_fe)
ax.text(27.5, 86, 'Frontend Client Tier (React 19 / Vite 8)', fontsize=11, fontweight='bold', ha='center', va='center', color='#0D47A1')
fe_comps = [
    '• Audio Upload & Sample Selector Component',
    '• Playback & Timeline Scrubber',
    '• Word Attribution Badge Renderer',
    '• Search & Language Filter Engine',
    '• Async Job Status Polling (GET /api/jobs/{id})',
    '• JSON & CSV Formatted Transcript Exporter'
]
ax.text(27.5, 68, '\n'.join(fe_comps), fontsize=8.5, ha='center', va='center', color='#1A237E')

box_be = patches.FancyBboxPatch((55, 10), 50, 80, boxstyle='round,pad=1.2', facecolor='#FFF8E1', edgecolor='#FFA000', linewidth=2)
ax.add_patch(box_be)
ax.text(80, 86, 'Backend Service Tier (FastAPI / Uvicorn)', fontsize=11, fontweight='bold', ha='center', va='center', color='#E65100')

be_subs = [
    ('API Routing & Job Orchestration', 'Endpoints: /api/jobs, /api/analyze, /api/samples\nIn-memory job tracking & thread-pool execution', '#FFE082', 74),
    ('Speech Recognition Service', 'Whisper Base Wrapper / Qwen Live Transcriber\nAudio decoding via SoundFile & FFmpeg stream', '#FFD54F', 58),
    ('Alignment & Phoneme Engine', 'WhisperX/DTW token temporal projection\nMonotonic interval clamping & gap extraction', '#FFCA28', 42),
    ('Language Attribution & Fusion Engine', 'Lexical normalizer, Devanagari/Latin script analyzer,\nsequence smoother & Platt calibration evaluator', '#FFB300', 26),
]
for title, desc, col, y in be_subs:
    sub_box = patches.FancyBboxPatch((58, y-6), 44, 12, boxstyle='round,pad=0.8', facecolor=col, edgecolor='#FF8F00', linewidth=1.2)
    ax.add_patch(sub_box)
    ax.text(80, y+2, title, fontsize=8.5, fontweight='bold', ha='center', va='center', color='#3E2723')
    ax.text(80, y-3, desc, fontsize=7.2, ha='center', va='center', color='#4E342E')

box_st = patches.FancyBboxPatch((5, 10), 45, 38, boxstyle='round,pad=1.2', facecolor='#F1F8E9', edgecolor='#689F38', linewidth=2)
ax.add_patch(box_st)
ax.text(27.5, 44, 'Storage & Ground-Truth Tier', fontsize=11, fontweight='bold', ha='center', va='center', color='#33691E')
st_comps = [
    '• MUCS 2021 Corpus (30 WAVs, 3,136 utts)',
    '• Annotation App (annotation_app.py)',
    '• Ground Truth CSVs (words, boundaries)',
    '• Rater Workspaces (rater_A, rater_B)',
    '• Baseline Output Artifacts & JSON Traces'
]
ax.text(27.5, 27, '\n'.join(st_comps), fontsize=8.5, ha='center', va='center', color='#1B5E20')

ax.annotate('', xy=(54, 72), xytext=(51, 72), arrowprops=dict(arrowstyle='<->', lw=2, color='#1565C0'))
ax.text(52.5, 75, 'HTTP / REST\nJSON Payloads', fontsize=7.5, ha='center', color='#0D47A1')

ax.annotate('', xy=(54, 30), xytext=(51, 30), arrowprops=dict(arrowstyle='<->', lw=2, color='#2E7D32'))
ax.text(52.5, 33, 'Filesystem I/O\nManifest Access', fontsize=7.5, ha='center', color='#1B5E20')

plt.tight_layout()
plt.savefig('output_report/figures/fig4_3_components.png', dpi=300, bbox_inches='tight')
plt.close()

# ==========================================
# FIG 4.4: EXECUTION SEQUENCE DIAGRAM
# ==========================================
fig, ax = plt.subplots(figsize=(11, 7.5), dpi=300)
ax.set_xlim(0, 100)
ax.set_ylim(0, 100)
ax.axis('off')
ax.text(50, 96, 'Figure 4.4: Asynchronous Job Lifecycle and Processing Sequence Diagram', fontsize=12.5, fontweight='bold', ha='center', va='center')

lifelines = [
    ('Client (Browser/UI)', 15),
    ('FastAPI Router', 38),
    ('Job Worker', 62),
    ('Inference Pipeline', 85)
]

for label, x in lifelines:
    ax.text(x, 89, label, fontsize=9.5, fontweight='bold', ha='center', va='center', bbox=dict(boxstyle='round,pad=0.5', facecolor='#E0E0E0', edgecolor='#757575'))
    ax.plot([x, x], [84, 8], color='#9E9E9E', linestyle='--', lw=1.2)

steps = [
    (15, 38, 80, '1: POST /api/jobs/submit (audio, config)', '->', '#1565C0'),
    (38, 38, 75, '2: Generate UUID job_id, set status=queued', 'self', '#E65100'),
    (38, 15, 70, '3: Return 200 OK (job_id, queued status)', '-->', '#1565C0'),
    (38, 62, 65, '4: Enqueue task in BackgroundWorker', '->', '#2E7D32'),
    (15, 38, 60, '5: GET /api/jobs/{job_id} (polling progress)', '->', '#1565C0'),
    (62, 85, 55, '6: Execute Pipeline(audio_path, engine)', '->', '#7B1FA2'),
    (85, 85, 48, '7: ASR -> Alignment -> Attribution -> Smoothing -> Boundaries', 'self', '#7B1FA2'),
    (85, 62, 40, '8: Return pipeline_result dictionary', '-->', '#7B1FA2'),
    (62, 62, 34, '9: Update job store: status=completed, progress=100', 'self', '#2E7D32'),
    (15, 38, 26, '10: GET /api/jobs/{job_id} (poll completed)', '->', '#1565C0'),
    (38, 15, 20, '11: Return 200 OK with analysis payload', '-->', '#1565C0'),
    (15, 15, 13, '12: Render interactive transcript, badges & export options', 'self', '#0D47A1')
]

for x1, x2, y, text, style, col in steps:
    if style == 'self':
        ax.plot([x1, x1+6, x1+6, x1], [y+1.5, y+1.5, y-1.5, y-1.5], color=col, lw=1.5)
        ax.annotate('', xy=(x1, y-1.5), xytext=(x1+2, y-1.5), arrowprops=dict(arrowstyle='->', lw=1.5, color=col))
        ax.text(x1+7, y, text, fontsize=7.8, va='center', color=col)
    else:
        ls = '--' if '-->' in style else '-'
        ax.plot([x1, x2], [y, y], color=col, lw=1.5, linestyle=ls)
        ax.annotate('', xy=(x2, y), xytext=(x1, y), arrowprops=dict(arrowstyle='->', lw=1.5, color=col, linestyle=ls))
        mid_x = (x1 + x2) / 2
        ax.text(mid_x, y+2, text, fontsize=7.8, ha='center', va='bottom', color=col)

plt.tight_layout()
plt.savefig('output_report/figures/fig4_4_sequence.png', dpi=300, bbox_inches='tight')
plt.close()

# ==========================================
# FIG 4.5: DATA FLOW DIAGRAM (DFD LEVEL 1)
# ==========================================
fig, ax = plt.subplots(figsize=(11, 6.5), dpi=300)
ax.set_xlim(0, 110)
ax.set_ylim(0, 100)
ax.axis('off')
ax.text(55, 96, 'Figure 4.5: Data Flow Diagram (DFD Level 1) for Audio & Annotation Streams', fontsize=12.5, fontweight='bold', ha='center', va='center')

entities = [
    ('External User\n(Annotator/Auditor)', 10, 75, '#FFF3E0', '#E65100'),
    ('MUCS Corpus\n(WAV & Kaldi Files)', 10, 25, '#F3E5F5', '#6A1B9A'),
    ('Gold Store\n(CSVs & Manifests)', 100, 25, '#E8F5E9', '#2E7D32'),
    ('JSON Output Store\n(Outputs / Predictions)', 100, 75, '#EDE7F6', '#4527A0')
]
for text, x, y, fc, ec in entities:
    b = patches.FancyBboxPatch((x-9, y-10), 18, 20, boxstyle='round,pad=0.8', facecolor=fc, edgecolor=ec, linewidth=1.8)
    ax.add_patch(b)
    ax.text(x, y, text, fontsize=8, fontweight='bold', ha='center', va='center')

processes = [
    ('P1.0\nAudio Ingestion &\nPreprocessing', 38, 75),
    ('P2.0\nASR & Timestamp\nAlignment', 68, 75),
    ('P3.0\nLanguage Attribution\n& Smoothing', 68, 25),
    ('P4.0\nBoundary Extraction\n& Review Triage', 38, 25)
]
for text, x, y in processes:
    circ = patches.Circle((x, y), 11, facecolor='#E1F5FE', edgecolor='#0288D1', linewidth=1.8)
    ax.add_patch(circ)
    ax.text(x, y, text, fontsize=7.8, fontweight='bold', ha='center', va='center', color='#01579B')

arrow_dfd = dict(arrowstyle='->', lw=1.5, color='#37474F')
ax.annotate('', xy=(27, 75), xytext=(19, 75), arrowprops=arrow_dfd)
ax.text(23, 78, 'Raw Audio', fontsize=7, ha='center')

ax.annotate('', xy=(57, 75), xytext=(49, 75), arrowprops=arrow_dfd)
ax.text(53, 78, '16kHz Audio', fontsize=7, ha='center')

ax.annotate('', xy=(68, 36), xytext=(68, 64), arrowprops=arrow_dfd)
ax.text(74, 50, 'Timestamped\nWord Tokens', fontsize=7, ha='left')

ax.annotate('', xy=(49, 25), xytext=(57, 25), arrowprops=arrow_dfd)
ax.text(53, 28, 'Attributed Tokens', fontsize=7, ha='center')

ax.annotate('', xy=(91, 75), xytext=(79, 75), arrowprops=arrow_dfd)
ax.text(85, 78, 'Enriched JSON', fontsize=7, ha='center')

ax.annotate('', xy=(91, 25), xytext=(79, 25), arrowprops=arrow_dfd)
ax.text(85, 28, 'Evaluated Gold', fontsize=7, ha='center')

ax.annotate('', xy=(27, 25), xytext=(19, 25), arrowprops=arrow_dfd)
ax.text(23, 28, 'Benchmark Audio', fontsize=7, ha='center')

plt.tight_layout()
plt.savefig('output_report/figures/fig4_5_dfd.png', dpi=300, bbox_inches='tight')
plt.close()

# ==========================================
# FIG 4.6: DATASET & ANNOTATION SCHEMA
# ==========================================
fig, ax = plt.subplots(figsize=(11, 7), dpi=300)
ax.set_xlim(0, 110)
ax.set_ylim(0, 100)
ax.axis('off')
ax.text(55, 96, 'Figure 4.6: Relational and Document Schema for Manifests, Words, and Boundaries', fontsize=12.5, fontweight='bold', ha='center', va='center')

schemas = [
    ('RecordingManifestEntity', 18, 70, 28, 38, [
        'PK recording_id: string',
        '   source_path: string',
        '   audio_duration: float',
        '   sample_rate: int (16000)',
        '   channels: int (1)',
        '   utterance_count: int',
        '   speaker_id: string',
        '   split: string (test/dev)'
    ], '#E3F2FD', '#1565C0'),

    ('UtteranceSegmentEntity', 55, 70, 28, 38, [
        'PK utterance_id: string',
        'FK recording_id: string',
        '   start_sec: float',
        '   end_sec: float',
        '   duration: float',
        '   raw_transcript: string',
        '   speaker_id: string',
        '   status: string'
    ], '#E8F5E9', '#2E7D32'),

    ('WordTokenSchema (JSON/CSV)', 55, 22, 34, 40, [
        'PK token_id: string',
        'FK utterance_id: string',
        '   word_text: string',
        '   clean_text: string',
        '   start: float, end: float',
        '   script: string (Deva/Latn)',
        '   pred_lang: string (hi/en)',
        '   raw_confidence: float',
        '   calibrated_prob: float',
        '   review_required: bool',
        '   gold_lang: string [rater]'
    ], '#FFF8E1', '#FFA000'),

    ('CodeSwitchBoundarySchema', 18, 22, 28, 38, [
        'PK boundary_id: string',
        'FK left_token_id: string',
        'FK right_token_id: string',
        '   transition_type: hi->en | en->hi',
        '   boundary_time: float',
        '   confidence: float',
        '   smoothed: bool',
        '   status: validated/predicted'
    ], '#FCE4EC', '#C2185B')
]

for title, x, y, w, h, fields, fc, ec in schemas:
    b = patches.FancyBboxPatch((x-w/2, y-h/2), w, h, boxstyle='round,pad=0.8', facecolor=fc, edgecolor=ec, linewidth=1.5)
    ax.add_patch(b)
    ax.text(x, y+h/2-4, title, fontsize=9, fontweight='bold', ha='center', va='center', color=ec)
    ax.plot([x-w/2+1, x+w/2-1], [y+h/2-8, y+h/2-8], color=ec, lw=1)
    ax.text(x-w/2+2, y-1, '\n'.join(fields), fontsize=7.2, va='center', fontfamily='monospace', color='#263238')

ax.annotate('', xy=(41, 70), xytext=(32, 70), arrowprops=dict(arrowstyle='<->', lw=1.5, color='#37474F'))
ax.text(36.5, 73, '1 : N', fontsize=8, ha='center', fontweight='bold')

ax.annotate('', xy=(55, 42), xytext=(55, 51), arrowprops=dict(arrowstyle='<->', lw=1.5, color='#37474F'))
ax.text(58, 46.5, '1 : N', fontsize=8, ha='left', fontweight='bold')

ax.annotate('', xy=(32, 22), xytext=(38, 22), arrowprops=dict(arrowstyle='<->', lw=1.5, color='#37474F'))
ax.text(35, 25, '2 : 1', fontsize=8, ha='center', fontweight='bold')

plt.tight_layout()
plt.savefig('output_report/figures/fig4_6_schema.png', dpi=300, bbox_inches='tight')
plt.close()

# ==========================================
# FIG 4.7: DEPLOYMENT TOPOLOGY
# ==========================================
fig, ax = plt.subplots(figsize=(11, 6.5), dpi=300)
ax.set_xlim(0, 110)
ax.set_ylim(0, 100)
ax.axis('off')
ax.text(55, 96, 'Figure 4.7: Physical and Logical Deployment Topology with Trust Boundaries', fontsize=12.5, fontweight='bold', ha='center', va='center')

ws = patches.FancyBboxPatch((5, 10), 100, 80, boxstyle='round,pad=1.5', facecolor='#FAFAFA', edgecolor='#424242', linewidth=2, linestyle='--')
ax.add_patch(ws)
ax.text(10, 86, 'Local Workstation Host Boundary (Windows / Ubuntu x86_64)', fontsize=10.5, fontweight='bold', color='#212121')

cn = patches.FancyBboxPatch((10, 20), 25, 60, boxstyle='round,pad=1', facecolor='#E3F2FD', edgecolor='#1976D2', linewidth=1.8)
ax.add_patch(cn)
ax.text(22.5, 74, 'Client Tier\n(Browser / React 19)', fontsize=9.5, fontweight='bold', ha='center', color='#0D47A1')
ax.text(22.5, 50, '• Port: localhost:5173\n• Vite Dev Server\n• SPA State Machine\n• Audio HTML5 Player\n• Token Color Badge UI\n• JSON Export Engine', fontsize=8, ha='center', color='#1A237E')

bn = patches.FancyBboxPatch((42, 20), 32, 60, boxstyle='round,pad=1', facecolor='#FFF8E1', edgecolor='#FFA000', linewidth=1.8)
ax.add_patch(bn)
ax.text(58, 74, 'Application Tier\n(FastAPI / Python 3.10)', fontsize=9.5, fontweight='bold', ha='center', color='#E65100')
ax.text(58, 50, '• Port: localhost:8000\n• Uvicorn ASGI Server\n• Memory Job Queue\n• PyTorch Execution\n• Whisper Base / Qwen\n• Alignment & Fusion\n• Trust Boundary Gateway', fontsize=8, ha='center', color='#E65100')

sn = patches.FancyBboxPatch((80, 20), 22, 60, boxstyle='round,pad=1', facecolor='#E8F5E9', edgecolor='#388E3C', linewidth=1.8)
ax.add_patch(sn)
ax.text(91, 74, 'Storage Tier\n(Local Disk / Files)', fontsize=9.5, fontweight='bold', ha='center', color='#1B5E20')
ax.text(91, 50, '• dataset/ (WAVs)\n• annotations/ (CSVs)\n• outputs/ (JSONs)\n• model cache (.cache/)\n• logs & traces\n• Strict Permissions', fontsize=8, ha='center', color='#1B5E20')

ax.annotate('', xy=(42, 50), xytext=(35, 50), arrowprops=dict(arrowstyle='<->', lw=2, color='#1565C0'))
ax.text(38.5, 53, 'REST\nCORS', fontsize=7.5, ha='center', color='#0D47A1')

ax.annotate('', xy=(80, 50), xytext=(74, 50), arrowprops=dict(arrowstyle='<->', lw=2, color='#2E7D32'))
ax.text(77, 53, 'POSIX\nI/O', fontsize=7.5, ha='center', color='#1B5E20')

plt.tight_layout()
plt.savefig('output_report/figures/fig4_7_deployment.png', dpi=300, bbox_inches='tight')
plt.close()

# ==========================================
# FIG 8: PROJECT AT A GLANCE
# ==========================================
fig, ax = plt.subplots(figsize=(11, 7), dpi=300)
ax.set_xlim(0, 110)
ax.set_ylim(0, 100)
ax.axis('off')
ax.text(55, 96, 'Project at a Glance: High-Level Architecture & Empirical Evidence', fontsize=13, fontweight='bold', ha='center', va='center')

boxes = [
    ('1. Input & Provenance', 'MUCS 2021 Hindi-English Corpus\n30 WAV Audio Files (18,682.62 s)\n3,136 Utterances (30 Speakers)\nKaldi Segments & Transcripts', 18, 68, '#E3F2FD', '#1565C0'),
    ('2. Core Engines', 'Whisper Base (Multilingual Baseline)\nQwen Hinglish 0.6B OpenSLR104-v2\nWord Alignment (10,679 Words Aligned)\nLexical & Script Multi-Tier Attribution', 55, 68, '#E8F5E9', '#2E7D32'),
    ('3. Integration & Delivery', 'FastAPI Asynchronous Engine\nReact 19 / Vite 8 Interactive UI\nToken Status & Review Filtering\nUnified Pipeline (0.142s Cached Flow)', 91, 68, '#FFF8E1', '#FFA000'),
    ('4. Empirical Findings', 'Fixed-Chunk Qwen: WER 0.3439 / CER 0.3248\nExcerpt Adjusted: WER 20.39% / CER 16.83%\nAlignment Coverage: 99.79% (10,679/10,702)\nPlatt Calibrated ECE: 0.0159 (Pilot 99 tok)', 36, 25, '#EDE7F6', '#512DA8'),
    ('5. Open Validation & Gaps', 'Two-Rater Gold Annotation Pending\nIndependent Boundary Evaluation Pending\nReviewer Time Study Unmeasured\nProduction Deployment Pending', 82, 25, '#FFEBEE', '#C62828')
]

for title, content, x, y, fc, ec in boxes:
    w = 34 if x in [36, 82] else 30
    b = patches.FancyBboxPatch((x-w/2, y-18), w, 36, boxstyle='round,pad=1', facecolor=fc, edgecolor=ec, linewidth=1.8)
    ax.add_patch(b)
    ax.text(x, y+11, title, fontsize=9.5, fontweight='bold', ha='center', va='center', color=ec)
    ax.plot([x-w/2+1.5, x+w/2-1.5], [y+6, y+6], color=ec, lw=1)
    ax.text(x, y-5, content, fontsize=8, ha='center', va='center', color='#263238')

plt.tight_layout()
plt.savefig('output_report/figures/fig_glance.png', dpi=300, bbox_inches='tight')
plt.close()

print('All figures created successfully.')
