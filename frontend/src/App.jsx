import React, { useState, useEffect, useRef } from 'react';
import './App.css';

const API_BASE = 'http://127.0.0.1:8000';

function formatTime(seconds) {
  if (seconds === null || seconds === undefined) return '--';
  const mins = Math.floor(seconds / 60);
  const secs = (seconds % 60).toFixed(2);
  return `${mins}:${secs.padStart(5, '0')}`;
}

export default function App() {
  const [backendOnline, setBackendOnline] = useState(false);
  const [mode, setMode] = useState('upload'); // 'upload' or 'sample'
  const [samples, setSamples] = useState([]);
  const [selectedSample, setSelectedSample] = useState('');
  
  const [selectedFile, setSelectedFile] = useState(null);
  const [audioUrl, setAudioUrl] = useState(null);
  const [maxDuration, setMaxDuration] = useState('180');
  const [engine, setEngine] = useState('qwen'); // 'qwen' (default) or 'whisper'
  
  const [loading, setLoading] = useState(false);
  const [loadingMessage, setLoadingMessage] = useState('');
  const [jobProgress, setJobProgress] = useState(0);
  const [error, setError] = useState(null);
  
  const [analysisResult, setAnalysisResult] = useState(null);
  const [searchTerm, setSearchTerm] = useState('');
  const [languageFilter, setLanguageFilter] = useState('all');
  
  const fileInputRef = useRef(null);

  // Check backend health on mount
  useEffect(() => {
    fetch(`${API_BASE}/api/health`)
      .then(res => res.json())
      .then(data => {
        if (data.status === 'ok') setBackendOnline(true);
      })
      .catch(() => setBackendOnline(false));

    // Fetch sample files
    fetch(`${API_BASE}/api/samples`)
      .then(res => res.json())
      .then(data => {
        if (data.samples && data.samples.length > 0) {
          setSamples(data.samples);
          setSelectedSample(data.samples[0].filename);
        }
      })
      .catch(err => console.log('Could not load samples:', err));
  }, []);

  const handleFileChange = (e) => {
    const file = e.target.files[0];
    if (!file) return;

    setError(null);
    const validExtensions = ['.wav', '.mp3', '.m4a', '.flac', '.ogg'];
    const hasValidExt = validExtensions.some(ext => file.name.toLowerCase().endsWith(ext));
    if (!hasValidExt) {
      setError(`Unsupported file format. Please upload: ${validExtensions.join(', ')}`);
      return;
    }

    setSelectedFile(file);
    if (audioUrl) URL.revokeObjectURL(audioUrl);
    setAudioUrl(URL.createObjectURL(file));
  };

  const handleAnalyze = async () => {
    setError(null);
    setLoading(true);
    setJobProgress(0);
    setLoadingMessage(engine === 'qwen' ? 'Submitting audio to Qwen Hinglish pipeline...' : 'Submitting audio to Whisper pipeline...');

    try {
      let submitResp;
      if (mode === 'upload') {
        if (!selectedFile) {
          setError('Please select an audio file first.');
          setLoading(false);
          return;
        }

        const formData = new FormData();
        formData.append('file', selectedFile);
        const params = new URLSearchParams({ engine, max_duration: maxDuration });

        submitResp = await fetch(`${API_BASE}/api/jobs/submit?${params.toString()}`, {
          method: 'POST',
          body: formData,
        });
      } else {
        if (!selectedSample) {
          setError('Please select a sample audio file.');
          setLoading(false);
          return;
        }

        const params = new URLSearchParams({
          sample_filename: selectedSample,
          engine,
          max_duration: maxDuration,
        });

        submitResp = await fetch(`${API_BASE}/api/jobs/submit?${params.toString()}`, {
          method: 'POST',
        });
      }

      if (!submitResp.ok) {
        const errData = await submitResp.json().catch(() => ({}));
        throw new Error(errData.detail || `Server returned error status ${submitResp.status}`);
      }

      const submitData = await submitResp.json();
      const jobId = submitData.job_id;
      if (!jobId) {
        throw new Error('No job ID returned by server.');
      }

      // Poll job status until completed or failed
      let completed = false;
      while (!completed) {
        await new Promise((resolve) => setTimeout(resolve, 1500));
        const pollResp = await fetch(`${API_BASE}/api/jobs/${jobId}`);
        if (!pollResp.ok) {
          throw new Error(`Failed to check job progress (${pollResp.status})`);
        }
        const jobData = await pollResp.json();
        if (jobData.progress !== undefined) {
          setJobProgress(jobData.progress);
        }
        if (jobData.message) {
          setLoadingMessage(jobData.message);
        }

        if (jobData.status === 'completed') {
          completed = true;
          setAnalysisResult(jobData.result);
        } else if (jobData.status === 'failed') {
          throw new Error(jobData.error || jobData.message || 'Job processing failed.');
        }
      }
    } catch (err) {
      console.error(err);
      setError(err.message || 'Failed to analyze audio.');
    } finally {
      setLoading(false);
      setLoadingMessage('');
      setJobProgress(0);
    }
  };

  const handleExportJson = () => {
    if (!analysisResult) return;
    const blob = new Blob([JSON.stringify(analysisResult.full_result || analysisResult, null, 2)], {
      type: 'application/json',
    });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = `pipeline_analysis_${analysisResult.metadata?.filename || 'result'}.json`;
    a.click();
    URL.revokeObjectURL(url);
  };

  const filteredWords = (analysisResult?.words || []).filter(w => {
    const matchesSearch = !searchTerm || w.word.toLowerCase().includes(searchTerm.toLowerCase());
    const matchesLang = languageFilter === 'all' || w.smoothed_language === languageFilter;
    return matchesSearch && matchesLang;
  });

  return (
    <div className="container">
      {/* Header */}
      <header className="header">
        <div>
          <h1>Chunk-Level Language Attribution & Code-Switch Transcription</h1>
          <p>Capstone Research Platform | Hindi-English Code-Switching (Hinglish)</p>
        </div>
        <div className={`status-badge ${backendOnline ? 'connected' : 'disconnected'}`}>
          <span className="status-dot"></span>
          Backend: {backendOnline ? 'Connected (Port 8000)' : 'Offline'}
        </div>
      </header>

      {/* Input Selection Card */}
      <div className="card">
        <h2 className="card-title">Audio Input</h2>

        <div className="tabs">
          <button
            className={`tab-btn ${mode === 'upload' ? 'active' : ''}`}
            onClick={() => setMode('upload')}
          >
            Upload Audio File
          </button>
          <button
            className={`tab-btn ${mode === 'sample' ? 'active' : ''}`}
            onClick={() => setMode('sample')}
          >
            Select Benchmark Sample ({samples.length} Available)
          </button>
        </div>

        {mode === 'upload' ? (
          <div>
            <div
              className="dropzone"
              onClick={() => fileInputRef.current?.click()}
            >
              <input
                type="file"
                ref={fileInputRef}
                style={{ display: 'none' }}
                accept=".wav,.mp3,.m4a,.flac,.ogg"
                onChange={handleFileChange}
              />
              <p style={{ fontWeight: 600, fontSize: '1rem', color: 'var(--primary)' }}>
                Click to browse or drag and drop audio
              </p>
              <p style={{ fontSize: '0.82rem', color: 'var(--text-muted)', marginTop: 4 }}>
                Supports 2-3 minute recordings (.wav, .mp3, .m4a, .flac, .ogg)
              </p>
            </div>

            {selectedFile && (
              <div className="file-info">
                <span>Selected: <strong>{selectedFile.name}</strong></span>
                <span>({(selectedFile.size / (1024 * 1024)).toFixed(2)} MB)</span>
              </div>
            )}
          </div>
        ) : (
          <div>
            <label style={{ fontSize: '0.88rem', fontWeight: 600, color: 'var(--text-muted)' }}>
              Choose MUCS Hindi-English Benchmark Recording:
            </label>
            <select
              style={{
                width: '100%',
                padding: '10px 14px',
                marginTop: '8px',
                border: '1px solid var(--border)',
                borderRadius: '6px',
                fontSize: '0.9rem',
                background: '#fff'
              }}
              value={selectedSample}
              onChange={(e) => setSelectedSample(e.target.value)}
            >
              {samples.map(s => (
                <option key={s.filename} value={s.filename}>
                  {s.filename} ({s.duration_minutes} min, {s.sample_rate} Hz, {s.size_mb} MB)
                </option>
              ))}
            </select>
          </div>
        )}

        {audioUrl && mode === 'upload' && (
          <div className="audio-player-box">
            <audio controls src={audioUrl}></audio>
          </div>
        )}

        <div className="controls-row">
          <div style={{ display: 'flex', gap: 16, alignItems: 'center', flexWrap: 'wrap' }}>
            <div className="duration-selector">
              <span>ASR Engine:</span>
              <select
                value={engine}
                onChange={(e) => setEngine(e.target.value)}
                style={{ fontWeight: 600, color: 'var(--primary)' }}
              >
                <option value="qwen">Qwen Hinglish 0.6B (Accurate, Devanagari)</option>
                <option value="whisper">Whisper Base (Fast Fallback)</option>
              </select>
            </div>

            <div className="duration-selector">
              <span>Analysis Duration Cap:</span>
              <select value={maxDuration} onChange={(e) => setMaxDuration(e.target.value)}>
                <option value="60">1 Minute (Quick)</option>
                <option value="120">2 Minutes</option>
                <option value="180">3 Minutes (Recommended)</option>
                <option value="300">5 Minutes (Full Cap)</option>
              </select>
            </div>
          </div>

          <button
            className="btn-primary"
            onClick={handleAnalyze}
            disabled={loading || (!selectedFile && mode === 'upload')}
          >
            {loading ? (
              <>
                <span className="spinner"></span>
                Processing...
              </>
            ) : (
              'Transcribe & Analyze'
            )}
          </button>
        </div>
      </div>

      {/* Loading Banner with Progress Bar */}
      {loading && (
        <div className="alert alert-info" style={{ display: 'flex', flexDirection: 'column', gap: '10px' }}>
          <div style={{ display: 'flex', alignItems: 'center', gap: '12px' }}>
            <span className="spinner" style={{ borderColor: 'rgba(3,105,161,0.3)', borderTopColor: '#0369a1' }}></span>
            <span style={{ fontWeight: 600 }}>{loadingMessage}</span>
            {jobProgress > 0 && (
              <span style={{ marginLeft: 'auto', fontWeight: 700, color: '#0369a1' }}>
                {jobProgress.toFixed(0)}%
              </span>
            )}
          </div>
          {jobProgress > 0 && (
            <div style={{ width: '100%', height: '8px', background: 'rgba(3,105,161,0.15)', borderRadius: '4px', overflow: 'hidden' }}>
              <div
                style={{
                  width: `${jobProgress}%`,
                  height: '100%',
                  background: '#0284c7',
                  transition: 'width 0.4s ease'
                }}
              ></div>
            </div>
          )}
        </div>
      )}

      {/* Error Alert */}
      {error && (
        <div className="alert alert-error">
          <strong>Error: </strong> {error}
        </div>
      )}

      {/* Analysis Results */}
      {analysisResult && (
        <div>
          {/* Summary Stat Grid */}
          <div className="stat-grid">
            <div className="stat-box">
              <div className="stat-label">Processed Duration</div>
              <div className="stat-value">{analysisResult.metadata?.duration?.toFixed(1) || '--'} s</div>
            </div>
            <div className="stat-box">
              <div className="stat-label">ASR Engine</div>
              <div className="stat-value" style={{ fontSize: '1rem', marginTop: 6, fontWeight: 600 }}>
                {analysisResult.diagnostics?.asr_engine === 'qwen3-asr-0.6b-hinglish'
                  ? 'Qwen Hinglish 0.6B'
                  : analysisResult.metadata?.asr_engine || engine}
                {analysisResult.diagnostics?.total_chunks ? (
                  <span style={{ fontSize: '0.75rem', color: 'var(--text-muted)', display: 'block', fontWeight: 400 }}>
                    ({analysisResult.diagnostics.total_chunks} adaptive chunks)
                  </span>
                ) : null}
              </div>
            </div>
            <div className="stat-box">
              <div className="stat-label">Total Words</div>
              <div className="stat-value">{analysisResult.summary?.num_words ?? analysisResult.words?.length ?? 0}</div>
            </div>
            <div className="stat-box">
              <div className="stat-label">Code Switches</div>
              <div className="stat-value">{analysisResult.summary?.num_boundaries ?? analysisResult.boundaries?.length ?? 0}</div>
            </div>
            <div className="stat-box">
              <div className="stat-label">Language Chunks</div>
              <div className="stat-value">{analysisResult.summary?.num_chunks ?? analysisResult.chunks?.length ?? 0}</div>
            </div>
            <div className="stat-box">
              <div className="stat-label">Pipeline Status</div>
              <div className="stat-value" style={{ fontSize: '1.1rem', marginTop: 8 }}>
                <span className={`badge ${analysisResult.pipeline_status === 'success' ? 'badge-hi' : 'badge-warn'}`}>
                  {analysisResult.pipeline_status?.toUpperCase() || 'UNKNOWN'}
                </span>
              </div>
            </div>
          </div>

          {analysisResult.pipeline_status === 'degraded_collapse' && (
            <div className="alert alert-warn">
              <strong>Safety Guardrail Alert:</strong> Monolingual language dominance (&gt;95%) was detected in this segment. The pipeline has flagged chunks for human verification.
            </div>
          )}

          {/* Code Switch Boundaries */}
          <div className="card">
            <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center' }}>
              <h2 className="card-title" style={{ margin: 0 }}>
                Detected Code-Switch Boundaries ({analysisResult.boundaries?.length || 0})
              </h2>
              <button className="btn-secondary" onClick={handleExportJson}>
                Export Full JSON
              </button>
            </div>

            {(!analysisResult.boundaries || analysisResult.boundaries.length === 0) ? (
              <p style={{ color: 'var(--text-muted)', marginTop: 12, fontSize: '0.9rem' }}>
                No code-switch boundaries detected in this segment (contiguous monolingual run).
              </p>
            ) : (
              <div className="switches-grid">
                {analysisResult.boundaries.map((b, i) => (
                  <div key={b.boundary_id || i} className="switch-card">
                    <div className="switch-header">
                      <span className="switch-time">⏱ {formatTime(b.boundary_time)} ({b.boundary_time?.toFixed(2)}s)</span>
                      <span className="badge badge-warn">
                        {b.from_language} → {b.to_language}
                      </span>
                    </div>
                    <div className="switch-words">
                      <span>Transition:</span>
                      <strong>"{b.left_word}"</strong>
                      <span>→</span>
                      <strong>"{b.right_word}"</strong>
                    </div>
                  </div>
                ))}
              </div>
            )}
          </div>

          {/* Contiguous Language Chunks */}
          <div className="card">
            <h2 className="card-title">Language Chunks Overview</h2>
            <p style={{ fontSize: '0.85rem', color: 'var(--text-muted)', marginBottom: 8 }}>
              Continuous phrases aggregated by attributed language:
            </p>
            <div className="chunks-flow">
              {(analysisResult.chunks || []).map((c, i) => (
                <span
                  key={c.chunk_id || i}
                  className={`chunk-pill ${c.language === 'hi' ? 'chunk-hi' : 'chunk-en'}`}
                  title={`[${c.language}] ${c.start?.toFixed(2)}s - ${c.end?.toFixed(2)}s | Est. Confidence: ${(c.chunk_mean_calibrated_confidence * 100).toFixed(0)}% (Model probability estimate, not ground-truth accuracy)`}
                >
                  <span style={{ fontSize: '0.75rem', fontWeight: 700, marginRight: 4 }}>
                    {c.language.toUpperCase()}:
                  </span>
                  {c.text}
                </span>
              ))}
            </div>
          </div>

          {/* Word-Level Attribution Table */}
          <div className="card">
            <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', flexWrap: 'wrap', gap: 12 }}>
              <h2 className="card-title" style={{ margin: 0 }}>
                Word-Level Transcript & Attribution ({filteredWords.length} Words)
              </h2>

              <div style={{ display: 'flex', gap: 10, alignItems: 'center' }}>
                <input
                  type="text"
                  placeholder="Search token..."
                  value={searchTerm}
                  onChange={(e) => setSearchTerm(e.target.value)}
                  style={{
                    padding: '6px 12px',
                    border: '1px solid var(--border)',
                    borderRadius: '6px',
                    fontSize: '0.85rem'
                  }}
                />
                <select
                  value={languageFilter}
                  onChange={(e) => setLanguageFilter(e.target.value)}
                  style={{
                    padding: '6px 12px',
                    border: '1px solid var(--border)',
                    borderRadius: '6px',
                    fontSize: '0.85rem',
                    background: '#fff'
                  }}
                >
                  <option value="all">All Languages</option>
                  <option value="hi">Hindi (hi)</option>
                  <option value="en">English (en)</option>
                  <option value="other">Other</option>
                </select>
              </div>
            </div>

            <div className="table-container">
              <table className="transcript-table">
                <thead>
                  <tr>
                    <th>#</th>
                    <th>Word</th>
                    <th>Language</th>
                    <th>Start</th>
                    <th>End</th>
                    <th title="Estimated empirical confidence via Platt scaling / logistic calibration. This is a model probability estimate, not ground-truth verified accuracy.">
                      Calibrated Conf. (Est.)*
                    </th>
                    <th>Uncertainty</th>
                    <th>Review?</th>
                  </tr>
                </thead>
                <tbody>
                  {filteredWords.map((w, i) => {
                    const confPct = Math.round((w.calibrated_confidence ?? w.raw_confidence ?? 0) * 100);
                    const langBadge =
                      w.smoothed_language === 'hi' ? 'badge-hi' :
                      w.smoothed_language === 'en' ? 'badge-en' :
                      w.smoothed_language === 'other' ? 'badge-other' : 'badge-uncertain';

                    return (
                      <tr key={w.word_index ?? i}>
                        <td className="mono" style={{ color: 'var(--text-muted)' }}>{w.word_index ?? i + 1}</td>
                        <td style={{ fontWeight: 600 }}>
                          {w.word}
                          {w.original_word && w.word !== w.original_word && (
                            <span style={{ fontSize: '0.75rem', color: 'var(--text-muted)', display: 'block', fontWeight: 400 }}>
                              orig: {w.original_word}
                            </span>
                          )}
                        </td>
                        <td>
                          <span className={`badge ${langBadge}`}>
                            {w.smoothed_language}
                          </span>
                        </td>
                        <td className="mono">{w.start !== null && w.start !== undefined ? `${w.start.toFixed(2)}s` : '--'}</td>
                        <td className="mono">{w.end !== null && w.end !== undefined ? `${w.end.toFixed(2)}s` : '--'}</td>
                        <td>
                          <span className="conf-bar">
                            <span className="conf-fill" style={{ width: `${confPct}%` }}></span>
                          </span>
                          <span className="mono">{confPct}%</span>
                        </td>
                        <td className="mono">{w.uncertainty !== undefined ? w.uncertainty.toFixed(2) : '--'}</td>
                        <td>
                          {w.alignment_status === 'uncertain_zero_duration' ? (
                            <span
                              className="badge badge-warn"
                              title="Zero duration detected: preserved truthfully without fabricating timestamps"
                              style={{ background: '#fef3c7', color: '#b45309', border: '1px solid #fde68a' }}
                            >
                              0s UNCERTAIN
                            </span>
                          ) : w.review_required ? (
                            <span className="badge badge-warn">FLAGGED</span>
                          ) : (
                            <span style={{ color: 'var(--text-muted)', fontSize: '0.8rem' }}>No</span>
                          )}
                        </td>
                      </tr>
                    );
                  })}
                </tbody>
              </table>
            </div>

            <p style={{ fontSize: '0.78rem', color: 'var(--text-muted)', marginTop: 12, lineHeight: 1.4 }}>
              * <strong>Note on Confidence Estimation:</strong> Calibrated confidence is an empirical probability estimate generated via Platt scaling (logistic calibration), not ground-truth verified accuracy. Tokens with high uncertainty (&gt;40%) or ambiguous acoustic alignments are explicitly flagged for human review.
            </p>
          </div>
        </div>
      )}
    </div>
  );
}
