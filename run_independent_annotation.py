import argparse
import sys
import json
import http.server
import socketserver
import urllib.parse
from pathlib import Path
from src.independent_annotation_workflow import AnnotationWorkflow

# A very minimal HTML/JS app served by the python server
HTML_TEMPLATE = """<!DOCTYPE html>
<html>
<head>
    <title>Independent Annotation - {rater_id}</title>
    <style>
        body { font-family: sans-serif; margin: 20px; }
        .token { display: inline-block; padding: 5px; margin: 2px; border: 1px solid #ccc; cursor: pointer; }
        .selected { background-color: #e0f7fa; border-color: #00bcd4; }
        .hi { border-bottom: 3px solid green; }
        .en { border-bottom: 3px solid blue; }
        .other { border-bottom: 3px solid gray; }
        .uncertain { border-bottom: 3px solid red; }
        .controls { margin-top: 20px; padding: 10px; border: 1px solid #eee; background: #f9f9f9; }
    </style>
</head>
<body>
    <h2>Rater: {rater_id}</h2>
    <div id="progress"></div>
    <select id="recording-select"></select>
    <button onclick="loadRecording()">Load Recording</button>
    
    <div style="margin-top: 20px;">
        <audio id="audio-player" controls style="width: 100%;"></audio>
    </div>
    
    <div id="tokens-container" style="margin-top: 20px; line-height: 2;"></div>
    
    <div class="controls" id="editor" style="display: none;">
        <h3>Edit Token: <span id="edit-token-text"></span></h3>
        <label>Language:</label>
        <select id="lang">
            <option value="">--select--</option>
            <option value="hi">hi</option>
            <option value="en">en</option>
            <option value="other">other</option>
            <option value="uncertain">uncertain</option>
        </select>
        <label>Confidence:</label>
        <select id="lang-conf">
            <option value="">--select--</option>
            <option value="high">high</option>
            <option value="medium">medium</option>
            <option value="low">low</option>
        </select>
        <br><br>
        <div id="proposal-area" style="display:none; background:#eef; padding:10px; margin-bottom:10px; border-radius:4px; border:1px solid #ccd;">
            <strong>Auto-generated Proposal:</strong><br>
            Start: <span id="prop-start"></span>s | End: <span id="prop-end"></span>s <br>
            Status: <span id="prop-status"></span><br>
            <button onclick="acceptProposal()" style="margin-top:5px; background:#4CAF50; color:white; border:none; padding:5px 10px; cursor:pointer;">Accept Proposal</button>
        </div>
        <label>Start:</label> <input type="number" step="0.1" id="start-time">
        <label>End:</label> <input type="number" step="0.1" id="end-time">
        <button onclick="setCurrentTime('start')">Set Start to Audio Time</button>
        <button onclick="setCurrentTime('end')">Set End to Audio Time</button>
        <br><br>
        <label>Timestamp Confidence:</label>
        <select id="time-conf">
            <option value="">--select--</option>
            <option value="high">high</option>
            <option value="medium">medium</option>
            <option value="low">low</option>
        </select>
        <br><br>
        <h4>Boundary with NEXT token</h4>
        <label>Boundary Type:</label>
        <select id="bound-type">
            <option value="">--select--</option>
            <option value="no_switch">no_switch</option>
            <option value="hi_to_en">hi_to_en</option>
            <option value="en_to_hi">en_to_hi</option>
            <option value="uncertain">uncertain</option>
        </select>
        <label>Boundary Confidence:</label>
        <select id="bound-conf">
            <option value="">--select--</option>
            <option value="high">high</option>
            <option value="medium">medium</option>
            <option value="low">low</option>
        </select>
        <br><br>
        <button onclick="saveToken()">Save Token & Boundary</button>
    </div>

    <div style="margin-top: 20px;">
        <button onclick="saveRecording()">Save Recording Progress</button>
    </div>
    
    <script>
        let currentData = null;
        let selectedTokenIndex = -1;
        
        fetch('/api/list')
            .then(r => r.json())
            .then(data => {
                const sel = document.getElementById('recording-select');
                data.recordings.forEach(rec => {
                    const opt = document.createElement('option');
                    opt.value = rec;
                    opt.textContent = rec;
                    sel.appendChild(opt);
                });
                document.getElementById('progress').innerText = `Progress - Language: ${data.progress.language_completed}/${data.progress.language_total} | Timestamp: ${data.progress.timestamp_completed}/${data.progress.timestamp_total} | Boundary: ${data.progress.boundary_completed}/${data.progress.boundary_total}`;
            });
            
        function loadRecording() {
            const rec = document.getElementById('recording-select').value;
            if(!rec) return;
            fetch('/api/load?recording=' + rec)
                .then(r => r.json())
                .then(data => {
                    currentData = data;
                    document.getElementById('audio-player').src = '/audio/' + rec + '.wav';
                    renderTokens();
                    document.getElementById('editor').style.display = 'none';
                });
        }
        
        function renderTokens() {
            const cont = document.getElementById('tokens-container');
            cont.innerHTML = '';
            currentData.tokens.forEach((t, i) => {
                const span = document.createElement('span');
                span.className = 'token ' + (t.gold_language || '');
                if (i === selectedTokenIndex) span.classList.add('selected');
                
                // Indicate if it requires language or timestamp action
                if (t._requires_language && !t.gold_language) span.style.border = '2px dashed red';
                
                span.textContent = t.token;
                span.onclick = () => selectToken(i);
                cont.appendChild(span);
            });
        }
        
        function selectToken(i) {
            selectedTokenIndex = i;
            renderTokens();
            const t = currentData.tokens[i];
            document.getElementById('editor').style.display = 'block';
            document.getElementById('edit-token-text').textContent = t.token;
            
            document.getElementById('lang').disabled = !t._requires_language;
            document.getElementById('lang-conf').disabled = !t._requires_language;
            
            document.getElementById('lang').value = t.gold_language || '';
            document.getElementById('lang-conf').value = t.language_confidence || '';
            
            const timeReq = t._requires_timestamp_verification;
            document.getElementById('start-time').disabled = !timeReq;
            document.getElementById('end-time').disabled = !timeReq;
            document.getElementById('time-conf').disabled = !timeReq;
            document.getElementById('time-conf').value = t.timestamp_confidence || '';
            
            const propDiv = document.getElementById('proposal-area');
            if (t._requires_timestamp_verification) {
                propDiv.style.display = 'block';
                
                let html = `<strong>Automatic Proposal:</strong><br>`;
                if (t._alignment_status === 'aligned') {
                    html += `Start: <span id="prop-start">${t._proposed_start}</span>s | End: <span id="prop-end">${t._proposed_end}</span>s <br>`;
                } else {
                    html += `Alignment unavailable<br>`;
                }
                
                html += `<br><strong>Human Verification:</strong><br>
                <input type="radio" name="human_action" value="verified" id="action-verified" ${t.human_timestamp_action==='verified'?'checked':''}>
                <label for="action-verified">Confirm accurate</label><br>
                <input type="radio" name="human_action" value="corrected" id="action-corrected" ${t.human_timestamp_action==='corrected'?'checked':''}>
                <label for="action-corrected">Correct timestamp</label><br>
                <input type="radio" name="human_action" value="uncertain" id="action-uncertain" ${t.human_timestamp_action==='uncertain'?'checked':''}>
                <label for="action-uncertain">Unable to verify</label><br>`;
                
                propDiv.innerHTML = html;
                
                // Add event listeners
                document.getElementsByName('human_action').forEach(el => {
                    el.addEventListener('change', (e) => {
                        t.human_timestamp_action = e.target.value;
                        if (e.target.value === 'verified' && t._alignment_status === 'aligned') {
                            document.getElementById('start-time').value = t._proposed_start;
                            document.getElementById('end-time').value = t._proposed_end;
                        }
                    });
                });
            } else {
                propDiv.style.display = 'none';
            }
            
            document.getElementById('start-time').value = t.start || '';
            document.getElementById('end-time').value = t.end || '';
            
            // Find boundary
            let bnd = null;
            let req_bnd = false;
            if (i < currentData.tokens.length - 1) {
                const nextT = currentData.tokens[i+1];
                bnd = (currentData.boundaries || []).find(b => b.left_token_id === t.token_id && b.right_token_id === nextT.token_id);
                // Also check if it's required (it would be created with _requires_boundary during initialization)
                if (bnd && bnd._requires_boundary) req_bnd = true;
            }
            
            document.getElementById('bound-type').disabled = !req_bnd;
            document.getElementById('bound-conf').disabled = !req_bnd;
            
            document.getElementById('bound-type').value = bnd ? (bnd.boundary_type || '') : '';
            document.getElementById('bound-conf').value = bnd ? (bnd.confidence || '') : '';
            
            const p = document.getElementById('audio-player');
            p.currentTime = Math.max(0, parseFloat(t.start) || 0);
            p.play().catch(e => console.log(e));
        }
        
        function setCurrentTime(field) {
            const p = document.getElementById('audio-player');
            document.getElementById(field + '-time').value = p.currentTime.toFixed(2);
        }
        

        function saveToken() {
            if (selectedTokenIndex < 0) return;
            const t = currentData.tokens[selectedTokenIndex];
            
            const language = document.getElementById('lang').value;
            const confidence = document.getElementById('lang-conf').value;

            if (t._requires_language !== false) {
                t.gold_language = language || null;
                t.language_confidence = confidence || null;
            }
            
            if (t._requires_timestamp_verification) {
                const newStart = parseFloat(document.getElementById('start-time').value);
                const newEnd = parseFloat(document.getElementById('end-time').value);
                
                t.start = isNaN(newStart) ? null : newStart;
                t.end = isNaN(newEnd) ? null : newEnd;
                t.timestamp_confidence = document.getElementById('time-conf').value || null;
                
                // Track correction
                if (t._alignment_status === 'aligned') {
                    if (t.start !== t._proposed_start || t.end !== t._proposed_end) {
                        t.human_timestamp_action = 'corrected';
                    }
                }
            }
            
            // Save boundary
            if (selectedTokenIndex < currentData.tokens.length - 1) {
                const nextT = currentData.tokens[selectedTokenIndex + 1];
                if (!currentData.boundaries) currentData.boundaries = [];
                let bnd = currentData.boundaries.find(b => b.left_token_id === t.token_id && b.right_token_id === nextT.token_id);
                const bType = document.getElementById('bound-type').value;
                const bConf = document.getElementById('bound-conf').value;
                if (bType && bConf) {
                    if (!bnd) {
                        bnd = { left_token_id: t.token_id, right_token_id: nextT.token_id, boundary_time: t.end };
                        currentData.boundaries.push(bnd);
                    }
                    bnd.boundary_type = bType;
                    bnd.confidence = bConf;
                    bnd.boundary_time = t.end;
                }
            }
            renderTokens();
        }
        
        function saveRecording() {
            fetch('/api/save?recording=' + currentData.recording_id, {
                method: 'POST',
                headers: {'Content-Type': 'application/json'},
                body: JSON.stringify(currentData)
            }).then(r => r.json()).then(res => {
                if (res.success) alert('Saved successfully!');
                else alert('Error: ' + res.error);
            });
        }
    </script>
</body>
</html>
"""

class AnnotationServer(http.server.SimpleHTTPRequestHandler):
    workflow = None
    
    def do_GET(self):
        parsed = urllib.parse.urlparse(self.path)
        if parsed.path == '/':
            self.send_response(200)
            self.send_header('Content-type', 'text/html')
            self.end_headers()
            # Safely replace {rater_id} without formatting CSS/JS braces
            html = HTML_TEMPLATE.replace('{rater_id}', self.workflow.rater_id)
            self.wfile.write(html.encode())
        elif parsed.path == '/api/list':
            self.send_response(200)
            self.send_header('Content-type', 'application/json')
            self.end_headers()
            recs = [f.stem for f in self.workflow.recordings_dir.glob("*.json")]
            prog = self.workflow.get_progress()
            self.wfile.write(json.dumps({"recordings": recs, "progress": prog}).encode())
        elif parsed.path == '/api/load':
            qs = urllib.parse.parse_qs(parsed.query)
            rec = qs.get("recording", [""])[0]
            try:
                data = self.workflow.load_recording(rec)
                self.send_response(200)
                self.send_header('Content-type', 'application/json')
                self.send_header('Cache-Control', 'no-store, no-cache, must-revalidate, max-age=0')
                self.send_header('Pragma', 'no-cache')
                self.end_headers()
                self.wfile.write(json.dumps(data).encode())
            except Exception as e:
                self.send_error(404, str(e))
        elif parsed.path.startswith('/audio/'):
            # Provide access to the wav files
            rec = parsed.path.split('/')[-1]
            wav_path = Path("dataset/Hindi-English_test/test/") / "audio" / rec # Need to map from wav.scp but for this demo assume standard loc or we just load it via mapping
            
            # Read mapping from wav.scp
            wav_scp = Path("dataset/Hindi-English_test/test/transcripts/wav.scp")
            actual_path = None
            if wav_scp.exists():
                for line in wav_scp.read_text("utf-8").splitlines():
                    if line.startswith(rec.replace(".wav", "") + " "):
                        actual_path = line.split(maxsplit=1)[1]
                        break
            if actual_path:
                abs_path = Path("dataset/Hindi-English_test/test") / actual_path
                if abs_path.exists():
                    self.send_response(200)
                    self.send_header('Content-type', 'audio/wav')
                    self.end_headers()
                    self.wfile.write(abs_path.read_bytes())
                    return
            self.send_error(404, "Audio not found")
        else:
            self.send_error(404)
            
    def do_POST(self):
        parsed = urllib.parse.urlparse(self.path)
        if parsed.path == '/api/save':
            qs = urllib.parse.parse_qs(parsed.query)
            rec = qs.get("recording", [""])[0]
            content_length = int(self.headers['Content-Length'])
            post_data = self.rfile.read(content_length)
            data = json.loads(post_data)
            try:
                self.workflow.save_recording(rec, data)
                self.send_response(200)
                self.send_header('Content-type', 'application/json')
                self.end_headers()
                self.wfile.write(json.dumps({"success": True}).encode())
            except Exception as e:
                self.send_response(400)
                self.send_header('Content-type', 'application/json')
                self.end_headers()
                self.wfile.write(json.dumps({"success": False, "error": str(e)}).encode())

def start_server(workflow, port=8000):
    AnnotationServer.workflow = workflow
    with socketserver.TCPServer(("", port), AnnotationServer) as httpd:
        print(f"Serving UI for {workflow.rater_id} at http://localhost:{port}")
        httpd.serve_forever()

def main():
    parser = argparse.ArgumentParser()
    subparsers = parser.add_subparsers(dest="command", required=True)
    
    init_cmd = subparsers.add_parser("init")
    init_cmd.add_argument("--rater", required=True)
    
    serve_cmd = subparsers.add_parser("serve")
    serve_cmd.add_argument("--rater", required=True)
    serve_cmd.add_argument("--port", type=int, default=8000)
    
    export_cmd = subparsers.add_parser("export")
    export_cmd.add_argument("--rater", required=True)
    
    args = parser.parse_args()
    
    wf = AnnotationWorkflow(args.rater)
    
    if args.command == "init":
        wf.initialize()
        print(f"Initialized workspace for {args.rater}")
    elif args.command == "serve":
        start_server(wf, args.port)
    elif args.command == "export":
        wf.export()
        print(f"Exported valid completed annotations for {args.rater}")

if __name__ == "__main__":
    main()
