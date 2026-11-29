import re
import shutil
import subprocess
import threading
import time
from collections import deque
from datetime import datetime

import cv2
from flask import Flask, Response, jsonify, render_template_string

from vision_engine import EngagementTrackerEngine

app = Flask(__name__)
engine = EngagementTrackerEngine(ear_threshold=0.22, mar_threshold=0.65, drowsy_seconds=5.0, max_faces=4)

latest_frame_jpeg: bytes | None = None
latest_metrics: dict = {}
history_buffer = deque(maxlen=600)
public_url: str | None = None
lock = threading.Lock()

MOBILE_WEB_HTML = """
<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>Real-Time Student Engagement & Drowsiness Tracker</title>
  <script src="https://cdn.jsdelivr.net/npm/chart.js"></script>
  <style>
    body { font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; background: #0e1117; color: #fafafa; margin: 0; padding: 14px; }
    h1 { font-size: 1.25rem; margin: 0 0 4px 0; }
    .sub { color: #9ca3af; font-size: 0.82rem; margin-bottom: 12px; }
    .grid { display: grid; grid-template-columns: 1fr; gap: 14px; max-width: 1100px; margin: auto; }
    @media (min-width: 850px) { .grid { grid-template-columns: 1.2fr 1fr; } }
    .card { background: #161b22; border: 1px solid #30363d; border-radius: 10px; padding: 12px; }
    img.feed { width: 100%; border-radius: 8px; display: block; }
    .banner { padding: 10px 12px; border-radius: 8px; font-weight: 600; margin-bottom: 10px; text-align: center; }
    .ok { background: #133929; color: #3fb950; border: 1px solid #2ea043; }
    .warn { background: #3d2e00; color: #d29922; border: 1px solid #bb8009; }
    .danger { background: #491217; color: #ff7b72; border: 1px solid #f85149; animation: pulse 1s infinite; }
    @keyframes pulse { 50% { opacity: 0.75; } }
    .kpis { display: grid; grid-template-columns: repeat(3, 1fr); gap: 8px; margin-bottom: 12px; }
    .kpi { background: #0d1117; padding: 10px; border-radius: 8px; text-align: center; border: 1px solid #21262d; }
    .kpi .label { font-size: 0.72rem; color: #8b949e; }
    .kpi .val { font-size: 1.2rem; font-weight: 700; margin-top: 2px; }
    table { width: 100%; border-collapse: collapse; font-size: 0.82rem; margin-bottom: 12px; }
    th, td { padding: 6px 8px; border-bottom: 1px solid #21262d; text-align: left; }
    th { color: #8b949e; }
  </style>
</head>
<body>
  <div style="max-width:1100px;margin:auto;">
    <h1>Real-Time Student Engagement & Drowsiness Tracker</h1>
    <div class="sub">CGIP Live Monitor &bull; Multi-Face 468-Landmark Mesh + Lightweight 1D-CNN</div>
  </div>
  <div class="grid">
    <div class="card">
      <img class="feed" src="/video_feed" alt="Live Camera Stream" />
    </div>
    <div class="card">
      <div id="alertBox" class="banner ok">Connecting to camera...</div>
      <div class="kpis">
        <div class="kpi"><div class="label">Students</div><div id="kCount" class="val">0</div></div>
        <div class="kpi"><div class="label">Avg EAR</div><div id="kEar" class="val">0.00</div></div>
        <div class="kpi"><div class="label">Engagement</div><div id="kEi" class="val">0%</div></div>
      </div>
      <table>
        <thead><tr><th>ID</th><th>EAR</th><th>MAR</th><th>CNN Pose</th><th>Closed</th><th>EI</th></tr></thead>
        <tbody id="studentRows"></tbody>
      </table>
      <canvas id="eiChart" height="150"></canvas>
    </div>
  </div>
  <script>
    const ctx = document.getElementById('eiChart').getContext('2d');
    const chart = new Chart(ctx, {
      type: 'line',
      data: { labels: [], datasets: [{ label: 'Engagement Index (%)', data: [], borderColor: '#58a6ff', backgroundColor: 'rgba(88,166,255,0.15)', fill: true, tension: 0.25, pointRadius: 0 }] },
      options: { responsive: true, animation: false, scales: { y: { min: 0, max: 100 } } }
    });

    async function poll() {
      try {
        const res = await fetch('/api/metrics');
        const data = await res.json();
        const c = data.current || {};
        const h = data.history || [];
        const students = c.students || [];

        const box = document.getElementById('alertBox');
        if (c.drowsy_alert) {
          box.className = 'banner danger';
          box.textContent = 'DROWSINESS ALERT! Eyes closed > 5.0 seconds!';
        } else if (c.yawning) {
          box.className = 'banner warn';
          box.textContent = 'FATIGUE WARNING: Yawn detected (High MAR)';
        } else if ((c.student_count || 0) > 0) {
          box.className = 'banner ok';
          box.textContent = `ACTIVE: Monitoring ${c.student_count} student(s)`;
        } else {
          box.className = 'banner warn';
          box.textContent = 'No face detected in camera frame';
        }

        document.getElementById('kCount').textContent = c.student_count || 0;
        document.getElementById('kEar').textContent = (c.ear || 0).toFixed(2);
        document.getElementById('kEi').textContent = (c.engagement_index || 0).toFixed(1) + '%';

        document.getElementById('studentRows').innerHTML = students.map(s => `
          <tr>
            <td>S#${s.id}</td><td>${s.ear}</td><td>${s.mar}</td>
            <td>${s.head_state}</td><td>${s.eyes_closed_duration}s</td><td>${s.engagement_index}%</td>
          </tr>`).join('');

        chart.data.labels = h.slice(-60).map(x => x.time);
        chart.data.datasets[0].data = h.slice(-60).map(x => x.engagement_index);
        chart.update();
      } catch (e) {}
    }
    setInterval(poll, 1000);
  </script>
</body>
</html>
"""


def camera_worker():
    global latest_frame_jpeg, latest_metrics
    cap = cv2.VideoCapture(0)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

    last_log_time = 0.0
    while True:
        ret, frame = cap.read()
        if not ret:
            time.sleep(0.5)
            cap.open(0)
            continue

        frame = cv2.flip(frame, 1)
        annotated, metrics = engine.process_frame(frame)

        _, jpeg = cv2.imencode(".jpg", annotated, [cv2.IMWRITE_JPEG_QUALITY, 75])
        with lock:
            latest_frame_jpeg = jpeg.tobytes()
            latest_metrics = metrics

        now = time.time()
        if now - last_log_time >= 1.0:
            last_log_time = now
            with lock:
                history_buffer.append({
                    "time": datetime.now().strftime("%H:%M:%S"),
                    "engagement_index": metrics["engagement_index"],
                    "ear": metrics["ear"],
                    "mar": metrics["mar"],
                    "head_state": metrics["head_state"],
                    "drowsy_alert": int(metrics["drowsy_alert"]),
                })


def start_public_tunnel():
    """Starts a free Cloudflare Quick Tunnel so the app is reachable on mobile data anywhere."""
    global public_url
    cf_bin = shutil.which("cloudflared")
    if not cf_bin:
        print("\n[INFO] 'cloudflared' not found. Install via: winget install Cloudflare.cloudflared\n")
        return

    proc = subprocess.Popen(
        [cf_bin, "tunnel", "--url", "http://127.0.0.1:5000"],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1
    )
    pattern = re.compile(r"https://[a-zA-Z0-9-]+\.trycloudflare\.com")
    for line in proc.stdout:
        match = pattern.search(line)
        if match and public_url is None:
            public_url = match.group(0)
            print("\n" + "=" * 64)
            print(f"  MOBILE & WEB LIVE LINK (Works on Mobile Data Anywhere):")
            print(f"  >>>  {public_url}  <<<")
            print("=" * 64 + "\n", flush=True)


def generate_mjpeg():
    while True:
        with lock:
            frame_bytes = latest_frame_jpeg
        if frame_bytes is not None:
            yield (b"--frame\r\n"
                   b"Content-Type: image/jpeg\r\n\r\n" + frame_bytes + b"\r\n")
        time.sleep(0.03)


@app.route("/")
def index():
    return render_template_string(MOBILE_WEB_HTML)


@app.route("/video_feed")
def video_feed():
    return Response(generate_mjpeg(), mimetype="multipart/x-mixed-replace; boundary=frame")


@app.route("/api/metrics")
def get_metrics():
    with lock:
        return jsonify({
            "current": latest_metrics,
            "history": list(history_buffer),
            "public_url": public_url
        })


if __name__ == "__main__":
    threading.Thread(target=camera_worker, daemon=True).start()
    threading.Thread(target=start_public_tunnel, daemon=True).start()
    app.run(host="0.0.0.0", port=5000, threaded=True, use_reloader=False)