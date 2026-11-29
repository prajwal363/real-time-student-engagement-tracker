import platform
import threading
import time
from collections import deque
from datetime import datetime

import cv2
from flask import Flask, Response, jsonify, render_template_string

from vision_engine import EngagementTrackerEngine

app = Flask(__name__)
engine = EngagementTrackerEngine(ear_threshold=0.22, mar_threshold=0.65, drowsy_seconds=5.0, max_faces=3)

windows_frame_jpeg: bytes | None = None
mobile_frame_jpeg: bytes | None = None
latest_metrics: dict = {}
history_buffer = deque(maxlen=600)
current_fps: float = 0.0
lock = threading.Lock()


WINDOWS_HTML = """
<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <title>Windows Desktop Monitor | Student Engagement & Drowsiness Tracker</title>
  <script src="https://cdn.jsdelivr.net/npm/chart.js"></script>
  <style>
    body { font-family: "Segoe UI", system-ui, sans-serif; background: #0b0f19; color: #f3f4f6; margin: 0; padding: 20px; }
    .header { display: flex; justify-content: space-between; align-items: center; max-width: 1320px; margin: 0 auto 16px auto; border-bottom: 1px solid #1f2937; padding-bottom: 12px; }
    .header h1 { font-size: 1.45rem; margin: 0; color: #60a5fa; }
    .badge { background: #1e293b; border: 1px solid #334155; padding: 6px 12px; border-radius: 20px; font-size: 0.85rem; }
    .grid { display: grid; grid-template-columns: 1.35fr 1fr; gap: 20px; max-width: 1320px; margin: auto; }
    .card { background: #111827; border: 1px solid #1f2937; border-radius: 12px; padding: 16px; box-shadow: 0 4px 20px rgba(0,0,0,0.3); }
    img.feed { width: 100%; border-radius: 8px; border: 1px solid #374151; }
    .banner { padding: 12px; border-radius: 8px; font-weight: 600; margin-bottom: 14px; text-align: center; font-size: 1rem; }
    .ok { background: #064e3b; color: #6ee7b7; border: 1px solid #059669; }
    .warn { background: #78350f; color: #fcd34d; border: 1px solid #d97706; }
    .danger { background: #7f1d1d; color: #fca5a5; border: 1px solid #ef4444; animation: blink 0.9s infinite; }
    @keyframes blink { 50% { opacity: 0.7; } }
    .kpis { display: grid; grid-template-columns: repeat(4, 1fr); gap: 10px; margin-bottom: 16px; }
    .kpi { background: #0b0f19; padding: 12px; border-radius: 8px; text-align: center; border: 1px solid #1f2937; }
    .kpi .label { font-size: 0.75rem; color: #9ca3af; text-transform: uppercase; }
    .kpi .val { font-size: 1.35rem; font-weight: 700; margin-top: 4px; color: #f9fafb; }
    table { width: 100%; border-collapse: collapse; font-size: 0.88rem; margin-bottom: 16px; }
    th, td { padding: 8px 10px; border-bottom: 1px solid #1f2937; text-align: left; }
    th { color: #9ca3af; background: #0b0f19; }
  </style>
</head>
<body>
  <div class="header">
    <div>
      <h1>Windows Desktop Station — Student Engagement & Drowsiness Tracker</h1>
      <div style="color:#9ca3af;font-size:0.85rem;margin-top:4px;">Computer Graphics & Image Processing | 468-Landmark Mesh + Lightweight 1D-CNN</div>
    </div>
    <div class="badge">Stream FPS: <strong id="fpsVal">0</strong> | <a href="/mobile" style="color:#60a5fa;text-decoration:none;">Switch to Mobile UI &rarr;</a></div>
  </div>
  <div class="grid">
    <div class="card">
      <img class="feed" src="/video_windows" alt="HD Windows Camera Feed" />
    </div>
    <div class="card">
      <div id="alertBox" class="banner ok">Initializing Windows Camera Engine...</div>
      <div class="kpis">
        <div class="kpi"><div class="label">Students</div><div id="kCount" class="val">0</div></div>
        <div class="kpi"><div class="label">Avg EAR</div><div id="kEar" class="val">0.00</div></div>
        <div class="kpi"><div class="label">Avg MAR</div><div id="kMar" class="val">0.00</div></div>
        <div class="kpi"><div class="label">Engagement</div><div id="kEi" class="val">0%</div></div>
      </div>
      <table>
        <thead><tr><th>Student</th><th>EAR</th><th>MAR</th><th>CNN Head Pose</th><th>Closed (s)</th><th>Engagement</th></tr></thead>
        <tbody id="studentRows"></tbody>
      </table>
      <canvas id="eiChart" height="165"></canvas>
    </div>
  </div>
  <script>
    const chart = new Chart(document.getElementById('eiChart').getContext('2d'), {
      type: 'line',
      data: { labels: [], datasets: [{ label: 'Class Engagement Index (%)', data: [], borderColor: '#3b82f6', backgroundColor: 'rgba(59,130,246,0.18)', fill: true, tension: 0.25, pointRadius: 0 }] },
      options: { responsive: true, animation: false, scales: { y: { min: 0, max: 100 } } }
    });
    async function updateDashboard() {
      try {
        const res = await fetch('/api/metrics');
        const data = await res.json();
        const c = data.current || {};
        const h = data.history || [];
        const students = c.students || [];
        document.getElementById('fpsVal').textContent = data.fps || 0;

        const box = document.getElementById('alertBox');
        if (c.drowsy_alert) {
          box.className = 'banner danger';
          box.textContent = 'DROWSINESS ALERT! Student eyes closed > 5.0 seconds!';
        } else if (c.yawning) {
          box.className = 'banner warn';
          box.textContent = 'FATIGUE WARNING: Yawn detected (High MAR)';
        } else if ((c.student_count || 0) > 0) {
          box.className = 'banner ok';
          box.textContent = `ACTIVE: Monitoring ${c.student_count} student(s) in real time`;
        } else {
          box.className = 'banner warn';
          box.textContent = 'No face detected in camera frame';
        }

        document.getElementById('kCount').textContent = c.student_count || 0;
        document.getElementById('kEar').textContent = (c.ear || 0).toFixed(2);
        document.getElementById('kMar').textContent = (c.mar || 0).toFixed(2);
        document.getElementById('kEi').textContent = (c.engagement_index || 0).toFixed(1) + '%';

        document.getElementById('studentRows').innerHTML = students.map(s => `
          <tr>
            <td><strong>Student #${s.id}</strong></td><td>${s.ear}</td><td>${s.mar}</td>
            <td>${s.head_state}</td><td>${s.eyes_closed_duration}s</td><td><strong>${s.engagement_index}%</strong></td>
          </tr>`).join('');

        chart.data.labels = h.slice(-80).map(x => x.time);
        chart.data.datasets[0].data = h.slice(-80).map(x => x.engagement_index);
        chart.update();
      } catch (e) {}
    }
    setInterval(updateDashboard, 600);
  </script>
</body>
</html>
"""


MOBILE_HTML = """
<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0, maximum-scale=1.0, user-scalable=no" />
  <title>Mobile Monitor | Engagement Tracker</title>
  <script src="https://cdn.jsdelivr.net/npm/chart.js"></script>
  <style>
    * { box-sizing: border-box; }
    body { font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; background: #090d16; color: #f8fafc; margin: 0; padding: 10px; }
    .topbar { display: flex; justify-content: space-between; align-items: center; margin-bottom: 8px; }
    .topbar h1 { font-size: 1.05rem; margin: 0; color: #38bdf8; }
    .sound-btn { background: #1e293b; color: #e2e8f0; border: 1px solid #475569; border-radius: 16px; padding: 5px 10px; font-size: 0.75rem; }
    .card { background: #111827; border: 1px solid #1e293b; border-radius: 12px; padding: 10px; margin-bottom: 10px; }
    img.feed { width: 100%; border-radius: 8px; display: block; }
    .banner { padding: 10px; border-radius: 8px; font-weight: 700; text-align: center; font-size: 0.9rem; margin-bottom: 10px; }
    .ok { background: #064e3b; color: #6ee7b7; }
    .warn { background: #78350f; color: #fde68a; }
    .danger { background: #991b1b; color: #fecaca; animation: pulse 0.8s infinite; }
    @keyframes pulse { 50% { opacity: 0.65; } }
    .kpis { display: grid; grid-template-columns: repeat(3, 1fr); gap: 6px; margin-bottom: 10px; }
    .kpi { background: #090d16; padding: 8px 4px; border-radius: 8px; text-align: center; border: 1px solid #1e293b; }
    .kpi .lbl { font-size: 0.68rem; color: #94a3b8; }
    .kpi .val { font-size: 1.15rem; font-weight: 700; margin-top: 2px; }
    .student-item { display: flex; justify-content: space-between; align-items: center; padding: 8px; background: #090d16; border-radius: 8px; margin-bottom: 6px; font-size: 0.82rem; border: 1px solid #1e293b; }
  </style>
</head>
<body>
  <div class="topbar">
    <h1>Mobile Live Monitor</h1>
    <button class="sound-btn" id="soundBtn" onclick="enableAudio()">Tap for Phone Alert</button>
  </div>

  <div class="card">
    <img class="feed" src="/video_mobile" alt="Fast Mobile Stream" />
  </div>

  <div id="alertBox" class="banner ok">Connecting...</div>

  <div class="kpis">
    <div class="kpi"><div class="lbl">STUDENTS</div><div id="mCount" class="val">0</div></div>
    <div class="kpi"><div class="lbl">AVG EAR</div><div id="mEar" class="val">0.00</div></div>
    <div class="kpi"><div class="lbl">ENGAGEMENT</div><div id="mEi" class="val">0%</div></div>
  </div>

  <div id="studentCards"></div>

  <div class="card">
    <canvas id="mChart" height="130"></canvas>
  </div>

  <script>
    let audioCtx = null;
    function enableAudio() {
      audioCtx = new (window.AudioContext || window.webkitAudioContext)();
      document.getElementById('soundBtn').textContent = 'Phone Alert ON';
      document.getElementById('soundBtn').style.borderColor = '#22c55e';
    }
    function beepPhone() {
      if (navigator.vibrate) navigator.vibrate([300, 150, 300]);
      if (!audioCtx) return;
      const osc = audioCtx.createOscillator();
      osc.type = 'sine';
      osc.frequency.setValueAtTime(880, audioCtx.currentTime);
      osc.connect(audioCtx.destination);
      osc.start();
      osc.stop(audioCtx.currentTime + 0.35);
    }

    const mChart = new Chart(document.getElementById('mChart').getContext('2d'), {
      type: 'line',
      data: { labels: [], datasets: [{ label: 'Engagement (%)', data: [], borderColor: '#38bdf8', backgroundColor: 'rgba(56,189,248,0.15)', fill: true, tension: 0.25, pointRadius: 0 }] },
      options: { responsive: true, animation: false, scales: { y: { min: 0, max: 100 } } }
    });

    async function pollMobile() {
      try {
        const res = await fetch('/api/metrics');
        const data = await res.json();
        const c = data.current || {};
        const h = data.history || [];
        const students = c.students || [];

        const box = document.getElementById('alertBox');
        if (c.drowsy_alert) {
          box.className = 'banner danger';
          box.textContent = 'DROWSINESS ALERT! Wake Up!';
          beepPhone();
        } else if (c.yawning) {
          box.className = 'banner warn';
          box.textContent = 'Yawn Detected (Fatigue Warning)';
        } else if ((c.student_count || 0) > 0) {
          box.className = 'banner ok';
          box.textContent = `Tracking ${c.student_count} Student(s)`;
        } else {
          box.className = 'banner warn';
          box.textContent = 'No Face Detected';
        }

        document.getElementById('mCount').textContent = c.student_count || 0;
        document.getElementById('mEar').textContent = (c.ear || 0).toFixed(2);
        document.getElementById('mEi').textContent = (c.engagement_index || 0).toFixed(0) + '%';

        document.getElementById('studentCards').innerHTML = students.map(s => `
          <div class="student-item">
            <div><strong>Student #${s.id}</strong><br><span style="color:#94a3b8">${s.head_state}</span></div>
            <div style="text-align:right"><strong>${s.engagement_index}%</strong><br><span style="color:#94a3b8">EAR ${s.ear} | ${s.eyes_closed_duration}s</span></div>
          </div>`).join('');

        mChart.data.labels = h.slice(-40).map(x => x.time);
        mChart.data.datasets[0].data = h.slice(-40).map(x => x.engagement_index);
        mChart.update();
      } catch (e) {}
    }
    setInterval(pollMobile, 700);
  </script>
</body>
</html>
"""


def camera_worker():
    global windows_frame_jpeg, mobile_frame_jpeg, latest_metrics, current_fps

    # Use DirectShow on Windows for instant webcam startup and zero frame buffer lag
    if platform.system() == "Windows":
        cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
    else:
        cap = cv2.VideoCapture(0)

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

    last_log_time = 0.0
    prev_tick = time.time()

    while True:
        ret, frame = cap.read()
        if not ret:
            time.sleep(0.2)
            cap.open(0)
            continue

        frame = cv2.flip(frame, 1)
        annotated, metrics = engine.process_frame(frame)

        # 1. Crisp 640x480 JPEG for Windows Desktop
        _, win_jpg = cv2.imencode(".jpg", annotated, [cv2.IMWRITE_JPEG_QUALITY, 75])

        # 2. Fast, lightweight 360x270 JPEG for Mobile Port-Forwarding (zero network lag)
        mobile_small = cv2.resize(annotated, (360, 270), interpolation=cv2.INTER_AREA)
        _, mob_jpg = cv2.imencode(".jpg", mobile_small, [cv2.IMWRITE_JPEG_QUALITY, 52])

        now = time.time()
        dt = now - prev_tick
        prev_tick = now
        fps = round(1.0 / dt, 1) if dt > 0 else 0.0

        with lock:
            windows_frame_jpeg = win_jpg.tobytes()
            mobile_frame_jpeg = mob_jpg.tobytes()
            latest_metrics = metrics
            current_fps = fps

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


def stream_generator(is_mobile: bool):
    interval = 0.06 if is_mobile else 0.03  # ~16 FPS mobile (smooth over tunnel), ~30 FPS Windows
    while True:
        with lock:
            frame_bytes = mobile_frame_jpeg if is_mobile else windows_frame_jpeg
        if frame_bytes is not None:
            yield (b"--frame\r\n"
                   b"Content-Type: image/jpeg\r\n\r\n" + frame_bytes + b"\r\n")
        time.sleep(interval)


@app.route("/")
@app.route("/windows")
def windows_ui():
    return render_template_string(WINDOWS_HTML)


@app.route("/mobile")
def mobile_ui():
    return render_template_string(MOBILE_HTML)


@app.route("/video_windows")
def video_windows():
    return Response(stream_generator(is_mobile=False), mimetype="multipart/x-mixed-replace; boundary=frame")


@app.route("/video_mobile")
def video_mobile():
    return Response(stream_generator(is_mobile=True), mimetype="multipart/x-mixed-replace; boundary=frame")


@app.route("/api/metrics")
def get_metrics():
    with lock:
        return jsonify({
            "current": latest_metrics,
            "history": list(history_buffer),
            "fps": current_fps
        })


if __name__ == "__main__":
    threading.Thread(target=camera_worker, daemon=True).start()
    print("\n" + "=" * 60)
    print("  WINDOWS DESKTOP URL : http://127.0.0.1:5000/windows")
    print("  MOBILE APP URL      : <Your-VSCode-Forwarded-URL>/mobile")
    print("=" * 60 + "\n")
    app.run(host="0.0.0.0", port=5000, threaded=True, use_reloader=False)