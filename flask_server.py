import threading
import time
from collections import deque
from datetime import datetime

import cv2
from flask import Flask, Response, jsonify

from vision_engine import EngagementTrackerEngine

app = Flask(__name__)
engine = EngagementTrackerEngine(ear_threshold=0.22, mar_threshold=0.65, drowsy_seconds=5.0)

latest_frame_jpeg: bytes | None = None
latest_metrics: dict = {}
history_buffer = deque(maxlen=600)  # Stores up to 10 minutes at 1 sample/sec
lock = threading.Lock()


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

        frame = cv2.flip(frame, 1)  # Mirror view for natural laptop ergonomics
        annotated, metrics = engine.process_frame(frame)

        _, jpeg = cv2.imencode(".jpg", annotated, [cv2.IMWRITE_JPEG_QUALITY, 80])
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


def generate_mjpeg():
    while True:
        with lock:
            frame_bytes = latest_frame_jpeg
        if frame_bytes is not None:
            yield (b"--frame\r\n"
                   b"Content-Type: image/jpeg\r\n\r\n" + frame_bytes + b"\r\n")
        time.sleep(0.03)


@app.route("/video_feed")
def video_feed():
    return Response(generate_mjpeg(), mimetype="multipart/x-mixed-replace; boundary=frame")


@app.route("/api/metrics")
def get_metrics():
    with lock:
        return jsonify({
            "current": latest_metrics,
            "history": list(history_buffer)
        })


if __name__ == "__main__":
    t = threading.Thread(target=camera_worker, daemon=True)
    t.start()
    app.run(host="127.0.0.1", port=5000, threaded=True, use_reloader=False)