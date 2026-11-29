import socket
import time
import pandas as pd
import requests
import streamlit as st


def get_local_ip() -> str:
    """Detects the laptop's local Wi-Fi IP so mobile devices on the same network can load the stream."""
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.connect(("8.8.8.8", 80))
        ip = s.getsockname()[0]
        s.close()
        return ip
    except Exception:
        return "127.0.0.1"


HOST_IP = get_local_ip()
FLASK_URL = f"http://{HOST_IP}:5000"

st.set_page_config(
    page_title="Real-Time Student Engagement & Drowsiness Tracker",
    layout="wide"
)

st.title("Real-Time Student Engagement & Drowsiness Tracker")
st.caption(
    f"Computer Graphics & Image Processing | Multi-Face 468-Landmark Mesh + Lightweight 1D-CNN Head Pose  "
    f"|  Mobile Access: http://{HOST_IP}:8501"
)

col_video, col_stats = st.columns([1.2, 1])

with col_video:
    st.subheader("Live Smart-Classroom Feed (Multi-Face 3D Mesh)")
    st.markdown(
        f'<img src="{FLASK_URL}/video_feed" width="100%" style="border-radius:10px; border:2px solid #333;" />',
        unsafe_allow_html=True
    )

with col_stats:
    st.subheader("Class-Wide & Individual Telemetry")
    alert_placeholder = st.empty()
    m1, m2, m3 = st.columns(3)
    count_metric = m1.empty()
    ear_metric = m2.empty()
    ei_metric = m3.empty()

    st.subheader("Individual Student Status")
    students_table = st.empty()

    st.subheader("Class Average Engagement Index Over Time (%)")
    chart_placeholder = st.empty()

while True:
    try:
        resp = requests.get(f"{FLASK_URL}/api/metrics", timeout=1.5).json()
        curr = resp.get("current", {})
        hist = resp.get("history", [])

        if curr:
            students = curr.get("students", [])
            drowsy_students = [f"Student #{s['id']}" for s in students if s.get("drowsy_alert")]

            if drowsy_students:
                alert_placeholder.error(
                    f"DROWSINESS DETECTED: {', '.join(drowsy_students)} had eyes closed > 5.0s!"
                )
            elif curr.get("yawning"):
                alert_placeholder.warning("FATIGUE WARNING: Yawn detected in class (High MAR)")
            elif curr.get("student_count", 0) > 0:
                alert_placeholder.success(f"ACTIVE: Monitoring {curr.get('student_count')} student(s)")
            else:
                alert_placeholder.info("Waiting for students to appear in camera frame...")

            count_metric.metric("Students Tracked", f"{curr.get('student_count', 0)}")
            ear_metric.metric("Avg Eye Ratio (EAR)", f"{curr.get('ear', 0):.2f}")
            ei_metric.metric("Class Engagement", f"{curr.get('engagement_index', 0):.1f}%")

            if students:
                s_df = pd.DataFrame([
                    {
                        "Student": f"Student #{s['id']}",
                        "EAR": s["ear"],
                        "MAR": s["mar"],
                        "CNN Head Pose": s["head_state"],
                        "Eyes Closed (s)": s["eyes_closed_duration"],
                        "Engagement (%)": s["engagement_index"],
                    }
                    for s in students
                ])
                students_table.dataframe(s_df, use_container_width=True, hide_index=True)
            else:
                students_table.empty()

        if len(hist) > 1:
            df = pd.DataFrame(hist).set_index("time")
            chart_placeholder.line_chart(df[["engagement_index"]], height=220)

    except requests.exceptions.RequestException:
        alert_placeholder.warning(f"Waiting for Flask Vision Daemon at {FLASK_URL}...")

    time.sleep(1.0)