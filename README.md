# Real-Time Student Engagement & Drowsiness Tracker

A Computer Graphics & Image Processing (CGIP) mini-project that monitors student attention in real time using facial landmark geometry and a lightweight 1D Convolutional Neural Network (CNN).

## Features
- **Multi-Student Tracking:** Detects up to 4 students simultaneously with full 468-point 3D face mesh overlays.
- **Drowsiness Detection (5-Second Alarm):** Computes Eye Aspect Ratio (EAR) and triggers an 880 Hz audio alert if eyes remain closed for > 5 seconds.
- **Fatigue / Yawn Detection:** Tracks Mouth Aspect Ratio (MAR) to flag yawning.
- **3D Head Pose + Lightweight 1D CNN:** Uses `cv2.solvePnP` and a temporal 1D CNN to classify `Looking at Screen`, `Distracted`, or `Nodding Off`.
- **Live Analytics Dashboard:** Plots real-time Engagement Index (%) over time using Streamlit and Flask.

## How to Run
1. Install dependencies: `pip install -r requirements.txt`
2. Start the camera & Flask engine: `python flask_server.py`
3. Start the Streamlit dashboard: `python -m streamlit run dashboard.py`