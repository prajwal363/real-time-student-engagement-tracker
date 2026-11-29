import os
import platform
import subprocess
import tempfile
import threading
import time
import wave
from collections import deque

import cv2
import mediapipe as mp
import numpy as np
from scipy.spatial import distance as dist

from head_pose_cnn import LightweightHeadPoseCNN


class AlarmPlayer:
    """Generates and plays a loud 880 Hz alarm tone without needing external audio files."""
    def __init__(self):
        self.is_playing = False
        self.wav_path = os.path.join(tempfile.gettempdir(), "drowsiness_alarm.wav")
        self._generate_beep_wav()

    def _generate_beep_wav(self):
        sample_rate = 44100
        duration = 0.8
        freq = 880.0
        t = np.linspace(0, duration, int(sample_rate * duration), endpoint=False)
        waveform = 0.7 * np.sin(2 * np.pi * freq * t) + 0.3 * np.sin(2 * np.pi * 1100.0 * t)
        audio_int16 = np.int16(waveform * 32767)
        with wave.open(self.wav_path, "w") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(sample_rate)
            wf.writeframes(audio_int16.tobytes())

    def trigger(self):
        if self.is_playing:
            return
        threading.Thread(target=self._play_sound, daemon=True).start()

    def _play_sound(self):
        self.is_playing = True
        try:
            system = platform.system()
            if system == "Windows":
                import winsound
                winsound.PlaySound(self.wav_path, winsound.SND_FILENAME)
            elif system == "Darwin":
                subprocess.run(["afplay", self.wav_path], check=False)
            else:
                subprocess.run(["aplay", "-q", self.wav_path], check=False)
        except Exception:
            print("\a", end="", flush=True)
        finally:
            self.is_playing = False


class StudentTrackState:
    """Stores independent temporal buffers and timers for each tracked student."""
    def __init__(self, student_id: int, centroid: tuple[float, float]):
        self.student_id = student_id
        self.centroid = centroid
        self.last_seen = time.time()
        self.feature_window = deque(maxlen=15)
        self.eye_closed_start: float | None = None
        self.ema_engagement: float = 85.0
        self.cached_head_state: str = "Looking at Screen"
        self.frame_counter: int = 0


class EngagementTrackerEngine:
    LEFT_EYE_IDX = [33, 160, 158, 133, 153, 144]
    RIGHT_EYE_IDX = [362, 385, 387, 263, 373, 380]
    MOUTH_IDX = [78, 81, 13, 311, 308, 402, 14, 178]

    # Full-face structural mesh lines (forehead, cheeks, jawline, nose bridge) for fast CG rendering
    FACE_GRID_PAIRS = [
        (10, 151), (151, 9), (9, 8), (8, 168), (168, 6), (6, 197), (197, 195), (195, 5), (5, 4), (4, 1), (1, 152),
        (234, 93), (93, 132), (132, 58), (58, 172), (172, 136), (136, 150), (150, 149), (149, 176), (176, 148), (148, 152),
        (454, 323), (323, 361), (361, 288), (288, 397), (397, 365), (365, 379), (379, 378), (378, 400), (400, 377), (377, 152),
        (10, 338), (338, 297), (297, 332), (332, 284), (284, 251), (251, 389), (389, 356), (356, 454),
        (10, 109), (109, 67), (67, 103), (103, 54), (54, 21), (21, 162), (162, 127), (127, 234),
        (234, 1), (454, 1), (10, 33), (10, 263), (152, 61), (152, 291)
    ]

    FACE_3D_MODEL = np.array([
        (0.0, 0.0, 0.0),          # Nose tip (1)
        (0.0, -330.0, -65.0),     # Chin (152)
        (-225.0, 170.0, -135.0),  # Left eye left corner (33)
        (225.0, 170.0, -135.0),   # Right eye right corner (263)
        (-150.0, -150.0, -125.0), # Left mouth corner (61)
        (150.0, -150.0, -125.0)   # Right mouth corner (291)
    ], dtype=np.float64)
    PNP_LANDMARK_IDS = [1, 152, 33, 263, 61, 291]

    def __init__(self, ear_threshold: float = 0.22, mar_threshold: float = 0.65,
                 drowsy_seconds: float = 5.0, max_faces: int = 3):
        self.ear_threshold = ear_threshold
        self.mar_threshold = mar_threshold
        self.drowsy_seconds = drowsy_seconds

        self.mp_face_mesh = mp.solutions.face_mesh
        self.mp_drawing = mp.solutions.drawing_utils

        self.contour_spec = self.mp_drawing.DrawingSpec(
            color=(0, 255, 180), thickness=1, circle_radius=0
        )

        # refine_landmarks=False boosts speed by ~40% while keeping all 468 landmarks
        self.face_mesh = self.mp_face_mesh.FaceMesh(
            max_num_faces=max_faces,
            refine_landmarks=False,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5
        )
        self.cnn_model = LightweightHeadPoseCNN()
        self.alarm = AlarmPlayer()

        self.tracks: dict[int, StudentTrackState] = {}
        self.next_student_id = 1

    @staticmethod
    def compute_ear(pts: np.ndarray) -> float:
        v1 = dist.euclidean(pts[1], pts[5])
        v2 = dist.euclidean(pts[2], pts[4])
        h = dist.euclidean(pts[0], pts[3])
        return (v1 + v2) / (2.0 * h + 1e-6)

    @staticmethod
    def compute_mar(pts: np.ndarray) -> float:
        v1 = dist.euclidean(pts[1], pts[7])
        v2 = dist.euclidean(pts[2], pts[6])
        v3 = dist.euclidean(pts[3], pts[5])
        h = dist.euclidean(pts[0], pts[4])
        return (v1 + v2 + v3) / (2.0 * h + 1e-6)

    def estimate_head_pose(self, landmarks, img_w: int, img_h: int):
        image_2d = np.array([
            (landmarks[idx].x * img_w, landmarks[idx].y * img_h)
            for idx in self.PNP_LANDMARK_IDS
        ], dtype=np.float64)

        focal_length = float(img_w)
        cam_matrix = np.array([
            [focal_length, 0, img_w / 2.0],
            [0, focal_length, img_h / 2.0],
            [0, 0, 1.0]
        ], dtype=np.float64)
        dist_coeffs = np.zeros((4, 1))

        _, rot_vec, trans_vec = cv2.solvePnP(
            self.FACE_3D_MODEL, image_2d, cam_matrix, dist_coeffs,
            flags=cv2.SOLVEPNP_ITERATIVE
        )
        rmat, _ = cv2.Rodrigues(rot_vec)
        angles, _, _, _, _, _ = cv2.RQDecomp3x3(rmat)
        pitch, yaw, roll = angles[0], angles[1], angles[2]

        nose_end_3d = np.array([(0.0, 0.0, 350.0)])
        nose_end_2d, _ = cv2.projectPoints(
            nose_end_3d, rot_vec, trans_vec, cam_matrix, dist_coeffs
        )
        p1 = (int(image_2d[0][0]), int(image_2d[0][1]))
        p2 = (int(nose_end_2d[0][0][0]), int(nose_end_2d[0][0][1]))
        return pitch, yaw, roll, p1, p2

    def _match_student_track(self, nose_xy: tuple[float, float], now: float,
                             used_ids: set[int]) -> StudentTrackState:
        best_id = None
        best_dist = 130.0

        for sid, track in self.tracks.items():
            if sid in used_ids:
                continue
            d = dist.euclidean(nose_xy, track.centroid)
            if d < best_dist:
                best_dist = d
                best_id = sid

        if best_id is not None:
            track = self.tracks[best_id]
            track.centroid = nose_xy
            track.last_seen = now
            used_ids.add(best_id)
            return track

        new_id = self.next_student_id
        self.next_student_id += 1
        track = StudentTrackState(new_id, nose_xy)
        self.tracks[new_id] = track
        used_ids.add(new_id)
        return track

    def draw_fast_full_face_mesh(self, frame: np.ndarray, face_landmarks, w: int, h: int):
        """Draws full-face oval, eyebrows, and structural 3D facial grid at high FPS."""
        self.mp_drawing.draw_landmarks(
            image=frame,
            landmark_list=face_landmarks,
            connections=self.mp_face_mesh.FACEMESH_CONTOURS,
            landmark_drawing_spec=None,
            connection_drawing_spec=self.contour_spec,
        )
        lm = face_landmarks.landmark
        for i1, i2 in self.FACE_GRID_PAIRS:
            p1 = (int(lm[i1].x * w), int(lm[i1].y * h))
            p2 = (int(lm[i2].x * w), int(lm[i2].y * h))
            cv2.line(frame, p1, p2, (160, 210, 255), 1)

    def process_frame(self, frame: np.ndarray) -> tuple[np.ndarray, dict]:
        h, w, _ = frame.shape
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = self.face_mesh.process(rgb)

        now = time.time()
        self.tracks = {
            sid: tr for sid, tr in self.tracks.items()
            if (now - tr.last_seen) < 1.5
        }

        if not results.multi_face_landmarks:
            cv2.putText(frame, "NO STUDENTS DETECTED", (20, 45),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.85, (0, 0, 255), 2)
            return frame, {
                "timestamp": now,
                "face_detected": False,
                "student_count": 0,
                "students": [],
                "ear": 0.0,
                "mar": 0.0,
                "pitch": 0.0,
                "yaw": 0.0,
                "eyes_closed_duration": 0.0,
                "drowsy_alert": False,
                "yawning": False,
                "head_state": "No Face",
                "engagement_index": 0.0,
            }

        used_ids: set[int] = set()
        students_data = []
        any_drowsy = False
        any_yawning = False
        drowsy_names = []

        for face_landmarks in results.multi_face_landmarks:
            lm = face_landmarks.landmark
            nose_xy = (lm[1].x * w, lm[1].y * h)
            track = self._match_student_track(nose_xy, now, used_ids)
            track.frame_counter += 1

            # Fast full-face overlay
            self.draw_fast_full_face_mesh(frame, face_landmarks, w, h)

            left_eye = np.array([(lm[i].x * w, lm[i].y * h) for i in self.LEFT_EYE_IDX])
            right_eye = np.array([(lm[i].x * w, lm[i].y * h) for i in self.RIGHT_EYE_IDX])
            mouth = np.array([(lm[i].x * w, lm[i].y * h) for i in self.MOUTH_IDX])

            ear = (self.compute_ear(left_eye) + self.compute_ear(right_eye)) / 2.0
            mar = self.compute_mar(mouth)
            pitch, yaw, roll, nose_p1, nose_p2 = self.estimate_head_pose(lm, w, h)

            # Run CNN every 3rd frame to eliminate lag while preserving temporal accuracy
            track.feature_window.append([pitch, yaw, roll, ear, mar, lm[1].y])
            if len(track.feature_window) == 15:
                if track.frame_counter % 3 == 0:
                    track.cached_head_state, _ = self.cnn_model.predict_state(
                        np.array(track.feature_window)
                    )
                head_state = track.cached_head_state
            else:
                head_state = "Looking at Screen" if abs(yaw) < 20 and pitch < 18 else "Distracted"

            if ear < self.ear_threshold:
                if track.eye_closed_start is None:
                    track.eye_closed_start = now
                closed_dur = now - track.eye_closed_start
            else:
                track.eye_closed_start = None
                closed_dur = 0.0

            drowsy_alert = closed_dur > self.drowsy_seconds
            yawning = mar > self.mar_threshold

            if drowsy_alert:
                any_drowsy = True
                drowsy_names.append(f"Student #{track.student_id}")
            if yawning:
                any_yawning = True

            eye_score = 0.0 if drowsy_alert else (0.3 if ear < self.ear_threshold else 1.0)
            pose_score = 1.0 if head_state == "Looking at Screen" else (0.45 if head_state == "Distracted" else 0.1)
            yawn_score = 0.3 if yawning else 1.0
            raw_ei = 100.0 * (0.45 * eye_score + 0.35 * pose_score + 0.20 * yawn_score)
            track.ema_engagement = 0.85 * track.ema_engagement + 0.15 * raw_ei

            xs = [int(p.x * w) for p in lm[::4]]
            ys = [int(p.y * h) for p in lm[::4]]
            x1, y1, x2, y2 = max(0, min(xs)), max(0, min(ys)), min(w, max(xs)), min(h, max(ys))

            box_color = (0, 0, 255) if drowsy_alert else (0, 255, 180)
            eye_color = (0, 0, 255) if ear < self.ear_threshold else (0, 255, 0)
            mouth_color = (0, 165, 255) if yawning else (255, 220, 0)

            cv2.rectangle(frame, (x1, y1), (x2, y2), box_color, 2)
            cv2.polylines(frame, [left_eye.astype(np.int32)], True, eye_color, 2)
            cv2.polylines(frame, [right_eye.astype(np.int32)], True, eye_color, 2)
            cv2.polylines(frame, [mouth.astype(np.int32)], True, mouth_color, 2)
            cv2.arrowedLine(frame, nose_p1, nose_p2, (0, 80, 255), 3, tipLength=0.2)

            tag_y = max(25, y1 - 10)
            cv2.putText(
                frame,
                f"S#{track.student_id} | EI:{track.ema_engagement:.0f}% | {head_state}",
                (x1, tag_y), cv2.FONT_HERSHEY_SIMPLEX, 0.52, box_color, 2
            )
            if closed_dur > 0.2:
                cv2.putText(
                    frame,
                    f"Closed: {closed_dur:.1f}s/{self.drowsy_seconds:.0f}s",
                    (x1, min(h - 10, y2 + 18)), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (0, 165, 255), 2
                )

            students_data.append({
                "id": track.student_id,
                "ear": round(float(ear), 3),
                "mar": round(float(mar), 3),
                "pitch": round(float(pitch), 1),
                "yaw": round(float(yaw), 1),
                "eyes_closed_duration": round(float(closed_dur), 2),
                "drowsy_alert": drowsy_alert,
                "yawning": yawning,
                "head_state": head_state,
                "engagement_index": round(float(track.ema_engagement), 1),
            })

        students_data.sort(key=lambda s: s["id"])

        if any_drowsy:
            self.alarm.trigger()
            cv2.rectangle(frame, (10, h - 65), (w - 10, h - 15), (0, 0, 220), -1)
            cv2.putText(
                frame,
                f"DROWSINESS ALERT: {', '.join(drowsy_names)}!",
                (20, h - 30), cv2.FONT_HERSHEY_SIMPLEX, 0.80, (255, 255, 255), 2
            )

        avg_ei = float(np.mean([s["engagement_index"] for s in students_data]))
        avg_ear = float(np.mean([s["ear"] for s in students_data]))
        avg_mar = float(np.mean([s["mar"] for s in students_data]))
        max_closed = max(s["eyes_closed_duration"] for s in students_data)

        cv2.putText(
            frame,
            f"Students: {len(students_data)} | Avg EI: {avg_ei:.1f}%",
            (15, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2
        )

        return frame, {
            "timestamp": now,
            "face_detected": True,
            "student_count": len(students_data),
            "students": students_data,
            "ear": round(avg_ear, 3),
            "mar": round(avg_mar, 3),
            "pitch": students_data[0]["pitch"],
            "yaw": students_data[0]["yaw"],
            "eyes_closed_duration": round(max_closed, 2),
            "drowsy_alert": any_drowsy,
            "yawning": any_yawning,
            "head_state": f"{len(students_data)} Active",
            "engagement_index": round(avg_ei, 1),
        }