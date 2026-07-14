"""
Driver Drowsiness Detection System
-----------------------------------
Flask + OpenCV + MediaPipe FaceMesh
EAR (blink) + MAR (yawn) + Head Pose (solvePnP) + PERCLOS scoring
Auto-calibration, SQLite event logging, live dashboard.

Run: python app.py
Open: http://127.0.0.1:5000
"""
import atexit
import threading
import time
from collections import deque

import cv2
import mediapipe as mp
from flask import Flask, Response, jsonify, render_template, request

from utils.ear_mar import average_ear, mouth_aspect_ratio
from utils.head_pose import estimate_head_pose
from utils.database import init_db, log_event, start_session, end_session, get_recent_events, get_sessions

app = Flask(__name__)

# ---------------------------------------------------------------------------
# Tunable constants
# ---------------------------------------------------------------------------
CALIBRATION_SECONDS = 3
EYE_CLOSED_RATIO = 0.78          # closed_threshold = baseline_ear * this
MICROSLEEP_CONSEC_FRAMES = 15    # ~0.5s @ 30fps -> counts as microsleep
MAR_THRESHOLD = 0.60
YAWN_CONSEC_FRAMES = 15
HEAD_PITCH_DEVIATION = 18.0      # degrees from baseline considered a "nod"
HEAD_DROP_CONSEC_FRAMES = 20
PERCLOS_WINDOW_SECONDS = 30
YAWN_FREQ_WARNING = 3            # yawns within window -> warning
YAWN_FREQ_WINDOW_SECONDS = 300

mp_face_mesh = mp.solutions.face_mesh

lock = threading.Lock()
state = {
    "calibrating": True,
    "calibration_start": None,
    "calibration_ear_samples": [],
    "calibration_pitch_samples": [],
    "baseline_ear": None,
    "baseline_pitch": None,
    "closed_threshold": None,

    "ear": 0.0, "left_ear": 0.0, "right_ear": 0.0, "mar": 0.0,
    "pitch": 0.0, "yaw": 0.0, "roll": 0.0,
    "perclos": 0.0,

    "eye_closed_frames": 0,
    "mouth_open_frames": 0,
    "head_drop_frames": 0,

    "blink_count": 0,
    "yawn_count": 0,
    "yawn_timestamps": deque(),

    "alert_level": "CALIBRATING",  # CALIBRATING, AWAKE, WARNING, ALERT
    "total_alerts": 0,
    "face_detected": False,
    "fps": 0.0,
}

perclos_window = deque()  # (timestamp, is_closed)
session_id = None


def reset_calibration():
    with lock:
        state["calibrating"] = True
        state["calibration_start"] = time.time()
        state["calibration_ear_samples"] = []
        state["calibration_pitch_samples"] = []
        state["baseline_ear"] = None
        state["baseline_pitch"] = None
        state["closed_threshold"] = None
        state["alert_level"] = "CALIBRATING"


def process_frame(frame, landmarks, w, h):
    ear, left_ear, right_ear = average_ear(landmarks, w, h)
    mar = mouth_aspect_ratio(landmarks, w, h)
    pitch, yaw, roll = estimate_head_pose(landmarks, w, h)
    now = time.time()

    with lock:
        # ---------------- Calibration phase ----------------
        if state["calibrating"]:
            if state["calibration_start"] is None:
                state["calibration_start"] = now
            state["calibration_ear_samples"].append(ear)
            state["calibration_pitch_samples"].append(pitch)

            if now - state["calibration_start"] >= CALIBRATION_SECONDS:
                samples = state["calibration_ear_samples"]
                pitch_samples = state["calibration_pitch_samples"]
                baseline_ear = sum(samples) / len(samples)
                baseline_pitch = sum(pitch_samples) / len(pitch_samples)
                state["baseline_ear"] = baseline_ear
                state["baseline_pitch"] = baseline_pitch
                state["closed_threshold"] = baseline_ear * EYE_CLOSED_RATIO
                state["calibrating"] = False
                state["alert_level"] = "AWAKE"
            state["ear"], state["left_ear"], state["right_ear"] = ear, left_ear, right_ear
            state["mar"] = mar
            state["pitch"], state["yaw"], state["roll"] = pitch, yaw, roll
            state["face_detected"] = True
            return

        state["ear"], state["left_ear"], state["right_ear"] = ear, left_ear, right_ear
        state["mar"] = mar
        state["pitch"], state["yaw"], state["roll"] = pitch, yaw, roll
        state["face_detected"] = True

        closed_threshold = state["closed_threshold"]
        baseline_pitch = state["baseline_pitch"]

        # ---------------- Eye closure / microsleep ----------------
        is_closed = ear < closed_threshold
        if is_closed:
            state["eye_closed_frames"] += 1
        else:
            if 2 <= state["eye_closed_frames"] < MICROSLEEP_CONSEC_FRAMES:
                state["blink_count"] += 1
            state["eye_closed_frames"] = 0

        perclos_window.append((now, is_closed))
        while perclos_window and now - perclos_window[0][0] > PERCLOS_WINDOW_SECONDS:
            perclos_window.popleft()
        closed_count = sum(1 for _, c in perclos_window if c)
        state["perclos"] = closed_count / len(perclos_window) if perclos_window else 0.0

        # ---------------- Yawning ----------------
        if mar > MAR_THRESHOLD:
            state["mouth_open_frames"] += 1
        else:
            if state["mouth_open_frames"] >= YAWN_CONSEC_FRAMES:
                state["yawn_count"] += 1
                state["yawn_timestamps"].append(now)
                log_event("YAWN", ear=ear, mar=mar, perclos=state["perclos"])
            state["mouth_open_frames"] = 0

        while state["yawn_timestamps"] and now - state["yawn_timestamps"][0] > YAWN_FREQ_WINDOW_SECONDS:
            state["yawn_timestamps"].popleft()

        # ---------------- Head pose drop ----------------
        pitch_deviation = abs(pitch - baseline_pitch)
        if pitch_deviation > HEAD_PITCH_DEVIATION:
            state["head_drop_frames"] += 1
        else:
            state["head_drop_frames"] = 0

        # ---------------- Alert state machine ----------------
        microsleep = state["eye_closed_frames"] >= MICROSLEEP_CONSEC_FRAMES
        head_drop = state["head_drop_frames"] >= HEAD_DROP_CONSEC_FRAMES
        high_perclos = state["perclos"] > 0.40
        moderate_perclos = state["perclos"] > 0.20
        frequent_yawns = len(state["yawn_timestamps"]) >= YAWN_FREQ_WARNING

        previous_level = state["alert_level"]

        if microsleep or head_drop or high_perclos:
            new_level = "ALERT"
        elif moderate_perclos or frequent_yawns:
            new_level = "WARNING"
        else:
            new_level = "AWAKE"

        state["alert_level"] = new_level

        if new_level == "ALERT" and previous_level != "ALERT":
            state["total_alerts"] += 1
            reason = "MICROSLEEP" if microsleep else ("HEAD_DROP" if head_drop else "HIGH_PERCLOS")
            log_event(reason, ear=ear, mar=mar, perclos=state["perclos"])


class VideoStream:
    def __init__(self):
        self.cap = cv2.VideoCapture(0)
        self.face_mesh = mp_face_mesh.FaceMesh(
            max_num_faces=1, refine_landmarks=True,
            min_detection_confidence=0.5, min_tracking_confidence=0.5
        )
        self.frame = None
        self.running = True
        self._frame_times = deque(maxlen=30)
        self.thread = threading.Thread(target=self._update, daemon=True)
        self.thread.start()

    def _update(self):
        while self.running:
            ok, frame = self.cap.read()
            if not ok:
                time.sleep(0.05)
                continue
            frame = cv2.flip(frame, 1)
            h, w = frame.shape[:2]
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            results = self.face_mesh.process(rgb)

            if results.multi_face_landmarks:
                landmarks = results.multi_face_landmarks[0].landmark
                process_frame(frame, landmarks, w, h)
                self._draw_overlay(frame, landmarks, w, h)
            else:
                with lock:
                    state["face_detected"] = False

            self._frame_times.append(time.time())
            if len(self._frame_times) >= 2:
                span = self._frame_times[-1] - self._frame_times[0]
                fps = (len(self._frame_times) - 1) / span if span > 0 else 0
                with lock:
                    state["fps"] = round(fps, 1)

            self.frame = frame

    def _draw_overlay(self, frame, landmarks, w, h):
        color_map = {"CALIBRATING": (0, 200, 255), "AWAKE": (0, 255, 0),
                     "WARNING": (0, 165, 255), "ALERT": (0, 0, 255)}
        with lock:
            level = state["alert_level"]
            ear, mar = state["ear"], state["mar"]
        color = color_map.get(level, (255, 255, 255))
        cv2.putText(frame, f"EAR: {ear:.2f}  MAR: {mar:.2f}", (15, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (198, 241, 53), 2)
        cv2.putText(frame, level, (15, 65), cv2.FONT_HERSHEY_SIMPLEX, 0.9, color, 2)
        if level == "ALERT":
            cv2.rectangle(frame, (0, 0), (w - 1, h - 1), (0, 0, 255), 8)

    def get_jpeg(self):
        if self.frame is None:
            return None
        ok, buf = cv2.imencode(".jpg", self.frame)
        return buf.tobytes() if ok else None

    def stop(self):
        self.running = False
        self.cap.release()


video_stream = None


def get_stream():
    global video_stream
    if video_stream is None:
        video_stream = VideoStream()
    return video_stream


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/video_feed")
def video_feed():
    def generate():
        stream = get_stream()
        while True:
            jpeg = stream.get_jpeg()
            if jpeg:
                yield (b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + jpeg + b"\r\n")
            time.sleep(0.03)
    return Response(generate(), mimetype="multipart/x-mixed-replace; boundary=frame")


@app.route("/status")
def status():
    with lock:
        snapshot = {k: v for k, v in state.items()
                    if k not in ("calibration_ear_samples", "calibration_pitch_samples", "yawn_timestamps")}
        snapshot["yawn_count_recent"] = len(state["yawn_timestamps"])
    return jsonify(snapshot)


@app.route("/calibrate", methods=["POST"])
def calibrate():
    reset_calibration()
    return jsonify({"status": "recalibrating"})


@app.route("/history")
def history():
    return jsonify({
        "events": get_recent_events(50),
        "sessions": get_sessions(10),
    })


def _shutdown():
    global video_stream, session_id
    if video_stream:
        video_stream.stop()
    if session_id is not None:
        end_session(session_id, state["total_alerts"], state["yawn_count"])


atexit.register(_shutdown)


if __name__ == "__main__":
    init_db()
    session_id = start_session()
    reset_calibration()
    get_stream()  # start camera thread immediately
    app.run(debug=False, threaded=True, host="0.0.0.0", port=5000)
