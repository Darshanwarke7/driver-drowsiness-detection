# Driver Drowsiness Detection System

Real-time drowsiness detection using OpenCV + MediaPipe FaceMesh.
Combines Eye Aspect Ratio (blink/microsleep), Mouth Aspect Ratio (yawning),
Head Pose Estimation (nodding off), and PERCLOS (the actual NHTSA-researched
drowsiness metric) into a single fused alert system — not just a single
threshold triggering a beep.

## Setup

```bash
cd drowsiness_detection
python -m venv venv
venv\Scripts\activate        # Windows
# source venv/bin/activate   # Mac/Linux

pip install -r requirements.txt
python app.py
```

Open **http://127.0.0.1:5000** in your browser. Allow webcam access if prompted
(the webcam is captured server-side by OpenCV, not the browser — the browser
just displays the MJPEG stream and plays the alarm).

## How it works

1. **Calibration (first 3 seconds)** — establishes your personal baseline EAR
   and head pitch, since eye shape / camera angle / glasses vary per person.
   Hardcoded thresholds are why most tutorial versions false-alarm constantly.
2. **EAR (Eye Aspect Ratio)** — tracked per frame; sustained closure (~0.5s)
   flags a microsleep. Short closures are counted as normal blinks.
3. **MAR (Mouth Aspect Ratio)** — sustained mouth opening flags a yawn.
4. **Head Pose (solvePnP)** — detects head nodding/dropping that EAR alone
   would miss (e.g., eyes technically open but head lolling).
5. **PERCLOS** — rolling 30-second window of % time eyes are closed. This is
   the metric actually used in real drowsiness research, not just a raw
   blink counter.
6. **State machine** — AWAKE → WARNING → ALERT, requiring *sustained* evidence
   across multiple signals, not a single noisy frame.
7. Every yawn and alert is logged to SQLite (`data/drowsiness.db`) with
   timestamp, EAR/MAR/PERCLOS values — visible live in the dashboard table.

## Project structure

```
drowsiness_detection/
├── app.py                 # Flask app, camera thread, state machine
├── utils/
│   ├── ear_mar.py          # EAR / MAR calculations
│   ├── head_pose.py        # solvePnP head pose estimation
│   └── database.py         # SQLite logging
├── templates/index.html    # Dashboard
├── static/style.css        # Dark charcoal + lime UI
├── static/script.js        # Polling, Web Audio alarm, event table
└── data/drowsiness.db      # Created automatically on first run
```

## Interview talking points

- **Why MediaPipe over dlib**: no external `.dat` model file, faster
  inference, 468 landmarks with iris refinement vs dlib's 68 points.
- **Why calibration matters**: fixed EAR thresholds fail across different
  eye shapes/camera setups — this is the #1 flaw in tutorial versions.
- **Why PERCLOS**: it's the actual metric used in NHTSA/AAA drowsiness
  research, not an invented threshold — shows you looked past the first
  GitHub repo you found.
- **Why multi-signal fusion**: EAR alone gives false positives (someone
  looking down to check mirrors) and false negatives (head nodding with
  eyes technically open). Combining EAR + MAR + head pose + PERCLOS with a
  state machine requiring sustained evidence is what makes it production-viable
  rather than a demo.

## Where to take it next (edge deployment)

Since your Pothole Detection project already runs YOLOv8 + TensorRT on a
Raspberry Pi, the natural extension here:

- Swap the browser beep for a **physical buzzer/vibration motor** via GPIO.
- Replace MediaPipe (CPU-heavy for the full mesh) with a lighter blink-only
  model, or run MediaPipe Tasks' lightweight face landmarker for edge.
- Add **IR camera + CLAHE contrast enhancement** for night driving — this is
  when drowsiness detection actually matters most, and daylight-only demos
  miss this entirely.
- Add a **Telegram bot alert** (same pattern as your Job Radar) so a fleet
  manager or family member gets notified on sustained ALERT state.
- Swap SQLite for a lightweight time-series log if you want to chart
  drowsiness trends across many sessions/days.

## Notes

- Requires a working webcam accessible to OpenCV (`cv2.VideoCapture(0)`).
- Runs entirely locally — no external API calls, no cost, fits your free-stack
  pattern.
- If detection feels too sensitive/loose, tune the constants at the top of
  `app.py` (`EYE_CLOSED_RATIO`, `MAR_THRESHOLD`, `HEAD_PITCH_DEVIATION`, etc.)
  rather than the calibration logic itself.
