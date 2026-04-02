# Smart Elderly Fall Detection System

Real-time AI safety monitoring using YOLOv8 + MediaPipe + PyTorch LSTM.

## Quick Start

```bash
# 1. Create virtual environment
python -m venv venv
.\venv\Scripts\Activate.ps1   # Windows PowerShell

# 2. Install dependencies
pip install -r requirements.txt

# 3. Run OpenCV app (Phases 1-10)
python main.py

# 4. Run Streamlit app (Phase 11)
streamlit run streamlit_app.py
```

## Controls
- `Q` — Quit
- `R` — Reset fall state

## Training Your Own Model (Phases 5 & 6)

```bash
# Step 1: Place UR Fall dataset in dataset_raw/
# Step 2: Generate sequences
python tools/generate_sequences.py

# Step 3: Train LSTM
python tools/train_fall_model.py
```

## Project Structure

```
smart_fall_detection/
├── app/
│   ├── camera.py            # Phase 1 — Webcam
│   ├── detector.py          # Phase 2 — YOLOv8 person detection
│   ├── pose_estimator.py    # Phase 3 — MediaPipe + normalization
│   ├── fall_detector.py     # Phase 4 — Rule-based heuristic
│   ├── predictor.py         # Phase 7 — LSTM + temporal smoothing
│   ├── inactivity_monitor.py# Phase 8 — Inactivity detection
│   ├── night_mode.py        # Phase 9 — Night mode enhancement
│   ├── alert_system.py      # Phase 10 — Console + email alerts
│   └── utils.py             # HUD overlays
├── tools/
│   ├── generate_sequences.py# Phase 5 — Dataset preparation
│   └── train_fall_model.py  # Phase 6 — LSTM training
├── models/                  # Saved model weights
├── dataset/                 # Generated sequences
│   ├── fall/
│   └── normal/
├── logs/                    # Alert logs
├── config.py                # Global settings
├── main.py                  # OpenCV app (Phases 1-10)
├── streamlit_app.py         # Web UI (Phase 11)
└── requirements.txt
```

## Expected Behaviour

| Scenario            | Output          |
|---------------------|-----------------|
| Standing / sitting  | NORMAL          |
| Close to camera     | NORMAL          |
| Face only visible   | IGNORED         |
| Real fall           | FALL DETECTED   |
| No movement 5s      | INACTIVITY ALERT|
| Dark room           | NIGHT MODE ON   |
