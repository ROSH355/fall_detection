# ============================================================
#  Smart Elderly Fall Detection — Global Configuration
# ============================================================

# Camera
CAMERA_INDEX = 0
FRAME_WIDTH  = 1280
FRAME_HEIGHT = 720
FPS_TARGET   = 30

# Display
WINDOW_TITLE = "Smart Fall Detection System — Live Monitor"
FONT_SCALE   = 0.65
FONT_COLOR   = (255, 255, 255)
ACCENT_COLOR = (0, 200, 100)
WARN_COLOR   = (0, 100, 255)
DANGER_COLOR = (0, 0, 220)

# Paths
MODEL_PATH   = "models/fall_lstm.pt"
LOG_PATH     = "logs/alerts.log"

# LSTM Prediction
SEQUENCE_LENGTH    = 30      # frames per prediction window
SMOOTHING_WINDOW   = 10      # majority-vote buffer size
FALL_CONF_THRESHOLD = 0.75   # softmax confidence to accept FALL
MIN_VISIBLE_JOINTS = 10      # ignore frames with fewer visible joints

# Inactivity
INACTIVITY_THRESHOLD_SEC = 5.0   # seconds without movement → alert
MOVEMENT_PIXEL_THRESHOLD = 0.015  # normalised displacement to count as movement

# Night mode
NIGHT_BRIGHTNESS_THRESHOLD = 60   # mean pixel value below this → night mode

# Alerts
ALERT_COOLDOWN_SEC = 15     # minimum gap between consecutive alerts

# Email (optional — fill in to enable)
EMAIL_ENABLED  = True

EMAIL_SENDER   = "roshiniram35555@gmail.com"
EMAIL_PASSWORD = "hltoqvfcbyewbihe"   # REMOVE SPACES
EMAIL_RECEIVER = "jovishacurlie@gmail.com"
SMTP_PORT = 465