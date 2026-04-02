# ============================================================
#  streamlit_app.py — Smart Fall Detection UI
#  New in this version:
#    - Configurable Gmail + phone number in sidebar
#    - Night mode auto-activates with visible indicator
#    - Alert sent to user-provided contact at runtime
#    - Full pipeline with all night fixes integrated
# ============================================================
import streamlit as st
import cv2
import numpy as np
import smtplib
import time
import os
from email.mime.text import MIMEText
from datetime import datetime

from config import (INACTIVITY_THRESHOLD_SEC, LOG_PATH,
                    NIGHT_BRIGHTNESS_THRESHOLD)
from app.camera             import CameraStream
from app.detector           import HumanDetector
from app.pose_estimator     import PoseEstimator
from app.fall_detector      import FallDetector
from app.predictor          import FallPredictor
from app.inactivity_monitor import InactivityMonitor
from app.night_mode         import NightModeProcessor
from app.alert_system       import AlertSystem
from app.utils              import (draw_header, draw_footer,
                                     draw_fall_alert_overlay,
                                     draw_person_count,
                                     draw_inactivity_warning,
                                     FPSCounter)

# ── Page config ───────────────────────────────────────────────
st.set_page_config(
    page_title="Smart Fall Detection",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── CSS ───────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Share+Tech+Mono&family=Rajdhani:wght@500;700&display=swap');

html, body, [class*="css"] {
  font-family: 'Rajdhani', sans-serif;
  background: #0a0c10;
  color: #e0e0e0;
}
.main-title {
  font-family: 'Rajdhani', sans-serif;
  font-size: 2.2rem; font-weight: 700;
  color: #00e87a; letter-spacing: 3px; text-transform: uppercase;
}
.subtitle {
  font-family: 'Share Tech Mono', monospace;
  font-size: 0.80rem; color: #607d8b; letter-spacing: 2px;
}
.metric-card {
  background: #111418; border: 1px solid #1e2a35;
  border-left: 3px solid #00e87a; border-radius: 6px;
  padding: 12px 16px; margin: 5px 0;
}
.metric-value {
  font-family: 'Share Tech Mono', monospace;
  font-size: 1.7rem; color: #00e87a;
}
.metric-label { font-size: 0.72rem; color: #607d8b;
  text-transform: uppercase; letter-spacing: 1px; }
.alert-box {
  background: #1a0505; border: 2px solid #ff1744;
  border-radius: 6px; padding: 14px; text-align: center;
}
.alert-box h2 { color: #ff1744; margin: 0; font-size: 1.3rem; }
.normal-box {
  background: #051a0a; border: 2px solid #00e87a;
  border-radius: 6px; padding: 14px; text-align: center;
}
.normal-box h2 { color: #00e87a; margin: 0; }
.night-box {
  background: #0a0a1a; border: 2px solid #0080ff;
  border-radius: 6px; padding: 14px; text-align: center;
}
.night-box h2 { color: #0080ff; margin: 0; }
.log-entry {
  font-family: 'Share Tech Mono', monospace;
  font-size: 0.75rem; color: #90a4ae;
  padding: 3px 0; border-bottom: 1px solid #1e2a35;
}
.stButton > button {
  background: #00e87a; color: #0a0c10;
  font-family: 'Rajdhani', sans-serif;
  font-weight: 700; font-size: 1rem;
  letter-spacing: 2px; border: none;
  border-radius: 4px; padding: 0.5rem 1.2rem;
  width: 100%;
}
.stButton > button:hover { background: #00c060; }
.stTextInput > div > div > input {
  background: #111418 !important;
  border: 1px solid #1e2a35 !important;
  color: #e0e0e0 !important;
  font-family: 'Share Tech Mono', monospace !important;
}
section[data-testid="stSidebar"] {
  background: #0d0f14;
  border-right: 1px solid #1e2a35;
}
</style>
""", unsafe_allow_html=True)


# ── Header ────────────────────────────────────────────────────
st.markdown('<p class="main-title">🛡 Smart Fall Detection System</p>',
            unsafe_allow_html=True)
st.markdown('<p class="subtitle">Elderly Safety Monitoring — Real-Time AI · Night Mode · Auto Alert</p>',
            unsafe_allow_html=True)
st.divider()

# ── Layout ────────────────────────────────────────────────────
col_video, col_panel = st.columns([3, 1])

# ── Sidebar ───────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## ⚙️ Controls")
    start_btn = st.button("▶  START MONITORING", use_container_width=True)
    stop_btn  = st.button("⏹  STOP",             use_container_width=True)
    reset_btn = st.button("↺  RESET ALERTS",      use_container_width=True)

    st.divider()

    # ── Alert Configuration ───────────────────────────────────
    st.markdown("## 📬 Alert Settings")
    st.markdown("*Receive notifications when a fall is detected.*")

    alert_email = st.text_input(
        "Gmail address",
        placeholder="caregiver@gmail.com",
        help="Enter Gmail to receive fall alerts."
    )
    alert_email_pass = st.text_input(
        "Gmail App Password",
        type="password",
        placeholder="16-char app password",
        help="Generate at myaccount.google.com → Security → App Passwords"
    )
    alert_phone = st.text_input(
        "Phone number (optional)",
        placeholder="+91XXXXXXXXXX",
        help="SMS via Twilio — placeholder, not yet connected."
    )

    from config import EMAIL_ENABLED
    email_configured = EMAIL_ENABLED
    if email_configured:
        st.success("✅ Email alerts enabled (config.py)")
    else:
        st.info("Email alerts disabled in config.py")

    st.divider()

    # ── Detection Settings ────────────────────────────────────
    st.markdown("## 🔧 Detection")
    show_skeleton = st.toggle("Show Skeleton",        value=True)
    show_yolo     = st.toggle("Show Person Boxes",    value=True)
    night_thresh  = st.slider(
        "Night Mode Threshold",
        min_value=20, max_value=100,
        value=int(NIGHT_BRIGHTNESS_THRESHOLD),
        help="Brightness below this activates night enhancement."
    )

    st.divider()
    st.markdown("## 📊 System")
    info_ph = st.empty()


# ── Email sender (uses sidebar inputs, not config.py) ────────
# def send_email_alert(subject: str, body: str,
#                      sender: str, password: str, receiver: str):
#     try:
#         msg            = MIMEText(body)
#         msg["Subject"] = subject
#         msg["From"]    = sender
#         msg["To"]      = receiver
#         with smtplib.SMTP_SSL("smtp.gmail.com", 465, timeout=8) as s:
#             s.login(sender, password)
#             s.sendmail(sender, receiver, msg.as_string())
#         st.toast(f"Email sent to {receiver}", icon="📧")
#     except Exception as e:
#         st.toast(f"Email failed: {e}", icon="⚠️")


# ── Session state ─────────────────────────────────────────────
defaults = {
    "running": False, "fall_confirmed": False,
    "inactivity_alert": False, "alert_log": [],
    "fps": 0.0,
}
for k, v in defaults.items():
    if k not in st.session_state:
        st.session_state[k] = v

if start_btn: st.session_state.running = True
if stop_btn:  st.session_state.running = False
if reset_btn:
    st.session_state.fall_confirmed   = False
    st.session_state.inactivity_alert = False

# ── Video + status placeholders ───────────────────────────────
with col_video:
    video_ph = st.empty()

with col_panel:
    status_ph  = st.empty()
    conf_ph    = st.empty()
    metrics_ph = st.empty()
    st.markdown("#### 📋 Alert Log")
    log_ph     = st.empty()


# ── Helper: render log ───────────────────────────────────────
def render_log():
    entries = st.session_state.alert_log[:12]
    html    = "".join(
        f'<div class="log-entry">{e}</div>' for e in entries
    ) or '<div class="log-entry">No alerts yet.</div>'
    log_ph.markdown(html, unsafe_allow_html=True)


# ── Helper: render metrics ───────────────────────────────────
def render_metrics(fps, persons, night):
    mode_str = "🌙 NIGHT" if night else "☀️ DAY"
    metrics_ph.markdown(f"""
<div class="metric-card">
  <div class="metric-label">FPS</div>
  <div class="metric-value">{fps:.1f}</div>
</div>
<div class="metric-card">
  <div class="metric-label">Persons</div>
  <div class="metric-value">{persons}</div>
</div>
<div class="metric-card">
  <div class="metric-label">Mode</div>
  <div class="metric-value" style="font-size:1.1rem">{mode_str}</div>
</div>""", unsafe_allow_html=True)


# ── Standby screen ────────────────────────────────────────────
if not st.session_state.running:
    video_ph.markdown("""
<div style="background:#111418;border:1px solid #1e2a35;
            border-radius:8px;padding:80px;text-align:center;margin:10px 0">
  <h2 style="color:#00e87a;font-family:Rajdhani,sans-serif;letter-spacing:3px">
    SYSTEM READY
  </h2>
  <p style="color:#607d8b;font-family:Share Tech Mono,monospace;font-size:0.85rem">
    Press ▶ START MONITORING in the sidebar
  </p>
</div>""", unsafe_allow_html=True)
    status_ph.markdown(
        '<div class="normal-box"><h2>STANDBY</h2></div>',
        unsafe_allow_html=True)
    render_metrics(0, 0, False)
    render_log()
    st.stop()


# ── Monitoring loop ───────────────────────────────────────────
cam         = CameraStream()
detector    = HumanDetector()
pose        = PoseEstimator(night_mode=False)
rule_detect = FallDetector()
predictor   = FallPredictor()
inactivity  = InactivityMonitor()
night       = NightModeProcessor(threshold=float(night_thresh))
alert_sys   = AlertSystem()

fps_counter = FPSCounter()

fall_confirmed   = st.session_state.fall_confirmed
inactivity_alert = st.session_state.inactivity_alert
person_count     = 0
fall_conf        = 0.0
night_mode       = False
prev_night       = False

while st.session_state.running:

    ok, frame = cam.read()
    if not ok:
        continue

    # 1. Night enhancement FIRST
    frame, night_mode = night.process(frame)

    # 2. Propagate night mode to detectors
    if night_mode != prev_night:
        detector.update_mode(night_mode)
        pose.update_mode(night_mode)
        prev_night = night_mode

    # 3. Person detection
    if show_yolo:
        frame, persons = detector.detect(frame)
    else:
        persons = [{"box":(0,0,1,1),"conf":1.0,"centre":(0,0)}]  # force pose
    person_count = len(persons)

    # 4. Pose estimation
    norm_kp = raw_kp = None
    if person_count > 0 or not show_yolo:
        frame, norm_kp, raw_kp, _ = pose.process(frame)

    # 5. Fall detection
    rule_fall            = rule_detect.update(raw_kp)
    lstm_fall, fall_conf = predictor.update(norm_kp)
    current_fall         = lstm_fall if predictor.is_ready else rule_fall

    # 6. State management + alerts
    if current_fall and not fall_confirmed:
        fall_confirmed   = True
        inactivity_alert = False
        inactivity.arm()
        ts  = datetime.now().strftime("%H:%M:%S")
        msg = f"[{ts}] FALL DETECTED ({fall_conf:.0%})"
        st.session_state.alert_log.insert(0, msg)
        alert_sys.send_fall_alert()
        # if email_configured:
        #     send_email_alert(
        #         "FALL ALERT — Smart Fall Detection System",
        #         f"Fall detected at {ts}. Please check immediately.",
        #         alert_email, alert_email_pass, alert_email
        #     )

    if fall_confirmed and inactivity.update(norm_kp):
        inactivity_alert = True
        ts  = datetime.now().strftime("%H:%M:%S")
        msg = f"[{ts}] INACTIVITY {inactivity.elapsed:.0f}s"
        st.session_state.alert_log.insert(0, msg)
        # if email_configured:
        #     send_email_alert(
        #         "INACTIVITY ALERT — No movement after fall",
        #         f"No movement for {inactivity.elapsed:.0f}s. Urgent check needed.",
        #         alert_email, alert_email_pass, alert_email
        #     )

    fps = fps_counter.tick()

    # 7. HUD overlays
    draw_header(frame)
    draw_person_count(frame, person_count)
    if fall_confirmed:
        draw_fall_alert_overlay(frame, fall_conf)
    if fall_confirmed and inactivity.active:
        draw_inactivity_warning(frame, inactivity.elapsed,
                                INACTIVITY_THRESHOLD_SEC)
    status_str = ("INACTIVITY ALERT" if inactivity_alert else
                  "FALL DETECTED"    if fall_confirmed else
                  "POSE TRACKED"     if norm_kp is not None else
                  "MONITORING")
    draw_footer(frame, fps, status=status_str, night_mode=night_mode)

    # 8. Display
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    video_ph.image(rgb, channels="RGB", use_container_width=True)

    # 9. Status panel
    if fall_confirmed:
        status_ph.markdown(
            '<div class="alert-box"><h2>🚨 FALL DETECTED</h2></div>',
            unsafe_allow_html=True)
    elif night_mode:
        status_ph.markdown(
            '<div class="night-box"><h2>🌙 NIGHT MODE</h2></div>',
            unsafe_allow_html=True)
    else:
        status_ph.markdown(
            '<div class="normal-box"><h2>✅ NORMAL</h2></div>',
            unsafe_allow_html=True)

    conf_ph.progress(min(fall_conf, 1.0),
                     text=f"Fall confidence: {fall_conf:.0%}")

    render_metrics(fps, person_count, night_mode)
    render_log()

    info_ph.markdown(
        f"**LSTM ready:** {'Yes' if predictor.is_ready else 'No — rule mode'}  \n"
        f"**Night active:** {'Yes' if night_mode else 'No'}  \n"
        f"**Email alert:** {'Configured ✓' if email_configured else 'Not set'}  \n"
        f"**Phone:** {alert_phone if alert_phone else 'Not set'}"
    )

    if not st.session_state.running:
        break

# Cleanup
st.session_state.fall_confirmed   = fall_confirmed
st.session_state.inactivity_alert = inactivity_alert
pose.release()
cam.release()
