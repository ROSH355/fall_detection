# ============================================================
#  HUD Utilities — overlays, FPS, status panels
#  All phases combined
# ============================================================
import cv2
import time
import numpy as np


class FPSCounter:
    def __init__(self, smoothing: int = 30):
        self._times     = []
        self._smoothing = smoothing

    def tick(self) -> float:
        now = time.time()
        self._times.append(now)
        if len(self._times) > self._smoothing:
            self._times.pop(0)
        if len(self._times) < 2:
            return 0.0
        return (len(self._times) - 1) / (self._times[-1] - self._times[0])


def draw_header(frame, title: str = "SMART FALL DETECTION SYSTEM"):
    h, w = frame.shape[:2]
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, 0), (w, 54), (15, 15, 20), -1)
    cv2.addWeighted(overlay, 0.78, frame, 0.22, 0, frame)
    cv2.line(frame, (0, 54), (w, 54), (0, 200, 100), 2)
    cv2.circle(frame, (32, 27), 12, (0, 200, 100), -1)
    cv2.circle(frame, (32, 27), 12, (255, 255, 255), 1)
    cv2.putText(frame, title,
                (56, 35), cv2.FONT_HERSHEY_DUPLEX,
                0.72, (255, 255, 255), 1, cv2.LINE_AA)


def draw_footer(frame, fps: float, status: str = "MONITORING",
                night_mode: bool = False):
    h, w = frame.shape[:2]
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, h - 40), (w, h), (15, 15, 20), -1)
    cv2.addWeighted(overlay, 0.78, frame, 0.22, 0, frame)
    cv2.line(frame, (0, h - 40), (w, h - 40), (0, 200, 100), 1)
    left  = f"  FPS: {fps:5.1f}"
    right = f"RES: {w}x{h}  |  {status}  "
    if night_mode:
        right = "NIGHT MODE  |  " + right
    cv2.putText(frame, left,
                (8, h - 13), cv2.FONT_HERSHEY_SIMPLEX,
                0.50, (180, 180, 180), 1, cv2.LINE_AA)
    cv2.putText(frame, right,
                (w - 420, h - 13), cv2.FONT_HERSHEY_SIMPLEX,
                0.50, (180, 180, 180), 1, cv2.LINE_AA)


def draw_status_pill(frame, text: str, color: tuple, x: int, y: int):
    (tw, th), _ = cv2.getTextSize(
        text, cv2.FONT_HERSHEY_SIMPLEX, 0.58, 1)
    pad = 10
    cv2.rectangle(frame,
                  (x - pad, y - th - pad),
                  (x + tw + pad, y + pad),
                  color, -1, cv2.LINE_AA)
    cv2.rectangle(frame,
                  (x - pad, y - th - pad),
                  (x + tw + pad, y + pad),
                  (255, 255, 255), 1, cv2.LINE_AA)
    cv2.putText(frame, text,
                (x, y), cv2.FONT_HERSHEY_SIMPLEX,
                0.58, (255, 255, 255), 1, cv2.LINE_AA)


def draw_person_count(frame, count: int):
    color = (0, 200, 100) if count > 0 else (80, 80, 90)
    cv2.putText(frame, f"  PERSONS DETECTED: {count}",
                (12, 82), cv2.FONT_HERSHEY_SIMPLEX,
                0.60, color, 1, cv2.LINE_AA)
    h, w = frame.shape[:2]
    cv2.line(frame, (0, 90), (w, 90), (40, 40, 45), 1)


def draw_fall_alert_overlay(frame, conf: float):
    h, w = frame.shape[:2]
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, 0), (w, h), (0, 0, 180), -1)
    cv2.addWeighted(overlay, 0.18, frame, 0.82, 0, frame)
    text  = "FALL DETECTED"
    scale = 2.0
    thick = 3
    (tw, th), _ = cv2.getTextSize(
        text, cv2.FONT_HERSHEY_DUPLEX, scale, thick)
    cx = (w - tw) // 2
    cy = h // 2
    cv2.putText(frame, text, (cx + 3, cy + 3),
                cv2.FONT_HERSHEY_DUPLEX, scale,
                (0, 0, 80), thick + 2, cv2.LINE_AA)
    cv2.putText(frame, text, (cx, cy),
                cv2.FONT_HERSHEY_DUPLEX, scale,
                (0, 60, 255), thick, cv2.LINE_AA)
    bar_w = int(conf * 400)
    cv2.rectangle(frame, (cx, cy + 30), (cx + 400, cy + 48),
                  (40, 40, 40), -1)
    cv2.rectangle(frame, (cx, cy + 30), (cx + bar_w, cy + 48),
                  (0, 60, 255), -1)
    cv2.putText(frame, f"Confidence: {conf:.0%}",
                (cx, cy + 68),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                (255, 255, 255), 1, cv2.LINE_AA)


def draw_inactivity_warning(frame, elapsed: float, threshold: float):
    h, w  = frame.shape[:2]
    ratio = min(elapsed / threshold, 1.0)
    bar_w = int(ratio * 300)
    cv2.rectangle(frame, (10, h - 100), (320, h - 50),
                  (10, 10, 10), -1)
    cv2.rectangle(frame, (10, h - 100), (320, h - 50),
                  (0, 100, 255), 1)
    cv2.putText(frame, f"No movement: {elapsed:.1f}s",
                (18, h - 78),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                (0, 180, 255), 1, cv2.LINE_AA)
    cv2.rectangle(frame, (18, h - 68), (310, h - 58),
                  (40, 40, 40), -1)
    bar_color = (0, 60, 255) if ratio > 0.8 else (0, 180, 255)
    cv2.rectangle(frame, (18, h - 68), (18 + bar_w, h - 58),
                  bar_color, -1)


def draw_keypoint_debug(frame, keypoints):
    from app.pose_estimator import KEYPOINT_INDICES
    if keypoints is None:
        return
    h, w    = frame.shape[:2]
    panel_w = 210
    overlay = frame.copy()
    cv2.rectangle(overlay, (w - panel_w, 95),
                  (w, 95 + 28 * 10 + 16), (12, 12, 18), -1)
    cv2.addWeighted(overlay, 0.78, frame, 0.22, 0, frame)
    cv2.line(frame, (w - panel_w, 95), (w, 95), (0, 180, 255), 1)
    kp = keypoints.reshape(33, 3)
    cv2.putText(frame, "  KEYPOINTS",
                (w - panel_w + 6, 113),
                cv2.FONT_HERSHEY_SIMPLEX, 0.46,
                (0, 180, 255), 1)
    for i, (name, idx) in enumerate(KEYPOINT_INDICES.items()):
        x, y, v = kp[idx]
        color   = (0, 220, 110) if v > 0.5 else (80, 80, 80)
        cv2.putText(frame,
                    f"  {name[:14]:<14} {x:.2f},{y:.2f}",
                    (w - panel_w + 4, 133 + i * 22),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.38, color, 1)


def draw_rule_debug(frame, fall_detector):
    h, w    = frame.shape[:2]
    panel_h = 110
    x0      = 12
    y0      = h - 55 - panel_h
    overlay = frame.copy()
    cv2.rectangle(overlay, (x0, y0), (x0 + 290, y0 + panel_h),
                  (12, 12, 18), -1)
    cv2.addWeighted(overlay, 0.78, frame, 0.22, 0, frame)
    cv2.rectangle(frame, (x0, y0), (x0 + 290, y0 + panel_h),
                  (0, 180, 255), 1)
    cv2.putText(frame, "RULE-BASED DEBUG",
                (x0 + 6, y0 + 18),
                cv2.FONT_HERSHEY_SIMPLEX, 0.48,
                (0, 180, 255), 1, cv2.LINE_AA)
    h_col  = (0, 220, 110)
    r_col  = (0, 60, 255) if fall_detector.debug_ratio < 0.75 else (0, 220, 110)
    hz_col = (0, 60, 255) if fall_detector.debug_horizontal else (0, 220, 110)
    cv2.putText(frame,
                f"  Body height : {fall_detector.debug_height:.3f}",
                (x0 + 4, y0 + 42),
                cv2.FONT_HERSHEY_SIMPLEX, 0.44, h_col, 1)
    cv2.putText(frame,
                f"  Drop ratio  : {fall_detector.debug_ratio:.2f}"
                f"{'  [DROP!]' if fall_detector.debug_ratio < 0.75 else ''}",
                (x0 + 4, y0 + 64),
                cv2.FONT_HERSHEY_SIMPLEX, 0.44, r_col, 1)
    cv2.putText(frame,
                f"  Horizontal  : "
                f"{'YES [LYING]' if fall_detector.debug_horizontal else 'NO'}",
                (x0 + 4, y0 + 86),
                cv2.FONT_HERSHEY_SIMPLEX, 0.44, hz_col, 1)
