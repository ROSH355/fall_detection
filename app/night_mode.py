# ============================================================
#  night_mode.py — Complete rewrite for reliable dark detection
#
#  ROOT CAUSE of PERSONS=0 at brightness 23.9/255:
#    Previous pipeline produced a washed-out grey frame.
#    YOLOv8 needs contrast between person and background.
#    Gamma alone at 3.8 pushes everything to white → no edges.
#
#  NEW STRATEGY — contrast-first, not brightness-first:
#    1. CLAHE first  → maximise local contrast BEFORE brightening
#    2. Gamma lift   → brighten while edges already separated
#    3. Contrast stretch (convertScaleAbs)
#    4. Sharpening   → crisp edges for YOLO anchor matching
#    NO Gaussian blur — it kills the edges YOLO needs
# ============================================================
import cv2
import numpy as np
from collections import deque
from config import NIGHT_BRIGHTNESS_THRESHOLD


def get_brightness(frame: np.ndarray) -> float:
    """Mean of HSV-V channel — perceptually accurate."""
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    return float(np.mean(hsv[:, :, 2]))


def enhance_for_detection(frame: np.ndarray,
                           brightness: float) -> np.ndarray:
    """
    Contrast-first pipeline that produces frames YOLO and
    MediaPipe can detect people in at < 60/255 brightness.

    Step 1 — CLAHE on LAB L-channel (contrast before brightening)
    Step 2 — Gamma lift (tuned per brightness tier)
    Step 3 — convertScaleAbs (final contrast + brightness stretch)
    Step 4 — Unsharp mask (edge sharpening for YOLO anchors)
    """
    # ── Step 1: CLAHE — separate person from background FIRST ─
    clip  = 4.0 if brightness < 20 else 3.0
    lab     = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    clahe   = cv2.createCLAHE(clipLimit=clip, tileGridSize=(8, 8))
    l       = clahe.apply(l)
    frame   = cv2.cvtColor(cv2.merge([l, a, b]), cv2.COLOR_LAB2BGR)

    # ── Step 2: Gamma lift ────────────────────────────────────
    if brightness < 15:
        gamma = 4.5
    elif brightness < 25:
        gamma = 3.5      # your case: 23.9 → gamma 3.5
    elif brightness < 40:
        gamma = 2.8
    elif brightness < 60:
        gamma = 2.0
    else:
        gamma = 1.5

    inv_g = 1.0 / gamma
    lut   = np.array(
        [((i / 255.0) ** inv_g) * 255 for i in range(256)],
        dtype=np.uint8
    )
    frame = cv2.LUT(frame, lut)

    # ── Step 3: Linear stretch ───────────────────────────────
    if brightness < 20:
        alpha, beta = 1.6, 20
    elif brightness < 40:
        alpha, beta = 1.4, 15
    else:
        alpha, beta = 1.2, 10
    frame = cv2.convertScaleAbs(frame, alpha=alpha, beta=beta)

    # ── Step 4: Unsharp mask — sharpens edges for YOLO ───────
    blurred = cv2.GaussianBlur(frame, (0, 0), sigmaX=1.5)
    frame   = cv2.addWeighted(frame, 1.8, blurred, -0.8, 0)

    return frame


class NightModeProcessor:

    def __init__(self,
                 threshold:   float = NIGHT_BRIGHTNESS_THRESHOLD,
                 hysteresis:  float = 10.0,
                 history_len: int   = 15):

        self.threshold_on  = threshold
        self.threshold_off = threshold + hysteresis
        self._history      = deque(maxlen=history_len)
        self.night_mode    = False
        self.brightness    = 128.0

        print(f"NightModeProcessor ready "
              f"[ON<{self.threshold_on} | OFF>{self.threshold_off}]")

    def process(self, frame: np.ndarray) -> tuple[np.ndarray, bool]:
        self.brightness = get_brightness(frame)
        self._history.append(self.brightness)
        avg = float(np.mean(self._history))

        if not self.night_mode and avg < self.threshold_on:
            self.night_mode = True
            print(f"[NightMode] ON  brightness={avg:.1f}")
        elif self.night_mode and avg > self.threshold_off:
            self.night_mode = False
            print(f"[NightMode] OFF brightness={avg:.1f}")

        if self.night_mode:
            frame = enhance_for_detection(frame, avg)

        self._draw_overlay(frame, avg)
        return frame, self.night_mode

    def _draw_overlay(self, frame: np.ndarray, avg: float):
        h, w   = frame.shape[:2]
        px, py = w - 230, h - 115

        overlay = frame.copy()
        cv2.rectangle(overlay, (px, py), (w - 8, h - 48),
                      (10, 10, 14), -1)
        cv2.addWeighted(overlay, 0.82, frame, 0.18, 0, frame)

        border = (0, 120, 255) if self.night_mode else (50, 50, 55)
        cv2.rectangle(frame, (px, py), (w - 8, h - 48), border, 1)

        title     = "NIGHT MODE: ON " if self.night_mode else "NIGHT MODE: OFF"
        title_col = (0, 200, 255)     if self.night_mode else (100, 100, 100)
        cv2.putText(frame, title, (px + 8, py + 18),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.50, title_col, 1, cv2.LINE_AA)
        cv2.putText(frame, f"  Brightness: {avg:.1f} / 255",
                    (px + 4, py + 36),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.38,
                    (160, 160, 160), 1, cv2.LINE_AA)

        bx, by = px + 8, py + 50
        bar_w  = 210
        filled = int((avg / 255.0) * bar_w)
        cv2.rectangle(frame, (bx, by), (bx + bar_w, by + 10),
                      (30, 30, 30), -1)
        col = ((0, 80, 220)  if avg < self.threshold_on else
               (0, 165, 255) if avg < self.threshold_off else
               (0, 190, 80))
        cv2.rectangle(frame, (bx, by),
                      (bx + max(filled, 2), by + 10), col, -1)
        tick_x = bx + int((self.threshold_on / 255.0) * bar_w)
        cv2.line(frame, (tick_x, by - 3), (tick_x, by + 13),
                 (255, 255, 255), 1)
