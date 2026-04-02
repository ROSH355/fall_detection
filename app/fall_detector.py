# ============================================================
#  Phase 4 — Rule-Based Fall Detector (heuristic baseline)
#  Works on RAW (unnormalized) keypoints for geometry checks.
#  Used as a secondary confirmation signal alongside LSTM.
# ============================================================
import time
import numpy as np


class FallDetector:

    def __init__(self, cooldown: float = 3.0):
        self.prev_height      = None
        self.last_fall_time   = 0
        self.cooldown         = cooldown
        # Debug state exposed for HUD
        self.debug_height     = 0.0
        self.debug_ratio      = 1.0
        self.debug_horizontal = False

    def _get_point(self, keypoints, idx):
        base = idx * 3
        return keypoints[base], keypoints[base + 1], keypoints[base + 2]

    def _body_height(self, keypoints):
        """Vertical span: nose → ankle (raw coords, camera-space)."""
        try:
            _, nose_y,  v1 = self._get_point(keypoints, 0)
            _, la_y,    v2 = self._get_point(keypoints, 27)
            _, ra_y,    v3 = self._get_point(keypoints, 28)
            if min(v1, v2, v3) < 0.4:
                return None
            return abs(max(la_y, ra_y) - nose_y)
        except Exception:
            return None

    def _is_horizontal(self, keypoints):
        """Shoulders and hips at similar Y → person is lying down."""
        try:
            _, ls_y, v1 = self._get_point(keypoints, 11)
            _, rs_y, v2 = self._get_point(keypoints, 12)
            _, lh_y, v3 = self._get_point(keypoints, 23)
            _, rh_y, v4 = self._get_point(keypoints, 24)
            if min(v1, v2, v3, v4) < 0.4:
                return False
            shoulder_avg = (ls_y + rs_y) / 2
            hip_avg      = (lh_y + rh_y) / 2
            return abs(shoulder_avg - hip_avg) < 0.12
        except Exception:
            return False

    def update(self, raw_keypoints) -> bool:
        """
        Parameters
        ----------
        raw_keypoints : (99,) array of raw (unnormalized) keypoints
                        or None if no pose detected
        Returns True on a rule-based fall event.
        """
        if raw_keypoints is None:
            self.debug_height     = 0.0
            self.debug_ratio      = 1.0
            self.debug_horizontal = False
            return False

        height = self._body_height(raw_keypoints)
        if height is None:
            return False

        self.debug_height     = height
        self.debug_horizontal = self._is_horizontal(raw_keypoints)
        fall_detected         = False

        if self.prev_height is not None:
            drop_ratio       = height / (self.prev_height + 1e-6)
            self.debug_ratio = drop_ratio
            sudden_drop      = drop_ratio < 0.75
            horizontal       = self.debug_horizontal

            if sudden_drop and horizontal:
                now = time.time()
                if now - self.last_fall_time > self.cooldown:
                    fall_detected       = True
                    self.last_fall_time = now
                    print(f"[RULE-FALL] height={height:.3f} "
                          f"ratio={drop_ratio:.2f} horizontal={horizontal}")

        self.prev_height = height
        return fall_detected
