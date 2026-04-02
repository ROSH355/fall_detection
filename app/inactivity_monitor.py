# ============================================================
#  Phase 8 — Inactivity Monitor
#  Tracks keypoint displacement after a fall.
#  If person doesn't move for N seconds → alert.
# ============================================================
import time
import numpy as np

from config import INACTIVITY_THRESHOLD_SEC, MOVEMENT_PIXEL_THRESHOLD


class InactivityMonitor:

    def __init__(self):
        self.active          = False       # True when monitoring (post-fall)
        self.start_time      = None
        self.prev_keypoints  = None
        self.alert_triggered = False

    def arm(self):
        """Call immediately after a fall is confirmed."""
        self.active          = True
        self.start_time      = time.time()
        self.prev_keypoints  = None
        self.alert_triggered = False
        print("Inactivity monitor ARMED.")

    def disarm(self):
        """Call when person resumes movement / system reset."""
        self.active          = False
        self.start_time      = None
        self.prev_keypoints  = None
        self.alert_triggered = False

    def update(self, norm_keypoints) -> bool:
        """
        Parameters
        ----------
        norm_keypoints : current normalized (99,) array or None

        Returns True when inactivity alert should fire.
        """
        if not self.active or norm_keypoints is None:
            return False

        # Measure displacement from previous frame
        if self.prev_keypoints is not None:
            displacement = np.mean(
                np.abs(norm_keypoints - self.prev_keypoints))

            if displacement > MOVEMENT_PIXEL_THRESHOLD:
                # Person moved — reset timer
                self.start_time = time.time()

        self.prev_keypoints = norm_keypoints.copy()

        # Check if threshold exceeded
        elapsed = time.time() - self.start_time
        if elapsed >= INACTIVITY_THRESHOLD_SEC and not self.alert_triggered:
            self.alert_triggered = True
            return True

        return False

    @property
    def elapsed(self) -> float:
        if self.start_time is None:
            return 0.0
        return time.time() - self.start_time
