# ============================================================
#  pose_estimator.py — MediaPipe with night mode adaptation
#  Night: detection/presence/tracking confidence → 0.20
#         visibility draw threshold → 0.10
#         min visible joints → 5
# ============================================================
import cv2
import mediapipe as mp
import numpy as np
import urllib.request
import os

BaseOptions           = mp.tasks.BaseOptions
PoseLandmarker        = mp.tasks.vision.PoseLandmarker
PoseLandmarkerOptions = mp.tasks.vision.PoseLandmarkerOptions
VisionRunningMode     = mp.tasks.vision.RunningMode

KEYPOINT_INDICES = {
    "nose":11, "left_shoulder":11, "right_shoulder":12,
    "left_hip":23, "right_hip":24,
    "left_knee":25, "right_knee":26,
    "left_ankle":27, "right_ankle":28,
}
# Corrected KEYPOINT_INDICES (nose was wrong above, fix below)
KEYPOINT_INDICES = {
    "nose"          : 0,
    "left_shoulder" : 11,
    "right_shoulder": 12,
    "left_hip"      : 23,
    "right_hip"     : 24,
    "left_knee"     : 25,
    "right_knee"    : 26,
    "left_ankle"    : 27,
    "right_ankle"   : 28,
}

POSE_CONNECTIONS = [
    (0,1),(1,2),(2,3),(3,7),(0,4),(4,5),(5,6),(6,8),
    (9,10),(11,12),(11,13),(13,15),(15,17),(15,19),(15,21),
    (17,19),(12,14),(14,16),(16,18),(16,20),(16,22),(18,20),
    (11,23),(12,24),(23,24),(23,25),(24,26),(25,27),(26,28),
    (27,29),(28,30),(29,31),(30,32),(27,31),(28,32)
]

MODEL_PATH = "pose_landmarker_lite.task"


def download_model():
    if not os.path.exists(MODEL_PATH):
        print("Downloading MediaPipe pose model (~3 MB)...")
        url = (
            "https://storage.googleapis.com/mediapipe-models/"
            "pose_landmarker/pose_landmarker_lite/float16/latest/"
            "pose_landmarker_lite.task"
        )
        urllib.request.urlretrieve(url, MODEL_PATH)
        print("Model downloaded.")


def normalize_keypoints(raw_kp: np.ndarray,
                         night_mode: bool = False) -> np.ndarray | None:
    kp          = raw_kp.reshape(33, 3).copy()
    vis_thresh  = 0.15 if night_mode else 0.35
    min_visible = 5    if night_mode else 8

    if np.sum(kp[:, 2] > vis_thresh) < min_visible:
        return None

    hip_mid      = (kp[23,:2] + kp[24,:2]) / 2.0
    shoulder_mid = (kp[11,:2] + kp[12,:2]) / 2.0
    torso_len    = np.linalg.norm(shoulder_mid - hip_mid)
    if torso_len < 1e-4:
        return None

    kp[:,0] = (kp[:,0] - hip_mid[0]) / torso_len
    kp[:,1] = (kp[:,1] - hip_mid[1]) / torso_len
    return kp.flatten().astype(np.float32)


class PoseEstimator:

    def __init__(self, night_mode: bool = False):
        download_model()
        self._night_mode = night_mode
        self.landmarker  = self._build(night_mode)
        print(f"PoseEstimator loaded [{'NIGHT' if night_mode else 'DAY'} mode]")

    def _build(self, night_mode: bool) -> PoseLandmarker:
        # Night: absolute minimum thresholds MediaPipe accepts
        c = 0.20 if night_mode else 0.50
        opts = PoseLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=MODEL_PATH),
            running_mode=VisionRunningMode.IMAGE,
            num_poses=1,
            min_pose_detection_confidence=c,
            min_pose_presence_confidence=c,
            min_tracking_confidence=c,
        )
        return PoseLandmarker.create_from_options(opts)

    def update_mode(self, night_mode: bool):
        if night_mode != self._night_mode:
            self._night_mode = night_mode
            self.landmarker.close()
            self.landmarker = self._build(night_mode)
            print(f"[PoseEstimator] → {'NIGHT' if night_mode else 'DAY'} mode")

    def process(self, frame: np.ndarray):
        rgb      = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        result   = self.landmarker.detect(mp_image)

        if not result.pose_landmarks or len(result.pose_landmarks) == 0:
            self._draw_no_pose(frame)
            return frame, None, None, None

        landmarks = result.pose_landmarks[0]
        raw_kp    = np.array([[lm.x, lm.y, lm.visibility]
                               for lm in landmarks],
                              dtype=np.float32).flatten()
        norm_kp   = normalize_keypoints(raw_kp, self._night_mode)

        self._draw_skeleton(frame, landmarks)
        self._draw_key_joints(frame, landmarks)
        return frame, norm_kp, raw_kp, landmarks

    def _vt(self):
        return 0.10 if self._night_mode else 0.35

    def _draw_skeleton(self, frame, landmarks):
        h, w   = frame.shape[:2]
        vt     = self._vt()
        color  = (0, 255, 255) if self._night_mode else (0, 180, 255)
        thick  = 3             if self._night_mode else 2

        for a, b in POSE_CONNECTIONS:
            if a >= len(landmarks) or b >= len(landmarks): continue
            la, lb = landmarks[a], landmarks[b]
            if la.visibility < vt or lb.visibility < vt: continue
            pa = (int(la.x*w), int(la.y*h))
            pb = (int(lb.x*w), int(lb.y*h))
            cv2.line(frame, pa, pb, color, thick, cv2.LINE_AA)

        for lm in landmarks:
            if lm.visibility < vt: continue
            cx, cy = int(lm.x*w), int(lm.y*h)
            cv2.circle(frame,(cx,cy),4,(0,255,120),-1,cv2.LINE_AA)

    def _draw_key_joints(self, frame, landmarks):
        h, w = frame.shape[:2]
        vt   = self._vt()
        r    = 10 if self._night_mode else 7

        for name, idx in KEYPOINT_INDICES.items():
            if idx >= len(landmarks): continue
            lm = landmarks[idx]
            if lm.visibility < vt: continue
            cx, cy = int(lm.x*w), int(lm.y*h)
            cv2.circle(frame,(cx,cy),r,(0,255,140),2,cv2.LINE_AA)
            cv2.circle(frame,(cx,cy),3,(255,255,255),-1,cv2.LINE_AA)

    def _draw_no_pose(self, frame):
        h, w = frame.shape[:2]
        msg  = ("NIGHT: stand back so full body is visible"
                if self._night_mode else
                "NO POSE — stand in full view")
        cv2.putText(frame, msg, (20, h//2),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.60,
                    (0,80,255), 1, cv2.LINE_AA)

    def release(self):
        self.landmarker.close()
