# ============================================================
#  detector.py — YOLOv8n person detection
#  NIGHT FIX: confidence 0.15 in night mode (was 0.20, still
#  missed persons at 23.9 brightness after contrast-first fix)
# ============================================================
from ultralytics import YOLO
import cv2
import numpy as np

CONF_DAY   = 0.45
CONF_NIGHT = 0.15   # very low — enhanced frames still imperfect


class HumanDetector:

    def __init__(self, model_path: str = "yolov8n.pt"):
        print("Loading YOLOv8n ...")
        self.model       = YOLO(model_path)
        self._night_mode = False
        print("YOLOv8n loaded.")

    def update_mode(self, night_mode: bool):
        if night_mode != self._night_mode:
            self._night_mode = night_mode
            label = "NIGHT" if night_mode else "DAY"
            conf  = CONF_NIGHT if night_mode else CONF_DAY
            print(f"[Detector] {label} mode — conf threshold {conf}")

    def detect(self, frame: np.ndarray) -> tuple[np.ndarray, list[dict]]:
        conf    = CONF_NIGHT if self._night_mode else CONF_DAY
        results = self.model(
            frame, classes=[0], conf=conf, verbose=False)[0]

        persons = []
        for box in results.boxes:
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            c  = float(box.conf[0])
            cx = (x1 + x2) // 2
            cy = (y1 + y2) // 2
            persons.append({"box": (x1,y1,x2,y2),
                             "conf": c, "centre": (cx,cy)})
            self._draw_box(frame, x1, y1, x2, y2, c)

        return frame, persons

    def _draw_box(self, frame, x1, y1, x2, y2, conf):
        color = (0, 240, 255) if self._night_mode else (0, 220, 110)
        thick = 2
        cv2.rectangle(frame, (x1,y1), (x2,y2), color, thick, cv2.LINE_AA)

        # Corner accents
        arm = 18
        for pts in [
            ((x1,y1+arm),(x1,y1),(x1+arm,y1)),
            ((x2-arm,y1),(x2,y1),(x2,y1+arm)),
            ((x1,y2-arm),(x1,y2),(x1+arm,y2)),
            ((x2-arm,y2),(x2,y2),(x2,y2-arm)),
        ]:
            cv2.line(frame,pts[0],pts[1],color,3,cv2.LINE_AA)
            cv2.line(frame,pts[1],pts[2],color,3,cv2.LINE_AA)

        label = f" PERSON {conf:.0%} "
        (lw,lh),_ = cv2.getTextSize(label,cv2.FONT_HERSHEY_SIMPLEX,0.52,1)
        cv2.rectangle(frame,(x1,y1-lh-10),(x1+lw,y1),color,-1)
        cv2.putText(frame,label,(x1,y1-4),
                    cv2.FONT_HERSHEY_SIMPLEX,0.52,(10,10,10),1,cv2.LINE_AA)
        cv2.circle(frame,((x1+x2)//2,(y1+y2)//2),4,color,-1,cv2.LINE_AA)
