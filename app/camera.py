# ============================================================
#  camera.py — WebCam with exposure/gain hints for dark rooms
# ============================================================
import cv2
from config import CAMERA_INDEX, FRAME_WIDTH, FRAME_HEIGHT


class CameraStream:

    def __init__(self):
        self.cap = cv2.VideoCapture(CAMERA_INDEX)
        if not self.cap.isOpened():
            raise RuntimeError(
                f"Cannot open camera at index {CAMERA_INDEX}.")

        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH,  FRAME_WIDTH)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_HEIGHT)
        self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

        # Allow webcam auto-exposure to run fully in dark rooms.
        # Setting CAP_PROP_AUTO_EXPOSURE=0.75 enables auto on most
        # DirectShow / V4L2 drivers (value meaning is driver-specific).
        # This prevents the camera from locking exposure to a bright
        # reference and underexposing the actual dark scene.
        self.cap.set(cv2.CAP_PROP_AUTO_EXPOSURE, 0.75)

        # Maximize gain in dark — driver will boost sensor sensitivity
        self.cap.set(cv2.CAP_PROP_GAIN, 100)

        print(f"Camera opened — {FRAME_WIDTH}x{FRAME_HEIGHT}")

    def read(self):
        return self.cap.read()

    def release(self):
        self.cap.release()
        print("Camera released.")
