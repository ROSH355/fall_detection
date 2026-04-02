# ============================================================
#  Smart Fall Detection — Full Pipeline (Night Fix)
#  Q = quit | R = reset
# ============================================================
import cv2, sys
from config import (WINDOW_TITLE, ACCENT_COLOR, DANGER_COLOR,
                    INACTIVITY_THRESHOLD_SEC)
from app.camera             import CameraStream
from app.detector           import HumanDetector
from app.pose_estimator     import PoseEstimator
from app.fall_detector      import FallDetector
from app.predictor          import FallPredictor
from app.inactivity_monitor import InactivityMonitor
from app.night_mode         import NightModeProcessor
from app.alert_system       import AlertSystem
from app.utils              import (FPSCounter, draw_header, draw_footer,
                                     draw_status_pill, draw_person_count,
                                     draw_fall_alert_overlay,
                                     draw_inactivity_warning,
                                     draw_keypoint_debug, draw_rule_debug)

def main():
    print("="*58)
    print("  Smart Fall Detection — Night Mode Joint Fix")
    print("="*58)
    try:
        cam = CameraStream()
    except RuntimeError as e:
        print(e); sys.exit(1)

    detector    = HumanDetector()
    pose        = PoseEstimator(night_mode=False)
    rule_detect = FallDetector(cooldown=3.0)
    predictor   = FallPredictor()
    inactivity  = InactivityMonitor()
    night       = NightModeProcessor()
    alert       = AlertSystem()
    alert.send_fall_alert()
    fps_counter = FPSCounter()

    fall_confirmed = False
    fall_conf      = 0.0
    inact_alert    = False
    prev_night     = False

    while True:
        ok, frame = cam.read()
        if not ok:
            continue

        # 1. Enhance frame FIRST
        frame, night_mode = night.process(frame)

        # 2. Propagate night mode to all detection modules
        if night_mode != prev_night:
            detector.update_mode(night_mode)
            pose.update_mode(night_mode)
            prev_night = night_mode

        # 3. Person detection
        frame, persons  = detector.detect(frame)
        person_count    = len(persons)

        # 4. Pose estimation
        norm_kp = raw_kp = None
        if person_count > 0:
            frame, norm_kp, raw_kp, _ = pose.process(frame)

        # 5. Fall logic
        rule_fall            = rule_detect.update(raw_kp)
        lstm_fall, fall_conf = predictor.update(norm_kp)
        current_fall         = lstm_fall if predictor.is_ready else rule_fall

        if current_fall and not fall_confirmed:
            fall_confirmed = True
            inact_alert    = False
            alert.send_fall_alert()
            inactivity.arm()

        if fall_confirmed and inactivity.update(norm_kp):
            inact_alert = True
            alert.send_inactivity_alert(inactivity.elapsed)

        fps = fps_counter.tick()

        # 6. HUD
        draw_header(frame)
        draw_person_count(frame, person_count)
        if fall_confirmed:
            draw_fall_alert_overlay(frame, fall_conf)
        if fall_confirmed and inactivity.active:
            draw_inactivity_warning(frame, inactivity.elapsed,
                                    INACTIVITY_THRESHOLD_SEC)
        draw_keypoint_debug(frame, norm_kp)
        draw_rule_debug(frame, rule_detect)

        status = ("INACTIVITY ALERT" if inact_alert else
                  "FALL DETECTED"    if fall_confirmed else
                  "POSE TRACKED"     if norm_kp is not None else
                  "PERSON-NO POSE"   if person_count > 0 else
                  "SCANNING")
        draw_footer(frame, fps, status=status, night_mode=night_mode)

        h, w = frame.shape[:2]
        badge_color = (DANGER_COLOR    if fall_confirmed else
                       (0, 80, 200)    if night_mode else
                       (80, 60, 0)     if not predictor.is_ready else
                       ACCENT_COLOR)
        badge_txt   = (f"FALL {fall_conf:.0%}" if fall_confirmed else
                       "NIGHT ACTIVE"           if night_mode else
                       "RULE-BASED"             if not predictor.is_ready else
                       f"LSTM {fall_conf:.0%}")
        draw_status_pill(frame, badge_txt, badge_color, w - 220, 38)

        cv2.imshow(WINDOW_TITLE, frame)
        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break
        elif key == ord('r'):
            fall_confirmed = False
            inact_alert    = False
            inactivity.disarm()
            predictor.reset()
            print("Reset.")

    pose.release()
    cam.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
