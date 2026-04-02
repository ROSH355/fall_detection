# ============================================================
#  Phase 5 — Generate Sequences from UR Fall Dataset
#  FIX: uses normalize_keypoints() — SAME as predictor.py
#
#  Dataset folder structure expected:
#    dataset_raw/
#      fallXX/   ← folders with "fall" in name
#      adlXX/    ← Activities of Daily Living (normal)
#
#  Output:
#    dataset/
#      fall/   seq_*.npy  shape (30, 99)
#      normal/ seq_*.npy  shape (30, 99)
# ============================================================
import os
import sys
import numpy as np
import cv2
from pathlib import Path

# Allow running from project root
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.pose_estimator import PoseEstimator, normalize_keypoints

# ── Paths ─────────────────────────────────────────────────────
DATASET_RAW  = "dataset_raw"      # folder with UR dataset videos/images
OUTPUT_PATH  = "dataset"          # output sequences
SEQUENCE_LEN = 30                 # frames per sequence (must match training)
STRIDE       = 5                  # sliding window stride (data augmentation)


def label_from_name(name: str) -> str | None:
    name = name.lower()
    if "fall" in name:
        return "fall"
    if "adl" in name or "normal" in name or "nonfall" in name:
        return "normal"
    return None


def process_video(video_path: Path, label: str,
                  pose: PoseEstimator, out_dir: Path) -> int:
    cap   = cv2.VideoCapture(str(video_path))
    kp_seq = []
    saved  = 0

    while True:
        ok, frame = cap.read()
        if not ok:
            break
        _, norm_kp, _, _ = pose.process(frame)
        if norm_kp is not None:
            kp_seq.append(norm_kp)

        # Sliding window — save whenever we have enough frames
        if len(kp_seq) >= SEQUENCE_LEN:
            window = kp_seq[-SEQUENCE_LEN:]
            arr    = np.array(window, dtype=np.float32)
            np.save(out_dir / f"seq_{saved:05d}.npy", arr)
            saved += 1
            # Pop STRIDE frames for next window
            kp_seq = kp_seq[STRIDE:]

    cap.release()
    return saved


def process_image_folder(folder: Path, label: str,
                          pose: PoseEstimator, out_dir: Path) -> int:
    images = sorted(
        list(folder.glob("*.png")) +
        list(folder.glob("*.jpg")) +
        list(folder.glob("*.jpeg"))
    )
    kp_seq = []
    saved  = 0

    for img_path in images:
        frame = cv2.imread(str(img_path))
        if frame is None:
            continue
        _, norm_kp, _, _ = pose.process(frame)
        if norm_kp is not None:
            kp_seq.append(norm_kp)

        if len(kp_seq) >= SEQUENCE_LEN:
            window = kp_seq[-SEQUENCE_LEN:]
            arr    = np.array(window, dtype=np.float32)
            np.save(out_dir / f"seq_{saved:05d}.npy", arr)
            saved += 1
            kp_seq = kp_seq[STRIDE:]

    return saved


def run():
    raw_path = Path(DATASET_RAW)
    if not raw_path.exists():
        print(f"ERROR: '{DATASET_RAW}' folder not found.")
        print("Download the UR Fall Detection Dataset and place it there.")
        return

    pose = PoseEstimator()

    total_fall   = 0
    total_normal = 0

    for item in sorted(raw_path.iterdir()):
        label = label_from_name(item.name)
        if label is None:
            print(f"Skipping (unknown label): {item.name}")
            continue

        out_dir = Path(OUTPUT_PATH) / label
        out_dir.mkdir(parents=True, exist_ok=True)

        print(f"\nProcessing [{label.upper()}]: {item.name}")

        # Rename existing seqs so we don't overwrite
        existing = len(list(out_dir.glob("*.npy")))

        if item.is_dir():
            # Check if it's a folder of images
            imgs = (list(item.glob("*.png")) +
                    list(item.glob("*.jpg")))
            if imgs:
                n = process_image_folder(item, label, pose, out_dir)
            else:
                # Look for video files inside
                vids = (list(item.glob("*.avi")) +
                        list(item.glob("*.mp4")) +
                        list(item.glob("*.mov")))
                n = 0
                for v in vids:
                    n += process_video(v, label, pose, out_dir)
        else:
            # item is a video file
            suffix = item.suffix.lower()
            if suffix in [".avi", ".mp4", ".mov", ".mkv"]:
                n = process_video(item, label, pose, out_dir)
            else:
                continue

        print(f"  Saved {n} sequences -> {out_dir}")
        if label == "fall":
            total_fall += n
        else:
            total_normal += n

    pose.release()

    print("\n" + "=" * 50)
    print(f"  DONE — Fall: {total_fall}  |  Normal: {total_normal}")
    print(f"  Sequences saved in: {OUTPUT_PATH}/")
    print("=" * 50)


if __name__ == "__main__":
    run()
