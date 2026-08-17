from __future__ import annotations

import argparse
import csv
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np

from sign_language_utils import (
    get_feature_columns,
    landmarks_to_array,
    normalize_landmarks,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Collect hand landmarks for sign language recognition.")
    parser.add_argument("--label", required=True, help="Gesture/alphabet label to assign to captured samples.")
    parser.add_argument("--output", default="landmarks.csv", help="CSV file to store captured landmarks.")
    parser.add_argument("--camera-id", type=int, default=0, help="Webcam device id.")
    parser.add_argument("--use-z", action="store_true", help="Store 3D landmarks instead of 2D only.")
    parser.add_argument("--min-detection-confidence", type=float, default=0.6)
    parser.add_argument("--min-tracking-confidence", type=float, default=0.5)
    parser.add_argument(
        "--sample-every",
        type=int,
        default=3,
        help="Capture one sample every N frames while recording is enabled.",
    )
    return parser.parse_args()


def ensure_csv_header(csv_path: Path, use_z: bool) -> None:
    feature_columns = get_feature_columns(use_z)
    if csv_path.exists():
        return
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(feature_columns + ["label"])


def append_sample(csv_path: Path, flattened_landmarks: np.ndarray, label: str) -> None:
    with csv_path.open("a", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(flattened_landmarks.tolist() + [label])


def draw_status(frame, label: str, sample_count: int, recording: bool) -> None:
    status_text = f"Label: {label} | Samples: {sample_count} | Recording: {'ON' if recording else 'OFF'}"
    cv2.rectangle(frame, (10, 10), (950, 70), (20, 20, 20), thickness=-1)
    cv2.putText(frame, status_text, (20, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
    cv2.putText(
        frame,
        "Press R to toggle capture, Q to quit.",
        (20, frame.shape[0] - 20),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (255, 255, 255),
        2,
    )


def main() -> None:
    args = parse_args()
    output_path = Path(args.output)
    ensure_csv_header(output_path, args.use_z)

    mp_hands = mp.solutions.hands
    mp_drawing = mp.solutions.drawing_utils
    cap = cv2.VideoCapture(args.camera_id)
    if not cap.isOpened():
        raise RuntimeError("Unable to open webcam.")

    recording = False
    frame_idx = 0
    sample_count = 0

    with mp_hands.Hands(
        static_image_mode=False,
        max_num_hands=1,
        min_detection_confidence=args.min_detection_confidence,
        min_tracking_confidence=args.min_tracking_confidence,
    ) as hands:
        while True:
            success, frame = cap.read()
            if not success:
                break

            frame = cv2.flip(frame, 1)
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            results = hands.process(rgb)

            if results.multi_hand_landmarks:
                hand_landmarks = results.multi_hand_landmarks[0]
                mp_drawing.draw_landmarks(frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)
                landmark_array = landmarks_to_array(hand_landmarks, use_z=args.use_z)
                feature_vector = normalize_landmarks(landmark_array, use_z=args.use_z)

                if recording and frame_idx % max(args.sample_every, 1) == 0:
                    append_sample(output_path, feature_vector, args.label)
                    sample_count += 1

            draw_status(frame, args.label, sample_count, recording)
            cv2.imshow("Sign Language Data Collection", frame)
            key = cv2.waitKey(1) & 0xFF

            if key == ord("r"):
                recording = not recording
            elif key == ord("q"):
                break
            frame_idx += 1

    cap.release()
    cv2.destroyAllWindows()
    print(f"Saved {sample_count} samples to {output_path.resolve()}")


if __name__ == "__main__":
    main()
