from __future__ import annotations

import argparse
import os
import time
import warnings
from collections import deque
from pathlib import Path
from typing import Deque, Dict, List, Optional, Tuple

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
warnings.filterwarnings("ignore")

import cv2
import mediapipe as mp
import numpy as np

from sign_language_utils import (
    HAND_FINGER_CONNECTIONS,
    PredictionSmoother,
    WordAutoComplete,
    landmarks_to_array,
    load_artifacts,
    normalize_landmarks,
    speak_text,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run real-time sign language inference with Advanced Output UI.")
    parser.add_argument("--model-path", default="sign_language_model.joblib", help="Trained joblib model path.")
    parser.add_argument("--camera-id", type=int, default=0, help="Webcam device id.")
    parser.add_argument("--window-size", type=int, default=7, help="Prediction smoothing window size.")
    parser.add_argument(
        "--auto-store-frames", type=int, default=15, help="Consecutive frames required to auto-store a sign."
    )
    parser.add_argument(
        "--target-frame-size",
        type=int,
        default=128,
        help="Target gesture hold frame size in pixels (e.g. 128 for 128x128).",
    )
    parser.add_argument("--window-width", type=int, default=1280, help="Webcam window width in pixels.")
    parser.add_argument("--window-height", type=int, default=720, help="Webcam window height in pixels.")
    parser.add_argument("--min-detection-confidence", type=float, default=0.6)
    parser.add_argument("--min-tracking-confidence", type=float, default=0.5)
    parser.add_argument("--no-tts", action="store_true", help="Disable Text-to-Speech audio.")
    return parser.parse_args()



def draw_custom_hand_skeleton(frame: np.ndarray, landmarks, w: int, h: int) -> None:
    """Renders a futuristic, color-coded hand skeletal mesh with glowing node joints."""
    pts = [(int(lm.x * w), int(lm.y * h)) for lm in landmarks.landmark]

    # Draw connection segments per finger group
    for finger_name, (connections, color) in HAND_FINGER_CONNECTIONS.items():
        for start_idx, end_idx in connections:
            pt1 = pts[start_idx]
            pt2 = pts[end_idx]
            cv2.line(frame, pt1, pt2, color, 2, cv2.LINE_AA)

    # Draw glowing joint points
    for idx, (x, y) in enumerate(pts):
        node_color = (0, 255, 255) if idx in (4, 8, 12, 16, 20) else (255, 255, 255)
        radius = 4 if idx in (4, 8, 12, 16, 20) else 3
        cv2.circle(frame, (x, y), radius + 2, (0, 0, 0), -1)
        cv2.circle(frame, (x, y), radius, node_color, -1, cv2.LINE_AA)


def draw_radial_progress_ring(frame: np.ndarray, center: Tuple[int, int], radius: int, progress: float) -> None:
    """Draws a 360-degree radial hold progress ring around the hand center."""
    cx, cy = center
    angle = int(360 * min(max(progress, 0.0), 1.0))

    # Outer dark track
    cv2.circle(frame, (cx, cy), radius, (40, 40, 50), 3, cv2.LINE_AA)

    if angle > 0:
        ring_color = (0, 255, 120) if progress >= 1.0 else (0, 220, 255)
        cv2.ellipse(
            frame,
            (cx, cy),
            (radius, radius),
            -90,
            0,
            angle,
            ring_color,
            3,
            cv2.LINE_AA,
        )


def draw_perimeter_progress_frame(
    frame: np.ndarray,
    bbox: Tuple[int, int, int, int],
    progress: float,
    color: Tuple[int, int, int],
    thickness: int = 3,
) -> None:
    """Draws a perimeter loading border around a rectangle proportional to hold progress (0.0 to 1.0)."""
    x_min, y_min, x_max, y_max = bbox
    w = x_max - x_min
    h = y_max - y_min
    if w <= 0 or h <= 0 or progress <= 0.0:
        return

    perimeter = 2 * (w + h)
    draw_dist = perimeter * min(max(progress, 0.0), 1.0)

    # Top edge (left -> right)
    d1 = min(draw_dist, float(w))
    if d1 > 0:
        cv2.line(frame, (x_min, y_min), (x_min + int(d1), y_min), color, thickness, cv2.LINE_AA)

    # Right edge (top -> bottom)
    if draw_dist > w:
        d2 = min(draw_dist - w, float(h))
        cv2.line(frame, (x_max, y_min), (x_max, y_min + int(d2)), color, thickness, cv2.LINE_AA)

    # Bottom edge (right -> left)
    if draw_dist > w + h:
        d3 = min(draw_dist - w - h, float(w))
        cv2.line(frame, (x_max, y_max), (x_max - int(d3), y_max), color, thickness, cv2.LINE_AA)

    # Left edge (bottom -> top)
    if draw_dist > 2 * w + h:
        d4 = min(draw_dist - 2 * w - h, float(h))
        cv2.line(frame, (x_min, y_max), (x_min, y_max - int(d4)), color, thickness, cv2.LINE_AA)


def draw_hand_bounding_box(
    frame: np.ndarray,
    bbox: Tuple[int, int, int, int],
    label: str,
    auto_hold_progress: float,
) -> None:
    """Draws a dedicated gesture hold frame around the hand with perimeter progress meter, brackets, and status badges."""
    x_min, y_min, x_max, y_max = bbox
    cx, cy = (x_min + x_max) // 2, (y_min + y_max) // 2

    # Dynamic state-dependent frame colors
    if auto_hold_progress >= 1.0:
        frame_color = (0, 255, 120)  # Flashing Neon Green on capture completion
        bracket_color = (0, 255, 180)
    elif auto_hold_progress > 0.0:
        frame_color = (0, 220, 255)  # Vibrant Gold/Cyan during gesture hold
        bracket_color = (0, 255, 255)
    else:
        frame_color = (0, 160, 120)  # Soft Cyan/Green when searching/idle
        bracket_color = (0, 200, 150)

    # 1. Semi-transparent hand bounding fill
    overlay = frame.copy()
    bg_color = (0, 80, 40) if auto_hold_progress < 1.0 else (0, 120, 60)
    cv2.rectangle(overlay, (x_min, y_min), (x_max, y_max), bg_color, -1)
    cv2.addWeighted(overlay, 0.12, frame, 0.88, 0, frame)

    # 2. Outer base target frame box (dim background track)
    cv2.rectangle(frame, (x_min, y_min), (x_max, y_max), (40, 50, 60), 1)

    # 3. Dynamic Perimeter Hold Frame (Animates border loading from 0% -> 100%)
    if auto_hold_progress > 0.0:
        h_frame, w_frame, _ = frame.shape
        pad_box = (
            max(0, x_min - 5),
            max(0, y_min - 5),
            min(w_frame, x_max + 5),
            min(h_frame, y_max + 5),
        )
        draw_perimeter_progress_frame(frame, pad_box, auto_hold_progress, frame_color, thickness=3)

    # 4. Corner target brackets
    line_len = max(14, min((x_max - x_min) // 4, (y_max - y_min) // 4))
    thickness = 3

    cv2.line(frame, (x_min, y_min), (x_min + line_len, y_min), bracket_color, thickness)
    cv2.line(frame, (x_min, y_min), (x_min, y_min + line_len), bracket_color, thickness)
    cv2.line(frame, (x_max, y_min), (x_max - line_len, y_min), bracket_color, thickness)
    cv2.line(frame, (x_max, y_min), (x_max, y_max - line_len), bracket_color, thickness)
    cv2.line(frame, (x_min, y_max), (x_min + line_len, y_max), bracket_color, thickness)
    cv2.line(frame, (x_min, y_max), (x_min, y_max - line_len), bracket_color, thickness)
    cv2.line(frame, (x_max, y_max), (x_max - line_len, y_max), bracket_color, thickness)
    cv2.line(frame, (x_max, y_max), (x_max, y_max - line_len), bracket_color, thickness)

    # 5. Radial Hold Gauge & Reticle Crosshairs around hand center
    ring_radius = max(24, min((x_max - x_min) // 3, (y_max - y_min) // 3))
    draw_radial_progress_ring(frame, (cx, cy), ring_radius, auto_hold_progress)

    # Center reticle crosshair tics
    reticle_col = bracket_color
    cv2.line(frame, (cx - 7, cy), (cx + 7, cy), reticle_col, 1, cv2.LINE_AA)
    cv2.line(frame, (cx, cy - 7), (cx, cy + 7), reticle_col, 1, cv2.LINE_AA)
    cv2.circle(frame, (cx, cy), 2, (255, 255, 255), -1, cv2.LINE_AA)

    # Pulse ripple on capture completion
    if auto_hold_progress >= 1.0:
        pulse_r = int(ring_radius * 1.35)
        cv2.circle(frame, (cx, cy), pulse_r, (0, 255, 150), 2, cv2.LINE_AA)

    # 6. Gesture Hold Status Header Badge
    if label and label != "No hand detected":
        if auto_hold_progress >= 1.0:
            badge_text = f"CONFIRMED: {label}"
            badge_bg = (0, 200, 100)
            text_col = (0, 0, 0)
        elif auto_hold_progress > 0.0:
            pct = int(auto_hold_progress * 100)
            badge_text = f"HOLDING [{label}] {pct}%"
            badge_bg = (0, 180, 230)
            text_col = (0, 0, 0)
        else:
            badge_text = f"TARGET: {label}"
            badge_bg = (0, 150, 100)
            text_col = (255, 255, 255)

        (t_w, t_h), _ = cv2.getTextSize(badge_text, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 2)
        badge_y = max(y_min - 10, 24)
        cv2.rectangle(frame, (x_min, badge_y - t_h - 6), (x_min + t_w + 12, badge_y + 4), badge_bg, -1)
        cv2.putText(frame, badge_text, (x_min + 6, badge_y - 2), cv2.FONT_HERSHEY_SIMPLEX, 0.55, text_col, 2)


def draw_searching_target_frame(frame: np.ndarray, bbox: Tuple[int, int, int, int], frame_size: int = 128) -> None:
    """Draws a subtle 128x128 target guide frame in the screen center when searching for a hand gesture."""
    x_min, y_min, x_max, y_max = bbox
    cx, cy = (x_min + x_max) // 2, (y_min + y_max) // 2
    color = (60, 80, 100)
    line_len = 16

    # Draw target brackets for 128x128 zone
    cv2.line(frame, (x_min, y_min), (x_min + line_len, y_min), color, 2)
    cv2.line(frame, (x_min, y_min), (x_min, y_min + line_len), color, 2)
    cv2.line(frame, (x_max, y_min), (x_max - line_len, y_min), color, 2)
    cv2.line(frame, (x_max, y_min), (x_max, y_min + line_len), color, 2)
    cv2.line(frame, (x_min, y_max), (x_min + line_len, y_max), color, 2)
    cv2.line(frame, (x_min, y_max), (x_min, y_max - line_len), color, 2)
    cv2.line(frame, (x_max, y_max), (x_max - line_len, y_max), color, 2)
    cv2.line(frame, (x_max, y_max), (x_max, y_max - line_len), color, 2)

    # Center reticle tics
    cv2.line(frame, (cx - 6, cy), (cx + 6, cy), color, 1, cv2.LINE_AA)
    cv2.line(frame, (cx, cy - 6), (cx, cy + 6), color, 1, cv2.LINE_AA)

    msg = f"{frame_size}x{frame_size} GESTURE ZONE"
    (tw, th), _ = cv2.getTextSize(msg, cv2.FONT_HERSHEY_SIMPLEX, 0.40, 1)
    cv2.putText(
        frame, msg, (x_min + ((x_max - x_min) - tw) // 2, y_max + 18), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (120, 140, 160), 1
    )


def draw_toast_notification(frame: np.ndarray, msg: str, toast_start_time: float, duration: float = 1.8) -> None:
    """Renders a floating HUD toast notification banner in top-center of webcam feed."""
    if not msg or toast_start_time <= 0:
        return
    elapsed = time.time() - toast_start_time
    if elapsed > duration:
        return

    alpha = 1.0
    if elapsed > (duration - 0.4):
        alpha = max(0.0, (duration - elapsed) / 0.4)

    h, w, _ = frame.shape
    text = f"  STATUS: {msg}  "
    (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.48, 2)

    x1 = (w - tw) // 2 - 12
    y1 = 15
    x2 = x1 + tw + 24
    y2 = y1 + th + 14

    overlay = frame.copy()
    cv2.rectangle(overlay, (x1, y1), (x2, y2), (18, 24, 36), -1)
    cv2.addWeighted(overlay, 0.90 * alpha, frame, 1.0 - (0.90 * alpha), 0, frame)
    cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 220, 255), 1, cv2.LINE_AA)
    cv2.putText(frame, text, (x1 + 8, y1 + th + 7), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (0, 255, 220), 1, cv2.LINE_AA)


def draw_top5_panel(
    frame: np.ndarray,
    x: int,
    y: int,
    w: int,
    top5_candidates: List[Tuple[str, float]],
) -> None:
    """Renders Top-5 candidate probabilities panel with horizontal bar meters."""
    panel_h = 135
    overlay = frame.copy()
    cv2.rectangle(overlay, (x, y), (x + w, y + panel_h), (18, 22, 30), -1)
    cv2.addWeighted(overlay, 0.88, frame, 0.12, 0, frame)
    cv2.rectangle(frame, (x, y), (x + w, y + panel_h), (0, 200, 255), 1)

    cv2.putText(frame, "TOP-5 CANDIDATE DISTRIBUTION", (x + 12, y + 22), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 230, 255), 1)

    bar_max_w = w - 130
    for idx, (cand_label, cand_prob) in enumerate(top5_candidates[:5]):
        row_y = y + 42 + (idx * 18)

        # Rank and Label
        lbl_str = f"#{idx+1}  {cand_label}:"
        text_color = (0, 255, 150) if idx == 0 else (200, 200, 200)
        cv2.putText(frame, lbl_str, (x + 12, row_y + 9), cv2.FONT_HERSHEY_SIMPLEX, 0.4, text_color, 1)

        # Bar background
        bar_x = x + 70
        cv2.rectangle(frame, (bar_x, row_y), (bar_x + bar_max_w, row_y + 10), (40, 45, 55), -1)

        # Bar fill
        fill_w = int(bar_max_w * min(max(cand_prob, 0.0), 1.0))
        if fill_w > 0:
            fill_color = (0, 255, 120) if idx == 0 else (0, 180, 240)
            cv2.rectangle(frame, (bar_x, row_y), (bar_x + fill_w, row_y + 10), fill_color, -1)

        # Percentage string
        pct_str = f"{cand_prob:.1%}"
        cv2.putText(
            frame, pct_str, (bar_x + bar_max_w + 8, row_y + 9), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (220, 220, 220), 1
        )


def draw_output_dashboard(
    frame: np.ndarray,
    label: str,
    confidence: float,
    top5_candidates: List[Tuple[str, float]],
    hand_bbox: Optional[Tuple[int, int, int, int]],
    stored_text: str,
    suggestions: List[str],
    auto_hold_progress: float,
    history_logs: Deque[str],
    last_action_msg: str,
    toast_start_time: float,
    fps: float,
    latency_ms: float,
    show_top5: bool,
    tts_enabled: bool,
) -> None:
    """Draws dedicated UI panels for Telemetry, Top-5 Distribution, Autocomplete, and Output Console."""
    h, w, _ = frame.shape

    # Render floating toast status notification
    draw_toast_notification(frame, last_action_msg, toast_start_time)

    # -------------------------------------------------------------
    # TOP PANEL LEFT: Live Recognition & Primary Confidence
    # -------------------------------------------------------------
    p1_w, p1_h = 340, 135
    overlay1 = frame.copy()
    cv2.rectangle(overlay1, (15, 15), (15 + p1_w, 15 + p1_h), (18, 22, 30), -1)
    cv2.addWeighted(overlay1, 0.88, frame, 0.12, 0, frame)
    cv2.rectangle(frame, (15, 15), (15 + p1_w, 15 + p1_h), (0, 255, 180), 2)

    # Header & Status Light
    cv2.putText(frame, "LIVE RECOGNITION ENGINE", (28, 36), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (180, 180, 180), 1)
    status_dot_color = (0, 255, 120) if label != "No hand detected" else (50, 50, 200)
    cv2.circle(frame, (15 + p1_w - 20, 32), 6, status_dot_color, -1)

    # Main Sign Prediction
    pred_color = (0, 255, 120) if label != "No hand detected" else (100, 100, 255)
    cv2.putText(frame, f"Sign: {label}", (28, 68), cv2.FONT_HERSHEY_SIMPLEX, 0.85, pred_color, 2)

    # Main Confidence Bar
    bar_x, bar_y, bar_w, bar_h = 28, 80, 285, 12
    cv2.rectangle(frame, (bar_x, bar_y), (bar_x + bar_w, bar_y + bar_h), (45, 50, 60), -1)
    fill_w = int(bar_w * min(max(confidence, 0.0), 1.0))
    if fill_w > 0:
        cv2.rectangle(frame, (bar_x, bar_y), (bar_x + fill_w, bar_y + bar_h), (0, 255, 128), -1)
    cv2.rectangle(frame, (bar_x, bar_y), (bar_x + bar_w, bar_y + bar_h), (90, 90, 100), 1)
    cv2.putText(
        frame, f"{confidence:.1%}", (bar_x + bar_w - 55, bar_y + 10), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (255, 255, 255), 1
    )

    # Auto-Store Progress Bar
    cv2.putText(frame, "Auto-Store Meter:", (28, 114), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (200, 200, 200), 1)
    meter_x, meter_y, meter_w, meter_h = 150, 106, 163, 10
    cv2.rectangle(frame, (meter_x, meter_y), (meter_x + meter_w, meter_y + meter_h), (40, 40, 50), -1)
    hold_fill = int(meter_w * min(max(auto_hold_progress, 0.0), 1.0))
    if hold_fill > 0:
        meter_color = (0, 220, 255) if auto_hold_progress < 1.0 else (0, 255, 100)
        cv2.rectangle(frame, (meter_x, meter_y), (meter_x + hold_fill, meter_y + meter_h), meter_color, -1)
    cv2.rectangle(frame, (meter_x, meter_y), (meter_x + meter_w, meter_y + meter_h), (110, 110, 120), 1)

    # -------------------------------------------------------------
    # TOP PANEL CENTER: Top-5 Probabilities Panel (If Enabled)
    # -------------------------------------------------------------
    if show_top5 and top5_candidates:
        draw_top5_panel(frame, 370, 15, 260, top5_candidates)

    # -------------------------------------------------------------
    # TOP PANEL RIGHT: Hand Telemetry & Performance Stats
    # -------------------------------------------------------------
    p2_w, p2_h = 310, 135
    p2_x = w - p2_w - 15
    overlay2 = frame.copy()
    cv2.rectangle(overlay2, (p2_x, 15), (p2_x + p2_w, 15 + p2_h), (18, 22, 30), -1)
    cv2.addWeighted(overlay2, 0.88, frame, 0.12, 0, frame)
    cv2.rectangle(frame, (p2_x, 15), (p2_x + p2_w, 15 + p2_h), (255, 170, 0), 2)

    cv2.putText(
        frame, "TELEMETRY & SYSTEM PERFORMANCE", (p2_x + 12, 36), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (180, 180, 180), 1
    )

    # FPS and Latency Badge
    cv2.putText(
        frame,
        f"FPS: {fps:.1f}  |  Latency: {latency_ms:.1f} ms",
        (p2_x + 12, 58),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.45,
        (0, 230, 255),
        1,
    )

    # Audio TTS Status Indicator
    tts_status_str = "ENABLED (Press V/ENTER)" if tts_enabled else "DISABLED"
    tts_color = (0, 255, 150) if tts_enabled else (150, 150, 150)
    cv2.putText(frame, f"Voice TTS: {tts_status_str}", (p2_x + 12, 78), cv2.FONT_HERSHEY_SIMPLEX, 0.4, tts_color, 1)

    if hand_bbox is not None:
        x_min, y_min, x_max, y_max = hand_bbox
        cx, cy = (x_min + x_max) // 2, (y_min + y_max) // 2
        bw, bh = x_max - x_min, y_max - y_min
        cv2.putText(
            frame,
            f"Tracking: DETECTED  ({bw}x{bh} px)",
            (p2_x + 12, 98),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.43,
            (0, 255, 128),
            1,
        )
        cv2.putText(
            frame, f"Center   : X={cx}, Y={cy}", (p2_x + 12, 118), cv2.FONT_HERSHEY_SIMPLEX, 0.43, (220, 220, 220), 1
        )
    else:
        cv2.putText(
            frame, "Tracking: SEARCHING...", (p2_x + 12, 98), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (100, 100, 255), 1
        )
        cv2.putText(
            frame, "No active hand target", (p2_x + 12, 118), cv2.FONT_HERSHEY_SIMPLEX, 0.43, (150, 150, 150), 1
        )

    # -------------------------------------------------------------
    # BOTTOM MAIN PANEL: Ultra-Clean Output Console & Data Field
    # -------------------------------------------------------------
    p3_h = 180
    p3_y = h - p3_h - 15

    # Translucent glass container
    overlay3 = frame.copy()
    cv2.rectangle(overlay3, (15, p3_y), (w - 15, h - 15), (10, 14, 22), -1)
    cv2.addWeighted(overlay3, 0.94, frame, 0.06, 0, frame)
    cv2.rectangle(frame, (15, p3_y), (w - 15, h - 15), (0, 220, 255), 2)

    # 1. Header & Quick Stats
    cv2.rectangle(frame, (15, p3_y), (w - 15, p3_y + 32), (20, 26, 38), -1)
    cv2.putText(frame, "RECOGNIZED TEXT OUTPUT CONSOLE", (28, p3_y + 22), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (0, 240, 255), 2)

    word_count = len(stored_text.strip().split()) if stored_text.strip() else 0
    char_count = len(stored_text)
    metrics_str = f"Length: {char_count} chars  |  {word_count} words"
    cv2.putText(frame, metrics_str, (w - 260, p3_y + 21), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (180, 200, 220), 1)

    # 2. Dedicated High-Contrast Text Display Box (Large & Bold Output Text)
    box_x, box_y, box_w, box_h = 28, p3_y + 40, w - 56, 56
    cv2.rectangle(frame, (box_x, box_y), (box_x + box_w, box_y + box_h), (10, 14, 24), -1)
    cv2.rectangle(frame, (box_x, box_y), (box_x + box_w, box_y + box_h), (0, 220, 255), 2)

    cursor_char = "|" if int(time.time() * 2.2) % 2 == 0 else " "
    max_visible_chars = max(16, (box_w - 120) // 18)
    if len(stored_text) > max_visible_chars:
        visible_text = "..." + stored_text[-max_visible_chars:]
    else:
        visible_text = stored_text

    if stored_text:
        display_str = f"{visible_text}{cursor_char}"
        text_color = (0, 255, 230)  # Ultra-bright neon cyan
    else:
        display_str = f"< READY - HOLD HAND SIGN TO TYPE > {cursor_char}"
        text_color = (0, 200, 160)

    # Render large, clear, bold output text
    cv2.putText(frame, display_str, (box_x + 16, box_y + 38), cv2.FONT_HERSHEY_SIMPLEX, 0.95, (0, 0, 0), 4, cv2.LINE_AA)
    cv2.putText(frame, display_str, (box_x + 16, box_y + 38), cv2.FONT_HERSHEY_SIMPLEX, 0.95, text_color, 2, cv2.LINE_AA)

    # 3. Autocomplete Suggestions Bar (Badge Pill Buttons)
    sug_y = p3_y + 108
    if suggestions:
        cv2.putText(frame, "Suggestions:", (28, sug_y + 15), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 220, 255), 1)
        sug_x = 135
        for idx, sug_word in enumerate(suggestions[:3]):
            key_num = idx + 1
            badge_str = f"[{key_num}]"
            word_str = f" {sug_word} "
            (bw_w, _), _ = cv2.getTextSize(badge_str, cv2.FONT_HERSHEY_SIMPLEX, 0.42, 2)
            (ww_w, _), _ = cv2.getTextSize(word_str, cv2.FONT_HERSHEY_SIMPLEX, 0.42, 1)
            total_w = bw_w + ww_w + 14

            # Background pill
            cv2.rectangle(frame, (sug_x, sug_y), (sug_x + total_w, sug_y + 22), (0, 55, 35), -1)
            cv2.rectangle(frame, (sug_x, sug_y), (sug_x + total_w, sug_y + 22), (0, 230, 150), 1)

            # Key badge highlight
            cv2.rectangle(frame, (sug_x, sug_y), (sug_x + bw_w + 6, sug_y + 22), (0, 180, 120), -1)
            cv2.putText(frame, badge_str, (sug_x + 3, sug_y + 15), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 0, 0), 2)
            cv2.putText(
                frame, word_str, (sug_x + bw_w + 8, sug_y + 15), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 255, 255), 1
            )
            sug_x += total_w + 16
    else:
        cv2.putText(
            frame,
            "Suggestions: Auto-matches will appear as you sign letters",
            (28, sug_y + 15),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.40,
            (120, 130, 145),
            1,
        )

    # 4. Console Log & Hotkeys Footer Bar
    cv2.line(frame, (25, p3_y + 138), (w - 25, p3_y + 138), (35, 45, 60), 1)

    log_str = f"Status: {last_action_msg}" if last_action_msg else "Status: Ready"
    cv2.putText(frame, log_str, (28, p3_y + 156), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 255, 180), 1)

    controls_text = (
        "[SPACE] Space | [BKSP] Delete | [X] Clear | [V] Speak | [1-3] Select | [T] Top5 | [K] Skeleton | [Q] Quit"
    )
    cv2.putText(frame, controls_text, (w - 620, p3_y + 156), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (180, 190, 200), 1)



def main() -> None:
    args = parse_args()
    artifacts = load_artifacts(args.model_path)
    smoother = PredictionSmoother(window_size=args.window_size)
    autocomplete_engine = WordAutoComplete()

    mp_hands = mp.solutions.hands
    mp_drawing = mp.solutions.drawing_utils

    cap = cv2.VideoCapture(args.camera_id)
    if not cap.isOpened():
        raise RuntimeError("Unable to open webcam.")

    # Configure big, spacious HD resolution frame (e.g. 1280x720)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, args.window_width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, args.window_height)

    win_name = "Sign Language Recognition Console - Advanced UI"
    cv2.namedWindow(win_name, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(win_name, args.window_width, args.window_height)

    stored_text = ""
    history_logs: Deque[str] = deque(maxlen=10)

    hold_count = 0
    current_hold_label = ""
    last_stored_label = ""
    last_action_msg = "System initialized with Advanced Output UI."
    toast_start_time = time.time()


    # Position smoothing state for target frame
    prev_cx: Optional[int] = None
    prev_cy: Optional[int] = None

    # UI View Toggles
    show_top5 = True
    custom_skeleton = True
    tts_enabled = not args.no_tts

    # Performance FPS counters
    prev_time = time.time()
    fps = 30.0
    latency_ms = 30.0

    with mp_hands.Hands(
        static_image_mode=False,
        max_num_hands=1,
        min_detection_confidence=args.min_detection_confidence,
        min_tracking_confidence=args.min_tracking_confidence,
    ) as hands:
        while True:
            t_start = time.time()
            success, frame = cap.read()
            if not success:
                break

            frame = cv2.flip(frame, 1)
            h, w, _ = frame.shape
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            results = hands.process(rgb)

            display_label = "No hand detected"
            display_confidence = 0.0
            top5_candidates: List[Tuple[str, float]] = []
            hand_bbox: Optional[Tuple[int, int, int, int]] = None

            if results.multi_hand_landmarks:
                hand_landmarks = results.multi_hand_landmarks[0]

                # Draw skeleton (Custom futuristic vs default MP)
                if custom_skeleton:
                    draw_custom_hand_skeleton(frame, hand_landmarks, w, h)
                else:
                    mp_drawing.draw_landmarks(frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)

                # Hand Bounding Box calculation with EMA Position Smoothing
                x_coords = [int(lm.x * w) for lm in hand_landmarks.landmark]
                y_coords = [int(lm.y * h) for lm in hand_landmarks.landmark]
                raw_cx, raw_cy = int(np.mean(x_coords)), int(np.mean(y_coords))

                if prev_cx is not None and prev_cy is not None:
                    cx = int(0.35 * raw_cx + 0.65 * prev_cx)
                    cy = int(0.35 * raw_cy + 0.65 * prev_cy)
                else:
                    cx, cy = raw_cx, raw_cy
                prev_cx, prev_cy = cx, cy

                half_sz = max(32, args.target_frame_size // 2)
                x_min = max(0, cx - half_sz)
                x_max = min(w, cx + half_sz)
                y_min = max(0, cy - half_sz)
                y_max = min(h, cy + half_sz)

                # Adjust boundary edges if clipped at video borders to maintain target frame size
                if x_max - x_min < args.target_frame_size:
                    if x_min == 0:
                        x_max = min(w, args.target_frame_size)
                    elif x_max == w:
                        x_min = max(0, w - args.target_frame_size)
                if y_max - y_min < args.target_frame_size:
                    if y_min == 0:
                        y_max = min(h, args.target_frame_size)
                    elif y_max == h:
                        y_min = max(0, h - args.target_frame_size)

                hand_bbox = (x_min, y_min, x_max, y_max)

                # Feature extraction & classification
                landmark_array = landmarks_to_array(hand_landmarks, use_z=artifacts.use_z)
                feature_vector = normalize_landmarks(landmark_array, use_z=artifacts.use_z).reshape(1, -1)

                if hasattr(artifacts.model, "predict_proba"):
                    probabilities = artifacts.model.predict_proba(feature_vector)[0]
                    top_indices = np.argsort(probabilities)[::-1]

                    classes = artifacts.label_encoder.classes_
                    for idx in top_indices[:5]:
                        top5_candidates.append((str(classes[idx]), float(probabilities[idx])))

                    prediction_idx = int(top_indices[0])
                    raw_confidence = float(probabilities[prediction_idx])
                else:
                    prediction_idx = int(artifacts.model.predict(feature_vector)[0])
                    raw_confidence = 1.0
                    pred_cls = str(artifacts.label_encoder.inverse_transform([prediction_idx])[0])
                    top5_candidates = [(pred_cls, 1.0)]

                raw_label = artifacts.label_encoder.inverse_transform([prediction_idx])[0]
                display_label, display_confidence = smoother.update(raw_label, raw_confidence)

                # Automatic Hold & Capture Logic
                if display_label != "No hand detected" and display_confidence >= 0.68:
                    if display_label == current_hold_label:
                        hold_count += 1
                        if hold_count >= args.auto_store_frames and display_label != last_stored_label:
                            stored_text += display_label
                            last_stored_label = display_label
                            timestamp_str = time.strftime("%H:%M:%S")
                            log_entry = (
                                f"[{timestamp_str}] Auto-stored sign '{display_label}' ({display_confidence:.0%})"
                            )
                            history_logs.append(log_entry)
                            last_action_msg = log_entry
                            toast_start_time = time.time()
                            hold_count = 0
                    else:
                        current_hold_label = display_label
                        hold_count = 1
                        if display_label != last_stored_label:
                            last_stored_label = ""
                else:
                    hold_count = 0
                    current_hold_label = ""
            else:
                hold_count = 0
                current_hold_label = ""
                last_stored_label = ""
                prev_cx, prev_cy = None, None

            auto_hold_progress = hold_count / float(args.auto_store_frames)

            # Draw gesture hold target frame & radial meter
            if hand_bbox is not None:
                draw_hand_bounding_box(frame, hand_bbox, display_label, auto_hold_progress)
            else:
                half_sz = args.target_frame_size // 2
                guide_cx = max(half_sz + 20, int(w * 0.38))  # Position slightly left of center
                guide_cy = h // 2
                guide_bbox = (guide_cx - half_sz, guide_cy - half_sz, guide_cx + half_sz, guide_cy + half_sz)
                draw_searching_target_frame(frame, guide_bbox, args.target_frame_size)

            # Autocomplete word suggestions
            suggestions = autocomplete_engine.suggest(stored_text, top_k=3)

            # Calculate FPS and frame latency
            t_end = time.time()
            frame_time = max(t_end - t_start, 1e-4)
            latency_ms = frame_time * 1000.0
            curr_fps = 1.0 / frame_time
            fps = 0.9 * fps + 0.1 * curr_fps

            # Render Main Dashboard Overlay
            draw_output_dashboard(
                frame=frame,
                label=display_label,
                confidence=display_confidence,
                top5_candidates=top5_candidates,
                hand_bbox=hand_bbox,
                stored_text=stored_text,
                suggestions=suggestions,
                auto_hold_progress=auto_hold_progress,
                history_logs=history_logs,
                last_action_msg=last_action_msg,
                toast_start_time=toast_start_time,
                fps=fps,
                latency_ms=latency_ms,
                show_top5=show_top5,
                tts_enabled=tts_enabled,
            )

            cv2.imshow("Sign Language Recognition Console - Advanced UI", frame)
            key = cv2.waitKey(1) & 0xFF

            # Keyboard Interactions
            if key == ord("q"):
                break
            elif key == 32:  # Spacebar: Add space
                stored_text += " "
                last_action_msg = "Added space to output buffer."
                toast_start_time = time.time()
            elif key == ord("c") or key == 8:  # 'C' or Backspace
                if stored_text:
                    removed = stored_text[-1]
                    stored_text = stored_text[:-1]
                    last_action_msg = f"Backspaced character '{removed}'."
                    toast_start_time = time.time()
            elif key == ord("x"):  # 'X': Clear output console
                stored_text = ""
                last_action_msg = "Cleared output data console."
                toast_start_time = time.time()
            elif key in (ord("v"), 13):  # 'V' or Enter: Speak stored text out loud (TTS)
                if stored_text.strip():
                    if tts_enabled:
                        speak_text(stored_text)
                        last_action_msg = f'Speaking out loud: "{stored_text.strip()}"'
                    else:
                        last_action_msg = "Voice TTS is disabled."
                else:
                    last_action_msg = "Output buffer empty - nothing to speak."
                toast_start_time = time.time()
            elif key in (ord("1"), ord("2"), ord("3")):  # 1-3: Select Autocomplete word
                idx = int(chr(key)) - 1
                if idx < len(suggestions):
                    completed_word = suggestions[idx]
                    stored_text = autocomplete_engine.apply_completion(stored_text, completed_word)
                    last_action_msg = f"Completed word: '{completed_word}'"
                    toast_start_time = time.time()
            elif key == ord("t"):  # 'T': Toggle Top-5 Panel
                show_top5 = not show_top5
                last_action_msg = f"Top-5 panel {'ENABLED' if show_top5 else 'DISABLED'}."
                toast_start_time = time.time()
            elif key == ord("k"):  # 'K': Toggle Skeleton Rendering
                custom_skeleton = not custom_skeleton
                last_action_msg = f"Hand skeleton set to {'CUSTOM NEON' if custom_skeleton else 'STANDARD DEFAULT'}."
                toast_start_time = time.time()

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
