import os
from collections import defaultdict, deque
from time import perf_counter

import cv2

import config
from class_manager import ClassManager
from counter import VehicleCounter
from detector import VehicleDetector
from matcher import DetectionMatcher
from tracker import VehicleTracker


CLASS_COLORS = {
    "car": (0, 200, 0),
    "motorcycle": (0, 180, 255),
    "motorbike": (0, 180, 255),
    "bike": (0, 180, 255),
    "bus": (255, 120, 0),
    "truck": (170, 0, 255),
    "person": (255, 200, 0),
}


def _track_color(track_id, class_name):
    """Keep a stable class-aware colour with a small per-track variation."""
    base = CLASS_COLORS.get(str(class_name).lower(), (210, 210, 210))
    track_seed = int(track_id) if str(track_id).isdigit() else sum(map(ord, str(track_id)))
    shift = (track_seed * 37) % 55
    return tuple(min(255, channel + shift) for channel in base)


def _draw_panel(frame, counter):
    overlay = frame.copy()
    cv2.rectangle(overlay, (12, 12), (235, 190), (20, 20, 20), -1)
    cv2.addWeighted(overlay, 0.65, frame, 0.35, 0, frame)
    stats = (
        ("Cars", counter.get_car_count()),
        ("Bikes", counter.get_motorcycle_count()),
        ("Buses", counter.get_bus_count()),
        ("Trucks", counter.get_truck_count()),
        ("Total", counter.get_total_count()),
    )
    for index, (label, value) in enumerate(stats):
        cv2.putText(frame, f"{label}: {value}", (25, 43 + index * 30), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2)


def _estimate_speed_kmh(history, pixels_per_meter, fps):
    if len(history) < 2 or pixels_per_meter <= 0 or fps <= 0:
        return 0.0
    start_frame, start_x, start_y = history[0]
    end_frame, end_x, end_y = history[-1]
    frame_delta = end_frame - start_frame
    if frame_delta <= 0:
        return 0.0
    distance_pixels = ((end_x - start_x) ** 2 + (end_y - start_y) ** 2) ** 0.5
    return (distance_pixels / pixels_per_meter) * (fps / frame_delta) * 3.6


def process_video(
    input_video_path,
    output_video_path,
    detection_interval=1,
    pixels_per_meter=None,
    progress_callback=None,
    debug_counting=False,
):
    """Process a video while retaining the original two-path API.

    `detection_interval=1` is the legacy behaviour.  Higher values run YOLO on
    key frames and allow DeepSORT's motion model to bridge intermediate frames.
    """
    detection_interval = max(1, int(detection_interval))
    pixels_per_meter = float(config.PIXELS_PER_METER if pixels_per_meter is None else pixels_per_meter)
    os.makedirs(os.path.dirname(output_video_path) or config.OUTPUT_DIR, exist_ok=True)

    detector = VehicleDetector()
    tracker = VehicleTracker()
    counter = VehicleCounter(debug=debug_counting)
    class_manager = ClassManager()
    speed_history = defaultdict(lambda: deque(maxlen=config.SPEED_HISTORY_FRAMES))

    cap = cv2.VideoCapture(input_video_path)
    if not cap.isOpened():
        raise ValueError(f"Cannot open video: {input_video_path}")

    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    writer = cv2.VideoWriter(output_video_path, cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))
    if not writer.isOpened():
        cap.release()
        raise ValueError(f"Cannot create output video: {output_video_path}")

    frame_number = 0
    force_detection = True
    started_at = perf_counter()
    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            frame_number += 1
            detections, raw_detections = [], []

            # Calling update_tracks with no detections performs DeepSORT's
            # prediction step, avoiding an expensive detector inference here.
            run_detector = force_detection or (frame_number - 1) % detection_interval == 0
            if run_detector:
                results = detector.detect(frame)
                if results and results[0].boxes is not None:
                    for box in results[0].boxes:
                        x1, y1, x2, y2 = box.xyxy[0].tolist()
                        confidence = float(box.conf[0])
                        class_name = detector.model.names[int(box.cls[0])]
                        detections.append(([x1, y1, x2 - x1, y2 - y1], confidence, class_name))
                        raw_detections.append({"box": (x1, y1, x2, y2), "class_name": class_name})
                        if debug_counting:
                            print(f"[COUNT DEBUG] Detected Class = {class_name} | Confidence = {confidence:.2f}")

            tracks = tracker.update(detections, frame)
            force_detection = any(
                not track.is_confirmed() and not track.is_deleted() for track in tracks
            )
            annotated = frame.copy()
            line_y = height // 2
            cv2.line(annotated, (0, line_y), (width, line_y), (0, 0, 255), 2)

            for track in tracks:
                if not track.is_confirmed():
                    continue
                track_id = track.track_id
                left, top, right, bottom = map(int, track.to_ltrb())
                left, top = max(0, left), max(0, top)
                right, bottom = min(width - 1, right), min(height - 1, bottom)
                if right <= left or bottom <= top:
                    continue

                matched_class = DetectionMatcher.get_class_name(
                    (left, top, right, bottom), raw_detections, config.CLASS_MATCH_IOU_THRESHOLD
                )
                class_name = class_manager.update_class(track_id, matched_class)
                center_x, center_y = (left + right) // 2, (top + bottom) // 2
                if debug_counting:
                    print(
                        f"[COUNT DEBUG] Matched Class = {matched_class} | Stored Class = {class_name} "
                        f"| Track ID = {track_id} | Center = ({center_x}, {center_y})"
                    )
                counter.update(track_id, class_name, center_x, center_y, line_y)
                speed_history[track_id].append((frame_number, center_x, center_y))
                speed_kmh = _estimate_speed_kmh(speed_history[track_id], pixels_per_meter, fps)

                color = _track_color(track_id, class_name)
                cv2.rectangle(annotated, (left, top), (right, bottom), color, 2)
                label = f"{class_name.title()} | ID:{track_id} | {speed_kmh:.0f} km/h"
                label_y = max(22, top - 8)
                (label_width, label_height), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.52, 2)
                cv2.rectangle(annotated, (left, label_y - label_height - 8), (min(width - 1, left + label_width + 8), label_y + 3), color, -1)
                cv2.putText(annotated, label, (left + 4, label_y - 3), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (20, 20, 20), 2)

            _draw_panel(annotated, counter)
            writer.write(annotated)

            if progress_callback and (frame_number == 1 or frame_number % 10 == 0 or frame_number == total_frames):
                elapsed = perf_counter() - started_at
                percent = (frame_number / total_frames * 100) if total_frames else 0
                eta_seconds = (elapsed * (total_frames - frame_number) / frame_number) if total_frames and frame_number else None
                progress_callback({"frame_number": frame_number, "total_frames": total_frames, "percent": percent, "eta_seconds": eta_seconds})
    finally:
        cap.release()
        writer.release()

    return output_video_path


if __name__ == "__main__":
    process_video(config.VIDEO_PATH, config.OUTPUT_VIDEO)
