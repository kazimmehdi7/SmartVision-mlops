import cv2
import numpy as np
from collections import defaultdict
import time
import logging
import os
import sys

# Add src folder to path so all modules can be imported
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

logger = logging.getLogger(__name__)


class Analytics:
    """
    Real-time analytics engine for tracked objects
    Computes: object counts, line crossing, heatmap, dwell time, FPS
    """

    def __init__(self, frame_width, frame_height):
        """
        Initialize analytics with frame dimensions
        """
        self.frame_width  = frame_width
        self.frame_height = frame_height

        # Object count per class
        self.class_counts = defaultdict(int)

        # Total unique object IDs seen so far
        self.unique_ids = set()

        # Track history — stores center points per track ID
        self.track_history = defaultdict(list)

        # Dwell time — how long each object has been tracked
        self.track_start_time = {}

        # Line crossing counter
        self.line_y          = frame_height // 2
        self.line_cross_up   = 0
        self.line_cross_down = 0
        self.prev_centers    = {}

        # Heatmap accumulator
        self.heatmap = np.zeros(
            (frame_height, frame_width),
            dtype=np.float32
        )

        # FPS tracking
        self.fps_start_time  = time.time()
        self.fps_frame_count = 0
        self.current_fps     = 0.0

        logger.info("Analytics engine initialized!")

    def get_center(self, box):
        """
        Calculate center point of a bounding box
        """
        x1, y1, x2, y2 = box
        cx = int((x1 + x2) / 2)
        cy = int((y1 + y2) / 2)
        return cx, cy

    def update_fps(self):
        """
        Calculate and update current FPS
        """
        self.fps_frame_count += 1
        elapsed = time.time() - self.fps_start_time

        # Update FPS every second
        if elapsed >= 1.0:
            self.current_fps     = self.fps_frame_count / elapsed
            self.fps_frame_count = 0
            self.fps_start_time  = time.time()

    def update_counts(self, tracked_objects):
        """
        Update class counts and unique object IDs
        """
        # Reset per-frame counts
        self.class_counts = defaultdict(int)

        for obj in tracked_objects:
            class_name = obj["class_name"]
            track_id   = obj["track_id"]

            # Count current objects per class
            self.class_counts[class_name] += 1

            # Track unique IDs seen across entire video
            self.unique_ids.add(track_id)

    def update_heatmap(self, tracked_objects):
        """
        Update heatmap based on object center positions
        Brighter areas = more activity
        """
        for obj in tracked_objects:
            cx, cy = self.get_center(obj["box"])

            # Add blob at object center with radius 30
            radius = 30
            y1 = max(0, cy - radius)
            y2 = min(self.frame_height, cy + radius)
            x1 = max(0, cx - radius)
            x2 = min(self.frame_width,  cx + radius)

            # Increment heatmap in that region
            self.heatmap[y1:y2, x1:x2] += 1.0

    def update_dwell_time(self, tracked_objects):
        """
        Track how long each object has been present
        """
        current_time = time.time()
        active_ids   = set()

        for obj in tracked_objects:
            track_id = obj["track_id"]
            active_ids.add(track_id)

            # Start timer for new objects
            if track_id not in self.track_start_time:
                self.track_start_time[track_id] = current_time

        # Remove timers for objects no longer tracked
        gone_ids = set(self.track_start_time.keys()) - active_ids
        for tid in gone_ids:
            del self.track_start_time[tid]

    def get_dwell_times(self):
        """
        Return dwell time in seconds for each active tracked object
        """
        current_time = time.time()
        return {
            tid: round(current_time - start, 1)
            for tid, start in self.track_start_time.items()
        }

    def update_line_crossing(self, tracked_objects):
        """
        Count objects crossing the horizontal counting line
        Up = moving toward top of frame
        Down = moving toward bottom of frame
        """
        for obj in tracked_objects:
            track_id = obj["track_id"]
            cx, cy   = self.get_center(obj["box"])

            if track_id in self.prev_centers:
                prev_cy = self.prev_centers[track_id]

                # Check if object crossed the line
                crossed_down = prev_cy < self.line_y <= cy
                crossed_up   = prev_cy > self.line_y >= cy

                if crossed_down:
                    self.line_cross_down += 1
                    logger.info(f"ID:{track_id} crossed DOWN")

                if crossed_up:
                    self.line_cross_up += 1
                    logger.info(f"ID:{track_id} crossed UP")

            # Update previous center position
            self.prev_centers[track_id] = cy

    def get_heatmap_overlay(self, frame):
        """
        Generate colored heatmap overlay blended on frame
        """
        # Normalize heatmap to 0-255
        heatmap_norm = cv2.normalize(
            self.heatmap, None,
            0, 255,
            cv2.NORM_MINMAX
        ).astype(np.uint8)

        # Apply JET colormap — blue to red
        heatmap_colored = cv2.applyColorMap(
            heatmap_norm,
            cv2.COLORMAP_JET
        )

        # Blend heatmap with original frame
        overlay = cv2.addWeighted(frame, 0.6, heatmap_colored, 0.4, 0)
        return overlay

    def draw_analytics(self, frame, tracked_objects):
        """
        Draw all analytics overlays on frame
        """
        # Update all analytics modules
        self.update_fps()
        self.update_counts(tracked_objects)
        self.update_heatmap(tracked_objects)
        self.update_dwell_time(tracked_objects)
        self.update_line_crossing(tracked_objects)

        # Draw counting line across full frame width
        cv2.line(
            frame,
            (0, self.line_y),
            (self.frame_width, self.line_y),
            (0, 255, 255), 2
        )
        cv2.putText(
            frame, "Counting Line",
            (10, self.line_y - 10),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6, (0, 255, 255), 2
        )

        # Stats panel position — top right corner
        panel_x = self.frame_width - 280
        panel_y = 10

        # Black background rectangle for readability
        cv2.rectangle(
            frame,
            (panel_x - 10, panel_y),
            (self.frame_width - 5, panel_y + 160),
            (0, 0, 0), -1
        )

        # FPS display
        cv2.putText(
            frame,
            f"FPS: {self.current_fps:.1f}",
            (panel_x, panel_y + 25),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7, (0, 255, 0), 2
        )

        # Total unique objects tracked
        cv2.putText(
            frame,
            f"Total Tracked: {len(self.unique_ids)}",
            (panel_x, panel_y + 55),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7, (255, 255, 255), 2
        )

        # Line crossing downward count
        cv2.putText(
            frame,
            f"Cross Down: {self.line_cross_down}",
            (panel_x, panel_y + 85),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7, (0, 100, 255), 2
        )

        # Line crossing upward count
        cv2.putText(
            frame,
            f"Cross Up: {self.line_cross_up}",
            (panel_x, panel_y + 115),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7, (255, 100, 0), 2
        )

        # Per class object counts
        y_offset = panel_y + 145
        for class_name, count in self.class_counts.items():
            cv2.putText(
                frame,
                f"{class_name}: {count}",
                (panel_x, y_offset),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6, (200, 200, 200), 2
            )
            y_offset += 25

        # Draw dwell time below each tracked object box
        dwell_times = self.get_dwell_times()
        for obj in tracked_objects:
            track_id        = obj["track_id"]
            x1, y1, x2, y2 = obj["box"]

            if track_id in dwell_times:
                dwell = dwell_times[track_id]
                cv2.putText(
                    frame,
                    f"{dwell}s",
                    (x1, y2 + 20),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.5, (255, 255, 0), 1
                )

        return frame

    def get_summary(self):
        """
        Return analytics summary as dictionary
        Used by FastAPI to serve data to frontend
        """
        return {
            "fps"            : round(self.current_fps, 1),
            "total_tracked"  : len(self.unique_ids),
            "current_counts" : dict(self.class_counts),
            "line_cross_down": self.line_cross_down,
            "line_cross_up"  : self.line_cross_up,
            "dwell_times"    : self.get_dwell_times()
        }


# ========================
# Quick test entry point
# ========================
if __name__ == "__main__":

    from detection.detector import Detector
    from tracking.tracking import Tracker, draw_tracks

    print("\nAnalytics Test")
    print("1 → Webcam")
    print("2 → Video file")

    choice = input("Choice (1/2): ")

    if choice == "1":
        cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
    else:
        path = input("Video path: ")
        cap  = cv2.VideoCapture(path)

    if not cap.isOpened():
        print("Failed to open camera or video!")
        exit()

    # Get frame dimensions for analytics initialization
    width  = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    # Initialize all three modules
    detector  = Detector(model_size="yolov8n.pt", confidence=0.5)
    tracker   = Tracker(max_age=30)
    analytics = Analytics(frame_width=width, frame_height=height)

    print("\nPress Q to quit | Press H to toggle heatmap")
    show_heatmap = False

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        # Step 1 — Run object detection on current frame
        _, detections = detector.detect_image_array(frame)

        # Step 2 — Update tracker with new detections
        tracked_objects = tracker.update(detections, frame)

        # Step 3 — Draw tracking boxes on frame
        frame = draw_tracks(frame, tracked_objects)

        # Step 4 — Draw analytics overlays on frame
        frame = analytics.draw_analytics(frame, tracked_objects)

        # Step 5 — Show heatmap overlay if H was pressed
        if show_heatmap:
            frame = analytics.get_heatmap_overlay(frame)

        # Resize frame for proper display
        frame = cv2.resize(frame, (1280, 720))

        cv2.imshow("SmartVision - Analytics", frame)

        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break
        elif key == ord("h"):
            # Toggle heatmap on/off
            show_heatmap = not show_heatmap
            logger.info(f"Heatmap: {'ON' if show_heatmap else 'OFF'}")

    # Print final analytics summary
    print("\n--- Final Analytics Summary ---")
    summary = analytics.get_summary()
    for key, value in summary.items():
        print(f"{key}: {value}")

    cap.release()
    cv2.destroyAllWindows()