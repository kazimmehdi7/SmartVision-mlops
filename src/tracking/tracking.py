import numpy as np
from deep_sort_realtime.deepsort_tracker import DeepSort
import logging

logger = logging.getLogger(__name__)


class Tracker:
    """
    DeepSORT based Object Tracker
    Assigns unique ID to each detected object
    and tracks it across frames
    """

    def __init__(self, max_age=30):
        """
        max_age = number of frames to keep tracking
                  an object even if it disappears
        """
        self.tracker = DeepSort(
            max_age=max_age,
            n_init=3,               # Frames before track is confirmed
            nms_max_overlap=1.0,
            max_cosine_distance=0.3,
        )
        logger.info("DeepSORT Tracker initialized!")

    def update(self, detections, frame):
        """
        Takes detections and returns tracked objects with unique IDs

        Input detections format:
        [
          {class_id, class_name, confidence, box:[x1,y1,x2,y2]},
          ...
        ]

        Output tracks format:
        [
          {track_id, class_name, box:[x1,y1,x2,y2]},
          ...
        ]
        """

        if not detections:
            return []

        # Convert detections to DeepSORT input format
        # Expected format: ([x1,y1,w,h], confidence, class_name)
        deep_sort_input = []
        for det in detections:
            x1, y1, x2, y2 = det["box"]
            w = x2 - x1
            h = y2 - y1
            deep_sort_input.append((
                [x1, y1, w, h],
                det["confidence"],
                det["class_name"]
            ))

        # Update tracker with new detections
        raw_tracks = self.tracker.update_tracks(
            deep_sort_input,
            frame=frame
        )

        # Build clean output list from confirmed tracks only
        tracked_objects = []
        for track in raw_tracks:

            # Skip unconfirmed tracks
            if not track.is_confirmed():
                continue

            track_id   = track.track_id
            class_name = track.get_det_class()
            ltrb       = track.to_ltrb()  # Returns x1,y1,x2,y2

            tracked_objects.append({
                "track_id"  : track_id,
                "class_name": class_name,
                "box"       : [int(ltrb[0]), int(ltrb[1]),
                               int(ltrb[2]), int(ltrb[3])]
            })

        return tracked_objects


def draw_tracks(frame, tracked_objects):
    """
    Draw bounding boxes and track IDs on frame
    Each object gets a unique color based on its track ID
    """
    import cv2

    for obj in tracked_objects:
        x1, y1, x2, y2 = obj["box"]
        track_id        = obj["track_id"]
        class_name      = obj["class_name"]

        # Generate unique color for each track ID
        np.random.seed(int(track_id) * 10)
        color = tuple(np.random.randint(100, 255, 3).tolist())

        # Draw bounding box
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)

        # Build label with track ID and class name
        label = f"ID:{track_id} {class_name}"

        # Measure label size for background rectangle
        (lw, lh), _ = cv2.getTextSize(
            label,
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6, 2
        )

        # Draw filled background behind label
        cv2.rectangle(
            frame,
            (x1, y1 - lh - 10),
            (x1 + lw, y1),
            color, -1
        )

        # Draw label text in white
        cv2.putText(
            frame, label,
            (x1, y1 - 5),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6, (255, 255, 255), 2
        )

    return frame


# ========================
# Quick test entry point
# ========================
if __name__ == "__main__":
    import cv2
    import sys
    import os

    # Add parent directory to path for detector import
    sys.path.append(os.path.join(os.path.dirname(__file__), ".."))
    from detection.detector import Detector

    # Initialize detector and tracker
    detector = Detector(model_size="yolov8n.pt", confidence=0.5)
    tracker  = Tracker(max_age=30)

    print("\nDetection + Tracking Test")
    print("1 → Webcam")
    print("2 → Video file")

    choice = input("Choice (1/2): ")

    if choice == "1":
        # Open webcam with DirectShow backend for Windows
        cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
    else:
        path = input("Video path: ")
        cap  = cv2.VideoCapture(path)

    if not cap.isOpened():
        print("Failed to open camera or video!")
        exit()

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        # Step 1 — Run object detection on current frame
        _, detections = detector.detect_image_array(frame)

        # Step 2 — Update tracker with new detections
        tracked_objects = tracker.update(detections, frame)

        # Step 3 — Draw tracking results on frame
        frame = draw_tracks(frame, tracked_objects)

        # Resize frame for better display — avoids zoomed in view
        frame = cv2.resize(frame, (1280, 720))

        # Display tracking count on screen
        cv2.putText(
            frame,
            f"Tracking: {len(tracked_objects)} objects | Press Q to quit",
            (10, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8, (0, 255, 0), 2
        )

        cv2.imshow("SmartVision - Tracking", frame)

        # Press Q to quit
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    # Release resources
    cap.release()
    cv2.destroyAllWindows()