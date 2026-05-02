import cv2
import numpy as np
from ultralytics import YOLO
import logging

# Logging setup
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class Detector:
    """
    YOLOv8 based Object Detector
    Handles: Image, Video, Webcam, and raw frame arrays
    """

    def __init__(self, model_size="yolov8n.pt", confidence=0.5):
        """
        model_size options:
        yolov8n.pt → nano  (fastest, less accurate)
        yolov8s.pt → small
        yolov8m.pt → medium
        yolov8l.pt → large
        yolov8x.pt → xlarge (slowest, most accurate)
        """
        self.confidence = confidence
        self.model_size = model_size

        logger.info(f"Loading YOLOv8 model: {model_size}")
        self.model = YOLO(model_size)
        logger.info("Model loaded successfully!")

        # Assign unique color to each of the 80 COCO classes
        np.random.seed(42)
        self.colors = np.random.randint(
            0, 255,
            size=(80, 3),
            dtype=np.uint8
        )

    def draw_box(self, frame, box, class_id, class_name, confidence):
        """
        Draw bounding box and label on the frame
        """
        x1, y1, x2, y2 = map(int, box)

        # Get unique color for this class
        color = self.colors[class_id % 80].tolist()

        # Draw bounding box rectangle
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)

        # Build label string with class name and confidence
        label = f"{class_name} {confidence:.2f}"

        # Measure label size to draw background rectangle
        (label_w, label_h), _ = cv2.getTextSize(
            label,
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6, 2
        )

        # Draw filled rectangle behind label for readability
        cv2.rectangle(
            frame,
            (x1, y1 - label_h - 10),
            (x1 + label_w, y1),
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

    def process_results(self, frame, results):
        """
        Process raw YOLOv8 results into structured detections
        Returns: annotated frame, list of detection dictionaries
        """
        detections = []

        for result in results:
            boxes = result.boxes

            # Skip if no boxes detected
            if boxes is None:
                continue

            for box in boxes:
                # Filter out low confidence detections
                conf = float(box.conf[0])
                if conf < self.confidence:
                    continue

                # Extract box coordinates
                x1, y1, x2, y2 = box.xyxy[0].tolist()

                # Get class id and name
                class_id = int(box.cls[0])
                class_name = self.model.names[class_id]

                # Store detection as structured dictionary
                detection = {
                    "class_id": class_id,
                    "class_name": class_name,
                    "confidence": round(conf, 2),
                    "box": [x1, y1, x2, y2]
                }
                detections.append(detection)

                # Draw box on frame
                frame = self.draw_box(
                    frame, [x1, y1, x2, y2],
                    class_id, class_name, conf
                )

        return frame, detections

    def detect_image(self, image_path, save_path=None):
        """
        Run detection on a single image file
        """
        logger.info(f"Processing image: {image_path}")

        # Load image from disk
        frame = cv2.imread(image_path)
        if frame is None:
            logger.error(f"Failed to load image: {image_path}")
            return None, []

        # Run YOLOv8 inference
        results = self.model(frame, verbose=False)
        frame, detections = self.process_results(frame, results)

        # Save annotated image if output path provided
        if save_path:
            cv2.imwrite(save_path, frame)
            logger.info(f"Result saved to: {save_path}")

        logger.info(f"Total objects detected: {len(detections)}")
        return frame, detections

    def detect_image_array(self, frame):
        """
        Run detection directly on a numpy frame array
        Used by the tracker module to process live frames
        """
        # Run YOLOv8 inference on raw frame
        results = self.model(frame, verbose=False)

        # Process and return annotated frame with detections
        frame, detections = self.process_results(frame, results)
        return frame, detections

    def detect_video(self, video_path, save_path=None, show=True):
        """
        Run detection on a video file frame by frame
        """
        logger.info(f"Processing video: {video_path}")

        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            logger.error(f"Failed to open video: {video_path}")
            return

        # Setup video writer if output path is provided
        writer = None
        if save_path:
            width  = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            fps    = int(cap.get(cv2.CAP_PROP_FPS))
            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
            writer = cv2.VideoWriter(
                save_path, fourcc, fps, (width, height)
            )

        frame_count = 0

        while True:
            ret, frame = cap.read()

            # Stop when video ends
            if not ret:
                break

            # Run detection on current frame
            results = self.model(frame, verbose=False)
            frame, detections = self.process_results(frame, results)

            # Display frame count and detection count on screen
            frame_count += 1
            cv2.putText(
                frame,
                f"Frame: {frame_count} | Objects: {len(detections)}",
                (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8, (0, 255, 0), 2
            )

            # Write frame to output video
            if writer:
                writer.write(frame)

            # Show live window if enabled
            if show:
                cv2.imshow("SmartVision - Detection", frame)
                # Press Q to stop early
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break

        # Release all resources
        cap.release()
        if writer:
            writer.release()
        cv2.destroyAllWindows()
        logger.info("Video processing complete!")

    def detect_webcam(self, camera_id=0):
        """
        Run real-time detection on live webcam feed
        Press Q to quit
        """
        logger.info("Starting webcam detection — Press Q to quit")

        # Try different camera indexes for Windows compatibility
        cap = None
        for i in [0, 1, 2]:
            cap = cv2.VideoCapture(i, cv2.CAP_DSHOW)
            if cap.isOpened():
                logger.info(f"Webcam found at index: {i}")
                break

        if not cap or not cap.isOpened():
            logger.error("No webcam found! Check connection.")
            return

        # Skip first few frames for camera warmup
        for _ in range(5):
            cap.read()

        while True:
            ret, frame = cap.read()

            if not ret or frame is None:
                logger.warning("Frame capture failed, retrying...")
                continue

            # Run detection on live frame
            results = self.model(frame, verbose=False)
            frame, detections = self.process_results(frame, results)

            # Show object count on screen
            cv2.putText(
                frame,
                f"Objects: {len(detections)} | Press Q to quit",
                (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8, (0, 255, 0), 2
            )

            cv2.imshow("SmartVision - Live Detection", frame)

            # Press Q to stop
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

        # Release webcam and close windows
        cap.release()
        cv2.destroyAllWindows()
        logger.info("Webcam stopped!")


# ========================
# Quick test entry point
# ========================
if __name__ == "__main__":

    # Initialize detector with nano model
    detector = Detector(model_size="yolov8n.pt", confidence=0.5)

    print("\nWhat do you want to test?")
    print("1 → Webcam")
    print("2 → Video file")

    choice = input("Choice (1/2): ")

    if choice == "1":
        detector.detect_webcam()

    elif choice == "2":
        path = input("Enter video path: ")
        detector.detect_video(path, save_path="output.mp4")