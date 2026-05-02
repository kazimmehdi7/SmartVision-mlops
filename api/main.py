import cv2
import time
import logging
import os
import sys
import threading
from pathlib import Path
from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.responses import StreamingResponse, JSONResponse
from fastapi.middleware.cors import CORSMiddleware

# Add src to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "../src"))

from detection.detector import Detector
from tracking.tracking import Tracker, draw_tracks
from analytics.analytics import Analytics

# Logging setup
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# FastAPI app
app = FastAPI(
    title="SmartVision API",
    description="Real-time object detection, tracking and analytics",
    version="1.0.0"
)

# Allow frontend to connect
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# Upload folder
UPLOAD_DIR = Path("uploads")
UPLOAD_DIR.mkdir(exist_ok=True)

# Global state
state = {
    "detector"       : None,
    "tracker"        : None,
    "analytics"      : None,
    "video_path"     : None,
    "is_processing"  : False,
    "latest_summary" : {}
}


def initialize_modules(width, height):
    """
    Initialize detector, tracker and analytics modules
    """
    state["detector"]  = Detector(model_size="yolov8n.pt", confidence=0.5)
    state["tracker"]   = Tracker(max_age=30)
    state["analytics"] = Analytics(frame_width=width, frame_height=height)
    logger.info("All modules initialized!")


def generate_frames(video_path):
    """
    Generator function that yields processed video frames
    Supports:
      - Video file  → local mp4/avi/mov/mkv
      - Webcam      → PC ka camera
      - IP Camera   → Mobile camera via IP Webcam app
    """
    # Decide source type
    if video_path == "webcam":
        # PC webcam — Windows ke liye CAP_DSHOW
        cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
        logger.info("Opening PC webcam...")

    elif video_path.startswith("http"):
        # Mobile IP camera — IP Webcam app
        cap = cv2.VideoCapture(video_path)
        logger.info(f"Connecting to IP camera: {video_path}")

    else:
        # Local video file
        cap = cv2.VideoCapture(video_path)
        logger.info(f"Opening video file: {video_path}")

    if not cap.isOpened():
        logger.error("Failed to open video source!")
        return

    # Get frame dimensions for analytics
    width  = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    initialize_modules(width, height)

    state["is_processing"] = True

    while True:
        ret, frame = cap.read()

        if not ret:
            if video_path == "webcam" or video_path.startswith("http"):
                # Camera frame failed — retry
                logger.warning("Frame capture failed, retrying...")
                continue
            else:
                # Video ended — loop back to start
                cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                continue

        # Step 1 — Detect objects in frame
        _, detections = state["detector"].detect_image_array(frame)

        # Step 2 — Track detected objects across frames
        tracked_objects = state["tracker"].update(detections, frame)

        # Step 3 — Draw tracking boxes and IDs
        frame = draw_tracks(frame, tracked_objects)

        # Step 4 — Draw analytics overlays on frame
        frame = state["analytics"].draw_analytics(frame, tracked_objects)

        # Step 5 — Save latest analytics for API
        state["latest_summary"] = state["analytics"].get_summary()

        # Resize for consistent streaming resolution
        frame = cv2.resize(frame, (1280, 720))

        # Encode frame as JPEG
        _, buffer = cv2.imencode(".jpg", frame)
        frame_bytes = buffer.tobytes()

        # Yield frame in MJPEG format for browser
        yield (
            b"--frame\r\n"
            b"Content-Type: image/jpeg\r\n\r\n" +
            frame_bytes +
            b"\r\n"
        )

    cap.release()
    state["is_processing"] = False


# ========================
# API Endpoints
# ========================

@app.get("/health")
def health_check():
    """
    Check if API server is running
    """
    return {"status": "ok", "message": "SmartVision API is running"}


@app.post("/upload-video")
async def upload_video(file: UploadFile = File(...)):
    """
    Upload a video file for processing
    Supported formats: mp4, avi, mov, mkv
    """
    # Validate file type
    if not file.filename.endswith((".mp4", ".avi", ".mov", ".mkv")):
        raise HTTPException(
            status_code=400,
            detail="Invalid file type. Use mp4, avi, mov or mkv"
        )

    # Save uploaded file to disk
    save_path = UPLOAD_DIR / file.filename
    with open(save_path, "wb") as f:
        content = await file.read()
        f.write(content)

    state["video_path"] = str(save_path)
    logger.info(f"Video uploaded: {save_path}")

    return {
        "message"   : "Video uploaded successfully",
        "filename"  : file.filename,
        "video_path": str(save_path)
    }


@app.get("/stream-webcam")
def stream_webcam():
    """
    Activate PC webcam mode for live detection
    Call this then hit /stream to start
    """
    state["video_path"] = "webcam"
    logger.info("PC Webcam mode activated!")
    return {"message": "Webcam mode activated"}


@app.post("/set-ip-camera")
def set_ip_camera(ip_url: str):
    """
    Set mobile IP camera as video source
    Install 'IP Webcam' app on Android
    Start server in app → note IP address
    Pass URL like: http://192.168.0.105:8080/video
    """
    state["video_path"] = ip_url
    logger.info(f"IP Camera set: {ip_url}")
    return {"message": f"IP Camera activated: {ip_url}"}


@app.get("/stream")
def stream_video():
    """
    Stream processed video/webcam/IP camera as MJPEG
    Must call one of these first:
      - /upload-video
      - /stream-webcam
      - /set-ip-camera
    """
    if not state["video_path"]:
        raise HTTPException(
            status_code=400,
            detail="No source selected. Upload video, use webcam, or set IP camera"
        )

    return StreamingResponse(
        generate_frames(state["video_path"]),
        media_type="multipart/x-mixed-replace; boundary=frame"
    )


@app.get("/analytics")
def get_analytics():
    """
    Get latest analytics summary as JSON
    Auto updates every frame during streaming
    """
    if not state["latest_summary"]:
        return JSONResponse(content={"message": "No analytics yet"})

    return JSONResponse(content=state["latest_summary"])


@app.get("/reset")
def reset():
    """
    Reset all state
    Call before switching between video sources
    """
    state["tracker"]        = None
    state["analytics"]      = None
    state["video_path"]     = None
    state["is_processing"]  = False
    state["latest_summary"] = {}
    logger.info("State reset successfully!")
    return {"message": "Reset successful"}