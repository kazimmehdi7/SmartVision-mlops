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
    Used for live streaming to browser via MJPEG
    """
    cap = cv2.VideoCapture(video_path)

    if not cap.isOpened():
        logger.error(f"Failed to open video: {video_path}")
        return

    # Get dimensions and initialize modules
    width  = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    initialize_modules(width, height)

    state["is_processing"] = True

    while True:
        ret, frame = cap.read()

        if not ret:
            # Loop video when it ends
            cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            continue

        # Step 1 — Detect objects
        _, detections = state["detector"].detect_image_array(frame)

        # Step 2 — Track objects
        tracked_objects = state["tracker"].update(detections, frame)

        # Step 3 — Draw tracking boxes
        frame = draw_tracks(frame, tracked_objects)

        # Step 4 — Draw analytics overlays
        frame = state["analytics"].draw_analytics(frame, tracked_objects)

        # Step 5 — Save latest analytics summary
        state["latest_summary"] = state["analytics"].get_summary()

        # Resize for streaming
        frame = cv2.resize(frame, (1280, 720))

        # Encode frame as JPEG for streaming
        _, buffer = cv2.imencode(".jpg", frame)
        frame_bytes = buffer.tobytes()

        # Yield frame in MJPEG format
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
    Check if server is running
    """
    return {"status": "ok", "message": "SmartVision API is running"}


@app.post("/upload-video")
async def upload_video(file: UploadFile = File(...)):
    """
    Upload a video file for processing
    """
    # Validate file type
    if not file.filename.endswith((".mp4", ".avi", ".mov", ".mkv")):
        raise HTTPException(
            status_code=400,
            detail="Invalid file type. Use mp4, avi, mov or mkv"
        )

    # Save uploaded file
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


@app.get("/stream")
def stream_video():
    """
    Stream processed video as MJPEG
    Access in browser: http://localhost:8000/stream
    """
    if not state["video_path"]:
        raise HTTPException(
            status_code=400,
            detail="No video uploaded. Use /upload-video first"
        )

    return StreamingResponse(
        generate_frames(state["video_path"]),
        media_type="multipart/x-mixed-replace; boundary=frame"
    )


@app.get("/analytics")
def get_analytics():
    """
    Get latest analytics summary as JSON
    """
    if not state["latest_summary"]:
        return JSONResponse(content={"message": "No analytics yet"})

    return JSONResponse(content=state["latest_summary"])


@app.get("/reset")
def reset():
    """
    Reset all analytics state
    """
    state["tracker"]   = None
    state["analytics"] = None
    state["latest_summary"] = {}
    logger.info("State reset!")
    return {"message": "Reset successful"}