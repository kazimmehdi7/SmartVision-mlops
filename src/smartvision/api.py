"""FastAPI service: create a session, watch its stream, read its analytics."""

import logging
import uuid
from collections.abc import AsyncIterator, Iterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated

from fastapi import APIRouter, Depends, FastAPI, HTTPException, Request, Response, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest
from pydantic import BaseModel
from starlette.concurrency import run_in_threadpool
from starlette.types import Receive, Scope, Send

from smartvision import __version__
from smartvision.config import Settings, get_settings
from smartvision.detector import Detector
from smartvision.embedder import AppearanceEmbedder
from smartvision.sessions import Session, SessionManager, Status, TooManySessions, encode_jpeg
from smartvision.sources import SourceKind, validate_camera_url

logger = logging.getLogger(__name__)

VIDEO_SUFFIXES = {".mp4", ".avi", ".mov", ".mkv"}
CHUNK_BYTES = 1024 * 1024

router = APIRouter(prefix="/api")


class CameraRequest(BaseModel):
    url: str


class SessionCreated(BaseModel):
    session_id: str
    source: SourceKind


class AnalyticsSummary(BaseModel):
    status: Status
    error: str | None = None
    fps: float = 0
    frames: int = 0
    total_tracked: int = 0
    current_counts: dict[str, int] = {}
    line_cross_down: int = 0
    line_cross_up: int = 0
    dwell_times: dict[str, float] = {}


class StreamResponse(StreamingResponse):
    """MJPEG response that always frees the camera and session, even if the client vanishes."""

    def __init__(self, session: Session, frames: Iterator, quality: int):
        self._session = session
        self._frames = frames
        super().__init__(
            self._parts(quality), media_type="multipart/x-mixed-replace; boundary=frame"
        )

    def _parts(self, quality: int) -> Iterator[bytes]:
        for frame in self._frames:
            jpeg = encode_jpeg(frame, quality)
            yield b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + jpeg + b"\r\n"

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        try:
            await super().__call__(scope, receive, send)
        finally:
            self._frames.close()
            self._session.release()


def get_session(session_id: str, request: Request) -> Session:
    session = request.app.state.sessions.get(session_id)
    if session is None:
        raise HTTPException(404, "Session not found")
    return session


SessionDep = Annotated[Session, Depends(get_session)]


def _register(request: Request, session: Session) -> SessionCreated:
    try:
        request.app.state.sessions.add(session)
    except TooManySessions as error:
        session.close()
        raise HTTPException(503, "All video sessions are busy, try again later") from error
    return SessionCreated(session_id=session.id, source=session.kind)


async def _save_upload(file: UploadFile, path: Path, limit_bytes: int) -> None:
    """Copy an upload to disk in chunks, removing the partial file on failure."""
    written = 0
    try:
        with path.open("wb") as output:
            while chunk := await file.read(CHUNK_BYTES):
                written += len(chunk)
                if written > limit_bytes:
                    raise HTTPException(413, f"Video exceeds {limit_bytes // CHUNK_BYTES} MB")
                await run_in_threadpool(output.write, chunk)
    except BaseException:
        path.unlink(missing_ok=True)
        raise


@router.post("/sessions/upload", status_code=201)
async def create_from_upload(file: UploadFile, request: Request) -> SessionCreated:
    """Upload an mp4, avi, mov or mkv file."""
    settings: Settings = request.app.state.settings
    suffix = Path(file.filename or "").suffix.lower()
    if suffix not in VIDEO_SUFFIXES:
        raise HTTPException(415, "Use an mp4, avi, mov or mkv file")
    # The client's filename is never used on disk.
    path = settings.upload_dir / f"{uuid.uuid4().hex}{suffix}"
    await _save_upload(file, path, settings.max_upload_mb * CHUNK_BYTES)
    return _register(request, Session(SourceKind.FILE, str(path)))


@router.post("/sessions/webcam", status_code=201)
def create_from_webcam(request: Request) -> SessionCreated:
    """Use the webcam attached to the machine running this API."""
    return _register(request, Session(SourceKind.WEBCAM))


@router.post("/sessions/camera", status_code=201)
def create_from_camera(body: CameraRequest, request: Request) -> SessionCreated:
    """Use a network camera, e.g. http://192.168.0.105:8080/video from a phone app."""
    try:
        url = validate_camera_url(body.url)
    except ValueError as error:
        raise HTTPException(422, str(error)) from error
    return _register(request, Session(SourceKind.IP_CAMERA, url))


@router.get("/sessions/{session_id}/stream", response_class=StreamingResponse)
def stream(session: SessionDep, request: Request) -> StreamResponse:
    """Process the source from its start and stream annotated frames as MJPEG."""
    if not session.acquire():
        raise HTTPException(409, "This session is already being streamed")
    state = request.app.state
    frames = session.frames(state.detector, state.embedder, state.settings)
    return StreamResponse(session, frames, state.settings.jpeg_quality)


@router.get("/sessions/{session_id}/analytics")
def analytics(session: SessionDep) -> AnalyticsSummary:
    return AnalyticsSummary(**session.summary())


@router.get("/sessions/{session_id}/heatmap", response_class=Response)
def heatmap(session: SessionDep, request: Request) -> Response:
    """Latest frame blended with accumulated activity, as a JPEG."""
    image = session.heatmap()
    if image is None:
        raise HTTPException(404, "No frames processed yet")
    jpeg = encode_jpeg(image, request.app.state.settings.jpeg_quality)
    return Response(jpeg, media_type="image/jpeg", headers={"Cache-Control": "no-store"})


@router.delete("/sessions/{session_id}", status_code=204)
def delete_session(session_id: str, request: Request) -> None:
    """Stop the stream and delete any uploaded file."""
    if not request.app.state.sessions.remove(session_id):
        raise HTTPException(404, "Session not found")


def health() -> dict[str, str]:
    return {"status": "ok", "version": __version__}


def prometheus_metrics() -> Response:
    return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)


def create_app(
    settings: Settings | None = None,
    detector: Detector | None = None,
    embedder: AppearanceEmbedder | None = None,
) -> FastAPI:
    """Build the app. Tests pass in a fake detector and embedder."""
    settings = settings or get_settings()

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        settings.upload_dir.mkdir(parents=True, exist_ok=True)
        app.state.settings = settings
        app.state.sessions = SessionManager(settings.max_sessions)
        app.state.detector = detector or Detector(
            settings.weights, settings.confidence, settings.image_size, settings.device
        )
        app.state.embedder = embedder or AppearanceEmbedder(settings.device)
        yield
        app.state.sessions.close_all()

    app = FastAPI(
        title="SmartVision API",
        description="Real-time object detection, tracking and analytics",
        version=__version__,
        lifespan=lifespan,
    )
    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origins,
        allow_methods=["GET", "POST", "DELETE"],
        allow_headers=["Content-Type"],
    )
    app.include_router(router)
    app.get("/health")(health)
    app.get("/metrics", include_in_schema=False)(prometheus_metrics)
    return app
