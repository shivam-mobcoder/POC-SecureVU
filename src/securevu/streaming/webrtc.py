"""WebRTC live streaming via aiortc."""

from __future__ import annotations

import asyncio
import logging
import threading
import time
from typing import Any

import numpy as np
from aiortc import RTCPeerConnection, RTCSessionDescription, VideoStreamTrack
from av import VideoFrame

logger = logging.getLogger(__name__)


class SharedFrameBuffer:
    """Thread-safe latest-frame store for WebRTC.

    Uses a lightweight threading.Lock (not asyncio.Lock) because the writer
    is a plain thread (sync_frames) while the reader is an asyncio coroutine.
    The lock is held only for a pointer swap, so contention is negligible.
    """

    def __init__(self) -> None:
        self._frames: dict[str, np.ndarray] = {}
        self._lock = threading.Lock()

    async def set_frame(self, camera_id: str, frame: np.ndarray) -> None:
        with self._lock:
            self._frames[camera_id] = frame

    def set_frame_sync(self, camera_id: str, frame: np.ndarray) -> None:
        with self._lock:
            self._frames[camera_id] = frame  # no copy — caller already owns this array

    async def get_frame(self, camera_id: str) -> np.ndarray | None:
        with self._lock:
            return self._frames.get(camera_id)  # return reference; VideoFrame.from_ndarray copies internally

    def get_frame_sync(self, camera_id: str) -> np.ndarray | None:
        with self._lock:
            return self._frames.get(camera_id)


class CameraVideoTrack(VideoStreamTrack):
    kind = "video"

    def __init__(self, camera_id: str, frame_buffer: SharedFrameBuffer, fps: int = 30) -> None:
        super().__init__()
        self.camera_id = camera_id
        self.frame_buffer = frame_buffer
        self.fps = fps
        self._start = time.time()
        self._timestamp = 0

    async def recv(self) -> VideoFrame:
        pts, time_base = await self.next_timestamp()
        frame = await self.frame_buffer.get_frame(self.camera_id)
        if frame is None:
            frame = np.zeros((480, 640, 3), dtype=np.uint8)
        video_frame = VideoFrame.from_ndarray(frame, format="bgr24")
        video_frame.pts = pts
        video_frame.time_base = time_base
        return video_frame


class WebRTCManager:
    def __init__(
        self,
        frame_buffer: SharedFrameBuffer,
        max_streams: int = 2,
        webrtc_fps: int = 24,
    ) -> None:
        self.frame_buffer = frame_buffer
        self.max_streams = max_streams
        self.webrtc_fps = webrtc_fps
        self.pcs: set[RTCPeerConnection] = set()

    async def handle_offer(self, camera_id: str, offer: dict[str, Any]) -> dict[str, Any]:
        if len(self.pcs) >= self.max_streams:
            raise ValueError(f"Max {self.max_streams} concurrent WebRTC streams")

        pc = RTCPeerConnection()
        self.pcs.add(pc)
        track = CameraVideoTrack(camera_id, self.frame_buffer, fps=self.webrtc_fps)
        pc.addTrack(track)

        @pc.on("connectionstatechange")
        async def on_connectionstatechange() -> None:
            if pc.connectionState in ("failed", "closed"):
                await pc.close()
                self.pcs.discard(pc)

        await pc.setRemoteDescription(RTCSessionDescription(sdp=offer["sdp"], type=offer["type"]))
        answer = await pc.createAnswer()
        await pc.setLocalDescription(answer)
        return {"sdp": pc.localDescription.sdp, "type": pc.localDescription.type}

    async def close_all(self) -> None:
        for pc in list(self.pcs):
            await pc.close()
        self.pcs.clear()


from pydantic import BaseModel


class OfferBody(BaseModel):
    camera_id: str
    sdp: str
    type: str


def register_webrtc_routes(app: Any, manager: WebRTCManager) -> None:
    from fastapi import HTTPException

    @app.post("/webrtc/offer")
    async def webrtc_offer(body: OfferBody) -> dict[str, str]:
        try:
            return await manager.handle_offer(
                body.camera_id,
                {"sdp": body.sdp, "type": body.type},
            )
        except ValueError as exc:
            raise HTTPException(status_code=429, detail=str(exc)) from exc
