"""Shared-memory layout for worker → main process frame IPC."""

from __future__ import annotations

import struct
from multiprocessing.shared_memory import SharedMemory

import numpy as np

HEADER_BYTES = 4
_SEQ_FMT = "<I"


def frame_payload_bytes(width: int, height: int) -> int:
    return width * height * 3


def shm_total_bytes(width: int, height: int) -> int:
    return HEADER_BYTES + frame_payload_bytes(width, height)


def allocate_shm(width: int, height: int) -> SharedMemory:
    return SharedMemory(create=True, size=shm_total_bytes(width, height))


def read_frame_seq(shm: SharedMemory) -> int:
    return struct.unpack_from(_SEQ_FMT, shm.buf, 0)[0]


def write_frame_seq(shm: SharedMemory, seq: int) -> None:
    struct.pack_into(_SEQ_FMT, shm.buf, 0, seq & 0xFFFFFFFF)


def shm_frame_view(shm: SharedMemory, width: int, height: int) -> np.ndarray:
    offset = HEADER_BYTES
    return np.ndarray(
        (height, width, 3),
        dtype=np.uint8,
        buffer=shm.buf,
        offset=offset,
    )


def copy_frame_from_shm(shm: SharedMemory, width: int, height: int) -> np.ndarray:
    return shm_frame_view(shm, width, height).copy()
