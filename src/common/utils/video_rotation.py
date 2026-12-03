"""
src/common/utils/video_rotation.py

MP4 rotation-metadata detection, without ffmpeg/ffprobe or any new
dependency — just the standard ISO-BMFF box structure (pure struct parsing).

Root cause this fixes: cv2.VideoCapture does not apply a video's rotation
metadata consistently across platforms/builds — a clip recorded upright on
a phone (tagged "display this rotated 90/180/270") decodes correctly via
some OpenCV builds (e.g. the local Windows build used during development)
but decodes as raw, still-rotated sensor frames on others (the Linux/Docker
builds every model in this pipeline actually runs on) — silently feeding
every detector sideways frames for an affected clip while looking completely
normal to a human reviewing playback on their own device.

Rotation is stored in the video track's 'tkhd' box as a 3x3 transform
matrix (ISO/IEC 14496-12 §8.3.2) — this reads that matrix directly rather
than trusting any decoder to apply it.

Usage:
    from common.utils.video_rotation import get_rotation_degrees, apply_rotation

    rotation = get_rotation_degrees(video_path)   # 0, 90, 180, or 270
    frame = apply_rotation(frame, rotation)       # after every cap.read()
"""

from __future__ import annotations

import struct
from pathlib import Path

import cv2
import numpy as np

# tkhd matrix patterns (a, b, c, d — the first 4 of the 9 int32 fixed-point
# values) for each rotation. 0x00010000 == 1.0 in 16.16 fixed point.
_UNITY = 0x00010000
_ROTATION_PATTERNS = {
    (0, _UNITY, 0, 0, _UNITY): 0,
    (90, 0, _UNITY, -_UNITY & 0xFFFFFFFF, 0): 90,
    (180, -_UNITY & 0xFFFFFFFF, 0, 0, -_UNITY & 0xFFFFFFFF): 180,
    (270, 0, -_UNITY & 0xFFFFFFFF, _UNITY, 0): 270,
}
# Flatten to {(a,b,c,d): rotation} for lookup
_MATRIX_TO_ROTATION = {k[1:]: k[0] for k in _ROTATION_PATTERNS}


def _read_box_header(f) -> tuple[int, str, int]:
    """Returns (payload_size, box_type, header_size) for the box at f's
    current position, or raises EOFError at end of file."""
    header = f.read(8)
    if len(header) < 8:
        raise EOFError
    size, box_type = struct.unpack(">I4s", header)
    box_type = box_type.decode("ascii", errors="replace")
    header_size = 8
    if size == 1:
        size = struct.unpack(">Q", f.read(8))[0]
        header_size = 16
    elif size == 0:
        pos = f.tell()
        f.seek(0, 2)
        size = f.tell() - pos + header_size
        f.seek(pos)
    return size - header_size, box_type, header_size


def _find_box(f, end: int, target: str) -> int | None:
    """Search for `target` box type among the boxes starting at f's current
    position up to `end`. Returns the offset of its payload, or None."""
    while f.tell() < end:
        start = f.tell()
        try:
            payload_size, box_type, header_size = _read_box_header(f)
        except EOFError:
            return None
        if box_type == target:
            return f.tell()
        f.seek(start + header_size + payload_size)
    return None


def _tkhd_matrix(f, tkhd_offset: int) -> tuple[int, int, int, int] | None:
    """Extract (a,b,c,d) from a tkhd box's transform matrix, given the
    offset of its payload (right after the 8-byte size+type header).

    The matrix is stored row-major as [a,b,u, c,d,v, x,y,w] (ISO/IEC
    14496-12 §8.3.2) — a and b are the first row, c and d the second, so
    they're NOT the first 4 values read sequentially (that would grab the
    unused 'u' term instead of 'c'); read 5 values and pick indices 0,1,3,4.
    """
    f.seek(tkhd_offset)
    version = f.read(1)[0]
    f.seek(tkhd_offset)
    version_block = 32 if version == 1 else 20
    matrix_offset = tkhd_offset + 4 + version_block + 8 + 2 + 2 + 2 + 2
    f.seek(matrix_offset)
    raw = f.read(20)  # a, b, u, c, d (skip u, the unused 3rd term of row 1)
    if len(raw) < 20:
        return None
    a, b, _u, c, d = struct.unpack(">5i", raw)
    return (a & 0xFFFFFFFF, b & 0xFFFFFFFF, c & 0xFFFFFFFF, d & 0xFFFFFFFF)


def get_rotation_degrees(video_path: str | Path) -> int:
    """
    Returns the clockwise rotation (0, 90, 180, or 270) needed to correct
    this MP4's raw decoded frames to their intended display orientation.

    Returns 0 if no rotation metadata is found, the file isn't a
    box-structured MP4, or parsing fails for any reason — the safe default,
    matching existing behavior for every file that doesn't have this issue.
    """
    try:
        with open(video_path, "rb") as f:
            f.seek(0, 2)
            file_end = f.tell()
            f.seek(0)

            pos = 0
            moov_end = None
            while pos < file_end:
                f.seek(pos)
                start = pos
                payload_size, box_type, header_size = _read_box_header(f)
                if box_type == "moov":
                    moov_offset = pos + header_size
                    moov_end = moov_offset + payload_size
                    break
                pos = start + header_size + payload_size
            if moov_end is None:
                return 0

            f.seek(moov_offset)
            while f.tell() < moov_end:
                trak_start = f.tell()
                payload_size, box_type, header_size = _read_box_header(f)
                if box_type != "trak":
                    f.seek(trak_start + header_size + payload_size)
                    continue
                trak_end = trak_start + header_size + payload_size

                f.seek(trak_start + header_size)
                tkhd_offset = _find_box(f, trak_end, "tkhd")
                if tkhd_offset is None:
                    f.seek(trak_end)
                    continue

                matrix = _tkhd_matrix(f, tkhd_offset)
                f.seek(trak_end)
                if matrix is not None and matrix in _MATRIX_TO_ROTATION:
                    rotation = _MATRIX_TO_ROTATION[matrix]
                    if rotation != 0:
                        return rotation
                    # Identity matrix on this track — keep looking; audio
                    # tracks are always identity, the video track may be a
                    # later trak box with the real rotation.
    except (OSError, struct.error, IndexError):
        return 0

    return 0


def apply_rotation(frame: np.ndarray, rotation_degrees: int) -> np.ndarray:
    """Rotate a decoded frame clockwise by rotation_degrees (0/90/180/270)."""
    if rotation_degrees == 90:
        return cv2.rotate(frame, cv2.ROTATE_90_CLOCKWISE)
    if rotation_degrees == 180:
        return cv2.rotate(frame, cv2.ROTATE_180)
    if rotation_degrees == 270:
        return cv2.rotate(frame, cv2.ROTATE_90_COUNTERCLOCKWISE)
    return frame
