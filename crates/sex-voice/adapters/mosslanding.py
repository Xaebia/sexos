"""Local bridge from SexOS voice frames (SXVC v1 & v2) to MOSSlanding's HTTP backend.

Run: python3 mosslanding.py --fixture
     python3 mosslanding.py --backend http://127.0.0.1:8765
     python3 mosslanding.py --fixture --voicebank-dir /tmp/voicebank

SXVC v1 endpoints (100% backward compatible):
- POST /v1/frame        application/octet-stream SXVC v1 frames
- GET  /v1/assets/<id>  16-bit PCM WAV asset (supports Range requests)

SXVC v2 endpoints:
- GET  /v2/capabilities    JSON hardware/model/feature capabilities
- POST /v2/frame           application/octet-stream SXVC v2 frames
- POST /v2/stream          SubmitV2 -> length-prefixed (<I) 12.5 Hz StreamChunk frames
- GET  /v2/voicebank/<id>  Cached VoiceBank KV snapshot blob/metadata (SHA-256 verified)

The existing MOSSlanding backend remains responsible for model loading/inference.
This adapter uses only the Python standard library and binds to loopback by default.
"""

from __future__ import annotations

import argparse
from array import array
import hashlib
import hmac
import io
import json
import math
import os
import platform
import shutil
import struct
import sys
import threading
import time
import urllib.error
import urllib.request
import wave
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Iterator

MAGIC = b"SXVC"
VERSION = 1
VERSION_V2 = 2
MAX_FRAME = 4096
MAX_FRAME_V2 = 65536
MAX_TEXT = 3072
MAX_MODEL = 96
MAX_LANGUAGE = 24
MAX_RVQ_CODEBOOKS = 32
STREAM_CHUNK_HZ = 12.5
VALID_SAMPLE_RATES = (24000, 48000)
VALID_CHANNELS = (1, 2)

# SXVC v2 operations
OP_CREATE_VOICE = 1
OP_SYNTHESIZE = 2
OP_CONTINUE = 3
OP_STREAM_SYNTHESIZE = 4
OP_CREATE_VOICE_BANK = 5

# SXVC v2 message kinds
KIND_SUBMIT = 1
KIND_CANCEL = 2
KIND_GET_STATUS = 3
KIND_STATUS = 4
KIND_RESULT = 5
KIND_STREAM_CHUNK = 6
KIND_VOICE_BANK_READY = 7

# SXVC v2 SubmitV2 flags
FLAG_STREAMING = 1 << 0
FLAG_SPECULATIVE_KLATT_PREVIEW = 1 << 1
FLAG_ZERO_COPY_RING = 1 << 2
FLAG_USE_VOICE_BANK_KV = 1 << 3
VALID_FLAGS_MASK = (
    FLAG_STREAMING
    | FLAG_SPECULATIVE_KLATT_PREVIEW
    | FLAG_ZERO_COPY_RING
    | FLAG_USE_VOICE_BANK_KV
)

SUPPORTED_MODELS = [
    "MOSS-TTS-Local-v1.5",
    "MOSS-TTS-v1.5",
    "MOSS-VoiceGenerator",
]

FIXTURE_WAV = bytes([
    82, 73, 70, 70, 44, 0, 0, 0, 87, 65, 86, 69, 102, 109, 116, 32,
    16, 0, 0, 0, 1, 0, 1, 0, 64, 31, 0, 0, 128, 62, 0, 0,
    2, 0, 16, 0, 100, 97, 116, 97, 8, 0, 0, 0, 0, 0, 232, 3, 24, 252, 0, 0,
])


class ProtocolError(ValueError):
    pass


# ---------------------------------------------------------------------------
# SXVC v1 codec (unchanged wire format)
# ---------------------------------------------------------------------------

def decode(frame: bytes) -> dict:
    if len(frame) < 16 or len(frame) > MAX_FRAME:
        raise ProtocolError("frame size")
    if frame[:4] != MAGIC or frame[4] != VERSION or frame[6:8] != b"\0\0":
        raise ProtocolError("frame header")
    kind, job_id = frame[5], struct.unpack_from("<Q", frame, 8)[0]
    if not job_id:
        raise ProtocolError("job id")
    if kind in (2, 3):
        if len(frame) != 16:
            raise ProtocolError("trailing control bytes")
        return {"kind": kind, "job_id": job_id}
    if kind != 1 or len(frame) < 52:
        raise ProtocolError("kind or submit size")
    operation = frame[16]
    if operation not in (1, 2, 3) or frame[17:20] != b"\0\0\0":
        raise ProtocolError("operation")
    seed, voice_id, reference_id, max_frames = struct.unpack_from("<QQQI", frame, 20)
    language_len, model_len, text_len = struct.unpack_from("<BBH", frame, 48)
    if language_len > MAX_LANGUAGE or model_len > MAX_MODEL or text_len > MAX_TEXT:
        raise ProtocolError("field bound")
    if len(frame) != 52 + language_len + model_len + text_len:
        raise ProtocolError("payload size")
    at = 52
    try:
        language = frame[at:at + language_len].decode("utf-8")
        at += language_len
        model = frame[at:at + model_len].decode("utf-8")
        at += model_len
        text = frame[at:at + text_len].decode("utf-8")
    except UnicodeDecodeError as exc:
        raise ProtocolError("utf-8") from exc
    if not model or not max_frames or (operation in (2, 3) and not text) or (operation in (1, 3) and not reference_id):
        raise ProtocolError("missing required field")
    return {"kind": kind, "job_id": job_id, "operation": operation, "seed": seed,
            "voice_id": voice_id, "reference_id": reference_id, "max_frames": max_frames,
            "language": language, "model": model, "text": text}


def header(kind: int, job_id: int) -> bytes:
    return MAGIC + bytes([VERSION, kind, 0, 0]) + struct.pack("<Q", job_id)


def status(job_id: int, state: int, progress: int = 0, error: int = 0) -> bytes:
    return header(4, job_id) + struct.pack("<BBHH", state, 0, progress, error)


def result(job_id: int, asset_id: int, wav: bytes, model: str, seed: int) -> bytes:
    try:
        with wave.open(io.BytesIO(wav), "rb") as audio:
            channels, sample_rate, frames = audio.getnchannels(), audio.getframerate(), audio.getnframes()
            if audio.getcomptype() != "NONE" or audio.getsampwidth() != 2:
                raise ProtocolError("worker did not return 16-bit PCM WAV")
    except (EOFError, wave.Error) as exc:
        raise ProtocolError("worker did not return WAV") from exc
    model_bytes = model.encode("utf-8")
    if not 1 <= channels <= 8 or not 8_000 <= sample_rate <= 192_000 or not frames or len(model_bytes) > MAX_MODEL:
        raise ProtocolError("invalid output metadata")
    return (header(5, job_id) + struct.pack("<QIB3xQ", asset_id, sample_rate, channels, frames)
            + hashlib.sha256(wav).digest() + struct.pack("<QB", seed, len(model_bytes)) + model_bytes)


# ---------------------------------------------------------------------------
# SXVC v2 codec
# ---------------------------------------------------------------------------

def header_v2(kind: int, job_id: int) -> bytes:
    if not job_id or job_id >= (1 << 64):
        raise ProtocolError("job id")
    if kind not in (1, 2, 3, 4, 5, 6, 7):
        raise ProtocolError("kind")
    return MAGIC + bytes([VERSION_V2, kind, 0, 0]) + struct.pack("<Q", job_id)


def status_v2(job_id: int, state: int, progress: int = 0, error: int = 0) -> bytes:
    if state not in (1, 2, 3, 4, 5) or progress > 10_000 or (state != 5 and error != 0):
        raise ProtocolError("invalid status")
    return header_v2(KIND_STATUS, job_id) + struct.pack("<BBHH", state, 0, progress, error)


def result_v2(job_id: int, asset_id: int, wav: bytes, model: str, seed: int) -> bytes:
    try:
        with wave.open(io.BytesIO(wav), "rb") as audio:
            channels, sample_rate, frames = audio.getnchannels(), audio.getframerate(), audio.getnframes()
            if audio.getcomptype() != "NONE" or audio.getsampwidth() != 2:
                raise ProtocolError("worker did not return 16-bit PCM WAV")
    except (EOFError, wave.Error) as exc:
        raise ProtocolError("worker did not return WAV") from exc
    model_bytes = model.encode("utf-8")
    if not asset_id or not 1 <= channels <= 8 or not 8_000 <= sample_rate <= 192_000 or not frames or not model_bytes or len(model_bytes) > MAX_MODEL:
        raise ProtocolError("invalid output metadata")
    return (header_v2(KIND_RESULT, job_id) + struct.pack("<QIB3xQ", asset_id, sample_rate, channels, frames)
            + hashlib.sha256(wav).digest() + struct.pack("<QB", seed, len(model_bytes)) + model_bytes)


def stream_chunk_v2(
    job_id: int,
    seq: int,
    sample_rate: int,
    channels: int,
    rvq_depth_used: int,
    is_final: int,
    is_speculative_preview: int,
    ring_offset: int,
    pcm_s16le: bytes,
) -> bytes:
    if sample_rate not in VALID_SAMPLE_RATES:
        raise ProtocolError("invalid sample rate")
    if channels not in VALID_CHANNELS:
        raise ProtocolError("invalid channels")
    if not 0 <= rvq_depth_used <= MAX_RVQ_CODEBOOKS:
        raise ProtocolError("invalid rvq depth")
    if is_final not in (0, 1) or is_speculative_preview not in (0, 1):
        raise ProtocolError("invalid chunk flags")
    pcm_len = len(pcm_s16le)
    if pcm_len % (2 * channels) != 0:
        raise ProtocolError("unaligned pcm16 payload")
    if 36 + pcm_len > MAX_FRAME_V2 or pcm_len > 0xFFFF:
        raise ProtocolError("stream chunk too large")
    chunk_flags = (1 if is_final else 0) | (2 if is_speculative_preview else 0)
    return (
        header_v2(KIND_STREAM_CHUNK, job_id)
        + struct.pack(
            "<IIBBBBIHH",
            seq,
            sample_rate,
            channels,
            rvq_depth_used,
            chunk_flags,
            0,
            ring_offset,
            pcm_len,
            0,
        )
        + pcm_s16le
    )


def voice_bank_ready_v2(
    job_id: int,
    snapshot_id: int,
    rvq_frames: int,
    kv_pages: int,
    kv_bytes: int,
    model_arch: int,
    content_hash: bytes,
) -> bytes:
    if not snapshot_id:
        raise ProtocolError("invalid snapshot id")
    if not 0 <= model_arch <= 255:
        raise ProtocolError("invalid model arch")
    if len(content_hash) != 32:
        raise ProtocolError("invalid content hash")
    return (
        header_v2(KIND_VOICE_BANK_READY, job_id)
        + struct.pack("<QIIQB3x", snapshot_id, rvq_frames, kv_pages, kv_bytes, model_arch)
        + content_hash
    )


def _validate_submit_v2(
    operation: int,
    channels: int,
    rvq_codebooks: int,
    flags: int,
    max_frames: int,
    sample_rate: int,
    reference_asset_id: int,
    voice_id: int,
    kv_snapshot_id: int,
    language_bytes: bytes,
    model_bytes: bytes,
    text_bytes: bytes,
) -> None:
    if operation not in (1, 2, 3, 4, 5):
        raise ProtocolError("operation")
    if channels not in VALID_CHANNELS:
        raise ProtocolError("channels")
    if not 0 <= rvq_codebooks <= MAX_RVQ_CODEBOOKS:
        raise ProtocolError("rvq_codebooks")
    if flags & ~VALID_FLAGS_MASK:
        raise ProtocolError("flags")
    if sample_rate not in VALID_SAMPLE_RATES:
        raise ProtocolError("sample_rate")
    if len(language_bytes) > MAX_LANGUAGE or len(model_bytes) > MAX_MODEL or len(text_bytes) > MAX_TEXT:
        raise ProtocolError("field bound")
    if not model_bytes:
        raise ProtocolError("missing model")
    if (flags & FLAG_USE_VOICE_BANK_KV) and not kv_snapshot_id:
        raise ProtocolError("kv_snapshot_id required when USE_VOICE_BANK_KV is set")
    if operation in (OP_SYNTHESIZE, OP_CONTINUE, OP_STREAM_SYNTHESIZE):
        if not text_bytes or not max_frames:
            raise ProtocolError("missing text or max_frames")
    if operation == OP_CREATE_VOICE and (not reference_asset_id or not max_frames):
        raise ProtocolError("missing reference_asset_id or max_frames")
    if operation == OP_CONTINUE and not (reference_asset_id or kv_snapshot_id):
        raise ProtocolError("continue requires reference_asset_id or kv_snapshot_id")
    if operation == OP_CREATE_VOICE_BANK and not (reference_asset_id or voice_id):
        raise ProtocolError("create_voice_bank requires reference_asset_id or voice_id")


def submit_v2(
    job_id: int,
    operation: int = OP_STREAM_SYNTHESIZE,
    seed: int = 0,
    voice_id: int = 0,
    reference_asset_id: int = 0,
    kv_snapshot_id: int = 0,
    max_frames: int = 48000,
    sample_rate: int = 48000,
    channels: int = 2,
    rvq_codebooks: int = 16,
    flags: int = FLAG_STREAMING,
    language: str = "en",
    model: str = "MOSS-TTS-Local-v1.5",
    text: str = "",
) -> bytes:
    language_bytes = language.encode("utf-8")
    model_bytes = model.encode("utf-8")
    text_bytes = text.encode("utf-8")
    _validate_submit_v2(
        operation,
        channels,
        rvq_codebooks,
        flags,
        max_frames,
        sample_rate,
        reference_asset_id,
        voice_id,
        kv_snapshot_id,
        language_bytes,
        model_bytes,
        text_bytes,
    )
    frame = (
        header_v2(KIND_SUBMIT, job_id)
        + struct.pack(
            "<BBBBHHQQQQIIBBH",
            operation,
            channels,
            rvq_codebooks,
            0,
            flags,
            0,
            seed,
            voice_id,
            reference_asset_id,
            kv_snapshot_id,
            max_frames,
            sample_rate,
            len(language_bytes),
            len(model_bytes),
            len(text_bytes),
        )
        + language_bytes
        + model_bytes
        + text_bytes
    )
    if len(frame) > MAX_FRAME:
        raise ProtocolError("frame size")
    return frame


def encode_v2(msg: dict) -> bytes:
    kind = msg["kind"]
    job_id = msg["job_id"]
    if kind == KIND_SUBMIT:
        return submit_v2(
            job_id=job_id,
            operation=msg["operation"],
            seed=msg.get("seed", 0),
            voice_id=msg.get("voice_id", 0),
            reference_asset_id=msg.get("reference_asset_id", 0),
            kv_snapshot_id=msg.get("kv_snapshot_id", 0),
            max_frames=msg.get("max_frames", 0),
            sample_rate=msg.get("sample_rate", 48000),
            channels=msg.get("channels", 2),
            rvq_codebooks=msg.get("rvq_codebooks", 0),
            flags=msg.get("flags", 0),
            language=msg.get("language", ""),
            model=msg.get("model", ""),
            text=msg.get("text", ""),
        )
    if kind in (KIND_CANCEL, KIND_GET_STATUS):
        return header_v2(kind, job_id)
    if kind == KIND_STATUS:
        return status_v2(job_id, msg["state"], msg.get("progress", 0), msg.get("error", 0))
    if kind == KIND_RESULT:
        model_bytes = msg["model"].encode("utf-8")
        content_hash = msg["content_hash"]
        if len(content_hash) != 32 or not msg["asset_id"] or not msg["frames"] or not model_bytes or len(model_bytes) > MAX_MODEL:
            raise ProtocolError("invalid result")
        return (
            header_v2(KIND_RESULT, job_id)
            + struct.pack("<QIB3xQ", msg["asset_id"], msg["sample_rate"], msg["channels"], msg["frames"])
            + content_hash
            + struct.pack("<QB", msg["seed"], len(model_bytes))
            + model_bytes
        )
    if kind == KIND_STREAM_CHUNK:
        return stream_chunk_v2(
            job_id=job_id,
            seq=msg["seq"],
            sample_rate=msg["sample_rate"],
            channels=msg["channels"],
            rvq_depth_used=msg["rvq_depth_used"],
            is_final=msg["is_final"],
            is_speculative_preview=msg["is_speculative_preview"],
            ring_offset=msg["ring_offset"],
            pcm_s16le=msg["pcm_s16le"],
        )
    if kind == KIND_VOICE_BANK_READY:
        return voice_bank_ready_v2(
            job_id=job_id,
            snapshot_id=msg["snapshot_id"],
            rvq_frames=msg["rvq_frames"],
            kv_pages=msg["kv_pages"],
            kv_bytes=msg["kv_bytes"],
            model_arch=msg["model_arch"],
            content_hash=msg["content_hash"],
        )
    raise ProtocolError("unknown kind")


def decode_v2(frame: bytes) -> dict:
    if len(frame) < 16 or len(frame) > MAX_FRAME_V2:
        raise ProtocolError("frame size")
    if frame[:4] != MAGIC or frame[4] != VERSION_V2 or frame[6:8] != b"\0\0":
        raise ProtocolError("frame header")
    kind, job_id = frame[5], struct.unpack_from("<Q", frame, 8)[0]
    if not job_id:
        raise ProtocolError("job id")
    if kind != KIND_STREAM_CHUNK and len(frame) > MAX_FRAME:
        raise ProtocolError("frame size")

    if kind in (KIND_CANCEL, KIND_GET_STATUS):
        if len(frame) != 16:
            raise ProtocolError("trailing control bytes")
        return {"version": VERSION_V2, "kind": kind, "job_id": job_id}

    if kind == KIND_SUBMIT:
        if len(frame) < 68:
            raise ProtocolError("submit size")
        (
            operation,
            channels,
            rvq_codebooks,
            reserved,
            flags,
            reserved2,
            seed,
            voice_id,
            reference_asset_id,
            kv_snapshot_id,
            max_frames,
            sample_rate,
            language_len,
            model_len,
            text_len,
        ) = struct.unpack_from("<BBBBHHQQQQIIBBH", frame, 16)
        if reserved != 0 or reserved2 != 0:
            raise ProtocolError("reserved")
        if len(frame) != 68 + language_len + model_len + text_len:
            raise ProtocolError("payload size")
        at = 68
        language_bytes = frame[at:at + language_len]
        at += language_len
        model_bytes = frame[at:at + model_len]
        at += model_len
        text_bytes = frame[at:at + text_len]
        _validate_submit_v2(
            operation,
            channels,
            rvq_codebooks,
            flags,
            max_frames,
            sample_rate,
            reference_asset_id,
            voice_id,
            kv_snapshot_id,
            language_bytes,
            model_bytes,
            text_bytes,
        )
        try:
            language = language_bytes.decode("utf-8")
            model = model_bytes.decode("utf-8")
            text = text_bytes.decode("utf-8")
        except UnicodeDecodeError as exc:
            raise ProtocolError("utf-8") from exc
        return {
            "version": VERSION_V2,
            "kind": kind,
            "job_id": job_id,
            "operation": operation,
            "seed": seed,
            "voice_id": voice_id,
            "reference_asset_id": reference_asset_id,
            "kv_snapshot_id": kv_snapshot_id,
            "max_frames": max_frames,
            "sample_rate": sample_rate,
            "channels": channels,
            "rvq_codebooks": rvq_codebooks,
            "flags": flags,
            "language": language,
            "model": model,
            "text": text,
        }

    if kind == KIND_STATUS:
        if len(frame) != 22:
            raise ProtocolError("status size")
        state, reserved, progress, error = struct.unpack_from("<BBHH", frame, 16)
        if reserved != 0 or state not in (1, 2, 3, 4, 5) or progress > 10_000 or (state != 5 and error != 0):
            raise ProtocolError("invalid status")
        return {
            "version": VERSION_V2,
            "kind": kind,
            "job_id": job_id,
            "state": state,
            "progress": progress,
            "error": error,
        }

    if kind == KIND_RESULT:
        if len(frame) < 81:
            raise ProtocolError("result size")
        asset_id, sample_rate, channels = struct.unpack_from("<QIB", frame, 16)
        if frame[29:32] != b"\0\0\0":
            raise ProtocolError("reserved")
        frames = struct.unpack_from("<Q", frame, 32)[0]
        content_hash = frame[40:72]
        seed, model_len = struct.unpack_from("<QB", frame, 72)
        if model_len == 0 or model_len > MAX_MODEL or len(frame) != 81 + model_len:
            raise ProtocolError("result payload size")
        try:
            model = frame[81:81 + model_len].decode("utf-8")
        except UnicodeDecodeError as exc:
            raise ProtocolError("utf-8") from exc
        if not asset_id or not 1 <= channels <= 8 or not 8_000 <= sample_rate <= 192_000 or not frames:
            raise ProtocolError("invalid result metadata")
        return {
            "version": VERSION_V2,
            "kind": kind,
            "job_id": job_id,
            "asset_id": asset_id,
            "sample_rate": sample_rate,
            "channels": channels,
            "frames": frames,
            "content_hash": content_hash,
            "seed": seed,
            "model": model,
        }

    if kind == KIND_STREAM_CHUNK:
        if len(frame) < 36:
            raise ProtocolError("stream chunk size")
        (
            seq,
            sample_rate,
            channels,
            rvq_depth_used,
            chunk_flags,
            reserved,
            ring_offset,
            pcm_len,
            reserved2,
        ) = struct.unpack_from("<IIBBBBIHH", frame, 16)
        if reserved != 0 or reserved2 != 0 or (chunk_flags & ~0x3) != 0:
            raise ProtocolError("invalid stream flags")
        is_final = 1 if (chunk_flags & 1) else 0
        is_speculative_preview = 1 if (chunk_flags & 2) else 0
        if sample_rate not in VALID_SAMPLE_RATES or channels not in VALID_CHANNELS:
            raise ProtocolError("invalid stream format")
        if rvq_depth_used > MAX_RVQ_CODEBOOKS:
            raise ProtocolError("invalid stream flags")
        if len(frame) != 36 + pcm_len or pcm_len % (2 * channels) != 0:
            raise ProtocolError("invalid pcm payload")
        return {
            "version": VERSION_V2,
            "kind": kind,
            "job_id": job_id,
            "seq": seq,
            "sample_rate": sample_rate,
            "channels": channels,
            "rvq_depth_used": rvq_depth_used,
            "is_final": is_final,
            "is_speculative_preview": is_speculative_preview,
            "ring_offset": ring_offset,
            "pcm_len": pcm_len,
            "pcm_s16le": frame[36:],
        }

    if kind == KIND_VOICE_BANK_READY:
        if len(frame) != 76:
            raise ProtocolError("voicebank ready size")
        snapshot_id, rvq_frames, kv_pages, kv_bytes, model_arch = struct.unpack_from("<QIIQB", frame, 16)
        if frame[41:44] != b"\0\0\0" or not snapshot_id:
            raise ProtocolError("invalid voicebank ready")
        return {
            "version": VERSION_V2,
            "kind": kind,
            "job_id": job_id,
            "snapshot_id": snapshot_id,
            "rvq_frames": rvq_frames,
            "kv_pages": kv_pages,
            "kv_bytes": kv_bytes,
            "model_arch": model_arch,
            "content_hash": frame[44:76],
        }

    raise ProtocolError("unknown kind")


# ---------------------------------------------------------------------------
# Deterministic fixture synthesis & capability detection
# ---------------------------------------------------------------------------

def detect_accelerator(fixture: bool) -> str:
    if fixture:
        return "fixture"
    override = os.environ.get("MOSS_ACCELERATOR", "").strip().lower()
    if override in ("cuda", "mps", "vulkan", "cpu", "fixture"):
        return override
    if sys.platform == "darwin" and platform.machine() == "arm64":
        return "mps"
    if os.path.exists("/dev/nvidia0") or shutil.which("nvidia-smi"):
        return "cuda"
    if os.path.exists("/dev/dri/renderD128"):
        return "vulkan"
    return "cpu"


def _chunk_frames_for_rate(sample_rate: int) -> int:
    # 12.5 Hz => 80 ms per chunk (48000 -> 3840 frames, 24000 -> 1920 frames)
    return int(round(sample_rate / STREAM_CHUNK_HZ))


def _synth_fixture_pcm(
    seed: int,
    text: str,
    seq: int,
    num_frames: int,
    sample_rate: int,
    channels: int,
    rvq_depth: int,
) -> bytes:
    """Deterministic, seed-dependent, RVQ-depth-tagged PCM16LE generator."""
    digest = hashlib.sha256(
        struct.pack("<QIBB", seed, seq, channels, rvq_depth) + text.encode("utf-8")
    ).digest()
    base_freq = 180.0 + (struct.unpack_from("<H", digest, 0)[0] % 320)
    harmonic_scale = 0.08 + 0.015 * min(rvq_depth, MAX_RVQ_CODEBOOKS)
    phase_offset = (struct.unpack_from("<H", digest, 2)[0] / 65535.0) * (2.0 * math.pi)

    # Precompute a 256-entry sine LUT for fast stdlib synthesis.
    lut_size = 256
    two_pi = 2.0 * math.pi
    lut = [math.sin(two_pi * i / lut_size) for i in range(lut_size)]
    step = base_freq * lut_size / sample_rate
    phase = (phase_offset / two_pi) * lut_size
    phase2 = phase * 2.0
    step2 = step * 2.0
    amp = 8000.0

    samples = array("h")
    if channels == 1:
        for _ in range(num_frames):
            s = lut[int(phase) & 255] + harmonic_scale * lut[int(phase2) & 255]
            val = max(-32767, min(32767, int(s * amp)))
            samples.append(val)
            phase += step
            phase2 += step2
    else:
        for _ in range(num_frames):
            s1 = lut[int(phase) & 255] + harmonic_scale * lut[int(phase2) & 255]
            s2 = lut[(int(phase) + 64) & 255] + harmonic_scale * lut[(int(phase2) + 32) & 255]
            samples.append(max(-32767, min(32767, int(s1 * amp))))
            samples.append(max(-32767, min(32767, int(s2 * amp))))
            phase += step
            phase2 += step2

    if sys.byteorder != "little":
        samples.byteswap()
    return samples.tobytes()


def _pcm_to_wav(pcm_s16le: bytes, sample_rate: int, channels: int) -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(channels)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm_s16le)
    return buf.getvalue()


def _model_arch_id(model: str) -> int:
    if "Local" in model:
        return 1
    if "VoiceGenerator" in model:
        return 3
    return 2


# ---------------------------------------------------------------------------
# Job state & Adapter
# ---------------------------------------------------------------------------

@dataclass
class Job:
    request: dict
    state: int = 1  # Queued
    progress: int = 0
    error: int = 0
    asset_id: int = 0
    model: str = "fixture-v1"
    fixture_polls: int = 0
    cancel_event: threading.Event = field(default_factory=threading.Event)
    protocol_version: int = VERSION
    voice_bank_snapshot_id: int = 0


class Adapter:
    def __init__(
        self,
        fixture: bool,
        backend: str = "http://127.0.0.1:8765",
        voices: dict[int, str] | None = None,
        voicebank_dir: str | Path | None = None,
    ):
        self.fixture = fixture
        self.backend = backend.rstrip("/")
        self.voices = voices or {}
        self.voicebank_dir = Path(voicebank_dir) if voicebank_dir else None
        self.jobs: dict[int, Job] = {}
        self.assets: dict[int, bytes] = {}
        self.voice_bank: dict[int, dict] = {}
        self.lock = threading.Lock()
        self.pool = ThreadPoolExecutor(max_workers=2)
        if self.voicebank_dir is not None:
            self.voicebank_dir.mkdir(parents=True, exist_ok=True)
            self._load_persisted_voicebanks()

    def close(self):
        self.pool.shutdown(wait=True)

    def capabilities(self) -> dict:
        return {
            "protocol_versions": [VERSION, VERSION_V2],
            "accelerator": detect_accelerator(self.fixture),
            "models": list(SUPPORTED_MODELS),
            "streaming": True,
            "stream_chunk_hz": STREAM_CHUNK_HZ,
            "supported_sample_rates": list(VALID_SAMPLE_RATES),
            "supported_channels": list(VALID_CHANNELS),
            "max_rvq_codebooks": MAX_RVQ_CODEBOOKS,
            "supports_voice_bank": True,
            "supports_per_job_seed": True,
            "supports_per_job_model": True,
            "supports_cooperative_cancel": True,
        }

    # --- SXVC v1 handler (100% backward compatible) ---

    def handle(self, frame: bytes) -> bytes:
        req = decode(frame)
        job_id = req["job_id"]
        with self.lock:
            if req["kind"] == 1:
                if job_id in self.jobs:
                    raise ProtocolError("duplicate job id")
                if req["operation"] != 2:
                    raise ProtocolError("MOSSlanding HTTP backend currently supports synthesis only")
                if not self.fixture:
                    if req["seed"] != 0:
                        raise ProtocolError("current MOSSlanding backend cannot honor seed")
                    if req["model"] != "active":
                        raise ProtocolError("use active model; per-job model selection is unavailable")
                    if req["reference_id"] and req["reference_id"] not in self.voices:
                        raise ProtocolError("reference asset has no configured voice filename")
                    if req["voice_id"] and req["voice_id"] not in self.voices:
                        raise ProtocolError("voice id has no configured voice filename")
                job = Job(req)
                self.jobs[job_id] = job
                if not self.fixture:
                    self.pool.submit(self._run, job_id)
                return status(job_id, 1)
            job = self.jobs.get(job_id)
            if job is None:
                raise ProtocolError("unknown job")
            if req["kind"] == 2:
                job.cancel_event.set()
                job.state = 4  # Cancelled; any in-flight backend output is discarded.
                return status(job_id, 4)
            if self.fixture and job.state in (1, 2):
                job.fixture_polls += 1
                if job.fixture_polls == 1:
                    job.state, job.progress = 2, 5000
                else:
                    self._publish(job_id, job, FIXTURE_WAV, "fixture-v1")
            if job.state == 3:
                return result(job_id, job.asset_id, self.assets[job.asset_id], job.model, req_seed(job))
            return status(job_id, job.state, job.progress, job.error)

    # --- SXVC v2 handler ---

    def handle_v2(self, frame: bytes) -> bytes:
        req = decode_v2(frame)
        job_id = req["job_id"]
        kind = req["kind"]
        with self.lock:
            if kind == KIND_SUBMIT:
                if job_id in self.jobs:
                    raise ProtocolError("duplicate job id")
                if (req["flags"] & FLAG_USE_VOICE_BANK_KV) and req["kv_snapshot_id"] not in self.voice_bank:
                    raise ProtocolError("unknown voicebank snapshot")
                if not self.fixture:
                    if req["reference_asset_id"] and req["reference_asset_id"] not in self.voices and req["operation"] != OP_CREATE_VOICE_BANK:
                        raise ProtocolError("reference asset has no configured voice filename")
                    if req["voice_id"] and req["voice_id"] not in self.voices and req["operation"] != OP_CREATE_VOICE_BANK:
                        raise ProtocolError("voice id has no configured voice filename")
                job = Job(req, model=req["model"], protocol_version=VERSION_V2)
                self.jobs[job_id] = job
                if req["operation"] == OP_CREATE_VOICE_BANK:
                    if self.fixture:
                        snap = self._create_voicebank_locked(job_id, req)
                        job.voice_bank_snapshot_id = snap["snapshot_id"]
                        job.state, job.progress = 3, 10000
                        return voice_bank_ready_v2(
                            job_id,
                            snap["snapshot_id"],
                            snap["rvq_frames"],
                            snap["kv_pages"],
                            snap["kv_bytes"],
                            snap["model_arch"],
                            snap["content_hash"],
                        )
                    self.pool.submit(self._run_voicebank_v2, job_id)
                    return status_v2(job_id, 1)
                if not self.fixture:
                    self.pool.submit(self._run_v2, job_id)
                return status_v2(job_id, 1)

            job = self.jobs.get(job_id)
            if job is None:
                raise ProtocolError("unknown job")

            if kind == KIND_CANCEL:
                job.cancel_event.set()
                job.state = 4
                return status_v2(job_id, 4)

            if kind == KIND_GET_STATUS:
                if job.request.get("operation") == OP_CREATE_VOICE_BANK:
                    if job.state == 3 and job.voice_bank_snapshot_id in self.voice_bank:
                        snap = self.voice_bank[job.voice_bank_snapshot_id]
                        return voice_bank_ready_v2(
                            job_id,
                            snap["snapshot_id"],
                            snap["rvq_frames"],
                            snap["kv_pages"],
                            snap["kv_bytes"],
                            snap["model_arch"],
                            snap["content_hash"],
                        )
                    return status_v2(job_id, job.state, job.progress, job.error)

                if self.fixture and job.state in (1, 2):
                    job.fixture_polls += 1
                    if job.fixture_polls == 1:
                        job.state, job.progress = 2, 5000
                    else:
                        req_v2 = job.request
                        rvq = req_v2["rvq_codebooks"] or 16
                        num_frames = min(req_v2["max_frames"], _chunk_frames_for_rate(req_v2["sample_rate"]))
                        pcm = _synth_fixture_pcm(
                            req_v2["seed"],
                            req_v2["text"],
                            0,
                            num_frames,
                            req_v2["sample_rate"],
                            req_v2["channels"],
                            rvq,
                        )
                        wav = _pcm_to_wav(pcm, req_v2["sample_rate"], req_v2["channels"])
                        self._publish_v2(job_id, job, wav, req_v2["model"])

                if job.state == 3:
                    return result_v2(job_id, job.asset_id, self.assets[job.asset_id], job.model, req_seed(job))
                return status_v2(job_id, job.state, job.progress, job.error)

            raise ProtocolError("unsupported request kind")

    def stream_v2(self, frame: bytes) -> Iterator[bytes]:
        """Accept a SubmitV2 frame and yield 12.5 Hz StreamChunk v2 frames with cooperative cancel."""
        req = decode_v2(frame)
        if req["kind"] != KIND_SUBMIT:
            raise ProtocolError("stream endpoint requires SubmitV2")
        if req["operation"] not in (OP_SYNTHESIZE, OP_CONTINUE, OP_STREAM_SYNTHESIZE):
            raise ProtocolError("operation is not streamable")
        job_id = req["job_id"]
        with self.lock:
            if job_id in self.jobs:
                raise ProtocolError("duplicate job id")
            if (req["flags"] & FLAG_USE_VOICE_BANK_KV) and req["kv_snapshot_id"] not in self.voice_bank:
                raise ProtocolError("unknown voicebank snapshot")
            job = Job(req, state=2, progress=100, model=req["model"], protocol_version=VERSION_V2)
            self.jobs[job_id] = job

        if self.fixture:
            yield from self._stream_fixture_v2(job_id, job, req)
        else:
            yield from self._stream_backend_v2(job_id, job, req)

    def _stream_fixture_v2(self, job_id: int, job: Job, req: dict) -> Iterator[bytes]:
        sample_rate = req["sample_rate"]
        channels = req["channels"]
        rvq_depth = req["rvq_codebooks"] or 16
        chunk_frames = _chunk_frames_for_rate(sample_rate)
        total_frames = req["max_frames"]
        seq = 0
        ring_offset = 0

        if req["flags"] & FLAG_SPECULATIVE_KLATT_PREVIEW:
            if job.cancel_event.is_set() or job.state == 4:
                with self.lock:
                    job.state = 4
                return
            preview_frames = min(chunk_frames, total_frames)
            pcm = _synth_fixture_pcm(req["seed"], req["text"], 0, preview_frames, sample_rate, channels, 0)
            yield stream_chunk_v2(job_id, seq, sample_rate, channels, 0, 0, 1, ring_offset, pcm)
            seq += 1
            ring_offset += len(pcm)

        emitted = 0
        while emitted < total_frames:
            if job.cancel_event.is_set() or job.state == 4:
                with self.lock:
                    job.state = 4
                return
            remaining = total_frames - emitted
            frames_this = min(chunk_frames, remaining)
            is_final = 1 if (emitted + frames_this >= total_frames) else 0
            pcm = _synth_fixture_pcm(
                req["seed"],
                req["text"],
                seq,
                frames_this,
                sample_rate,
                channels,
                rvq_depth,
            )
            chunk = stream_chunk_v2(
                job_id,
                seq,
                sample_rate,
                channels,
                rvq_depth,
                is_final,
                0,
                ring_offset,
                pcm,
            )
            emitted += frames_this
            seq += 1
            ring_offset += len(pcm)
            with self.lock:
                if job.cancel_event.is_set() or job.state == 4:
                    job.state = 4
                    return
                job.progress = min(9999, int((emitted * 10000) / max(1, total_frames)))
            yield chunk

        with self.lock:
            if job.state != 4 and not job.cancel_event.is_set():
                job.state, job.progress = 3, 10000

    def _stream_backend_v2(self, job_id: int, job: Job, req: dict) -> Iterator[bytes]:
        voice = self.voices.get(req["reference_asset_id"] or req["voice_id"])
        v2_payload = {
            "text": req["text"],
            "language": req["language"] or None,
            "voice": voice,
            "mode": "clone" if voice else "direct",
            "seed": req["seed"],
            "model": req["model"],
            "rvq_codebooks": req["rvq_codebooks"],
            "sample_rate": req["sample_rate"],
            "channels": req["channels"],
            "kv_snapshot_id": req["kv_snapshot_id"],
            "stream": True,
        }
        sample_rate = req["sample_rate"]
        channels = req["channels"]
        rvq_depth = req["rvq_codebooks"] or 16
        chunk_frames = _chunk_frames_for_rate(sample_rate)
        chunk_bytes = chunk_frames * channels * 2

        try:
            v2_req = urllib.request.Request(
                self.backend + "/api/v2/stream",
                data=json.dumps(v2_payload).encode(),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            try:
                with urllib.request.urlopen(v2_req, timeout=300) as resp:
                    seq = 0
                    ring_offset = 0
                    while True:
                        if job.cancel_event.is_set() or job.state == 4:
                            with self.lock:
                                job.state = 4
                            return
                        pcm = resp.read(chunk_bytes)
                        if not pcm:
                            break
                        rem = len(pcm) % (2 * channels)
                        if rem:
                            pcm = pcm[:-rem]
                        if not pcm:
                            break
                        yield stream_chunk_v2(job_id, seq, sample_rate, channels, rvq_depth, 0, 0, ring_offset, pcm)
                        seq += 1
                        ring_offset += len(pcm)
                    if not job.cancel_event.is_set() and job.state != 4:
                        yield stream_chunk_v2(job_id, seq, sample_rate, channels, rvq_depth, 1, 0, ring_offset, b"")
                        with self.lock:
                            job.state, job.progress = 3, 10000
                    return
            except urllib.error.HTTPError as exc:
                if exc.code not in (404, 405):
                    raise

            # Fallback to v1.0 MOSSlanding backend (/api/synthesize) and slice WAV into 12.5 Hz chunks
            v1_payload = {
                "text": req["text"],
                "language": req["language"] or None,
                "voice": voice,
                "mode": "clone" if voice else "direct",
            }
            v1_req = urllib.request.Request(
                self.backend + "/api/synthesize",
                data=json.dumps(v1_payload).encode(),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(v1_req, timeout=300) as resp:
                wav = resp.read(100_000_001)
            with wave.open(io.BytesIO(wav), "rb") as audio:
                w_ch = audio.getnchannels()
                w_sr = audio.getframerate()
                pcm_all = audio.readframes(audio.getnframes())
            eff_sr = w_sr if w_sr in VALID_SAMPLE_RATES else sample_rate
            eff_ch = w_ch if w_ch in VALID_CHANNELS else channels
            step = _chunk_frames_for_rate(eff_sr) * eff_ch * 2
            seq = 0
            ring_offset = 0
            for offset in range(0, len(pcm_all), step):
                if job.cancel_event.is_set() or job.state == 4:
                    with self.lock:
                        job.state = 4
                    return
                part = pcm_all[offset:offset + step]
                rem = len(part) % (2 * eff_ch)
                if rem:
                    part = part[:-rem]
                is_final = 1 if (offset + step >= len(pcm_all)) else 0
                yield stream_chunk_v2(job_id, seq, eff_sr, eff_ch, rvq_depth, is_final, 0, ring_offset, part)
                seq += 1
                ring_offset += len(part)
            with self.lock:
                if job.state != 4 and not job.cancel_event.is_set():
                    job.state, job.progress = 3, 10000
        except Exception:
            with self.lock:
                if job.state != 4:
                    job.state, job.error = 5, 1

    # --- VoiceBank management ---

    def _create_voicebank_locked(self, job_id: int, req: dict, blob: bytes | None = None) -> dict:
        snapshot_id = req["kv_snapshot_id"] or job_id
        rvq_depth = req["rvq_codebooks"] or 16
        model_arch = _model_arch_id(req["model"])
        if blob is None:
            seed_material = struct.pack(
                "<QQQQBB",
                snapshot_id,
                req["seed"],
                req["voice_id"],
                req["reference_asset_id"],
                rvq_depth,
                model_arch,
            ) + req["model"].encode("utf-8") + req["text"].encode("utf-8")
            # Deterministic 4 KiB synthetic KV-cache page for fixture/testing
            blocks = [hashlib.sha256(seed_material + struct.pack("<I", i)).digest() for i in range(128)]
            blob = b"".join(blocks)
        content_hash = hashlib.sha256(blob).digest()
        kv_bytes = len(blob)
        kv_pages = max(1, (kv_bytes + 4095) // 4096)
        rvq_frames = max(1, req["max_frames"] // max(1, _chunk_frames_for_rate(req["sample_rate"]))) if req["max_frames"] else 125
        snap = {
            "snapshot_id": snapshot_id,
            "rvq_frames": rvq_frames,
            "kv_pages": kv_pages,
            "kv_bytes": kv_bytes,
            "model_arch": model_arch,
            "content_hash": content_hash,
            "blob": blob,
            "model": req["model"],
        }
        self.voice_bank[snapshot_id] = snap
        if self.voicebank_dir is not None:
            self._persist_voicebank_locked(snap)
        return snap

    def _persist_voicebank_locked(self, snap: dict) -> None:
        assert self.voicebank_dir is not None
        sid = snap["snapshot_id"]
        blob_path = self.voicebank_dir / f"{sid}.vbank"
        meta_path = self.voicebank_dir / f"{sid}.json"
        tmp_blob = self.voicebank_dir / f".{sid}.vbank.tmp"
        tmp_meta = self.voicebank_dir / f".{sid}.json.tmp"
        tmp_blob.write_bytes(snap["blob"])
        meta = {
            "snapshot_id": sid,
            "rvq_frames": snap["rvq_frames"],
            "kv_pages": snap["kv_pages"],
            "kv_bytes": snap["kv_bytes"],
            "model_arch": snap["model_arch"],
            "content_hash": snap["content_hash"].hex(),
            "model": snap["model"],
        }
        tmp_meta.write_text(json.dumps(meta), encoding="utf-8")
        tmp_blob.replace(blob_path)
        tmp_meta.replace(meta_path)

    def _load_persisted_voicebanks(self) -> None:
        assert self.voicebank_dir is not None
        for meta_path in sorted(self.voicebank_dir.glob("*.json")):
            try:
                meta = json.loads(meta_path.read_text(encoding="utf-8"))
                sid = int(meta["snapshot_id"])
                blob_path = self.voicebank_dir / f"{sid}.vbank"
                blob = blob_path.read_bytes()
                expected = bytes.fromhex(meta["content_hash"])
                if hashlib.sha256(blob).digest() != expected:
                    continue
                self.voice_bank[sid] = {
                    "snapshot_id": sid,
                    "rvq_frames": int(meta["rvq_frames"]),
                    "kv_pages": int(meta["kv_pages"]),
                    "kv_bytes": len(blob),
                    "model_arch": int(meta["model_arch"]),
                    "content_hash": expected,
                    "blob": blob,
                    "model": str(meta.get("model", "")),
                }
            except (OSError, ValueError, KeyError):
                continue

    def get_voicebank(self, snapshot_id: int) -> dict | None:
        with self.lock:
            snap = self.voice_bank.get(snapshot_id)
            if snap is None:
                return None
            return dict(snap)

    # --- Publishing & background execution ---

    def _publish(self, job_id: int, job: Job, wav: bytes, model: str):
        if job.state == 4 or job.cancel_event.is_set():
            return
        asset_id = job_id  # Unique because duplicate job IDs are rejected.
        response = result(job_id, asset_id, wav, model, req_seed(job))
        frames = struct.unpack_from("<Q", response, 32)[0]
        if frames > job.request["max_frames"]:
            raise ProtocolError("generated audio exceeds requested frame bound")
        self.assets[asset_id] = wav
        job.asset_id, job.model, job.state, job.progress = asset_id, model, 3, 10000

    def _publish_v2(self, job_id: int, job: Job, wav: bytes, model: str):
        if job.state == 4 or job.cancel_event.is_set():
            return
        asset_id = job_id
        response = result_v2(job_id, asset_id, wav, model, req_seed(job))
        frames = struct.unpack_from("<Q", response, 32)[0]
        if frames > job.request["max_frames"]:
            raise ProtocolError("generated audio exceeds requested frame bound")
        self.assets[asset_id] = wav
        job.asset_id, job.model, job.state, job.progress = asset_id, model, 3, 10000

    def _run(self, job_id: int):
        with self.lock:
            job = self.jobs[job_id]
            if job.state == 4 or job.cancel_event.is_set():
                return
            job.state, job.progress = 2, 100
            req = job.request
        voice = self.voices.get(req["reference_id"] or req["voice_id"])
        payload = {"text": req["text"], "language": req["language"] or None,
                   "voice": voice, "mode": "clone" if voice else "direct"}
        request = urllib.request.Request(self.backend + "/api/synthesize",
                                         data=json.dumps(payload).encode(),
                                         headers={"Content-Type": "application/json"}, method="POST")
        try:
            # MOSSlanding returns 202 while model loading starts and 503 while
            # loading continues. Retry for at most two minutes, checking cancel.
            for attempt in range(60):
                with self.lock:
                    if job.state == 4 or job.cancel_event.is_set():
                        return
                try:
                    with urllib.request.urlopen(request, timeout=300) as response:
                        if getattr(response, "status", 200) == 202:
                            wav = None
                        else:
                            wav = response.read(100_000_001)
                except urllib.error.HTTPError as exc:
                    if exc.code != 503:
                        raise
                    wav = None
                if wav is not None:
                    break
                if attempt == 59:
                    raise TimeoutError("MOSSlanding model loading timed out")
                if job.cancel_event.wait(2):
                    return
            if len(wav) > 100_000_000:
                raise ProtocolError("backend output too large")
            with urllib.request.urlopen(self.backend + "/api/status", timeout=5) as response:
                active_model = json.load(response).get("model_id", "active")
            with self.lock:
                self._publish(job_id, job, wav, active_model)
        except Exception:
            with self.lock:
                if job.state != 4:
                    job.state, job.error = 5, 1

    def _run_v2(self, job_id: int):
        with self.lock:
            job = self.jobs[job_id]
            if job.state == 4 or job.cancel_event.is_set():
                return
            job.state, job.progress = 2, 100
            req = job.request
        voice = self.voices.get(req["reference_asset_id"] or req["voice_id"])
        v2_payload = {
            "text": req["text"],
            "language": req["language"] or None,
            "voice": voice,
            "mode": "clone" if voice else "direct",
            "seed": req["seed"],
            "model": req["model"],
            "rvq_codebooks": req["rvq_codebooks"],
            "sample_rate": req["sample_rate"],
            "channels": req["channels"],
            "kv_snapshot_id": req["kv_snapshot_id"],
            "stream": bool(req["flags"] & FLAG_STREAMING),
        }
        v2_req = urllib.request.Request(
            self.backend + "/api/v2/synthesize",
            data=json.dumps(v2_payload).encode(),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            wav = None
            active_model = req["model"]
            try:
                with urllib.request.urlopen(v2_req, timeout=300) as response:
                    wav = response.read(100_000_001)
            except urllib.error.HTTPError as exc:
                if exc.code not in (404, 405):
                    raise
                # Fallback to v1.0 MOSSlanding backend
                v1_payload = {
                    "text": req["text"],
                    "language": req["language"] or None,
                    "voice": voice,
                    "mode": "clone" if voice else "direct",
                }
                v1_req = urllib.request.Request(
                    self.backend + "/api/synthesize",
                    data=json.dumps(v1_payload).encode(),
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                with urllib.request.urlopen(v1_req, timeout=300) as response:
                    wav = response.read(100_000_001)
                with urllib.request.urlopen(self.backend + "/api/status", timeout=5) as response:
                    active_model = json.load(response).get("model_id", req["model"])
            if wav is None or len(wav) > 100_000_000:
                raise ProtocolError("backend output too large")
            with self.lock:
                self._publish_v2(job_id, job, wav, active_model)
        except Exception:
            with self.lock:
                if job.state != 4:
                    job.state, job.error = 5, 1

    def _run_voicebank_v2(self, job_id: int):
        with self.lock:
            job = self.jobs[job_id]
            if job.state == 4 or job.cancel_event.is_set():
                return
            job.state, job.progress = 2, 100
            req = job.request
        voice = self.voices.get(req["reference_asset_id"] or req["voice_id"])
        payload = {
            "voice": voice,
            "voice_id": req["voice_id"],
            "reference_asset_id": req["reference_asset_id"],
            "model": req["model"],
            "seed": req["seed"],
            "rvq_codebooks": req["rvq_codebooks"],
        }
        v2_req = urllib.request.Request(
            self.backend + "/api/v2/voicebank",
            data=json.dumps(payload).encode(),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            blob = None
            try:
                with urllib.request.urlopen(v2_req, timeout=120) as response:
                    blob = response.read(64_000_001)
            except urllib.error.HTTPError as exc:
                if exc.code not in (404, 405):
                    raise
            with self.lock:
                if job.state == 4 or job.cancel_event.is_set():
                    return
                snap = self._create_voicebank_locked(job_id, req, blob=blob)
                job.voice_bank_snapshot_id = snap["snapshot_id"]
                job.state, job.progress = 3, 10000
        except Exception:
            with self.lock:
                if job.state != 4:
                    job.state, job.error = 5, 1

    def asset(self, asset_id: int) -> bytes | None:
        with self.lock:
            return self.assets.get(asset_id)


def req_seed(job: Job) -> int:
    return job.request["seed"]


def make_server(adapter: Adapter, host: str, port: int, token: str) -> ThreadingHTTPServer:
    if host not in ("127.0.0.1", "::1", "localhost") and not token:
        raise ValueError("non-loopback binding requires MOSS_VOICE_TOKEN")

    class Handler(BaseHTTPRequestHandler):
        def authorized(self) -> bool:
            if not token:
                return True
            given = self.headers.get("Authorization", "")
            return hmac.compare_digest(given, "Bearer " + token)

        def do_POST(self):
            if not self.authorized():
                self.send_error(401)
                return
            if self.path == "/v1/frame":
                try:
                    size = int(self.headers.get("Content-Length", "0"))
                    if not 16 <= size <= MAX_FRAME:
                        raise ProtocolError("frame size")
                    answer = adapter.handle(self.rfile.read(size))
                except (ValueError, ProtocolError) as exc:
                    self.send_error(400, str(exc))
                    return
                self.send_response(200)
                self.send_header("Content-Type", "application/octet-stream")
                self.send_header("Content-Length", str(len(answer)))
                self.end_headers()
                self.wfile.write(answer)
                return

            if self.path == "/v2/frame":
                try:
                    size = int(self.headers.get("Content-Length", "0"))
                    if not 16 <= size <= MAX_FRAME:
                        raise ProtocolError("frame size")
                    answer = adapter.handle_v2(self.rfile.read(size))
                except (ValueError, ProtocolError) as exc:
                    self.send_error(400, str(exc))
                    return
                self.send_response(200)
                self.send_header("Content-Type", "application/octet-stream")
                self.send_header("Content-Length", str(len(answer)))
                self.end_headers()
                self.wfile.write(answer)
                return

            if self.path == "/v2/stream":
                try:
                    size = int(self.headers.get("Content-Length", "0"))
                    if not 16 <= size <= MAX_FRAME:
                        raise ProtocolError("frame size")
                    body = self.rfile.read(size)
                    gen = adapter.stream_v2(body)
                    first_chunk = next(gen, None)
                except (ValueError, ProtocolError) as exc:
                    self.send_error(400, str(exc))
                    return
                self.send_response(200)
                self.send_header("Content-Type", "application/octet-stream")
                self.send_header("X-SXVC-Stream", "length-prefixed-u32le")
                self.end_headers()
                try:
                    if first_chunk is not None:
                        self.wfile.write(struct.pack("<I", len(first_chunk)) + first_chunk)
                        self.wfile.flush()
                    for chunk_frame in gen:
                        self.wfile.write(struct.pack("<I", len(chunk_frame)) + chunk_frame)
                        self.wfile.flush()
                except (BrokenPipeError, ConnectionResetError):
                    pass
                return

            self.send_error(404)

        def do_GET(self):
            if not self.authorized():
                self.send_error(401)
                return

            if self.path == "/v2/capabilities":
                payload = json.dumps(adapter.capabilities()).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)
                return

            if self.path.startswith("/v2/voicebank/"):
                raw_path, _, query = self.path.partition("?")
                try:
                    snapshot_id = int(raw_path.rsplit("/", 1)[1])
                except ValueError:
                    self.send_error(400)
                    return
                snap = adapter.get_voicebank(snapshot_id)
                if snap is None:
                    self.send_error(404)
                    return
                blob = snap["blob"]
                computed = hashlib.sha256(blob).digest()
                if computed != snap["content_hash"]:
                    self.send_error(500, "voicebank sha256 mismatch")
                    return
                accept = self.headers.get("Accept", "")
                if "application/json" in accept or "format=json" in query:
                    meta = {
                        "snapshot_id": snap["snapshot_id"],
                        "rvq_frames": snap["rvq_frames"],
                        "kv_pages": snap["kv_pages"],
                        "kv_bytes": snap["kv_bytes"],
                        "model_arch": snap["model_arch"],
                        "content_hash": computed.hex(),
                        "model": snap["model"],
                        "sha256_verified": True,
                    }
                    payload = json.dumps(meta).encode("utf-8")
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(payload)))
                    self.end_headers()
                    self.wfile.write(payload)
                    return
                self.send_response(200)
                self.send_header("Content-Type", "application/octet-stream")
                self.send_header("Content-Length", str(len(blob)))
                self.send_header("X-VoiceBank-Snapshot-Id", str(snap["snapshot_id"]))
                self.send_header("X-VoiceBank-SHA256", computed.hex())
                self.send_header("X-VoiceBank-RVQ-Frames", str(snap["rvq_frames"]))
                self.send_header("X-VoiceBank-KV-Pages", str(snap["kv_pages"]))
                self.send_header("X-VoiceBank-KV-Bytes", str(snap["kv_bytes"]))
                self.send_header("X-VoiceBank-Model-Arch", str(snap["model_arch"]))
                self.end_headers()
                self.wfile.write(blob)
                return

            if not self.path.startswith("/v1/assets/"):
                self.send_error(404)
                return
            try:
                asset_id = int(self.path.rsplit("/", 1)[1])
            except ValueError:
                self.send_error(400)
                return
            wav = adapter.asset(asset_id)
            if wav is None:
                self.send_error(404)
                return
            start, end = 0, len(wav) - 1
            range_header = self.headers.get("Range")
            if range_header is not None:
                try:
                    unit, value = range_header.split("=", 1)
                    first, last = value.split("-", 1)
                    if unit != "bytes" or not first or not last:
                        raise ValueError("invalid range")
                    start, end = int(first), int(last)
                    if start < 0 or end < start or start >= len(wav) or end - start >= 32768:
                        raise ValueError("range out of bounds")
                    end = min(end, len(wav) - 1)
                except ValueError:
                    self.send_error(416)
                    return
            part = wav[start:end + 1]
            self.send_response(206 if range_header is not None else 200)
            self.send_header("Content-Type", "audio/wav")
            self.send_header("Content-Length", str(len(part)))
            self.send_header("Accept-Ranges", "bytes")
            if range_header is not None:
                self.send_header("Content-Range", f"bytes {start}-{end}/{len(wav)}")
            self.end_headers()
            self.wfile.write(part)

    return ThreadingHTTPServer((host, port), Handler)


def serve(adapter: Adapter, host: str, port: int, token: str):
    with make_server(adapter, host, port, token) as server:
        server.serve_forever()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--fixture", action="store_true")
    parser.add_argument("--backend", default="http://127.0.0.1:8765")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8875)
    parser.add_argument("--voicebank-dir", default=None)
    args = parser.parse_args()
    voice_map = json.loads(os.environ.get("MOSS_VOICE_MAP", "{}"))
    voices = {}
    for key, filename in voice_map.items():
        if not isinstance(filename, str) or Path(filename).name != filename:
            raise ValueError("MOSS_VOICE_MAP values must be bare filenames")
        voices[int(key)] = filename
    adapter = Adapter(args.fixture, args.backend, voices, voicebank_dir=args.voicebank_dir)
    try:
        serve(adapter, args.host, args.port, os.environ.get("MOSS_VOICE_TOKEN", ""))
    finally:
        adapter.close()


if __name__ == "__main__":
    main()
