#!/usr/bin/env python3
"""
Akame Studio — Single Source of Truth for Full HD 1920x1080 Video Profile.

Used consistently by recap_agent.py, vendor/recap_builder.py, qa_inspector.py,
checkpoint_utils.py, agent.py, web_app.py, and all tests.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import subprocess
import tempfile
import threading
import time
from pathlib import Path
from typing import Any

# Canonical Akame Review output profile (Full HD 1080p, crisp anime H.264, zero subtitles)
VIDEO_WIDTH: int = 1920
VIDEO_HEIGHT: int = 1080
VIDEO_RES_LABEL: str = "1080p"
VIDEO_FPS: int = 30
VIDEO_CODEC: str = "h264"
VIDEO_PIX_FMT: str = "yuv420p"
VIDEO_CRF: int = 18  # Sharp Full HD anime (within requested 17-19 range), fast & crisp
VIDEO_PRESET: str = "medium"
VIDEO_PROFILE: str = "high"
VIDEO_LEVEL: str = "4.1"
VIDEO_TUNE: str = "animation"
VIDEO_TIMESCALE: int = 30000

AUDIO_CODEC: str = "aac"
AUDIO_BITRATE: str = "192k"
AUDIO_SAMPLE_RATE: int = 48000
AUDIO_CHANNELS: int = 2

# Canonical output playback speed applied uniformly to both footage and voiceover across both servers
VIDEO_PLAYBACK_SPEED: float = 1.05
VIDEO_MIN_SHOT_SPEED: float = 0.72

# Render profile ID is strictly decoupled from upload_build_id (anti-duplicate YouTube ID)
RENDER_PROFILE_ID: str = "fhd1080p_crf18_v1"

# Legacy 2K episodes from prior runs can be cleanly migrated once to 1080p on resume
MIGRATABLE_LEGACY_RESOLUTIONS: frozenset[tuple[int, int]] = frozenset({(2560, 1440)})


def aspect_safe_scale_filter(width: int = VIDEO_WIDTH, height: int = VIDEO_HEIGHT) -> str:
    """High-quality Lanczos scale preserving aspect ratio with centered padding (never stretches)."""
    return (
        f"scale={width}:{height}:force_original_aspect_ratio=decrease:"
        f"force_divisible_by=2:flags=lanczos+accurate_rnd+full_chroma_int,"
        f"pad={width}:{height}:(ow-iw)/2:(oh-ih)/2,setsar=1"
    )


def _parse_fps(rate_str: str) -> float:
    txt = str(rate_str or "").strip()
    if not txt or txt == "0/0":
        return 0.0
    if "/" in txt:
        num, den = txt.split("/", 1)
        try:
            d = float(den)
            return float(num) / d if d else 0.0
        except ValueError:
            return 0.0
    try:
        return float(txt)
    except ValueError:
        return 0.0


def probe_stream_signature(mp4_path: Path, *, timeout: int = 25) -> dict[str, Any]:
    """Return full stream parameters via ffprobe for concat compatibility and 1080p QA."""
    p = Path(mp4_path)
    if not p.is_file():
        return {"ok": False, "reason": f"Không tìm thấy tệp MP4: {p}"}
    try:
        pr = subprocess.run(
            ["ffprobe", "-v", "error", "-print_format", "json", "-show_format", "-show_streams", str(p)],
            capture_output=True, text=True, check=False, timeout=timeout,
        )
    except Exception as exc:
        return {"ok": False, "reason": f"Lỗi chạy ffprobe: {str(exc)[:120]}"}
    if pr.returncode != 0 or not (pr.stdout or "").strip():
        return {"ok": False, "reason": f"ffprobe lỗi: {(pr.stderr or '').strip()[:160]}"}
    try:
        meta = json.loads(pr.stdout)
    except Exception:
        return {"ok": False, "reason": "ffprobe trả JSON không hợp lệ"}

    streams = meta.get("streams") or []
    v = next((s for s in streams if s.get("codec_type") == "video"), None)
    a = next((s for s in streams if s.get("codec_type") == "audio"), None)
    sub_cnt = sum(1 for s in streams if s.get("codec_type") == "subtitle")
    if not v or not a:
        return {"ok": False, "reason": f"Thiếu luồng hình hoặc tiếng (video={bool(v)}, audio={bool(a)})"}

    fmt = meta.get("format") or {}
    dur = float(fmt.get("duration") or v.get("duration") or 0.0)
    v_dur = float(v.get("duration") or dur or 0.0)
    a_dur = float(a.get("duration") or dur or 0.0)
    w, h = int(v.get("width") or 0), int(v.get("height") or 0)
    fps = _parse_fps(v.get("avg_frame_rate") or v.get("r_frame_rate") or "")
    r_fps = _parse_fps(v.get("r_frame_rate") or v.get("avg_frame_rate") or "")
    sar = str(v.get("sample_aspect_ratio") or "1:1")
    dar = str(v.get("display_aspect_ratio") or "")
    return {
        "ok": True,
        "path": str(p),
        "width": w,
        "height": h,
        "video_codec": str(v.get("codec_name") or "").lower(),
        "pix_fmt": str(v.get("pix_fmt") or "").lower(),
        "fps": round(fps, 3),
        "r_fps": round(r_fps, 3),
        "r_frame_rate": str(v.get("r_frame_rate") or ""),
        "video_time_base": str(v.get("time_base") or ""),
        "sar": sar,
        "dar": dar,
        "audio_codec": str(a.get("codec_name") or "").lower(),
        "sample_rate": int(a.get("sample_rate") or 0),
        "channels": int(a.get("channels") or 0),
        "subtitle_streams": sub_cnt,
        "duration_sec": round(dur, 3),
        "video_duration_sec": round(v_dur, 3),
        "audio_duration_sec": round(a_dur, 3),
        "size_bytes": p.stat().st_size,
    }


def is_target_1080p_stream(sig: dict[str, Any]) -> tuple[bool, str]:
    """Check whether a probed MP4 matches Akame's canonical Full HD 1920x1080 profile."""
    if not sig.get("ok"):
        return False, str(sig.get("reason") or "MP4 không hợp lệ")
    if (sig.get("width"), sig.get("height")) != (VIDEO_WIDTH, VIDEO_HEIGHT):
        return False, f"Độ phân giải {sig.get('width')}x{sig.get('height')} khác {VIDEO_WIDTH}x{VIDEO_HEIGHT}"
    if sig.get("video_codec") != VIDEO_CODEC:
        return False, f"Video codec {sig.get('video_codec')} khác {VIDEO_CODEC}"
    if sig.get("pix_fmt") != VIDEO_PIX_FMT:
        return False, f"Pixel format {sig.get('pix_fmt')} khác {VIDEO_PIX_FMT}"
    if sig.get("subtitle_streams", 0) > 0:
        return False, f"Chứa {sig.get('subtitle_streams')} luồng phụ đề"
    if sig.get("audio_codec") != AUDIO_CODEC:
        return False, f"Audio codec {sig.get('audio_codec')} khác {AUDIO_CODEC}"
    if int(sig.get("sample_rate") or 0) != AUDIO_SAMPLE_RATE or int(sig.get("channels") or 0) != AUDIO_CHANNELS:
        return False, f"Âm thanh {sig.get('sample_rate')}Hz/{sig.get('channels')}ch khác {AUDIO_SAMPLE_RATE}Hz/{AUDIO_CHANNELS}ch"
    r_fps = float(sig.get("r_fps") or sig.get("fps") or 0.0)
    avg_fps = float(sig.get("fps") or r_fps or 0.0)
    dur = max(float(sig.get("duration_sec") or 0.0), 1.0)
    # Allow up to ~3 frames of MP4 B-frame edit-list priming across concat seams on short clips
    avg_tol = max(0.35, min(1.0, (3.0 / dur) * 1.2))
    if abs(r_fps - float(VIDEO_FPS)) > 0.2 or abs(avg_fps - float(VIDEO_FPS)) > avg_tol:
        return False, f"FPS {avg_fps} (nominal {r_fps}) khác {VIDEO_FPS}"
    return True, ""


def streams_copy_compatible(
    mp4_paths: list[Path],
    *,
    require_target_1080p: bool = True,
) -> dict[str, Any]:
    """Probe every MP4 before concat -c copy so mismatched resolutions/codecs are NEVER blindly joined."""
    if not mp4_paths:
        return {"compatible": False, "reason": "Danh sách tệp ghép rỗng", "signatures": [], "mismatched_indices": []}
    sigs = [probe_stream_signature(p) for p in mp4_paths]
    mismatched: list[int] = []
    reasons: list[str] = []
    ref: dict[str, Any] | None = None
    for idx, sig in enumerate(sigs):
        if not sig.get("ok"):
            mismatched.append(idx)
            reasons.append(f"clip[{idx}]: {sig.get('reason')}")
            continue
        if require_target_1080p:
            ok1080, why = is_target_1080p_stream(sig)
            if not ok1080:
                mismatched.append(idx)
                reasons.append(f"clip[{idx}]: {why}")
                continue
        if ref is None:
            ref = sig
            continue
        for fld in ("width", "height", "video_codec", "pix_fmt", "audio_codec", "sample_rate", "channels"):
            if sig.get(fld) != ref.get(fld):
                mismatched.append(idx)
                reasons.append(f"clip[{idx}] khác {fld} ({sig.get(fld)} != {ref.get(fld)})")
                break
        else:
            if abs(float(sig.get("fps") or 0) - float(ref.get("fps") or 0)) > 0.2:
                mismatched.append(idx)
                reasons.append(f"clip[{idx}] khác fps ({sig.get('fps')} != {ref.get('fps')})")
            elif ref.get("video_time_base") and sig.get("video_time_base") and sig.get("video_time_base") != ref.get("video_time_base"):
                mismatched.append(idx)
                reasons.append(f"clip[{idx}] khác time_base ({sig.get('video_time_base')} != {ref.get('video_time_base')})")
    return {
        "compatible": len(mismatched) == 0,
        "reason": "; ".join(reasons[:6]),
        "signatures": sigs,
        "mismatched_indices": sorted(set(mismatched)),
    }


def verify_full_decode(
    mp4_path: Path,
    *,
    expect_1080p: bool = True,
    min_duration_sec: float = 2.0,
    timeout: int = 300,
) -> dict[str, Any]:
    """Run ffprobe + full-file ffmpeg null decode to verify zero corrupt frames, continuous audio, and 1080p."""
    sig = probe_stream_signature(mp4_path)
    if not sig.get("ok"):
        return {"ok": False, "reason": sig.get("reason", "ffprobe lỗi"), "signature": sig}
    if expect_1080p:
        ok1080, why = is_target_1080p_stream(sig)
        if not ok1080:
            return {"ok": False, "reason": why, "signature": sig}
    if sig["duration_sec"] < float(min_duration_sec):
        return {"ok": False, "reason": f"Thời lượng quá ngắn ({sig['duration_sec']}s < {min_duration_sec}s)", "signature": sig}
    av_gap = abs(sig["video_duration_sec"] - sig["audio_duration_sec"])
    if av_gap > max(0.8, sig["duration_sec"] * 0.05):
        return {
            "ok": False,
            "reason": f"Lệch hình/tiếng ({sig['video_duration_sec']}s vs {sig['audio_duration_sec']}s)",
            "signature": sig,
        }
    try:
        dec = subprocess.run(
            ["ffmpeg", "-nostdin", "-v", "error", "-i", str(mp4_path), "-f", "null", "-"],
            capture_output=True, text=True, check=False, timeout=timeout,
        )
    except Exception as exc:
        return {"ok": False, "reason": f"Lỗi giải mã kiểm chứng: {str(exc)[:140]}", "signature": sig}
    err_txt = (dec.stderr or "").strip()
    if dec.returncode != 0 or err_txt:
        return {
            "ok": False,
            "reason": f"Giải mã toàn tệp phát hiện lỗi (rc={dec.returncode}): {err_txt[:180]}",
            "signature": sig,
        }
    return {"ok": True, "reason": "", "signature": sig}


def transcode_to_canonical_1080p(
    src_mp4: Path,
    dst_mp4: Path,
    *,
    timeout: int = 900,
) -> dict[str, Any]:
    """Convert a valid legacy 2K (2560x1440) or mismatched MP4 once to canonical Full HD 1920x1080.

    Preserves audio losslessly (-c:a copy) when already AAC 48kHz stereo, preserves exact aspect ratio
    (no stretching), verifies full decode, and replaces atomically.
    """
    src_mp4 = Path(src_mp4).resolve()
    dst_mp4 = Path(dst_mp4).resolve()
    sig = probe_stream_signature(src_mp4)
    if not sig.get("ok"):
        return {"ok": False, "reason": sig.get("reason", "Tệp nguồn không hợp lệ")}

    audio_copy_ok = (
        sig.get("audio_codec") == AUDIO_CODEC
        and int(sig.get("sample_rate") or 0) == AUDIO_SAMPLE_RATE
        and int(sig.get("channels") or 0) == AUDIO_CHANNELS
    )
    dst_mp4.parent.mkdir(parents=True, exist_ok=True)
    tmp_out = dst_mp4.with_suffix(".1080p_tmp.mp4")
    vf = f"{aspect_safe_scale_filter(VIDEO_WIDTH, VIDEO_HEIGHT)},fps={VIDEO_FPS},format={VIDEO_PIX_FMT}"
    cmd = [
        "ffmpeg", "-nostdin", "-y", "-v", "error",
        "-i", str(src_mp4),
        "-map", "0:v:0", "-map", "0:a:0", "-sn",
        "-vf", vf,
        "-c:v", "libx264", "-preset", VIDEO_PRESET, "-tune", VIDEO_TUNE,
        "-crf", str(VIDEO_CRF), "-profile:v", VIDEO_PROFILE, "-level", VIDEO_LEVEL,
        "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709", "-color_range", "tv",
        "-r", str(VIDEO_FPS), "-g", str(VIDEO_FPS * 2), "-bf", "2",
        "-video_track_timescale", str(VIDEO_TIMESCALE), "-movie_timescale", str(VIDEO_TIMESCALE),
    ]
    if audio_copy_ok:
        cmd += ["-c:a", "copy"]
    else:
        cmd += ["-c:a", AUDIO_CODEC, "-b:a", AUDIO_BITRATE, "-ar", str(AUDIO_SAMPLE_RATE), "-ac", str(AUDIO_CHANNELS)]
    cmd += ["-movflags", "+faststart", str(tmp_out)]

    try:
        pr = subprocess.run(cmd, capture_output=True, text=True, check=False, timeout=timeout)
        if pr.returncode != 0:
            tmp_out.unlink(missing_ok=True)
            return {"ok": False, "reason": f"Chuyển 1080p thất bại: {(pr.stderr or '').strip()[:200]}"}
        chk = verify_full_decode(tmp_out, expect_1080p=True, min_duration_sec=1.0, timeout=min(300, timeout))
        if not chk["ok"]:
            tmp_out.unlink(missing_ok=True)
            return {"ok": False, "reason": f"Bản 1080p sau chuyển đổi không đạt kiểm chứng: {chk['reason']}"}
        tmp_out.replace(dst_mp4)
        return {
            "ok": True,
            "migrated_from": f"{sig['width']}x{sig['height']}",
            "audio_copied": audio_copy_ok,
            "signature": chk["signature"],
        }
    except Exception as exc:
        tmp_out.unlink(missing_ok=True)
        return {"ok": False, "reason": f"Lỗi chuyển đổi 1080p: {str(exc)[:160]}"}


class FrameExtractError(RuntimeError):
    """Structured error raised when FFmpeg cannot extract a valid frame (distinct from network/Gemini errors)."""

    def __init__(
        self,
        message: str,
        *,
        source_name: str = "",
        timestamp: float = 0.0,
        episode: int = 0,
        ffmpeg_stderr: str = "",
        attempts: int = 0,
        is_timeout: bool = False,
        is_eof: bool = False,
        bounds: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(message)
        self.source_name = source_name
        self.timestamp = float(timestamp)
        self.episode = int(episode or 0)
        self.ffmpeg_stderr = (ffmpeg_stderr or "")[:400]
        self.attempts = int(attempts)
        self.is_timeout = bool(is_timeout)
        self.is_eof = bool(is_eof)
        self.bounds = dict(bounds) if isinstance(bounds, dict) else {}


_MEDIA_BOUNDS_LOCK = threading.Lock()
_MEDIA_BOUNDS_CACHE: dict[tuple[str, int, int], dict[str, Any]] = {}
_DEST_LOCKS_GUARD = threading.Lock()
_DEST_LOCKS: dict[str, threading.Lock] = {}


def _file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _source_cache_sig(path: Path) -> str:
    """Fast content-sampled signature catching same-path source replacements even if size/mtime match."""
    st = path.stat()
    size = int(st.st_size)
    h = hashlib.sha256()
    h.update(f"{size}:{int(st.st_mtime_ns)}:".encode("utf-8"))
    with path.open("rb") as fh:
        head = fh.read(65536)
        h.update(head)
        if size > 65536:
            fh.seek(max(0, size - 65536))
            h.update(fh.read(65536))
    return f"{path.resolve()}|{size}|{int(st.st_mtime_ns)}|{h.hexdigest()[:24]}"


def _frame_meta_path(dst: Path) -> Path:
    return dst.with_name(f".{dst.name}.meta.json")


def _load_verified_frame_cache(
    dst: Path,
    *,
    src_sig: str,
    vf: str,
    quality: int | None,
    req_t: float,
    floor_t: float,
    allow_earlier: bool,
    min_bytes: int,
    last_pts: float | None,
    safe_end: float,
    past_video_eof: bool,
) -> tuple[dict[str, Any] | None, bool]:
    """Verify destination JPEG + sidecar metadata under destination lock.

    Returns (hit_result_or_None, should_unlink_stale).
    When `should_unlink_stale` is False, the file is valid for a DIFFERENT window/filter
    (so failing to extract for the new request won't corrupt an existing valid frame).
    """
    if not dst.exists():
        return None, False
    if not is_valid_image_file(dst, min_bytes=min_bytes):
        return None, True
    meta_p = _frame_meta_path(dst)
    if not meta_p.is_file():
        return None, True
    try:
        meta = json.loads(meta_p.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None, True
    if not isinstance(meta, dict) or meta.get("schema") != 1:
        return None, True
    # Verify bytes match sidecar (detects external/stale overwrite without meta update)
    try:
        actual_sha = _file_sha256(dst)
    except OSError:
        return None, True
    if meta.get("img_sha256") != actual_sha:
        return None, True
    # Verify source identity (catches same-path replacement) and filter identity
    if meta.get("source_sig") != src_sig:
        return None, True
    if str(meta.get("vf") or "") != str(vf or "") or meta.get("quality") != quality:
        return None, False
    try:
        used_ts = float(meta["used_ts"])
    except (KeyError, TypeError, ValueError):
        return None, True

    # Must strictly lie within [floor_t, req_t] and <= last_video_pts when known
    if used_ts < floor_t - 1e-3 or used_ts > req_t + 0.05:
        return None, False
    if last_pts is not None and used_ts > float(last_pts) + 0.02:
        return None, False
    if not allow_earlier:
        if abs(used_ts - req_t) > 0.05:
            return None, False
    else:
        clamped_eof = bool(meta.get("clamped_eof"))
        exact_hit = abs(used_ts - req_t) <= 0.05
        eof_hit = (
            clamped_eof
            and (
                (past_video_eof and safe_end > 0.0 and abs(used_ts - safe_end) <= 0.05)
                or (safe_end <= 0.0 and abs(float(meta.get("requested_ts") or -1.0) - round(req_t, 3)) <= 0.001)
            )
        )
        same_fallback = (
            abs(float(meta.get("requested_ts") or -1.0) - round(req_t, 3)) <= 0.001
            and float(meta.get("floor_ts") or 0.0) >= floor_t - 1e-3
            and (not past_video_eof or clamped_eof)
        )
        if not (exact_hit or eof_hit or same_fallback):
            return None, False

    return {
        "ok": True,
        "path": dst,
        "used_ts": round(used_ts, 3),
        "cached": True,
        "attempts": 0,
        "clamped_eof": bool(meta.get("clamped_eof")),
    }, False


def _write_frame_meta(
    dst: Path,
    *,
    src_sig: str,
    vf: str,
    quality: int | None,
    req_t: float,
    floor_t: float,
    used_ts: float,
    clamped_eof: bool,
    last_pts: float | None,
    safe_end: float,
    img_sha256: str,
) -> None:
    meta_p = _frame_meta_path(dst)
    payload = {
        "schema": 1,
        "source_sig": src_sig,
        "vf": str(vf or ""),
        "quality": quality,
        "requested_ts": round(float(req_t), 3),
        "floor_ts": round(float(floor_t), 3),
        "used_ts": round(float(used_ts), 3),
        "clamped_eof": bool(clamped_eof),
        "last_video_pts": round(float(last_pts), 3) if last_pts is not None else None,
        "safe_end_sec": round(float(safe_end), 3) if safe_end > 0.0 else 0.0,
        "img_sha256": img_sha256,
    }
    fd, tmp_name = tempfile.mkstemp(
        prefix=f".{dst.stem}.{os.getpid()}.{threading.get_ident()}.",
        suffix=".tmp.json",
        dir=str(dst.parent),
    )
    os.close(fd)
    tmp_meta = Path(tmp_name)
    try:
        tmp_meta.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
        os.replace(tmp_meta, meta_p)
    finally:
        tmp_meta.unlink(missing_ok=True)


def _get_dest_lock(path: Path) -> threading.Lock:
    key = str(path.resolve())
    with _DEST_LOCKS_GUARD:
        lk = _DEST_LOCKS.get(key)
        if lk is None:
            lk = threading.Lock()
            _DEST_LOCKS[key] = lk
        return lk


def _parse_tag_duration(raw: Any) -> float:
    txt = str(raw or "").strip()
    if not txt or txt.upper() == "N/A":
        return 0.0
    m = re.match(r"^(\d+):(\d+):(\d+(?:\.\d+)?)$", txt)
    if m:
        return int(m.group(1)) * 3600.0 + int(m.group(2)) * 60.0 + float(m.group(3))
    try:
        val = float(txt)
        return val if val > 0.0 else 0.0
    except ValueError:
        return 0.0


def probe_media_bounds(
    video_path: Path,
    *,
    timeout: int = 20,
    probe_tail: bool = True,
    use_cache: bool = True,
) -> dict[str, Any]:
    """Probe container, video track, audio track, last video PTS, and last keyframe without full-file decode."""
    p = Path(video_path)
    if not p.is_file():
        return {"ok": False, "source_name": p.name, "reason": f"Không tìm thấy tệp nguồn: {p.name}"}
    try:
        cache_key = _source_cache_sig(p)
    except OSError as exc:
        return {"ok": False, "source_name": p.name, "reason": str(exc)[:160]}

    if use_cache:
        with _MEDIA_BOUNDS_LOCK:
            hit = _MEDIA_BOUNDS_CACHE.get(cache_key)
            if hit is not None:
                return dict(hit)

    info: dict[str, Any] = {
        "ok": False,
        "source_name": p.name,
        "format_duration": 0.0,
        "video_duration": 0.0,
        "video_tag_duration": 0.0,
        "audio_duration": 0.0,
        "video_start_time": 0.0,
        "audio_start_time": 0.0,
        "audio_video_gap_sec": 0.0,
        "fps": 0.0,
        "video_codec": "",
        "last_video_pts": None,
        "last_video_end_pts": None,
        "last_keyframe_pts": None,
        "safe_end_sec": 0.0,
        "reason": "",
    }
    try:
        pr = subprocess.run(
            [
                "ffprobe", "-v", "error", "-print_format", "json",
                "-show_entries",
                "format=duration,start_time:stream=index,codec_type,codec_name,start_time,duration,r_frame_rate,avg_frame_rate:stream_tags=DURATION",
                str(p),
            ],
            capture_output=True, text=True, check=False, timeout=timeout,
        )
    except subprocess.TimeoutExpired:
        info["reason"] = f"ffprobe quá thời gian ({timeout}s)"
        return info
    except Exception as exc:
        info["reason"] = f"ffprobe lỗi: {str(exc)[:140]}"
        return info

    if pr.returncode != 0 or not (pr.stdout or "").strip():
        info["reason"] = f"ffprobe rc={pr.returncode}: {(pr.stderr or '').strip()[:160]}"
        return info
    try:
        meta = json.loads(pr.stdout)
    except Exception:
        info["reason"] = "ffprobe trả JSON không hợp lệ"
        return info

    fmt = meta.get("format") or {}
    streams = meta.get("streams") or []
    v = next((s for s in streams if s.get("codec_type") == "video"), None)
    a = next((s for s in streams if s.get("codec_type") == "audio"), None)
    if not v:
        info["reason"] = "Không tìm thấy luồng hình (video stream)"
        return info

    fmt_dur = _parse_tag_duration(fmt.get("duration"))
    v_stream_dur = _parse_tag_duration(v.get("duration"))
    v_tag_dur = _parse_tag_duration((v.get("tags") or {}).get("DURATION"))
    v_dur = v_stream_dur or v_tag_dur or 0.0
    a_dur = _parse_tag_duration(a.get("duration")) or _parse_tag_duration((a.get("tags") or {}).get("DURATION")) if a else 0.0
    v_start = _parse_tag_duration(v.get("start_time")) if not str(v.get("start_time") or "").startswith("-") else float(v.get("start_time") or 0.0)
    a_start = 0.0
    if a and a.get("start_time") not in (None, "", "N/A"):
        try:
            a_start = float(a["start_time"])
        except ValueError:
            a_start = 0.0
    fps = _parse_fps(v.get("avg_frame_rate") or v.get("r_frame_rate") or "")

    info.update({
        "ok": True,
        "format_duration": round(fmt_dur, 3),
        "video_duration": round(v_dur, 3),
        "video_tag_duration": round(v_tag_dur, 3),
        "audio_duration": round(a_dur, 3),
        "video_start_time": round(v_start, 3),
        "audio_start_time": round(a_start, 3),
        "fps": round(fps, 3),
        "video_codec": str(v.get("codec_name") or "").lower(),
    })

    if probe_tail and (v_dur > 0.0 or fmt_dur > 0.0):
        est_end = v_dur if v_dur > 0.0 else fmt_dur
        spans = (35.0, 110.0) if est_end > 45.0 else (est_end + 5.0,)
        for back in spans:
            start_at = max(0.0, est_end - back)
            try:
                rp = subprocess.run(
                    [
                        "ffprobe", "-v", "error", "-select_streams", "v:0",
                        "-read_intervals", f"{start_at:.3f}%",
                        "-show_entries", "packet=pts_time,duration_time,flags",
                        "-of", "csv=p=0", str(p),
                    ],
                    capture_output=True, text=True, check=False, timeout=min(15, timeout),
                )
            except Exception:
                continue
            last_pts: float | None = None
            last_end: float | None = None
            last_kf: float | None = None
            for ln in (rp.stdout or "").splitlines():
                parts = ln.strip().split(",")
                if not parts or not parts[0] or parts[0].upper() == "N/A":
                    continue
                try:
                    pts = float(parts[0])
                except ValueError:
                    continue
                dur_p = 0.0
                if len(parts) > 1 and parts[1] and parts[1].upper() != "N/A":
                    try:
                        dur_p = max(0.0, float(parts[1]))
                    except ValueError:
                        dur_p = 0.0
                flags = parts[2] if len(parts) > 2 else ""
                if last_pts is None or pts > last_pts:
                    last_pts = pts
                    last_end = pts + dur_p
                if "K" in flags and (last_kf is None or pts > last_kf):
                    last_kf = pts
            if last_pts is not None:
                info["last_video_pts"] = round(last_pts, 3)
                info["last_video_end_pts"] = round(last_end if last_end is not None else last_pts, 3)
                if last_kf is not None:
                    info["last_keyframe_pts"] = round(last_kf, 3)
                break

    eff_v = float(info["last_video_end_pts"] or info["last_video_pts"] or v_dur or fmt_dur or 0.0)
    if eff_v > 0.0 and v_dur <= 0.0:
        info["video_duration"] = round(eff_v, 3)
    if a_dur > 0.0 and eff_v > 0.0:
        info["audio_video_gap_sec"] = round((a_dur + a_start) - eff_v, 3)
    elif fmt_dur > 0.0 and eff_v > 0.0:
        info["audio_video_gap_sec"] = round(fmt_dur - eff_v, 3)

    if info["last_video_pts"] is not None:
        pad_tail = max(0.08, (2.0 / fps) if fps > 1.0 else 0.08)
        info["safe_end_sec"] = round(max(0.0, float(info["last_video_pts"]) - pad_tail), 3)
    elif v_dur > 0.0:
        info["safe_end_sec"] = round(max(0.0, v_dur - 0.5), 3)
    elif fmt_dur > 0.0:
        info["safe_end_sec"] = round(max(0.0, fmt_dur - 0.5), 3)

    if use_cache:
        with _MEDIA_BOUNDS_LOCK:
            _MEDIA_BOUNDS_CACHE[cache_key] = dict(info)
    return info


def is_valid_image_file(path: Path, *, min_bytes: int = 128) -> bool:
    """Verify an image file exists, meets minimum size, and fully decodes with non-zero dimensions."""
    p = Path(path)
    try:
        if not p.is_file() or p.stat().st_size < int(min_bytes):
            return False
        from PIL import Image

        with Image.open(p) as im:
            im.load()
            w, h = im.size
            return w > 0 and h > 0
    except Exception:
        return False


def extract_video_frame(
    source: Path,
    target_sec: float,
    out_path: Path,
    *,
    vf: str = "scale=224:126:force_original_aspect_ratio=decrease,pad=224:126:(ow-iw)/2:(oh-ih)/2",
    quality: int | None = None,
    per_attempt_timeout: float = 12.0,
    total_timeout: float = 30.0,
    threads: int = 1,
    pre_roll_sec: float = 8.0,
    allow_earlier: bool = True,
    backoffs: tuple[float, ...] = (0.5, 1.5),
    min_ts: float = 0.0,
    min_bytes: int = 128,
    episode: int = 0,
    bounds: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Safely extract one verified JPEG frame using bounded combined seek (NEVER bare `-i src -ss t`).

    Protections:
      - Never decodes from 00:00:00 (uses `-ss <pre> -i <src> -ss <delta>` bounded pre-roll).
      - Catches `subprocess.TimeoutExpired` per attempt and enforces `total_timeout`.
      - Writes to a unique temp file per thread/call, validates JPEG decode, then atomically replaces `out_path`.
      - Serializes concurrent writes to the same destination path.
      - Raises structured `FrameExtractError` on unrecoverable failure.
    """
    src = Path(source)
    dst = Path(out_path)
    dst.parent.mkdir(parents=True, exist_ok=True)
    req_t = max(0.0, float(target_sec))
    floor_t = max(0.0, float(min_ts))
    last_pts = bounds.get("last_video_pts") if isinstance(bounds, dict) else None
    safe_end = float(bounds.get("safe_end_sec") or 0.0) if isinstance(bounds, dict) else 0.0
    last_kf = bounds.get("last_keyframe_pts") if isinstance(bounds, dict) else None

    past_video_eof = last_pts is not None and req_t > float(last_pts) + 0.02
    try:
        src_sig = _source_cache_sig(src) if src.is_file() else f"{src.resolve()}|missing"
    except OSError:
        src_sig = f"{src.resolve()}|unreadable"

    with _get_dest_lock(dst):
        hit, should_unlink = _load_verified_frame_cache(
            dst,
            src_sig=src_sig,
            vf=vf,
            quality=quality,
            req_t=req_t,
            floor_t=floor_t,
            allow_earlier=allow_earlier,
            min_bytes=min_bytes,
            last_pts=last_pts,
            safe_end=safe_end,
            past_video_eof=past_video_eof,
        )
        if hit is not None:
            return hit
        if should_unlink:
            dst.unlink(missing_ok=True)
            _frame_meta_path(dst).unlink(missing_ok=True)

        # Build bounded seek plan: (target_for_frame, pre_roll_sec).
        # pre_roll_sec == 0 => fast keyframe seek (`-ss t -i src`);
        # pre_roll_sec > 0  => bounded accurate combined seek (`-ss (t-pre) -i src -ss pre`).
        plan: list[tuple[float, float]] = []
        seen_plan: set[tuple[int, int]] = set()

        def _add(ts: float, pre: float) -> None:
            ct = max(floor_t, float(ts))
            if last_pts is not None and ct > float(last_pts) + 0.02 and not allow_earlier:
                return
            cp = max(0.0, min(float(pre), ct))
            key = (round(ct * 1000), round(cp * 1000))
            if key not in seen_plan:
                seen_plan.add(key)
                plan.append((ct, cp))

        if not past_video_eof:
            # 1) Fast keyframe-near seek, 2) Accurate combined seek within GOP window
            _add(req_t, 0.0)
            _add(req_t, max(2.0, float(pre_roll_sec)))
        elif allow_earlier:
            # Target already past last video PTS — jump straight to safe tail within current floor!
            if safe_end >= floor_t and safe_end > 0.0:
                _add(safe_end, 0.0)
                _add(safe_end, max(2.0, float(pre_roll_sec)))
            if last_kf is not None and float(last_kf) >= floor_t:
                _add(float(last_kf), 0.0)

        if allow_earlier:
            for d in backoffs:
                bt = max(floor_t, req_t - float(d))
                if last_pts is not None and bt > float(last_pts):
                    continue
                _add(bt, 0.0)
            if not past_video_eof:
                _add(req_t, max(12.0, float(pre_roll_sec) * 2.0))
                if safe_end >= floor_t and safe_end > 0.0 and req_t > safe_end:
                    _add(safe_end, max(2.0, float(pre_roll_sec)))

        deadline = time.monotonic() + max(2.0, float(total_timeout))
        attempts = 0
        any_timeout = False
        last_err = ""
        tid = threading.get_ident()
        pid = os.getpid()

        for cand_t, pre_s in plan:
            remaining = deadline - time.monotonic()
            if remaining < 1.0:
                any_timeout = True
                last_err = last_err or f"hết tổng thời gian {total_timeout:.0f}s"
                break
            att_timeout = min(max(1.5, float(per_attempt_timeout)), remaining)
            pre_seek = max(0.0, cand_t - pre_s)
            post_seek = cand_t - pre_seek
            fd, tmp_name = tempfile.mkstemp(
                prefix=f".{dst.stem}.{pid}.{tid}.",
                suffix=".tmp.jpg",
                dir=str(dst.parent),
            )
            os.close(fd)
            tmp_path = Path(tmp_name)
            try:
                cmd = ["ffmpeg", "-nostdin", "-y", "-loglevel", "error"]
                if threads and threads > 0:
                    cmd += ["-threads", str(int(threads))]
                cmd += ["-ss", f"{pre_seek:.3f}", "-i", str(src)]
                if post_seek > 0.001:
                    cmd += ["-ss", f"{post_seek:.3f}"]
                cmd += ["-map", "0:v:0", "-an", "-sn", "-frames:v", "1"]
                if vf:
                    cmd += ["-vf", vf]
                if quality is not None:
                    cmd += ["-q:v", str(int(quality))]
                if threads and threads > 0:
                    cmd += ["-threads", str(int(threads))]
                cmd += [str(tmp_path)]

                attempts += 1
                proc = subprocess.run(cmd, capture_output=True, text=True, check=False, timeout=att_timeout)
                if proc.returncode == 0 and is_valid_image_file(tmp_path, min_bytes=min_bytes):
                    img_sha = _file_sha256(tmp_path)
                    used_r = round(cand_t, 3)
                    os.replace(tmp_path, dst)
                    _write_frame_meta(
                        dst,
                        src_sig=src_sig,
                        vf=vf,
                        quality=quality,
                        req_t=req_t,
                        floor_t=floor_t,
                        used_ts=used_r,
                        clamped_eof=past_video_eof,
                        last_pts=last_pts,
                        safe_end=safe_end,
                        img_sha256=img_sha,
                    )
                    return {
                        "ok": True,
                        "path": dst,
                        "used_ts": used_r,
                        "cached": False,
                        "attempts": attempts,
                        "clamped_eof": past_video_eof,
                    }
                stderr_snip = (proc.stderr or "").strip()
                if stderr_snip:
                    last_err = stderr_snip[:240]
                elif proc.returncode != 0:
                    last_err = f"ffmpeg rc={proc.returncode}"
                else:
                    last_err = "ffmpeg không xuất được khung hình hợp lệ (0 byte hoặc JPG hỏng/thiếu frame)"
            except subprocess.TimeoutExpired:
                any_timeout = True
                last_err = f"ffmpeg quá thời gian {att_timeout:.1f}s tại mốc {cand_t:.2f}s (seek {pre_seek:.2f}s + {post_seek:.2f}s)"
            except OSError as exc:
                last_err = f"lỗi gọi ffmpeg: {str(exc)[:180]}"
            finally:
                tmp_path.unlink(missing_ok=True)

        ep_lbl = f"tập {episode}, " if episode else ""
        is_eof = past_video_eof or ("0 byte" in last_err and last_pts is not None and req_t >= float(last_pts) - 2.0)
        bounds_note = ""
        if isinstance(bounds, dict) and bounds.get("ok"):
            bounds_note = (
                f" [video={bounds.get('video_duration', 0):.2f}s, "
                f"last_pts={bounds.get('last_video_pts')}, "
                f"format={bounds.get('format_duration', 0):.2f}s, "
                f"a_v_gap={bounds.get('audio_video_gap_sec', 0):.2f}s]"
            )
        reason = last_err or "không có hình tại mốc yêu cầu"
        msg = (
            f"Lỗi tách khung hình FFmpeg ({ep_lbl}mốc {req_t:.2f}s, {src.name}): {reason}"
            f"{bounds_note}"
        )
        raise FrameExtractError(
            msg,
            source_name=src.name,
            timestamp=req_t,
            episode=episode,
            ffmpeg_stderr=last_err,
            attempts=attempts,
            is_timeout=any_timeout,
            is_eof=is_eof,
            bounds=bounds,
        )

