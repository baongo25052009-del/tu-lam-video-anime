#!/usr/bin/env python3
"""
Akame Studio — Single Source of Truth for Full HD 1920x1080 Video Profile.

Used consistently by recap_agent.py, vendor/recap_builder.py, qa_inspector.py,
checkpoint_utils.py, agent.py, web_app.py, and all tests.
"""
from __future__ import annotations

import json
import subprocess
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
