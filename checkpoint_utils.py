#!/usr/bin/env python3
"""
Akame Studio — Unified Checkpoint, MP4 Integrity & Artifact Verification Utilities.

Fixes:
  1. Identical cache directory & canonical key across restore/save (including auto-pick -> resume).
  2. Safe read-only migration of legacy caches (e.g. #50770427438, #50791408932) without deleting old caches
     or confusing different series/sources/edit versions.
  3. True ffprobe + ffmpeg tail-decode MP4 integrity verification (rejects zero-filled or truncated files).
  4. Shell-based artifact inspection replacing unreliable `hashFiles('/tmp/...')` in GitHub Actions.
  5. Durable upload build_id across retries and cross-server switches (zero run_id drift).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

from job_coordinator import canonical_series_key
from video_profile import (
    MIGRATABLE_LEGACY_RESOLUTIONS,
    RENDER_PROFILE_ID,
    VIDEO_HEIGHT,
    VIDEO_WIDTH,
    transcode_to_canonical_1080p,
)

TZ_VN = timezone(timedelta(hours=7))
EDIT_VERSION = 7


def _vn_now_str() -> str:
    return datetime.now(TZ_VN).strftime("%H:%M %d/%m/%Y")


def urls_digest(urls: list[str] | str) -> str:
    if isinstance(urls, str):
        lines = [ln.strip() for ln in urls.splitlines() if ln.strip()]
    else:
        lines = [str(x).strip() for x in (urls or []) if str(x).strip()]
    if not lines:
        return ""
    return hashlib.sha256("\n".join(lines).encode("utf-8")).hexdigest()[:16]


def _normalize_seasons_tag(seasons: str | None) -> str:
    raw = str(seasons or "").strip().lower()
    if not raw:
        return ""
    if raw in ("all", "from_s1"):
        return raw
    nums = re.findall(r"\d+", raw)
    if nums:
        return ",".join(nums)
    return re.sub(r"[^a-z0-9,_-]+", "", raw)


def stable_checkpoint_id(
    anime: str,
    ep_start: int | str = 1,
    ep_end: int | str = 0,
    *,
    source_mode: str = "search",
    urls_sha: str = "",
    edit_version: int = EDIT_VERSION,
    anilist_id: int | None = None,
    series_key: str = "",
    seasons: str = "",
) -> str:
    """Stable canonical ID across workflow prep (pre-AniList, ep_end=0), auto-pick -> resume, and machines.

    Uses canonical name+season key (WITHOUT network-dependent anilist_id or ep_end) so workflow
    restore keys computed before agent.py runs ALWAYS match save keys emitted after auto_pick/resolve.
    Episode/source/version safety is additionally enforced by verify_checkpoint_dir().
    """
    _ = (ep_start, ep_end, anilist_id)
    base_key = canonical_series_key(anime) if (anime or "").strip() else (series_key or "")
    if not base_key:
        return ""
    sm = (source_mode or "search").strip().lower()
    s_tag = _normalize_seasons_tag(seasons)
    raw = f"v2|{base_key}|{sm}|{urls_sha if sm == 'links' else ''}|ev{int(edit_version)}"
    if s_tag:
        raw += f"|ms:{s_tag}"
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:16]


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as fh:
        while True:
            chunk = fh.read(1024 * 1024)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def build_cache_keys(
    *,
    server_slot: int,
    anime: str,
    ep_start: int | str,
    ep_end: int | str,
    source_mode: str = "search",
    urls_sha: str = "",
    edit_version: int = EDIT_VERSION,
    anilist_id: int | None = None,
    series_key: str = "",
    run_id: str = "0",
    seasons: str = "",
) -> dict[str, str]:
    """Return separated v2 completed-episode keys, v2 draft-only keys, and legacy read-only fallback prefixes."""
    ep_s = str(int(ep_start or 1))
    ep_e = str(int(ep_end or 0))
    s_tag = _normalize_seasons_tag(seasons)
    sid = stable_checkpoint_id(
        anime, ep_s, ep_e,
        source_mode=source_mode, urls_sha=urls_sha,
        edit_version=edit_version, anilist_id=anilist_id, series_key=series_key,
        seasons=s_tag,
    )
    prefix = f"akame-ckpt-v2-c{server_slot}-{sid}-" if sid else ""
    range_prefix = f"{prefix}e{ep_s}-{ep_e}-" if prefix else ""
    full_key = f"{range_prefix}{run_id}" if range_prefix else ""
    draft_prefix = f"akame-ckpt-v2-draft-c{server_slot}-{sid}-" if sid else ""
    draft_range_prefix = f"{draft_prefix}e{ep_s}-{ep_e}-" if draft_prefix else ""
    draft_full_key = f"{draft_range_prefix}{run_id}" if draft_range_prefix else ""
    an_low = (anime or "").strip().lower()
    # Multi-season runs must never fall back to legacy single-season caches
    if s_tag:
        legacy_prefix = ""
        legacy_prefix_all = ""
    else:
        legacy_slug = hashlib.md5(f"{an_low}|{ep_s}|{ep_e}".encode("utf-8")).hexdigest()[:12]
        legacy_slug_all = hashlib.md5(f"{an_low}|{ep_s}|0".encode("utf-8")).hexdigest()[:12]
        legacy_prefix = f"akame-c{server_slot}-{legacy_slug}-" if an_low else ""
        legacy_prefix_all = f"akame-c{server_slot}-{legacy_slug_all}-" if an_low else ""
    return {
        "stable_id": sid,
        "cache_prefix": prefix,
        "cache_range_prefix": range_prefix,
        "cache_key": full_key,
        "draft_cache_prefix": draft_prefix,
        "draft_cache_range_prefix": draft_range_prefix,
        "draft_cache_key": draft_full_key,
        "legacy_cache_prefix": legacy_prefix,
        "legacy_cache_prefix_all": legacy_prefix_all,
    }


def stable_upload_marker(
    series_key: str,
    done_eps: list[int],
    *,
    source_mode: str = "search",
    urls_sha: str = "",
    edit_version: int = EDIT_VERSION,
    render_profile: str = "",
    seasons: str = "",
) -> str:
    """Durable anti-duplicate YouTube upload build ID decoupled from render resolution/version & run_id.

    Switching render profile (e.g. 2K 1440p -> Full HD 1080p) or edit_version MUST NOT change
    the upload marker for the same series + episode range + source, preventing duplicate uploads.
    """
    _ = (edit_version, render_profile)
    eps_norm = ",".join(str(int(e)) for e in sorted({int(e) for e in done_eps if int(e) >= 1}))
    sm = (source_mode or "search").strip().lower()
    s_tag = _normalize_seasons_tag(seasons)
    raw = f"upv2|{series_key}|{eps_norm}|{sm}|{urls_sha if sm == 'links' else ''}"
    if s_tag:
        raw += f"|ms:{s_tag}"
    return "b" + hashlib.sha256(raw.encode("utf-8")).hexdigest()[:20]


def verify_mp4_integrity(
    mp4_path: Path,
    *,
    min_duration_sec: float = 5.0,
    min_bytes: int = 16384,
) -> dict[str, Any]:
    """Real ffprobe + tail-frame decode verification. Rejects zero-filled, corrupt, or truncated MP4s."""
    mp4_path = Path(mp4_path)
    if not mp4_path.is_file():
        return {"ok": False, "reason": "Không tìm thấy tệp MP4"}
    size = mp4_path.stat().st_size
    if size < min_bytes:
        return {"ok": False, "reason": f"Kích thước tệp quá nhỏ ({size} bytes)"}

    try:
        pr = subprocess.run(
            ["ffprobe", "-v", "error", "-print_format", "json", "-show_format", "-show_streams", str(mp4_path)],
            capture_output=True, text=True, check=False, timeout=25,
        )
    except Exception as exc:
        return {"ok": False, "reason": f"Lỗi ffprobe: {str(exc)[:120]}"}
    if pr.returncode != 0 or not (pr.stdout or "").strip():
        return {"ok": False, "reason": f"MP4 hỏng hoặc chưa đóng gói xong ({(pr.stderr or '').strip()[:120]})"}

    try:
        meta = json.loads(pr.stdout)
    except Exception:
        return {"ok": False, "reason": "ffprobe trả JSON không hợp lệ"}

    streams = meta.get("streams") or []
    v = next((s for s in streams if s.get("codec_type") == "video"), None)
    a = next((s for s in streams if s.get("codec_type") == "audio"), None)
    if not v or not a:
        return {"ok": False, "reason": f"Thiếu luồng hình/tiếng (video={bool(v)}, audio={bool(a)})"}

    w, h = int(v.get("width") or 0), int(v.get("height") or 0)
    if w < 160 or h < 90:
        return {"ok": False, "reason": f"Độ phân giải không hợp lệ ({w}x{h})"}

    dur = float((meta.get("format") or {}).get("duration") or v.get("duration") or 0.0)
    a_dur = float(a.get("duration") or dur or 0.0)
    if dur < float(min_duration_sec):
        return {"ok": False, "reason": f"Thời lượng quá ngắn ({dur:.2f}s < {min_duration_sec:.1f}s)"}
    if a_dur < float(min_duration_sec) * 0.8:
        return {"ok": False, "reason": f"Luồng âm thanh bị cắt ngắn ({a_dur:.2f}s vs hình {dur:.2f}s)"}
    if abs(dur - a_dur) > max(1.5, dur * 0.15):
        return {"ok": False, "reason": f"Lệch thời lượng hình/tiếng quá lớn ({dur:.2f}s vs {a_dur:.2f}s)"}

    # Decode tail ~0.6s to catch truncated or mid-write moov/mdat corruption
    try:
        dec = subprocess.run(
            ["ffmpeg", "-nostdin", "-v", "error", "-sseof", "-0.6", "-i", str(mp4_path), "-f", "null", "-"],
            capture_output=True, text=True, check=False, timeout=30,
        )
        if dec.returncode != 0:
            return {"ok": False, "reason": f"MP4 bị cắt cụt/lỗi giải mã cuối tệp: {(dec.stderr or '').strip()[:120]}"}
    except Exception as exc:
        return {"ok": False, "reason": f"Lỗi giải mã kiểm tra MP4: {str(exc)[:100]}"}

    return {
        "ok": True,
        "width": w,
        "height": h,
        "duration_sec": round(dur, 2),
        "audio_duration_sec": round(a_dur, 2),
        "size_bytes": size,
    }


def _copy_if_newer(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists() and dst.stat().st_size == src.stat().st_size and dst.stat().st_mtime_ns == src.stat().st_mtime_ns:
        return
    tmp = dst.with_suffix(dst.suffix + ".tmp")
    shutil.copy2(src, tmp)
    tmp.replace(dst)


_SCENE_PROGRESS = "scene_progress.json"

_WORK_SYNC_FILES = (
    _SCENE_PROGRESS,
    "storyboard.json",
    "storyboard_timed.json",
    "storyboard_draft.json",
    "storyboard_context.json",
    "pre_pace_beats.json",
    "subs.json",
    "segment_analysis.json",
    "camera_cuts.json",
    "ep_metrics.json",
    "audio_audit.json",
    "frame_alignment.json",
    "qa_report.json",
    "story_state.json",
    "series_lexicon.json",
)

_DRAFT_SYNC_FILES = (
    "storyboard.json",
    "storyboard_timed.json",
    "storyboard_draft.json",
    "storyboard_context.json",
    "pre_pace_beats.json",
    "subs.json",
    "segment_analysis.json",
    "camera_cuts.json",
    "vision_excised.json",
    "ep_metrics.json",
    "story_state.json",
    "series_lexicon.json",
)


def sync_episode_to_ckpt(proj: Path, ckpt_dir: Path, ep_num: int, *, include_media: bool = True) -> None:
    """Mirror verified episode MP4 + storyboard/subs/analysis artifacts into the unified checkpoint directory."""
    src_mp4 = proj / "out" / f"ep{ep_num:02d}_final.mp4"
    if include_media and src_mp4.is_file():
        _copy_if_newer(src_mp4, ckpt_dir / "out" / src_mp4.name)
    ep_work = proj / "work" / f"ep{ep_num:02d}"
    if ep_work.is_dir():
        for fname in _WORK_SYNC_FILES:
            fp = ep_work / fname
            if fp.is_file():
                _copy_if_newer(fp, ckpt_dir / "work" / f"ep{ep_num:02d}" / fname)


def sync_draft_to_ckpt(
    proj: Path,
    draft_dir: Path,
    ep_num: int,
    *,
    anime_name: str = "",
    anilist_id: int | None = None,
    series_key: str = "",
    source_mode: str = "search",
    urls_sha: str = "",
    edit_version: int = EDIT_VERSION,
    seasons: str = "",
) -> bool:
    """Mirror ONLY lightweight draft/ASR/segment_analysis files into isolated draft_dir (never touches completed-ep ckpt)."""
    ep_work = Path(proj) / "work" / f"ep{ep_num:02d}"
    draft_dir = Path(draft_dir)
    copied = False
    if ep_work.is_dir():
        for fname in (*_DRAFT_SYNC_FILES, _SCENE_PROGRESS):
            fp = ep_work / fname
            if fp.is_file():
                _copy_if_newer(fp, draft_dir / "work" / f"ep{ep_num:02d}" / fname)
                copied |= fname != _SCENE_PROGRESS
    if not copied:
        return False

    s_tag = _normalize_seasons_tag(seasons)
    draft_eps: set[int] = {int(ep_num)}
    mf = draft_dir / "draft_manifest.json"
    if mf.is_file():
        try:
            old = json.loads(mf.read_text(encoding="utf-8"))
            if (
                isinstance(old, dict)
                and str(old.get("series_key") or "") == str(series_key)
                and _normalize_seasons_tag(old.get("seasons")) == s_tag
            ):
                for e in (old.get("draft_eps") or []):
                    if re.fullmatch(r"[1-9][0-9]{0,5}", str(e)):
                        draft_eps.add(int(e))
        except Exception:
            pass
    payload = {
        "kind": "draft_only",
        "anime": anime_name,
        "anilist_id": anilist_id,
        "series_key": series_key,
        **({"seasons": s_tag} if s_tag else {}),
        "source_mode": source_mode,
        "urls_sha": urls_sha,
        "edit_version": int(edit_version),
        "draft_eps": sorted(draft_eps),
        "saved_at": _vn_now_str(),
    }
    draft_dir.mkdir(parents=True, exist_ok=True)
    tmp = draft_dir / "draft_manifest.json.tmp"
    tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    tmp.replace(mf)
    return True


def verify_draft_dir(
    draft_dir: Path,
    *,
    series_key: str,
    source_mode: str,
    edit_version: int,
    urls_sha: str = "",
    selected_eps: list[int] | None = None,
    anime_name: str = "",
    seasons: str = "",
) -> dict[str, Any]:
    """Verify isolated draft_dir provenance before reusing partial ASR/segment/storyboard drafts."""
    draft_dir = Path(draft_dir)
    mf = draft_dir / "draft_manifest.json"
    if not mf.is_file():
        return {"valid": False, "draft_eps": [], "reason": "Chưa có draft_manifest.json"}
    try:
        data = json.loads(mf.read_text(encoding="utf-8"))
    except Exception:
        return {"valid": False, "draft_eps": [], "reason": "draft_manifest.json bị hỏng"}
    if not isinstance(data, dict):
        return {"valid": False, "draft_eps": [], "reason": "draft_manifest.json sai định dạng"}

    mf_skey = str(data.get("series_key") or "")
    skey_match = (mf_skey == str(series_key))
    if not skey_match:
        both_anilist = mf_skey.startswith("anilist:") and str(series_key).startswith("anilist:")
        if not both_anilist and anime_name and data.get("anime"):
            skey_match = canonical_series_key(str(data.get("anime") or "")) == canonical_series_key(anime_name)
    if not skey_match:
        return {"valid": False, "draft_eps": [], "reason": "Bản nháp thuộc bộ phim/mùa khác"}
    if _normalize_seasons_tag(data.get("seasons")) != _normalize_seasons_tag(seasons):
        return {"valid": False, "draft_eps": [], "reason": "Bản nháp thuộc cấu hình ghép phần khác"}
    if str(data.get("source_mode") or "") != str(source_mode):
        return {"valid": False, "draft_eps": [], "reason": "Bản nháp khác chế độ nguồn"}
    if source_mode == "links" and urls_sha and str(data.get("urls_sha") or "") != urls_sha:
        return {"valid": False, "draft_eps": [], "reason": "Bản nháp khác danh sách link tay"}
    if str(data.get("edit_version") or 0) != str(edit_version):
        return {"valid": False, "draft_eps": [], "reason": "Bản nháp khác phiên bản dựng cảnh"}

    allowed = set(selected_eps) if selected_eps else None
    found_eps: list[int] = []
    work_root = draft_dir / "work"
    if work_root.is_dir():
        for ep_d in sorted(work_root.glob("ep*")):
            if not ep_d.is_dir() or not re.fullmatch(r"ep[0-9]+", ep_d.name):
                continue
            ep = int(ep_d.name[2:])
            if allowed is not None and ep not in allowed:
                continue
            if any((ep_d / fn).is_file() for fn in _DRAFT_SYNC_FILES):
                found_eps.append(ep)
    return {
        "valid": len(found_eps) > 0,
        "draft_eps": sorted(found_eps),
        "manifest": data,
        "reason": "" if found_eps else "Không có tệp bản nháp hợp lệ",
    }


def restore_draft_into_proj(draft_dir: Path, proj: Path, *, selected: set[int] | None = None) -> list[int]:
    """Copy verified partial draft files from draft_dir into working proj without touching completed MP4s."""
    restored: list[int] = []
    work_src = Path(draft_dir) / "work"
    if not work_src.is_dir():
        return restored
    for ep_d in sorted(work_src.glob("ep*")):
        if not ep_d.is_dir() or not re.fullmatch(r"ep[0-9]+", ep_d.name):
            continue
        ep = int(ep_d.name[2:])
        if selected is not None and ep not in selected:
            continue
        any_copied = False
        for fname in (*_DRAFT_SYNC_FILES, _SCENE_PROGRESS):
            fp = ep_d / fname
            if fp.is_file():
                dst = Path(proj) / "work" / ep_d.name / fname
                if not dst.exists():
                    _copy_if_newer(fp, dst)
                    any_copied |= fname != _SCENE_PROGRESS
        if any_copied:
            restored.append(ep)
    return sorted(restored)


def restore_ckpt_into_proj(ckpt_dir: Path, proj: Path, *, verified: set[int] | None = None,
                           selected: set[int] | None = None) -> list[int]:
    """Copy verified checkpoint MP4s and storyboard drafts from unified ckpt_dir into working proj."""
    restored_eps: list[int] = []
    out_src = ckpt_dir / "out"
    if out_src.is_dir():
        for mp4 in sorted(out_src.glob("ep*_final.mp4")):
            m = re.match(r"ep(\d+)_final\.mp4$", mp4.name, re.I)
            if m and (verified is None or int(m.group(1)) in verified):
                _copy_if_newer(mp4, proj / "out" / mp4.name)
                restored_eps.append(int(m.group(1)))
    work_src = ckpt_dir / "work"
    if work_src.is_dir():
        for ep_d in sorted(work_src.glob("ep*")):
            if not ep_d.is_dir() or not re.fullmatch(r"ep[0-9]+", ep_d.name):
                continue
            if selected is not None and int(ep_d.name[2:]) not in selected:
                continue
            for fp in ep_d.iterdir():
                if fp.is_file():
                    _copy_if_newer(fp, proj / "work" / ep_d.name / fp.name)
    mf = ckpt_dir / "checkpoint_manifest.json"
    if mf.is_file():
        _copy_if_newer(mf, proj / "checkpoint_manifest.json")
    return sorted(set(restored_eps))


def verify_checkpoint_dir(
    ckpt_dir: Path,
    *,
    series_key: str,
    source_mode: str,
    edit_version: int,
    urls_sha: str = "",
    selected_eps: list[int] | None = None,
    min_duration_sec: float = 5.0,
    anime_name: str = "",
    seasons: str = "",
) -> dict[str, Any]:
    """Strictly verify checkpoint_manifest.json + SHA-256 + ffprobe integrity of every claimed epNN_final.mp4."""
    ckpt_dir = Path(ckpt_dir)
    mf = ckpt_dir / "checkpoint_manifest.json"
    if not mf.is_file():
        return {
            "valid": False, "has_drafts": False, "checkpoint_kind": "none",
            "done_eps": [], "draft_eps": [], "rejected_eps": {},
            "reason": "Chưa có checkpoint_manifest.json",
        }
    try:
        data = json.loads(mf.read_text(encoding="utf-8"))
    except Exception:
        return {
            "valid": False, "has_drafts": False, "checkpoint_kind": "none",
            "done_eps": [], "draft_eps": [], "rejected_eps": {},
            "reason": "checkpoint_manifest.json bị hỏng",
        }

    if not isinstance(data, dict) or not isinstance(data.get("done_eps", []), list):
        return {
            "valid": False, "has_drafts": False, "checkpoint_kind": "none",
            "done_eps": [], "draft_eps": [], "rejected_eps": {},
            "reason": "Mốc lưu sai định dạng",
        }
    mf_skey = str(data.get("series_key") or "")
    skey_match = (mf_skey == str(series_key))
    if not skey_match:
        # Allow fallback match by normalized series+season name ONLY if one side lacked an anilist: ID
        both_anilist = mf_skey.startswith("anilist:") and str(series_key).startswith("anilist:")
        if not both_anilist and anime_name and data.get("anime"):
            skey_match = canonical_series_key(str(data.get("anime") or "")) == canonical_series_key(anime_name)
    if not skey_match:
        return {
            "valid": False, "has_drafts": False, "checkpoint_kind": "none",
            "done_eps": [], "draft_eps": [], "rejected_eps": {},
            "reason": "Checkpoint thuộc bộ phim/mùa khác",
        }
    if _normalize_seasons_tag(data.get("seasons")) != _normalize_seasons_tag(seasons):
        return {
            "valid": False, "has_drafts": False, "checkpoint_kind": "none",
            "done_eps": [], "draft_eps": [], "rejected_eps": {},
            "reason": "Checkpoint thuộc cấu hình ghép phần khác",
        }
    if str(data.get("source_mode") or "") != str(source_mode):
        return {
            "valid": False, "has_drafts": False, "checkpoint_kind": "none",
            "done_eps": [], "draft_eps": [], "rejected_eps": {},
            "reason": "Checkpoint khác chế độ nguồn (link tay vs tìm tên)",
        }
    if source_mode == "links" and urls_sha and str(data.get("urls_sha") or "") != urls_sha:
        return {
            "valid": False, "has_drafts": False, "checkpoint_kind": "none",
            "done_eps": [], "draft_eps": [], "rejected_eps": {},
            "reason": "Danh sách link tay khác với checkpoint",
        }
    if str(data.get("edit_version") or 0) != str(edit_version):
        return {
            "valid": False, "has_drafts": False, "checkpoint_kind": "none",
            "done_eps": [], "draft_eps": [], "rejected_eps": {},
            "reason": "Phiên bản dựng cảnh đã thay đổi",
        }

    allowed_eps = set(selected_eps) if selected_eps else None
    ep_hashes = data.get("episode_hashes") if isinstance(data.get("episode_hashes"), dict) else {}
    verified_eps: list[int] = []
    legacy_2k_eps: list[int] = []
    episode_resolutions: dict[int, str] = {}
    rejected_eps: dict[int, str] = {}
    out_dir = ckpt_dir / "out"
    for ep in sorted({int(e) for e in data.get("done_eps", []) if re.fullmatch(r"[1-9][0-9]{0,5}", str(e))}):
        if allowed_eps is not None and ep not in allowed_eps:
            continue
        mp4 = out_dir / f"ep{ep:02d}_final.mp4"
        chk = verify_mp4_integrity(mp4, min_duration_sec=min_duration_sec)
        if not chk["ok"]:
            rejected_eps[ep] = str(chk.get("reason") or "MP4 không hợp lệ")
            continue
        expected_sha = str(ep_hashes.get(str(ep)) or ep_hashes.get(ep) or "").strip().lower()
        if expected_sha:
            try:
                actual_sha = file_sha256(mp4).lower()
            except Exception as exc:
                rejected_eps[ep] = f"Không tính được SHA-256 MP4: {str(exc)[:80]}"
                continue
            if actual_sha != expected_sha:
                rejected_eps[ep] = "SHA-256 MP4 không khớp mốc lưu (nghi hỏng/bị sửa)"
                continue
        w, h = int(chk.get("width") or 0), int(chk.get("height") or 0)
        episode_resolutions[ep] = f"{w}x{h}"
        if (w, h) in MIGRATABLE_LEGACY_RESOLUTIONS:
            legacy_2k_eps.append(ep)
        verified_eps.append(ep)

    draft_eps: list[int] = []
    work_root = ckpt_dir / "work"
    if work_root.is_dir():
        for ep_d in sorted(work_root.glob("ep*")):
            if not ep_d.is_dir() or not re.fullmatch(r"ep[0-9]+", ep_d.name):
                continue
            ep_n = int(ep_d.name[2:])
            if allowed_eps is not None and ep_n not in allowed_eps:
                continue
            if any((ep_d / fn).is_file() for fn in _DRAFT_SYNC_FILES):
                draft_eps.append(ep_n)
    has_drafts = len(draft_eps) > 0
    ckpt_kind = "episodes" if verified_eps else ("draft_only" if has_drafts else "none")
    return {
        "valid": len(verified_eps) > 0,
        "has_drafts": has_drafts,
        "checkpoint_kind": ckpt_kind,
        "done_eps": verified_eps,
        "legacy_2k_eps": sorted(legacy_2k_eps),
        "needs_1080p_migration": len(legacy_2k_eps) > 0,
        "episode_resolutions": episode_resolutions,
        "draft_eps": sorted(draft_eps),
        "rejected_eps": rejected_eps,
        "manifest": data,
        "reason": "" if verified_eps else (
            f"Các tập trong mốc lưu không vượt qua kiểm tra toàn vẹn: {rejected_eps}" if rejected_eps else "Chưa có tập hoàn tất hợp lệ"
        ),
    }


def migrate_checkpoint_2k_to_1080p(
    ckpt_dir: Path,
    *,
    episodes: list[int],
    proj_dir: Path | None = None,
    progress_cb: Any = None,
) -> dict[str, Any]:
    """Safely convert valid legacy 2560x1440 checkpoint MP4s once to canonical 1920x1080.

    Preserves all drafts/scripts/TTS/voice files in work/, updates episode_hashes + render_profile
    atomically in checkpoint_manifest.json, and mirrors migrated 1080p MP4s into proj_dir if given.
    """
    ckpt_dir = Path(ckpt_dir)
    out_dir = ckpt_dir / "out"
    mf_path = ckpt_dir / "checkpoint_manifest.json"
    migrated: list[int] = []
    failed: dict[int, str] = {}
    new_hashes: dict[str, str] = {}

    for idx, ep in enumerate(sorted(set(int(e) for e in episodes)), 1):
        mp4 = out_dir / f"ep{ep:02d}_final.mp4"
        if not mp4.is_file():
            failed[ep] = "Không tìm thấy tệp tập cần chuyển 1080p"
            continue
        if callable(progress_cb):
            try:
                progress_cb(ep, idx, len(episodes))
            except Exception:
                pass
        res = transcode_to_canonical_1080p(mp4, mp4)
        if not res.get("ok"):
            failed[ep] = str(res.get("reason") or "Chuyển 1080p thất bại")
            continue
        try:
            new_hashes[str(ep)] = file_sha256(mp4)
        except Exception as exc:
            failed[ep] = f"Không tính được SHA-256 sau chuyển đổi: {exc}"
            continue
        if proj_dir is not None:
            _copy_if_newer(mp4, Path(proj_dir) / "out" / mp4.name)
        migrated.append(ep)

    if migrated and mf_path.is_file():
        try:
            mf = json.loads(mf_path.read_text(encoding="utf-8"))
            if isinstance(mf, dict):
                hashes = mf.get("episode_hashes") if isinstance(mf.get("episode_hashes"), dict) else {}
                hashes.update(new_hashes)
                mf["episode_hashes"] = hashes
                mf["render_profile"] = RENDER_PROFILE_ID
                mf["resolution"] = f"{VIDEO_WIDTH}x{VIDEO_HEIGHT}"
                mf["migrated_2k_to_1080p_eps"] = sorted(set(mf.get("migrated_2k_to_1080p_eps") or []).union(migrated))
                mf["saved_at"] = _vn_now_str()
                tmp = mf_path.with_suffix(".json.tmp")
                tmp.write_text(json.dumps(mf, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
                tmp.replace(mf_path)
                if proj_dir is not None:
                    _copy_if_newer(mf_path, Path(proj_dir) / "checkpoint_manifest.json")
        except Exception:
            pass

    return {
        "ok": len(failed) == 0,
        "migrated_eps": sorted(migrated),
        "failed_eps": failed,
        "render_profile": RENDER_PROFILE_ID,
    }


def migrate_legacy_checkpoint(
    legacy_work_dir: Path,
    ckpt_dir: Path,
    *,
    anime_name: str,
    series_key: str,
    anilist_id: int | None,
    source_mode: str,
    urls_sha: str,
    edit_version: int,
    selected_eps: list[int],
    min_duration_sec: float = 5.0,
    keep_verified: list[int] | None = None,
) -> dict[str, Any]:
    """Safely convert pre-manifest legacy cache (e.g. #50770427438 / #50791408932) without deleting it.

    Refuses migration if:
      - source_mode == 'links' (cannot safely prove legacy cache came from the exact same manual links)
      - storyboard metadata title/series_key conflicts with the requested series
      - scene_edit_version mismatches edit_version
      - MP4 fails real ffprobe + tail-decode verification
    """
    if source_mode != "search":
        return {"migrated": False, "done_eps": [], "reason": "Không tự chuyển đổi cache cũ cho chế độ link tay."}

    legacy_out = Path(legacy_work_dir) / "out"
    legacy_work = Path(legacy_work_dir) / "work"
    if not legacy_out.is_dir():
        return {"migrated": False, "done_eps": [], "reason": "Không có thư mục out/ cũ để chuyển đổi."}

    sel_set = set(int(e) for e in selected_eps)
    existing = set(keep_verified or []).intersection(sel_set)
    valid_eps: list[int] = []
    skipped: dict[int, str] = {}
    for mp4 in sorted(legacy_out.glob("ep*_final.mp4")):
        m = re.match(r"ep(\d+)_final\.mp4$", mp4.name, re.I)
        if not m:
            continue
        ep = int(m.group(1))
        if ep in existing or (sel_set and ep not in sel_set):
            continue

        # Verify provenance via storyboard_timed.json / storyboard.json so we NEVER cross-contaminate series!
        sb_meta = None
        for cand_name in ("storyboard_timed.json", "storyboard.json"):
            p_sb = legacy_work / f"ep{ep:02d}" / cand_name
            if p_sb.is_file():
                try:
                    sb_meta = json.loads(p_sb.read_text(encoding="utf-8"))
                    break
                except Exception:
                    pass
        if not isinstance(sb_meta, dict):
            skipped[ep] = "Thiếu storyboard.json đối chiếu nguồn/phim"
            continue

        sb_title = str(sb_meta.get("title") or "").strip()
        if not sb_title or str(sb_meta.get("episode", ep)) != str(ep):
            skipped[ep] = "Không xác minh được tên phim hoặc số tập"
            continue
        sb_key = canonical_series_key(sb_title)
        cur_name_key = canonical_series_key(anime_name)
        if sb_key != cur_name_key and sb_key != series_key:
            skipped[ep] = f"Sai bộ phim ({sb_title} != {anime_name})"
            continue

        sb_ev = sb_meta.get("scene_edit_version")
        if sb_ev and str(sb_ev) != str(edit_version):
            skipped[ep] = f"Khác phiên bản dựng cảnh (v{sb_ev} != v{edit_version})"
            continue

        chk = verify_mp4_integrity(mp4, min_duration_sec=min_duration_sec)
        if not chk["ok"]:
            skipped[ep] = chk["reason"]
            continue

        # Copy verified episode into ckpt_dir (read-only on legacy_work_dir!)
        _copy_if_newer(mp4, ckpt_dir / "out" / mp4.name)
        ep_w = legacy_work / f"ep{ep:02d}"
        if ep_w.is_dir():
            for fn in _WORK_SYNC_FILES:
                fp = ep_w / fn
                if fp.is_file():
                    _copy_if_newer(fp, ckpt_dir / "work" / f"ep{ep:02d}" / fn)
        valid_eps.append(ep)

    if not valid_eps:
        return {"migrated": False, "done_eps": [], "skipped": skipped, "reason": "Không có tập nào từ cache cũ đạt đủ điều kiện xác minh."}

    combined = sorted(existing.union(valid_eps))
    ep_hashes: dict[str, str] = {}
    for ep in combined:
        cand_mp4 = ckpt_dir / "out" / f"ep{ep:02d}_final.mp4"
        if cand_mp4.is_file():
            try:
                ep_hashes[str(ep)] = file_sha256(cand_mp4)
            except Exception:
                pass
    manifest = {
        "anime": anime_name,
        "anilist_id": anilist_id,
        "series_key": series_key,
        "source_mode": source_mode,
        "urls_sha": urls_sha,
        "edit_version": int(edit_version),
        "selected_eps": list(selected_eps),
        "done_eps": combined,
        "episode_hashes": ep_hashes,
        "missing_eps": [],
        "remaining_eps": [e for e in selected_eps if e not in set(combined)],
        "migrated_from_legacy": True,
        "saved_at": _vn_now_str(),
    }
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    (ckpt_dir / "checkpoint_manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8",
    )
    return {"migrated": True, "done_eps": sorted(valid_eps), "skipped": skipped}


def inspect_run_outputs(
    work_dir: Path,
    ckpt_dir: Path,
    stage_dir: Path,
    *,
    default_cache_key: str = "",
    draft_dir: Path | None = None,
    default_draft_cache_key: str = "",
    min_duration_sec: float = 2.0,
) -> dict[str, Any]:
    """Shell-safe inspection of paused state, completed-ep checkpoint, isolated draft cache, preview MP4, and rescue MP4.

    CRITICAL: `has_checkpoint` (`has_ep_checkpoint`) is True ONLY when >=1 real ffprobe-verified episode MP4
    exists in ckpt_dir/out/ so a 0-episode failure can NEVER pollute the completed-episode cache namespace!
    """
    work_dir, ckpt_dir, stage_dir = Path(work_dir), Path(ckpt_dir), Path(stage_dir)
    draft_path = Path(draft_dir) if draft_dir else None
    has_paused = (
        (work_dir / ".checkpoint_paused").is_file()
        or (ckpt_dir / ".checkpoint_paused").is_file()
        or bool(draft_path and (draft_path / ".checkpoint_paused").is_file())
    )

    # Check resolved cache keys (important for auto_pick where anime was empty at workflow prep!)
    resolved_cache_key = default_cache_key
    resolved_draft_cache_key = default_draft_cache_key
    resolved_file = work_dir / ".resolved_ckpt.json"
    if resolved_file.is_file():
        try:
            rd = json.loads(resolved_file.read_text(encoding="utf-8"))
            if rd.get("cache_key"):
                resolved_cache_key = str(rd["cache_key"])
            if rd.get("draft_cache_key"):
                resolved_draft_cache_key = str(rd["draft_cache_key"])
        except Exception:
            pass

    # Strictly count verified completed episode MP4s inside ckpt_dir!
    verified_done_eps: list[int] = []
    mf_path = ckpt_dir / "checkpoint_manifest.json"
    if mf_path.is_file():
        try:
            mf_data = json.loads(mf_path.read_text(encoding="utf-8"))
            ep_hashes = mf_data.get("episode_hashes") if isinstance(mf_data.get("episode_hashes"), dict) else {}
            claimed = sorted({int(e) for e in (mf_data.get("done_eps") or []) if re.fullmatch(r"[1-9][0-9]{0,5}", str(e))})
            for ep in claimed:
                mp4 = ckpt_dir / "out" / f"ep{ep:02d}_final.mp4"
                if not mp4.is_file():
                    continue
                chk = verify_mp4_integrity(mp4, min_duration_sec=min_duration_sec)
                if not chk["ok"]:
                    continue
                exp_sha = str(ep_hashes.get(str(ep)) or "").strip().lower()
                if exp_sha and file_sha256(mp4).lower() != exp_sha:
                    continue
                verified_done_eps.append(ep)
        except Exception:
            verified_done_eps = []

    has_ep_checkpoint = bool(len(verified_done_eps) >= 1 and resolved_cache_key)

    # Check isolated draft cache directory (0-episode partial scripts / ASR / segment analysis)
    has_draft_files = False
    if draft_path is not None and draft_path.is_dir():
        if (draft_path / "draft_manifest.json").is_file():
            w_sub = draft_path / "work"
            has_draft_files = w_sub.is_dir() and any(
                (ep_d / fn).is_file()
                for ep_d in w_sub.glob("ep*") if ep_d.is_dir()
                for fn in _DRAFT_SYNC_FILES
            )
    has_draft_checkpoint = bool(has_draft_files and resolved_draft_cache_key)
    ckpt_kind = "episodes" if has_ep_checkpoint else ("draft_only" if has_draft_checkpoint else "none")

    # Preview verification: read real video filename from preview_result.json (NOT hardcoded video.mp4!)
    has_preview = False
    preview_video = ""
    prev_json = stage_dir / "preview_result.json"
    if prev_json.is_file() and not has_paused:
        try:
            pdata = json.loads(prev_json.read_text(encoding="utf-8"))
            vname = str(pdata.get("video") or "").strip()
            candidates = [stage_dir / vname] if vname else []
            candidates.append(stage_dir / "video.mp4")
            candidates.extend(sorted(stage_dir.glob("*_all_in_one.mp4")))
            for cand in candidates:
                if cand.is_file():
                    chk = verify_mp4_integrity(cand, min_duration_sec=min_duration_sec)
                    if chk["ok"]:
                        has_preview = True
                        preview_video = cand.name
                        break
        except Exception:
            pass

    # Rescue verification: require rescue_meta.json AND a valid MP4 inside stage_dir
    has_rescue = False
    rescue_video = ""
    rescue_json = stage_dir / "rescue_meta.json"
    if rescue_json.is_file():
        try:
            rdata = json.loads(rescue_json.read_text(encoding="utf-8"))
            rvname = str(rdata.get("video") or "video.mp4").strip()
            for cand in [stage_dir / rvname, stage_dir / "video.mp4", *sorted(stage_dir.glob("*.mp4"))]:
                if cand.is_file():
                    chk = verify_mp4_integrity(cand, min_duration_sec=min_duration_sec)
                    if chk["ok"]:
                        has_rescue = True
                        rescue_video = cand.name
                        break
        except Exception:
            pass

    return {
        "has_paused": has_paused,
        "has_checkpoint": has_ep_checkpoint,
        "has_ep_checkpoint": has_ep_checkpoint,
        "done_eps_count": len(verified_done_eps),
        "has_draft_checkpoint": has_draft_checkpoint,
        "draft_cache_key": resolved_draft_cache_key,
        "checkpoint_kind": ckpt_kind,
        "has_preview": has_preview,
        "preview_video": preview_video,
        "has_rescue": has_rescue,
        "rescue_video": rescue_video,
        "cache_key": resolved_cache_key,
    }


def record_run_outcome(
    *,
    run_id: str,
    run_attempt: str = "1",
    server_id: str = "s2",
    anime: str = "",
    publish_mode: str = "private",
    outcome: str = "error",
    summary: str = "",
    done_eps: list[int] | None = None,
    total_eps: int = 0,
    artifact_verified: bool | None = None,
    checkpoint_verified: bool | None = None,
    repo: str = "",
    token: str = "",
    store: Any = None,
) -> dict[str, Any]:
    """Durably persist true business outcome per (run_id, run_attempt) in `run_outcomes.json` on `s2-status`.

    Prevents UI history badges from mislabeling paused (`waiting_llm` / `checkpoint_paused`) or
    `skipped_cron` GitHub Actions runs as 'Hoàn thành' merely because workflow exit code was 0.
    """
    rid = str(run_id or "").strip()
    if not rid:
        return {"recorded": False, "reason": "missing_run_id"}
    att = str(run_attempt or "1").strip() or "1"
    entry_key = f"{rid}:{att}"
    now_vn = _vn_now_str()
    entry: dict[str, Any] = {
        "run_id": rid,
        "run_attempt": att,
        "server_id": str(server_id or "s2"),
        "anime": str(anime or ""),
        "publish_mode": str(publish_mode or "private"),
        "outcome": str(outcome or "error"),
        "summary": str(summary or "")[:360],
        "done_eps": sorted({int(e) for e in (done_eps or []) if int(e) >= 1}),
        "total_eps": int(total_eps or 0),
        "updated_at_vn": now_vn,
        "updated_ts": round(datetime.now(TZ_VN).timestamp(), 1),
    }
    if artifact_verified is not None:
        entry["artifact_verified"] = bool(artifact_verified)
    if checkpoint_verified is not None:
        entry["checkpoint_verified"] = bool(checkpoint_verified)

    if store is None:
        eff_repo = str(repo or os.environ.get("GITHUB_REPOSITORY", "")).strip()
        eff_token = str(token or os.environ.get("GITHUB_TOKEN", "")).strip()
        if not eff_repo or not eff_token:
            return {"recorded": False, "reason": "offline_no_token", "entry": entry}
        from job_coordinator import GitHubCASStore
        store = GitHubCASStore(eff_repo, eff_token, branch="s2-status", rel_path="run_outcomes.json")

    from job_coordinator import CASConflictError
    for attempt_i in range(4):
        try:
            doc, sha = store.read()
            if not isinstance(doc, dict):
                doc = {}
            if getattr(store, "rel_path", "run_outcomes.json") != "run_outcomes.json" or (
                "runs" not in doc and ("percent" in doc or "publish_mode" in doc)
            ):
                return {"recorded": False, "reason": "non_outcomes_store", "entry": entry}
            runs_map = doc.get("runs") if isinstance(doc.get("runs"), dict) else {}
            prev = runs_map.get(entry_key) if isinstance(runs_map.get(entry_key), dict) else {}
            merged = {**prev, **{k: v for k, v in entry.items() if v != "" or k not in prev}}
            # Preserve non-empty summary/anime and update explicit flags
            if entry.get("summary"):
                merged["summary"] = entry["summary"]
            if entry.get("anime"):
                merged["anime"] = entry["anime"]
            merged["outcome"] = entry["outcome"]
            merged["updated_at_vn"] = now_vn
            merged["updated_ts"] = entry["updated_ts"]
            if artifact_verified is not None:
                merged["artifact_verified"] = bool(artifact_verified)
            if checkpoint_verified is not None:
                merged["checkpoint_verified"] = bool(checkpoint_verified)
            runs_map[entry_key] = merged
            # Cap to latest 80 outcomes to keep status branch lean
            if len(runs_map) > 80:
                ordered = sorted(runs_map.items(), key=lambda kv: float((kv[1] or {}).get("updated_ts") or 0.0), reverse=True)
                runs_map = dict(ordered[:80])
            new_doc = {"version": 1, "updated_at": now_vn, "runs": runs_map}
            store.cas_write(new_doc, sha, message=f"outcome {entry_key} -> {entry['outcome']}")
            return {"recorded": True, "key": entry_key, "entry": merged}
        except CASConflictError:
            if attempt_i == 3:
                return {"recorded": False, "reason": "cas_conflict", "entry": entry}
        except Exception as exc:
            return {"recorded": False, "reason": str(exc)[:160], "entry": entry}
    return {"recorded": False, "reason": "unknown", "entry": entry}


def main() -> None:
    ap = argparse.ArgumentParser(description="Akame Studio Checkpoint & Artifact CLI")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_ins = sub.add_parser("inspect-artifacts")
    p_ins.add_argument("--workdir", required=True)
    p_ins.add_argument("--ckpt-dir", required=True)
    p_ins.add_argument("--draft-dir", default="")
    p_ins.add_argument("--stage-dir", required=True)
    p_ins.add_argument("--default-cache-key", default="")
    p_ins.add_argument("--default-draft-cache-key", default="")
    p_ins.add_argument("--min-duration", type=float, default=2.0)
    p_ins.add_argument("--github-output", default="")

    p_ver = sub.add_parser("verify-mp4")
    p_ver.add_argument("path")
    p_ver.add_argument("--min-duration", type=float, default=2.0)

    p_out = sub.add_parser("record-outcome")
    p_out.add_argument("--run-id", default=os.environ.get("GITHUB_RUN_ID", ""))
    p_out.add_argument("--run-attempt", default=os.environ.get("GITHUB_RUN_ATTEMPT", "1"))
    p_out.add_argument("--server-id", default="s2")
    p_out.add_argument("--anime", default="")
    p_out.add_argument("--publish-mode", default="private")
    p_out.add_argument("--outcome", required=True)
    p_out.add_argument("--summary", default="")
    p_out.add_argument("--total-eps", type=int, default=0)

    args = ap.parse_args()
    if args.cmd == "inspect-artifacts":
        res = inspect_run_outputs(
            Path(args.workdir),
            Path(args.ckpt_dir),
            Path(args.stage_dir),
            default_cache_key=args.default_cache_key,
            draft_dir=Path(args.draft_dir) if args.draft_dir else None,
            default_draft_cache_key=args.default_draft_cache_key,
            min_duration_sec=args.min_duration,
        )
        print("[ARTIFACTS_CHECK]", json.dumps(res, ensure_ascii=False), flush=True)
        gh_out = args.github_output or os.environ.get("GITHUB_OUTPUT", "")
        if gh_out:
            with open(gh_out, "a", encoding="utf-8") as fh:
                fh.write(f"has_paused={'true' if res['has_paused'] else 'false'}\n")
                fh.write(f"has_checkpoint={'true' if res['has_checkpoint'] else 'false'}\n")
                fh.write(f"has_ep_checkpoint={'true' if res['has_ep_checkpoint'] else 'false'}\n")
                fh.write(f"done_eps_count={res['done_eps_count']}\n")
                fh.write(f"has_draft_checkpoint={'true' if res['has_draft_checkpoint'] else 'false'}\n")
                fh.write(f"draft_cache_key={res['draft_cache_key']}\n")
                fh.write(f"checkpoint_kind={res['checkpoint_kind']}\n")
                fh.write(f"has_preview={'true' if res['has_preview'] else 'false'}\n")
                fh.write(f"preview_video={res['preview_video']}\n")
                fh.write(f"has_rescue={'true' if res['has_rescue'] else 'false'}\n")
                fh.write(f"rescue_video={res['rescue_video']}\n")
                fh.write(f"cache_key={res['cache_key']}\n")
    elif args.cmd == "verify-mp4":
        res = verify_mp4_integrity(Path(args.path), min_duration_sec=args.min_duration)
        print(json.dumps(res, ensure_ascii=False))
        raise SystemExit(0 if res["ok"] else 1)
    elif args.cmd == "record-outcome":
        res = record_run_outcome(
            run_id=args.run_id,
            run_attempt=args.run_attempt,
            server_id=args.server_id,
            anime=args.anime,
            publish_mode=args.publish_mode,
            outcome=args.outcome,
            summary=args.summary,
            total_eps=args.total_eps,
        )
        print("[RUN_OUTCOME]", json.dumps(res, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()

