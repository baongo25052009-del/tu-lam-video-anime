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


def stable_checkpoint_id(
    anime: str,
    ep_start: int | str = 1,
    ep_end: int | str = 0,
    *,
    source_mode: str = "search",
    urls_sha: str = "",
    edit_version: int = 7,
    anilist_id: int | None = None,
    series_key: str = "",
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
    raw = f"v2|{base_key}|{sm}|{urls_sha if sm == 'links' else ''}|ev{int(edit_version)}"
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:16]


def build_cache_keys(
    *,
    server_slot: int,
    anime: str,
    ep_start: int | str,
    ep_end: int | str,
    source_mode: str = "search",
    urls_sha: str = "",
    edit_version: int = 7,
    anilist_id: int | None = None,
    series_key: str = "",
    run_id: str = "0",
) -> dict[str, str]:
    """Return both v2 unified cache keys (range + series prefix) and legacy read-only fallback prefixes."""
    ep_s = str(int(ep_start or 1))
    ep_e = str(int(ep_end or 0))
    sid = stable_checkpoint_id(
        anime, ep_s, ep_e,
        source_mode=source_mode, urls_sha=urls_sha,
        edit_version=edit_version, anilist_id=anilist_id, series_key=series_key,
    )
    prefix = f"akame-ckpt-v2-c{server_slot}-{sid}-" if sid else ""
    range_prefix = f"{prefix}e{ep_s}-{ep_e}-" if prefix else ""
    full_key = f"{range_prefix}{run_id}" if range_prefix else ""
    an_low = (anime or "").strip().lower()
    legacy_slug = hashlib.md5(f"{an_low}|{ep_s}|{ep_e}".encode("utf-8")).hexdigest()[:12]
    legacy_slug_all = hashlib.md5(f"{an_low}|{ep_s}|0".encode("utf-8")).hexdigest()[:12]
    legacy_prefix = f"akame-c{server_slot}-{legacy_slug}-" if an_low else ""
    legacy_prefix_all = f"akame-c{server_slot}-{legacy_slug_all}-" if an_low else ""
    return {
        "stable_id": sid,
        "cache_prefix": prefix,
        "cache_range_prefix": range_prefix,
        "cache_key": full_key,
        "legacy_cache_prefix": legacy_prefix,
        "legacy_cache_prefix_all": legacy_prefix_all,
    }


def stable_upload_marker(
    series_key: str,
    done_eps: list[int],
    *,
    source_mode: str = "search",
    urls_sha: str = "",
    edit_version: int = 7,
) -> str:
    """Durable build ID identical across retries and server switches (NEVER includes owner_run_id)."""
    eps_norm = ",".join(str(int(e)) for e in sorted({int(e) for e in done_eps if int(e) >= 1}))
    sm = (source_mode or "search").strip().lower()
    raw = f"upv1|{series_key}|{eps_norm}|{sm}|{urls_sha if sm == 'links' else ''}|ev{int(edit_version)}"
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
    if dst.exists() and dst.stat().st_size == src.stat().st_size and int(dst.stat().st_mtime) == int(src.stat().st_mtime):
        return
    tmp = dst.with_suffix(dst.suffix + ".tmp")
    shutil.copy2(src, tmp)
    tmp.replace(dst)


def sync_episode_to_ckpt(proj: Path, ckpt_dir: Path, ep_num: int) -> None:
    """Mirror verified episode MP4 + storyboard/subs artifacts into the unified checkpoint directory."""
    src_mp4 = proj / "out" / f"ep{ep_num:02d}_final.mp4"
    if src_mp4.is_file():
        _copy_if_newer(src_mp4, ckpt_dir / "out" / src_mp4.name)
    ep_work = proj / "work" / f"ep{ep_num:02d}"
    if ep_work.is_dir():
        for fname in (
            "storyboard.json",
            "storyboard_timed.json",
            "storyboard_draft.json",
            "storyboard_context.json",
            "subs.json",
            "audio_audit.json",
            "frame_alignment.json",
            "qa_report.json",
        ):
            fp = ep_work / fname
            if fp.is_file():
                _copy_if_newer(fp, ckpt_dir / "work" / f"ep{ep_num:02d}" / fname)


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
) -> dict[str, Any]:
    """Strictly verify checkpoint_manifest.json + ffprobe integrity of every claimed epNN_final.mp4."""
    ckpt_dir = Path(ckpt_dir)
    mf = ckpt_dir / "checkpoint_manifest.json"
    if not mf.is_file():
        return {"valid": False, "done_eps": [], "rejected_eps": {}, "reason": "Chưa có checkpoint_manifest.json"}
    try:
        data = json.loads(mf.read_text(encoding="utf-8"))
    except Exception:
        return {"valid": False, "done_eps": [], "rejected_eps": {}, "reason": "checkpoint_manifest.json bị hỏng"}

    if not isinstance(data, dict) or not isinstance(data.get("done_eps", []), list):
        return {"valid": False, "done_eps": [], "rejected_eps": {}, "reason": "Mốc lưu sai định dạng"}
    mf_skey = str(data.get("series_key") or "")
    skey_match = (mf_skey == str(series_key))
    if not skey_match:
        # Allow fallback match by normalized series+season name ONLY if one side lacked an anilist: ID
        both_anilist = mf_skey.startswith("anilist:") and str(series_key).startswith("anilist:")
        if not both_anilist and anime_name and data.get("anime"):
            skey_match = canonical_series_key(str(data.get("anime") or "")) == canonical_series_key(anime_name)
    if not skey_match:
        return {"valid": False, "done_eps": [], "rejected_eps": {}, "reason": "Checkpoint thuộc bộ phim/mùa khác"}
    if str(data.get("source_mode") or "") != str(source_mode):
        return {"valid": False, "done_eps": [], "rejected_eps": {}, "reason": "Checkpoint khác chế độ nguồn (link tay vs tìm tên)"}
    if source_mode == "links" and urls_sha and str(data.get("urls_sha") or "") != urls_sha:
        return {"valid": False, "done_eps": [], "rejected_eps": {}, "reason": "Danh sách link tay khác với checkpoint"}
    if str(data.get("edit_version") or 0) != str(edit_version):
        return {"valid": False, "done_eps": [], "rejected_eps": {}, "reason": "Phiên bản dựng cảnh đã thay đổi"}

    allowed_eps = set(selected_eps) if selected_eps else None
    verified_eps: list[int] = []
    rejected_eps: dict[int, str] = {}
    out_dir = ckpt_dir / "out"
    for ep in sorted({int(e) for e in data.get("done_eps", []) if re.fullmatch(r"[1-9][0-9]{0,5}", str(e))}):
        if allowed_eps is not None and ep not in allowed_eps:
            continue
        mp4 = out_dir / f"ep{ep:02d}_final.mp4"
        chk = verify_mp4_integrity(mp4, min_duration_sec=min_duration_sec)
        if chk["ok"]:
            verified_eps.append(ep)
        else:
            rejected_eps[ep] = str(chk.get("reason") or "MP4 không hợp lệ")

    has_drafts = any((ckpt_dir / "work").glob("ep*/storyboard*.json")) if (ckpt_dir / "work").is_dir() else False
    return {
        "valid": len(verified_eps) > 0,
        "has_drafts": has_drafts,
        "done_eps": verified_eps,
        "rejected_eps": rejected_eps,
        "manifest": data,
        "reason": "" if verified_eps else (
            f"Các tập trong mốc lưu không vượt qua kiểm tra ffprobe: {rejected_eps}" if rejected_eps else "Chưa có tập hoàn tất hợp lệ"
        ),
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
            for fn in ("storyboard.json", "storyboard_timed.json", "subs.json", "audio_audit.json", "frame_alignment.json"):
                fp = ep_w / fn
                if fp.is_file():
                    _copy_if_newer(fp, ckpt_dir / "work" / f"ep{ep:02d}" / fn)
        valid_eps.append(ep)

    if not valid_eps:
        return {"migrated": False, "done_eps": [], "skipped": skipped, "reason": "Không có tập nào từ cache cũ đạt đủ điều kiện xác minh."}

    combined = existing.union(valid_eps)
    manifest = {
        "anime": anime_name,
        "anilist_id": anilist_id,
        "series_key": series_key,
        "source_mode": source_mode,
        "urls_sha": urls_sha,
        "edit_version": int(edit_version),
        "selected_eps": list(selected_eps),
        "done_eps": sorted(combined),
        "missing_eps": [],
        "remaining_eps": [e for e in selected_eps if e not in combined],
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
    min_duration_sec: float = 2.0,
) -> dict[str, Any]:
    """Shell-safe inspection of paused state, checkpoint files, preview MP4, and rescue MP4.

    Replaces broken `hashFiles('/tmp/...')` expressions in GitHub Actions!
    """
    work_dir, ckpt_dir, stage_dir = Path(work_dir), Path(ckpt_dir), Path(stage_dir)
    has_paused = (work_dir / ".checkpoint_paused").is_file() or (ckpt_dir / ".checkpoint_paused").is_file()

    # Check resolved cache key (important for auto_pick where anime was empty at workflow prep!)
    resolved_cache_key = default_cache_key
    resolved_file = work_dir / ".resolved_ckpt.json"
    if resolved_file.is_file():
        try:
            rd = json.loads(resolved_file.read_text(encoding="utf-8"))
            if rd.get("cache_key"):
                resolved_cache_key = str(rd["cache_key"])
        except Exception:
            pass

    has_ckpt_manifest = (ckpt_dir / "checkpoint_manifest.json").is_file()
    has_ckpt_files = has_ckpt_manifest or any((ckpt_dir / "work").glob("ep*/storyboard*.json")) if (ckpt_dir / "work").is_dir() else has_ckpt_manifest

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
        "has_checkpoint": bool(has_ckpt_files and resolved_cache_key),
        "has_preview": has_preview,
        "preview_video": preview_video,
        "has_rescue": has_rescue,
        "rescue_video": rescue_video,
        "cache_key": resolved_cache_key,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Akame Studio Checkpoint & Artifact CLI")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_ins = sub.add_parser("inspect-artifacts")
    p_ins.add_argument("--workdir", required=True)
    p_ins.add_argument("--ckpt-dir", required=True)
    p_ins.add_argument("--stage-dir", required=True)
    p_ins.add_argument("--default-cache-key", default="")
    p_ins.add_argument("--min-duration", type=float, default=2.0)
    p_ins.add_argument("--github-output", default="")

    p_ver = sub.add_parser("verify-mp4")
    p_ver.add_argument("path")
    p_ver.add_argument("--min-duration", type=float, default=2.0)

    args = ap.parse_args()
    if args.cmd == "inspect-artifacts":
        res = inspect_run_outputs(
            Path(args.workdir), Path(args.ckpt_dir), Path(args.stage_dir),
            default_cache_key=args.default_cache_key, min_duration_sec=args.min_duration,
        )
        print("[ARTIFACTS_CHECK]", json.dumps(res, ensure_ascii=False), flush=True)
        gh_out = args.github_output or os.environ.get("GITHUB_OUTPUT", "")
        if gh_out:
            with open(gh_out, "a", encoding="utf-8") as fh:
                fh.write(f"has_paused={'true' if res['has_paused'] else 'false'}\n")
                fh.write(f"has_checkpoint={'true' if res['has_checkpoint'] else 'false'}\n")
                fh.write(f"has_preview={'true' if res['has_preview'] else 'false'}\n")
                fh.write(f"preview_video={res['preview_video']}\n")
                fh.write(f"has_rescue={'true' if res['has_rescue'] else 'false'}\n")
                fh.write(f"rescue_video={res['rescue_video']}\n")
                fh.write(f"cache_key={res['cache_key']}\n")
    elif args.cmd == "verify-mp4":
        res = verify_mp4_integrity(Path(args.path), min_duration_sec=args.min_duration)
        print(json.dumps(res, ensure_ascii=False))
        raise SystemExit(0 if res["ok"] else 1)


if __name__ == "__main__":
    main()
