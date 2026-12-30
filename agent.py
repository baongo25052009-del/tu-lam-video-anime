#!/usr/bin/env python3
"""
Zero-Cost Autonomous Anime Agent (100% 0 VND forever).

Commands:
  python3 agent.py doctor                                 # Check tools, 0-VND LLM keys & voice engine
  python3 agent.py trending [--limit 10]                  # Find trending anime (AniList, 0 key)
  python3 agent.py search "Solo Leveling"                 # Search anime info (AniList, 0 key)
  python3 agent.py find "Solo Leveling" [--ep 1]          # Find clean 1080p downloads (Nyaa.si, 0 key)
  python3 agent.py download "Solo Leveling" --eps 1-8     # Auto-download 1080p episodes (or URL/Gofile/magnet)
  python3 agent.py run "Solo Leveling" --eps 1-8          # Full autonomous: find -> download -> recap -> QA -> All In One
"""
from __future__ import annotations

import argparse
import json
import re
import shutil
import sys
import threading
from pathlib import Path

from anime_finder import auto_download_episodes, download_web_url, find_nyaa, search_anime, trending_anime
from llm_router import ALLOWED_PRODUCTION_MODELS, FreeLLMRouter, LLMUnavailableError, PRODUCTION_MODEL
from pronunciation import (
    build_series_pronunciation_lexicon,
    load_series_lexicon,
    save_series_lexicon,
)
from recap_agent import (
    NH40_ROOT,
    STUDIO_ROOT,
    YT_UPLOADER,
    ai_vision_qa,
    assemble_all_in_one,
    audit_timeline_milestones,
    audit_transformative_video,
    build_qa_grids,
    build_story_state,
    build_youtube_metadata,
    cached_story,
    generate_episode_storyboard,
    load_phrase_reference_beats,
    render_episode,
    repair_lost_milestones,
    resynth_defective_phrases,
    review_narration,
    synth_voice,
    upload_youtube_clean,
    check_copyright_youtube,
)


class VisionRejected(ValueError):
    """A completed visual review returned a negative verdict."""


def _evaluate_episode_milestones(
    t_sb: dict,
    *,
    already_built: bool,
    ep_work: Path,
    ep_mp4: Path,
    actual_ep: int,
    watermark: str | None = None,
    reference_beats: list[dict] | None = None,
    render_fn=None,
    after_rerender=None,
    audit_fn=None,
    repair_fn=None,
) -> tuple[dict, bool]:
    """Run milestone/seam/visual-cue audit on the real episode timeline BEFORE ep_qa_passed is finalized."""
    _audit = audit_fn or audit_timeline_milestones
    _repair = repair_fn or repair_lost_milestones
    if not (isinstance(t_sb, dict) and t_sb.get("beats") and t_sb.get("scene_edit_version")):
        return {"passed": True, "issues": [], "shot_count": 0, "seam_gaps": [], "skipped": True}, False
    ms_audit = _audit(t_sb)
    did_rerender = False
    if not ms_audit.get("passed") and not already_built:
        fixed_ms = _repair(
            t_sb,
            reference_beats=reference_beats,
            work_dir=ep_work,
            ep_num=actual_ep,
        )
        needs_resynth = any(isinstance(b, dict) and b.get("_needs_resynth") for b in (t_sb.get("beats") or []))
        if fixed_ms and not needs_resynth:
            (ep_work / "storyboard_timed.json").write_text(
                json.dumps(t_sb, indent=2, ensure_ascii=False), encoding="utf-8",
            )
            if render_fn is not None:
                render_fn(actual_ep, ep_work, ep_mp4, watermark=watermark)
                did_rerender = True
                if after_rerender is not None:
                    after_rerender()
            ms_audit = _audit(t_sb)
    return ms_audit, did_rerender


def _collect_pending_reaction_checks(work: Path) -> tuple[Path | None, dict | None, list[dict]]:
    tsb_path = Path(work) / "storyboard_timed.json"
    if not tsb_path.is_file():
        return None, None, []
    try:
        t_sb = json.loads(tsb_path.read_text(encoding="utf-8"))
    except Exception:
        return tsb_path, None, []
    beats = t_sb.get("beats") if isinstance(t_sb, dict) else None
    if not isinstance(beats, list):
        return tsb_path, t_sb, []
    pending: list[dict] = []
    plan_by_pid: dict[str, list[dict]] = {}
    has_any = any(
        isinstance(c, dict) and c.get("reaction_shot") and c.get("reaction_needs_vision_verify") and c.get("reaction_verified") is not True
        for b in beats if isinstance(b, dict)
        for c in (b.get("clips") or [])
    )
    if not has_any:
        return tsb_path, t_sb, []
    try:
        from recap_agent import _build_shot_plan
        for sh in _build_shot_plan(t_sb):
            plan_by_pid.setdefault(str(sh.get("phrase_id") or ""), []).append(sh)
    except Exception:
        pass
    for idx, b in enumerate(beats):
        if not isinstance(b, dict):
            continue
        pid = str(b.get("phrase_id") or idx + 1)
        for c in (b.get("clips") or []):
            if not (isinstance(c, dict) and c.get("reaction_shot") and c.get("reaction_needs_vision_verify") and c.get("reaction_verified") is not True):
                continue
            rf = float(c.get("focus", (float(c["start"]) + float(c["end"])) * 0.5))
            sec_tl = float(b.get("audio_start") or 0.0)
            for sh in plan_by_pid.get(pid, ()):
                if sh.get("reaction_shot") or (float(sh["start"]) - 0.015 <= rf <= float(sh["src_end"]) + 0.015):
                    spd = max(0.2, float(sh.get("speed") or 1.0))
                    sec_tl = float(sh["timeline_start"]) + max(0.0, rf - float(sh["start"])) / spd
                    break
            mm, ss = divmod(max(0, int(round(sec_tl))), 60)
            pending.append({
                "pid": pid,
                "ts": f"{mm:02d}:{ss:02d}",
                "sec": round(sec_tl, 2),
                "text": str(b.get("text") or "")[:120],
            })
            break
    return tsb_path, t_sb, pending


def _checked_vision(router, video, work, grids_dir, episode, *, cached=False):
    """A skipped check never authorizes a completed episode. Bind results to the actual file."""
    import hashlib
    with video.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    tsb_path, t_sb, pending_rx = _collect_pending_reaction_checks(work)
    if cached and not pending_rx:
        try:
            prior = json.loads((work / "qa_report.json").read_text(encoding="utf-8"))["vision"]
            if (prior.get("video_sha256") == digest and prior.get("model") in ALLOWED_PRODUCTION_MODELS
                    and prior.get("status") == "passed" and prior.get("passed") is True
                    and prior.get("issues") == []):
                return prior
        except (OSError, ValueError, KeyError, TypeError, AttributeError):
            pass
    grids = build_qa_grids(video, grids_dir, episode)
    if not grids or not all(Path(path).is_file() for path in grids):
        raise ValueError("Không có ảnh kiểm tra video sau khi dựng.")
    temp_rx_imgs: list[Path] = []
    if pending_rx:
        import subprocess as _sp
        rx_dir = Path(grids_dir) / f"_rx_verify_ep{episode:02d}"
        rx_dir.mkdir(parents=True, exist_ok=True)
        for req in pending_rx[:4]:
            safe_pid = re.sub(r"[^0-9A-Za-z._-]", "_", str(req["pid"]))
            out_jpg = rx_dir / f"rx_{safe_pid}.jpg"
            try:
                _sp.run(
                    [
                        "ffmpeg", "-y", "-v", "error", "-threads", "1",
                        "-ss", f"{max(0.0, float(req['sec'])):.3f}", "-i", str(video),
                        "-frames:v", "1", "-vf", "scale=320:-2", "-q:v", "4", str(out_jpg),
                    ],
                    capture_output=True, timeout=12,
                )
                if out_jpg.is_file() and out_jpg.stat().st_size > 200:
                    req["frame_path"] = str(out_jpg)
                    temp_rx_imgs.append(out_jpg)
            except Exception:
                pass
        try:
            verdict = ai_vision_qa(router, grids, episode, pending_reaction_checks=pending_rx)
        finally:
            for _jp in temp_rx_imgs:
                _jp.unlink(missing_ok=True)
    else:
        verdict = ai_vision_qa(router, grids, episode)
    if (not isinstance(verdict, dict) or verdict.get("status") not in ("passed", "failed")
            or type(verdict.get("passed")) is not bool or not isinstance(verdict.get("issues"), list)):
        raise LLMUnavailableError("Chưa xác minh được hình ảnh. Chờ Gemini kiểm tra lại.",
                                  state="unverified", retry_after_sec=180)
    if verdict["status"] != "passed" or not verdict["passed"] or verdict["issues"]:
        reasons = []
        for item in verdict["issues"][:32]:
            row = item if isinstance(item, dict) else {}
            ts = str(row.get("ts", ""))
            ts = ts if re.fullmatch(r"[0-9]{2,3}:[0-5][0-9]", ts) else "?"
            reason = _redact_public(" ".join(str(row.get("reason") or "Thiếu mô tả").split()))[:140]
            reasons.append(f"{ts} {reason}")
            print(f"[VISION_REJECT ep{episode:02d}] {reasons[-1]}", flush=True)
        err = VisionRejected(f"Tập {episode} không đạt kiểm tra hình ảnh ({len(verdict['issues'])} lỗi). "
                             + " | ".join(reasons[:4]))
        err.issues = list(verdict["issues"])
        raise err
    if pending_rx and t_sb is not None and tsb_path is not None:
        rx_res = {
            str(r.get("pid") or "").strip(): r
            for r in (verdict.get("reaction_checks") or [])
            if isinstance(r, dict) and r.get("pid")
        }
        unverified_issues = []
        updated_any = False
        for req in pending_rx:
            pid = req["pid"]
            rec = rx_res.get(pid)
            if isinstance(rec, dict) and rec.get("ok") is True:
                for b in (t_sb.get("beats") or []):
                    if isinstance(b, dict) and str(b.get("phrase_id") or "") == pid:
                        for c in (b.get("clips") or []):
                            if isinstance(c, dict) and c.get("reaction_shot") and c.get("reaction_needs_vision_verify"):
                                c["reaction_verified"] = True
                                c["reaction_verified_sha"] = digest
                                c.pop("reaction_needs_vision_verify", None)
                                updated_any = True
                for anc in (t_sb.get("pre_pace_anchors") or []):
                    if isinstance(anc, dict) and str(anc.get("phrase_id") or "") == pid:
                        anc["reaction_verified"] = True
            else:
                note = str((rec or {}).get("note") or "Vision QA chưa xác nhận đúng khung phản ứng thay thế").strip()
                unverified_issues.append({"ts": req["ts"], "sec": req["sec"], "reason": note, "kind": "reaction_unverified"})
        if updated_any:
            tsb_path.write_text(json.dumps(t_sb, indent=2, ensure_ascii=False), encoding="utf-8")
        if unverified_issues:
            err = VisionRejected(
                f"Tập {episode} chưa xác nhận được khung phản ứng thay thế ({len(unverified_issues)} cụm). "
                + " | ".join(f"{x['ts']} {x['reason'][:100]}" for x in unverified_issues[:3])
            )
            err.issues = unverified_issues
            raise err
    prov_str = str(verdict.get("provider") or "").strip()
    actual_model = PRODUCTION_MODEL
    if prov_str.startswith("gemini:") and "#" in prov_str:
        cand_m = prov_str.split(":", 1)[1].split("#", 1)[0].strip()
        if cand_m in ALLOWED_PRODUCTION_MODELS:
            actual_model = cand_m
    return {**verdict, "video_sha256": digest, "model": actual_model}


def _clean_failed_episode_artifacts(ep_work: Path, ep_mp4: Path | None = None, *, reason: str = "all") -> list[str]:
    """Surgically clear ONLY poisoned intermediate artifacts of a single failed episode.

    Preserves source video, camera_cuts.json, clean storyboard.json, and NEVER touches finished episodes.
    """
    removed: list[str] = []
    kind = str(reason or "all").strip().lower()
    ep_d = Path(ep_work)
    targets_files: list[str] = ["qa_report.json"]
    targets_dirs: list[str] = []
    if kind in ("audio", "audio_qa"):
        targets_files.extend(["voice_master.wav", "storyboard_timed.json", "audio_audit.json"])
        targets_dirs.append("phrases")
    elif kind in ("scene", "scene_match", "visual", "visual_qa", "frame", "frame_extract"):
        targets_files.extend(["scene_progress.json", "storyboard_timed.json", "frame_alignment.json", "edit_audit.json"])
        targets_dirs.append("scene_evidence")
    else:
        targets_files.extend([
            "scene_progress.json", "storyboard_timed.json", "frame_alignment.json",
            "edit_audit.json", "audio_audit.json",
        ])
        targets_dirs.append("scene_evidence")
        # If qa_report.json specifically failed audio/ASR QA, also clear voice artifacts so TTS regenerates cleanly.
        qa_p = ep_d / "qa_report.json"
        if qa_p.is_file():
            try:
                qd = json.loads(qa_p.read_text(encoding="utf-8"))
                aud_st = str((qd or {}).get("audio_state") or "").lower()
                aud_ok = ((qd or {}).get("audio") or {}).get("passed")
                if aud_st in ("failed", "error", "issues") or aud_ok is False:
                    targets_files.append("voice_master.wav")
                    targets_dirs.append("phrases")
            except Exception:
                pass

    if ep_d.is_dir():
        for fn in targets_files:
            fp = ep_d / fn
            if fp.is_file():
                try:
                    fp.unlink()
                    removed.append(fn)
                except OSError:
                    pass
        if kind not in ("audio", "audio_qa"):
            for ef in sorted(ep_d.glob("edit_*.json")):
                try:
                    ef.unlink()
                    removed.append(ef.name)
                except OSError:
                    pass
        for dn in targets_dirs:
            dp = ep_d / dn
            if dp.is_dir():
                try:
                    shutil.rmtree(dp)
                    removed.append(f"{dn}/")
                except OSError:
                    pass
    if ep_mp4 is not None and Path(ep_mp4).is_file():
        try:
            Path(ep_mp4).unlink()
            removed.append(Path(ep_mp4).name)
        except OSError:
            pass
    return removed


def _reclaim_disk_space_if_needed(
    proj: Path,
    raw_dir: Path,
    raw_by_ep: dict[int, Path],
    done_eps: set[int],
    *,
    current_ep: int,
    min_free_gb: float = 5.5,
) -> dict[str, Any]:
    """Proactively reclaim disk space inside long multi-season runs before ENOSPC can crash FFmpeg/aria2c.

    ONLY evicts raw source MKVs and transient frame/evidence dirs belonging to ALREADY-COMPLETED episodes
    (never touches current_ep, upcoming episodes, final epXX_final.mp4, or storyboard/QA metadata).
    """
    proj_p = Path(proj)
    try:
        free_gb_before = shutil.disk_usage(proj_p if proj_p.exists() else Path("/tmp")).free / (1024 ** 3)
    except Exception:
        return {"freed_mb": 0.0, "removed": [], "free_gb_before": 0.0, "free_gb_after": 0.0}
    if free_gb_before >= min_free_gb:
        return {
            "freed_mb": 0.0,
            "removed": [],
            "free_gb_before": round(free_gb_before, 2),
            "free_gb_after": round(free_gb_before, 2),
        }
    removed: list[str] = []
    freed_bytes = 0
    work_root = proj_p / "work"
    # 1. Remove raw source video files of already-finished episodes (except current_ep)
    for ep in sorted(int(e) for e in done_eps if int(e) != int(current_ep)):
        rp = raw_by_ep.get(ep)
        if rp is not None and Path(rp).is_file():
            try:
                sz = Path(rp).stat().st_size
                Path(rp).unlink()
                freed_bytes += sz
                removed.append(f"raw:{Path(rp).name}")
            except OSError:
                pass
        # 2. Remove heavy transient image folders of already-finished episodes (keep JSON/QA/MP4 intact!)
        ep_d = work_root / f"ep{ep:02d}"
        for heavy_dir in ("scene_evidence", "frames", "sheets"):
            hd = ep_d / heavy_dir
            if hd.is_dir():
                try:
                    sz = sum(f.stat().st_size for f in hd.rglob("*") if f.is_file())
                    shutil.rmtree(hd, ignore_errors=True)
                    freed_bytes += sz
                    removed.append(f"work:ep{ep:02d}/{heavy_dir}/")
                except OSError:
                    pass
    # 3. Also evict any stale sibling /tmp/akame_* dirs
    try:
        from self_heal import clean_tmp_disk
        for act in clean_tmp_disk(keep_workdir=str(proj_p), min_free_gb=min_free_gb):
            removed.append(act)
    except Exception:
        pass
    try:
        free_gb_after = shutil.disk_usage(proj_p if proj_p.exists() else Path("/tmp")).free / (1024 ** 3)
    except Exception:
        free_gb_after = free_gb_before
    return {
        "freed_mb": round(freed_bytes / (1024 * 1024), 1),
        "removed": removed,
        "free_gb_before": round(free_gb_before, 2),
        "free_gb_after": round(free_gb_after, 2),
    }


def _classify_in_runner_repair_scope(
    exc: Exception | None = None,
    qa_full: dict[str, Any] | None = None,
    *,
    ms_ok: bool = True,
    nar_ok: bool = True,
) -> str | None:
    """Decide whether a single-episode failure is safely repairable in-runner (max 1 try) and return cleanup scope.

    Returns 'audio' | 'scene' | 'all' for transient TTS/frame/QA glitches, or None for quota/auth/lease/unknown bugs.
    """
    if exc is not None:
        non_retryable: tuple[type[BaseException], ...] = (KeyboardInterrupt, SystemExit)
        try:
            from llm_router import LLMUnavailableError as _LUE
            non_retryable = non_retryable + (_LUE,)
        except Exception:
            pass
        try:
            from job_coordinator import LeaseLostError as _LLE
            non_retryable = non_retryable + (_LLE,)
        except Exception:
            pass
        try:
            from recap_agent import UploadUncertainError as _UUE
            non_retryable = non_retryable + (_UUE,)
        except Exception:
            pass
        if isinstance(exc, non_retryable):
            return None
        cls_nm = type(exc).__name__.lower()
        low = str(exc).lower()
        if any(k in cls_nm or k in low for k in (
            "noaudioreceived", "wsserverhandshakeerror", "clientconnectorerror",
            "edge_tts", "speech.platform.bing.com", "giọng đọc",
        )):
            return "audio"
        if any(k in cls_nm or k in low for k in (
            "frameextracterror", "_frames/", "tách khung hình", "tốc độ",
            "thiếu hình khớp", "chưa xác nhận hình", "dùng lại khung hình nguồn",
            "có điểm hành động ngoài cảnh", "scene_editor",
        )):
            return "scene"
        if "chưa đạt kiểm tra chất lượng" in low:
            return "all"
        return None
    if isinstance(qa_full, dict):
        aud_st = str(qa_full.get("audio_state") or "").lower()
        vis_st = str(qa_full.get("visual_state") or "").lower()
        vision_st = str(qa_full.get("vision_state") or "").lower()
        aud_bad = aud_st in ("failed", "error", "issues")
        vis_bad = vis_st in ("failed", "error", "issues") or vision_st in ("failed", "error") or (not ms_ok)
        if aud_bad and not vis_bad and nar_ok:
            return "audio"
        if vis_bad and not aud_bad and nar_ok:
            return "scene"
        if aud_bad or vis_bad:
            return "all"
    return None


def _reclaim_dead_same_server_lease(
    coord: Any,
    conflict: dict[str, Any] | None,
    *,
    server_id: str,
    owner_run_id: str,
) -> bool:
    """Safely release an orphaned lease held ONLY by an older confirmed-completed run on the SAME server.

    NEVER touches a lease held by another server, and NEVER touches a run unless GitHub Actions
    explicitly confirms status == 'completed'.
    """
    if not isinstance(conflict, dict):
        return False
    c_srv = str(conflict.get("server_id") or conflict.get("server") or "").strip().lower()
    my_srv = str(server_id or "").strip().lower()
    c_rid = str(conflict.get("owner_run_id") or conflict.get("run_id") or "").strip()
    c_lid = str(conflict.get("lease_id") or "").strip()
    if not c_srv or c_srv != my_srv or not c_rid or not c_lid or c_rid == str(owner_run_id or "").strip():
        return False
    import os
    repo = os.environ.get("GITHUB_REPOSITORY", "").strip()
    tok = os.environ.get("GITHUB_TOKEN", "").strip()
    if not repo or not tok:
        return False
    try:
        import urllib.parse
        import urllib.request

        url = f"https://api.github.com/repos/{repo}/actions/runs/{urllib.parse.quote(c_rid)}"
        req = urllib.request.Request(
            url,
            headers={
                "Authorization": f"Bearer {tok}",
                "Accept": "application/vnd.github+json",
                "User-Agent": "AkameLeaseHeal/1.0",
            },
            method="GET",
        )
        with urllib.request.urlopen(req, timeout=15) as resp:
            run_obj = json.loads(resp.read().decode("utf-8", "replace"))
        if not isinstance(run_obj, dict) or str(run_obj.get("status") or "").strip().lower() != "completed":
            return False
        return bool(
            coord.release_lease(
                c_lid,
                owner_run_id=c_rid,
                fencing_token=int(conflict.get("fencing_token") or 0) or None,
                confirmed_dead=True,
            )
        )
    except Exception:
        return False


def _load_verified_cached_qa(
    ep_work: Path,
    vision_qa_res: dict[str, Any] | None,
    edit_version: int,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]] | None:
    """Reuse prior qa_report.json ONLY when cryptographically bound to the exact MP4 SHA-256, model, and edit_version."""
    if not isinstance(vision_qa_res, dict):
        return None
    cur_sha = str(vision_qa_res.get("video_sha256") or "").strip()
    if (
        not cur_sha
        or vision_qa_res.get("status") != "passed"
        or vision_qa_res.get("passed") is not True
        or vision_qa_res.get("issues") != []
    ):
        return None
    qa_path = Path(ep_work) / "qa_report.json"
    if not qa_path.is_file():
        return None
    try:
        saved = json.loads(qa_path.read_text(encoding="utf-8"))
    except Exception:
        return None
    if not isinstance(saved, dict):
        return None
    saved_vis = saved.get("vision") if isinstance(saved.get("vision"), dict) else {}
    saved_sha = str(saved.get("video_sha256") or saved_vis.get("video_sha256") or "").strip()
    if saved_sha != cur_sha:
        return None
    if saved_vis.get("model") not in ALLOWED_PRODUCTION_MODELS:
        return None
    if saved.get("edit_version") not in (None, edit_version):
        return None
    if saved.get("passed") is not True:
        return None
    if saved.get("visual_state") != "passed":
        return None
    if saved.get("audio_state") in ("failed", "error"):
        return None
    nar_saved = saved.get("narration")
    if not isinstance(nar_saved, dict) or nar_saved.get("passed") is not True:
        return None
    audit_saved: dict[str, Any] = {"audio_analyzed": True, "note": "Đã xác minh mốc lưu (SHA-256)", "warnings": []}
    aud_path = Path(ep_work) / "audio_audit.json"
    if aud_path.is_file():
        try:
            parsed_aud = json.loads(aud_path.read_text(encoding="utf-8"))
            if isinstance(parsed_aud, dict):
                audit_saved = parsed_aud
        except Exception:
            pass
    return saved, nar_saved, audit_saved


def _parse_eps(spec: str) -> list[int]:
    eps: list[int] = []
    for part in spec.split(","):
        part = part.strip()
        if "-" in part:
            a, b = map(int, part.split("-", 1))
            eps.extend(range(a, b + 1))
        elif part:
            eps.append(int(part))
    return sorted(set(eps))


def _slug(s: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", s.lower()).strip("_") or "anime_recap"


def cmd_doctor(_: argparse.Namespace) -> None:
    router = FreeLLMRouter()
    info = {
        "bins": {b: bool(shutil.which(b)) for b in ("ffmpeg", "ffprobe", "aria2c", "yt-dlp", "curl")},
        "voice_engines": {
            "ngoc_huyen_4_0_local": (NH40_ROOT / "thu_am.py").exists(),
            "edge_tts_free": bool(shutil.which("edge-tts")),
        },
        "zero_repeat_renderer": (STUDIO_ROOT / "recap_builder.py").exists(),
        "youtube_uploader": YT_UPLOADER.exists(),
        "free_llm_router": router.status(),
    }
    print(json.dumps(info, indent=2, ensure_ascii=False))


def cmd_trending(args: argparse.Namespace) -> None:
    for i, m in enumerate(trending_anime(args.limit), 1):
        t = m["title"].get("english") or m["title"].get("romaji")
        print(f"{i:2d}. {t} ({m.get('seasonYear')}) | {m.get('episodes') or '?'} tập | điểm {m.get('averageScore') or '?'} | {', '.join(m.get('genres') or [])}")


def cmd_search(args: argparse.Namespace) -> None:
    for i, m in enumerate(search_anime(args.query, args.limit), 1):
        t_en = m["title"].get("english") or ""
        t_ro = m["title"].get("romaji") or ""
        print(f"{i:2d}. {t_ro} ({t_en}) | {m.get('episodes') or '?'} tập | {m.get('status')} | điểm {m.get('averageScore')}")


def cmd_find(args: argparse.Namespace) -> None:
    hits = find_nyaa(args.query, ep=args.ep, limit=args.limit)
    for i, h in enumerate(hits, 1):
        print(f"{i:2d}. [{h['seeders']} seeds | {h['size']}] {h['title']}\n    {h['magnet'][:90]}...")


def cmd_download(args: argparse.Namespace) -> None:
    out_dir = Path(args.out).resolve()
    if args.target.startswith(("http://", "https://", "magnet:")):
        files = download_web_url(args.target, out_dir)
    else:
        eps = _parse_eps(args.eps)
        files = auto_download_episodes(args.target, eps, out_dir)
    print(json.dumps({"downloaded": [str(p) for p in files]}, indent=2, ensure_ascii=False))


def cmd_run(args: argparse.Namespace) -> None:
    router = FreeLLMRouter()
    slug = _slug(args.anime)
    proj = Path(args.workdir or (Path.home() / f"anime-agent-jobs/{slug}")).resolve()
    raw_dir, work_root, out_dir = proj / "raw", proj / "work", proj / "out"
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Gather episodes (either existing --raw-dir, --urls list, or auto-find & download)
    if args.raw_dir:
        raw_files = sorted(Path(args.raw_dir).glob("ep*.*"))
    elif args.urls:
        raw_files = []
        for idx, u in enumerate(args.urls, 1):
            dl = download_web_url(u, raw_dir)
            if dl:
                dst = raw_dir / f"ep{idx:02d}{dl[0].suffix.lower()}"
                if dl[0] != dst:
                    dl[0].replace(dst)
                raw_files.append(dst)
    else:
        eps = _parse_eps(args.eps)
        raw_files = auto_download_episodes(args.anime, eps, raw_dir)

    if not raw_files:
        raise RuntimeError("Không có file video đầu vào.")

    # 2. Per-episode autonomous recap -> voice -> zero-repeat render -> AI Vision QA
    ep_mp4s: list[Path] = []
    prev_summary = ""
    story_state: dict = {}
    series_lexicon: dict = build_series_pronunciation_lexicon(anime_title=args.anime)
    story_excerpt = ""
    qa_reports = []
    for idx, vpath in enumerate(raw_files, 1):
        ep_work = work_root / f"ep{idx:02d}"
        ep_work.mkdir(parents=True, exist_ok=True)
        sb = generate_episode_storyboard(
            router, args.anime, idx, vpath, ep_work,
            prev_summary=prev_summary, language=args.lang,
            is_opening_ep=(not prev_summary),
            story_state=story_state,
        )
        if idx == 1:
            story_excerpt = " ".join(b["text"] for b in sb["beats"][:2])
        prev_summary = " ".join(b["text"] for b in sb["beats"][-3:])[:400]
        story_state = build_story_state(story_state, ep_num=idx, sb=sb)
        series_lexicon = build_series_pronunciation_lexicon(
            anime_title=args.anime, beats=sb.get("beats") or [], existing_lexicon=series_lexicon,
        )
        save_series_lexicon(ep_work / "series_lexicon.json", series_lexicon)
        timed = synth_voice(idx, sb, ep_work, engine=args.voice, series_lexicon=series_lexicon)
        ep_mp4 = out_dir / f"ep{idx:02d}_final.mp4"
        render_episode(idx, ep_work, ep_mp4, watermark=args.watermark)
        grids = build_qa_grids(ep_mp4, out_dir / "qa_grids", idx)
        qa_reports.append({
            "ep": idx, "qa": ai_vision_qa(router, grids, idx),
            "edit": audit_transformative_video(ep_mp4, float(sb.get("source_duration", 0)), json.loads(timed.read_text(encoding="utf-8"))),
        })
        ep_mp4s.append(ep_mp4)

    # 3. Assemble All In One + metadata
    aio = assemble_all_in_one(ep_mp4s, out_dir, slug, router=router, anime_title=args.anime,
                              work_root=work_root, raw_dir=raw_dir)
    yt_meta = build_youtube_metadata(router, args.anime, f"{len(ep_mp4s)} tập đã chọn", story_excerpt,
                                     packaging=aio.get("thumbnails_manifest"))
    result = {"project": str(proj), "all_in_one": aio, "yt_meta": yt_meta, "qa": qa_reports}

    # 4. Optional clean 1-shot YouTube upload (--privacy public --no-notify)
    if args.upload:
        result["youtube_upload"] = upload_youtube_clean(
            Path(aio["video"]), Path(aio["thumbnail"]),
            yt_meta["title"], yt_meta["description"], yt_meta["tags"],
            schedule_vn=args.schedule_vn,
        )

    (out_dir / "agent_result.json").write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(result, indent=2, ensure_ascii=False))


STEPS_VI = [
    "Tìm & tải phim về",
    "Đọc lời thoại gốc",
    "Xem cảnh & viết lời kể",
    "Đọc giọng Ngọc Huyền",
    "Cắt ghép dựng video",
    "Tự kiểm tra lại video",
    "Ghép đầy đủ & đăng YouTube",
]


class _CloudStatusReporter:
    """Publishes real-time plain-Vietnamese progress to `s1_status.json` / `s2_status.json` on branch `s2-status`."""

    def __init__(
        self,
        anime: str,
        total_eps: int,
        ep_start: int = 1,
        ep_end: int | None = None,
        publish_mode: str = "public",
        status_file: str = "s2_status.json",
    ) -> None:
        import os
        import threading
        from datetime import datetime, timedelta, timezone

        self._lock = threading.Lock()
        self.tz = timezone(timedelta(hours=7))
        self.token = os.environ.get("GITHUB_TOKEN", "").strip()
        self.repo = os.environ.get("GITHUB_REPOSITORY", "").strip()
        self.run_id = os.environ.get("GITHUB_RUN_ID", "").strip()
        self.branch = "s2-status"
        self.status_file = status_file.strip().lstrip("/") or "s2_status.json"
        self.server_id = "s1" if "s1" in self.status_file.lower() else "s2"
        self.slot_tag = self.server_id.upper()
        self._file_sha: str | None = None
        self._branch_ready = False
        now = datetime.now(self.tz).strftime("%H:%M %d/%m/%Y")
        sel_end = ep_end if ep_end is not None else (ep_start + max(1, total_eps) - 1)
        self.state: dict = {
            "status": "running",
            "phase": "init",
            "run_id": self.run_id,
            "run_attempt": os.environ.get("GITHUB_RUN_ATTEMPT", "1"),
            "anime": anime or "Đang tự chọn phim hot nhất...",
            "step": 1,
            "step_name": STEPS_VI[0],
            "current_ep": 0,
            "completed_eps": 0,
            "verified_cached_eps": 0,
            "newly_built_eps": 0,
            "total_eps": total_eps,
            "selected_start": ep_start,
            "selected_end": sel_end,
            "source_verified": False,
            "found_eps": [],
            "missing_eps": [],
            "downloaded_eps": 0,
            "series_total_eps": 0,
            "publish_mode": publish_mode,
            "resumable": False,
            "percent": 2,
            "avg_ep_sec": None,
            "eta_sec": None,
            "render_started_ts": None,
            "message": "Máy chủ đám mây 24/7 đã khởi động xong, bắt đầu xử lý...",
            "started_at": now,
            "updated_at": now,
            "logs": [],
            "error": "",
            "error_summary": "",
            "error_detail": "",
            "youtube_url": "",
        }
        with self._lock:
            self._push_locked()

    def _gh(self, method: str, path: str, body: dict | None = None) -> dict:
        import urllib.request

        data = json.dumps(body).encode("utf-8") if body is not None else None
        req = urllib.request.Request(
            f"https://api.github.com/repos/{self.repo}{path}",
            data=data,
            method=method,
            headers={
                "Authorization": f"Bearer {self.token}",
                "Accept": "application/vnd.github+json",
                "User-Agent": "anime-auto-status",
                **({"Content-Type": "application/json"} if data is not None else {}),
            },
        )
        with urllib.request.urlopen(req, timeout=12) as resp:
            raw = resp.read()
            return json.loads(raw) if raw else {}

    def _ensure_branch(self) -> None:
        if not self._branch_ready:
            try:
                self._gh("GET", f"/git/ref/heads/{self.branch}")
                self._branch_ready = True
            except Exception:
                try:
                    main_ref = self._gh("GET", "/git/ref/heads/main")
                    self._gh("POST", "/git/refs", {"ref": f"refs/heads/{self.branch}", "sha": main_ref["object"]["sha"]})
                    self._branch_ready = True
                except Exception:
                    pass
        if self._branch_ready and not self._file_sha:
            try:
                cur = self._gh("GET", f"/contents/{self.status_file}?ref={self.branch}")
                self._file_sha = cur.get("sha")
            except Exception:
                pass

    def _push_locked(self) -> None:
        if not self.token or not self.repo:
            return
        import base64

        for _ in range(3):
            try:
                self._ensure_branch()
                payload_bytes = json.dumps(self.state, indent=2, ensure_ascii=False).encode("utf-8")
                body: dict = {
                    "message": f"Tiến độ: {self.state['anime']} ({self.state['percent']}%)",
                    "content": base64.b64encode(payload_bytes).decode("ascii"),
                    "branch": self.branch,
                }
                if self._file_sha:
                    body["sha"] = self._file_sha
                res = self._gh("PUT", f"/contents/{self.status_file}", body)
                self._file_sha = (res.get("content") or {}).get("sha") or self._file_sha
                return
            except Exception:
                self._file_sha = None

    def publish_json(self, rel_path: str, payload: dict) -> bool:
        """Upload auxiliary metadata JSON (e.g. reviews/<id>.json) onto the status branch."""
        if not self.token or not self.repo:
            return False
        import base64

        clean_path = rel_path.strip().lstrip("/")
        with self._lock:
            for _ in range(2):
                try:
                    self._ensure_branch()
                    sha = None
                    try:
                        cur = self._gh("GET", f"/contents/{clean_path}?ref={self.branch}")
                        sha = cur.get("sha")
                    except Exception:
                        pass
                    body: dict = {
                        "message": f"Cập nhật dữ liệu duyệt: {clean_path}",
                        "content": base64.b64encode(json.dumps(payload, indent=2, ensure_ascii=False).encode("utf-8")).decode("ascii"),
                        "branch": self.branch,
                    }
                    if sha:
                        body["sha"] = sha
                    self._gh("PUT", f"/contents/{clean_path}", body)
                    return True
                except Exception:
                    pass
        return False

    def update(
        self,
        msg: str,
        step: int | None = None,
        percent: int | None = None,
        ep_now: int | None = None,
        anime: str | None = None,
        total_eps: int | None = None,
        selected_start: int | None = None,
        selected_end: int | None = None,
        downloaded_eps: int | None = None,
        series_total_eps: int | None = None,
        completed_eps: int | None = None,
        source_verified: bool | None = None,
        found_eps: list[int] | None = None,
        missing_eps: list[int] | None = None,
        status: str | None = None,
        phase: str | None = None,
        error: str | None = None,
        error_summary: str | None = None,
        error_detail: str | None = None,
        error_class: str | None = None,
        failed_ep: int | None = None,
        failed_timestamp: float | None = None,
        failed_source: str | None = None,
        ffmpeg_stderr: str | None = None,
        youtube_url: str | None = None,
    ) -> None:
        from datetime import datetime

        with self._lock:
            now = datetime.now(self.tz)
            if anime is not None:
                self.state["anime"] = anime
            if total_eps is not None:
                self.state["total_eps"] = total_eps
            if selected_start is not None:
                self.state["selected_start"] = selected_start
            if selected_end is not None:
                self.state["selected_end"] = selected_end
            if downloaded_eps is not None:
                self.state["downloaded_eps"] = downloaded_eps
            if series_total_eps is not None:
                self.state["series_total_eps"] = series_total_eps
            if completed_eps is not None:
                self.state["completed_eps"] = completed_eps
            if source_verified is not None:
                self.state["source_verified"] = source_verified
            if found_eps is not None:
                self.state["found_eps"] = list(found_eps)
            if missing_eps is not None:
                self.state["missing_eps"] = list(missing_eps)
            if step is not None:
                self.state["step"] = step
                self.state["step_name"] = STEPS_VI[min(max(step - 1, 0), len(STEPS_VI) - 1)]
            if percent is not None:
                cand_pct = max(0, min(100, int(percent)))
                prev_pct = int(self.state.get("percent") or 0)
                if status in ("idle",):
                    self.state["percent"] = cand_pct
                else:
                    self.state["percent"] = max(prev_pct, cand_pct)
            if ep_now is not None:
                self.state["current_ep"] = ep_now
            if phase is not None:
                self.state["phase"] = phase
            if status is not None:
                self.state["status"] = status
            if error is not None:
                self.state["error"] = error
            if error_summary is not None:
                self.state["error_summary"] = error_summary
            if error_detail is not None:
                self.state["error_detail"] = error_detail
            if error_class is not None:
                self.state["error_class"] = error_class
            if failed_ep is not None:
                self.state["failed_ep"] = int(failed_ep)
            if failed_timestamp is not None:
                self.state["failed_timestamp"] = float(failed_timestamp)
            if failed_source is not None:
                self.state["failed_source"] = _redact_public(str(failed_source))
            if ffmpeg_stderr is not None:
                self.state["ffmpeg_stderr"] = _redact_public(str(ffmpeg_stderr)[:400])
            if youtube_url is not None:
                self.state["youtube_url"] = youtube_url
            safe_msg = _redact_public(msg)
            self.state["message"] = safe_msg
            if self.state.get("error"):
                self.state["error"] = _redact_public(self.state["error"])
            if self.state.get("error_summary"):
                self.state["error_summary"] = _redact_public(self.state["error_summary"])
            if self.state.get("error_detail"):
                self.state["error_detail"] = _redact_public(self.state["error_detail"])
            self.state["updated_at"] = now.strftime("%H:%M %d/%m/%Y")
            self.state["updated_ts"] = round(now.timestamp(), 1)
            self.state["logs"].append(f"[{now.strftime('%H:%M:%S')}] {safe_msg}")
            if len(self.state["logs"]) > 40:
                del self.state["logs"][:-40]
            print(f"[{self.slot_tag} {self.state['percent']:3d}%] {safe_msg}", flush=True)
            self._push_locked()
            if status in ("done", "waiting_llm", "checkpoint_paused", "error") and self.run_id and self.token and self.repo:
                try:
                    from checkpoint_utils import record_run_outcome
                    pm = str(self.state.get("publish_mode") or "private")
                    if status == "done":
                        oc = "completed_preview" if pm == "preview" else "completed_published"
                    elif status == "error" and "từ chối" in safe_msg.lower():
                        oc = "rejected"
                    else:
                        oc = status
                    record_run_outcome(
                        run_id=self.run_id,
                        run_attempt=str(self.state.get("run_attempt") or "1"),
                        server_id=self.server_id,
                        anime=str(self.state.get("anime") or ""),
                        publish_mode=pm,
                        outcome=oc,
                        summary=str(self.state.get("error_summary") or safe_msg),
                        done_eps=list(self.state.get("done_eps") or []),
                        total_eps=int(self.state.get("total_eps") or 0),
                        artifact_verified=self.state.get("preview_artifact_verified") if pm == "preview" else None,
                        checkpoint_verified=self.state.get("checkpoint_verified"),
                        repo=self.repo,
                        token=self.token,
                    )
                except Exception:
                    pass


_SECRET_PATTERNS = (
    re.compile(r"(ghp_|github_pat_|AIzaSy|hf_|ya29\.|1//)[A-Za-z0-9_\-\.]{10,}"),
    re.compile(r"(Bearer\s+)[A-Za-z0-9_\-\.]{10,}", re.I),
    re.compile(r"([?&](?:token|key|api_key|access_token|secret|auth|sig)=)[^&\s]+", re.I),
    re.compile(r"https?://[^\s\"'<>]*(?:gofile\.io|token=|key=|auth=|private)[^\s\"'<>]*", re.I),
)


def _redact_public(text: Any) -> str:
    """Strip secrets, API keys, and private source links before writing to public status JSON."""
    s = str(text or "")
    for pat in _SECRET_PATTERNS:
        s = pat.sub("[REDACTED]", s)
    return s


def _contiguous_done(eps: list[int]) -> int:
    ep_set = {int(e) for e in eps if int(e) >= 1}
    k = 0
    while (k + 1) in ep_set:
        k += 1
    return k


def _format_ep_ranges(eps: list[int]) -> str:
    nums = sorted({int(e) for e in eps if int(e) >= 1})
    if not nums:
        return ""
    ranges = []
    start = prev = nums[0]
    for n in nums[1:]:
        if n == prev + 1:
            prev = n
        else:
            ranges.append(f"{start}–{prev}" if prev > start else str(start))
            start = prev = n
    ranges.append(f"{start}–{prev}" if prev > start else str(start))
    return "Tập " + ", ".join(ranges)


def _load_json_list(path: Path) -> list[dict]:
    if path.exists():
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            if isinstance(data, list):
                return data
        except Exception:
            pass
    return []


def _upsert_tracked(
    tracked_file: Path,
    anime_name: str,
    search_name: str,
    done_eps: list[int] | int,
    youtube_url: str,
    info: dict,
    cleaned_full: bool = False,
    missing_eps: list[int] | None = None,
) -> dict:
    from datetime import datetime, timedelta, timezone
    from job_coordinator import canonical_series_key

    vn_date = datetime.now(timezone(timedelta(hours=7))).strftime("%d/%m/%Y")
    items = _load_json_list(tracked_file)
    target_key = canonical_series_key(
        anime_name,
        anilist_id=info.get("anilist_id"),
        aliases=[search_name, *(info.get("aliases") or [])],
    )
    entry = next(
        (
            x for x in items
            if canonical_series_key(
                str(x.get("anime", "")),
                anilist_id=x.get("anilist_id"),
                aliases=[str(x.get("search_name", ""))],
            ) == target_key
        ),
        None,
    )
    new_eps = (
        sorted({int(e) for e in done_eps if int(e) >= 1})
        if isinstance(done_eps, (list, tuple, set))
        else list(range(1, max(0, int(done_eps)) + 1))
    )
    aired_eps = int(info.get("aired_episodes") or 0)
    if entry is None:
        all_done = list(new_eps)
        contig = _contiguous_done(all_done)
        max_seen = max(all_done) if all_done else 0
        gaps = sorted(set(int(m) for m in (missing_eps or []) if int(m) not in set(all_done)) | {e for e in range(1, max_seen + 1) if e not in set(all_done)})
        entry = {
            "anime": anime_name,
            "search_name": search_name or anime_name,
            "anilist_id": info.get("anilist_id"),
            "done_eps": all_done,
            "done_up_to": contig,
            "missing_eps": gaps,
            "aired_episodes": aired_eps,
            "total_episodes": int(info.get("total_episodes") or 0),
            "series_status": str(info.get("series_status") or "UNKNOWN"),
            "series_full": False,
            "cleaned_full": cleaned_full,
            "auto_follow": True,
            "youtube_url": youtube_url,
            "updated_at": vn_date,
        }
        items.insert(0, entry)
    else:
        prev_eps = {int(e) for e in (entry.get("done_eps") or []) if int(e) >= 1}
        if not prev_eps and int(entry.get("done_up_to") or 0) > 0:
            prev_eps = set(range(1, int(entry["done_up_to"]) + 1))
        all_done = sorted(prev_eps | set(new_eps))
        contig = _contiguous_done(all_done)
        max_seen = max(all_done) if all_done else 0
        gaps = sorted(set(int(m) for m in (missing_eps or []) if int(m) not in set(all_done)) | {e for e in range(1, max_seen + 1) if e not in set(all_done)})
        entry["done_eps"] = all_done
        entry["done_up_to"] = contig
        entry["missing_eps"] = gaps
        if aired_eps:
            entry["aired_episodes"] = aired_eps
        if info.get("anilist_id"):
            entry["anilist_id"] = info["anilist_id"]
        if info.get("total_episodes"):
            entry["total_episodes"] = int(info["total_episodes"])
        if info.get("series_status") and info["series_status"] != "UNKNOWN":
            entry["series_status"] = info["series_status"]
        if search_name:
            entry["search_name"] = search_name
        if youtube_url:
            entry["youtube_url"] = youtube_url
        entry["updated_at"] = vn_date

    tot = int(entry.get("total_episodes") or 0)
    st = str(entry.get("series_status") or "").upper()
    is_full = (st == "FINISHED" and tot > 0 and int(entry["done_up_to"]) >= tot and not entry.get("missing_eps"))
    entry["series_full"] = is_full
    if is_full:
        entry["auto_follow"] = False
        if cleaned_full:
            entry["cleaned_full"] = True
    tracked_file.write_text(json.dumps(items, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return entry


def cmd_check_gate(args: argparse.Namespace) -> None:
    """
    Fast (<10s) pre-flight check for GitHub Actions scheduled / watch runs.
    Decides whether to:
      1) Make newly released episodes of a tracked ongoing anime (if auto_follow_new_eps is ON),
      2) Auto-pick a new hot anime (ONLY if auto_pick_mode is ON), or
      3) Skip cleanly without installing heavy TTS/Whisper packages.
    """
    from anime_finder import find_new_episode_batch

    cfg_file = Path(args.config).resolve()
    cfg = {"auto_pick_mode": False, "auto_follow_new_eps": True, "auto_clean_full": True, "auto_upload": True, "ep_count": 8}
    if cfg_file.exists():
        try:
            cfg.update(json.loads(cfg_file.read_text(encoding="utf-8")))
        except Exception:
            pass

    tracked_file = Path(args.tracked).resolve()
    tracked = _load_json_list(tracked_file)
    ep_count = max(2, min(16, int(cfg.get("ep_count") or 8)))

    decision = {
        "should_run": False,
        "mode": "skip",
        "anime": "",
        "ep_start": 1,
        "ep_end": ep_count,
        "auto_upload": bool(cfg.get("auto_upload", True)),
        "reason": "Chế độ tự động chọn phim đang TẮT và chưa có tập mới của phim đang theo dõi.",
    }

    if cfg.get("auto_follow_new_eps", True) or args.only_new_eps:
        for entry in tracked:
            if not entry.get("auto_follow", True) or entry.get("series_full"):
                continue
            try:
                batch = find_new_episode_batch(entry, max_batch=ep_count)
            except Exception:
                batch = None
            if batch:
                tracked_file.write_text(json.dumps(tracked, indent=2, ensure_ascii=False), encoding="utf-8")
                decision.update({
                    "should_run": True,
                    "mode": "new_ep",
                    "anime": batch["anime"],
                    "ep_start": int(batch["ep_start"]),
                    "ep_end": int(batch["ep_end"]),
                    "reason": f"Phát hiện tập mới cho {batch['anime']}: tập {batch['ep_start']}–{batch['ep_end']}!",
                })
                break

    if not decision["should_run"] and not args.only_new_eps and cfg.get("auto_pick_mode", False):
        decision.update({
            "should_run": True,
            "mode": "auto_pick",
            "anime": "",
            "ep_start": 1,
            "ep_end": ep_count,
            "reason": "Chế độ tự động chọn phim hot đang BẬT — sẽ tự chọn bộ mới nhất.",
        })

    print(json.dumps(decision, ensure_ascii=False))


def _verify_checkpoint_manifest(
    proj: Path,
    *,
    series_key: str,
    source_mode: str,
    edit_version: int,
    urls_sha: str = "",
    selected_eps: list[int] | None = None,
    min_duration_sec: float = 5.0,
    anime_name: str = "",
    seasons: str = "",
) -> dict:
    """Strictly verify checkpoint_manifest.json + ffprobe integrity of every claimed epNN_final.mp4."""
    from checkpoint_utils import verify_checkpoint_dir

    return verify_checkpoint_dir(
        proj,
        series_key=series_key,
        source_mode=source_mode,
        edit_version=edit_version,
        urls_sha=urls_sha,
        selected_eps=selected_eps,
        min_duration_sec=min_duration_sec,
        anime_name=anime_name,
        seasons=seasons,
    )


def _write_checkpoint_manifest(
    proj: Path,
    *,
    anime_name: str,
    anilist_id: int | None,
    series_key: str,
    source_mode: str,
    urls_sha: str,
    edit_version: int,
    selected_eps: list[int],
    done_eps: list[int],
    missing_eps: list[int],
    avg_ep_sec: float,
    extra: dict | None = None,
    seasons: str = "",
) -> Path:
    from datetime import datetime, timedelta, timezone
    from checkpoint_utils import _normalize_seasons_tag, file_sha256

    done_sorted = sorted(set(done_eps))
    remaining = [e for e in selected_eps if e not in set(done_sorted) and e not in set(missing_eps)]
    ep_hashes: dict[str, str] = {}
    for ep in done_sorted:
        mp4 = proj / "out" / f"ep{ep:02d}_final.mp4"
        if mp4.is_file():
            try:
                ep_hashes[str(ep)] = file_sha256(mp4)
            except Exception:
                pass
    s_tag = _normalize_seasons_tag(seasons)
    payload = {
        "anime": anime_name,
        "anilist_id": anilist_id,
        "series_key": series_key,
        **({"seasons": s_tag} if s_tag else {}),
        "source_mode": source_mode,
        "urls_sha": urls_sha,
        "edit_version": int(edit_version),
        "selected_eps": list(selected_eps),
        "done_eps": done_sorted,
        "episode_hashes": ep_hashes,
        "missing_eps": sorted(set(missing_eps)),
        "remaining_eps": remaining,
        "avg_ep_sec": round(avg_ep_sec, 1),
        "saved_at": datetime.now(timezone(timedelta(hours=7))).strftime("%H:%M %d/%m/%Y"),
        **(extra or {}),
    }
    proj.mkdir(parents=True, exist_ok=True)
    mf = proj / "checkpoint_manifest.json"
    tmp = proj / "checkpoint_manifest.json.tmp"
    tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    tmp.replace(mf)
    return mf


def _ai_wait_label(state: str) -> str:
    return {
        "auth_error": "lỗi xác thực khóa AI (401)",
        "permission_error": "khóa AI không có quyền truy cập (403)",
        "model_not_found": "mô hình AI không tồn tại (404)",
        "format_error": "phản hồi JSON/ảnh từ AI sai định dạng",
        "overloaded": "dịch vụ AI quá tải (503)",
        "quota_exhausted": "AI chạm hạn mức (429)",
        "unconfigured": "chưa có AI xử lý được ảnh",
        "vision_rejected": "kiểm tra hình ảnh (Vision QA) phát hiện khung lỗi",
        "storyboard_invalid": "kịch bản lời kể chưa đạt chuẩn (không phải lỗi 429/mạng/FFmpeg)",
    }.get(state, "chưa xác minh được phản hồi AI")


def _probe_before_download(router, rep):
    health = router.probe_health(live_probe=True, need_vision=True)
    checked_format = False
    waits = 0
    while not health.get("available"):
        state = health.get("state")
        errors = health.get("error_breakdown") or {}
        if (state == "format_error" and router.render_recovery and not checked_format
                and set(errors) == {"format_error"}):
            checked_format = True
            rep.update("Phản hồi ảnh thử sai định dạng. Đang kiểm tra lại bằng ảnh mới.",
                       step=1, percent=7, phase="preflight")
        elif (state == "overloaded" and waits < (3 if router.render_recovery else 1)
              and router.wait_for_short_overload(
                  health.get("retry_at_ts"), errors,
                  lambda msg: rep.update(msg, step=1, percent=7, phase="preflight"), retry_index=waits)):
            waits += 1
        else:
            break
        health = router.probe_health(live_probe=True, need_vision=True)
    return health


def _edition_episodes(root, episodes, original, remake_marker: str = ""):
    """Only restore work produced for this exact private recut edition."""
    matched = set()
    for ep in episodes:
        path = root / "work" / f"ep{ep:02d}" / "ep_metrics.json"
        try:
            record = json.loads(path.read_text(encoding="utf-8"))
            if record.get("ep") == ep and record.get("remake_of_marker") == original:
                saved_rm = str(record.get("remake_marker") or "").strip()
                if remake_marker and saved_rm and saved_rm != remake_marker:
                    continue
                matched.add(ep)
        except (OSError, ValueError, AttributeError):
            continue
    return matched


def _collect_cast_glossary(existing: list[str], sb: dict[str, Any] | None) -> list[str]:
    """Accumulate recurring character/place proper nouns from episode storyboards so naming stays consistent across episodes."""
    out = list(existing)
    seen = {x.casefold() for x in out}
    counts: dict[str, int] = {}
    for b in ((sb or {}).get("beats") or []):
        txt = str(b.get("text") or "")
        for sent in re.split(r"[.!?…\n]+", txt):
            toks = [w.strip(".,;:!?\"'()[]{}-—") for w in sent.strip().split()]
            for tok in toks[1:]:
                if len(tok) >= 3 and tok[0].isupper() and any(ch.islower() for ch in tok[1:]) and tok.isascii():
                    counts[tok] = counts.get(tok, 0) + 1
    for name, cnt in sorted(counts.items(), key=lambda kv: (-kv[1], kv[0])):
        if cnt >= 2 and name.casefold() not in seen:
            out.append(name)
            seen.add(name.casefold())
        if len(out) >= 16:
            break
    return out


def _private_remake(history, original, episode_numbers, publish_mode, restored_metrics=()):
    """An explicit 'remake' dispatch gets one separate, retry-stable private upload.
    A normal dispatch, an encoding change or a new runner never opts in by itself.
    """
    import hashlib
    import os
    if publish_mode not in ("private", "golden_hour") or os.environ.get("GITHUB_EVENT_NAME") != "workflow_dispatch":
        return ""
    event_path = os.environ.get("GITHUB_EVENT_PATH")
    if not event_path:
        return ""
    inputs = json.loads(Path(event_path).read_text(encoding="utf-8")).get("inputs") or {}
    requested = str(inputs.get("mode", "")).strip().lower() == "remake"
    is_resume = str(inputs.get("resume", "")).lower() == "true"
    restored_marker = ""
    if is_resume:
        for path in restored_metrics:
            if path.is_file():
                try:
                    saved = json.loads(path.read_text(encoding="utf-8"))
                    if saved.get("remake_of_marker") == original:
                        requested = True
                        restored_marker = str(saved.get("remake_marker") or "").strip()
                        break
                except (OSError, ValueError, AttributeError):
                    continue
    if not requested:
        return ""
    matches = [h for h in history if h.get("upload_marker") == original
               and h.get("privacy") in ("private", "scheduled") and h.get("privacy_verified") is True
               and h.get("youtube_id") and h.get("done_eps") == episode_numbers]
    if not matches:
        raise ValueError("Không tìm được bản riêng tư gốc đúng bộ và đúng khoảng tập để dựng lại.")
    if restored_marker:
        return restored_marker
    existing_markers = {
        str(h.get("upload_marker") or "").strip()
        for h in history
        if h.get("youtube_id") and h.get("privacy") in ("private", "scheduled") and h.get("privacy_verified") is True
    }
    for ver in range(1, 20):
        cand = "b" + hashlib.sha256(f"private-recut-v{ver}|{original}".encode()).hexdigest()[:20]
        if cand not in existing_markers:
            return cand
    return "b" + hashlib.sha256(f"private-recut-v1|{original}".encode()).hexdigest()[:20]


def cmd_auto(args: argparse.Namespace) -> None:
    """P0/P1 Autonomous pipeline: atomic CAS queue lease -> download -> recap -> QA -> single PRIVATE YouTube test upload (never auto-public/auto-delete)."""
    import hashlib
    import os
    import time
    from datetime import datetime, timedelta, timezone
    from anime_finder import (
        add_copyright_blacklist,
        build_multi_season_plan,
        download_mapped_episodes,
        find_new_episode_batch,
        get_franchise_seasons,
        get_series_info,
        load_copyright_blacklist,
        pick_best_hot_anime,
        resolve_aired_episodes,
    )
    from job_coordinator import LeaseLostError, build_default_coordinator, canonical_series_key
    from qa_inspector import collect_qa_failure_reasons, run_full_qa
    from recap_agent import (
        analyze_episode_audio,
        apply_saved_vision_excisions,
        cleanup_if_full_series,
        humanize_error_vi,
        repair_black_frame_beats,
        repair_vision_rejected_beats,
    )
    from scene_editor import EDIT_VERSION

    run_start_mono = time.monotonic()
    time_budget_sec = max(1800, int(getattr(args, "time_budget_min", 280) or 280) * 60)

    history_file = Path(args.history).resolve()
    history = _load_json_list(history_file)
    tracked_file = Path(args.tracked).resolve()
    tracked = _load_json_list(tracked_file)
    blacklist_file = Path(args.blacklist).resolve()
    config_file = Path(args.config).resolve()

    anime_name = (args.anime or "").strip()
    search_name = anime_name
    seasons_spec = str(getattr(args, "seasons", "") or "").strip()
    ep_start = int(args.ep_start)
    req_ep_end = int(args.ep_end)  # 0 means "all aired episodes"
    if ep_start < 1 or (req_ep_end > 0 and req_ep_end < ep_start):
        raise ValueError(f"Khoảng tập không hợp lệ: từ tập {ep_start} đến tập {req_ep_end}.")
    ep_end = req_ep_end if req_ep_end >= ep_start else 0
    raw_urls = [ln.strip() for ln in (args.urls or "").splitlines() if ln.strip().startswith(("http://", "https://", "magnet:"))]
    if raw_urls:
        ep_end = ep_start + len(raw_urls) - 1
    urls_sha = hashlib.sha256("\n".join(raw_urls).encode("utf-8")).hexdigest()[:16] if raw_urls else ""
    was_auto_pick = (not anime_name and not raw_urls and not getattr(args, "check_new_eps", False))

    # Supported publish modes: 'golden_hour' (private test -> VN golden hour), 'private' (test only), 'preview' (MP4 only).
    req_pub = str(getattr(args, "publish_mode", "") or "").strip().lower()
    if (not args.upload) or req_pub == "preview":
        pub_mode = "preview"
    elif req_pub == "golden_hour":
        pub_mode = "golden_hour"
    else:
        if req_pub and req_pub != "private":
            print(f"[POLICY_PRIVATE_ONLY] Tự động chuyển '{req_pub}' -> 'private' (chỉ đăng riêng tư hoặc test riêng tư -> giờ vàng).", flush=True)
        pub_mode = "private"

    golden_slot = str(getattr(args, "golden_slot", "") or "").strip()
    if not golden_slot and config_file.exists():
        try:
            golden_slot = str((json.loads(config_file.read_text(encoding="utf-8")) or {}).get("golden_hour_slot") or "auto").strip()
        except Exception:
            golden_slot = "auto"
    if not golden_slot:
        golden_slot = "auto"

    status_file_name = str(getattr(args, "status_file", "s2_status.json") or "s2_status.json")
    server_id = "s1" if "s1" in status_file_name else "s2"
    owner_run_id = os.environ.get("GITHUB_RUN_ID", "").strip() or f"local_{int(time.time())}"

    rep = _CloudStatusReporter(
        anime_name,
        len(raw_urls) if raw_urls else (ep_end - ep_start + 1 if ep_end >= ep_start else 0),
        ep_start=ep_start,
        ep_end=ep_end,
        publish_mode=pub_mode,
        status_file=status_file_name,
    )
    rep.state["source_mode"] = "links" if raw_urls else "search"
    rep.state["urls_count"] = len(raw_urls)
    rep.state["private_only_policy"] = (pub_mode == "private")
    rep.state["golden_hour_slot"] = golden_slot if pub_mode == "golden_hour" else ""
    rep.state["eta_sec"] = None
    rep.state["avg_ep_sec"] = None
    rep.state["done_eps"] = []
    rep.state["seasons"] = ""
    rep.state["season_range_label"] = ""
    rep.state["season_plan"] = []

    coord = build_default_coordinator()
    active_lease: dict | None = None
    lease_hb_stop = threading.Event()
    lease_hb_lock = threading.Lock()

    try:
        if any(ln.strip() and not ln.strip().startswith(("https://", "http://", "magnet:"))
               for ln in (args.urls or "").splitlines()):
            raise ValueError("Có dòng không phải link nguồn. Hãy kiểm tra lại trước khi dựng.")
        if raw_urls and req_ep_end and ep_end != req_ep_end:
            raise ValueError("Số link phải khớp số tập đã chọn, mỗi dòng một link.")

        warn_set = load_copyright_blacklist(blacklist_file)
        pre_info: dict = {}
        alt_names: list[str] = []
        series_total_eps = 0
        multi_plan: dict = {}
        ep_plan_map: dict[int, dict] = {}
        seasons_id_str = ""
        season_range_label = ""
        season_synopsis_by_num: dict[int, str] = {}

        def _activate_multi_plan(mp: dict) -> None:
            nonlocal multi_plan, ep_plan_map, seasons_id_str, season_range_label
            nonlocal anime_name, search_name, ep_start, ep_end, series_total_eps, pre_info
            multi_plan = mp
            ep_plan_map = dict(mp.get("ep_map") or {})
            seasons_id_str = str(mp.get("seasons_id_str") or "")
            season_range_label = str(mp.get("season_range_label") or "")
            anime_name = str(mp.get("display_title") or anime_name)
            search_name = anime_name
            ep_start = 1
            ep_end = int(mp.get("total_eps") or len(ep_plan_map) or 1)
            series_total_eps = ep_end
            for s_row in (mp.get("seasons") or []):
                if s_row.get("synopsis"):
                    season_synopsis_by_num[int(s_row.get("season_num") or 1)] = str(s_row["synopsis"])
            pre_info = {
                "anilist_id": mp.get("primary_anilist_id"),
                "title": anime_name,
                "search_name": anime_name,
                "alt_search": "",
                "aliases": list(mp.get("all_aliases") or [anime_name]),
                "total_episodes": ep_end,
                "aired_episodes": ep_end,
                "series_status": "FINISHED" if mp.get("all_finished") else "RELEASING",
                "genres": list(mp.get("genres") or []),
                "synopsis": str(mp.get("synopsis") or ""),
                "cover": str(mp.get("cover") or ""),
            }
            rep.state["seasons"] = seasons_id_str
            rep.state["season_range_label"] = season_range_label
            rep.state["season_plan"] = [
                {
                    "season_num": int(s.get("season_num") or 1),
                    "anilist_id": int(s.get("anilist_id") or 0),
                    "title": str(s.get("title") or ""),
                    "global_start": int(s.get("global_start") or 1),
                    "global_end": int(s.get("global_end") or 1),
                    "ep_count": int(s.get("ep_count") or 0),
                }
                for s in (mp.get("seasons") or [])
            ]

        # 1. Resolve target anime & atomically acquire shared queue lease BEFORE downloading!
        if args.check_new_eps and not anime_name and not raw_urls:
            rep.update("Đang kiểm tra tập mới cho các bộ đang theo dõi (không chặn bộ từng cảnh báo)...", step=1, percent=4)
            found = None
            for entry in tracked:
                if not entry.get("auto_follow", True) or entry.get("series_full"):
                    continue
                cand = find_new_episode_batch(entry, max_batch=(ep_end - ep_start + 1 if ep_end >= ep_start else 24))
                if not cand:
                    continue
                acq = coord.acquire_lease(
                    anime=cand["anime"],
                    owner_run_id=owner_run_id,
                    server_id=server_id,
                    ep_start=int(cand["ep_start"]),
                    ep_end=int(cand["ep_end"]),
                    anilist_id=cand.get("anilist_id"),
                    aliases=cand.get("aliases"),
                    source_mode="search",
                )
                if acq.acquired:
                    found = cand
                    active_lease = acq.lease
                    break
                print(f"[QUEUE_SKIP] {acq.reason}", flush=True)
            if not found:
                rep.update("Chưa có tập mới khả dụng (hoặc đang được máy khác xử lý).", step=7, percent=100, status="done")
                print(json.dumps({"status": "no_new_episodes"}, ensure_ascii=False))
                return
            anime_name = found["anime"]
            search_name = found["search_name"]
            ep_start = int(found["ep_start"])
            ep_end = int(found["ep_end"])
            pre_info = found.get("info") or {}
            series_total_eps = int(pre_info.get("total_episodes") or 0)
            rep.update(
                f"Đã giữ chỗ tập mới {anime_name}: tập {ep_start}–{ep_end} (chỉ đăng riêng tư test)!",
                step=1, percent=7, anime=anime_name,
                total_eps=(ep_end - ep_start + 1),
                selected_start=ep_start, selected_end=ep_end,
                series_total_eps=series_total_eps,
            )
        elif not anime_name and not raw_urls:
            rep.update("Đang tìm phim mới và đặt chỗ nguyên tử xuyên máy chủ...", step=1, percent=4)
            done_set = {str(x.get("anime", "")).strip() for x in history if x.get("privacy") != "removed"} | {
                str(x.get("anime", "")).strip() for x in tracked
            }
            done_keys = {
                canonical_series_key(str(x.get("anime", "")), anilist_id=x.get("anilist_id"))
                for x in tracked if x.get("anime")
            } | {
                canonical_series_key(str(x.get("anime", "")), anilist_id=x.get("anilist_id"))
                for x in history if x.get("anime") and x.get("privacy") != "removed"
            }
            target_eps = (ep_end - ep_start + 1) if ep_end >= ep_start else 0
            try:
                picked = pick_best_hot_anime(
                    done_set,
                    target_eps=target_eps,
                    blacklist=warn_set,
                    coordinator=coord,
                    owner_run_id=owner_run_id,
                    server_id=server_id,
                    skip_series_keys=done_keys,
                )
            except RuntimeError as q_err:
                if "hàng chờ" in str(q_err).lower() or "máy khác" in str(q_err).lower():
                    rep.update(str(q_err), step=1, percent=0, status="done")
                    print(json.dumps({"status": "waiting_queue", "reason": str(q_err)}, ensure_ascii=False))
                    return
                raise
            active_lease = picked.get("lease")
            anime_name = picked["title"]
            search_name = picked["search_name"]
            ep_start = 1
            ep_end = picked["episodes"]
            pre_info = {
                "anilist_id": picked.get("anilist_id"),
                "title": anime_name,
                "search_name": search_name,
                "alt_search": picked.get("alt_search", ""),
                "aliases": picked.get("aliases") or [anime_name],
                "total_episodes": int(picked.get("total_episodes") or 0),
                "aired_episodes": int(picked.get("aired_episodes") or ep_end),
                "series_status": picked.get("series_status") or "UNKNOWN",
            }
            series_total_eps = int(pre_info.get("total_episodes") or 0)

            # Smart franchise continuity: if auto-pick landed on Season 2/3 whose Season 1 is NOT yet made,
            # automatically combine Phần 1 -> target season (when <= 36 total eps) so viewers get full story context!
            try:
                chain = get_franchise_seasons(anime_name, anilist_id=pre_info.get("anilist_id"))
                if len(chain) >= 2:
                    t_idx = next(
                        (i for i, s in enumerate(chain) if int(s.get("anilist_id") or 0) == int(pre_info.get("anilist_id") or -1)),
                        -1,
                    )
                    if t_idx >= 1:
                        s1_node = chain[0]
                        s1_key = canonical_series_key(str(s1_node.get("title") or ""), anilist_id=s1_node.get("anilist_id"))
                        s1_done = (s1_key in done_keys) or (str(s1_node.get("title") or "").strip().lower() in {d.lower() for d in done_set})
                        combo_eps = sum(int(s.get("aired_episodes") or 0) for s in chain[: t_idx + 1])
                        if not s1_done and 2 <= combo_eps <= 36:
                            mp_auto = build_multi_season_plan(
                                anime_name, "from_s1",
                                anilist_id=pre_info.get("anilist_id"),
                                max_total_eps=36,
                                chain_override=chain,
                            )
                            if mp_auto:
                                old_lease = active_lease
                                if old_lease is not None:
                                    try:
                                        coord.release_lease(old_lease["lease_id"], owner_run_id, fencing_token=old_lease["fencing_token"])
                                    except Exception:
                                        pass
                                acq_mp = coord.acquire_lease(
                                    anime=mp_auto["display_title"],
                                    owner_run_id=owner_run_id,
                                    server_id=server_id,
                                    ep_start=1,
                                    ep_end=int(mp_auto["total_eps"]),
                                    anilist_id=mp_auto.get("primary_anilist_id"),
                                    aliases=mp_auto.get("all_aliases"),
                                    extra_series_keys=mp_auto.get("extra_series_keys"),
                                    source_mode="search",
                                )
                                if acq_mp.acquired:
                                    active_lease = acq_mp.lease
                                    _activate_multi_plan(mp_auto)
                                    print(f"[MULTI_SEASON_AUTO] Tự động gộp {anime_name} ({season_range_label} · {ep_end} tập) vì Phần 1 chưa làm.", flush=True)
                                elif old_lease is not None:
                                    # Re-claim original single-season lease if another machine holds Season 1
                                    re_acq = coord.acquire_lease(
                                        anime=anime_name,
                                        owner_run_id=owner_run_id,
                                        server_id=server_id,
                                        ep_start=ep_start,
                                        ep_end=ep_end,
                                        anilist_id=pre_info.get("anilist_id"),
                                        aliases=pre_info.get("aliases"),
                                        source_mode="search",
                                    )
                                    active_lease = re_acq.lease if re_acq.acquired else None
            except Exception as ms_exc:
                print(f"[MULTI_SEASON_AUTO_WARN] Giữ nguyên bản đơn phần: {ms_exc}", flush=True)

            warn_note = " (lưu ý: bộ từng có cảnh báo, chỉ test riêng tư)" if picked.get("has_warning") else ""
            ms_note = f" · gộp {season_range_label}" if season_range_label else ""
            rep.update(
                f"Đã giữ chỗ độc quyền: {anime_name}{ms_note} (tập 1–{ep_end}){warn_note}.",
                step=1, percent=7, anime=anime_name, total_eps=ep_end,
                selected_start=ep_start, selected_end=ep_end,
                series_total_eps=series_total_eps,
            )
        else:
            if not anime_name:
                anime_name = "Anime Tu Dong"
            search_name = anime_name
            extra_lease_keys: list[str] = []
            if not raw_urls and seasons_spec:
                rep.update(f"Đang lập lộ trình gộp nhiều phần cho {anime_name} ({seasons_spec})...", step=1, percent=5, anime=anime_name)
                try:
                    mp_req = build_multi_season_plan(anime_name, seasons_spec, max_total_eps=60)
                except Exception as mp_exc:
                    print(f"[MULTI_SEASON_WARN] Không lập được lộ trình nhiều phần ({mp_exc}), chuyển về đơn phần.", flush=True)
                    mp_req = {}
                if mp_req:
                    _activate_multi_plan(mp_req)
                    extra_lease_keys = list(mp_req.get("extra_series_keys") or [])
                    print(
                        f"[MULTI_SEASON] Kích hoạt gộp {anime_name}: {season_range_label} "
                        f"({ep_end} tập, seasons={seasons_id_str}).",
                        flush=True,
                    )
            if not multi_plan:
                if not raw_urls and ep_end < ep_start:
                    rep.update(f"Đang kiểm tra số tập đã ra của {anime_name}...", step=1, percent=6, anime=anime_name)
                    ep_end, pre_info = resolve_aired_episodes(anime_name, ep_start=ep_start, max_cap=24)
                    series_total_eps = int(pre_info.get("total_episodes") or 0)
                    if pre_info.get("search_name"):
                        search_name = pre_info["search_name"]
                else:
                    try:
                        pre_info = get_series_info(anime_name)
                        series_total_eps = int(pre_info.get("total_episodes") or 0)
                    except Exception:
                        pre_info = {}
            # Acquire atomic lease for manual / link / retry / replace run BEFORE downloading!
            acq = coord.acquire_lease(
                anime=anime_name,
                owner_run_id=owner_run_id,
                server_id=server_id,
                ep_start=ep_start,
                ep_end=ep_end,
                anilist_id=pre_info.get("anilist_id"),
                aliases=pre_info.get("aliases") or [anime_name, search_name],
                extra_series_keys=extra_lease_keys or None,
                source_mode="links" if raw_urls else "search",
            )
            if not acq.acquired:
                rep.update(f"Trùng hàng chờ: {acq.reason}", step=1, percent=0, status="error", error=acq.reason, error_summary=acq.reason)
                raise RuntimeError(acq.reason)
            active_lease = acq.lease
            mode_note = (
                "chế độ xem trước MP4 (không upload)" if pub_mode == "preview"
                else ("chế độ test riêng tư → hẹn giờ vàng VN" if pub_mode == "golden_hour" else "chế độ chỉ đăng riêng tư")
            )
            ms_note = f" ({season_range_label} · {ep_end} tập)" if season_range_label else f" (tập {ep_start}–{ep_end or 'hết'})"
            rep.update(
                f"Đã giữ chỗ {anime_name}{ms_note} — {mode_note}.",
                step=1, percent=7, anime=anime_name,
                total_eps=(ep_end - ep_start + 1 if ep_end >= ep_start else 0),
                selected_start=ep_start, selected_end=ep_end, series_total_eps=series_total_eps,
                phase="init",
            )

        if pre_info.get("alt_search"):
            alt_names.append(str(pre_info["alt_search"]))
        if pre_info.get("search_name"):
            alt_names.append(str(pre_info["search_name"]))
        if anime_name and anime_name != search_name:
            alt_names.append(anime_name)

        series_key = (active_lease or {}).get("series_key") or canonical_series_key(
            anime_name, anilist_id=pre_info.get("anilist_id"), aliases=pre_info.get("aliases")
        )
        rep.state["series_key"] = series_key
        rep.state["anilist_id"] = pre_info.get("anilist_id")
        rep.state["lease_id"] = (active_lease or {}).get("lease_id", "")

        if active_lease is not None:
            def _lease_heartbeat_loop() -> None:
                nonlocal active_lease
                while not lease_hb_stop.wait(480.0):
                    with lease_hb_lock:
                        cur_le = active_lease
                    if cur_le is None or lease_hb_stop.is_set():
                        break
                    try:
                        renewed = coord.renew_lease(
                            cur_le["lease_id"], owner_run_id, cur_le["fencing_token"]
                        )
                        with lease_hb_lock:
                            if active_lease is not None and active_lease.get("lease_id") == cur_le.get("lease_id"):
                                active_lease = renewed
                    except Exception as hb_exc:
                        print(f"[LEASE_HB_WARN] {hb_exc}", flush=True)

            threading.Thread(target=_lease_heartbeat_loop, name="akame-lease-hb", daemon=True).start()

        from checkpoint_utils import (
            build_cache_keys,
            migrate_checkpoint_2k_to_1080p,
            migrate_legacy_checkpoint,
            restore_ckpt_into_proj,
            restore_draft_into_proj,
            stable_upload_marker,
            sync_draft_to_ckpt,
            sync_episode_to_ckpt,
            verify_draft_dir,
            verify_mp4_integrity,
        )
        from llm_router import LLMUnavailableError
        from recap_agent import audit_narration_quality

        router = FreeLLMRouter()
        router.render_recovery = True
        router.render_worker = server_id
        router.overload_report = lambda msg: rep.update(msg)
        router.render_time_left = lambda: time_budget_sec - (time.monotonic() - run_start_mono)
        slug = _slug(anime_name)
        proj = Path(args.workdir or (Path.home() / f"anime-agent-jobs/{slug}")).resolve()
        ckpt_dir = Path(getattr(args, "ckpt_dir", "") or (proj / "ckpt")).resolve()
        draft_dir = Path(getattr(args, "draft_dir", "") or (proj / "draft_ckpt")).resolve()
        raw_dir, work_root, out_dir = proj / "raw", proj / "work", proj / "out"
        for d_p in (raw_dir, work_root, out_dir, ckpt_dir, draft_dir):
            d_p.mkdir(parents=True, exist_ok=True)

        selected_eps = list(range(ep_start, ep_end + 1)) if ep_end >= ep_start else [ep_start]
        rep.state["selected_total_eps"] = len(selected_eps)
        srv_slot = 1 if server_id == "s1" else 2
        resolved_keys = build_cache_keys(
            server_slot=srv_slot,
            anime=anime_name,
            ep_start=ep_start,
            ep_end=ep_end,
            source_mode=rep.state["source_mode"],
            urls_sha=urls_sha,
            edit_version=EDIT_VERSION,
            anilist_id=pre_info.get("anilist_id"),
            series_key=series_key,
            run_id=owner_run_id + ("-" + os.environ["GITHUB_RUN_ATTEMPT"]
                                  if os.environ.get("GITHUB_RUN_ATTEMPT", "1") != "1" else ""),
            seasons=seasons_id_str,
        )
        (proj / ".resolved_ckpt.json").write_text(
            json.dumps({**resolved_keys, "anime": anime_name, "series_key": series_key, "ep_start": ep_start, "ep_end": ep_end, "seasons": seasons_id_str}, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        rep.state["cache_prefix"] = resolved_keys["cache_prefix"]
        rep.state["cache_key"] = resolved_keys["cache_key"]
        rep.state["draft_cache_prefix"] = resolved_keys["draft_cache_prefix"]
        rep.state["draft_cache_key"] = resolved_keys["draft_cache_key"]
        rep.state["legacy_cache_prefix"] = resolved_keys["legacy_cache_prefix"]
        rep.state["legacy_cache_prefix_all"] = resolved_keys["legacy_cache_prefix_all"]

        is_ci_runner = os.environ.get("GITHUB_ACTIONS", "").lower() == "true"
        # 1. Restore unified checkpoint v2 into proj, or safely migrate read-only legacy cache (e.g. #50770427438 / #50791408932)
        (proj / ".checkpoint_paused").unlink(missing_ok=True)
        (ckpt_dir / ".checkpoint_paused").unlink(missing_ok=True)
        (draft_dir / ".checkpoint_paused").unlink(missing_ok=True)
        # Legacy jobs use the working directory itself. Validate both sources before
        # copying anything, otherwise a 0-episode draft can hide a completed render.
        ckpt_check = _verify_checkpoint_manifest(
            ckpt_dir,
            series_key=series_key,
            source_mode=rep.state["source_mode"],
            edit_version=EDIT_VERSION,
            urls_sha=urls_sha,
            selected_eps=selected_eps,
            anime_name=anime_name,
            seasons=seasons_id_str,
        )
        previous_key = os.environ.get("AKAME_RESTORED_KEY", "").strip()
        previous_verified = bool(ckpt_check["done_eps"] and
                                 (not is_ci_runner or (previous_key and previous_key.startswith(resolved_keys["cache_prefix"]))))
        if not seasons_id_str and len(ckpt_check["done_eps"]) < len(selected_eps) and any(out_dir.glob("ep*_final.mp4")):
            mig = migrate_legacy_checkpoint(
                proj,
                ckpt_dir,
                anime_name=anime_name,
                series_key=series_key,
                anilist_id=pre_info.get("anilist_id"),
                source_mode=rep.state["source_mode"],
                urls_sha=urls_sha,
                edit_version=EDIT_VERSION,
                selected_eps=selected_eps,
                keep_verified=ckpt_check["done_eps"],
            )
            if mig.get("migrated"):
                print(f"[CKPT_MIGRATE] Đã kiểm chứng & chuyển đổi an toàn {len(mig['done_eps'])} tập từ cache cũ: {mig['done_eps']}", flush=True)
                ckpt_check = _verify_checkpoint_manifest(
                    ckpt_dir,
                    series_key=series_key,
                    source_mode=rep.state["source_mode"],
                    edit_version=EDIT_VERSION,
                    urls_sha=urls_sha,
                    selected_eps=selected_eps,
                    anime_name=anime_name,
                    seasons=seasons_id_str,
                )
        valid_cached_eps = set(ckpt_check["done_eps"]) if ckpt_check["valid"] else set()
        if ckpt_check.get("rejected_eps"):
            print(f"[CKPT_WARN] Bỏ qua tập lỗi toàn vẹn ffprobe/SHA-256 trong mốc lưu: {ckpt_check['rejected_eps']}", flush=True)

        # Also restore verified partial draft/ASR/segment_analysis from isolated draft_dir (never overwrites completed eps)
        draft_check = verify_draft_dir(
            draft_dir,
            series_key=series_key,
            source_mode=rep.state["source_mode"],
            edit_version=EDIT_VERSION,
            urls_sha=urls_sha,
            selected_eps=selected_eps,
            anime_name=anime_name,
            seasons=seasons_id_str,
        )
        checkpoint_numbers = set(selected_eps)
        draft_numbers = set(draft_check.get("draft_eps") or []) if draft_check.get("valid") else set()
        base_marker = stable_upload_marker(series_key, selected_eps, source_mode=rep.state["source_mode"],
                                           urls_sha=urls_sha, edit_version=EDIT_VERSION, seasons=seasons_id_str)
        remake_marker = _private_remake(
            history, base_marker, selected_eps, pub_mode,
            (root / "work" / f"ep{e:02d}" / "ep_metrics.json"
             for root, numbers in ((ckpt_dir, valid_cached_eps), (draft_dir, draft_numbers))
             for e in numbers))
        edition_info = {"remake_of_marker": base_marker, "remake_marker": remake_marker} if remake_marker else {}
        if remake_marker:
            checkpoint_numbers = _edition_episodes(ckpt_dir, checkpoint_numbers, base_marker, remake_marker)
            draft_numbers = _edition_episodes(draft_dir, draft_numbers, base_marker, remake_marker)
            valid_cached_eps.intersection_update(checkpoint_numbers)
            previous_verified = previous_verified and bool(valid_cached_eps)
            rep.state.update(edition_info)
            print(f"[REMAKE] Bản dựng lại riêng tư ({remake_marker[:10]}), giữ video cũ và nhận diện riêng khi thử lại.", flush=True)
        # The legacy workflow restored files directly into work/ and out/. Keep those
        # files separate on fresh CI runners so unverified old scripts are never reused.
        if is_ci_runner:
            import tempfile
            for folder in (work_root, out_dir):
                if any(folder.iterdir()):
                    backup = Path(tempfile.mkdtemp(prefix=".legacy-", dir=proj))
                    folder.rename(backup / folder.name)
                    folder.mkdir()
        if ckpt_check.get("manifest"):
            restore_ckpt_into_proj(ckpt_dir, proj, verified=valid_cached_eps, selected=checkpoint_numbers)

        # One-time verified migration of legacy 2K (2560x1440) checkpoint episodes -> Full HD 1920x1080
        legacy_2k_eps = sorted(checkpoint_numbers.intersection(ckpt_check.get("legacy_2k_eps") or []))
        if legacy_2k_eps:
            rep.update(
                f"Đang chuẩn hóa 1 lần {len(legacy_2k_eps)} tập cũ từ 2K sang Full HD 1080p (giữ nguyên bản nháp/lời kể)...",
                step=1, percent=7, phase="migrating_1080p",
            )
            mig_1080 = migrate_checkpoint_2k_to_1080p(
                ckpt_dir,
                episodes=legacy_2k_eps,
                proj_dir=proj,
                progress_cb=lambda ep, idx, tot: rep.update(
                    f"Đang chuyển mốc tập {ep} từ 2K sang Full HD 1080p ({idx}/{tot})...",
                    step=1, percent=7, ep_now=ep, phase="migrating_1080p",
                ),
            )
            if mig_1080.get("migrated_eps"):
                print(f"[CKPT_1080P_MIGRATE] Đã chuyển đổi & xác minh 1080p cho các tập: {mig_1080['migrated_eps']}", flush=True)
            for bad_ep, why in (mig_1080.get("failed_eps") or {}).items():
                print(f"[CKPT_1080P_WARN] Bỏ tập {bad_ep} khỏi mốc lưu để dựng lại 1080p ({why})", flush=True)
                valid_cached_eps.discard(int(bad_ep))

        restored_draft_eps = restore_draft_into_proj(draft_dir, proj, selected=draft_numbers) if draft_numbers else []
        # The full checkpoint may already have supplied all draft files, so the
        # isolated draft copy can legitimately have nothing new to write.
        if ckpt_check.get("valid"):
            partial = set(ckpt_check.get("draft_eps") or []) & checkpoint_numbers
            restored_draft_eps = sorted((partial | set(restored_draft_eps)) - valid_cached_eps)
        if restored_draft_eps:
            print(f"[DRAFT_RESTORE] Khôi phục bản nháp cục bộ (ASR/phân tích/lời kể) cho tập: {restored_draft_eps}", flush=True)

        for ep in sorted(valid_cached_eps):
            if not cached_story(work_root / f"ep{ep:02d}"):
                print(f"[STORY] Tập {ep} cần kiểm tra lại lời kể trước khi ghép.", flush=True)
                valid_cached_eps.discard(ep)

        unfinished = [e for e in selected_eps if e not in valid_cached_eps]
        repair_failed_flag = (
            bool(getattr(args, "repair_failed_ep", False))
            or str(os.environ.get("AKAME_REPAIR_FAILED_EP", "")).strip().lower() in ("1", "true", "yes")
        )
        if repair_failed_flag and unfinished:
            target_ep = unfinished[0]
            cleaned = _clean_failed_episode_artifacts(
                work_root / f"ep{target_ep:02d}",
                out_dir / f"ep{target_ep:02d}_final.mp4",
                reason="all",
            )
            if cleaned:
                print(
                    f"[SELF_HEAL_REPAIR ep{target_ep:02d}] Đã dọn {len(cleaned)} tệp trung gian lỗi của riêng Tập {target_ep} "
                    f"(giữ nguyên {len(valid_cached_eps)} tập đã xong): {cleaned[:6]}",
                    flush=True,
                )
        rep.state["done_eps"] = sorted(valid_cached_eps)
        rep.state["completed_eps"] = len(valid_cached_eps)
        rep.state["verified_cached_eps"] = len(valid_cached_eps)
        rep.state["restored_draft_eps"] = restored_draft_eps

        def _ep_needs_ai(ep_num: int) -> bool:
            """Return True unless a complete scene-matched storyboard_timed.json already exists."""
            ep_d = work_root / f"ep{ep_num:02d}"
            timed_f = ep_d / "storyboard_timed.json"
            if timed_f.is_file():
                try:
                    td = cached_story(ep_d)
                    beats = td.get("beats") if isinstance(td, dict) else []
                    if beats and all(b.get("clips") for b in beats) and (ep_d / "voice_master.wav").is_file():
                        return False
                except Exception:
                    pass
            # Note: having only storyboard_draft.json or un-matched storyboard.json STILL requires AI!
            return True

        if unfinished and any(_ep_needs_ai(e) for e in unfinished):
            rep.update("Đang kiểm tra AI bằng ảnh mẫu trước khi tải phim…", step=1, percent=7, phase="preflight")
            health = _probe_before_download(router, rep)
            if not health["available"]:
                h_state = str(health.get("state") or "configured_unverified")
                is_auth_block = h_state in ("auth_error", "permission_error")
                retry = "" if is_auth_block else str(health.get("retry_at_vn") or "")
                retry_ts = 0.0 if is_auth_block else float(health.get("retry_at_ts") or 0.0)
                label = _ai_wait_label(h_state)
                if not is_auth_block and "429" in health.get("detail", "") and "503" in health.get("detail", ""):
                    label = "AI chạm hạn mức (429) và quá tải (503)"
                if is_auth_block:
                    summary = (
                        f"Dừng trước khi tải phim vì {label} — không chờ đến chiều; "
                        "cần kiểm tra hoặc cập nhật lại khóa API trong GitHub Secrets."
                    )
                else:
                    summary = f"Tạm dừng trước khi tải phim vì {label}."
                    if retry:
                        summary += f" Giờ sớm nhất có thể thử lại: {retry}."
                if previous_verified and previous_key:
                    rep.state["cache_key"] = previous_key
                rep.state.update({
                    "llm_state": h_state,
                    "llm_quota_scope": str(health.get("quota_scope") or ""),
                    "llm_error_breakdown": dict(health.get("error_breakdown") or {}),
                    "llm_key_states": dict(health.get("key_states") or {}),
                    "llm_key_hygiene": list(health.get("key_hygiene") or []),
                    "pause_reason": h_state,
                    "next_remaining_eps": unfinished,
                    "retry_at_vn": retry,
                    "earliest_retry_at_vn": retry,
                    "scheduled_retry_at_vn": "",
                    "retry_at_ts": retry_ts,
                    "ai_preflight": True,
                    "checkpoint_kind": "episodes" if previous_verified else ("draft_only" if restored_draft_eps else "none"),
                    "checkpoint_verified": previous_verified,
                    "resumable": previous_verified,
                })
                rep.update(
                    summary, step=1, percent=7, status="waiting_llm", phase="waiting_llm",
                    error_summary=summary, error_detail=health.get("detail", ""),
                )
                return

        raw_by_ep: dict[int, Path] = {}
        missing_eps: list[int] = []
        for ep in valid_cached_eps:
            raw_by_ep[ep] = raw_dir / f"ep{ep:02d}.cached"

        done_dl = len(valid_cached_eps)
        dl_batch_size = max(1, min(6, int(os.environ.get("AKAME_DL_BATCH_SIZE", "3") or "3")))

        def _on_ep(ep_num: int, p: Path, _n_eps: int = max(1, len(selected_eps))) -> None:
            nonlocal done_dl
            done_dl += 1
            mb = p.stat().st_size / (1024 * 1024)
            rep.update(
                f"Đã tải xong tập {ep_num} ({mb:.0f} MB) — nguồn sẵn sàng {done_dl}/{_n_eps} tập.",
                step=1, percent=max(int(rep.state.get("percent") or 8), 8 + int(12 * done_dl / _n_eps)),
                ep_now=ep_num, downloaded_eps=done_dl, phase="downloading",
            )

        if raw_urls:
            for idx, u in enumerate(raw_urls, 1):
                actual_ep = ep_start + idx - 1
                if actual_ep in valid_cached_eps:
                    raw_by_ep[actual_ep] = raw_dir / f"ep{actual_ep:02d}.cached"
                    continue
                rep.update(
                    f"Đang tải tập {actual_ep} từ link tay ({idx}/{len(raw_urls)})...",
                    step=1, percent=7 + int(13 * (idx - 1) / len(raw_urls)), ep_now=actual_ep, phase="downloading",
                )
                dl = download_web_url(u, raw_dir / f"_u{actual_ep:02d}")
                if not dl:
                    raise RuntimeError(f"Không tải được nguồn ở dòng {idx} (tập {actual_ep}).")
                src = max(dl, key=lambda p: p.stat().st_size)
                dst = raw_dir / f"ep{actual_ep:02d}{src.suffix.lower()}"
                src.replace(dst)
                raw_by_ep[actual_ep] = dst
                done_dl = len(raw_by_ep)
                rep.state["downloaded_eps"] = done_dl
            planned_eps = sorted(raw_by_ep.keys())
        else:
            planned_eps = list(selected_eps)

        def _ensure_ep_downloaded(target_ep: int) -> Path | None:
            """Rolling on-demand download: fetches partial-draft ep first (batch=1) and subsequent eps in bounded batches."""
            if target_ep in raw_by_ep:
                return raw_by_ep[target_ep]
            if target_ep in missing_eps:
                return None
            remaining_unfetched = [
                e for e in planned_eps
                if e >= target_ep and e not in raw_by_ep and e not in missing_eps
            ]
            if not remaining_unfetched:
                return None
            # If resuming an episode with a restored draft (e.g. ep06), download ONLY that 1 episode first
            # so we finish/verify the draft before spending bandwidth on 6+ later episodes!
            win_sz = 1 if target_ep in restored_draft_eps else dl_batch_size
            batch = remaining_unfetched[:win_sz]
            rep.update(
                f"Đang tải cuốn chiếu {len(batch)} tập ({_format_ep_ranges(batch)}) — đã có {len(valid_cached_eps)} tập từ mốc lưu...",
                step=1, percent=max(int(rep.state.get("percent") or 8), 10),
                ep_now=batch[0], total_eps=len(planned_eps),
                selected_start=ep_start, selected_end=ep_end, series_total_eps=series_total_eps,
                phase="downloading",
            )
            batch_missing: list[int] = []
            if ep_plan_map:
                dl_paths = download_mapped_episodes(
                    ep_plan_map, batch, raw_dir, max_workers=min(3, len(batch)),
                    on_ep_done=_on_ep, missing_out=batch_missing,
                )
            else:
                dl_paths = auto_download_episodes(
                    search_name, batch, raw_dir, max_workers=min(3, len(batch)),
                    on_ep_done=_on_ep, missing_out=batch_missing, alt_names=alt_names,
                )
            for p in dl_paths:
                m_ep = re.search(r"ep(\d+)", p.stem, re.I)
                if m_ep:
                    raw_by_ep[int(m_ep.group(1))] = p
            for bm in batch_missing:
                if bm not in missing_eps:
                    missing_eps.append(bm)
            for b_ep in batch:
                if b_ep not in raw_by_ep and b_ep not in missing_eps:
                    missing_eps.append(b_ep)
            missing_eps.sort()
            found_now = sorted(raw_by_ep.keys())
            rep.state["found_eps"] = found_now
            rep.state["missing_eps"] = list(missing_eps)
            rep.state["downloaded_eps"] = len(found_now)
            rep.state["source_verified"] = True
            return raw_by_ep.get(target_ep)

        # Prime the very first unfinished episode so source_verified is true before entering the loop
        if unfinished and not raw_urls:
            _ensure_ep_downloaded(unfinished[0])
        elif not unfinished:
            rep.state["found_eps"] = sorted(raw_by_ep.keys())
            rep.state["downloaded_eps"] = len(raw_by_ep)
            rep.state["source_verified"] = True

        if not raw_by_ep:
            raise RuntimeError(f"Không tải được tập nào cho {anime_name}.")

        total_eps = len(planned_eps)
        miss_note = f" (thiếu nguồn: tập {', '.join(map(str, missing_eps))})" if missing_eps else ""
        first_active_ep = unfinished[0] if unfinished else planned_eps[-1]
        rep.update(
            f"Đã sẵn sàng nguồn {len(raw_by_ep)}/{total_eps} tập (đã xong {len(valid_cached_eps)} tập từ mốc lưu){miss_note}.",
            step=1, percent=20, ep_now=first_active_ep, total_eps=total_eps, downloaded_eps=len(raw_by_ep),
            source_verified=True, found_eps=sorted(raw_by_ep.keys()), missing_eps=missing_eps,
            completed_eps=len(valid_cached_eps), phase="verifying_cache" if valid_cached_eps else "rendering",
        )
        found_eps = list(planned_eps)

        ep_mp4s: list[Path] = []
        done_eps_actual: list[int] = []
        review_eps: list[dict] = []
        qa_reports_all: list[dict] = []
        ep_metrics_list: list[dict] = []
        prev_summary = ""
        story_state: dict = {}
        series_cast_names: list[str] = []
        series_lexicon: dict = build_series_pronunciation_lexicon(anime_title=anime_name, anime_info=pre_info)
        for prior_lex_ep in sorted(valid_cached_eps):
            lex_cand = work_root / f"ep{prior_lex_ep:02d}" / "series_lexicon.json"
            loaded_lex = load_series_lexicon(lex_cand)
            if loaded_lex:
                series_lexicon = build_series_pronunciation_lexicon(
                    anime_title=anime_name, anime_info=pre_info, existing_lexicon=loaded_lex,
                )
        story_excerpt = ""
        ep_durations_wall: list[float] = []
        checkpoint_paused = False
        pause_status_code = "checkpoint_paused"

        def _persist_checkpoint(extra_meta: dict | None = None, *, write_ckpt_dir: bool = True) -> None:
            # Non-contiguous restores (e.g. a damaged ep 2 between ep 1 and ep 3)
            # must survive a second outage while re-rendering the missing episode.
            saved = sorted(valid_cached_eps.union(done_eps_actual))
            avg_now = (sum(ep_durations_wall) / len(ep_durations_wall)) if ep_durations_wall else 1080.0
            _write_checkpoint_manifest(
                proj,
                anime_name=anime_name,
                anilist_id=pre_info.get("anilist_id"),
                series_key=series_key,
                source_mode=rep.state["source_mode"],
                urls_sha=urls_sha,
                edit_version=EDIT_VERSION,
                selected_eps=selected_eps,
                done_eps=saved,
                missing_eps=missing_eps,
                avg_ep_sec=avg_now,
                extra=extra_meta,
                seasons=seasons_id_str,
            )
            # NEVER write a 0-episode checkpoint_manifest.json into ckpt_dir (prevents 0.01 MB cache pollution)!
            if write_ckpt_dir and len(saved) >= 1:
                _write_checkpoint_manifest(
                    ckpt_dir,
                    anime_name=anime_name,
                    anilist_id=pre_info.get("anilist_id"),
                    series_key=series_key,
                    source_mode=rep.state["source_mode"],
                    urls_sha=urls_sha,
                    edit_version=EDIT_VERSION,
                    selected_eps=selected_eps,
                    done_eps=saved,
                    missing_eps=missing_eps,
                    avg_ep_sec=avg_now,
                    extra=extra_meta,
                    seasons=seasons_id_str,
                )

        cur_ep_working: int | None = None

        def _sync_active_draft(ep_n: int) -> bool:
            try:
                ok_d = sync_draft_to_ckpt(
                    proj, draft_dir, ep_n,
                    anime_name=anime_name, anilist_id=pre_info.get("anilist_id"),
                    series_key=series_key, source_mode=rep.state["source_mode"],
                    urls_sha=urls_sha, edit_version=EDIT_VERSION,
                    seasons=seasons_id_str,
                )
                if ok_d:
                    rep.state["draft_local_ready"] = True
                return ok_d
            except Exception:
                return False

        in_runner_qa_repaired_eps: set[int] = set()
        for pos_idx, actual_ep in enumerate(found_eps, 1):
            cur_ep_working = actual_ep
            ep_meta = ep_plan_map.get(actual_ep) if ep_plan_map else None
            ep_lbl = str(ep_meta["label"]) if ep_meta else f"Tập {actual_ep}"
            # Exact monotonic interval [ep_lo, ep_hi] — NEVER drops % when moving from ep 1 -> ep 2!
            ep_lo = 20.0 + (68.0 * (pos_idx - 1)) / total_eps
            ep_span = 68.0 / total_eps
            ep_work = work_root / f"ep{actual_ep:02d}"
            ep_work.mkdir(parents=True, exist_ok=True)
            ep_mp4 = out_dir / f"ep{actual_ep:02d}_final.mp4"

            with lease_hb_lock:
                cur_ep_lease = active_lease
            if cur_ep_lease is not None:
                renewed_ep = coord.renew_lease(
                    cur_ep_lease["lease_id"], owner_run_id, cur_ep_lease["fencing_token"]
                )
                with lease_hb_lock:
                    active_lease = renewed_ep

            already_built = (actual_ep in valid_cached_eps) and verify_mp4_integrity(ep_mp4, min_duration_sec=5.0)["ok"]
            if not already_built:
                disk_rec = _reclaim_disk_space_if_needed(
                    proj, raw_dir, raw_by_ep, valid_cached_eps.union(done_eps_actual),
                    current_ep=actual_ep, min_free_gb=5.5,
                )
                if disk_rec.get("removed"):
                    print(
                        f"[DISK_SELF_HEAL ep{actual_ep:02d}] Đã tự giải phóng {disk_rec['freed_mb']} MB "
                        f"({len(disk_rec['removed'])} mục cũ, trống {disk_rec['free_gb_before']} -> {disk_rec['free_gb_after']} GB).",
                        flush=True,
                    )
                vpath_cand = raw_by_ep.get(actual_ep) if raw_urls else _ensure_ep_downloaded(actual_ep)
                if vpath_cand is None or not Path(vpath_cand).is_file():
                    if actual_ep not in missing_eps:
                        missing_eps.append(actual_ep)
                        missing_eps.sort()
                        rep.state["missing_eps"] = list(missing_eps)
                    print(f"[MISSING_EP] Bỏ qua {ep_lbl} vì không tải được nguồn.", flush=True)
                    continue
                vpath = Path(vpath_cand)
            else:
                vpath = raw_by_ep.get(actual_ep, raw_dir / f"ep{actual_ep:02d}.cached")

            if not already_built and done_eps_actual:
                elapsed = time.monotonic() - run_start_mono
                avg_s = (sum(ep_durations_wall) / len(ep_durations_wall)) if ep_durations_wall else 1100.0
                rem_budget = time_budget_sec - elapsed
                if rem_budget < max(1200.0, avg_s * 1.35):
                    _persist_checkpoint({"pause_reason": "time_budget"})
                    saved = sorted(valid_cached_eps.union(done_eps_actual))
                    rem_eps = [e for e in found_eps if e not in saved and e not in missing_eps]
                    rep.state["done_eps"] = saved
                    rep.state["completed_eps"] = len(saved)
                    rep.state["checkpoint_kind"] = "episodes" if saved else "none"
                    rep.state["checkpoint_local_ready"] = bool(saved)
                    rep.state["checkpoint_verified"] = bool(saved and not is_ci_runner)
                    rep.state["resumable"] = bool(saved and not is_ci_runner)  # Workflow confirms cache exists before setting True on CI!
                    rep.state["pause_reason"] = "time_budget"
                    rep.state["next_remaining_eps"] = rem_eps
                    rep.update(
                        f"Đã tạo mốc cục bộ sau {len(saved)}/{total_eps} tập (còn tập {', '.join(map(str, rem_eps))}) "
                        "trước giới hạn 330 phút — chờ lưu cache để tự nối tiếp.",
                        step=5, percent=int(round(ep_lo)), ep_now=actual_ep, status="checkpoint_paused", phase="checkpoint_paused",
                    )
                    checkpoint_paused = True
                    pause_status_code = "checkpoint_paused"
                    break

            def pause_for_ai(llm_exc):
                nonlocal checkpoint_paused, pause_status_code
                if hasattr(router, "get_episode_metrics"):
                    try:
                        (ep_work / "ep_metrics.json").write_text(
                            json.dumps({"ep": actual_ep, **router.get_episode_metrics(), **edition_info}, indent=2, ensure_ascii=False),
                            encoding="utf-8",
                        )
                    except Exception:
                        pass
                saved = sorted(valid_cached_eps.union(done_eps_actual))
                # Always persist lightweight partial draft into isolated draft_dir!
                draft_synced = sync_draft_to_ckpt(
                    proj, draft_dir, actual_ep,
                    anime_name=anime_name, anilist_id=pre_info.get("anilist_id"),
                    series_key=series_key, source_mode=rep.state["source_mode"],
                    urls_sha=urls_sha, edit_version=EDIT_VERSION,
                    seasons=seasons_id_str,
                )
                is_auth_block = llm_exc.state in ("auth_error", "permission_error")
                eff_retry_vn = "" if is_auth_block else str(llm_exc.retry_at_vn or "")
                eff_retry_ts = 0.0 if is_auth_block else round(float(llm_exc.retry_at_ts or 0.0), 1)
                # Only mirror into completed-episode ckpt_dir when >=1 episode is actually finished!
                if len(saved) >= 1:
                    sync_episode_to_ckpt(proj, ckpt_dir, actual_ep, include_media=False)
                    _persist_checkpoint({
                        "pause_reason": llm_exc.state,
                        "draft_ep": actual_ep,
                        "retry_at_ts": eff_retry_ts,
                        "retry_at_vn": eff_retry_vn,
                    }, write_ckpt_dir=True)
                else:
                    _persist_checkpoint({
                        "pause_reason": llm_exc.state,
                        "draft_ep": actual_ep,
                        "retry_at_ts": eff_retry_ts,
                        "retry_at_vn": eff_retry_vn,
                    }, write_ckpt_dir=False)
                rem_eps = [e for e in found_eps if e not in saved and e not in missing_eps]
                rep.state["done_eps"] = saved
                rep.state["completed_eps"] = len(saved)
                rep.state["checkpoint_kind"] = "episodes" if saved else ("draft_only" if draft_synced else "none")
                rep.state["checkpoint_local_ready"] = bool(saved)
                rep.state["draft_local_ready"] = bool(draft_synced)
                rep.state["checkpoint_verified"] = bool(saved and not is_ci_runner)
                rep.state["resumable"] = bool(saved and not is_ci_runner)
                rep.state["pause_reason"] = llm_exc.state
                rep.state["llm_state"] = llm_exc.state
                rep.state["llm_quota_scope"] = str(getattr(llm_exc, "quota_scope", "") or "")
                rep.state["llm_error_breakdown"] = dict(getattr(llm_exc, "error_breakdown", {}) or {})
                rep.state["llm_key_states"] = dict(getattr(llm_exc, "key_states", {}) or {})
                rep.state["retry_at_ts"] = eff_retry_ts
                rep.state["retry_at_vn"] = eff_retry_vn
                rep.state["earliest_retry_at_vn"] = eff_retry_vn
                rep.state["scheduled_retry_at_vn"] = ""
                rep.state["next_remaining_eps"] = rem_eps
                is_sb_err = (llm_exc.state == "storyboard_invalid")
                if is_sb_err:
                    rep.state["error_class"] = "storyboard_draft"
                    rep.state["sb_reason_code"] = str(getattr(llm_exc, "reason_code", "") or "storyboard_invalid")
                    rep.state["sb_word_count"] = int(getattr(llm_exc, "word_count", 0) or 0)
                    rep.state["sb_beat_count"] = int(getattr(llm_exc, "beat_count", 0) or 0)
                    rep.state["sb_dup_ids"] = list(getattr(llm_exc, "duplicate_ids", []) or [])
                elif llm_exc.state == "vision_rejected":
                    rep.state["error_class"] = "visual_qa"
                wait_label = _ai_wait_label(llm_exc.state)
                if not is_auth_block and not is_sb_err and {"quota_exhausted", "overloaded"} <= {v.get("state") for v in llm_exc.provider_states.values() if isinstance(v, dict)}:
                    wait_label = "AI chạm hạn mức (429) và quá tải (503)"
                if is_auth_block:
                    msg_wait = (
                        f"Dừng tại tập {actual_ep} vì {wait_label} — đã dựng {len(saved)}/{total_eps} tập. "
                        "Cần kiểm tra/cập nhật khóa AI trong GitHub Secrets."
                    )
                    err_sum = f"Dừng do {wait_label} (cần kiểm tra khóa API)"
                elif is_sb_err:
                    msg_wait = (
                        f"Tạm dừng tại tập {actual_ep} do lỗi kịch bản: {_redact_public(str(llm_exc)[:220])} "
                        f"(đã dựng {len(saved)}/{total_eps} tập; không phải lỗi 429/mạng/FFmpeg)."
                        + (f" Thử lại sớm nhất: {eff_retry_vn}." if eff_retry_vn else "")
                    )
                    err_sum = f"Cần sửa kịch bản ({_redact_public(str(llm_exc)[:140])})"
                else:
                    msg_wait = (
                        f"Tạm dừng chờ AI ({wait_label}) tại tập {actual_ep} — đã dựng {len(saved)}/{total_eps} tập."
                        + (f" Giờ sớm nhất có thể thử lại: {eff_retry_vn}." if eff_retry_vn else "")
                    )
                    err_sum = f"Tạm chờ AI ({wait_label})" + (f" · sớm nhất {eff_retry_vn}" if eff_retry_vn else "")
                rep.update(
                    msg_wait,
                    step=int(rep.state.get("step") or 3),
                    percent=int(rep.state.get("percent") or round(ep_lo + ep_span * 0.35)),
                    ep_now=actual_ep,
                    status="waiting_llm",
                    phase="waiting_llm",
                    error_summary=err_sum,
                    error_detail=_redact_public(str(llm_exc)[:1400]),
                )
                checkpoint_paused = True
                pause_status_code = "waiting_llm"

            ep_t0 = time.monotonic()
            ep_is_opening = False
            prev_story_state_for_ep = dict(story_state) if isinstance(story_state, dict) else {}
            vision_qa_res: dict = {"passed": False, "status": "not_run", "issues": []}
            if already_built:
                min_cached_pct = int(round(20.0 + 68.0 * len(valid_cached_eps) / max(1, total_eps))) if valid_cached_eps else 0
                pct_verify = max(min_cached_pct, int(round(ep_lo + ep_span * 0.92)))
                rep.update(
                    f"Đang xác minh nhanh mốc lưu {ep_lbl} ({pos_idx}/{total_eps})...",
                    step=5, percent=pct_verify, ep_now=actual_ep, phase="verifying_cache",
                )
                sb_cached: dict = {}
                for cand_sb in (ep_work / "storyboard_timed.json", ep_work / "storyboard.json"):
                    if cand_sb.exists():
                        try:
                            sb_cached = json.loads(cand_sb.read_text(encoding="utf-8"))
                            break
                        except Exception:
                            pass
                ep_is_opening = (
                    sb_cached["is_opening_ep"]
                    if isinstance(sb_cached.get("is_opening_ep"), bool)
                    else (pos_idx == 1 and not prev_summary)
                )
                if sb_cached.get("beats"):
                    prev_summary = " ".join(str(b.get("text") or "") for b in sb_cached["beats"][-3:])[:400]
                    series_cast_names = _collect_cast_glossary(series_cast_names, sb_cached)
                cached_ss_p = ep_work / "story_state.json"
                if cached_ss_p.is_file():
                    try:
                        loaded_ss = json.loads(cached_ss_p.read_text(encoding="utf-8"))
                        if isinstance(loaded_ss, dict) and loaded_ss.get("last_ep"):
                            story_state = loaded_ss
                        else:
                            story_state = build_story_state(story_state, ep_num=actual_ep, sb=sb_cached, anime_info=pre_info)
                    except Exception:
                        story_state = build_story_state(story_state, ep_num=actual_ep, sb=sb_cached, anime_info=pre_info)
                elif sb_cached.get("beats"):
                    story_state = build_story_state(story_state, ep_num=actual_ep, sb=sb_cached, anime_info=pre_info)
                cached_lex = load_series_lexicon(ep_work / "series_lexicon.json")
                series_lexicon = build_series_pronunciation_lexicon(
                    anime_title=anime_name,
                    anime_info=pre_info,
                    beats=sb_cached.get("beats") or [],
                    existing_lexicon=cached_lex or series_lexicon,
                )
                try:
                    vision_qa_res = _checked_vision(router, ep_mp4, ep_work, out_dir / "qa_grids",
                                                    actual_ep, cached=True)
                except VisionRejected as exc:
                    pause_for_ai(LLMUnavailableError(str(exc), state="unverified", retry_after_sec=300))
                    break
                except LLMUnavailableError as exc:
                    pause_for_ai(exc)
                    break
            else:
                if rep.state.get("render_started_ts") is None:
                    rep.state["render_started_ts"] = round(time.time(), 1)
                if hasattr(router, "reset_episode_metrics"):
                    router.reset_episode_metrics()

                def _on_stage(st_num: int, _ep: int = actual_ep, _lbl: str = ep_lbl, _lo: float = ep_lo, _sp: float = ep_span, _p: int = pos_idx, _tot: int = total_eps) -> None:
                    if st_num == 2:
                        rep.update(f"Đang đọc lời thoại & chụp khung hình {_lbl} ({_p}/{_tot})...", step=2, percent=int(round(_lo + _sp * 0.15)), ep_now=_ep, total_eps=_tot, phase="rendering")
                    elif st_num == 3:
                        rep.update(f"AI đang xem cảnh & viết lời kể 5–6 phút {_lbl} ({_p}/{_tot})...", step=3, percent=int(round(_lo + _sp * 0.35)), ep_now=_ep, phase="rendering")

                try:
                    ep_anime_info = pre_info
                    cur_prev_summary = prev_summary
                    if ep_meta:
                        s_syn = season_synopsis_by_num.get(int(ep_meta.get("season_num") or 1))
                        if s_syn:
                            ep_anime_info = {**pre_info, "synopsis": s_syn}
                        if ep_meta.get("is_season_start") and prev_summary:
                            cur_prev_summary = f"Tiếp nối mạch truyện sang chặng mới ({ep_meta.get('season_title') or ep_lbl}): {prev_summary}"
                    ep_is_opening = (pos_idx == 1 and not cur_prev_summary)
                    sb_cached = generate_episode_storyboard(
                        router, anime_name, actual_ep, vpath, ep_work,
                        prev_summary=cur_prev_summary, on_stage=_on_stage, anime_info=ep_anime_info,
                        cast_glossary=", ".join(series_cast_names[:14]),
                        is_opening_ep=ep_is_opening,
                        story_state=prev_story_state_for_ep,
                    )
                    prev_summary = " ".join(b["text"] for b in sb_cached["beats"][-3:])[:400]
                    series_cast_names = _collect_cast_glossary(series_cast_names, sb_cached)
                    ss_out = ep_work / "story_state.json"
                    if ss_out.is_file():
                        try:
                            loaded_ss = json.loads(ss_out.read_text(encoding="utf-8"))
                            if isinstance(loaded_ss, dict) and loaded_ss.get("last_ep"):
                                story_state = loaded_ss
                            else:
                                story_state = build_story_state(prev_story_state_for_ep, ep_num=actual_ep, sb=sb_cached, anime_info=ep_anime_info)
                        except Exception:
                            story_state = build_story_state(prev_story_state_for_ep, ep_num=actual_ep, sb=sb_cached, anime_info=ep_anime_info)
                    else:
                        story_state = build_story_state(prev_story_state_for_ep, ep_num=actual_ep, sb=sb_cached, anime_info=ep_anime_info)
                    series_lexicon = build_series_pronunciation_lexicon(
                        anime_title=anime_name,
                        anime_info=ep_anime_info,
                        beats=sb_cached.get("beats") or [],
                        existing_lexicon=series_lexicon,
                    )
                    save_series_lexicon(ep_work / "series_lexicon.json", series_lexicon)
                    _sync_active_draft(actual_ep)

                    rep.update(f"Đang đọc giọng Ngọc Huyền cho {ep_lbl} ({pos_idx}/{total_eps})...", step=4, percent=int(round(ep_lo + ep_span * 0.40)), ep_now=actual_ep, phase="rendering")

                    def report_edit(stage, done, total, _ep=actual_ep, _lbl=ep_lbl, _lo=ep_lo, _sp=ep_span):
                        if stage == "voice":
                            msg = f"Đã đọc {done}/{total} cụm lời cho {_lbl}."
                            fraction = 0.40 + 0.18 * done / max(1, total)
                        else:
                            msg = (f"Đã khớp hình với lời {done}/{total} đoạn của {_lbl}."
                                   if done else f"Đang dò chuyển cảnh và chia hình cho {total} đoạn lời.")
                            fraction = 0.59 + 0.20 * done / max(1, total)
                        rep.update(msg, step=4 if stage == "voice" else 5, percent=int(round(_lo + _sp * fraction)), ep_now=_ep, phase="rendering")

                    def shot_progress(done, total, _ep=actual_ep, _lbl=ep_lbl, _lo=ep_lo, _sp=ep_span):
                        message = (f"Đã xuất {done}/{total} cảnh Full HD 1080p của {_lbl}."
                                   if done < total else f"Đã xuất {total} cảnh {_lbl}. Đang ghép tiếng và đối chiếu hình gốc.")
                        rep.update(message, step=5, percent=int(round(_lo + _sp * (0.80 + 0.14 * done / max(1, total)))), ep_now=_ep, phase="rendering")

                    for _build_try in range(2):
                        try:
                            synth_voice(
                                actual_ep, sb_cached, ep_work, engine=args.voice, router=router, progress=report_edit,
                                series_lexicon=series_lexicon, anime_info=ep_anime_info,
                            )
                            t_sb_pre = ep_work / "storyboard_timed.json"
                            if (ep_work / "vision_excised.json").is_file() and t_sb_pre.is_file() and vpath.is_file():
                                try:
                                    pre_tsb = json.loads(t_sb_pre.read_text(encoding="utf-8"))
                                    pre_rep = apply_saved_vision_excisions(pre_tsb, vpath, t_sb_pre, orig_sb=sb_cached)
                                    if pre_rep:
                                        print(f"[QA_VISION_PRE_EXCISE ep{actual_ep:02d}] Đã tự áp dụng lại mốc cắt khung lỗi lượt trước ({', '.join(pre_rep[:4])}).", flush=True)
                                except Exception:
                                    pass
                            _sync_active_draft(actual_ep)

                            rep.update(f"Đang cắt ghép dựng hình Full HD 1080p (không phụ đề) {ep_lbl} ({pos_idx}/{total_eps})...", step=5, percent=int(round(ep_lo + ep_span * 0.80)), ep_now=actual_ep, phase="rendering")
                            render_episode(actual_ep, ep_work, ep_mp4, watermark=args.watermark, progress=shot_progress)
                            break
                        except LLMUnavailableError:
                            raise
                        except Exception as build_exc:
                            rep_scope = _classify_in_runner_repair_scope(build_exc)
                            rem_b = time_budget_sec - (time.monotonic() - run_start_mono)
                            if _build_try == 0 and rep_scope and rem_b > 1200.0:
                                cleaned_b = _clean_failed_episode_artifacts(ep_work, ep_mp4, reason=rep_scope)
                                msg_sh = (
                                    f"Tự sửa nhanh lỗi tạm ({rep_scope}) {ep_lbl} ngay trên máy (1/1) — "
                                    f"đã dọn {len(cleaned_b)} tệp trung gian lỗi, giữ nguyên kịch bản & tập đã xong."
                                )
                                print(f"[IN_RUNNER_SELF_HEAL ep{actual_ep:02d}] {msg_sh} | cause={_redact_public(str(build_exc)[:160])}", flush=True)
                                rep.update(msg_sh, step=4 if rep_scope == "audio" else 5, ep_now=actual_ep, phase="rendering")
                                if rep_scope == "audio":
                                    time.sleep(3.0)
                                continue
                            raise
                except LLMUnavailableError as llm_exc:
                    pause_for_ai(llm_exc)
                    break

                if hasattr(router, "get_episode_metrics"):
                    ep_m = {"ep": actual_ep, **router.get_episode_metrics(), **edition_info}
                    ep_metrics_list.append(ep_m)
                    rep.state["episode_metrics"] = ep_metrics_list[-24:]
                    try:
                        (ep_work / "ep_metrics.json").write_text(
                            json.dumps(ep_m, indent=2, ensure_ascii=False), encoding="utf-8",
                        )
                    except Exception:
                        pass

                rep.update(f"Đang chạy QA hình ảnh, âm thanh, giọng đọc & lời kể tập {actual_ep}...", step=6, percent=int(round(ep_lo + ep_span * 0.95)), ep_now=actual_ep, phase="qa")
                vis_aborted = False
                for vis_try in range(4):
                    try:
                        vision_qa_res = _checked_vision(router, ep_mp4, ep_work, out_dir / "qa_grids", actual_ep)
                        break
                    except VisionRejected as exc:
                        t_sb_v = ep_work / "storyboard_timed.json"
                        if vis_try < 3 and vpath.is_file() and t_sb_v.is_file():
                            try:
                                cur_tsb = json.loads(t_sb_v.read_text(encoding="utf-8"))
                                rep_pids = repair_vision_rejected_beats(
                                    cur_tsb,
                                    getattr(exc, "issues", None),
                                    vpath,
                                    t_sb_v,
                                    orig_sb=sb_cached,
                                    allow_safety_excise=True,
                                )
                            except Exception as vr_exc:
                                print(f"[QA_VISION_REPAIR_ERR ep{actual_ep:02d}] {type(vr_exc).__name__}: {vr_exc}", flush=True)
                                rep_pids = []
                            if rep_pids:
                                msg_vr = (
                                    f"Đang tự sửa khung lỗi Vision QA tập {actual_ep} (vòng {vis_try+1}/3, cụm "
                                    f"{', '.join(rep_pids[:4])}) và dựng lại Full HD 1080p..."
                                )
                                print(f"[QA_VISION_REPAIR ep{actual_ep:02d} ({vis_try+1}/3)] {msg_vr}", flush=True)
                                rep.update(msg_vr, step=6, ep_now=actual_ep, phase="qa")
                                _sync_active_draft(actual_ep)
                                def _vr_prog(done, total, _ep=actual_ep, _v=vis_try + 1):
                                    if done == 1 or done == total or done % 25 == 0:
                                        rep.update(f"Đang dựng lại tập {_ep} sau sửa Vision QA (vòng {_v}/3): {done}/{total} cảnh.", step=6, ep_now=_ep, phase="qa")
                                render_episode(actual_ep, ep_work, ep_mp4, watermark=args.watermark, progress=_vr_prog)
                                continue
                        elif vpath.is_file() and t_sb_v.is_file():
                            try:
                                cur_tsb = json.loads(t_sb_v.read_text(encoding="utf-8"))
                                repair_vision_rejected_beats(
                                    cur_tsb, getattr(exc, "issues", None), vpath, t_sb_v,
                                    orig_sb=sb_cached, allow_safety_excise=True,
                                )
                                _sync_active_draft(actual_ep)
                            except Exception as vr_exc:
                                print(f"[QA_VISION_REPAIR_ERR ep{actual_ep:02d}] final: {type(vr_exc).__name__}: {vr_exc}", flush=True)
                        pause_for_ai(LLMUnavailableError(str(exc), state="vision_rejected", retry_after_sec=300))
                        vis_aborted = True
                        break
                    except LLMUnavailableError as exc:
                        pause_for_ai(exc)
                        vis_aborted = True
                        break
                if vis_aborted:
                    break
                ep_durations_wall.append(time.monotonic() - ep_t0)

            # Real independent Audio/ASR + Visual + Narration + Vision QA BEFORE appending to done_eps!
            t_sb_p = ep_work / "storyboard_timed.json"
            t_sb = json.loads(t_sb_p.read_text(encoding="utf-8")) if t_sb_p.exists() else (sb_cached or {})
            qa_err_str = ""
            qa_full: dict = {"passed": False, "overall_status": "failed", "audio_state": "error", "visual_state": "error", "narration_state": "not_run", "vision_state": "not_run", "asr_ran": False, "asr_status": "not_run", "audio": {}, "visual": {}}
            nar_audit: dict = {"passed": True, "issues": []}
            ms_audit: dict = {"passed": True, "issues": [], "shot_count": 0, "seam_gaps": []}
            audit: dict = {"audio_analyzed": False, "note": "Chưa phân tích", "warnings": []}
            try:
                cached_qa_hit = _load_verified_cached_qa(ep_work, vision_qa_res, EDIT_VERSION) if already_built else None
                if cached_qa_hit is not None:
                    qa_full, nar_audit, audit = cached_qa_hit
                    ms_audit = qa_full.get("milestones") if isinstance(qa_full.get("milestones"), dict) else {"passed": True, "issues": [], "skipped": True}
                    print(f"[QA_CACHE_HIT ep{actual_ep:02d}] Khớp SHA-256 & Vision QA -> dùng lại kết quả QA đã xác minh.", flush=True)
                else:
                    ms_audit, ms_rerendered = _evaluate_episode_milestones(
                        t_sb,
                        already_built=already_built,
                        ep_work=ep_work,
                        ep_mp4=ep_mp4,
                        actual_ep=actual_ep,
                        watermark=args.watermark,
                        reference_beats=load_phrase_reference_beats(ep_work, t_sb),
                        render_fn=render_episode,
                    )
                    if ms_rerendered:
                        try:
                            vision_qa_res = _checked_vision(router, ep_mp4, ep_work, out_dir / "qa_grids", actual_ep)
                        except VisionRejected as exc:
                            raise LLMUnavailableError(str(exc), state="vision_rejected", retry_after_sec=300) from exc
                        t_sb = json.loads(t_sb_p.read_text(encoding="utf-8")) if t_sb_p.exists() else t_sb
                        _sync_active_draft(actual_ep)
                    audit = analyze_episode_audio(ep_mp4, t_sb, ep_work / "audio_audit.json")
                    nar_audit = audit_narration_quality(
                        t_sb, is_opening_ep=ep_is_opening, video_mp4=ep_mp4,
                        story_state=prev_story_state_for_ep if not ep_is_opening else None,
                    )
                    if not isinstance(nar_audit, dict) or type(nar_audit.get("passed")) is not bool:
                        raise ValueError("Thiếu kết quả kiểm tra lời kể.")
                    qa_full = run_full_qa(
                        ep_mp4, t_sb, ep_work / "frame_alignment.json",
                        run_asr="auto", narration_qa=nar_audit, vision_qa=vision_qa_res,
                    )
                    if not isinstance(qa_full, dict) or type(qa_full.get("passed")) is not bool:
                        raise ValueError("Thiếu kết quả kiểm tra chất lượng tập.")
                    # Targeted up to 2-pass pure-black excision / clean same-event neighbor swap if ONLY black_frame failed Visual QA
                    for blk_try in range(2):
                        if not (not already_built and qa_full.get("visual_state") == "failed"
                                and (qa_full.get("audio") or {}).get("passed") is True
                                and nar_audit.get("passed") is True
                                and str(qa_full.get("vision_state") or vision_qa_res.get("status") or "") == "passed"
                                and vpath.is_file()):
                            break
                        repaired_blk = repair_black_frame_beats(t_sb, qa_full, vpath, t_sb_p, orig_sb=sb_cached)
                        if not repaired_blk:
                            break
                        msg_br = (
                            f"Đang tự cắt bỏ khung đen nguồn tập {actual_ep} (vòng {blk_try+1}/2, cụm "
                            f"{', '.join(repaired_blk[:4])}) và dựng lại Full HD 1080p..."
                        )
                        print(f"[QA_BLACK_REPAIR ep{actual_ep:02d} ({blk_try+1}/2)] {msg_br}", flush=True)
                        rep.update(msg_br, step=6, ep_now=actual_ep, phase="qa")
                        _sync_active_draft(actual_ep)
                        def _br_prog(done, total, _ep=actual_ep, _b=blk_try + 1):
                            if done == 1 or done == total or done % 25 == 0:
                                rep.update(f"Đang dựng lại tập {_ep} sau cắt khung đen (vòng {_b}/2): {done}/{total} cảnh.", step=6, ep_now=_ep, phase="qa")
                        render_episode(actual_ep, ep_work, ep_mp4, watermark=args.watermark, progress=_br_prog)
                        try:
                            vision_qa_res = _checked_vision(router, ep_mp4, ep_work, out_dir / "qa_grids", actual_ep)
                        except VisionRejected as exc:
                            raise LLMUnavailableError(str(exc), state="vision_rejected", retry_after_sec=300) from exc
                        t_sb = json.loads(t_sb_p.read_text(encoding="utf-8")) if t_sb_p.exists() else t_sb
                        if t_sb.get("scene_edit_version") and t_sb.get("beats"):
                            ms_audit = audit_timeline_milestones(t_sb)
                        nar_audit = audit_narration_quality(
                            t_sb, is_opening_ep=ep_is_opening, video_mp4=ep_mp4,
                            story_state=prev_story_state_for_ep if not ep_is_opening else None,
                        )
                        if not isinstance(nar_audit, dict) or type(nar_audit.get("passed")) is not bool:
                            raise ValueError("Thiếu kết quả kiểm tra lời kể.")
                        qa_full = run_full_qa(
                            ep_mp4, t_sb, ep_work / "frame_alignment.json",
                            run_asr="auto", narration_qa=nar_audit, vision_qa=vision_qa_res,
                        )
                    # Targeted bounded single-phrase voice repair (max 2 rounds, <= 4 defective phrases) using SAME voice & lexicon
                    for asr_try in range(2):
                        defective = qa_full.get("defective_beats") or []
                        if not (not already_built and defective and len(defective) <= 4 and vpath.is_file()):
                            break
                        pids_preview = ", ".join(str(d.get("phrase_id") or d.get("beat_index")) for d in defective[:4])
                        print(
                            f"[QA_REPAIR ep{actual_ep:02d} ({asr_try+1}/2)] ASR phát hiện {len(defective)} câu lệch/thiếu "
                            f"({pids_preview}) — đọc lại riêng câu lỗi & căn lại hình...",
                            flush=True,
                        )
                        try:
                            repaired_pids = resynth_defective_phrases(
                                actual_ep, t_sb, ep_work, defective,
                                engine=args.voice, attempt=asr_try + 1, max_phrases=4,
                            )
                            if not repaired_pids:
                                break
                            _sync_active_draft(actual_ep)
                            render_episode(actual_ep, ep_work, ep_mp4, watermark=args.watermark)
                            vision_qa_res = _checked_vision(router, ep_mp4, ep_work, out_dir / "qa_grids", actual_ep)
                            t_sb = json.loads(t_sb_p.read_text(encoding="utf-8")) if t_sb_p.exists() else t_sb
                            if t_sb.get("scene_edit_version") and t_sb.get("beats"):
                                ms_audit = audit_timeline_milestones(t_sb)
                            audit = analyze_episode_audio(ep_mp4, t_sb, ep_work / "audio_audit.json")
                            nar_audit = audit_narration_quality(
                                t_sb, is_opening_ep=ep_is_opening, video_mp4=ep_mp4,
                                story_state=prev_story_state_for_ep if not ep_is_opening else None,
                            )
                            if not isinstance(nar_audit, dict) or type(nar_audit.get("passed")) is not bool:
                                raise ValueError("Thiếu kết quả kiểm tra lời kể.")
                            qa_full = run_full_qa(
                                ep_mp4, t_sb, ep_work / "frame_alignment.json",
                                run_asr="auto", narration_qa=nar_audit, vision_qa=vision_qa_res,
                            )
                        except VisionRejected as exc:
                            raise LLMUnavailableError(str(exc), state="vision_rejected", retry_after_sec=300) from exc
                        except LLMUnavailableError:
                            raise
                        except Exception as rep_exc:
                            raise RuntimeError("Không xác nhận được video sau khi sửa giọng.") from rep_exc

                    if not isinstance(qa_full, dict) or type(qa_full.get("passed")) is not bool:
                        raise ValueError("Thiếu kết quả kiểm tra sau khi sửa.")
                    qa_full["milestones"] = ms_audit
                    qa_full["narration"] = nar_audit
                    qa_full["vision"] = vision_qa_res
                    qa_full["video_sha256"] = str(vision_qa_res.get("video_sha256") or "")
                    qa_full["edit_version"] = EDIT_VERSION
                    qa_full["model"] = str(vision_qa_res.get("model") or PRODUCTION_MODEL)
                    (ep_work / "qa_report.json").write_text(json.dumps(qa_full, indent=2, ensure_ascii=False), encoding="utf-8")
            except LLMUnavailableError as exc:
                pause_for_ai(exc)
                break
            except Exception as qa_exc:
                qa_err_str = _redact_public(str(qa_exc)[:240])
                print(f"[QA_ERROR ep{actual_ep:02d}] Lỗi chạy QA: {qa_err_str}", flush=True)
                qa_full = {"passed": False, "error": qa_err_str}

            nar_ok = isinstance(nar_audit, dict) and nar_audit.get("passed") is True
            ms_ok = isinstance(ms_audit, dict) and ms_audit.get("passed") is True
            vis_st = str(qa_full.get("vision_state") or vision_qa_res.get("status") or "not_run")
            vis_failed = vis_st != "passed"
            ep_qa_passed = bool(qa_full.get("passed")) and nar_ok and ms_ok and not vis_failed and not qa_err_str
            ep_qa_status = "failed" if not ep_qa_passed else (
                "passed" if (qa_full.get("asr_ran") and vis_st == "passed") else "passed_partial"
            )
            qa_fail_reasons: list[str] = []
            if not ep_qa_passed:
                qa_fail_reasons = collect_qa_failure_reasons(qa_full)
                if not ms_ok:
                    for mi in (ms_audit.get("issues") or []):
                        md = str((mi.get("detail") if isinstance(mi, dict) else mi) or "").strip()
                        if md and md not in qa_fail_reasons:
                            qa_fail_reasons.append(md)
                if qa_err_str and qa_err_str not in qa_fail_reasons:
                    qa_fail_reasons.insert(0, qa_err_str)
                qa_fail_reasons = [_redact_public(r)[:180] for r in qa_fail_reasons[:6]]
                print(
                    f"[QA_FAIL_DETAIL ep{actual_ep:02d}] visual={qa_full.get('visual_state')} "
                    f"audio={qa_full.get('audio_state')} vision={vis_st} narration={nar_ok} milestones={ms_ok} | "
                    + ("; ".join(qa_fail_reasons) or "Không rõ chi tiết"),
                    flush=True,
                )
            qa_reports_all.append({
                "ep": actual_ep,
                "status": ep_qa_status,
                "passed": ep_qa_passed,
                "audio_state": qa_full.get("audio_state", "error"),
                "visual_state": qa_full.get("visual_state", "error"),
                "vision_state": vis_st,
                "asr_ran": bool(qa_full.get("asr_ran")),
                "asr_status": qa_full.get("asr_status", "not_run"),
                "narration_passed": nar_ok,
                "narration_issues": len(nar_audit.get("issues") or []),
                "issues": qa_fail_reasons,
                "error": qa_err_str or ("; ".join(qa_fail_reasons[:2]) if not ep_qa_passed else ""),
            })
            asr_ran_cnt = sum(1 for q in qa_reports_all if q["asr_ran"])
            rep.state["qa_summary"] = {
                "checked_eps": len(qa_reports_all),
                "all_passed": all(q["passed"] for q in qa_reports_all),
                "per_episode": [
                    {
                        "ep": q["ep"], "status": q["status"], "passed": q["passed"],
                        "audio_state": q["audio_state"], "visual_state": q["visual_state"],
                        "vision_state": q["vision_state"], "asr_status": q["asr_status"],
                        "narration_passed": q["narration_passed"],
                        **({"issues": q["issues"]} if q.get("issues") else {}),
                    }
                    for q in qa_reports_all
                ],
                "audio_state": "failed" if any(q["audio_state"] in ("failed", "error") for q in qa_reports_all) else ("issues" if any(q["audio_state"] == "issues" for q in qa_reports_all) else ("passed" if asr_ran_cnt == len(qa_reports_all) and asr_ran_cnt > 0 else ("passed_partial_asr" if asr_ran_cnt > 0 else "passed_no_asr"))),
                "visual_state": "failed" if any(q["visual_state"] in ("failed", "error") for q in qa_reports_all) else "passed",
                "vision_state": "failed" if any(q["vision_state"] == "failed" for q in qa_reports_all) else ("passed" if all(q["vision_state"] == "passed" for q in qa_reports_all) else ("error" if any(q["vision_state"] == "error" for q in qa_reports_all) else "skipped")),
                "asr_ran": asr_ran_cnt > 0,
                "asr_ran_eps": asr_ran_cnt,
                "asr_status": "issues" if any(q["asr_status"] == "issues" for q in qa_reports_all) else ("passed" if asr_ran_cnt == len(qa_reports_all) and asr_ran_cnt > 0 else ("partial" if asr_ran_cnt > 0 else "not_run")),
                "narration_passed": all(q["narration_passed"] for q in qa_reports_all),
                "last_error": qa_err_str or ("; ".join(qa_fail_reasons[:3]) if qa_fail_reasons else ""),
            }

            if pos_idx == 1:
                story_excerpt = " ".join(str(b.get("text") or "") for b in (t_sb.get("beats") or [])
                                         if float(b.get("audio_start") or 0) < 45)[:1150]

            if not ep_qa_passed and not already_built and vpath.is_file() and sb_cached and actual_ep not in in_runner_qa_repaired_eps:
                qa_rep_scope = _classify_in_runner_repair_scope(None, qa_full, ms_ok=ms_ok, nar_ok=nar_ok)
                rem_qa_b = time_budget_sec - (time.monotonic() - run_start_mono)
                if qa_rep_scope and rem_qa_b > 1200.0:
                    in_runner_qa_repaired_eps.add(actual_ep)
                    cleaned_q = _clean_failed_episode_artifacts(ep_work, ep_mp4, reason=qa_rep_scope)
                    msg_qsh = (
                        f"Tập {actual_ep} chưa đạt QA ({qa_rep_scope}) — tự dọn {len(cleaned_q)} tệp trung gian "
                        "và dựng lại sạch 1 lần ngay trên máy (giữ nguyên kịch bản & tập đã xong)..."
                    )
                    print(f"[IN_RUNNER_QA_REPAIR ep{actual_ep:02d}] {msg_qsh}", flush=True)
                    rep.update(msg_qsh, step=6, ep_now=actual_ep, phase="qa")
                    qa_rebuilt_aborted = False
                    try:
                        synth_voice(
                            actual_ep, sb_cached, ep_work, engine=args.voice, router=router,
                            series_lexicon=series_lexicon, anime_info=ep_anime_info,
                        )
                        render_episode(actual_ep, ep_work, ep_mp4, watermark=args.watermark)
                        vision_qa_res = _checked_vision(router, ep_mp4, ep_work, out_dir / "qa_grids", actual_ep)
                        t_sb = json.loads(t_sb_p.read_text(encoding="utf-8")) if t_sb_p.exists() else sb_cached
                        ms_audit, ms_rerendered_2 = _evaluate_episode_milestones(
                            t_sb,
                            already_built=False,
                            ep_work=ep_work,
                            ep_mp4=ep_mp4,
                            actual_ep=actual_ep,
                            watermark=args.watermark,
                            reference_beats=load_phrase_reference_beats(ep_work, t_sb),
                            render_fn=render_episode,
                        )
                        if ms_rerendered_2:
                            vision_qa_res = _checked_vision(router, ep_mp4, ep_work, out_dir / "qa_grids", actual_ep)
                            t_sb = json.loads(t_sb_p.read_text(encoding="utf-8")) if t_sb_p.exists() else t_sb
                        audit = analyze_episode_audio(ep_mp4, t_sb, ep_work / "audio_audit.json")
                        nar_audit = audit_narration_quality(
                            t_sb, is_opening_ep=ep_is_opening, video_mp4=ep_mp4,
                            story_state=prev_story_state_for_ep if not ep_is_opening else None,
                        )
                        qa_full = run_full_qa(
                            ep_mp4, t_sb, ep_work / "frame_alignment.json",
                            run_asr="auto", narration_qa=nar_audit, vision_qa=vision_qa_res,
                        )
                        qa_full["milestones"] = ms_audit
                        qa_full["narration"] = nar_audit
                        qa_full["vision"] = vision_qa_res
                        qa_full["video_sha256"] = str(vision_qa_res.get("video_sha256") or "")
                        qa_full["edit_version"] = EDIT_VERSION
                        qa_full["model"] = str(vision_qa_res.get("model") or PRODUCTION_MODEL)
                        (ep_work / "qa_report.json").write_text(json.dumps(qa_full, indent=2, ensure_ascii=False), encoding="utf-8")
                        qa_err_str = ""
                        nar_ok = isinstance(nar_audit, dict) and nar_audit.get("passed") is True
                        ms_ok = isinstance(ms_audit, dict) and ms_audit.get("passed") is True
                        vis_st = str(qa_full.get("vision_state") or vision_qa_res.get("status") or "not_run")
                        vis_failed = vis_st != "passed"
                        ep_qa_passed = bool(qa_full.get("passed")) and nar_ok and ms_ok and not vis_failed
                        ep_qa_status = "failed" if not ep_qa_passed else (
                            "passed" if (qa_full.get("asr_ran") and vis_st == "passed") else "passed_partial"
                        )
                        qa_fail_reasons = [] if ep_qa_passed else [_redact_public(r)[:180] for r in collect_qa_failure_reasons(qa_full)[:6]]
                        if qa_reports_all and qa_reports_all[-1].get("ep") == actual_ep:
                            qa_reports_all[-1] = {
                                "ep": actual_ep,
                                "status": ep_qa_status,
                                "passed": ep_qa_passed,
                                "audio_state": qa_full.get("audio_state", "error"),
                                "visual_state": qa_full.get("visual_state", "error"),
                                "vision_state": vis_st,
                                "asr_ran": bool(qa_full.get("asr_ran")),
                                "asr_status": qa_full.get("asr_status", "not_run"),
                                "narration_passed": nar_ok,
                                "narration_issues": len(nar_audit.get("issues") or []),
                                "issues": qa_fail_reasons,
                                "error": "; ".join(qa_fail_reasons[:2]) if not ep_qa_passed else "",
                            }
                            asr_ran_cnt = sum(1 for q in qa_reports_all if q["asr_ran"])
                            rep.state["qa_summary"]["all_passed"] = all(q["passed"] for q in qa_reports_all)
                            rep.state["qa_summary"]["per_episode"][-1] = {
                                "ep": actual_ep, "status": ep_qa_status, "passed": ep_qa_passed,
                                "audio_state": qa_full.get("audio_state", "error"),
                                "visual_state": qa_full.get("visual_state", "error"),
                                "vision_state": vis_st, "asr_status": qa_full.get("asr_status", "not_run"),
                                "narration_passed": nar_ok,
                                **({"issues": qa_fail_reasons} if qa_fail_reasons else {}),
                            }
                            rep.state["qa_summary"]["last_error"] = "; ".join(qa_fail_reasons[:3]) if qa_fail_reasons else ""
                        if ep_qa_passed:
                            print(f"[IN_RUNNER_QA_REPAIR ep{actual_ep:02d}] Đã tự sửa & vượt qua toàn bộ QA thành công ngay trên máy!", flush=True)
                    except VisionRejected as vr_exc2:
                        pause_for_ai(LLMUnavailableError(str(vr_exc2), state="vision_rejected", retry_after_sec=300))
                        qa_rebuilt_aborted = True
                    except LLMUnavailableError as llm_exc2:
                        pause_for_ai(llm_exc2)
                        qa_rebuilt_aborted = True
                    except Exception as qr_exc:
                        print(f"[IN_RUNNER_QA_REPAIR_ERR ep{actual_ep:02d}] {_redact_public(str(qr_exc)[:180])}", flush=True)
                    if qa_rebuilt_aborted:
                        break

            if not ep_qa_passed:
                _sync_active_draft(actual_ep)
                why_qa = f" ({'; '.join(qa_fail_reasons[:3])})" if qa_fail_reasons else ""
                raise ValueError(f"Tập {actual_ep} chưa đạt kiểm tra chất lượng{why_qa}. Giữ lại để xử lý trước khi ghép.")
            # Only append to done_eps_actual AFTER QA has finished running & recording its verdict!
            ep_mp4s.append(ep_mp4)
            done_eps_actual.append(actual_ep)
            rep.state["done_eps"] = sorted(valid_cached_eps.union(done_eps_actual))
            rep.state["completed_eps"] = len(rep.state["done_eps"])
            rep.state["newly_built_eps"] = len(ep_durations_wall)

            # Compute ETA strictly from newly rendered episodes (NEVER skew with 0s cached episodes!)
            rem_unbuilt = [e for e in found_eps if e not in rep.state["done_eps"] and e not in missing_eps]
            if ep_durations_wall:
                ordered_d = sorted(ep_durations_wall)
                med_s = ordered_d[len(ordered_d) // 2]
                rep.state["avg_ep_sec"] = round(med_s, 1)
                rep.state["eta_sec"] = int(round(len(rem_unbuilt) * med_s + 150)) if rem_unbuilt else 120
            else:
                rep.state["avg_ep_sec"] = None
                rep.state["eta_sec"] = None

            try:
                edit_report_path = ep_work / "edit_audit.json"
                if edit_report_path.is_file():
                    edit_report = json.loads(edit_report_path.read_text(encoding="utf-8"))
                else:
                    edit_report = audit_transformative_video(ep_mp4, float(t_sb.get("source_duration", 0)), t_sb)
                    if "warning" not in edit_report:
                        edit_report_path.write_text(json.dumps(edit_report, ensure_ascii=False), encoding="utf-8")
                beats_out = review_narration(t_sb)
                frame_check = ep_work / "frame_alignment.json"
                qa_warns = [(i.get("detail") or i.get("reason")) for i in (qa_full.get("audio", {}).get("issues") or []) + (qa_full.get("visual", {}).get("issues") or []) + (nar_audit.get("issues") or []) + (vision_qa_res.get("issues") or []) if isinstance(i, dict) and (i.get("detail") or i.get("reason"))]
                review_eps.append({
                    **({"frame_alignment": json.loads(frame_check.read_text(encoding="utf-8"))} if frame_check.is_file() else {}),
                    "ep": actual_ep,
                    "label": ep_lbl,
                    "duration_sec": round(float(t_sb.get("audio_duration") or beats_out[-1]["end"]) * 30) / 30 if beats_out else 0.0,
                    "has_video": False,
                    "audio_analyzed": bool(audit.get("audio_analyzed")),
                    "audio_note": audit.get("note") or "Chưa phân tích",
                    "asr_ran": bool(qa_full.get("asr_ran")),
                    "asr_status": qa_full.get("asr_status", "not_run"),
                    "vision_state": vis_st,
                    "qa_status": ep_qa_status,
                    "qa_passed": ep_qa_passed,
                    "warnings": (audit.get("warnings") or []) + qa_warns + (
                        [] if edit_report.get("passed") else [
                            edit_report.get("warning") or "Cần xem lại thời lượng, nhịp dựng và phần cuối lời kể."
                        ]
                    ),
                    "beats": beats_out,
                })
            except Exception as rev_exc:
                print(f"[REVIEW_META_WARN ep{actual_ep:02d}] Không tạo được review metadata: {rev_exc}", flush=True)

            # Sync verified episode + manifest into unified ckpt_dir after EVERY completed episode!
            sync_episode_to_ckpt(proj, ckpt_dir, actual_ep)
            _persist_checkpoint()
            rep.state["checkpoint_kind"] = "episodes"
            rep.state["checkpoint_local_ready"] = True
            rep.state["checkpoint_verified"] = not is_ci_runner
            rep.state["resumable"] = not is_ci_runner

            if args.cleanup_raw and vpath.is_file():
                vpath.unlink(missing_ok=True)
                (ep_work / "voice_master.wav").unlink(missing_ok=True)
                shutil.rmtree(ep_work / "tts", ignore_errors=True)
                shutil.rmtree(ep_work / "scene_evidence", ignore_errors=True)
                shutil.rmtree(ep_work / "sheets" / "_frames", ignore_errors=True)

        if checkpoint_paused:
            (proj / ".checkpoint_paused").write_text(f"{pause_status_code}\n", encoding="utf-8")
            (ckpt_dir / ".checkpoint_paused").write_text(f"{pause_status_code}\n", encoding="utf-8")
            (draft_dir / ".checkpoint_paused").write_text(f"{pause_status_code}\n", encoding="utf-8")
            print(json.dumps({
                "status": pause_status_code,
                "anime": anime_name,
                "done_eps": rep.state["done_eps"],
                "checkpoint_kind": rep.state.get("checkpoint_kind", "none"),
                "llm_state": rep.state.get("llm_state", ""),
                "retry_at_vn": rep.state.get("retry_at_vn", ""),
                **({"seasons": seasons_id_str, "season_range_label": season_range_label} if seasons_id_str else {}),
            }, ensure_ascii=False))
            return

        if not done_eps_actual or not ep_mp4s:
            raise RuntimeError(
                f"Không tải hoặc dựng được tập nào hợp lệ cho '{anime_name}' trong khoảng {ep_start}–{ep_end}."
            )

        # P1 integrity guard: NEVER assemble or upload a gapped video missing middle/aired episodes
        # (e.g. missing Ep 7 & 9 out of 1–12 due to transient Nyaa 429). Preserve all completed episodes
        # in checkpoint and trigger a clean retryable download_stall so Self-Heal fills ONLY missing eps!
        if rep.state.get("source_mode") == "search" and missing_eps:
            max_built = max(done_eps_actual)
            aired_lim = int(pre_info.get("aired_episodes") or series_total_eps or 0)
            gapped_missing = [
                m for m in missing_eps
                if m < max_built or (aired_lim > 0 and m <= aired_lim)
            ]
            if gapped_missing:
                _persist_checkpoint()
                raise RuntimeError(
                    f"Tải nguồn bị ngắt cho tập {', '.join(map(str, gapped_missing))} trong khoảng {ep_start}–{ep_end} "
                    f"— đã lưu an toàn {len(done_eps_actual)} tập hoàn chỉnh vào mốc lưu để tự tải bù, không ghép bản bị thiếu tập giữa chừng."
                )

        rep.update("Đang ghép video & thiết kế 3 phương án ảnh bìa chuyên nghiệp (chấm điện thoại 192×108)...", step=7, percent=91, ep_now=done_eps_actual[-1])
        aio = assemble_all_in_one(
            ep_mp4s, out_dir, slug,
            router=router, anime_title=anime_name, work_root=work_root, raw_dir=raw_dir,
            ep_start=done_eps_actual[0], ep_end=done_eps_actual[-1],
        )

        # NEVER claim "Trọn bộ" if any requested or series episode is missing!
        ep_range_str = _format_ep_ranges(done_eps_actual)
        if multi_plan and season_range_label:
            is_exact_full_range = bool(
                not missing_eps
                and multi_plan.get("all_finished")
                and done_eps_actual == list(range(1, series_total_eps + 1))
            )
            if is_exact_full_range:
                ep_label = f"Trọn bộ {season_range_label} ({len(done_eps_actual)} tập)"
            elif missing_eps:
                ep_label = f"{season_range_label} ({ep_range_str}, thiếu tập {', '.join(map(str, missing_eps))})"
            else:
                ep_label = f"{season_range_label} ({len(done_eps_actual)} tập)"
        else:
            is_exact_full_range = bool(
                not missing_eps
                and series_total_eps > 0
                and done_eps_actual == list(range(1, series_total_eps + 1))
                and pre_info.get("series_status") == "FINISHED"
            )
            ep_label = "Trọn bộ" if is_exact_full_range else (
                f"{ep_range_str} (thiếu tập {', '.join(map(str, missing_eps))})" if missing_eps else ep_range_str
            )
        rep.update("Đang viết tiêu đề & mô tả YouTube trung thực, cuốn hút...", step=7, percent=94)
        durations = aio.get("episode_durations") or []
        chapters = (
            [
                {
                    "ep": e,
                    "duration_sec": d,
                    **({"label": ep_plan_map[e]["label"]} if ep_plan_map and e in ep_plan_map else {}),
                }
                for e, d in zip(done_eps_actual, durations)
            ]
            if len(durations) == len(done_eps_actual) else []
        )
        yt_meta = build_youtube_metadata(router, anime_name, ep_label, story_excerpt, pre_info,
                                         packaging=aio.get("thumbnails_manifest"), chapters=chapters)
        ms_extra_meta = (
            {"seasons": seasons_id_str, "season_range_label": season_range_label}
            if seasons_id_str else {}
        )

        stage_dir = Path(args.stage_dir).resolve() if getattr(args, "stage_dir", "") else None
        if pub_mode == "preview":
            preview_dir = stage_dir or out_dir
            preview_dir.mkdir(parents=True, exist_ok=True)
            video_path = Path(aio["video"])
            thumb_path = Path(aio["thumbnail"])
            staged_video = preview_dir / video_path.name
            if preview_dir != out_dir:
                shutil.copy2(video_path, staged_video)
                if thumb_path.is_file():
                    shutil.copy2(thumb_path, preview_dir / thumb_path.name)
            # Remove any stale duplicate video.mp4 so artifact ZIP contains STRICTLY ONE MP4 copy!
            stale_dup = preview_dir / "video.mp4"
            if stale_dup.is_file() and stale_dup.resolve() != staged_video.resolve():
                stale_dup.unlink(missing_ok=True)
            preview = {
                "anime": anime_name, "episodes": done_eps_actual, "missing_eps": missing_eps,
                **ms_extra_meta,
                "video": staged_video.name, "thumbnail": thumb_path.name,
                "resolution": aio.get("resolution", "1920x1080"),
                "render_profile": aio.get("render_profile", "fhd1080p_crf18_v1"),
                "duration_sec": aio["duration_sec"], "metadata": yt_meta, "review": review_eps,
                "qa_summary": rep.state.get("qa_summary"),
            }
            (preview_dir / "preview_result.json").write_text(
                json.dumps(preview, indent=2, ensure_ascii=False) + "\n", encoding="utf-8",
            )
            rep.state["preview_artifact_verified"] = not is_ci_runner
            rep.update(
                "Đã dựng xong bản xem trước MP4 Full HD 1080p (không upload). Đang xác nhận đóng gói tệp tải về..."
                if is_ci_runner else "Đã dựng xong bản xem trước MP4 Full HD 1080p (không upload). Mở Thư viện để tải MP4.",
                step=7, percent=98 if is_ci_runner else 100, status="done", phase="done",
            )
            return

        # Mandatory pre-upload lease verification (blocks zombie runners from duplicate uploads!)
        if active_lease is not None:
            coord.verify_lease_owner(active_lease["lease_id"], owner_run_id, active_lease["fencing_token"])

        yt_url, yt_id, studio_url = "", "", ""
        verified_channel, verified_privacy, verified_publish_at = "", "", ""
        privacy_verified, channel_verified, was_rejected = False, False, False
        status_text = ""
        copyright_res: dict = {}
        up: dict = {}
        # Durable cross-retry / cross-machine build ID (NEVER includes owner_run_id!)
        upload_marker = stable_upload_marker(
            series_key, done_eps_actual,
            source_mode=rep.state["source_mode"], urls_sha=urls_sha, edit_version=EDIT_VERSION,
            seasons=seasons_id_str,
        )
        if remake_marker:
            if done_eps_actual != selected_eps or missing_eps:
                raise ValueError("Bản dựng lại chưa đủ tập. Không đăng bản thiếu.")
            upload_marker = remake_marker
        upload_state_file = ckpt_dir / f"upload_state_{upload_marker}.json"

        golden_scheduled = False
        scheduled_vn = ""
        if args.upload and pub_mode in ("private", "golden_hour"):
            try:
                up = upload_youtube_clean(
                    Path(aio["video"]), Path(aio["thumbnail"]),
                    yt_meta.get("title") or f"Tóm Tắt {anime_name} {ep_label}",
                    yt_meta.get("description") or "",
                    yt_meta.get("tags") or f"tóm tắt anime,{anime_name}",
                    on_progress=lambda m: rep.update(m, step=7, percent=96),
                    privacy=pub_mode,
                    golden_slot=golden_slot,
                    stage_dir=stage_dir,
                    upload_marker=upload_marker,
                    state_file=upload_state_file,
                )
            except Exception as up_exc:
                if stage_dir is not None and Path(aio["video"]).is_file() and not (stage_dir / "rescue_meta.json").is_file():
                    try:
                        stage_dir.mkdir(parents=True, exist_ok=True)
                        shutil.copy2(Path(aio["video"]), stage_dir / "video.mp4")
                        if Path(aio["thumbnail"]).is_file():
                            shutil.copy2(Path(aio["thumbnail"]), stage_dir / "thumbnail.jpg")
                        rescue_meta = {
                            "video": "video.mp4",
                            "anime": anime_name,
                            **ms_extra_meta,
                            "ep_start": done_eps_actual[0],
                            "ep_end": done_eps_actual[-1],
                            "episodes": done_eps_actual,
                            "missing_eps": missing_eps,
                            "upload_marker": upload_marker,
                            "title": yt_meta.get("title") or f"Tóm Tắt {anime_name} {ep_label}",
                            "duration_sec": aio.get("duration_sec", 0),
                            "publish_mode": pub_mode,
                            "upload_error": _redact_public(str(up_exc)[:600]),
                            "saved_at": datetime.now(timezone(timedelta(hours=7))).strftime("%H:%M %d/%m/%Y"),
                        }
                        (stage_dir / "rescue_meta.json").write_text(
                            json.dumps(rescue_meta, indent=2, ensure_ascii=False) + "\n", encoding="utf-8",
                        )
                    except Exception as r_exc:
                        print(f"[RESCUE_WARN] Không lưu được bản cứu hộ: {r_exc}", flush=True)
                rep.state["rescue_staged_local"] = bool(stage_dir and (stage_dir / "rescue_meta.json").is_file())
                raise

            yt_id = str(up.get("video_id") or "")
            yt_url = str(up.get("url") or (f"https://youtu.be/{yt_id}" if yt_id else ""))
            studio_url = str(up.get("studio_url") or (f"https://studio.youtube.com/video/{yt_id}/edit" if yt_id else ""))
            verified_channel = str(up.get("channel_title") or "")
            privacy_verified = bool(up.get("privacy_verified"))
            channel_verified = bool(up.get("channel_verified"))
            verified_privacy = str(up.get("privacyStatus") or "").lower() if privacy_verified else "unverified"
            verified_publish_at = str(up.get("publishAt") or "") if privacy_verified else ""
            golden_scheduled = bool(up.get("golden_hour_scheduled") and verified_publish_at)
            scheduled_vn = str(up.get("scheduled_vn") or "")
            if golden_scheduled:
                verified_privacy = "scheduled"
            copyright_res = up.get("copyright") or {}
            verdict = str(copyright_res.get("verdict") or "")
            was_rejected = bool(up.get("rejected") or verdict == "rejected")

            if was_rejected:
                add_copyright_blacklist(blacklist_file, anime_name, str(copyright_res.get("label") or "rejected"))
                verified_privacy = "rejected"
                status_text = f"YouTube từ chối bản tải lên ({copyright_res.get('label') or 'rejected'}) — đã giữ MP4 cứu hộ"
            elif verdict in ("region_blocked_all", "region_blocked_vn", "region_restricted"):
                add_copyright_blacklist(blacklist_file, anime_name, str(copyright_res.get("label") or verdict))
                if privacy_verified:
                    status_text = (
                        f"Đã giữ Riêng tư (không hẹn giờ vàng vì {copyright_res.get('label') or 'giới hạn vùng'}) — xem Studio"
                        if pub_mode == "golden_hour"
                        else f"Đã đăng Riêng tư ({copyright_res.get('label') or 'có cảnh báo YouTube'}) — xem Studio"
                    )
                else:
                    status_text = f"Đã tải lên (chưa xác minh lại chế độ hiển thị · {copyright_res.get('label') or verdict}) — xem Studio"
            elif golden_scheduled:
                status_text = f"Đã test Riêng tư sạch vùng → Hẹn giờ vàng {scheduled_vn or verified_publish_at} giờ VN"
            elif not privacy_verified:
                status_text = "Đã gửi video lên YouTube nhưng chưa đọc lại được chế độ Riêng tư — mở Studio xác minh"
            elif pub_mode == "golden_hour":
                skip_r = str(up.get("golden_hour_skip_reason") or "").strip()
                status_text = f"Đã đăng Riêng tư (chưa hẹn giờ vàng: {skip_r[:120]}) — xem Studio" if skip_r else "Đã đăng Riêng tư để test · Mở Studio để kiểm tra"
            else:
                status_text = "Đã đăng Riêng tư để test · Cần xem mục Kiểm tra trong Studio"

        # Check AniList & update tracked series with EXACT done_eps & contiguous done_up_to (NEVER mark published/full if rejected!)
        try:
            info = get_series_info(anime_name, anilist_id=pre_info.get("anilist_id"))
        except Exception:
            info = pre_info or {"total_episodes": 0, "series_status": "UNKNOWN"}

        t_entry: dict = {}
        clean_res: dict = {"cleaned": False, "reason": "Bỏ qua dọn tệp vì video bị YouTube từ chối."}
        if not was_rejected:
            if multi_plan and multi_plan.get("seasons"):
                done_set_g = set(done_eps_actual)
                miss_set_g = set(missing_eps)
                for s_row in multi_plan["seasons"]:
                    g_s = int(s_row.get("global_start") or 1)
                    g_e = int(s_row.get("global_end") or 0)
                    s_done_local = [ep_plan_map[g]["local_ep"] for g in range(g_s, g_e + 1) if g in done_set_g and g in ep_plan_map]
                    s_miss_local = [ep_plan_map[g]["local_ep"] for g in range(g_s, g_e + 1) if g in miss_set_g and g in ep_plan_map]
                    if not s_done_local:
                        continue
                    s_info = {
                        "anilist_id": s_row.get("anilist_id"),
                        "aliases": s_row.get("aliases") or [s_row.get("title") or anime_name],
                        "aired_episodes": int(s_row.get("aired_episodes") or len(s_done_local)),
                        "total_episodes": int(s_row.get("total_episodes") or 0),
                        "series_status": str(s_row.get("series_status") or "UNKNOWN"),
                    }
                    t_entry = _upsert_tracked(
                        tracked_file,
                        str(s_row.get("title") or anime_name),
                        str(s_row.get("search_name") or s_row.get("title") or anime_name),
                        s_done_local,
                        yt_url,
                        s_info,
                        cleaned_full=False,
                        missing_eps=s_miss_local,
                    )
                rec_check = {
                    "done_up_to": len(done_eps_actual),
                    "total_episodes": series_total_eps,
                    "series_status": "FINISHED" if multi_plan.get("all_finished") else "RELEASING",
                    "missing_eps": list(missing_eps),
                    "youtube_url": yt_url,
                    "video_path": aio["video"],
                }
                clean_res = cleanup_if_full_series(rec_check, proj_dir=proj, require_uploaded=bool(args.upload))
            else:
                t_entry = _upsert_tracked(
                    tracked_file,
                    anime_name,
                    search_name,
                    done_eps_actual,
                    yt_url,
                    info,
                    cleaned_full=False,
                    missing_eps=missing_eps,
                )
                rec_check = {
                    "done_up_to": int(t_entry.get("done_up_to") or 0),
                    "total_episodes": int(t_entry.get("total_episodes") or 0),
                    "series_status": str(t_entry.get("series_status") or "UNKNOWN"),
                    "missing_eps": list(t_entry.get("missing_eps") or []),
                    "youtube_url": yt_url,
                    "video_path": aio["video"],
                }
                clean_res = cleanup_if_full_series(rec_check, proj_dir=proj, require_uploaded=bool(args.upload))
                if clean_res["cleaned"]:
                    t_entry = _upsert_tracked(
                        tracked_file, anime_name, search_name, done_eps_actual, yt_url, info,
                        cleaned_full=True, missing_eps=missing_eps,
                    )

        sec = int(round(aio["duration_sec"]))
        mm, ss = divmod(sec, 60)
        hh, mm = divmod(mm, 60)
        dur_text = f"{hh} giờ {mm:02d} phút" if hh else f"{mm} phút {ss:02d} giây"
        vn_now = datetime.now(timezone(timedelta(hours=7)))
        vn_date = vn_now.strftime("%d/%m/%Y")
        if isinstance(copyright_res, dict) and copyright_res and not copyright_res.get("checked_text"):
            copyright_res["checked_text"] = vn_now.strftime("%H:%M %d/%m/%Y")

        review_id = f"{slug}_{rep.run_id or vn_now.strftime('%Y%m%d%H%M')}"
        has_review_pub = False
        if review_eps:
            has_review_pub = rep.publish_json(f"reviews/{review_id}.json", {
                "job_id": review_id,
                "anime": anime_name,
                **ms_extra_meta,
                "title": yt_meta.get("title") or f"Tóm Tắt {anime_name} {ep_label}",
                "ep_range": f"{season_range_label} ({ep_range_str})" if season_range_label else ep_range_str,
                "done_eps": done_eps_actual,
                "missing_eps": missing_eps,
                "youtube_url": yt_url,
                "youtube_id": yt_id,
                "studio_url": studio_url,
                "privacy": verified_privacy,
                "privacy_verified": privacy_verified,
                "publish_at": verified_publish_at,
                "scheduled_vn": scheduled_vn,
                "qa_summary": rep.state.get("qa_summary"),
                "episodes": review_eps,
            })

        history.insert(0, {
            "id": review_id,
            "review_id": review_id if has_review_pub else "",
            "anime": anime_name,
            "anilist_id": t_entry.get("anilist_id") or pre_info.get("anilist_id"),
            **ms_extra_meta,
            "title": yt_meta.get("title") or f"Tóm Tắt {anime_name} {ep_label}",
            "episodes": len(done_eps_actual),
            "done_eps": done_eps_actual,
            "missing_eps": missing_eps,
            "ep_range": f"{season_range_label} ({ep_range_str})" if season_range_label else ep_range_str,
            "done_up_to": len(done_eps_actual) if multi_plan else int(t_entry.get("done_up_to") or 0),
            "total_episodes": series_total_eps if multi_plan else t_entry.get("total_episodes", series_total_eps),
            "series_status": ("FINISHED" if multi_plan.get("all_finished") else "RELEASING") if multi_plan else t_entry.get("series_status", pre_info.get("series_status", "UNKNOWN")),
            "series_full": (bool(multi_plan.get("all_finished")) and not missing_eps) if multi_plan else (bool(t_entry.get("series_full")) and not was_rejected),
            "cleaned_full": bool(clean_res["cleaned"]),
            "duration_sec": aio.get("duration_sec", 0),
            "duration_text": dur_text,
            "copyright": copyright_res or None,
            "publish_mode": pub_mode,
            "privacy": verified_privacy,
            "privacy_verified": privacy_verified,
            "channel_verified": channel_verified,
            "publish_at": verified_publish_at,
            "scheduled_vn": scheduled_vn,
            "golden_hour_scheduled": golden_scheduled,
            "channel_title": verified_channel,
            "upload_marker": upload_marker,
            **edition_info,
            "youtube_url": yt_url,
            "youtube_id": yt_id,
            "studio_url": studio_url,
            "status": status_text,
            "created_at": vn_date,
        })
        history_file.write_text(json.dumps(history, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

        # Only stamp last_auto_date on actual auto_pick runs so manual/remake jobs never block scheduled auto-pick!
        if was_auto_pick:
            try:
                cfg_obj = json.loads(config_file.read_text(encoding="utf-8")) if config_file.exists() else {}
                cfg_obj["last_auto_date"] = vn_now.strftime("%Y-%m-%d")
                config_file.write_text(json.dumps(cfg_obj, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
            except Exception:
                pass

        if was_rejected:
            rep.state["rescue_staged_local"] = bool(stage_dir and (stage_dir / "rescue_meta.json").is_file())
            rep.update(
                f"YouTube đã từ chối bản tải lên {anime_name} ({ep_label}, ID: {yt_id}) — KHÔNG đánh dấu đã phát hành; MP4 cứu hộ đã được giữ lại.",
                step=7, percent=99, status="error", youtube_url=yt_url,
                error=status_text, error_summary=status_text,
            )
            print(json.dumps({"status": "rejected", "anime": anime_name, "youtube_id": yt_id, "studio_url": studio_url}, ensure_ascii=False))
            return

        if golden_scheduled:
            done_note = f"Hoàn thành {anime_name} ({ep_label}) — đã test Riêng tư & hẹn giờ vàng {scheduled_vn or verified_publish_at} giờ VN (ID: {yt_id})."
        elif privacy_verified:
            done_note = (
                f"Hoàn thành {anime_name} ({ep_label}) — {status_text} (ID: {yt_id})."
                if pub_mode == "golden_hour"
                else f"Hoàn thành {anime_name} ({ep_label}) — đã đăng Riêng tư (ID: {yt_id}). Chủ kênh mở YouTube Studio kiểm tra trước khi tự quyết định phát hành."
            )
        else:
            done_note = f"Hoàn thành dựng {anime_name} ({ep_label}) — đã gửi video (ID: {yt_id}) nhưng chưa đọc lại được trạng thái Riêng tư; mở YouTube Studio kiểm tra ngay."
        if clean_res["cleaned"]:
            done_note += f" {clean_res['reason']}"
        rep.update(done_note, step=7, percent=100, status="done", youtube_url=yt_url)
        print(json.dumps({
            "anime": anime_name, "done_eps": done_eps_actual, "missing_eps": missing_eps,
            "youtube_id": yt_id, "youtube_url": yt_url, "studio_url": studio_url,
            "publish_mode": pub_mode, "privacy": verified_privacy, "privacy_verified": privacy_verified,
            "publish_at": verified_publish_at, "scheduled_vn": scheduled_vn, "channel": verified_channel,
        }, indent=2, ensure_ascii=False))
        return
    except Exception as exc:
        try:
            if "cur_ep_working" in locals() and cur_ep_working is not None and "_sync_active_draft" in locals():
                _sync_active_draft(cur_ep_working)
        except Exception:
            pass
        raw_err = _redact_public(str(exc).strip()[:1600])
        step_nm = rep.state.get("step_name") or ""
        friendly = humanize_error_vi(raw_err, step_nm)
        if rep.state.get("rescue_staged_local"):
            friendly += " (Video Full HD 1080p đã được giữ lại cục bộ để đóng gói cứu hộ.)"
        extra_err: dict[str, Any] = {}
        try:
            from video_profile import FrameExtractError as _FEE
            from self_heal import classify_error as _clf_err
            if isinstance(exc, _FEE):
                extra_err = {
                    "error_class": "frame_extract",
                    "failed_ep": int(exc.episode or 0) or None,
                    "failed_timestamp": round(float(exc.timestamp), 3) if exc.timestamp is not None else None,
                    "failed_source": _redact_public(str(exc.source_name or "")),
                    "ffmpeg_stderr": _redact_public(str(exc.ffmpeg_stderr or "")[:400]),
                }
            elif _clf_err(raw_err).get("code") == "frame_extract":
                extra_err["error_class"] = "frame_extract"
                ep_m = re.search(r"(?:ep|tập\s*)0*(\d+)", raw_err, re.I)
                if ep_m:
                    extra_err["failed_ep"] = int(ep_m.group(1))
                ts_m = re.search(r"-ss['\",\s]+([0-9]+(?:\.[0-9]+)?)", raw_err)
                if not ts_m:
                    ts_m = re.search(r"mốc\s*([0-9]+(?:\.[0-9]+)?)s", raw_err)
                if ts_m:
                    extra_err["failed_timestamp"] = round(float(ts_m.group(1)), 3)
            else:
                clf_code = str(_clf_err(raw_err, status_data=rep.state).get("code") or "")
                if clf_code in ("scene_match", "visual_qa", "audio_qa", "storyboard_short", "source_missing", "disk_space"):
                    extra_err["error_class"] = clf_code
        except Exception:
            pass
        rep.update(friendly, status="error", phase="error", error=friendly, error_summary=friendly, error_detail=raw_err, **extra_err)
        raise
    finally:
        lease_hb_stop.set()
        with lease_hb_lock:
            fin_lease = active_lease
            active_lease = None
        if fin_lease is not None:
            try:
                coord.release_lease(
                    fin_lease["lease_id"],
                    owner_run_id,
                    fencing_token=fin_lease["fencing_token"],
                )
            except Exception as rel_exc:
                print(f"[QUEUE_RELEASE_WARN] {rel_exc}", flush=True)


def cmd_check_copyright(args: argparse.Namespace) -> None:
    """Re-check YouTube processing & region status of an existing video and update done_history.json."""
    from datetime import datetime, timedelta, timezone

    vid = str(args.video_id or "").strip()
    if not vid:
        raise ValueError("Thiếu video_id YouTube cần kiểm tra.")
    history_file = Path(args.history).resolve()
    history: list[dict] = json.loads(history_file.read_text(encoding="utf-8")) if history_file.exists() else []
    res = check_copyright_youtube(vid, wait_s=int(args.wait_s))
    vn_now = datetime.now(timezone(timedelta(hours=7)))
    res["checked_text"] = vn_now.strftime("%H:%M %d/%m/%Y")
    updated = False
    for item in history:
        y_id = str(item.get("youtube_id") or "")
        y_u = str(item.get("youtube_url") or "")
        if y_id == vid or vid in y_u:
            item["copyright"] = res
            item["youtube_id"] = vid
            item["studio_url"] = res.get("studio_url") or f"https://studio.youtube.com/video/{vid}/edit"
            if res.get("privacy"):
                item["privacy"] = res["privacy"]
            if res.get("publish_at") is not None:
                item["publish_at"] = res.get("publish_at") or ""
            updated = True
    if updated:
        history_file.write_text(json.dumps(history, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({"video_id": vid, "updated_history": updated, "copyright": res}, indent=2, ensure_ascii=False))


def cmd_confirm_artifacts(args: argparse.Namespace) -> None:
    """Post-upload/save confirmation: ONLY mark preview, rescue, or checkpoint resumable AFTER GitHub confirms them."""
    import os
    from datetime import datetime, timedelta, timezone
    from job_coordinator import CASConflictError, GitHubCASStore

    def _as_bool(v: str) -> bool:
        return str(v or "").strip().lower() in ("1", "true", "yes", "success")

    preview_ok = _as_bool(args.preview_uploaded)
    rescue_ok = _as_bool(args.rescue_uploaded)
    cache_ok = _as_bool(args.cache_saved)
    draft_ok = _as_bool(getattr(args, "draft_cache_saved", "false"))
    run_id = str(args.run_id or os.environ.get("GITHUB_RUN_ID", "")).strip()
    cache_key = str(args.cache_key or "").strip()
    draft_key = str(getattr(args, "draft_cache_key", "") or "").strip()
    stage_dir = Path(args.stage_dir).resolve() if args.stage_dir else None
    pending_file = Path(args.pending).resolve() if args.pending else None
    status_file = str(args.status_file or "s2_status.json").strip()
    vn_now = datetime.now(timezone(timedelta(hours=7)))
    expires_vn = (vn_now + timedelta(days=4)).strftime("%H:%M %d/%m/%Y")

    # 1. Record verified preview / rescue artifact in pending_publish.json ONLY after upload succeeded
    if pending_file and stage_dir and (preview_ok or rescue_ok):
        items = _load_json_list(pending_file)
        if preview_ok and (stage_dir / "preview_result.json").is_file():
            try:
                pm = json.loads((stage_dir / "preview_result.json").read_text(encoding="utf-8"))
                art_name = str(args.preview_artifact or f"akame-preview-{run_id}")
                rec_id = f"preview_{run_id or int(vn_now.timestamp())}"
                eps = [int(e) for e in (pm.get("episodes") or []) if int(e) >= 1]
                entry = {
                    "id": rec_id,
                    "kind": "preview",
                    "anime": str(pm.get("anime") or ""),
                    "title": str((pm.get("metadata") or {}).get("title") or f"Tóm Tắt {pm.get('anime') or ''}"),
                    "episodes": eps,
                    "ep_range": _format_ep_ranges(eps) if eps else "",
                    "missing_eps": list(pm.get("missing_eps") or []),
                    "duration_sec": float(pm.get("duration_sec") or 0.0),
                    "video": str(pm.get("video") or "video.mp4"),
                    "artifact_name": art_name,
                    "artifact_verified": True,
                    "run_id": run_id,
                    "publish_mode": "preview",
                    "status": "preview_ready",
                    "created_at": vn_now.strftime("%H:%M %d/%m/%Y"),
                    "expires_at": expires_vn,
                    "retention_days": 4,
                    "qa_summary": pm.get("qa_summary"),
                }
                items = [it for it in items if str(it.get("id") or "") != rec_id]
                items.insert(0, entry)
            except Exception as exc:
                print(f"[CONFIRM_PREVIEW_WARN] {exc}", flush=True)
        if rescue_ok and (stage_dir / "rescue_meta.json").is_file():
            try:
                rm = json.loads((stage_dir / "rescue_meta.json").read_text(encoding="utf-8"))
                art_name = str(args.rescue_artifact or f"akame-rescue-{run_id}")
                rec_id = f"rescue_{run_id or int(vn_now.timestamp())}"
                eps = [int(e) for e in (rm.get("episodes") or []) if int(e) >= 1]
                entry = {
                    "id": rec_id,
                    "kind": "rescue",
                    "anime": str(rm.get("anime") or ""),
                    "title": str(rm.get("title") or f"Bản cứu hộ {rm.get('anime') or ''}"),
                    "episodes": eps,
                    "ep_range": _format_ep_ranges(eps) if eps else "",
                    "missing_eps": list(rm.get("missing_eps") or []),
                    "duration_sec": float(rm.get("duration_sec") or 0.0),
                    "video": str(rm.get("video") or "video.mp4"),
                    "artifact_name": art_name,
                    "artifact_verified": True,
                    "run_id": run_id,
                    "publish_mode": "private",
                    "upload_error": _redact_public(str(rm.get("upload_error") or "")[:300]),
                    "status": "rescue_ready",
                    "created_at": vn_now.strftime("%H:%M %d/%m/%Y"),
                    "expires_at": expires_vn,
                    "retention_days": 4,
                }
                items = [it for it in items if str(it.get("id") or "") != rec_id]
                items.insert(0, entry)
            except Exception as exc:
                print(f"[CONFIRM_RESCUE_WARN] {exc}", flush=True)
        pending_file.write_text(json.dumps(items[:40], indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    # 2. Patch s1_status.json / s2_status.json on s2-status branch ONLY with verified upload/cache facts
    repo = os.environ.get("GITHUB_REPOSITORY", "").strip()
    token = os.environ.get("GITHUB_TOKEN", "").strip()
    confirmed_cache = False
    confirmed_draft = False
    updated_status = False
    if repo and token:
        if status_file not in ("s1_status.json", "s2_status.json") or not run_id:
            raise ValueError("Thiếu mã lượt chạy hoặc sai tệp trạng thái máy chủ.")
        store = GitHubCASStore(repo, token, branch="s2-status", rel_path=status_file)
        for attempt in range(3):
            cur, sha = store.read()
            if (not sha or str(cur.get("run_id") or "") != run_id
                    or str(cur.get("run_attempt") or "1") != os.environ.get("GITHUB_RUN_ATTEMPT", "1")):
                print("[CONFIRM] Bỏ qua vì không còn đúng lượt chạy.", flush=True)
                break
            verified = False
            draft_verified = False
            cur["preview_artifact_verified"] = bool(preview_ok)
            if preview_ok:
                cur["preview_artifact_name"] = str(args.preview_artifact or f"akame-preview-{run_id}")
                cur["preview_expires_at"] = expires_vn
                if str(cur.get("publish_mode") or "") == "preview" and str(cur.get("status") or "") == "done":
                    cur["percent"] = 100
                    cur["message"] = "Đã dựng xong và đóng gói bản xem trước MP4 (không upload). Mở Thư viện để tải MP4."
            cur["rescue_artifact_verified"] = bool(rescue_ok)
            if rescue_ok:
                cur["rescue_artifact_name"] = str(args.rescue_artifact or f"akame-rescue-{run_id}")
                cur["rescue_expires_at"] = expires_vn
            if str(cur.get("status") or "") in ("error", "checkpoint_paused", "waiting_llm"):
                if cur.get("checkpoint_local_ready") or cache_ok or cur.get("draft_local_ready") or draft_ok:
                    done_n = int(cur.get("completed_eps") or len(cur.get("done_eps") or []) or 0)
                    verified = bool(done_n > 0 and cache_ok and cache_key and cache_key == cur.get("cache_key"))
                    draft_verified = bool(draft_ok and draft_key and draft_key == cur.get("draft_cache_key"))
                    cur["checkpoint_verified"] = cur["resumable"] = verified
                    cur["draft_cache_saved"] = draft_verified
                    cur["checkpoint_kind"] = "episodes" if verified else ("draft_only" if draft_verified else "none")
                    if verified:
                        label = f"Đã xác nhận lưu {done_n} tập hoàn chỉnh trên máy chủ."
                    elif draft_verified:
                        label = "Chỉ lưu bản nháp (0 tập hoàn chỉnh) trên máy chủ."
                    else:
                        label = "Chưa xác nhận được bản lưu trên máy chủ."
                    cur["message"] = str(cur.get("message") or "").split(" • Mốc lưu")[0] + " • Mốc lưu — " + label
            cur["updated_at"] = vn_now.strftime("%H:%M %d/%m/%Y")
            cur["updated_ts"] = round(vn_now.timestamp(), 1)
            try:
                store.cas_write(cur, sha, message=f"confirm-artifacts {status_file} run {run_id}")
                confirmed_cache = verified
                confirmed_draft = draft_verified
                updated_status = True
                try:
                    from checkpoint_utils import record_run_outcome
                    st_code = str(cur.get("status") or "error")
                    pm_code = str(cur.get("publish_mode") or "private")
                    if st_code == "done":
                        oc_code = "completed_preview" if pm_code == "preview" else "completed_published"
                    else:
                        oc_code = st_code
                    record_run_outcome(
                        run_id=run_id,
                        run_attempt=str(cur.get("run_attempt") or os.environ.get("GITHUB_RUN_ATTEMPT", "1")),
                        server_id="s1" if "s1" in status_file else "s2",
                        anime=str(cur.get("anime") or ""),
                        publish_mode=pm_code,
                        outcome=oc_code,
                        summary=str(cur.get("error_summary") or cur.get("message") or ""),
                        done_eps=list(cur.get("done_eps") or []),
                        total_eps=int(cur.get("total_eps") or 0),
                        artifact_verified=bool(preview_ok or rescue_ok),
                        checkpoint_verified=bool(verified),
                        repo=repo,
                        token=token,
                    )
                except Exception:
                    pass
                break
            except CASConflictError:
                if attempt == 2:
                    raise

    print(json.dumps({
        "preview_artifact_verified": preview_ok,
        "rescue_artifact_verified": rescue_ok,
        "checkpoint_cache_saved": confirmed_cache,
        "draft_cache_saved": confirmed_draft,
        "status_updated": updated_status,
        "cache_key": cache_key,
        "draft_cache_key": draft_key,
    }, ensure_ascii=False), flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description="Zero-Cost Autonomous Anime Agent (0 VND forever)")
    sub = ap.add_subparsers(dest="cmd", required=True)

    sub.add_parser("doctor").set_defaults(func=cmd_doctor)

    p_tr = sub.add_parser("trending")
    p_tr.add_argument("--limit", type=int, default=10)
    p_tr.set_defaults(func=cmd_trending)

    p_s = sub.add_parser("search")
    p_s.add_argument("query")
    p_s.add_argument("--limit", type=int, default=8)
    p_s.set_defaults(func=cmd_search)

    p_f = sub.add_parser("find")
    p_f.add_argument("query")
    p_f.add_argument("--ep", type=int, default=None)
    p_f.add_argument("--limit", type=int, default=8)
    p_f.set_defaults(func=cmd_find)

    p_dl = sub.add_parser("download")
    p_dl.add_argument("target", help="Tên anime, link Gofile, link web yt-dlp, hoặc magnet")
    p_dl.add_argument("--eps", default="1-8")
    p_dl.add_argument("--out", default="./downloads")
    p_dl.set_defaults(func=cmd_download)

    p_run = sub.add_parser("run")
    p_run.add_argument("anime", help="Tên bộ anime")
    p_run.add_argument("--eps", default="1-8")
    p_run.add_argument("--raw-dir", default=None, help="Dùng thư mục video có sẵn")
    p_run.add_argument("--urls", nargs="+", default=None, help="Danh sách link Gofile/web từng tập")
    p_run.add_argument("--lang", default=None, help="Mã ngôn ngữ thoại gốc nếu dùng Whisper (ja/ko/zh)")
    p_run.add_argument("--voice", choices=["auto", "nh40", "edge"], default="auto")
    p_run.add_argument("--watermark", default="akame review")
    p_run.add_argument("--workdir", default=None)
    p_run.add_argument("--upload", action="store_true", help="Đăng 1 bản Riêng tư lên YouTube để chủ kênh duyệt trong Studio")
    p_run.add_argument("--schedule-vn", default=None, help="(Đã tắt tự công khai theo chính sách chỉ đăng riêng tư)")
    p_run.set_defaults(func=cmd_run)

    p_gate = sub.add_parser("check-gate")
    p_gate.add_argument("--config", default=str(Path(__file__).resolve().parent / "studio_config.json"))
    p_gate.add_argument("--tracked", default=str(Path(__file__).resolve().parent / "tracked_series.json"))
    p_gate.add_argument("--only-new-eps", action="store_true")
    p_gate.set_defaults(func=cmd_check_gate)

    p_cr = sub.add_parser("check-copyright")
    p_cr.add_argument("--video-id", required=True)
    p_cr.add_argument("--history", default=str(Path(__file__).resolve().parent / "done_history.json"))
    p_cr.add_argument("--wait-s", type=int, default=0)
    p_cr.set_defaults(func=cmd_check_copyright)

    p_ca = sub.add_parser("confirm-artifacts")
    p_ca.add_argument("--status-file", default="s2_status.json")
    p_ca.add_argument("--stage-dir", default="")
    p_ca.add_argument("--pending", default=str(Path(__file__).resolve().parent / "pending_publish.json"))
    p_ca.add_argument("--run-id", default="")
    p_ca.add_argument("--preview-uploaded", default="false")
    p_ca.add_argument("--preview-artifact", default="")
    p_ca.add_argument("--rescue-uploaded", default="false")
    p_ca.add_argument("--rescue-artifact", default="")
    p_ca.add_argument("--cache-saved", default="false")
    p_ca.add_argument("--cache-key", default="")
    p_ca.add_argument("--draft-cache-saved", default="false")
    p_ca.add_argument("--draft-cache-key", default="")
    p_ca.set_defaults(func=cmd_confirm_artifacts)

    p_auto = sub.add_parser("auto")
    p_auto.add_argument("--anime", default="", help="Để trống để tự chọn phim hot chưa làm")
    p_auto.add_argument("--ep-start", type=int, default=1)
    p_auto.add_argument("--ep-end", type=int, default=0, help="0 = tự động làm toàn bộ tập đã ra")
    p_auto.add_argument("--seasons", default="", help="Gộp nhiều phần liền mạch thành 1 video: '' | 'from_s1' | 'all' | 'id1,id2,...'")
    p_auto.add_argument("--urls", default="", help="Mỗi dòng 1 link nếu muốn dán sẵn")
    p_auto.add_argument("--voice", choices=["auto", "nh40", "edge"], default="auto")
    p_auto.add_argument("--watermark", default="akame review")
    p_auto.add_argument("--workdir", default=None)
    p_auto.add_argument("--ckpt-dir", default="", help="Thư mục checkpoint tập hoàn chỉnh (dùng chung cho actions/cache restore & save)")
    p_auto.add_argument("--draft-dir", default="", help="Thư mục bản nháp cục bộ tách biệt (0 tập không làm bẩn cache tập hoàn chỉnh)")
    p_auto.add_argument("--status-file", default="s2_status.json", help="Tên tệp trạng thái trên nhánh s2-status")
    p_auto.add_argument("--history", default=str(Path(__file__).resolve().parent / "done_history.json"))
    p_auto.add_argument("--tracked", default=str(Path(__file__).resolve().parent / "tracked_series.json"))
    p_auto.add_argument("--blacklist", default=str(Path(__file__).resolve().parent / "copyright_blacklist.json"))
    p_auto.add_argument("--config", default=str(Path(__file__).resolve().parent / "studio_config.json"))
    p_auto.add_argument("--pending", default=str(Path(__file__).resolve().parent / "pending_publish.json"))
    p_auto.add_argument("--stage-dir", default="", help="Thư mục lưu bản xem trước / gói cứu hộ MP4")
    p_auto.add_argument("--golden-slot", default="", help="(Chính sách mới: chỉ đăng riêng tư để test)")
    p_auto.add_argument("--check-new-eps", action="store_true", help="Chỉ tự tìm tập mới cho các bộ đang theo dõi")
    p_auto.add_argument("--upload", action="store_true")
    p_auto.add_argument("--publish-mode", choices=["golden_hour", "public", "private", "preview"], default="private")
    p_auto.add_argument("--no-test-copyright", action="store_true", help="(Giữ tương thích tham số cũ)")
    p_auto.add_argument("--cleanup-raw", action="store_true", help="Xóa file thô sau khi dựng xong từng tập để tránh đầy ổ đĩa")
    p_auto.add_argument("--repair-failed-ep", action="store_true", help="Tự dọn bản nháp lỗi của riêng tập đang kẹt QA để dựng lại sạch")
    p_auto.add_argument("--time-budget-min", type=int, default=280, help="Ngân sách thời gian (phút) trước khi tự lưu checkpoint an toàn")
    p_auto.set_defaults(func=cmd_auto)

    args = ap.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
