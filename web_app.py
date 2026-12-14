#!/usr/bin/env python3
"""
Web điều khiển 100% tự động cho Agent Tóm Tắt Anime (0 đồng).
Mọi nhãn hiển thị & tiến độ đều dùng tiếng Việt đời thường, dễ hiểu.
"""
from __future__ import annotations

import json
import os
import re
import shutil
import threading
import time
import uuid
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from anime_finder import (
    auto_download_episodes,
    download_web_url,
    find_new_episode_batch,
    find_nyaa,
    get_series_info,
    pick_best_hot_anime,
    search_anime,
    trending_anime,
)
from llm_router import FreeLLMRouter
from recap_agent import (
    NH40_ROOT,
    STUDIO_ROOT,
    YT_UPLOADER,
    ai_vision_qa,
    assemble_all_in_one,
    build_qa_grids,
    check_copyright_youtube,
    cleanup_if_full_series,
    generate_episode_storyboard,
    render_episode,
    synth_voice,
    upload_youtube_clean,
)

BASE_DIR = Path(__file__).resolve().parent
WEB_DIR = BASE_DIR / "web"
STATE_FILE = Path(os.environ.get("STATE_DIR", str(BASE_DIR))) / "web_state.json"
TRACKED_FILE = BASE_DIR / "tracked_series.json"
JOBS_ROOT = Path(os.environ.get("JOBS_ROOT", str(Path.home() / "anime-agent-jobs")))
TZ_VN = timezone(timedelta(hours=7))

STEPS_VI = [
    "Tìm & tải phim về",
    "Đọc lời thoại gốc",
    "Xem cảnh & viết lời kể",
    "Đọc giọng Ngọc Huyền",
    "Cắt ghép dựng video",
    "Tự kiểm tra lại video",
    "Ghép đầy đủ & đăng YouTube",
]


def _now_vn() -> datetime:
    return datetime.now(TZ_VN)


def _now_str() -> str:
    return _now_vn().strftime("%H:%M %d/%m/%Y")


def _slug(s: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", s.lower()).strip("_") or "anime_recap"


def _fmt_duration(sec: float) -> str:
    m, s = divmod(int(round(sec)), 60)
    h, m = divmod(m, 60)
    if h:
        return f"{h} giờ {m:02d} phút"
    return f"{m} phút {s:02d} giây"


def _next_schedule_vn(post_time: str) -> str | None:
    """Convert '09:00' / '12:00' / '19:30' to next VN timestamp 'YYYY-MM-DD HH:MM', or None for 'now'."""
    if not post_time or post_time == "now":
        return None
    m = re.match(r"^(\d{1,2}):(\d{2})$", post_time.strip())
    if not m:
        return None
    hh, mm = int(m.group(1)), int(m.group(2))
    now = _now_vn()
    target = now.replace(hour=hh, minute=mm, second=0, microsecond=0)
    if target <= now + timedelta(minutes=2):
        target += timedelta(days=1)
    return target.strftime("%Y-%m-%d %H:%M")


def _default_state() -> dict[str, Any]:
    completed: list[dict[str, Any]] = []
    tm_vid = Path("/home/antigravity/anime-project-3/out/terror_man_ep1_8_all_in_one.mp4")
    tm_thumb = Path("/home/antigravity/anime-project-3/out/thumbnail.jpg")
    completed.append({
        "id": "terror_man_ep1_8",
        "anime": "Terror Man",
        "title": "Thanh Niên Có Đôi Mắt Nhìn Thấy Tương Lai Thảm Họa | Tóm Tắt Anime Full",
        "episodes": 8,
        "done_up_to": 8,
        "total_episodes": 8,
        "series_status": "FINISHED",
        "series_full": True,
        "cleaned_full": not tm_vid.exists(),
        "duration_sec": 3186,
        "duration_text": "53 phút 06 giây",
        "video_path": str(tm_vid) if tm_vid.exists() else "",
        "thumb_path": str(tm_thumb) if tm_thumb.exists() else "",
        "youtube_url": "https://youtu.be/5XVqflbdlHg",
        "youtube_id": "5XVqflbdlHg",
        "status": "Đã đăng YouTube (tắt thông báo)",
        "created_at": "13/12/2026",
        "description": "",
        "tags": "",
    })
    return {
        "settings": {
            "auto_pick_mode": False,
            "auto_follow_new_eps": True,
            "auto_clean_full": True,
            "auto_upload": True,
            "repeat_daily": os.environ.get("AUTO_DAILY", "0") == "1",
            "ep_count": 8,
            "post_time": "now",
            "watermark": "akame review",
        },
        "last_daily_date": "",
        "completed": completed,
        "last_job": None,
    }


class AutoAnimeEngine:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None
        self._hot_cache: tuple[float, list[dict[str, Any]]] = (0.0, [])
        self._last_new_ep_check: float = 0.0
        self.state = self._load_state()
        self.active_job: dict[str, Any] | None = None
        self._daily_thread = threading.Thread(target=self._daily_loop, daemon=True)
        self._daily_thread.start()

    def _load_tracked(self) -> list[dict[str, Any]]:
        if TRACKED_FILE.exists():
            try:
                data = json.loads(TRACKED_FILE.read_text(encoding="utf-8"))
                if isinstance(data, list):
                    return data
            except Exception:
                pass
        return []

    def _save_tracked(self, items: list[dict[str, Any]]) -> None:
        TRACKED_FILE.write_text(json.dumps(items, indent=2, ensure_ascii=False), encoding="utf-8")

    def _load_state(self) -> dict[str, Any]:
        if STATE_FILE.exists():
            try:
                data = json.loads(STATE_FILE.read_text(encoding="utf-8"))
                defs = _default_state()["settings"]
                st = data.setdefault("settings", defs)
                for k, v in defs.items():
                    st.setdefault(k, v)
                data.setdefault("completed", [])
                data.setdefault("last_daily_date", "")
                return data
            except Exception:
                pass
        data = _default_state()
        self._save_state_obj(data)
        return data

    def _save_state_obj(self, data: dict[str, Any]) -> None:
        tmp = STATE_FILE.with_suffix(".tmp")
        tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
        tmp.replace(STATE_FILE)

    def _save(self) -> None:
        self._save_state_obj(self.state)

    def _log(self, msg: str, step: int | None = None, percent: int | None = None, ep_now: int | None = None) -> None:
        with self._lock:
            if not self.active_job:
                return
            if step is not None:
                self.active_job["step"] = step
                self.active_job["step_name"] = STEPS_VI[min(max(step - 1, 0), len(STEPS_VI) - 1)]
            if percent is not None:
                self.active_job["percent"] = max(0, min(100, int(percent)))
            if ep_now is not None:
                self.active_job["current_ep"] = ep_now
            self.active_job["message"] = msg
            self.active_job["updated_at"] = _now_str()
            logs = self.active_job.setdefault("logs", [])
            logs.append(f"[{_now_vn().strftime('%H:%M:%S')}] {msg}")
            if len(logs) > 60:
                del logs[:-60]

    def _check_stop(self) -> None:
        if self._stop_event.is_set():
            raise InterruptedError("Đã dừng theo yêu cầu.")

    def is_running(self) -> bool:
        return bool(self._thread and self._thread.is_alive())

    def readiness(self) -> dict[str, Any]:
        router = FreeLLMRouter()
        llm_ok = router.status()["ready"]
        voice_ok = (NH40_ROOT / "thu_am.py").exists() or bool(shutil.which("edge-tts"))
        tools_ok = all(bool(shutil.which(b)) for b in ("ffmpeg", "ffprobe", "aria2c", "yt-dlp"))
        yt_ok = YT_UPLOADER.exists()
        all_ok = llm_ok and voice_ok and tools_ok
        return {
            "ready": all_ok,
            "ai_ready": llm_ok,
            "voice_label": "Giọng Ngọc Huyền 4.0" if (NH40_ROOT / "thu_am.py").exists() else "Giọng đọc miễn phí",
            "youtube_ready": yt_ok,
            "channel_label": "akame review (tắt chuông)",
            "cost_label": "0 đồng",
        }

    def get_snapshot(self) -> dict[str, Any]:
        with self._lock:
            completed_clean = []
            for item in self.state.get("completed", []):
                has_video = bool(item.get("video_path") and Path(item["video_path"]).exists())
                tpath = Path(item["thumb_path"]) if item.get("thumb_path") else None
                has_thumb = bool(tpath and tpath.exists())
                thumb_ver = int(tpath.stat().st_mtime) if has_thumb else 0
                out_dir = tpath.parent if tpath else (Path(item["video_path"]).parent if item.get("video_path") else None)
                has_thumb_variants = bool(out_dir and (out_dir / "thumbnails_manifest.json").exists())
                completed_clean.append({
                    "id": item["id"],
                    "anime": item.get("anime", ""),
                    "title": item.get("title", item.get("anime", "")),
                    "episodes": item.get("episodes", 0),
                    "done_up_to": item.get("done_up_to", item.get("episodes", 0)),
                    "total_episodes": item.get("total_episodes", 0),
                    "series_full": bool(item.get("series_full")),
                    "cleaned_full": bool(item.get("cleaned_full")),
                    "duration_text": item.get("duration_text", ""),
                    "youtube_url": item.get("youtube_url", ""),
                    "status": item.get("status", "Đã xong"),
                    "created_at": item.get("created_at", ""),
                    "has_video": has_video,
                    "has_thumb": has_thumb,
                    "thumb_ver": thumb_ver,
                    "has_thumb_variants": has_thumb_variants,
                    "copyright": item.get("copyright") or None,
                })
            return {
                "system": self.readiness(),
                "running": self.is_running(),
                "settings": dict(self.state["settings"]),
                "steps": STEPS_VI,
                "active_job": dict(self.active_job) if self.active_job else None,
                "last_job": dict(self.state["last_job"]) if self.state.get("last_job") else None,
                "completed": completed_clean,
                "tracked": self._load_tracked(),
                "now_vn": _now_str(),
            }

    def update_settings(self, patch: dict[str, Any]) -> dict[str, Any]:
        with self._lock:
            s = self.state["settings"]
            for bk in ("auto_pick_mode", "auto_follow_new_eps", "auto_clean_full", "auto_upload", "repeat_daily"):
                if bk in patch:
                    s[bk] = bool(patch[bk])
            if "ep_count" in patch:
                try:
                    n = int(patch["ep_count"])
                    s["ep_count"] = max(2, min(16, n))
                except Exception:
                    pass
            if "post_time" in patch and str(patch["post_time"]) in ("now", "09:00", "12:00", "19:30"):
                s["post_time"] = str(patch["post_time"])
            self._save()
            return dict(s)

    def get_hot_anime(self, query: str = "") -> list[dict[str, Any]]:
        q = query.strip()
        if not q:
            ts, cached = self._hot_cache
            if cached and (time.time() - ts) < 600:
                return cached
            raw = trending_anime(limit=12)
        else:
            raw = search_anime(q, limit=10)

        done_names = {c.get("anime", "").strip().lower() for c in self.state.get("completed", [])}
        out = []
        for m in raw:
            t_en = (m.get("title") or {}).get("english") or ""
            t_ro = (m.get("title") or {}).get("romaji") or ""
            title = t_en or t_ro
            if not title:
                continue
            score_raw = m.get("averageScore")
            out.append({
                "title": title,
                "alt_title": t_ro if t_ro and t_ro != title else "",
                "episodes": m.get("episodes") or 0,
                "year": m.get("seasonYear") or "",
                "score": f"{score_raw / 10:.1f}/10" if score_raw else "",
                "cover": (m.get("coverImage") or {}).get("large") or "",
                "already_done": title.lower() in done_names or t_ro.lower() in done_names,
            })
        if not q:
            self._hot_cache = (time.time(), out)
        return out

    def start_job(
        self,
        mode: str,
        anime: str = "",
        ep_start: int = 1,
        ep_end: int | None = None,
        urls: list[str] | None = None,
    ) -> dict[str, Any]:
        with self._lock:
            if self.is_running():
                raise HTTPException(status_code=409, detail="Máy đang làm một bộ phim khác rồi. Hãy chờ xong hoặc bấm Dừng lại.")
            self._stop_event.clear()
            cfg = dict(self.state["settings"])
            target_end = ep_end if ep_end is not None else (ep_start + cfg["ep_count"] - 1)
            target_end = max(ep_start, min(ep_start + 15, target_end))
            job_id = f"job_{uuid.uuid4().hex[:8]}"
            self.active_job = {
                "id": job_id,
                "mode": mode,
                "anime": anime.strip() if anime.strip() else "Đang tự chọn phim hot nhất...",
                "status": "running",
                "step": 1,
                "step_name": STEPS_VI[0],
                "percent": 2,
                "current_ep": 0,
                "total_eps": len(urls) if urls else (target_end - ep_start + 1),
                "selected_start": ep_start,
                "selected_end": target_end,
                "downloaded_eps": 0,
                "series_total_eps": 0,
                "message": "Đang khởi động...",
                "started_at": _now_str(),
                "updated_at": _now_str(),
                "logs": [f"[{_now_vn().strftime('%H:%M:%S')}] Bắt đầu công việc mới."],
                "error": "",
            }
            self._thread = threading.Thread(
                target=self._run_worker,
                args=(job_id, mode, anime.strip(), ep_start, target_end, urls or [], cfg),
                daemon=True,
            )
            self._thread.start()
            return dict(self.active_job)

    def stop_job(self) -> dict[str, Any]:
        with self._lock:
            if not self.is_running():
                return {"stopped": False, "message": "Hiện không có phim nào đang chạy."}
            self._stop_event.set()
            if self.active_job:
                self.active_job["message"] = "Đang dừng lại an toàn..."
            return {"stopped": True, "message": "Đã gửi lệnh dừng. Máy sẽ dừng ngay sau bước hiện tại."}

    def upload_completed(self, job_id: str) -> dict[str, Any]:
        with self._lock:
            item = next((c for c in self.state.get("completed", []) if c["id"] == job_id), None)
            if not item:
                raise HTTPException(status_code=404, detail="Không tìm thấy video này.")
            if item.get("youtube_url"):
                return {"youtube_url": item["youtube_url"], "message": "Video này đã đăng YouTube rồi."}
            vpath = Path(item["video_path"])
            tpath = Path(item["thumb_path"])
            if not vpath.exists():
                raise HTTPException(status_code=404, detail="File video không còn trên máy.")

        res = upload_youtube_clean(
            vpath,
            tpath,
            item.get("title") or f"Tóm Tắt Anime {item['anime']} Full",
            item.get("description") or f"Tóm tắt trọn bộ {item['anime']}.",
            item.get("tags") or f"tóm tắt anime,{item['anime']},review anime",
            schedule_vn=None,
        )
        yt_url = res.get("url") or (f"https://youtu.be/{res['video_id']}" if res.get("video_id") else "")
        with self._lock:
            item["youtube_url"] = yt_url
            item["youtube_id"] = res.get("video_id", "")
            item["status"] = "Đã đăng YouTube (tắt thông báo)"
            self._save()
        self.check_copyright_async(job_id, wait_s=900)
        return {"youtube_url": yt_url, "message": "Đã đăng lên YouTube xong (tắt chuông). Đang tự kiểm tra bản quyền..."}

    def check_copyright(self, job_id: str, wait_s: int = 0) -> dict[str, Any]:
        with self._lock:
            item = next((c for c in self.state.get("completed", []) if c["id"] == job_id), None)
            vid = (item or {}).get("youtube_id", "")
            prev = dict((item or {}).get("copyright") or {})
        if not item:
            raise HTTPException(status_code=404, detail="Không tìm thấy video này.")
        if not vid:
            raise HTTPException(status_code=400, detail="Video chưa đăng YouTube nên chưa kiểm tra bản quyền được.")
        res = check_copyright_youtube(vid, wait_s=wait_s)
        res["first_at"] = prev.get("first_at") or res.get("checked_at") or int(time.time())
        res["checked_at"] = res.get("checked_at") or int(time.time())
        res["checked_text"] = _now_str()
        with self._lock:
            item["copyright"] = res
            self._save()
        return res

    def check_copyright_async(self, job_id: str, wait_s: int = 0) -> None:
        def _run() -> None:
            try:
                self.check_copyright(job_id, wait_s=wait_s)
            except Exception:
                pass
        threading.Thread(target=_run, daemon=True).start()

    def _recheck_copyright_due(self) -> None:
        """Content ID can claim hours later: re-check every 6h during first 3 days after upload."""
        now = int(time.time())
        with self._lock:
            items = [dict(c) for c in self.state.get("completed", []) if c.get("youtube_id")]
        for it in items:
            cr = it.get("copyright") or {}
            if not cr:
                self.check_copyright_async(it["id"])
                continue
            if cr.get("verdict") == "rejected" or cr.get("verdict") == "removed":
                continue
            since = now - int(cr.get("checked_at") or 0)
            if cr.get("verdict") in ("processing", "error") and since >= 600:
                self.check_copyright_async(it["id"])
            elif now - int(cr.get("first_at") or now) < 72 * 3600 and since >= 6 * 3600:
                self.check_copyright_async(it["id"])

    def _job_dirs(self, item: dict[str, Any]) -> tuple[Path, Path, Path, Path] | None:
        for key in ("thumb_path", "video_path"):
            p_str = item.get(key) or ""
            if p_str:
                out_dir = Path(p_str).resolve().parent
                proj = out_dir.parent
                return proj, proj / "raw", proj / "work", out_dir
        return None

    def get_thumbnails(self, job_id: str) -> dict[str, Any]:
        with self._lock:
            item = next((c for c in self.state.get("completed", []) if c["id"] == job_id), None)
        if not item:
            raise HTTPException(status_code=404, detail="Không tìm thấy video này.")
        dirs = self._job_dirs(item)
        if not dirs:
            return {"exists": False, "anime": item.get("anime", ""), "variants": [], "selected": 0, "recommended": 0, "thumb_ver": 0}
        _, raw_dir, _, out_dir = dirs
        mpath = out_dir / "thumbnails_manifest.json"
        tpath = out_dir / "thumbnail.jpg"
        thumb_ver = int(tpath.stat().st_mtime) if tpath.exists() else 0
        can_regen = (
            (raw_dir.exists() and any(raw_dir.glob("ep*.*")))
            or ((out_dir / "thumb_candidates").exists() and any((out_dir / "thumb_candidates").glob("*.jpg")))
            or any(out_dir.glob("ep*_final.mp4"))
        )
        if mpath.exists():
            try:
                data = json.loads(mpath.read_text(encoding="utf-8"))
                data["exists"] = True
                data["can_regen"] = can_regen
                data["thumb_ver"] = thumb_ver
                return data
            except Exception:
                pass
        return {
            "exists": False,
            "can_regen": can_regen,
            "anime": item.get("anime", ""),
            "ep_badge": f"TẬP 1–{item.get('episodes') or 8}",
            "variants": [],
            "selected": 0,
            "recommended": 0,
            "thumb_ver": thumb_ver,
        }

    def generate_thumbnails_for(self, job_id: str) -> dict[str, Any]:
        with self._lock:
            item = next((c for c in self.state.get("completed", []) if c["id"] == job_id), None)
            item_copy = dict(item) if item else None
        if not item_copy:
            raise HTTPException(status_code=404, detail="Không tìm thấy video này.")
        dirs = self._job_dirs(item_copy)
        if not dirs:
            raise HTTPException(status_code=400, detail="Video này không còn thư mục gốc trên máy.")
        _, raw_dir, work_root, out_dir = dirs
        has_src = (
            (raw_dir.exists() and any(raw_dir.glob("ep*.*")))
            or ((out_dir / "thumb_candidates").exists() and any((out_dir / "thumb_candidates").glob("*.jpg")))
            or any(out_dir.glob("ep*_final.mp4"))
        )
        if not has_src:
            raise HTTPException(status_code=400, detail="Bộ phim này đã xóa tệp gốc sau khi đủ bộ nên không tạo lại ảnh bìa được.")

        from thumbnail_studio import generate_pro_thumbnails

        eps = max(1, int(item_copy.get("episodes") or 8))
        ep_end = max(eps, int(item_copy.get("done_up_to") or eps))
        ep_start = max(1, ep_end - eps + 1)
        dur_sec = float(item_copy.get("duration_sec") or 3600.0)
        router = FreeLLMRouter()
        manifest = generate_pro_thumbnails(
            router=router,
            anime_title=item_copy.get("anime") or "Anime",
            work_root=work_root,
            raw_dir=raw_dir,
            out_dir=out_dir,
            ep_start=ep_start,
            ep_end=ep_end,
            duration_sec=dur_sec,
        )
        final_thumb = out_dir / "thumbnail.jpg"
        with self._lock:
            real = next((c for c in self.state.get("completed", []) if c["id"] == job_id), None)
            if real:
                real["thumb_path"] = str(final_thumb)
                self._save()
        manifest["exists"] = True
        manifest["can_regen"] = True
        manifest["thumb_ver"] = int(final_thumb.stat().st_mtime) if final_thumb.exists() else int(time.time())
        return manifest

    def select_thumbnail_variant(self, job_id: str, variant_id: int) -> dict[str, Any]:
        with self._lock:
            item = next((c for c in self.state.get("completed", []) if c["id"] == job_id), None)
        if not item:
            raise HTTPException(status_code=404, detail="Không tìm thấy video này.")
        dirs = self._job_dirs(item)
        if not dirs:
            raise HTTPException(status_code=404, detail="Không tìm thấy thư mục ảnh bìa.")
        _, _, _, out_dir = dirs
        mpath = out_dir / "thumbnails_manifest.json"
        if not mpath.exists():
            raise HTTPException(status_code=404, detail="Chưa tạo bộ 3 phương án ảnh bìa cho video này.")
        manifest = json.loads(mpath.read_text(encoding="utf-8"))
        chosen = next((v for v in manifest.get("variants", []) if int(v.get("id") or 0) == int(variant_id)), None)
        if not chosen or not Path(chosen.get("path_1280", "")).exists():
            raise HTTPException(status_code=400, detail="Phương án ảnh bìa không hợp lệ.")
        final_thumb = out_dir / "thumbnail.jpg"
        shutil.copy2(chosen["path_1280"], final_thumb)
        now_ts = max(time.time(), final_thumb.stat().st_mtime + 1.0)
        os.utime(final_thumb, (now_ts, now_ts))
        manifest["selected"] = int(variant_id)
        manifest["active_thumbnail"] = str(final_thumb)
        mpath.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
        with self._lock:
            item["thumb_path"] = str(final_thumb)
            self._save()
        manifest["exists"] = True
        manifest["can_regen"] = True
        manifest["thumb_ver"] = int(now_ts)
        return manifest

    def _run_worker(
        self,
        job_id: str,
        mode: str,
        anime_name: str,
        ep_start: int,
        ep_end: int,
        urls: list[str],
        cfg: dict[str, Any],
    ) -> None:
        try:
            router = FreeLLMRouter()
            if not router.status()["ready"]:
                raise RuntimeError("Chưa kích hoạt AI miễn phí trong máy. Liên hệ cài lại chìa khóa miễn phí.")

            # Step 1: Pick anime automatically if in 100% auto mode, then download episodes
            search_query = anime_name
            if mode == "auto" or not anime_name:
                self._log("Đang tự tìm bộ phim đang hot chưa từng làm...", step=1, percent=4)
                done_set = {c.get("anime", "") for c in self.state.get("completed", [])}
                picked = pick_best_hot_anime(done_set, target_eps=cfg["ep_count"])
                anime_name = picked["title"]
                search_query = picked["search_name"]
                ep_start = 1
                ep_end = picked["episodes"]
                with self._lock:
                    if self.active_job:
                        self.active_job["anime"] = anime_name
                        self.active_job["total_eps"] = ep_end
                self._log(f"Đã chọn bộ đang hot: {anime_name} ({ep_end} tập).", step=1, percent=7)

            self._check_stop()
            slug = _slug(anime_name)
            proj = (JOBS_ROOT / f"{slug}_{job_id[-4:]}").resolve()
            raw_dir, work_root, out_dir = proj / "raw", proj / "work", proj / "out"
            raw_dir.mkdir(parents=True, exist_ok=True)
            work_root.mkdir(parents=True, exist_ok=True)
            out_dir.mkdir(parents=True, exist_ok=True)

            raw_files: list[Path] = []
            if urls:
                total_u = len(urls)
                for idx, u in enumerate(urls, 1):
                    self._check_stop()
                    self._log(f"Đang tải tập {idx}/{total_u} từ link dán vào...", step=1, percent=6 + int(14 * idx / total_u), ep_now=idx)
                    dl = download_web_url(u, raw_dir / f"_u{idx:02d}")
                    if not dl:
                        raise RuntimeError(f"Không tải được video ở link thứ {idx}.")
                    src = max(dl, key=lambda p: p.stat().st_size)
                    dst = raw_dir / f"ep{idx:02d}{src.suffix.lower()}"
                    src.replace(dst)
                    raw_files.append(dst)
            else:
                eps = list(range(ep_start, ep_end + 1))
                total_e = len(eps)
                done_cnt = 0
                self._log(f"Đang tải song song {total_e} tập (3 tập cùng lúc cho nhanh)...", step=1, percent=8, ep_now=1)

                def _on_ep(ep_num: int, p: Path) -> None:
                    nonlocal done_cnt
                    done_cnt += 1
                    mb = p.stat().st_size / (1024 * 1024)
                    self._log(
                        f"Đã tải xong tập {ep_num} ({mb:.0f} MB) — hoàn thành {done_cnt}/{total_e} tập.",
                        step=1,
                        percent=8 + int(12 * done_cnt / total_e),
                        ep_now=done_cnt,
                    )

                try:
                    raw_files = auto_download_episodes(search_query, eps, raw_dir, max_workers=3, on_ep_done=_on_ep)
                except Exception:
                    if search_query != anime_name:
                        raw_files = auto_download_episodes(anime_name, eps, raw_dir, max_workers=3, on_ep_done=_on_ep)
                    else:
                        raise

            if not raw_files:
                raise RuntimeError(f"Không tải được tập nào cho phim {anime_name}.")

            total_eps = len(raw_files)
            with self._lock:
                if self.active_job:
                    self.active_job["total_eps"] = total_eps

            # Steps 2..6 per episode
            ep_mp4s: list[Path] = []
            prev_summary = ""
            for idx, vpath in enumerate(raw_files, 1):
                self._check_stop()
                base_pct = 20 + int(68 * (idx - 1) / total_eps)
                span = max(8, int(68 / total_eps))
                ep_work = work_root / f"ep{idx:02d}"
                ep_work.mkdir(parents=True, exist_ok=True)

                self._log(f"Đang đọc lời thoại & chụp khung hình tập {idx}/{total_eps}...", step=2, percent=base_pct + int(span * 0.15), ep_now=idx)
                self._log(f"AI đang xem cảnh và viết lời kể tập {idx}/{total_eps}...", step=3, percent=base_pct + int(span * 0.35), ep_now=idx)
                sb = generate_episode_storyboard(router, anime_name, idx, vpath, ep_work, prev_summary=prev_summary)
                prev_summary = " ".join(b["text"] for b in sb["beats"][-3:])[:400]

                self._check_stop()
                self._log(f"Đang đọc lồng tiếng giọng Ngọc Huyền cho tập {idx}/{total_eps}...", step=4, percent=base_pct + int(span * 0.58), ep_now=idx)
                synth_voice(idx, sb, ep_work, engine="auto")

                self._check_stop()
                self._log(f"Đang cắt ghép dựng hình 1080p tập {idx}/{total_eps}...", step=5, percent=base_pct + int(span * 0.80), ep_now=idx)
                ep_mp4 = out_dir / f"ep{idx:02d}_final.mp4"
                render_episode(idx, ep_work, ep_mp4, watermark=cfg.get("watermark", "akame review"))

                self._check_stop()
                self._log(f"Đang tự kiểm tra lỗi hình & phụ đề tập {idx}/{total_eps}...", step=6, percent=base_pct + int(span * 0.95), ep_now=idx)
                grids = build_qa_grids(ep_mp4, out_dir / "qa_grids", idx)
                ai_vision_qa(router, grids, idx)
                ep_mp4s.append(ep_mp4)
                try:
                    from thumbnail_studio import harvest_clean_candidates
                    harvest_clean_candidates(idx, vpath, sb, out_dir / "thumb_candidates")
                except Exception:
                    pass

            # Step 7: Assemble All In One + Pro 3-Variant Thumbnail Studio + optional 1-shot YouTube upload
            self._check_stop()
            self._log("Đang ghép video & thiết kế 3 phương án ảnh bìa chuẩn điện thoại...", step=7, percent=91, ep_now=total_eps)
            aio = assemble_all_in_one(
                ep_mp4s, out_dir, slug,
                router=router, anime_title=anime_name, work_root=work_root, raw_dir=raw_dir,
                ep_start=ep_start, ep_end=ep_start + total_eps - 1,
            )

            self._log("Đang viết tiêu đề và mô tả YouTube thật thu hút...", step=7, percent=94)
            meta_prompt = (
                f"Viết tiêu đề YouTube tiếng Việt thật cuốn hút (dưới 92 ký tự, không giật tít bạo lực nhạy cảm), "
                f"mô tả ngắn gọn dễ hiểu (không phân tích phim), và từ khóa tìm kiếm (dưới 400 ký tự) "
                f"cho video tóm tắt trọn bộ anime '{anime_name}' ({total_eps} tập).\n"
                'Trả JSON: {"title": "...", "description": "...", "tags": "tag1,tag2,..."}'
            )
            try:
                yt_meta, _ = router.generate_json(meta_prompt, high_iq=False)
            except Exception:
                yt_meta = {
                    "title": f"Tóm Tắt Anime {anime_name} Full {total_eps} Tập Cực Cuốn",
                    "description": f"Tóm tắt trọn bộ {anime_name} liền mạch, dễ hiểu từ đầu đến cuối.",
                    "tags": f"tóm tắt anime,{anime_name},review anime,anime full",
                }

            yt_url = ""
            yt_id = ""
            status_text = "Đã làm xong (chưa đăng)"
            if cfg.get("auto_upload", True) and YT_UPLOADER.exists():
                sched = _next_schedule_vn(cfg.get("post_time", "now"))
                if sched:
                    self._log(f"Video đã xong! Đang chờ đúng giờ đẹp {sched} để tự đăng YouTube (tắt chuông)...", step=7, percent=96)
                else:
                    self._log("Đang tự đăng lên YouTube (chế độ công khai, tắt thông báo người đăng ký cũ)...", step=7, percent=97)
                up = upload_youtube_clean(
                    Path(aio["video"]),
                    Path(aio["thumbnail"]),
                    yt_meta.get("title") or f"Tóm Tắt {anime_name} Full",
                    yt_meta.get("description") or "",
                    yt_meta.get("tags") or f"tóm tắt anime,{anime_name}",
                    schedule_vn=sched,
                )
                yt_id = up.get("video_id", "")
                yt_url = up.get("url") or (f"https://youtu.be/{yt_id}" if yt_id else "")
                status_text = "Đã đăng YouTube (tắt thông báo)"

            # Refresh AniList completion status & auto-clean heavy files ONLY if 100% full series!
            try:
                sinfo = get_series_info(anime_name)
            except Exception:
                sinfo = {"total_episodes": 0, "series_status": "UNKNOWN"}

            done_up_to = ep_start + total_eps - 1
            record = {
                "id": job_id,
                "anime": anime_name,
                "title": yt_meta.get("title") or f"Tóm Tắt {anime_name} Full",
                "episodes": total_eps,
                "done_up_to": done_up_to,
                "total_episodes": int(sinfo.get("total_episodes") or 0),
                "series_status": str(sinfo.get("series_status") or "UNKNOWN"),
                "series_full": False,
                "cleaned_full": False,
                "duration_sec": aio["duration_sec"],
                "duration_text": _fmt_duration(aio["duration_sec"]),
                "video_path": aio["video"],
                "thumb_path": aio["thumbnail"],
                "youtube_url": yt_url,
                "youtube_id": yt_id,
                "status": status_text,
                "created_at": _now_vn().strftime("%d/%m/%Y"),
                "description": yt_meta.get("description", ""),
                "tags": yt_meta.get("tags", ""),
            }

            clean_note = ""
            if cfg.get("auto_clean_full", True):
                cres = cleanup_if_full_series(record, proj_dir=proj, require_uploaded=True)
                if cres["cleaned"]:
                    clean_note = f" {cres['reason']}"

            self._upsert_tracked_item(anime_name, search_query, done_up_to, yt_url, sinfo, cleaned_full=record["cleaned_full"])

            with self._lock:
                self.state["completed"].insert(0, record)
                self.state["last_daily_date"] = _now_vn().strftime("%Y-%m-%d")
                if self.active_job:
                    self.active_job["status"] = "done"
                    self.active_job["percent"] = 100
                    self.active_job["message"] = (
                        f"Xong hoàn toàn bộ {anime_name}! Đã đăng lên YouTube.{clean_note}"
                        if yt_url
                        else f"Xong hoàn toàn bộ {anime_name}! Có thể xem thử hoặc bấm đăng YouTube.{clean_note}"
                    )
                    self.active_job["youtube_url"] = yt_url
                    self.state["last_job"] = dict(self.active_job)
                self._save()
            if yt_id:
                self.check_copyright_async(job_id, wait_s=900)

        except InterruptedError as exc:
            with self._lock:
                if self.active_job:
                    self.active_job["status"] = "stopped"
                    self.active_job["message"] = str(exc)
                    self.state["last_job"] = dict(self.active_job)
                    self._save()
        except Exception as exc:
            err_msg = str(exc).strip()[:280]
            with self._lock:
                if self.active_job:
                    self.active_job["status"] = "error"
                    self.active_job["error"] = err_msg
                    self.active_job["message"] = f"Gặp trục trặc: {err_msg}"
                    self.state["last_job"] = dict(self.active_job)
                    self._save()

    def _upsert_tracked_item(
        self,
        anime_name: str,
        search_name: str,
        done_up_to: int,
        youtube_url: str,
        info: dict[str, Any],
        cleaned_full: bool = False,
    ) -> dict[str, Any]:
        items = self._load_tracked()
        low = anime_name.strip().lower()
        entry = next((x for x in items if str(x.get("anime", "")).strip().lower() == low), None)
        if entry is None:
            entry = {
                "anime": anime_name,
                "search_name": search_name or anime_name,
                "anilist_id": info.get("anilist_id"),
                "done_up_to": done_up_to,
                "total_episodes": int(info.get("total_episodes") or 0),
                "series_status": str(info.get("series_status") or "UNKNOWN"),
                "series_full": False,
                "cleaned_full": cleaned_full,
                "auto_follow": True,
                "youtube_url": youtube_url,
                "updated_at": _now_vn().strftime("%d/%m/%Y"),
            }
            items.insert(0, entry)
        else:
            entry["done_up_to"] = max(int(entry.get("done_up_to") or 0), done_up_to)
            if info.get("anilist_id"):
                entry["anilist_id"] = info["anilist_id"]
            if info.get("total_episodes"):
                entry["total_episodes"] = int(info["total_episodes"])
            if info.get("series_status") and info["series_status"] != "UNKNOWN":
                entry["series_status"] = info["series_status"]
            if youtube_url:
                entry["youtube_url"] = youtube_url
            entry["updated_at"] = _now_vn().strftime("%d/%m/%Y")
        tot = int(entry.get("total_episodes") or 0)
        is_full = str(entry.get("series_status") or "").upper() == "FINISHED" and tot > 0 and int(entry["done_up_to"]) >= tot
        entry["series_full"] = is_full
        if is_full:
            entry["auto_follow"] = False
            if cleaned_full:
                entry["cleaned_full"] = True
        self._save_tracked(items)
        return entry

    def check_new_episodes_now(self, start_if_found: bool = True) -> dict[str, Any]:
        items = self._load_tracked()
        ep_cap = int(self.state["settings"].get("ep_count") or 8)
        for entry in items:
            if not entry.get("auto_follow", True) or entry.get("series_full"):
                continue
            try:
                batch = find_new_episode_batch(entry, max_batch=ep_cap)
            except Exception:
                batch = None
            if batch:
                self._save_tracked(items)
                if start_if_found and not self.is_running():
                    job = self.start_job(
                        mode="manual",
                        anime=batch["anime"],
                        ep_start=int(batch["ep_start"]),
                        ep_end=int(batch["ep_end"]),
                    )
                    return {"found": True, "started": True, "batch": batch, "job": job, "message": f"Có tập mới {batch['anime']} (tập {batch['ep_start']}–{batch['ep_end']}) — đã tự chạy ngay!"}
                return {"found": True, "started": False, "batch": batch, "message": f"Phát hiện tập mới {batch['anime']} (tập {batch['ep_start']}–{batch['ep_end']})."}
        self._save_tracked(items)
        return {"found": False, "started": False, "message": "Chưa có tập mới nào ra mắt cho các bộ đang theo dõi."}

    def clean_full_completed_now(self) -> dict[str, Any]:
        freed_total = 0.0
        cleaned_names: list[str] = []
        with self._lock:
            items = list(self.state.get("completed", []))
        for item in items:
            if item.get("cleaned_full"):
                continue
            try:
                info = get_series_info(item.get("anime", ""))
                if info.get("total_episodes"):
                    item["total_episodes"] = int(info["total_episodes"])
                if info.get("series_status") != "UNKNOWN":
                    item["series_status"] = info["series_status"]
            except Exception:
                pass
            res = cleanup_if_full_series(item, require_uploaded=True)
            if res["cleaned"]:
                freed_total += res["freed_mb"]
                cleaned_names.append(item.get("anime", ""))
        with self._lock:
            self._save()
        if cleaned_names:
            return {"cleaned": cleaned_names, "freed_mb": round(freed_total, 1), "message": f"Đã xóa file nặng của {len(cleaned_names)} bộ full trọn bộ ({freed_total:.0f} MB)."}
        return {"cleaned": [], "freed_mb": 0.0, "message": "Không có bộ full trọn bộ nào còn file nặng trên máy (các bộ chưa full được giữ nguyên)."}

    def _daily_loop(self) -> None:
        while True:
            time.sleep(45)
            try:
                with self._lock:
                    cfg = dict(self.state["settings"])
                    last_day = self.state.get("last_daily_date", "")
                    busy = self.is_running()
                if time.time() - getattr(self, "_last_cr_check", 0.0) >= 600:
                    self._last_cr_check = time.time()
                    self._recheck_copyright_due()
                if busy:
                    continue
                # 1. Auto-watch tracked ongoing series for new episodes every 30 minutes
                if cfg.get("auto_follow_new_eps", True) and (time.time() - self._last_new_ep_check) >= 1800:
                    self._last_new_ep_check = time.time()
                    res = self.check_new_episodes_now(start_if_found=True)
                    if res.get("started"):
                        continue
                # 2. Only auto-pick brand new hot anime if user explicitly turned ON auto_pick_mode + repeat_daily
                if not (cfg.get("auto_pick_mode") and cfg.get("repeat_daily")):
                    continue
                now = _now_vn()
                today = now.strftime("%Y-%m-%d")
                if last_day == today:
                    continue
                if now.hour >= 7:
                    self.start_job(mode="auto")
            except Exception:
                pass


from fastapi.middleware.cors import CORSMiddleware

engine = AutoAnimeEngine()
app = FastAPI(title="Tự Làm Video Anime")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)
app.mount("/static", StaticFiles(directory=str(WEB_DIR)), name="static")


@app.get("/", response_class=HTMLResponse)
def index() -> HTMLResponse:
    return HTMLResponse((WEB_DIR / "index.html").read_text(encoding="utf-8"))


@app.get("/ping")
def ping() -> JSONResponse:
    return JSONResponse({"ok": True, "running": engine.is_running()})


@app.get("/api/state")
def api_state() -> JSONResponse:
    return JSONResponse(engine.get_snapshot())


@app.get("/api/hot")
def api_hot(q: str = "") -> JSONResponse:
    try:
        items = engine.get_hot_anime(q)
        return JSONResponse({"items": items})
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"Không tải được danh sách phim: {exc}")


@app.post("/api/settings")
async def api_settings(req: Request) -> JSONResponse:
    body = await req.json()
    return JSONResponse({"settings": engine.update_settings(body)})


@app.post("/api/start-auto")
def api_start_auto() -> JSONResponse:
    job = engine.start_job(mode="auto")
    return JSONResponse({"job": job})


@app.post("/api/start-anime")
async def api_start_anime(req: Request) -> JSONResponse:
    body = await req.json()
    anime = str(body.get("anime", "")).strip()[:120]
    ep_start = max(1, min(500, int(body.get("ep_start", 1))))
    ep_end = max(ep_start, min(ep_start + 15, int(body.get("ep_end", ep_start + engine.state["settings"]["ep_count"] - 1))))
    raw_urls = body.get("urls") or []
    if isinstance(raw_urls, str):
        raw_urls = [ln.strip() for ln in raw_urls.splitlines() if ln.strip()]
    clean_urls = [u for u in raw_urls if u.startswith(("http://", "https://", "magnet:"))][:20]
    if not anime and not clean_urls:
        raise HTTPException(status_code=400, detail="Hãy nhập tên phim hoặc dán link tải phim.")
    job = engine.start_job(mode="manual", anime=anime or "Anime Tu Dong", ep_start=ep_start, ep_end=ep_end, urls=clean_urls)
    return JSONResponse({"job": job})


@app.post("/api/stop")
def api_stop() -> JSONResponse:
    return JSONResponse(engine.stop_job())


@app.post("/api/check-new-eps")
def api_check_new_eps() -> JSONResponse:
    return JSONResponse(engine.check_new_episodes_now(start_if_found=True))


@app.post("/api/clean-full")
def api_clean_full() -> JSONResponse:
    return JSONResponse(engine.clean_full_completed_now())


@app.post("/api/upload/{job_id}")
def api_upload(job_id: str) -> JSONResponse:
    return JSONResponse(engine.upload_completed(job_id))


@app.post("/api/copyright/{job_id}")
def api_copyright(job_id: str) -> JSONResponse:
    return JSONResponse(engine.check_copyright(job_id))


@app.get("/api/thumbnails/{job_id}")
def api_thumbnails_get(job_id: str) -> JSONResponse:
    return JSONResponse(engine.get_thumbnails(job_id))


@app.post("/api/thumbnails/{job_id}/generate")
def api_thumbnails_generate(job_id: str) -> JSONResponse:
    return JSONResponse(engine.generate_thumbnails_for(job_id))


@app.post("/api/thumbnails/{job_id}/select")
async def api_thumbnails_select(job_id: str, req: Request) -> JSONResponse:
    body = await req.json()
    try:
        vid = int(body.get("variant", 1))
    except Exception:
        raise HTTPException(status_code=400, detail="Thiếu số thứ tự phương án.")
    return JSONResponse(engine.select_thumbnail_variant(job_id, vid))


@app.get("/media/{job_id}/thumb")
def media_thumb(job_id: str) -> FileResponse:
    item = next((c for c in engine.state.get("completed", []) if c["id"] == job_id), None)
    if not item or not item.get("thumb_path") or not Path(item["thumb_path"]).exists():
        raise HTTPException(status_code=404, detail="Không có ảnh bìa.")
    return FileResponse(item["thumb_path"], media_type="image/jpeg", headers={"Cache-Control": "no-cache"})


@app.get("/media/{job_id}/thumb/{kind}")
def media_thumb_variant(job_id: str, kind: str, download: int = 0) -> FileResponse:
    item = next((c for c in engine.state.get("completed", []) if c["id"] == job_id), None)
    if not item:
        raise HTTPException(status_code=404, detail="Không tìm thấy video.")
    dirs = engine._job_dirs(item)
    if not dirs:
        raise HTTPException(status_code=404, detail="Không có thư mục ảnh bìa.")
    tdir = dirs[3] / "thumbnails"
    allowed: dict[str, tuple[str, str]] = {
        "v1": ("thumb_v1_1280.jpg", "image/jpeg"),
        "v2": ("thumb_v2_1280.jpg", "image/jpeg"),
        "v3": ("thumb_v3_1280.jpg", "image/jpeg"),
        "mobile_1": ("thumb_v1_mobile_192.png", "image/png"),
        "mobile_2": ("thumb_v2_mobile_192.png", "image/png"),
        "mobile_3": ("thumb_v3_mobile_192.png", "image/png"),
        "master_1": ("thumb_v1_master_2560.jpg", "image/jpeg"),
        "master_2": ("thumb_v2_master_2560.jpg", "image/jpeg"),
        "master_3": ("thumb_v3_master_2560.jpg", "image/jpeg"),
        "clean_1": ("thumb_v1_clean.jpg", "image/jpeg"),
        "clean_2": ("thumb_v2_clean.jpg", "image/jpeg"),
        "clean_3": ("thumb_v3_clean.jpg", "image/jpeg"),
        "qa": ("thumb_qa_board.jpg", "image/jpeg"),
    }
    spec = allowed.get(kind)
    if not spec:
        raise HTTPException(status_code=400, detail="Loại ảnh bìa không hợp lệ.")
    fp = tdir / spec[0]
    if not fp.exists():
        raise HTTPException(status_code=404, detail="Chưa có tệp ảnh bìa này.")
    headers = {"Cache-Control": "no-cache"}
    if download:
        headers["Content-Disposition"] = f'attachment; filename="{fp.name}"'
    return FileResponse(str(fp), media_type=spec[1], headers=headers)


@app.get("/media/{job_id}/video")
def media_video(job_id: str, download: int = 0) -> FileResponse:
    item = next((c for c in engine.state.get("completed", []) if c["id"] == job_id), None)
    if not item or not item.get("video_path") or not Path(item["video_path"]).exists():
        raise HTTPException(status_code=404, detail="Không tìm thấy video.")
    p = Path(item["video_path"])
    headers = {"Content-Disposition": f'attachment; filename="{p.name}"'} if download else None
    return FileResponse(str(p), media_type="video/mp4", headers=headers)
