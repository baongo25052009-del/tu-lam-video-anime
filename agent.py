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
from pathlib import Path

from anime_finder import auto_download_episodes, download_web_url, find_nyaa, search_anime, trending_anime
from llm_router import FreeLLMRouter
from recap_agent import (
    NH40_ROOT,
    STUDIO_ROOT,
    YT_UPLOADER,
    ai_vision_qa,
    assemble_all_in_one,
    audit_transformative_video,
    build_qa_grids,
    build_youtube_metadata,
    generate_episode_storyboard,
    render_episode,
    review_narration,
    synth_voice,
    upload_youtube_clean,
    check_copyright_youtube,
)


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
    story_excerpt = ""
    qa_reports = []
    for idx, vpath in enumerate(raw_files, 1):
        ep_work = work_root / f"ep{idx:02d}"
        ep_work.mkdir(parents=True, exist_ok=True)
        sb = generate_episode_storyboard(router, args.anime, idx, vpath, ep_work, prev_summary=prev_summary, language=args.lang)
        if idx == 1:
            story_excerpt = " ".join(b["text"] for b in sb["beats"][:2])
        prev_summary = " ".join(b["text"] for b in sb["beats"][-3:])[:400]
        timed = synth_voice(idx, sb, ep_work, engine=args.voice)
        ep_mp4 = out_dir / f"ep{idx:02d}_final.mp4"
        render_episode(idx, ep_work, ep_mp4, watermark=args.watermark)
        grids = build_qa_grids(ep_mp4, out_dir / "qa_grids", idx)
        qa_reports.append({
            "ep": idx, "qa": ai_vision_qa(router, grids, idx),
            "edit": audit_transformative_video(ep_mp4, float(sb.get("source_duration", 0)), json.loads(timed.read_text(encoding="utf-8"))),
        })
        ep_mp4s.append(ep_mp4)

    # 3. Assemble All In One + metadata
    aio = assemble_all_in_one(ep_mp4s, out_dir, slug)
    yt_meta = build_youtube_metadata(router, args.anime, f"{len(ep_mp4s)} tập đã chọn", story_excerpt)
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
        self._file_sha: str | None = None
        self._branch_ready = False
        now = datetime.now(self.tz).strftime("%H:%M %d/%m/%Y")
        sel_end = ep_end if ep_end is not None else (ep_start + max(1, total_eps) - 1)
        self.state: dict = {
            "status": "running",
            "run_id": self.run_id,
            "anime": anime or "Đang tự chọn phim hot nhất...",
            "step": 1,
            "step_name": STEPS_VI[0],
            "current_ep": 0,
            "completed_eps": 0,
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
        error: str | None = None,
        error_summary: str | None = None,
        error_detail: str | None = None,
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
                self.state["percent"] = max(0, min(100, int(percent)))
            if ep_now is not None:
                self.state["current_ep"] = ep_now
            if status is not None:
                self.state["status"] = status
            if error is not None:
                self.state["error"] = error
            if error_summary is not None:
                self.state["error_summary"] = error_summary
            if error_detail is not None:
                self.state["error_detail"] = error_detail
            if youtube_url is not None:
                self.state["youtube_url"] = youtube_url
            self.state["message"] = msg
            self.state["updated_at"] = now.strftime("%H:%M %d/%m/%Y")
            self.state["logs"].append(f"[{now.strftime('%H:%M:%S')}] {msg}")
            if len(self.state["logs"]) > 40:
                del self.state["logs"][:-40]
            print(f"[S2 {self.state['percent']:3d}%] {msg}", flush=True)
            self._push_locked()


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
    ep_end: int,
    youtube_url: str,
    info: dict,
    cleaned_full: bool = False,
) -> dict:
    from datetime import datetime, timedelta, timezone

    vn_date = datetime.now(timezone(timedelta(hours=7))).strftime("%d/%m/%Y")
    items = _load_json_list(tracked_file)
    low = anime_name.strip().lower()
    entry = next((x for x in items if str(x.get("anime", "")).strip().lower() == low), None)
    aired_eps = int(info.get("aired_episodes") or 0)
    if entry is None:
        entry = {
            "anime": anime_name,
            "search_name": search_name or anime_name,
            "anilist_id": info.get("anilist_id"),
            "done_up_to": ep_end,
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
        entry["done_up_to"] = max(int(entry.get("done_up_to") or 0), ep_end)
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
    is_full = (st == "FINISHED" and tot > 0 and int(entry["done_up_to"]) >= tot)
    entry["series_full"] = is_full
    if is_full:
        entry["auto_follow"] = False
        if cleaned_full:
            entry["cleaned_full"] = True
    tracked_file.write_text(json.dumps(items, indent=2, ensure_ascii=False), encoding="utf-8")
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


def cmd_auto(args: argparse.Namespace) -> None:
    """100% hands-free run: manual, new-episode continuation, or auto-pick -> render -> private copyright test -> skip/retry if hit -> 1-shot public upload."""
    from datetime import datetime, timedelta, timezone
    from anime_finder import (
        add_copyright_blacklist,
        find_new_episode_batch,
        get_series_info,
        load_copyright_blacklist,
        pick_best_hot_anime,
        resolve_aired_episodes,
    )
    from recap_agent import CopyrightBlockedError, cleanup_if_full_series, humanize_error_vi

    history_file = Path(args.history).resolve()
    history = _load_json_list(history_file)
    tracked_file = Path(args.tracked).resolve()
    tracked = _load_json_list(tracked_file)
    blacklist_file = Path(args.blacklist).resolve()
    config_file = Path(args.config).resolve()

    anime_name = (args.anime or "").strip()
    search_name = anime_name
    ep_start = int(args.ep_start)
    req_ep_end = int(args.ep_end)  # 0 means "all aired episodes"
    if ep_start < 1 or (req_ep_end > 0 and req_ep_end < ep_start):
        raise ValueError(f"Khoảng tập không hợp lệ: từ tập {ep_start} đến tập {req_ep_end}.")
    ep_end = req_ep_end if req_ep_end >= ep_start else 0
    raw_urls = [ln.strip() for ln in (args.urls or "").splitlines() if ln.strip().startswith(("http://", "https://", "magnet:"))]
    if raw_urls:
        ep_end = ep_start + len(raw_urls) - 1
    test_cr_first = not bool(getattr(args, "no_test_copyright", False))
    pub_mode = (str(args.publish_mode or "public").lower() if args.upload else "preview")

    rep = _CloudStatusReporter(
        anime_name,
        len(raw_urls) if raw_urls else (ep_end - ep_start + 1 if ep_end >= ep_start else 0),
        ep_start=ep_start,
        ep_end=ep_end,
        publish_mode=pub_mode,
        status_file=str(getattr(args, "status_file", "s2_status.json") or "s2_status.json"),
    )

    rep.state["source_mode"] = "links" if raw_urls else "search"
    try:
        if any(ln.strip() and not ln.strip().startswith(("https://", "http://", "magnet:"))
               for ln in (args.urls or "").splitlines()):
            raise ValueError("Có dòng không phải link nguồn. Hãy kiểm tra lại trước khi dựng.")
        if raw_urls and req_ep_end and ep_end != req_ep_end:
            raise ValueError("Số link phải khớp số tập đã chọn, mỗi dòng một link.")
        for attempt in range(2):
            bl_set = load_copyright_blacklist(blacklist_file)
            if args.check_new_eps and not anime_name and not raw_urls and attempt == 0:
                rep.update("Đang kiểm tra tập mới cho các bộ anime đang theo dõi...", step=1, percent=4)
                found = None
                for entry in tracked:
                    if not entry.get("auto_follow", True) or entry.get("series_full"):
                        continue
                    if str(entry.get("anime", "")).strip().lower() in bl_set:
                        continue
                    found = find_new_episode_batch(entry, max_batch=(ep_end - ep_start + 1 if ep_end >= ep_start else 24))
                    if found:
                        break
                if not found:
                    rep.update("Chưa có tập mới nào vừa ra mắt cho các bộ đang theo dõi.", step=7, percent=100, status="done")
                    print(json.dumps({"status": "no_new_episodes"}, ensure_ascii=False))
                    return
                anime_name = found["anime"]
                search_name = found["search_name"]
                ep_start = int(found["ep_start"])
                ep_end = int(found["ep_end"])
                rep.update(
                    f"Phát hiện tập mới {anime_name}: tập {ep_start}–{ep_end}! Bắt đầu tải...",
                    step=1, percent=7, anime=anime_name,
                    total_eps=(ep_end - ep_start + 1),
                    selected_start=ep_start, selected_end=ep_end,
                    series_total_eps=int((found.get("info") or {}).get("total_episodes") or 0),
                )
            elif not anime_name and not raw_urls:
                rep.update("Đang tự tìm bộ phim an toàn bản quyền chưa từng làm...", step=1, percent=4)
                done_set = {str(x.get("anime", "")).strip() for x in history} | {str(x.get("anime", "")).strip() for x in tracked}
                target_eps = (ep_end - ep_start + 1) if ep_end >= ep_start else 0
                picked = pick_best_hot_anime(done_set, target_eps=target_eps, blacklist=bl_set)
                anime_name = picked["title"]
                search_name = picked["search_name"]
                ep_start = 1
                ep_end = picked["episodes"]
                rep.update(
                    f"Đã chọn bộ an toàn bản quyền: {anime_name} (toàn bộ {ep_end} tập đã ra).",
                    step=1, percent=7, anime=anime_name, total_eps=ep_end,
                    selected_start=ep_start, selected_end=ep_end,
                    series_total_eps=int(picked.get("total_episodes") or 0),
                )
            elif not anime_name:
                anime_name = "Anime Tu Dong"
                rep.update("Bắt đầu tải phim từ danh sách link dán vào...", step=1, percent=7, anime=anime_name)
            else:
                search_name = anime_name

            # Resolve exact aired episode count when ep_end == 0 ("ra bao nhiêu tập làm bấy nhiêu")
            series_total_eps = 0
            pre_info: dict = {}
            alt_names: list[str] = []
            if not raw_urls and ep_end < ep_start:
                rep.update(f"Đang kiểm tra số tập đã ra của {anime_name}...", step=1, percent=6, anime=anime_name)
                ep_end, pre_info = resolve_aired_episodes(anime_name, ep_start=ep_start, max_cap=24)
                series_total_eps = int(pre_info.get("total_episodes") or 0)
                if pre_info.get("search_name"):
                    search_name = pre_info["search_name"]
                if pre_info.get("alt_search"):
                    alt_names.append(str(pre_info["alt_search"]))
                rep.update(
                    f"{anime_name} hiện đã ra tới tập {ep_end} — sẽ làm trọn {ep_start}–{ep_end}.",
                    step=1, percent=7, anime=anime_name, total_eps=(ep_end - ep_start + 1),
                    selected_start=ep_start, selected_end=ep_end, series_total_eps=series_total_eps,
                )
            else:
                try:
                    pre_info = get_series_info(anime_name)
                    series_total_eps = int(pre_info.get("total_episodes") or 0)
                    if pre_info.get("alt_search"):
                        alt_names.append(str(pre_info["alt_search"]))
                    if pre_info.get("search_name"):
                        alt_names.append(str(pre_info["search_name"]))
                    if series_total_eps:
                        rep.state["series_total_eps"] = series_total_eps
                except Exception:
                    pass
            if anime_name and anime_name != search_name:
                alt_names.append(anime_name)

            router = FreeLLMRouter()
            slug = _slug(anime_name)
            proj = Path(args.workdir or (Path.home() / f"anime-agent-jobs/{slug}")).resolve()
            raw_dir, work_root, out_dir = proj / "raw", proj / "work", proj / "out"
            raw_dir.mkdir(parents=True, exist_ok=True)
            work_root.mkdir(parents=True, exist_ok=True)
            out_dir.mkdir(parents=True, exist_ok=True)

            raw_files: list[Path] = []
            if raw_urls:
                for idx, u in enumerate(raw_urls, 1):
                    rep.update(f"Đang tải tập {ep_start+idx-1} từ link {idx}/{len(raw_urls)}...",
                               step=1, percent=7 + int(13 * (idx-1) / len(raw_urls)), ep_now=idx)
                    dl = download_web_url(u, raw_dir / f"_u{idx:02d}")
                    if not dl:
                        raise RuntimeError(f"Không tải được nguồn ở dòng {idx} (tập {ep_start + idx - 1}).")
                    src = max(dl, key=lambda p: p.stat().st_size)
                    dst = raw_dir / f"ep{ep_start+idx-1:02d}{src.suffix.lower()}"
                    src.replace(dst)
                    raw_files.append(dst)
                    rep.state["downloaded_eps"] = len(raw_files)
            else:
                eps = list(range(ep_start, ep_end + 1))
                done_dl = 0
                rep.update(
                    f"Đang tải song song {len(eps)} tập ({ep_start}–{ep_end})...",
                    step=1, percent=8, ep_now=1, selected_start=ep_start, selected_end=ep_end, series_total_eps=series_total_eps,
                )

                def _on_ep(ep_num: int, p: Path, _n_eps: int = len(eps)) -> None:
                    nonlocal done_dl
                    done_dl += 1
                    mb = p.stat().st_size / (1024 * 1024)
                    rep.update(
                        f"Đã tải xong tập {ep_num} ({mb:.0f} MB) — hoàn thành {done_dl}/{_n_eps} tập.",
                        step=1, percent=8 + int(12 * done_dl / _n_eps), ep_now=done_dl, downloaded_eps=done_dl,
                    )

                missing_eps: list[int] = []
                raw_files = auto_download_episodes(
                    search_name, eps, raw_dir, max_workers=3,
                    on_ep_done=_on_ep, missing_out=missing_eps, alt_names=alt_names,
                )
            if raw_urls:
                missing_eps = []
                found_eps = list(range(ep_start, ep_start + len(raw_files)))
            else:
                found_eps = [ep for ep in eps if ep not in set(missing_eps)]

            if not raw_files:
                raise RuntimeError(f"Không tải được tập nào cho {anime_name}.")

            total_eps = len(raw_files)
            miss_note = f" (thiếu nguồn: tập {', '.join(map(str, missing_eps))})" if missing_eps else ""
            rep.update(
                f"Đã xác minh & tải {total_eps}/{len(eps) if not raw_urls else total_eps} tập{miss_note}.",
                step=1, percent=20, total_eps=total_eps, downloaded_eps=total_eps,
                source_verified=True, found_eps=found_eps, missing_eps=missing_eps, completed_eps=0,
            )
            ep_mp4s: list[Path] = []
            review_eps: list[dict] = []
            prev_summary = ""
            story_excerpt = ""
            from recap_agent import analyze_episode_audio

            for idx, vpath in enumerate(raw_files, 1):
                base_pct = 20 + int(68 * (idx - 1) / total_eps)
                span = max(8, int(68 / total_eps))
                ep_work = work_root / f"ep{idx:02d}"
                ep_work.mkdir(parents=True, exist_ok=True)
                ep_mp4 = out_dir / f"ep{idx:02d}_final.mp4"

                if ep_mp4.exists() and ep_mp4.stat().st_size > 1_000_000:
                    rep.update(
                        f"Dùng lại tập {idx}/{total_eps} đã dựng sẵn từ điểm dừng trước...",
                        step=5, percent=base_pct + int(span * 0.92), ep_now=idx,
                    )
                    sb_cached: dict = {}
                    for cand_sb in (ep_work / "storyboard_timed.json", ep_work / "storyboard.json"):
                        if cand_sb.exists():
                            try:
                                sb_cached = json.loads(cand_sb.read_text(encoding="utf-8"))
                                break
                            except Exception:
                                pass
                    if sb_cached.get("beats"):
                        prev_summary = " ".join(str(b.get("text") or "") for b in sb_cached["beats"][-3:])[:400]
                else:
                    def _on_stage(st_num: int, _i: int = idx, _b: int = base_pct, _s: int = span, _tot: int = total_eps) -> None:
                        if st_num == 2:
                            rep.update(f"Đang đọc lời thoại & chụp khung hình tập {_i}/{_tot}...", step=2, percent=_b + int(_s * 0.15), ep_now=_i, total_eps=_tot)
                        elif st_num == 3:
                            rep.update(f"AI đang xem cảnh & viết lời kể tiếng Việt tập {_i}/{_tot}...", step=3, percent=_b + int(_s * 0.35), ep_now=_i)

                    sb_cached = generate_episode_storyboard(
                        router, anime_name, idx, vpath, ep_work,
                        prev_summary=prev_summary, on_stage=_on_stage, anime_info=pre_info,
                    )
                    prev_summary = " ".join(b["text"] for b in sb_cached["beats"][-3:])[:400]

                    rep.update(f"Đang đọc lồng tiếng giọng Ngọc Huyền cho tập {idx}/{total_eps}...", step=4, percent=base_pct + int(span * 0.40), ep_now=idx)
                    def report_edit(stage, done, total):
                        if stage == "voice":
                            msg = f"Đã đọc {done}/{total} cụm lời cho tập {found_eps[idx-1]}."
                            fraction = .40 + .18 * done / total
                        else:
                            msg = (f"Đã khớp hình với lời {done}/{total} đoạn của tập {found_eps[idx-1]}."
                                   if done else f"Đang dò chuyển cảnh và chia hình cho {total} đoạn lời.")
                            fraction = .59 + .20 * done / total
                        rep.update(msg, step=4 if stage == "voice" else 5,
                                   percent=base_pct + int(span * fraction), ep_now=idx)

                    synth_voice(idx, sb_cached, ep_work, engine=args.voice, router=router, progress=report_edit)

                    rep.update(f"Đang cắt ghép dựng hình 2K 1440p (không phụ đề) tập {idx}/{total_eps}...", step=5, percent=base_pct + int(span * 0.80), ep_now=idx)
                    def shot_progress(done, total):
                        message = (f"Đã xuất {done}/{total} cảnh 2K của tập {found_eps[idx-1]}."
                                   if done < total else f"Đã xuất {total} cảnh. Đang ghép tiếng và đối chiếu hình gốc.")
                        rep.update(message, step=5, percent=base_pct+int(span*(.80+.14*done/total)), ep_now=idx)
                    render_episode(idx, ep_work, ep_mp4, watermark=args.watermark, progress=shot_progress)

                    rep.update(f"Đang tự kiểm tra lỗi hình & phụ đề tập {idx}/{total_eps}...", step=6, percent=base_pct + int(span * 0.95), ep_now=idx)
                    grids = build_qa_grids(ep_mp4, out_dir / "qa_grids", idx)
                    ai_vision_qa(router, grids, idx)

                    try:
                        from thumbnail_studio import harvest_clean_candidates
                        harvest_clean_candidates(idx, vpath, sb_cached, out_dir / "thumb_candidates")
                    except Exception:
                        pass

                if idx == 1:
                    story_excerpt = " ".join(str(b.get("text") or "") for b in (sb_cached.get("beats") or [])[:2])
                ep_mp4s.append(ep_mp4)
                rep.state["completed_eps"] = len(ep_mp4s)
                rep.state["resumable"] = True

                # Extract compact review metadata (beats + ffmpeg audio pause check)
                try:
                    t_sb_p = ep_work / "storyboard_timed.json"
                    t_sb = json.loads(t_sb_p.read_text(encoding="utf-8")) if t_sb_p.exists() else (sb_cached or {})
                    audit = analyze_episode_audio(ep_mp4, t_sb, ep_work / "audio_audit.json")
                    edit_report_path = ep_work / "edit_audit.json"
                    if edit_report_path.is_file():
                        edit_report = json.loads(edit_report_path.read_text(encoding="utf-8"))
                    else:
                        edit_report = audit_transformative_video(ep_mp4, float(t_sb.get("source_duration", 0)), t_sb)
                        if "warning" not in edit_report:
                            edit_report_path.write_text(json.dumps(edit_report, ensure_ascii=False), encoding="utf-8")
                    beats_out = review_narration(t_sb)
                    frame_check = ep_work / "frame_alignment.json"
                    review_eps.append({
                        **({"frame_alignment": json.loads(frame_check.read_text(encoding="utf-8"))} if frame_check.is_file() else {}),
                        "ep": idx,
                        "label": f"Tập {found_eps[idx-1]}",
                        "duration_sec": round(float(t_sb.get("audio_duration") or beats_out[-1]["end"])*30)/30
                                        if beats_out else 0.0,
                        "has_video": False,
                        "audio_analyzed": bool(audit.get("audio_analyzed")),
                        "audio_note": audit.get("note") or "Chưa phân tích",
                        "warnings": (audit.get("warnings") or []) + (
                            [] if edit_report.get("passed") else [
                                edit_report.get("warning") or "Cần xem lại thời lượng, nhịp dựng và phần cuối lời kể."
                            ]
                        ),
                        "beats": beats_out,
                    })
                except Exception:
                    pass

                if args.cleanup_raw:
                    vpath.unlink(missing_ok=True)
                    shutil.rmtree(ep_work / "tts", ignore_errors=True)
                    shutil.rmtree(ep_work / "scene_evidence", ignore_errors=True)
                    shutil.rmtree(ep_work / "sheets" / "_frames", ignore_errors=True)

            rep.update("Đang ghép video & thiết kế 3 phương án ảnh bìa chuyên nghiệp (chấm điện thoại 192×108)...", step=7, percent=91, ep_now=total_eps)
            aio = assemble_all_in_one(
                ep_mp4s, out_dir, slug,
                router=router, anime_title=anime_name, work_root=work_root, raw_dir=raw_dir,
                ep_start=ep_start, ep_end=ep_start + total_eps - 1,
            )

            ep_label = (
                "Trọn bộ" if series_total_eps and found_eps == list(range(1, series_total_eps + 1)) and pre_info.get("series_status") == "FINISHED"
                else f"{total_eps} tập đã chọn"
            )
            rep.update("Đang viết tiêu đề & mô tả YouTube thật thu hút...", step=7, percent=94)
            yt_meta = build_youtube_metadata(router, anime_name, ep_label, story_excerpt, pre_info)

            if pub_mode == "preview":
                preview_dir = Path(args.stage_dir).resolve() if args.stage_dir else out_dir
                preview_dir.mkdir(parents=True, exist_ok=True)
                video_path = Path(aio["video"])
                thumb_path = Path(aio["thumbnail"])
                if preview_dir != out_dir:
                    shutil.copy2(video_path, preview_dir / video_path.name)
                    shutil.copy2(thumb_path, preview_dir / thumb_path.name)
                preview = {
                    "anime": anime_name, "episodes": found_eps,
                    "video": video_path.name, "thumbnail": thumb_path.name,
                    "duration_sec": aio["duration_sec"], "metadata": yt_meta, "review": review_eps,
                }
                (preview_dir / "preview_result.json").write_text(
                    json.dumps(preview, indent=2, ensure_ascii=False) + "\n", encoding="utf-8",
                )
                rep.update(
                    "Đã dựng xong bản xem trước. Mở lượt chạy để tải MP4 khi gói video sẵn sàng.",
                    step=7, percent=100, status="done",
                )
                return

            yt_url, yt_id = "", ""
            status_text = "Đã làm xong"
            copyright_res: dict = {}
            up: dict = {}
            scheduled_vn = ""
            scheduled_ts = 0
            cfg_now = json.loads(config_file.read_text(encoding="utf-8")) if config_file.exists() else {}
            golden_slot = str(getattr(args, "golden_slot", "") or cfg_now.get("golden_hour_slot") or "auto").strip()
            stage_dir = Path(args.stage_dir).resolve() if getattr(args, "stage_dir", "") else None
            if args.upload and pub_mode != "preview":
                try:
                    up = upload_youtube_clean(
                        Path(aio["video"]), Path(aio["thumbnail"]),
                        yt_meta.get("title") or f"Tóm Tắt {anime_name} {ep_label}",
                        yt_meta.get("description") or "",
                        yt_meta.get("tags") or f"tóm tắt anime,{anime_name}",
                        schedule_vn=None,
                        test_copyright_first=test_cr_first,
                        on_progress=lambda m: rep.update(m, step=7, percent=96),
                        privacy=(pub_mode if pub_mode in ("golden_hour", "private", "public") else "public"),
                        golden_slot=golden_slot,
                        stage_dir=stage_dir,
                    )
                except CopyrightBlockedError as cbe:
                    add_copyright_blacklist(blacklist_file, anime_name, cbe.label)
                    shutil.rmtree(proj, ignore_errors=True)
                    if attempt == 0:
                        rep.update(
                            f"Bộ {anime_name} dính bản quyền ({cbe.label}) — đã xóa bản test riêng tư, tự bỏ qua và chuyển sang bộ khác!",
                            step=1, percent=4, anime="",
                        )
                        anime_name, search_name, raw_urls = "", "", []
                        ep_start, ep_end = 1, 0
                        continue
                    rep.update(
                        f"Bộ {anime_name} cũng dính bản quyền ({cbe.label}) — đã xóa bản test và lưu vào danh sách tránh.",
                        step=7, percent=100, status="done",
                    )
                    print(json.dumps({"status": "skipped_copyright", "anime": anime_name, "reason": cbe.label}, ensure_ascii=False))
                    return
                except Exception as up_exc:
                    if stage_dir is not None and Path(aio["video"]).is_file():
                        try:
                            stage_dir.mkdir(parents=True, exist_ok=True)
                            shutil.copy2(Path(aio["video"]), stage_dir / "video.mp4")
                            if Path(aio["thumbnail"]).is_file():
                                shutil.copy2(Path(aio["thumbnail"]), stage_dir / "thumbnail.jpg")
                            rescue_meta = {
                                "anime": anime_name,
                                "ep_start": ep_start,
                                "ep_end": ep_start + total_eps - 1,
                                "episodes": found_eps,
                                "title": yt_meta.get("title") or f"Tóm Tắt {anime_name} {ep_label}",
                                "description": yt_meta.get("description") or "",
                                "tags": yt_meta.get("tags") or f"tóm tắt anime,{anime_name}",
                                "duration_sec": aio.get("duration_sec", 0),
                                "publish_mode": pub_mode,
                                "upload_error": str(up_exc)[:600],
                                "saved_at": datetime.now(timezone(timedelta(hours=7))).strftime("%H:%M %d/%m/%Y"),
                            }
                            (stage_dir / "rescue_meta.json").write_text(
                                json.dumps(rescue_meta, indent=2, ensure_ascii=False) + "\n", encoding="utf-8",
                            )
                            rep.state["rescue_artifact"] = f"akame-rescue-{rep.run_id}" if rep.run_id else "akame-rescue"
                            print(f"[RESCUE_SAVED] Đã giữ an toàn video 2K tại {stage_dir / 'video.mp4'} trước khi báo lỗi đăng YouTube.", flush=True)
                        except Exception as r_exc:
                            print(f"[RESCUE_WARN] Không lưu được bản cứu hộ: {r_exc}", flush=True)
                    raise
                yt_id = up.get("video_id", "")
                yt_url = up.get("url") or (f"https://youtu.be/{yt_id}" if yt_id else "")
                scheduled_vn = str(up.get("scheduled_vn") or "")
                scheduled_ts = int(up.get("scheduled_ts") or 0)
                actual_priv = str(up.get("privacyStatus") or ("private" if pub_mode == "private" else "public")).lower()
                if actual_priv == "scheduled" and scheduled_vn:
                    status_text = f"Sạch bản quyền · Hẹn tự đăng giờ vàng {scheduled_vn} giờ VN (tắt chuông)"
                elif actual_priv == "private" and pub_mode != "private":
                    status_text = "Đã đăng Riêng tư (chưa xác nhận xong bản quyền để mở công khai)"
                else:
                    status_text = "Đã đăng Riêng tư trên YouTube" if actual_priv == "private" else "Đã đăng YouTube (tắt thông báo)"
                copyright_res = up.get("copyright") or {}
                if yt_id and not copyright_res:
                    rep.update("Đang tự kiểm tra bản quyền trên YouTube (chờ xử lý xong)...", step=7, percent=98)
                    copyright_res = check_copyright_youtube(yt_id, wait_s=900, min_wait_s=180)
                print(f"[COPYRIGHT] {copyright_res.get('label')}", flush=True)

            # Check AniList whether series is 100% FULL (FINISHED & done_up_to >= total_episodes)
            try:
                info = get_series_info(anime_name)
            except Exception:
                info = {"total_episodes": 0, "series_status": "UNKNOWN"}

            done_up_to = ep_start + total_eps - 1
            rec_check = {
                "done_up_to": done_up_to,
                "total_episodes": int(info.get("total_episodes") or 0),
                "series_status": str(info.get("series_status") or "UNKNOWN"),
                "youtube_url": yt_url,
                "video_path": aio["video"],
            }
            clean_res = cleanup_if_full_series(rec_check, proj_dir=proj, require_uploaded=bool(args.upload))
            t_entry = _upsert_tracked(
                tracked_file, anime_name, search_name, done_up_to, yt_url, info, cleaned_full=clean_res["cleaned"],
            )

            sec = int(round(aio["duration_sec"]))
            mm, ss = divmod(sec, 60)
            hh, mm = divmod(mm, 60)
            dur_text = f"{hh} giờ {mm:02d} phút" if hh else f"{mm} phút {ss:02d} giây"
            vn_now = datetime.now(timezone(timedelta(hours=7)))
            vn_date = vn_now.strftime("%d/%m/%Y")
            if isinstance(copyright_res, dict) and copyright_res and not copyright_res.get("checked_text"):
                copyright_res["checked_text"] = vn_now.strftime("%H:%M %d/%m/%Y")

            ep_range_str = f"Tập {ep_start}–{done_up_to}" if done_up_to > ep_start else f"Tập {ep_start}"
            review_id = f"{slug}_{rep.run_id or vn_now.strftime('%Y%m%d%H%M')}"
            saved_priv = (
                str(up.get("privacyStatus") or "").lower()
                if args.upload and (yt_url or scheduled_vn)
                else ("private" if pub_mode == "private" else ("public" if yt_url else "preview"))
            ) or ("public" if yt_url else "preview")
            has_review_pub = False
            if review_eps:
                has_review_pub = rep.publish_json(f"reviews/{review_id}.json", {
                    "job_id": review_id,
                    "anime": anime_name,
                    "title": yt_meta.get("title") or f"Tóm Tắt {anime_name} {ep_label}",
                    "ep_range": ep_range_str,
                    "youtube_url": yt_url,
                    "youtube_id": yt_id,
                    "privacy": saved_priv,
                    "scheduled_vn": scheduled_vn,
                    "episodes": review_eps,
                })

            if saved_priv == "scheduled" and scheduled_vn:
                pending_file = Path(getattr(args, "pending", str(Path(__file__).resolve().parent / "pending_publish.json"))).resolve()
                pending_list: list[dict] = json.loads(pending_file.read_text(encoding="utf-8")) if pending_file.exists() else []
                pending_list = [p for p in pending_list if p.get("id") != review_id]
                pending_list.insert(0, {
                    "id": review_id,
                    "review_id": review_id if has_review_pub else "",
                    "anime": anime_name,
                    "title": yt_meta.get("title") or f"Tóm Tắt {anime_name} {ep_label}",
                    "episodes": total_eps,
                    "ep_range": ep_range_str,
                    "duration_text": dur_text,
                    "scheduled_vn": scheduled_vn,
                    "scheduled_ts": scheduled_ts,
                    "artifact_name": f"akame-golden-{rep.run_id}" if rep.run_id else f"akame-golden-{review_id}",
                    "run_id": rep.run_id,
                    "copyright": copyright_res or {"verdict": "clean", "label": "Sạch bản quyền"},
                    "created_at": vn_date,
                })
                pending_file.write_text(json.dumps(pending_list, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

            history.insert(0, {
                "id": review_id,
                "review_id": review_id if has_review_pub else "",
                "anime": anime_name,
                "title": yt_meta.get("title") or f"Tóm Tắt {anime_name} {ep_label}",
                "episodes": total_eps,
                "ep_range": ep_range_str,
                "done_up_to": done_up_to,
                "total_episodes": t_entry.get("total_episodes", 0),
                "series_status": t_entry.get("series_status", "UNKNOWN"),
                "series_full": bool(t_entry.get("series_full")),
                "cleaned_full": bool(clean_res["cleaned"]),
                "duration_text": dur_text,
                "copyright": copyright_res or None,
                "publish_mode": pub_mode,
                "privacy": saved_priv,
                "scheduled_vn": scheduled_vn,
                "youtube_url": yt_url,
                "youtube_id": yt_id,
                "status": status_text,
                "created_at": vn_date,
            })
            history_file.write_text(json.dumps(history, indent=2, ensure_ascii=False), encoding="utf-8")

            # Record last_auto_date in studio_config.json for N-day cadence scheduling
            try:
                cfg_obj = json.loads(config_file.read_text(encoding="utf-8")) if config_file.exists() else {}
                cfg_obj["last_auto_date"] = vn_now.strftime("%Y-%m-%d")
                config_file.write_text(json.dumps(cfg_obj, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
            except Exception:
                pass

            done_note = f"Hoàn thành 100% bộ {anime_name} ({ep_label})!"
            if saved_priv == "scheduled" and scheduled_vn:
                done_note += f" Đã qua test bản quyền & hẹn tự đăng khung giờ vàng {scheduled_vn} giờ VN (tắt chuông)."
            elif yt_url:
                done_note += (
                    " Đã đăng Riêng tư & quét bản quyền trên YouTube."
                    if saved_priv == "private"
                    else " Đã qua test bản quyền & đăng công khai YouTube (tắt chuông)."
                )
            if clean_res["cleaned"]:
                done_note += f" {clean_res['reason']}"
            rep.update(done_note, step=7, percent=100, status="done", youtube_url=yt_url)
            print(json.dumps({"anime": anime_name, "episodes": total_eps, "youtube_url": yt_url, "cleaned_full": clean_res["cleaned"]}, indent=2, ensure_ascii=False))
            return
    except Exception as exc:
        raw_err = str(exc).strip()[:1600]
        step_nm = rep.state.get("step_name") or ""
        friendly = humanize_error_vi(raw_err, step_nm)
        if rep.state.get("rescue_artifact"):
            friendly += " (Video 2K đã dựng xong đã được lưu an toàn trong gói cứu hộ để tải hoặc đăng lại.)"
        rep.update(friendly, status="error", error=friendly, error_summary=friendly, error_detail=raw_err)
        raise


def cmd_check_copyright(args: argparse.Namespace) -> None:
    """Re-check copyright status of an existing YouTube video and update done_history.json (24/7 Cloud)."""
    from datetime import datetime, timedelta, timezone

    vid = str(args.video_id or "").strip()
    if not vid:
        raise ValueError("Thiếu video_id YouTube cần kiểm tra bản quyền.")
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
            updated = True
    if updated:
        history_file.write_text(json.dumps(history, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({"video_id": vid, "updated_history": updated, "copyright": res}, indent=2, ensure_ascii=False))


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
    p_run.add_argument("--upload", action="store_true", help="Tự đăng YouTube 1 phát (--privacy public --no-notify)")
    p_run.add_argument("--schedule-vn", default=None, help='Hẹn giờ VN "YYYY-MM-DD HH:MM" (ngủ chờ tới giờ rồi up 1 phát)')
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

    p_auto = sub.add_parser("auto")
    p_auto.add_argument("--anime", default="", help="Để trống để tự chọn phim hot chưa làm")
    p_auto.add_argument("--ep-start", type=int, default=1)
    p_auto.add_argument("--ep-end", type=int, default=0, help="0 = tự động làm toàn bộ tập đã ra")
    p_auto.add_argument("--urls", default="", help="Mỗi dòng 1 link nếu muốn dán sẵn")
    p_auto.add_argument("--voice", choices=["auto", "nh40", "edge"], default="auto")
    p_auto.add_argument("--watermark", default="akame review")
    p_auto.add_argument("--workdir", default=None)
    p_auto.add_argument("--status-file", default="s2_status.json", help="Tên tệp trạng thái trên nhánh s2-status")
    p_auto.add_argument("--history", default=str(Path(__file__).resolve().parent / "done_history.json"))
    p_auto.add_argument("--tracked", default=str(Path(__file__).resolve().parent / "tracked_series.json"))
    p_auto.add_argument("--blacklist", default=str(Path(__file__).resolve().parent / "copyright_blacklist.json"))
    p_auto.add_argument("--config", default=str(Path(__file__).resolve().parent / "studio_config.json"))
    p_auto.add_argument("--pending", default=str(Path(__file__).resolve().parent / "pending_publish.json"))
    p_auto.add_argument("--stage-dir", default="", help="Thư mục lưu gói video sạch bản quyền chờ đăng đúng giờ vàng")
    p_auto.add_argument("--golden-slot", default="", help="Khung giờ vàng VN: auto | 11:30 | 18:30 | 20:00 | now")
    p_auto.add_argument("--check-new-eps", action="store_true", help="Chỉ tự tìm tập mới cho các bộ đang theo dõi")
    p_auto.add_argument("--upload", action="store_true")
    p_auto.add_argument("--publish-mode", choices=["golden_hour", "public", "private", "preview"], default="")
    p_auto.add_argument("--no-test-copyright", action="store_true", help="Bỏ qua bước đăng riêng tư test bản quyền trước")
    p_auto.add_argument("--cleanup-raw", action="store_true", help="Xóa file thô sau khi dựng xong từng tập để tránh đầy ổ đĩa")
    p_auto.set_defaults(func=cmd_auto)

    args = ap.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
