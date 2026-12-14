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
    build_qa_grids,
    generate_episode_storyboard,
    render_episode,
    synth_voice,
    upload_youtube_clean,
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
    qa_reports = []
    for idx, vpath in enumerate(raw_files, 1):
        ep_work = work_root / f"ep{idx:02d}"
        ep_work.mkdir(parents=True, exist_ok=True)
        sb = generate_episode_storyboard(router, args.anime, idx, vpath, ep_work, prev_summary=prev_summary, language=args.lang)
        prev_summary = " ".join(b["text"] for b in sb["beats"][-3:])[:400]
        synth_voice(idx, sb, ep_work, engine=args.voice)
        ep_mp4 = out_dir / f"ep{idx:02d}_final.mp4"
        render_episode(idx, ep_work, ep_mp4, watermark=args.watermark)
        grids = build_qa_grids(ep_mp4, out_dir / "qa_grids", idx)
        qa_reports.append({"ep": idx, "qa": ai_vision_qa(router, grids, idx)})
        ep_mp4s.append(ep_mp4)

    # 3. Assemble All In One + metadata
    aio = assemble_all_in_one(ep_mp4s, out_dir, slug)
    meta_prompt = (
        f"Tạo tiêu đề YouTube tiếng Việt (<=96 ký tự, cuốn hút, né từ nhạy cảm bạo lực/khủng bố), "
        f"mô tả ngắn hay không phân tích phim, và tags (<=450 ký tự) cho bộ anime All In One '{args.anime}' ({len(ep_mp4s)} tập).\n"
        'Trả JSON: {"title": "...", "description": "...", "tags": "tag1,tag2,..."}'
    )
    yt_meta, _ = router.generate_json(meta_prompt, high_iq=False)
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
    """Publishes real-time plain-Vietnamese progress to `s2_status.json` on branch `s2-status` when running on GitHub Actions."""

    def __init__(self, anime: str, total_eps: int) -> None:
        import os
        import threading
        from datetime import datetime, timedelta, timezone

        self._lock = threading.Lock()
        self.tz = timezone(timedelta(hours=7))
        self.token = os.environ.get("GITHUB_TOKEN", "").strip()
        self.repo = os.environ.get("GITHUB_REPOSITORY", "").strip()
        self.run_id = os.environ.get("GITHUB_RUN_ID", "").strip()
        self.branch = "s2-status"
        self._file_sha: str | None = None
        self._branch_ready = False
        now = datetime.now(self.tz).strftime("%H:%M %d/%m/%Y")
        self.state: dict = {
            "status": "running",
            "run_id": self.run_id,
            "anime": anime or "Đang tự chọn phim hot nhất...",
            "step": 1,
            "step_name": STEPS_VI[0],
            "current_ep": 0,
            "total_eps": total_eps,
            "percent": 2,
            "message": "Máy chủ 24/7 đã khởi động xong, bắt đầu xử lý...",
            "started_at": now,
            "updated_at": now,
            "logs": [],
            "error": "",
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
                cur = self._gh("GET", f"/contents/s2_status.json?ref={self.branch}")
                self._file_sha = cur.get("sha")
            except Exception:
                pass

    def _push_locked(self) -> None:
        if not self.token or not self.repo:
            return
        import base64

        for _ in range(2):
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
                res = self._gh("PUT", "/contents/s2_status.json", body)
                self._file_sha = (res.get("content") or {}).get("sha") or self._file_sha
                return
            except Exception:
                self._file_sha = None

    def update(
        self,
        msg: str,
        step: int | None = None,
        percent: int | None = None,
        ep_now: int | None = None,
        anime: str | None = None,
        total_eps: int | None = None,
        status: str | None = None,
        error: str | None = None,
        youtube_url: str | None = None,
    ) -> None:
        from datetime import datetime

        with self._lock:
            now = datetime.now(self.tz)
            if anime is not None:
                self.state["anime"] = anime
            if total_eps is not None:
                self.state["total_eps"] = total_eps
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
            if youtube_url is not None:
                self.state["youtube_url"] = youtube_url
            self.state["message"] = msg
            self.state["updated_at"] = now.strftime("%H:%M %d/%m/%Y")
            self.state["logs"].append(f"[{now.strftime('%H:%M:%S')}] {msg}")
            if len(self.state["logs"]) > 40:
                del self.state["logs"][:-40]
            print(f"[S2 {self.state['percent']:3d}%] {msg}", flush=True)
            self._push_locked()


def cmd_auto(args: argparse.Namespace) -> None:
    """100% hands-free run: auto-pick next hot anime not in done_history.json -> make video -> upload -> record."""
    from datetime import datetime, timedelta, timezone
    from anime_finder import pick_best_hot_anime

    history_file = Path(args.history).resolve()
    history: list[dict] = []
    if history_file.exists():
        try:
            history = json.loads(history_file.read_text(encoding="utf-8"))
        except Exception:
            history = []

    anime_name = (args.anime or "").strip()
    search_name = anime_name
    ep_start = max(1, int(args.ep_start))
    ep_end = max(ep_start, int(args.ep_end))
    raw_urls = [ln.strip() for ln in (args.urls or "").splitlines() if ln.strip().startswith(("http://", "https://", "magnet:"))]

    rep = _CloudStatusReporter(anime_name, len(raw_urls) if raw_urls else (ep_end - ep_start + 1))

    try:
        if not anime_name and not raw_urls:
            rep.update("Đang tự tìm bộ phim đang hot chưa từng làm...", step=1, percent=4)
            done_set = {str(x.get("anime", "")).strip() for x in history}
            picked = pick_best_hot_anime(done_set, target_eps=(ep_end - ep_start + 1))
            anime_name = picked["title"]
            search_name = picked["search_name"]
            ep_start = 1
            ep_end = picked["episodes"]
            rep.update(
                f"Đã chọn bộ đang hot: {anime_name} ({ep_end} tập).",
                step=1, percent=7, anime=anime_name, total_eps=ep_end,
            )
        elif not anime_name:
            anime_name = "Anime Tu Dong"
            rep.update("Bắt đầu tải phim từ danh sách link dán vào...", step=1, percent=7, anime=anime_name)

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
                rep.update(f"Đang tải tập {idx}/{len(raw_urls)} từ link dán vào...", step=1, percent=7 + int(13 * idx / len(raw_urls)), ep_now=idx)
                dl = download_web_url(u, raw_dir / f"_u{idx:02d}")
                if dl:
                    src = max(dl, key=lambda p: p.stat().st_size)
                    dst = raw_dir / f"ep{idx:02d}{src.suffix.lower()}"
                    src.replace(dst)
                    raw_files.append(dst)
        else:
            eps = list(range(ep_start, ep_end + 1))
            done_dl = 0
            rep.update(f"Đang tải song song {len(eps)} tập (3 tập cùng lúc cho nhanh)...", step=1, percent=8, ep_now=1)

            def _on_ep(ep_num: int, p: Path) -> None:
                nonlocal done_dl
                done_dl += 1
                mb = p.stat().st_size / (1024 * 1024)
                rep.update(
                    f"Đã tải xong tập {ep_num} ({mb:.0f} MB) — hoàn thành {done_dl}/{len(eps)} tập.",
                    step=1, percent=8 + int(12 * done_dl / len(eps)), ep_now=done_dl,
                )

            try:
                raw_files = auto_download_episodes(search_name, eps, raw_dir, max_workers=3, on_ep_done=_on_ep)
            except Exception:
                if search_name != anime_name:
                    raw_files = auto_download_episodes(anime_name, eps, raw_dir, max_workers=3, on_ep_done=_on_ep)
                else:
                    raise

        if not raw_files:
            raise RuntimeError(f"Không tải được tập nào cho {anime_name}.")

        total_eps = len(raw_files)
        ep_mp4s: list[Path] = []
        prev_summary = ""
        for idx, vpath in enumerate(raw_files, 1):
            base_pct = 20 + int(68 * (idx - 1) / total_eps)
            span = max(8, int(68 / total_eps))
            ep_work = work_root / f"ep{idx:02d}"
            ep_work.mkdir(parents=True, exist_ok=True)

            def _on_stage(st_num: int, _i=idx, _b=base_pct, _s=span) -> None:
                if st_num == 2:
                    rep.update(f"Đang đọc lời thoại & chụp khung hình tập {_i}/{total_eps}...", step=2, percent=_b + int(_s * 0.15), ep_now=_i, total_eps=total_eps)
                elif st_num == 3:
                    rep.update(f"AI đang xem cảnh & viết lời kể tiếng Việt tập {_i}/{total_eps}...", step=3, percent=_b + int(_s * 0.35), ep_now=_i)

            sb = generate_episode_storyboard(router, anime_name, idx, vpath, ep_work, prev_summary=prev_summary, on_stage=_on_stage)
            prev_summary = " ".join(b["text"] for b in sb["beats"][-3:])[:400]

            rep.update(f"Đang đọc lồng tiếng giọng Ngọc Huyền cho tập {idx}/{total_eps}...", step=4, percent=base_pct + int(span * 0.58), ep_now=idx)
            synth_voice(idx, sb, ep_work, engine=args.voice)

            rep.update(f"Đang cắt ghép dựng hình 1080p tập {idx}/{total_eps}...", step=5, percent=base_pct + int(span * 0.80), ep_now=idx)
            ep_mp4 = out_dir / f"ep{idx:02d}_final.mp4"
            render_episode(idx, ep_work, ep_mp4, watermark=args.watermark)

            rep.update(f"Đang tự kiểm tra lỗi hình & phụ đề tập {idx}/{total_eps}...", step=6, percent=base_pct + int(span * 0.95), ep_now=idx)
            grids = build_qa_grids(ep_mp4, out_dir / "qa_grids", idx)
            ai_vision_qa(router, grids, idx)
            ep_mp4s.append(ep_mp4)

            if args.cleanup_raw:
                vpath.unlink(missing_ok=True)
                shutil.rmtree(ep_work / "tts", ignore_errors=True)
                shutil.rmtree(ep_work / "sheets" / "_frames", ignore_errors=True)

        rep.update("Đang ghép thành 1 video đầy đủ và tạo ảnh bìa...", step=7, percent=91, ep_now=total_eps)
        aio = assemble_all_in_one(ep_mp4s, out_dir, slug)

        rep.update("Đang viết tiêu đề & mô tả YouTube thật thu hút...", step=7, percent=94)
        meta_prompt = (
            f"Viết tiêu đề YouTube tiếng Việt thật cuốn hút (dưới 92 ký tự, né từ bạo lực nhạy cảm), "
            f"mô tả ngắn gọn dễ hiểu (không phân tích phim), và từ khóa (dưới 400 ký tự) "
            f"cho video tóm tắt trọn bộ anime '{anime_name}' ({len(ep_mp4s)} tập).\n"
            'Trả JSON: {"title": "...", "description": "...", "tags": "tag1,tag2,..."}'
        )
        try:
            yt_meta, _ = router.generate_json(meta_prompt, high_iq=False)
        except Exception:
            yt_meta = {
                "title": f"Tóm Tắt Anime {anime_name} Full {len(ep_mp4s)} Tập Cực Cuốn",
                "description": f"Tóm tắt trọn bộ {anime_name} liền mạch, dễ hiểu từ đầu đến cuối.",
                "tags": f"tóm tắt anime,{anime_name},review anime,anime full",
            }

        yt_url, yt_id = "", ""
        status_text = "Đã làm xong"
        if args.upload:
            rep.update("Đang tự đăng lên YouTube (công khai, tắt thông báo người đăng ký cũ)...", step=7, percent=97)
            up = upload_youtube_clean(
                Path(aio["video"]), Path(aio["thumbnail"]),
                yt_meta.get("title") or f"Tóm Tắt {anime_name} Full",
                yt_meta.get("description") or "",
                yt_meta.get("tags") or f"tóm tắt anime,{anime_name}",
                schedule_vn=None,
            )
            yt_id = up.get("video_id", "")
            yt_url = up.get("url") or (f"https://youtu.be/{yt_id}" if yt_id else "")
            status_text = "Đã đăng YouTube (tắt thông báo)"

        sec = int(round(aio["duration_sec"]))
        mm, ss = divmod(sec, 60)
        hh, mm = divmod(mm, 60)
        dur_text = f"{hh} giờ {mm:02d} phút" if hh else f"{mm} phút {ss:02d} giây"
        vn_date = datetime.now(timezone(timedelta(hours=7))).strftime("%d/%m/%Y")

        history.insert(0, {
            "anime": anime_name,
            "title": yt_meta.get("title") or f"Tóm Tắt {anime_name} Full",
            "episodes": len(ep_mp4s),
            "duration_text": dur_text,
            "youtube_url": yt_url,
            "youtube_id": yt_id,
            "status": status_text,
            "created_at": vn_date,
        })
        history_file.write_text(json.dumps(history, indent=2, ensure_ascii=False), encoding="utf-8")
        rep.update(
            f"Hoàn thành 100% bộ {anime_name}!" + (" Đã đăng lên YouTube." if yt_url else ""),
            step=7, percent=100, status="done", youtube_url=yt_url,
        )
        print(json.dumps({"anime": anime_name, "episodes": len(ep_mp4s), "youtube_url": yt_url}, indent=2, ensure_ascii=False))
    except Exception as exc:
        err_txt = str(exc).strip()[:280]
        rep.update(f"Gặp trục trặc: {err_txt}", status="error", error=err_txt)
        raise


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

    p_auto = sub.add_parser("auto")
    p_auto.add_argument("--anime", default="", help="Để trống để tự chọn phim hot chưa làm")
    p_auto.add_argument("--ep-start", type=int, default=1)
    p_auto.add_argument("--ep-end", type=int, default=8)
    p_auto.add_argument("--urls", default="", help="Mỗi dòng 1 link nếu muốn dán sẵn")
    p_auto.add_argument("--voice", choices=["auto", "nh40", "edge"], default="auto")
    p_auto.add_argument("--watermark", default="akame review")
    p_auto.add_argument("--workdir", default=None)
    p_auto.add_argument("--history", default=str(Path(__file__).resolve().parent / "done_history.json"))
    p_auto.add_argument("--upload", action="store_true")
    p_auto.add_argument("--cleanup-raw", action="store_true", help="Xóa file thô sau khi dựng xong từng tập để tránh đầy ổ đĩa")
    p_auto.set_defaults(func=cmd_auto)

    args = ap.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
