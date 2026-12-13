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

    if not anime_name and not raw_urls:
        done_set = {str(x.get("anime", "")).strip() for x in history}
        picked = pick_best_hot_anime(done_set, target_eps=(ep_end - ep_start + 1))
        anime_name = picked["title"]
        search_name = picked["search_name"]
        ep_start = 1
        ep_end = picked["episodes"]
        print(f"[AUTO_PICK] {anime_name} (eps 1..{ep_end})", flush=True)
    elif not anime_name:
        anime_name = "Anime Tu Dong"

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
            dl = download_web_url(u, raw_dir / f"_u{idx:02d}")
            if dl:
                src = max(dl, key=lambda p: p.stat().st_size)
                dst = raw_dir / f"ep{idx:02d}{src.suffix.lower()}"
                src.replace(dst)
                raw_files.append(dst)
    else:
        eps = list(range(ep_start, ep_end + 1))
        try:
            raw_files = auto_download_episodes(search_name, eps, raw_dir, max_workers=3)
        except Exception:
            if search_name != anime_name:
                raw_files = auto_download_episodes(anime_name, eps, raw_dir, max_workers=3)
            else:
                raise

    if not raw_files:
        raise RuntimeError(f"Không tải được tập nào cho {anime_name}.")

    ep_mp4s: list[Path] = []
    prev_summary = ""
    for idx, vpath in enumerate(raw_files, 1):
        ep_work = work_root / f"ep{idx:02d}"
        ep_work.mkdir(parents=True, exist_ok=True)
        sb = generate_episode_storyboard(router, anime_name, idx, vpath, ep_work, prev_summary=prev_summary)
        prev_summary = " ".join(b["text"] for b in sb["beats"][-3:])[:400]
        synth_voice(idx, sb, ep_work, engine=args.voice)
        ep_mp4 = out_dir / f"ep{idx:02d}_final.mp4"
        render_episode(idx, ep_work, ep_mp4, watermark=args.watermark)
        grids = build_qa_grids(ep_mp4, out_dir / "qa_grids", idx)
        ai_vision_qa(router, grids, idx)
        ep_mp4s.append(ep_mp4)

    aio = assemble_all_in_one(ep_mp4s, out_dir, slug)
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
    print(json.dumps({"anime": anime_name, "episodes": len(ep_mp4s), "youtube_url": yt_url}, indent=2, ensure_ascii=False))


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
    p_auto.set_defaults(func=cmd_auto)

    args = ap.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
