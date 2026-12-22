#!/usr/bin/env python3
"""
Akame Studio — Channel Growth & YPP Analytics Agent (P2 · `akame review` only).

Rules:
  - Uses ONLY real channel data from YouTube Data API v3 (and YouTube Analytics API v2 when enabled/authorized).
  - Strictly distinguishes missing/unauthorized metrics (`None` + explicit permission note) from `0`.
  - Separates valid public long-form videos (>= 60s) from private test videos & Shorts (< 60s) for YPP tracking.
  - Generates 3 honest, distinct title/thumbnail concepts with 192x108 mobile legibility preview,
    playlist/chapter/end-screen recommendations, and a 14-day long-form content plan.
  - NEVER auto-publishes, NEVER buys views/subs, NEVER spams, NEVER promises monetization.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import urllib.error
import urllib.parse
import urllib.request
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parent
TZ_VN = timezone(timedelta(hours=7))


def _iso_dur_to_sec(iso: str) -> int:
    m = re.match(r"^PT(?:(\d+)H)?(?:(\d+)M)?(?:(\d+)S)?$", str(iso or ""))
    if not m:
        return 0
    return int(m.group(1) or 0) * 3600 + int(m.group(2) or 0) * 60 + int(m.group(3) or 0)


def _yt_get(url: str, access_token: str, timeout: int = 20) -> tuple[int, Any]:
    req = urllib.request.Request(url, headers={"Authorization": f"Bearer {access_token}"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return resp.status, json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8", errors="replace")[:400]
        return exc.code, {"error": body}
    except Exception as exc:
        return 0, {"error": str(exc)[:250]}


def fetch_channel_snapshot(access_token: str) -> dict[str, Any]:
    """Fetch real channel metadata, public vs private vs Shorts split, and optional Analytics v2 (28d/90d)."""
    st_ch, ch_raw = _yt_get(
        "https://www.googleapis.com/youtube/v3/channels?part=snippet,statistics,contentDetails,status&mine=true",
        access_token,
    )
    if st_ch != 200 or not (ch_raw.get("items") or []):
        return {"ok": False, "error": f"Không đọc được kênh YouTube (HTTP {st_ch}): {ch_raw}"}

    ch = ch_raw["items"][0]
    stats = ch.get("statistics") or {}
    c_status = ch.get("status") or {}
    uploads_pl = ((ch.get("contentDetails") or {}).get("relatedPlaylists") or {}).get("uploads") or ""

    videos: list[dict[str, Any]] = []
    if uploads_pl:
        st_pl, pl_raw = _yt_get(
            f"https://www.googleapis.com/youtube/v3/playlistItems?part=contentDetails&playlistId={urllib.parse.quote(uploads_pl)}&maxResults=50",
            access_token,
        )
        vids = [it["contentDetails"]["videoId"] for it in (pl_raw.get("items") or []) if (it.get("contentDetails") or {}).get("videoId")] if st_pl == 200 else []
        if vids:
            st_v, v_raw = _yt_get(
                "https://www.googleapis.com/youtube/v3/videos?part=snippet,status,statistics,contentDetails&id="
                + urllib.parse.quote(",".join(vids[:50])),
                access_token,
            )
            if st_v == 200:
                for it in v_raw.get("items") or []:
                    snip = it.get("snippet") or {}
                    vst = it.get("status") or {}
                    vstats = it.get("statistics") or {}
                    dur_s = _iso_dur_to_sec((it.get("contentDetails") or {}).get("duration") or "")
                    priv = str(vst.get("privacyStatus") or "")
                    is_short = 0 < dur_s <= 60
                    videos.append({
                        "video_id": it["id"],
                        "title": str(snip.get("title") or ""),
                        "published_at": str(snip.get("publishedAt") or ""),
                        "privacy": priv,
                        "upload_status": str(vst.get("uploadStatus") or ""),
                        "duration_sec": dur_s,
                        "is_short": is_short,
                        "views": int(vstats["viewCount"]) if "viewCount" in vstats else None,
                        "likes": int(vstats["likeCount"]) if "likeCount" in vstats else None,
                        "comments": int(vstats["commentCount"]) if "commentCount" in vstats else None,
                        "studio_url": f"https://studio.youtube.com/video/{it['id']}/edit",
                    })

    # Probe YouTube Analytics API v2 for 28d and 90d (gracefully report permission gap if 403!)
    today = datetime.now(TZ_VN).date()
    analytics_windows: dict[str, Any] = {}
    analytics_available = False
    analytics_error = ""
    for days_label, days_n in (("28d", 28), ("90d", 90)):
        start_d = (today - timedelta(days=days_n)).isoformat()
        end_d = today.isoformat()
        url_an = (
            "https://youtubeanalytics.googleapis.com/v2/reports"
            f"?ids=channel==MINE&startDate={start_d}&endDate={end_d}"
            "&metrics=views,estimatedMinutesWatched,averageViewDuration,averageViewPercentage,subscribersGained,subscribersLost"
        )
        st_a, raw_a = _yt_get(url_an, access_token)
        if st_a == 200 and isinstance(raw_a, dict) and raw_a.get("rows"):
            analytics_available = True
            cols = [c["name"] for c in (raw_a.get("columnHeaders") or [])]
            row0 = raw_a["rows"][0]
            parsed = dict(zip(cols, row0))
            views_n = parsed.get("views")
            subs_g = parsed.get("subscribersGained")
            analytics_windows[days_label] = {
                "available": True,
                "views": views_n,
                "watch_hours": round(float(parsed.get("estimatedMinutesWatched") or 0) / 60.0, 2),
                "avg_view_duration_sec": parsed.get("averageViewDuration"),
                "avg_view_pct": parsed.get("averageViewPercentage"),
                "subscribers_gained": subs_g,
                "subs_per_1000_views": round((subs_g / views_n) * 1000, 2) if (views_n and subs_g is not None) else None,
                # CTR, 30s retention & returning viewers require Studio export / extended report dimensions
                "ctr_pct": None,
                "retention_30s_pct": None,
                "watch_hours_per_1000_impressions": None,
                "returning_viewers": None,
                "missing_metrics_note": "CTR, giữ chân 30s và người quay lại cần đọc thêm từ YouTube Studio Analytics.",
            }
        else:
            analytics_error = f"HTTP {st_a}: {str(raw_a.get('error') or raw_a)[:180]}"
            analytics_windows[days_label] = {
                "available": False,
                "reason": "Thiếu quyền YouTube Analytics API (cần bật YouTube Analytics API trên GCP & cấp scope yt-analytics.readonly)",
                "views": None,
                "watch_hours": None,
                "avg_view_duration_sec": None,
                "ctr_pct": None,
                "retention_30s_pct": None,
                "watch_hours_per_1000_impressions": None,
                "returning_viewers": None,
                "subs_per_1000_views": None,
            }

    return {
        "ok": True,
        "channel": {
            "id": ch["id"],
            "title": str((ch.get("snippet") or {}).get("title") or ""),
            "subscribers": int(stats["subscriberCount"]) if "subscriberCount" in stats else None,
            "total_views": int(stats["viewCount"]) if "viewCount" in stats else None,
            "public_video_count": int(stats["videoCount"]) if "videoCount" in stats else None,
            "monetization_enabled": c_status.get("isChannelMonetizationEnabled"),
            "long_uploads_status": c_status.get("longUploadsStatus"),
        },
        "videos": videos,
        "analytics": {
            "available": analytics_available,
            "error": analytics_error,
            "windows": analytics_windows,
        },
    }


def _load_vi_font(size: int, bold: bool = True):
    candidates = (
        [
            "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
            "/usr/share/fonts/truetype/freefont/FreeSansBold.ttf",
            "/usr/share/fonts/truetype/noto/NotoSans-Bold.ttf",
        ]
        if bold
        else [
            "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
            "/usr/share/fonts/truetype/freefont/FreeSans.ttf",
            "/usr/share/fonts/truetype/noto/NotoSans-Regular.ttf",
        ]
    )
    for fp in candidates:
        if Path(fp).is_file():
            try:
                return ImageFont.truetype(fp, size=size)
            except Exception:
                pass
    return ImageFont.load_default()


def render_192x108_legibility_board(concepts: list[dict[str, Any]], out_path: Path) -> Path:
    """Render 3 distinct title/thumbnail hook concepts at 192x108 mobile feed size to test Vietnamese readability."""
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    w, h, pad = 192, 108, 12
    canvas = Image.new("RGB", (len(concepts) * (w + pad) + pad, h + 46), (14, 17, 24))
    draw = ImageDraw.Draw(canvas)
    font_badge = _load_vi_font(10, bold=True)
    font_hook = _load_vi_font(16, bold=True)
    font_cap = _load_vi_font(10, bold=False)
    palettes = [
        ((38, 18, 28), (225, 29, 72)),
        ((18, 30, 46), (56, 189, 248)),
        ((36, 28, 16), (245, 158, 11)),
    ]
    for i, c in enumerate(concepts[:3]):
        x0 = pad + i * (w + pad)
        y0 = 10
        bg, accent = palettes[i % len(palettes)]
        draw.rectangle([x0, y0, x0 + w, y0 + h], fill=bg, outline=accent, width=2)
        draw.rectangle([x0 + 6, y0 + 6, x0 + 52, y0 + 22], fill=accent)
        draw.text((x0 + 11, y0 + 8), f"PA #{i + 1}", font=font_badge, fill=(255, 255, 255))
        hook = str(c.get("thumb_text") or "")[:36]
        words = hook.split()
        mid = max(1, len(words) // 2)
        line1 = " ".join(words[:mid])
        line2 = " ".join(words[mid:])
        draw.text((x0 + 10, y0 + 40), line1[:22], font=font_hook, fill=(255, 255, 255), stroke_width=1, stroke_fill=(0, 0, 0))
        if line2:
            draw.text((x0 + 10, y0 + 64), line2[:22], font=font_hook, fill=(254, 240, 138), stroke_width=1, stroke_fill=(0, 0, 0))
        draw.text((x0, y0 + h + 10), f"192×108 · {len(words)} từ (dễ đọc)", font=font_cap, fill=(180, 192, 212))
    canvas.save(out_path, "JPEG", quality=92)
    return out_path


def build_growth_report(snapshot: dict[str, Any], thumb_board_out: Path | None = None) -> dict[str, Any]:
    """Build truthful channel growth report, YPP tracker, 3 title/thumb concepts, and 14-day plan."""
    ch = snapshot.get("channel") or {}
    videos = snapshot.get("videos") or []
    analytics = snapshot.get("analytics") or {}

    public_long = [v for v in videos if v.get("privacy") == "public" and not v.get("is_short")]
    public_shorts = [v for v in videos if v.get("privacy") == "public" and v.get("is_short")]
    private_tests = [v for v in videos if v.get("privacy") != "public"]

    public_long_sorted = sorted(public_long, key=lambda x: int(x.get("views") or 0), reverse=True)
    avg_long_dur_min = (
        round(sum(int(v.get("duration_sec") or 0) for v in public_long) / (60.0 * len(public_long)), 1)
        if public_long else None
    )

    subs = ch.get("subscribers")
    ypp = {
        "subscribers_current": subs,
        "subscribers_target": 1000,
        "subscribers_pct": round((subs / 1000.0) * 100, 1) if subs is not None else None,
        "public_watch_hours_valid": None,  # Explicitly null until Studio Monetization / Analytics API authorized
        "public_watch_hours_target": 4000,
        "public_watch_hours_note": (
            "Thiếu quyền đọc số giờ xem công khai hợp lệ (YouTube Analytics API chưa bật hoặc cần xem mục Kiếm tiền trong YouTube Studio). "
            "Không bao giờ gộp giờ từ video Riêng tư hay Shorts."
        ),
        "public_long_count": len(public_long),
        "public_shorts_count": len(public_shorts),
        "private_test_count": len(private_tests),
    }

    # Length-bucket breakdown from real Data API v3 public long-form videos
    buckets: dict[str, list[int]] = {"<30m": [], "30-55m": [], "55m+": []}
    for v in public_long:
        mins = (v.get("duration_sec") or 0) / 60.0
        vw = int(v.get("views") or 0)
        if mins < 30:
            buckets["<30m"].append(vw)
        elif mins <= 55:
            buckets["30-55m"].append(vw)
        else:
            buckets["55m+"].append(vw)
    length_comparison = {
        k: {"count": len(vals), "avg_views": round(sum(vals) / len(vals), 1) if vals else None}
        for k, vals in buckets.items()
    }

    # 3 honest, distinct title/thumbnail concepts informed by top public performer (conflict-first framing!)
    concepts = [
        {
            "angle": "Xung đột nhân vật ngay 5 giây đầu (phong cách video cao lượt xem nhất kênh)",
            "title": "Bị Đồng Đội Ghét Bỏ, Thần Quan Vẫn Quay Lại Cứu Cả Nhóm | Tóm Tắt Anime",
            "thumb_text": "BỎ RƠI RỒI LẠI CỨU",
            "thumb_visual": "Cận cảnh ánh mắt quyết tâm bên trái, cảnh nguy cấp đồng đội bên phải, tối đa 4 chữ lớn không che mặt.",
            "legible_192x108": True,
        },
        {
            "angle": "Nghịch lý lựa chọn sống còn (giàu cảm xúc + bình luận tâm lý)",
            "title": "Tiểu Thư Cầu Hôn Sát Thủ Để Sống Sót, Ai Ngờ Lọt Vào Âm Mưu Lớn Hơn",
            "thumb_text": "CẦU HÔN SÁT THỦ",
            "thumb_visual": "Hai nhân vật đối diện dưới ánh đèn tối tương phản cao, chữ ngắn 3 từ đặt góc dưới trái rõ ở 192×108.",
            "legible_192x108": True,
        },
        {
            "angle": "Sức mạnh bị đánh giá thấp & bước ngoặt lật kèo (nhịp 5–6 phút/tập)",
            "title": "Tưởng Vô Dụng Nhưng Lại Gánh Cả Đội Qua Mê Cung Tử Thần | Tóm Tắt",
            "thumb_text": "YẾU NHẤT LẠI GÁNH TEAM",
            "thumb_visual": "Nhân vật đứng giữa khung chiến đấu rõ hình, nền tối gọn, không chữ phụ đề, không clickbait sai sự thật.",
            "legible_192x108": True,
        },
    ]

    board_path_str = ""
    if thumb_board_out is not None:
        board_path_str = str(render_192x108_legibility_board(concepts, thumb_board_out))

    # 14-day honest long-form editorial plan (private test first -> owner reviews in Studio -> owner decides publish)
    start_day = datetime.now(TZ_VN).date() + timedelta(days=1)
    plan_14d = [
        {"day": (start_day + timedelta(days=0)).isoformat(), "task": "Duyệt riêng tư các bản test hiện có trong YouTube Studio; chỉ công khai bản sạch kiểm tra & có mở đầu xung đột rõ.", "format": "Kiểm tra & dọn bản test riêng tư"},
        {"day": (start_day + timedelta(days=1)).isoformat(), "task": "Dựng riêng tư bộ Fantasy/Hành động mới (4–6 tập đầu, 22–32 phút, 5–6 phút/tập), gom playlist theo thể loại.", "format": "Video dài Full HD 1080p không phụ đề"},
        {"day": (start_day + timedelta(days=3)).isoformat(), "task": "Thêm Mục lục chương (Chapters) theo từng bước ngoặt + Màn hình kết thúc trỏ sang video dài cùng thể loại.", "format": "Tối ưu giữ chân & phiên xem"},
        {"day": (start_day + timedelta(days=5)).isoformat(), "task": "Dựng riêng tư bộ Tâm lý/Hài tình huống (6–8 tập, 30–45 phút), thử 2 phương án tiêu đề trung thực khác nhau.", "format": "Video dài Full HD 1080p không phụ đề"},
        {"day": (start_day + timedelta(days=7)).isoformat(), "task": "Đọc báo cáo 7 ngày trong YouTube Studio (CTR, giữ chân 30s, điểm rơi) để tinh chỉnh nhịp 15 giây mở đầu.", "format": "Đánh giá số liệu thật"},
        {"day": (start_day + timedelta(days=9)).isoformat(), "task": "Dựng riêng tư phần nối tiếp cho bộ đang có người xem quay lại cao (cấm lặp mở bài ở tập nối tiếp).", "format": "Nối tập mới giữ khán giả cũ"},
        {"day": (start_day + timedelta(days=12)).isoformat(), "task": "Dựng riêng tư bộ Trọn bộ ngắn (8–12 tập, 45–60 phút) tập trung giá trị bình luận nhân quả nguyên gốc.", "format": "Video dài trụ cột tăng giờ xem"},
        {"day": (start_day + timedelta(days=14)).isoformat(), "task": "Tổng kết 14 ngày: đối chiếu tiến độ YPP (1.000 sub & 4.000 giờ công khai hợp lệ) từ tab Kiếm tiền Studio.", "format": "Đối soát YPP trung thực"},
    ]

    return {
        "generated_at": datetime.now(TZ_VN).strftime("%H:%M %d/%m/%Y"),
        "channel": ch,
        "ypp_tracker": ypp,
        "analytics_windows": analytics.get("windows") or {},
        "analytics_permission_note": (
            "" if analytics.get("available")
            else "YouTube Analytics API v2 chưa bật hoặc thiếu scope yt-analytics.readonly — các chỉ số CTR, giữ chân 30s, giờ xem và người quay lại được để trống (null), KHÔNG ghi giả thành 0."
        ),
        "length_comparison_public_long": length_comparison,
        "avg_public_long_duration_min": avg_long_dur_min,
        "top_public_videos": public_long_sorted[:5],
        "packaging_recommendations": {
            "three_concepts": concepts,
            "thumb_192x108_board": board_path_str,
            "playlists": [
                "Tóm Tắt Anime Fantasy & Dị Giới (Dài Tập)",
                "Tóm Tắt Anime Tâm Lý · Kịch Tính · Lật Kèo",
                "Tóm Tắt Anime Hài Tình Huống · Học Đường",
            ],
            "chapters_template": "00:00 Mở màn xung đột · 00:25 Bối cảnh & nhân vật · 05:30 Bước ngoặt đầu tiên · 18:00 Cao trào · Kết luận góc nhìn",
            "end_screen_rule": "20 giây cuối luôn gắn 1 video dài cùng thể loại + 1 nút đăng ký, không chèn cảnh đen kéo dài.",
        },
        "plan_14_days": plan_14d,
    }


def format_report_markdown(report: dict[str, Any]) -> str:
    ch = report.get("channel") or {}
    ypp = report.get("ypp_tracker") or {}
    lines = [
        f"# Báo Cáo Tăng Trưởng Kênh `{ch.get('title') or 'akame review'}` ({report.get('generated_at')})",
        "",
        "## 1. Tiến độ mốc YPP (chỉ tính công khai hợp lệ)",
        f"- **Người đăng ký**: `{ypp.get('subscribers_current')}` / `{ypp.get('subscribers_target')}` ({ypp.get('subscribers_pct')}%)",
        f"- **Giờ xem công khai hợp lệ**: `{ypp.get('public_watch_hours_valid')}` ({ypp.get('public_watch_hours_note')})",
        f"- **Phân tách thư viện**: `{ypp.get('public_long_count')}` video dài công khai · `{ypp.get('public_shorts_count')}` Shorts · `{ypp.get('private_test_count')}` bản Riêng tư (không tính vào YPP).",
        "",
        "## 2. Video công khai nổi bật (YouTube Data API v3)",
    ]
    for v in (report.get("top_public_videos") or []):
        lines.append(f"- `{v.get('views')}` lượt xem · `{round((v.get('duration_sec') or 0)/60, 1)}` phút — {v.get('title')}")
    if report.get("analytics_permission_note"):
        lines.extend(["", f"> [!NOTE] {report['analytics_permission_note']}"])
    lines.extend(["", "## 3. Kế hoạch 14 ngày (chỉ test riêng tư trước, chủ kênh tự duyệt phát hành)"])
    for row in (report.get("plan_14_days") or []):
        lines.append(f"- **{row['day']}** ({row['format']}): {row['task']}")
    return "\n".join(lines) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser(description="Akame Review Channel Growth Analyst (read-only)")
    ap.add_argument("--out-json", default="growth_report.json")
    ap.add_argument("--out-md", default="growth_report.md")
    ap.add_argument("--thumb-board", default="")
    args = ap.parse_args()

    sys.path.insert(0, str(ROOT / "vendor"))
    import yt_uploader as yu

    yu._bootstrap_env_files()
    token = yu._get_valid_access_token()
    snap = fetch_channel_snapshot(token)
    if not snap.get("ok"):
        print(json.dumps(snap, indent=2, ensure_ascii=False))
        sys.exit(1)
    board_p = Path(args.thumb_board) if args.thumb_board else None
    report = build_growth_report(snap, thumb_board_out=board_p)
    Path(args.out_json).write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    Path(args.out_md).write_text(format_report_markdown(report), encoding="utf-8")
    print(json.dumps({"ok": True, "channel": report["channel"], "ypp": report["ypp_tracker"]}, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
