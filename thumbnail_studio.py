#!/usr/bin/env python3
"""
Akame Review — Autonomous 0-VND YouTube Thumbnail Studio.

Upgrades anime recap thumbnails from random screenshots to high-CTR,
mobile-tested (192x108 + 1280x720 + 2560x1440 master) story-driven thumbnails:
  1. Reads actual episode storyboards to extract 3 genuinely distinct story hooks/paradoxes
  2. Harvests clean raw frames (zero subtitle bar / zero watermark) from climax moments
  3. Uses Vision AI to pick the sharpest, highest-impact frame & subject focal point
  4. Renders 2560x1440 supersampled artwork with cinema color grade, focal contrast,
     native Vietnamese Be Vietnam Pro Black typography, accurate TẬP X–Y badge,
     and strict bottom-right safe zone for YouTube's duration chip
  5. Exports 192x108 mobile QA previews with mock YouTube duration chip and runs
     Vision AI QA to select & recommend the strongest variant automatically
"""
from __future__ import annotations

import json
import math
import re
import shutil
import subprocess
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw, ImageEnhance, ImageFilter, ImageFont

from llm_router import FreeLLMRouter

BASE_DIR = Path(__file__).resolve().parent
FONTS_DIR = BASE_DIR / "vendor" / "fonts"

MOOD_PALETTES: dict[str, dict[str, Any]] = {
    "fire_crimson": {
        "line1": ((255, 255, 255), (235, 240, 248)),
        "line2": ((255, 232, 72), (255, 138, 0)),
        "badge_bg": (18, 12, 12, 232),
        "badge_border": (255, 92, 40, 255),
        "badge_fg": (255, 230, 80),
        "tint": (255, 72, 28),
        "arrow": (255, 224, 52),
    },
    "gold_paradox": {
        "line1": ((255, 255, 255), (238, 242, 248)),
        "line2": ((74, 255, 224), (0, 200, 255)),
        "badge_bg": (12, 16, 26, 235),
        "badge_border": (56, 220, 255, 255),
        "badge_fg": (255, 232, 76),
        "tint": (245, 168, 38),
        "arrow": (255, 226, 48),
    },
    "cyan_power": {
        "line1": ((255, 255, 255), (230, 244, 255)),
        "line2": ((90, 242, 255), (20, 155, 255)),
        "badge_bg": (10, 18, 30, 235),
        "badge_border": (56, 189, 248, 255),
        "badge_fg": (125, 242, 255),
        "tint": (42, 168, 255),
        "arrow": (255, 232, 68),
    },
    "holy_gold": {
        "line1": ((255, 255, 255), (246, 242, 230)),
        "line2": ((255, 236, 110), (240, 165, 20)),
        "badge_bg": (22, 18, 10, 235),
        "badge_border": (250, 204, 21, 255),
        "badge_fg": (255, 236, 120),
        "tint": (255, 198, 72),
        "arrow": (255, 230, 72),
    },
    "dark_mystery": {
        "line1": ((255, 255, 255), (230, 235, 245)),
        "line2": ((255, 86, 102), (220, 24, 52)),
        "badge_bg": (16, 12, 20, 236),
        "badge_border": (239, 68, 68, 255),
        "badge_fg": (255, 220, 96),
        "tint": (215, 36, 62),
        "arrow": (255, 226, 56),
    },
}


def _pick_font(weight: str = "black", size: int = 120) -> ImageFont.FreeTypeFont:
    candidates = {
        "black": [
            FONTS_DIR / "BeVietnamPro-Black.ttf",
            FONTS_DIR / "Anton-Regular.ttf",
            FONTS_DIR / "BeVietnamPro-ExtraBold.ttf",
            Path("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"),
        ],
        "condensed": [
            FONTS_DIR / "BarlowCondensed-ExtraBold.ttf",
            FONTS_DIR / "BeVietnamPro-ExtraBold.ttf",
            FONTS_DIR / "BeVietnamPro-Black.ttf",
            Path("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"),
        ],
        "bold": [
            FONTS_DIR / "BeVietnamPro-ExtraBold.ttf",
            FONTS_DIR / "BeVietnamPro-Black.ttf",
            Path("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"),
        ],
    }.get(weight, [])
    for p in candidates:
        if p.exists():
            return ImageFont.truetype(str(p), size=size)
    return ImageFont.load_default()


def _probe_dur(path: Path) -> float:
    try:
        r = subprocess.run(
            ["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "default=nk=1:nw=1", str(path)],
            capture_output=True, text=True, timeout=15,
        )
        return float(r.stdout.strip())
    except Exception:
        return 1400.0


def _extract_frame(video_path: Path, sec: float, out_jpg: Path, crop_bottom_ratio: float = 0.0) -> bool:
    out_jpg.parent.mkdir(parents=True, exist_ok=True)
    vf = "scale=1920:-2"
    if crop_bottom_ratio > 0.01:
        keep_h = round(1.0 - crop_bottom_ratio, 3)
        vf = f"crop=iw:ih*{keep_h}:0:0,scale=1920:-2"
    r = subprocess.run(
        [
            "ffmpeg", "-y", "-v", "error",
            "-ss", f"{max(2.0, sec):.2f}",
            "-i", str(video_path),
            "-frames:v", "1",
            "-vf", vf,
            "-q:v", "2",
            str(out_jpg),
        ],
        capture_output=True, timeout=25,
    )
    return r.returncode == 0 and out_jpg.exists() and out_jpg.stat().st_size > 15_000


def _frame_visual_score(img_path: Path) -> float:
    """Fast heuristic score rejecting black/fade/blurry frames so Vision AI sees crisp candidates."""
    try:
        im = Image.open(img_path).convert("RGB").resize((320, 180))
        arr = np.asarray(im, dtype=np.float32)
        luma = 0.299 * arr[:, :, 0] + 0.587 * arr[:, :, 1] + 0.114 * arr[:, :, 2]
        mean_l = float(luma.mean())
        if mean_l < 18.0 or mean_l > 242.0:
            return -100.0
        gx = np.abs(np.diff(luma, axis=1)).mean()
        gy = np.abs(np.diff(luma, axis=0)).mean()
        sharp = float(gx + gy)
        sat = float(np.max(arr, axis=2).mean() - np.min(arr, axis=2).mean())
        contrast = float(luma.std())
        return sharp * 2.2 + sat * 0.55 + contrast * 0.7
    except Exception:
        return -999.0


def harvest_clean_candidates(ep_num: int, raw_video_path: Path, sb: dict[str, Any], cand_dir: Path) -> list[Path]:
    """
    Save 6 clean 1080p raw frames per episode BEFORE raw videos are cleaned up (--cleanup-raw).
    Allows GitHub Actions & local jobs to build thumbnails from ALL episodes without subtitle bars.
    """
    cand_dir.mkdir(parents=True, exist_ok=True)
    dur = _probe_dur(raw_video_path)
    beats = sb.get("beats") or []
    stamps: list[float] = []
    if len(beats) >= 6:
        # Sample across dramatic arcs: opening hook, rising action, mid climax, pre-finale, finale
        picks = [int(len(beats) * r) for r in (0.18, 0.34, 0.50, 0.66, 0.80, 0.91)]
        for idx in picks:
            b = beats[min(max(idx, 0), len(beats) - 1)]
            clips = b.get("clips") or []
            if clips:
                mid = (float(clips[0]["start"]) + float(clips[-1]["end"])) * 0.5
                stamps.append(min(max(95.0, mid), max(100.0, dur - 105.0)))
    if not stamps:
        stamps = [dur * r for r in (0.20, 0.36, 0.52, 0.68, 0.82, 0.90)]

    saved: list[Path] = []
    for k, sec in enumerate(stamps, 1):
        out_p = cand_dir / f"ep{ep_num:02d}_t{int(sec):04d}_{k}.jpg"
        if _extract_frame(raw_video_path, sec, out_p):
            saved.append(out_p)
    return saved


def _collect_story_summary(work_root: Path, max_eps: int = 12) -> tuple[str, list[dict[str, Any]]]:
    ep_dirs = sorted(work_root.glob("ep*"))[:max_eps]
    lines: list[str] = []
    sb_list: list[dict[str, Any]] = []
    for d in ep_dirs:
        sb_p = d / "storyboard.json"
        if not sb_p.exists():
            continue
        try:
            sb = json.loads(sb_p.read_text(encoding="utf-8"))
        except Exception:
            continue
        ep_num = int(sb.get("episode") or re.sub(r"\D+", "", d.name) or 1)
        beats = sb.get("beats") or []
        sb_list.append({"ep": ep_num, "beats": beats})
        # Extract evenly spread key beats with exact timestamps so LLM pinpoints real visual moments
        step = max(1, len(beats) // 9)
        lines.append(f"--- TẬP {ep_num} ---")
        for b in beats[::step][:9]:
            clips = b.get("clips") or []
            ts = int((float(clips[0]["start"]) + float(clips[-1]["end"])) * 0.5) if clips else 300
            lines.append(f"[{ts}s] {b.get('text', '')[:190]}")
    return "\n".join(lines), sb_list


CONCEPT_SYSTEM = """Bạn là Giám đốc Hình ảnh YouTube chuyên thiết kế thumbnail CTR cực cao cho kênh tóm tắt anime Akame Review (học tư duy nghịch lý sắc bén của Bộ Tộc Anime, điểm nhấn nhân vật/năng lực của Vắt Anime, kể chuyện bằng hình ảnh của Dani Senpai Review — nhưng tạo phong cách gọn, sắc, đẳng cấp riêng cho Akame Review).

LUẬT BẮT BUỘC:
1. ĐỌC KỸ KỊCH BẢN THẬT: Tìm chi tiết ĐỘC NHẤT chỉ riêng câu chuyện và phạm vi tập này mới có. CẤM tuyệt đối dùng câu chung chung áp cho bộ nào cũng được ("SỨC MẠNH BÁ ĐẠO", "CỰC CHÁY", "PHẾ VẬT LẬT KÈO" trừ khi nói rõ chi tiết cụ thể!).
2. TẠO ĐÚNG 3 PHƯƠNG ÁN THỰC SỰ KHÁC NHAU về khoảnh khắc, góc nhìn hoặc sức hút (ví dụ: 1 phương án hành động/va chạm trực diện, 1 phương án nghịch lý/đối đầu bất ngờ, 1 phương án biến hình/biểu cảm/năng lực đặc trưng).
3. CHỮ TRÊN ẢNH BÌA:
   - Cụm tiếng Việt 3–6 từ, chia tối đa 2 dòng ngắn (line1: 1–3 từ, line2: 2–4 từ), ĐÚNG DẤU TIẾNG VIỆT, ưu tiên ĐỘNG TỪ MẠNH hoặc NGHỊCH LÝ CỤ THỂ mà hình/tiêu đề chưa nói hết (VD: "THƯỜNG DÂN" / "ĐẤM GỤC ÁC MA!", "HỢP THỂ QUỶ" / "CHÉM ĐÔI ĐẠI MA!", "GIẢ KẺ ÁC" / "ĐỂ CỨU NGƯỜI").
   - KHÔNG viết chữ "ALL IN ONE", KHÔNG nhét tên phim dài dòng, KHÔNG ghi số tập vào line1/line2 (hệ thống tự gắn nhãn gọn TẬP X–Y).
4. CHỌN ĐÚNG MỐC THỜI GIAN (target_ep, target_sec) CÓ THẬT TRONG KỊCH BẢN (né 0–90s OP và 95s cuối ED).
5. Chỉ bật needs_arrow=true nếu mũi tên thực sự giúp phát hiện một chi tiết nhỏ dễ bỏ sót (ví dụ sợi xích, con mắt lạ, dấu ấn).

TRẢ VỀ ĐÚNG JSON:
{
  "concepts": [
    {
      "id": 1,
      "angle": "action_climax | paradox_conflict | character_transform",
      "unique_premise": "1 câu cụ thể chỉ đúng với bộ này...",
      "visual_moment": "Mô tả ngắn khoảnh khắc cần tìm trong khung hình...",
      "target_ep": 5,
      "target_sec": 560,
      "hook_line1": "THƯỜNG DÂN",
      "hook_line2": "ĐẤM GỤC ÁC MA!",
      "mood": "fire_crimson | gold_paradox | cyan_power | holy_gold | dark_mystery",
      "text_zone": "bottom_left | left",
      "needs_arrow": false,
      "arrow_hint": ""
    }
  ]
}"""


def _build_numbered_sheet(frames: list[Path], out_sheet: Path) -> Path:
    """Build a crisp 3x2 contact sheet (1920x720) with large readable #1..#6 labels for Vision AI."""
    cols, rows = 3, 2
    cw, ch = 640, 360
    canvas = Image.new("RGB", (cols * cw, rows * ch), (10, 12, 18))
    draw = ImageDraw.Draw(canvas)
    fnt = _pick_font("black", 42)
    for i, fp in enumerate(frames[:6]):
        im = Image.open(fp).convert("RGB").resize((cw, ch), Image.Resampling.LANCZOS)
        x, y = (i % cols) * cw, (i // cols) * ch
        canvas.paste(im, (x, y))
        draw.rounded_rectangle([x + 12, y + 12, x + 98, y + 72], radius=12, fill=(10, 12, 18), outline=(255, 224, 60), width=3)
        draw.text((x + 28, y + 16), f"#{i + 1}", font=fnt, fill=(255, 232, 72))
    canvas.save(out_sheet, "JPEG", quality=88)
    return out_sheet


def _pick_best_raw_frame(
    router: FreeLLMRouter,
    concept: dict[str, Any],
    raw_dir: Path,
    cand_dir: Path,
    out_dir: Path,
    tmp_dir: Path,
) -> dict[str, Any]:
    """Extract 6 crisp clean candidates around target_sec and ask Vision AI to pick the strongest frame + focal point."""
    ep = int(concept.get("target_ep") or 1)
    sec = float(concept.get("target_sec") or 420.0)
    c_id = int(concept.get("id") or 1)

    # Locate raw video first (cleanest, zero subtitle bar!)
    raw_matches = sorted(raw_dir.glob(f"ep{ep:02d}.*")) if raw_dir.exists() else []
    raw_v = raw_matches[0] if raw_matches else None
    crop_sub = 0.0

    # Fallback: try pre-harvested clean candidates or final rendered episode (with bottom 12% subtitle bar cropped!)
    frames: list[Path] = []
    if raw_v and raw_v.exists():
        dur = _probe_dur(raw_v)
        safe_sec = min(max(95.0, sec), max(105.0, dur - 105.0))
        # Dense 12-frame burst across the climax window so Vision AI always gets upright, close, razor-sharp hero frames
        offsets = [-30, -22, -15, -9, -4, 0, 5, 11, 17, 24, 32, 42]
        scored: list[tuple[float, Path]] = []
        for idx, off in enumerate(offsets, 1):
            t = min(max(92.0, safe_sec + off), max(98.0, dur - 100.0))
            fp = tmp_dir / f"c{c_id}_ep{ep:02d}_{idx:02d}.jpg"
            if _extract_frame(raw_v, t, fp, crop_bottom_ratio=0.0):
                scored.append((_frame_visual_score(fp), fp))
        scored.sort(key=lambda x: x[0], reverse=True)
        frames = [fp for _, fp in scored[:6]]
    elif cand_dir.exists():
        ep_cands = sorted(cand_dir.glob(f"ep{ep:02d}_*.jpg"))
        all_cands = sorted(cand_dir.glob("ep*.jpg"))
        pool = ep_cands if len(ep_cands) >= 3 else (ep_cands + all_cands)
        scored = sorted(((_frame_visual_score(p), p) for p in pool), key=lambda x: x[0], reverse=True)
        frames = [p for _, p in scored[:6]]
    else:
        fin_matches = sorted(out_dir.glob(f"ep{ep:02d}_final.mp4")) or sorted(out_dir.glob("ep*_final.mp4"))
        if fin_matches:
            fin_v = fin_matches[0]
            dur = _probe_dur(fin_v)
            crop_sub = 0.13  # Strip baked bottom subtitle bar cleanly!
            for idx, frac in enumerate((0.20, 0.35, 0.50, 0.65, 0.78, 0.88), 1):
                fp = tmp_dir / f"c{c_id}_fin_{idx}.jpg"
                if _extract_frame(fin_v, dur * frac, fp, crop_bottom_ratio=crop_sub):
                    frames.append(fp)

    if not frames:
        raise RuntimeError(f"Không trích được khung hình sạch nào cho phương án {c_id}.")

    sheet = _build_numbered_sheet(frames, tmp_dir / f"sheet_c{c_id}.jpg")
    pick_prompt = (
        f"Mục tiêu ảnh bìa phương án #{c_id}: {concept.get('unique_premise', '')}\n"
        f"Khoảnh khắc cần thể hiện bằng hình: {concept.get('visual_moment', '')}\n"
        f"Hãy nhìn 6 khung hình đánh số #1 đến #6 và chọn ĐÚNG 1 khung hình MẠNH NHẤT cho YouTube điện thoại:\n"
        f"- ƯU TIÊN TUYỆT ĐỐI: cận/trung cảnh rõ khuôn mặt & đôi mắt có biểu cảm mạnh của nhân vật chính hoặc đối thủ (nhân vật chiếm >=35% khung hình), tư thế thuận mắt, rõ vũ khí/năng lượng/hành động.\n"
        f"- LOẠI NGAY: khung hình nhân vật bé xíu ở xa, mặt bị cắt mất ở mép ảnh, đầu ngược khó nhìn, khung nhòe mờ, hoặc dính bảng chữ tên phim.\n"
        f"- Xác định tâm khuôn mặt/chủ thể (focal_x, focal_y từ 0.0 đến 1.0) để căn bố cục tránh bị chữ che.\n"
        f"- Kiểm tra đáy khung hình có phụ đề gốc không (has_bottom_hardsub: true/false).\n"
        f"- Chọn vùng đặt chữ thoáng nhất không che mặt/mắt/vũ khí: 'bottom_left' hoặc 'left'.\n"
        f"- Chỉ đặt arrow_x/arrow_y khi needs_arrow={bool(concept.get('needs_arrow'))} và thực sự có chi tiết nhỏ dễ bỏ sót ({concept.get('arrow_hint', '')}), còn lại để null.\n"
        'Trả JSON: {"pick": 1, "focal_x": 0.62, "focal_y": 0.42, "has_bottom_hardsub": false, "text_zone": "bottom_left", "arrow_x": null, "arrow_y": null}'
    )
    try:
        res, _ = router.generate_json(pick_prompt, images=[sheet], high_iq=False)
        if isinstance(res, list) and res and isinstance(res[0], dict):
            res = res[0]
        if not isinstance(res, dict):
            res = {}
        pick_idx = max(1, min(len(frames), int(res.get("pick") or 1))) - 1
    except Exception:
        res = {"focal_x": 0.62, "focal_y": 0.40, "has_bottom_hardsub": False, "text_zone": concept.get("text_zone", "bottom_left")}
        pick_idx = 0

    return {
        "frame_path": frames[pick_idx],
        "focal_x": float(res.get("focal_x") or 0.62),
        "focal_y": float(res.get("focal_y") or 0.40),
        "has_bottom_hardsub": bool(res.get("has_bottom_hardsub", False)),
        "text_zone": str(res.get("text_zone") or concept.get("text_zone") or "bottom_left"),
        "arrow_x": res.get("arrow_x"),
        "arrow_y": res.get("arrow_y"),
    }


def _smart_crop_and_grade(
    frame_path: Path,
    focal_x: float,
    focal_y: float,
    has_hardsub: bool,
    mood: str,
    text_zone: str,
) -> Image.Image:
    """
    Create a 2560x1440 cinema-graded master canvas:
      - Removes bottom hardsub strip if present
      - Subtle punch-in framing (1.08x) placing the focal subject cleanly opposite the text zone
      - Cinema color/contrast/sharpness lift + focal brightness spotlight + subtle mood rim tint
      - Clean dark feathered gradient strictly behind the text zone (never muddies the subject!)
    """
    W, H = 2560, 1440
    im = Image.open(frame_path).convert("RGB")
    iw, ih = im.size

    if has_hardsub:
        im = im.crop((0, 0, iw, int(ih * 0.89)))
        iw, ih = im.size

    target_ar = W / H
    zoom = 1.08
    if (iw / ih) >= target_ar:
        ch = int(ih / zoom)
        cw = int(ch * target_ar)
    else:
        cw = int(iw / zoom)
        ch = int(cw / target_ar)
    cw, ch = min(cw, iw), min(ch, ih)

    desired_fx = 0.63 if text_zone == "left" else 0.58
    desired_fy = 0.38 if text_zone == "bottom_left" else 0.44
    x0 = int(round(focal_x * iw - desired_fx * cw))
    y0 = int(round(focal_y * ih - desired_fy * ch))
    x0 = max(0, min(iw - cw, x0))
    y0 = max(0, min(ih - ch, y0))
    im = im.crop((x0, y0, x0 + cw, y0 + ch)).resize((W, H), Image.Resampling.LANCZOS)

    im = ImageEnhance.Contrast(im).enhance(1.16)
    im = ImageEnhance.Color(im).enhance(1.24)
    im = ImageEnhance.Brightness(im).enhance(1.03)
    im = im.filter(ImageFilter.UnsharpMask(radius=2.2, percent=135, threshold=2))

    arr = np.asarray(im, dtype=np.float32)
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    nx, ny = xx / W, yy / H

    dist_focal = np.sqrt(((nx - desired_fx) / 0.58) ** 2 + ((ny - desired_fy) / 0.62) ** 2)
    spotlight = np.clip(1.09 - 0.24 * np.clip(dist_focal - 0.35, 0.0, 1.3), 0.78, 1.10)
    arr *= spotlight[:, :, None]

    pal = MOOD_PALETTES.get(mood, MOOD_PALETTES["fire_crimson"])
    tint = np.array(pal["tint"], dtype=np.float32)
    rim_mask = np.clip((dist_focal - 0.55) * 0.16, 0.0, 0.16)
    arr = arr * (1.0 - rim_mask[:, :, None]) + tint[None, None, :] * rim_mask[:, :, None]

    if text_zone == "left":
        scrim = np.clip((0.52 - nx) / 0.52, 0.0, 1.0) ** 1.35 * 0.78
    else:
        sc_y = np.clip((ny - 0.44) / 0.56, 0.0, 1.0) ** 1.25
        sc_x = np.clip((0.92 - nx) / 0.68, 0.32, 1.0)
        scrim = sc_y * sc_x * 0.82
    arr *= (1.0 - scrim[:, :, None])

    return Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8), "RGB")


def _draw_gradient_text(
    base: Image.Image,
    pos: tuple[int, int],
    text: str,
    font: ImageFont.FreeTypeFont,
    color_top: tuple[int, int, int],
    color_bot: tuple[int, int, int],
    stroke_w: int = 18,
    shadow_offset: tuple[int, int] = (0, 12),
) -> tuple[int, int]:
    """Render razor-sharp supersampled Vietnamese headline text with vertical gradient, thick dark stroke & soft shadow."""
    x, y = pos
    dummy = ImageDraw.Draw(base)
    bbox = dummy.textbbox((0, 0), text, font=font, stroke_width=stroke_w)
    tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
    pad = stroke_w + 36
    layer_w, layer_h = tw + pad * 2, th + pad * 2

    sh_layer = Image.new("RGBA", (layer_w, layer_h), (0, 0, 0, 0))
    sh_draw = ImageDraw.Draw(sh_layer)
    ox, oy = pad - bbox[0], pad - bbox[1]
    sh_draw.text((ox + shadow_offset[0], oy + shadow_offset[1]), text, font=font, fill=(0, 0, 0, 225), stroke_width=stroke_w + 4, stroke_fill=(0, 0, 0, 225))
    sh_layer = sh_layer.filter(ImageFilter.GaussianBlur(radius=10))

    out_layer = Image.new("RGBA", (layer_w, layer_h), (0, 0, 0, 0))
    out_draw = ImageDraw.Draw(out_layer)
    out_draw.text((ox, oy), text, font=font, fill=(10, 12, 18, 255), stroke_width=stroke_w, stroke_fill=(10, 12, 18, 255))

    mask = Image.new("L", (layer_w, layer_h), 0)
    ImageDraw.Draw(mask).text((ox, oy), text, font=font, fill=255)
    grad = np.zeros((layer_h, layer_w, 4), dtype=np.uint8)
    y_start = max(0, min(layer_h - 1, pad))
    for row_i in range(layer_h):
        frac = float(np.clip((row_i - y_start) / max(1.0, float(th)), 0.0, 1.0))
        grad[row_i, :, 0] = int(color_top[0] + (color_bot[0] - color_top[0]) * frac)
        grad[row_i, :, 1] = int(color_top[1] + (color_bot[1] - color_top[1]) * frac)
        grad[row_i, :, 2] = int(color_top[2] + (color_bot[2] - color_top[2]) * frac)
    grad[:, :, 3] = np.asarray(mask, dtype=np.uint8)
    fill_layer = Image.fromarray(grad, "RGBA")

    paste_x, paste_y = x - pad, y - pad
    base.alpha_composite(sh_layer, (paste_x, paste_y))
    base.alpha_composite(out_layer, (paste_x, paste_y))
    base.alpha_composite(fill_layer, (paste_x, paste_y))
    return tw, th


def _fit_font_size(text: str, max_w: int, start_size: int, min_size: int = 76) -> ImageFont.FreeTypeFont:
    dummy = ImageDraw.Draw(Image.new("RGB", (10, 10)))
    for sz in range(start_size, min_size - 1, -6):
        fnt = _pick_font("black", sz)
        bb = dummy.textbbox((0, 0), text, font=fnt, stroke_width=18)
        if (bb[2] - bb[0]) <= max_w:
            return fnt
    return _pick_font("black", min_size)


def _draw_clean_arrow(
    canvas: Image.Image,
    target_xy: tuple[int, int],
    color: tuple[int, int, int],
) -> None:
    """Draw a sharp, thick anime-style indicator arrow pointing to a specific detail without covering it."""
    W, H = canvas.size
    tx, ty = target_xy
    dx = 260 if tx < W * 0.65 else -260
    dy = -170 if ty > H * 0.35 else 170
    sx, sy = int(np.clip(tx + dx, 140, W - 140)), int(np.clip(ty + dy, 140, H - 240))
    ang = math.atan2(ty - sy, tx - sx)
    ex = int(tx - math.cos(ang) * 58)
    ey = int(ty - math.sin(ang) * 58)

    layer = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    d = ImageDraw.Draw(layer)
    perp_x, perp_y = -math.sin(ang), math.cos(ang)
    head_len, head_half, shaft_half = 76, 56, 22
    hx = ex - math.cos(ang) * head_len
    hy = ey - math.sin(ang) * head_len
    pts = [
        (sx + perp_x * shaft_half, sy + perp_y * shaft_half),
        (hx + perp_x * shaft_half, hy + perp_y * shaft_half),
        (hx + perp_x * head_half, hy + perp_y * head_half),
        (ex, ey),
        (hx - perp_x * head_half, hy - perp_y * head_half),
        (hx - perp_x * shaft_half, hy - perp_y * shaft_half),
        (sx - perp_x * shaft_half, sy - perp_y * shaft_half),
    ]
    d.polygon(pts, fill=(*color, 255), outline=(12, 14, 20, 255))
    for i in range(len(pts)):
        d.line([pts[i], pts[(i + 1) % len(pts)]], fill=(12, 14, 20, 255), width=14, joint="curve")
    d.polygon(pts, fill=(*color, 255))
    canvas.alpha_composite(layer)


def _compose_thumbnail_master(
    graded_bg: Image.Image,
    concept: dict[str, Any],
    pick_meta: dict[str, Any],
    ep_badge: str,
) -> Image.Image:
    """Compose full 2560x1440 master thumbnail with Akame Review signature typography & strict safe zones."""
    W, H = graded_bg.size  # 2560 x 1440
    canvas = graded_bg.convert("RGBA")
    pal = MOOD_PALETTES.get(str(concept.get("mood") or "fire_crimson"), MOOD_PALETTES["fire_crimson"])

    if concept.get("needs_arrow") and pick_meta.get("arrow_x") is not None and pick_meta.get("arrow_y") is not None:
        try:
            ax = int(float(pick_meta["arrow_x"]) * W)
            ay = int(float(pick_meta["arrow_y"]) * H)
            _draw_clean_arrow(canvas, (ax, ay), pal["arrow"])
        except Exception:
            pass

    # Crisp legible episode range badge (top-left, sized clearly for 192x108 mobile legibility)
    if ep_badge:
        bfnt = _pick_font("bold", 84)
        bd = ImageDraw.Draw(canvas)
        bb = bd.textbbox((0, 0), ep_badge, font=bfnt)
        bw, bh = bb[2] - bb[0], bb[3] - bb[1]
        bx, by = 78, 62
        pad_x, pad_y = 36, 20
        pill_layer = Image.new("RGBA", (W, H), (0, 0, 0, 0))
        pd = ImageDraw.Draw(pill_layer)
        pd.rounded_rectangle(
            [bx, by, bx + bw + pad_x * 2, by + bh + pad_y * 2],
            radius=22,
            fill=pal["badge_bg"],
            outline=pal["badge_border"],
            width=7,
        )
        pd.text((bx + pad_x - bb[0], by + pad_y - bb[1] - 2), ep_badge, font=bfnt, fill=pal["badge_fg"])
        canvas.alpha_composite(pill_layer)

    l1 = re.sub(r"\s+", " ", str(concept.get("hook_line1") or "").strip()).upper()
    l2 = re.sub(r"\s+", " ", str(concept.get("hook_line2") or "").strip()).upper()
    if not l1 and l2:
        l1, l2 = l2, ""
    zone = str(pick_meta.get("text_zone") or concept.get("text_zone") or "bottom_left")
    if zone == "left" and float(pick_meta.get("focal_x") or 0.55) < 0.68:
        zone = "bottom_left"

    margin_x = 84
    max_text_w = int(W * (0.44 if zone == "left" else 0.67))
    f1 = _fit_font_size(l1, max_text_w, start_size=154 if zone == "bottom_left" else 138, min_size=88) if l1 else None
    f2 = _fit_font_size(l2, max_text_w, start_size=178 if zone == "bottom_left" else 154, min_size=94) if l2 else None

    dummy = ImageDraw.Draw(canvas)
    h1 = (dummy.textbbox((0, 0), l1, font=f1, stroke_width=18)[3] - dummy.textbbox((0, 0), l1, font=f1, stroke_width=18)[1]) if (l1 and f1) else 0
    h2 = (dummy.textbbox((0, 0), l2, font=f2, stroke_width=20)[3] - dummy.textbbox((0, 0), l2, font=f2, stroke_width=20)[1]) if (l2 and f2) else 0
    gap_y = 26 if (l1 and l2) else 0
    total_h = h1 + gap_y + h2

    if zone == "left":
        start_y = max(260, int((H - total_h) * 0.62))
    else:
        start_y = H - 84 - total_h

    if l1 and f1:
        _draw_gradient_text(canvas, (margin_x, start_y), l1, f1, pal["line1"][0], pal["line1"][1], stroke_w=18, shadow_offset=(0, 12))
    if l2 and f2:
        _draw_gradient_text(canvas, (margin_x, start_y + h1 + gap_y), l2, f2, pal["line2"][0], pal["line2"][1], stroke_w=20, shadow_offset=(0, 14))

    return canvas.convert("RGB")


def _render_mobile_qa_tile(img_rgb: Image.Image, duration_label: str = "1:02:14") -> Image.Image:
    """Render exact 192x108 px mobile preview with realistic YouTube bottom-right duration stamp."""
    m = img_rgb.resize((192, 108), Image.Resampling.LANCZOS).convert("RGBA")
    overlay = Image.new("RGBA", (192, 108), (0, 0, 0, 0))
    d = ImageDraw.Draw(overlay)
    fnt = _pick_font("bold", 10)
    bb = d.textbbox((0, 0), duration_label, font=fnt)
    tw, th = bb[2] - bb[0], bb[3] - bb[1]
    px, py = 4, 2
    x2, y2 = 188, 104
    x1, y1 = x2 - tw - px * 2, y2 - th - py * 2
    d.rounded_rectangle([x1, y1, x2, y2], radius=3, fill=(0, 0, 0, 218))
    d.text((x1 + px - bb[0], y1 + py - bb[1] - 1), duration_label, font=fnt, fill=(255, 255, 255, 255))
    m.alpha_composite(overlay)
    return m.convert("RGB")


def _build_qa_comparison_board(variants: list[dict[str, Any]], out_board: Path) -> Path:
    """Create a clean 3-row visual QA board (left: large preview, middle: 192x108 mobile + timestamp, right: clean image without text)."""
    W, H = 1400, 1140
    board = Image.new("RGB", (W, H), (14, 17, 24))
    d = ImageDraw.Draw(board)
    f_hdr = _pick_font("bold", 25)
    f_sub = _pick_font("bold", 17)

    for idx, v in enumerate(variants[:3]):
        y0 = 20 + idx * 374
        big = Image.open(v["path_1280"]).convert("RGB").resize((608, 342), Image.Resampling.LANCZOS)
        mob = Image.open(v["path_mobile_192"]).convert("RGB")
        board.paste(big, (24, y0))
        d.text((660, y0 + 4), f"PHƯƠNG ÁN {v['id']} — {v['angle']}", font=f_hdr, fill=(255, 232, 92))
        d.text((660, y0 + 38), f"Chữ: {v['hook_text']} | {v['ep_badge']}", font=f_sub, fill=(215, 224, 238))
        d.text((660, y0 + 70), "Điện thoại 192×108:", font=f_sub, fill=(160, 174, 196))
        board.paste(mob, (660, y0 + 100))
        d.rectangle([659, y0 + 99, 660 + 192, y0 + 100 + 108], outline=(90, 102, 128), width=1)
        if v.get("path_clean"):
            cl = Image.open(v["path_clean"]).convert("RGB").resize((256, 144), Image.Resampling.LANCZOS)
            d.text((884, y0 + 70), "Hình khi che chữ:", font=f_sub, fill=(160, 174, 196))
            board.paste(cl, (884, y0 + 100))
        premise = v.get("unique_premise", "")
        if len(premise) > 76:
            premise = premise[:74] + "…"
        d.text((660, y0 + 266), f"Ý tưởng: {premise}", font=f_sub, fill=(188, 200, 220))

    board.save(out_board, "JPEG", quality=90)
    return out_board


def _save_youtube_jpg(master_2560: Image.Image, dst_1280: Path) -> None:
    """Export crisp 1280x720 YouTube JPG guaranteed under YouTube's 2 MB limit."""
    img = master_2560.resize((1280, 720), Image.Resampling.LANCZOS)
    for q in (93, 88, 82, 76):
        img.save(dst_1280, "JPEG", quality=q, optimize=True, progressive=True)
        if dst_1280.stat().st_size <= 1_950_000:
            return


def _fmt_dur_badge(sec: float) -> str:
    s = max(60, int(round(sec)))
    m, s = divmod(s, 60)
    h, m = divmod(m, 60)
    return f"{h}:{m:02d}:{s:02d}" if h else f"{m}:{s:02d}"


def generate_pro_thumbnails(
    router: FreeLLMRouter,
    anime_title: str,
    work_root: Path,
    raw_dir: Path,
    out_dir: Path,
    ep_start: int = 1,
    ep_end: int = 8,
    duration_sec: float = 3600.0,
) -> dict[str, Any]:
    """
    Full 7-step autonomous thumbnail studio:
      Reads real storyboards -> 3 distinct concepts -> clean raw frame selection ->
      2560x1440 master + 1280x720 YouTube + 192x108 mobile QA -> Vision AI picks best ->
      writes winning thumbnail directly to out_dir/thumbnail.jpg + thumbnails_manifest.json.
    """
    thumbs_dir = out_dir / "thumbnails"
    tmp_dir = thumbs_dir / "_tmp"
    cand_dir = out_dir / "thumb_candidates"
    thumbs_dir.mkdir(parents=True, exist_ok=True)
    tmp_dir.mkdir(parents=True, exist_ok=True)

    ep_badge = f"TẬP {ep_start}–{ep_end}" if ep_end > ep_start else f"TẬP {ep_start}"
    dur_label = _fmt_dur_badge(duration_sec)

    # STEP 1: Story-first 3 distinct concepts from actual episode storyboards
    story_text, sb_list = _collect_story_summary(work_root)
    max_ep_avail = max((x["ep"] for x in sb_list), default=ep_end)
    concept_prompt = (
        f"Anime: {anime_title} (phạm vi video tóm tắt: {ep_badge}, tổng {len(sb_list) or (ep_end - ep_start + 1)} tập).\n"
        f"Hãy đọc kỹ kịch bản thật dưới đây rồi đề xuất ĐÚNG 3 phương án ảnh bìa YouTube THỰC SỰ KHÁC NHAU (target_ep từ 1 đến {max_ep_avail}):\n\n"
        f"{story_text[:9500]}"
    )
    concepts: list[dict[str, Any]] = []
    try:
        cdata, prov = router.generate_json(concept_prompt, system=CONCEPT_SYSTEM, high_iq=True)
        raw_list = cdata if isinstance(cdata, list) else (cdata.get("concepts") if isinstance(cdata, dict) else [])
        concepts = [x for x in (raw_list or []) if isinstance(x, dict)][:3]
        print(f"[THUMB_STUDIO] {len(concepts)} story concepts generated via {prov}", flush=True)
    except Exception as exc:
        print(f"[THUMB_STUDIO] Concept LLM fallback: {exc}", flush=True)

    while len(concepts) < 3:
        k = len(concepts) + 1
        concepts.append({
            "id": k,
            "angle": ["action_climax", "paradox_conflict", "character_transform"][k - 1],
            "unique_premise": f"Cao trào nổi bật của {anime_title} trong {ep_badge}.",
            "visual_moment": "Khoảnh khắc chiến đấu hoặc biểu cảm cao trào rõ mặt nhân vật chính.",
            "target_ep": min(max_ep_avail, max(1, [max_ep_avail // 2, max(1, max_ep_avail - 1), 1][k - 1])),
            "target_sec": [620, 880, 480][k - 1],
            "hook_line1": ["KHOẢNH KHẮC", "NGHỊCH LÝ", "SỨC MẠNH"][k - 1],
            "hook_line2": ["LẬT NGƯỢC THẾ TRẬN!", "KHÔNG AI NGỜ TỚI!", "THỨC TỈNH BÙNG NỔ!"][k - 1],
            "mood": ["fire_crimson", "gold_paradox", "cyan_power"][k - 1],
            "text_zone": "bottom_left",
            "needs_arrow": False,
            "arrow_hint": "",
        })

    # STEP 2–4: Pick clean raw frame via Vision AI & compose 2560x1440 master + 1280x720 + 192x108 mobile preview
    variants: list[dict[str, Any]] = []
    for idx, c in enumerate(concepts[:3], 1):
        c["id"] = idx
        pick_meta = _pick_best_raw_frame(router, c, raw_dir, cand_dir, out_dir, tmp_dir)
        graded = _smart_crop_and_grade(
            pick_meta["frame_path"],
            focal_x=pick_meta["focal_x"],
            focal_y=pick_meta["focal_y"],
            has_hardsub=pick_meta["has_bottom_hardsub"],
            mood=str(c.get("mood") or "fire_crimson"),
            text_zone=str(pick_meta.get("text_zone") or "bottom_left"),
        )
        clean_path = thumbs_dir / f"thumb_v{idx}_clean.jpg"
        graded.resize((1280, 720), Image.Resampling.LANCZOS).save(clean_path, "JPEG", quality=90)

        master = _compose_thumbnail_master(graded, c, pick_meta, ep_badge)
        p_master = thumbs_dir / f"thumb_v{idx}_master_2560.jpg"
        p_1280 = thumbs_dir / f"thumb_v{idx}_1280.jpg"
        p_mob = thumbs_dir / f"thumb_v{idx}_mobile_192.png"

        master.save(p_master, "JPEG", quality=94, optimize=True)
        _save_youtube_jpg(master, p_1280)
        _render_mobile_qa_tile(master, duration_label=dur_label).save(p_mob, "PNG")

        hook_full = " ".join(x for x in (c.get("hook_line1", ""), c.get("hook_line2", "")) if x).strip()
        variants.append({
            "id": idx,
            "angle": c.get("angle", "action_climax"),
            "unique_premise": c.get("unique_premise", ""),
            "visual_moment": c.get("visual_moment", ""),
            "hook_line1": c.get("hook_line1", ""),
            "hook_line2": c.get("hook_line2", ""),
            "hook_text": hook_full,
            "ep_badge": ep_badge,
            "mood": c.get("mood", "fire_crimson"),
            "target_ep": int(c.get("target_ep") or 1),
            "path_master_2560": str(p_master),
            "path_1280": str(p_1280),
            "path_mobile_192": str(p_mob),
            "path_clean": str(clean_path),
            "size_kb_1280": round(p_1280.stat().st_size / 1024, 1),
        })

    # STEP 5: Automated 192x108 Mobile & Full-Res Vision AI QA to choose the recommended winner
    qa_board = _build_qa_comparison_board(variants, thumbs_dir / "thumb_qa_board.jpg")
    recommended = 1
    qa_reason = "Bố cục rõ nhân vật, chữ nổi bật và dễ hiểu ngay ở kích thước điện thoại 192×108 px."
    try:
        qa_prompt = (
            f"Bạn đang duyệt 3 phương án ảnh bìa YouTube cho video tóm tắt '{anime_title}' ({ep_badge}).\n"
            "Mỗi hàng gồm: Ảnh lớn bên trái, Bản điện thoại 192×108 có nhãn thời lượng ở giữa, và Bản hình che chữ bên phải.\n"
            "Hãy chấm thật khắt khe theo 4 tiêu chí:\n"
            "1. Ở 192×108 px: có nhận ra ngay nhân vật/biểu cảm/hành động không?\n"
            "2. Khi che chữ: hình ảnh tự nó có kể được khoảnh khắc hấp dẫn không?\n"
            "3. Cụm chữ tiếng Việt có đọc trọn trong 1 lần liếc, đúng dấu, không bị nhãn thời lượng góc dưới phải đè không?\n"
            "4. Độ sắc nét, tương phản, sạch lỗi viền/mặt/tay.\n"
            'Trả JSON: {"recommended": 1, "scores": {"1": 8.5, "2": 9.2, "3": 7.8}, "reason": "Lý do ngắn gọn tiếng Việt..."}'
        )
        qa_res, qa_prov = router.generate_json(qa_prompt, images=[qa_board], high_iq=True)
        if isinstance(qa_res, list) and qa_res and isinstance(qa_res[0], dict):
            qa_res = qa_res[0]
        if not isinstance(qa_res, dict):
            qa_res = {}
        recommended = max(1, min(len(variants), int(qa_res.get("recommended") or 1)))
        qa_reason = str(qa_res.get("reason") or qa_reason)
        scores = qa_res.get("scores") or {}
        for v in variants:
            v["score"] = scores.get(str(v["id"]))
            v["recommended"] = (v["id"] == recommended)
        print(f"[THUMB_QA] Winner = Variant #{recommended} via {qa_prov}: {qa_reason}", flush=True)
    except Exception as exc:
        print(f"[THUMB_QA] Fallback pick #1: {exc}", flush=True)
        for v in variants:
            v["recommended"] = (v["id"] == 1)

    winner = next((v for v in variants if v["id"] == recommended), variants[0])
    final_thumb = out_dir / "thumbnail.jpg"
    shutil.copy2(winner["path_1280"], final_thumb)
    shutil.rmtree(tmp_dir, ignore_errors=True)

    manifest = {
        "anime": anime_title,
        "ep_badge": ep_badge,
        "selected": recommended,
        "recommended": recommended,
        "qa_reason": qa_reason,
        "qa_board": str(qa_board),
        "active_thumbnail": str(final_thumb),
        "variants": variants,
    }
    (out_dir / "thumbnails_manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return manifest


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser(description="Generate 3 Akame Review pro thumbnails (2560x1440 + 1280x720 + 192x108 QA)")
    ap.add_argument("anime", help="Tên bộ anime")
    ap.add_argument("--proj", required=True, help="Thư mục dự án chứa raw/, work/, out/")
    ap.add_argument("--ep-start", type=int, default=1)
    ap.add_argument("--ep-end", type=int, default=8)
    ap.add_argument("--duration", type=float, default=3600.0)
    args = ap.parse_args()

    proj = Path(args.proj).resolve()
    router = FreeLLMRouter()
    res = generate_pro_thumbnails(
        router,
        args.anime,
        proj / "work",
        proj / "raw",
        proj / "out",
        ep_start=args.ep_start,
        ep_end=args.ep_end,
        duration_sec=args.duration,
    )
    print(json.dumps({
        "recommended": res["recommended"],
        "qa_reason": res["qa_reason"],
        "variants": [
            {"id": v["id"], "angle": v["angle"], "hook": v["hook_text"], "ep": v["target_ep"], "size_kb": v["size_kb_1280"], "recommended": v.get("recommended")}
            for v in res["variants"]
        ],
    }, indent=2, ensure_ascii=False))
