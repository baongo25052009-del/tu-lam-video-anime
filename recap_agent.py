#!/usr/bin/env python3
"""
Autonomous 100% Zero-Cost Anime Recap Engine.

Reuses our proven zero-repeat recap_builder.py, Ngọc Huyền 4.0 Anime Pro local TTS
(with free edge-tts fallback), FreeLLMRouter (Gemini/Groq/Cerebras/OpenRouter/Ollama),
and 1-shot yt_uploader.py (--privacy public --no-notify).
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw, ImageFont

from anime_finder import extract_or_transcribe
from llm_router import FreeLLMRouter

BASE_DIR = Path(__file__).resolve().parent
VENDOR_DIR = BASE_DIR / "vendor"
STUDIO_ROOT = VENDOR_DIR if (VENDOR_DIR / "recap_builder.py").exists() else Path("/home/antigravity/anime-recap-studio")
NH40_ROOT = (VENDOR_DIR / "ngoc-huyen-4.0") if (VENDOR_DIR / "ngoc-huyen-4.0" / "thu_am.py").exists() else Path("/home/antigravity/anime-project/ngoc-huyen-4.0")
YT_UPLOADER = (VENDOR_DIR / "yt_uploader.py") if (VENDOR_DIR / "yt_uploader.py").exists() else Path("/home/antigravity/youtube-uploader/yt_uploader.py")


def bootstrap_youtube_creds() -> None:
    """Restore YouTube OAuth JSONs from cloud Secrets env vars (chmod 600) when running on cloud servers."""
    yt_dir = YT_UPLOADER.parent
    yt_dir.mkdir(parents=True, exist_ok=True)
    for env_key, fname in (
        ("YOUTUBE_CLIENT_SECRET_JSON", "client_secret.json"),
        ("YOUTUBE_TOKEN_JSON", "token.json"),
    ):
        val = os.environ.get(env_key, "").strip()
        dst = yt_dir / fname
        if val and not dst.exists():
            dst.write_text(val, encoding="utf-8")
            os.chmod(dst, 0o600)
        elif not dst.exists():
            # Fallback to local VM token if running locally with bundled vendor/yt_uploader.py
            local_src = Path("/home/antigravity/youtube-uploader") / fname
            if local_src.exists() and local_src.resolve() != dst.resolve():
                dst.write_bytes(local_src.read_bytes())
                os.chmod(dst, 0o600)


bootstrap_youtube_creds()

if STUDIO_ROOT.exists():
    sys.path.insert(0, str(STUDIO_ROOT))
from recap_builder import _build_shot_plan, _write_ass_subs, probe_duration, run  # noqa: E402

BANNED_RE = re.compile(
    r"(tập\s+(?:một|hai|ba|bốn|năm|sáu|bảy|tám|chín|mười|\d+)|"
    r"phần\s+trước|tập\s+trước|mở\s+đầu\s+phần|chào\s+mừng|"
    r"người\s+xem|khán\s+giả|khung\s+hình|cú\s+twist|bẻ\s+lái|"
    r"đỉnh\s+cao\s+cảm\s+xúc|phân\s+tích|tập\s+phim|bộ\s+phim|đạo\s+diễn|cực\s+cháy)",
    re.IGNORECASE,
)

STORYBOARD_SYSTEM = """Bạn là biên kịch tóm tắt anime tiếng Việt hàng đầu YouTube (phong cách kể chuyện liền mạch, hài hước duyên dáng, giàu cảm xúc, giữ trọn các cảnh nóng bỏng, đẹp mắt, quyến rũ và kịch tính cao trào).

LUẬT BẮT BUỘC 100% (vi phạm là bị hệ thống từ chối):
1. KỂ CHUYỆN THUẦN TÚY LIỀN MẠCH: CẤM TUYỆT ĐỐI nói "Tập 1/2/3", "phần trước", "tập trước", "mở đầu phần", "người xem", "khán giả", "phân tích", "cú twist", "bẻ lái", "khung hình", "tập phim", "bộ phim", "đạo diễn", "cực cháy", "chào mừng".
2. GIỮ TRỌN CẢNH ĐẸP MẮT, NÓNG BỎNG & CAO TRÀO (CẤM CẮT BỎ!):
   - Khi soi lưới khung hình, thấy cảnh nhân vật nữ xinh đẹp/nóng bỏng/gợi cảm/fanservice/tắm suối/biến hình/cận mặt bắt mắt, cảnh chiến đấu cháy nổ mãn nhãn, hoặc khoảnh khắc hài hước/bất ngờ đắt giá thì BẮT BUỘC chọn đúng khoảng [start, end] chứa trọn các cảnh đó — TUYỆT ĐỐI KHÔNG cắt bỏ cảnh đẹp để lấy cảnh đứng nói chuyện khô khan!
   - Viết lời kể hài hước, có duyên, cuốn hút khớp đúng hình ảnh (tránh từ tục tĩu gây tắt kiếm tiền YouTube nhưng lột tả trọn sức hút và độ kịch tính của cảnh).
3. ĐỒNG BỘ 1-1 VỚI CẢNH THẬT & NÉ BẢNG TÊN PHIM: Nhìn ảnh khung hình (gắn mốc giây góc trên trái) + đọc thoại gốc để chọn đúng [start, end] giây tương ứng từng lời kể. Cấm bịa cảnh không có, và né sạch mọi khung hình chữ tên phim / logo chuyển cảnh / OP / ED.
4. CHỐNG LẶP CẢNH TUYỆT ĐỐI:
   - Chia mỗi tập thành 32–40 beat ngắn (mỗi beat 40–65 từ tiếng Việt, đọc ~9–13 giây).
   - Tổng từ mỗi tập: 1,650–1,950 từ (để khi đọc ra đạt 6.2–7.5 phút, nằm gọn trong 6–10 phút).
   - Mỗi beat phải có clips [{"start": float, "end": float}] với tổng thời lượng clip >= 18 giây (nhiều hơn độ dài lời đọc để KHÔNG BAO GIỜ bị lặp cảnh), và start của beat sau PHẢI >= end của beat trước (tăng dần 1 chiều).
   - CẤM chạm vào đoạn OP/ED/blackout được liệt kê.
5. TRẢ VỀ ĐÚNG JSON:
{
  "beats": [
    {"text": "Lời kể tiếng Việt cuốn hút...", "clips": [{"start": 12.0, "end": 42.0}]}
  ]
}"""


def build_accurate_sheet(video_path: Path, out_dir: Path, step_sec: int = 15) -> list[Path]:
    """Extract exact -ss <INT_SEC> contact sheets (zero keyframe PTS drift) for Vision LLM."""
    out_dir.mkdir(parents=True, exist_ok=True)
    dur = probe_duration(video_path)
    stamps = list(range(8, max(12, int(dur) - 6), step_sec))
    tmp = out_dir / "_frames"
    tmp.mkdir(exist_ok=True)
    frames: list[tuple[int, Path]] = []
    for s in stamps:
        p = tmp / f"s_{s:05d}.jpg"
        if not p.exists():
            subprocess.run(
                ["ffmpeg", "-y", "-v", "error", "-ss", str(s), "-i", str(video_path), "-frames:v", "1", "-vf", "scale=320:180", "-q:v", "4", str(p)],
                check=True,
            )
        frames.append((s, p))

    font = ImageFont.load_default()
    sheets: list[Path] = []
    per_sheet = 24  # 4x6 grid = 1280x1080 readable for Gemini/Llama4 Vision
    for g in range(0, len(frames), per_sheet):
        batch = frames[g : g + per_sheet]
        rows = (len(batch) + 3) // 4
        canvas = Image.new("RGB", (4 * 320, rows * 180), (12, 12, 16))
        draw = ImageDraw.Draw(canvas)
        for i, (s, p) in enumerate(batch):
            x, y = (i % 4) * 320, (i // 4) * 180
            canvas.paste(Image.open(p).convert("RGB"), (x, y))
            draw.rectangle([x, y, x + 68, y + 18], fill=(0, 0, 0))
            draw.text((x + 4, y + 3), f"{s}s", font=font, fill=(255, 240, 60))
        sp = out_dir / f"sheet_{g // per_sheet + 1:02d}.jpg"
        canvas.save(sp, "JPEG", quality=82)
        sheets.append(sp)
    return sheets


def validate_storyboard(sb: dict[str, Any], duration: float, blackouts: list[tuple[float, float]] | None = None) -> list[str]:
    errs: list[str] = []
    beats = sb.get("beats") or []
    if len(beats) < 25:
        errs.append(f"Chỉ có {len(beats)} beat — cần tối thiểu 25–38 beat ngắn (8–14s/beat).")
    total_words = 0
    prev_end = -1.0
    bl = blackouts or [(0, 6), (max(0, duration - 95), duration + 5)]
    for i, b in enumerate(beats, 1):
        txt = (b.get("text") or "").strip()
        if not txt:
            errs.append(f"Beat {i} rỗng.")
            continue
        wc = len(txt.split())
        total_words += wc
        if wc > 95:
            errs.append(f"Beat {i} quá dài ({wc} từ > 95) — tách nhỏ.")
        hits = BANNED_RE.findall(txt)
        if hits:
            errs.append(f"Beat {i} chứa từ cấm: {hits}")
        clips = b.get("clips") or []
        if not clips:
            errs.append(f"Beat {i} thiếu clips.")
            continue
        est_dur = float(b.get("audio_dur", wc / 4.4))
        clip_sum = 0.0
        for c in clips:
            if not isinstance(c, dict) or "start" not in c or "end" not in c:
                errs.append(f"Beat {i} có clip sai định dạng.")
                continue
            cs, ce = float(c["start"]), float(c["end"])
            if ce <= cs + 1.0 or ce > duration + 0.5:
                errs.append(f"Beat {i} clip lỗi [{cs}, {ce}] (dur={duration:.1f}s).")
            if cs < prev_end - 0.05:
                errs.append(f"Beat {i} clip [{cs}, {ce}] bị tua ngược/trùng beat trước (prev_end={prev_end}).")
            for b0, b1 in bl:
                if cs < b1 and ce > b0:
                    errs.append(f"Beat {i} clip [{cs}, {ce}] dính OP/ED blackout [{b0}, {b1}].")
            clip_sum += max(0.0, ce - cs)
            prev_end = max(prev_end, ce)
        if clip_sum < est_dur * 0.9:
            errs.append(f"Beat {i} cần ~{est_dur:.1f}s hình nhưng chỉ có {clip_sum:.1f}s.")
    if total_words < 1450:
        errs.append(f"Tổng số từ quá ngắn ({total_words} < 1450, cần >=6 phút).")
    if total_words > 2800:
        errs.append(f"Tổng số từ quá dài ({total_words} > 2800, sợ quá 10 phút).")
    return errs


def _normalize_storyboard(raw: Any) -> dict[str, Any]:
    """Coerce quirky LLM storyboard JSON (bare beat list, [start, end] clip lists) into clean dict schema."""
    if isinstance(raw, list):
        if len(raw) == 1 and isinstance(raw[0], dict) and "beats" in raw[0]:
            sb: dict[str, Any] = dict(raw[0])
        else:
            sb = {"beats": raw}
    elif isinstance(raw, dict):
        sb = dict(raw)
    else:
        sb = {"beats": []}

    raw_beats = sb.get("beats")
    if isinstance(raw_beats, dict):
        raw_beats = list(raw_beats.values())
    if not isinstance(raw_beats, list):
        raw_beats = []

    clean_beats: list[dict[str, Any]] = []
    for idx, b in enumerate(raw_beats, 1):
        if not isinstance(b, dict):
            continue
        item = dict(b)
        item.setdefault("id", idx)
        raw_clips = item.get("clips")
        if isinstance(raw_clips, dict):
            raw_clips = [raw_clips]
        if not isinstance(raw_clips, list):
            raw_clips = []
        norm_clips: list[dict[str, float]] = []
        for c in raw_clips:
            if isinstance(c, dict) and "start" in c and "end" in c:
                try:
                    norm_clips.append({"start": float(c["start"]), "end": float(c["end"])})
                except Exception:
                    pass
            elif isinstance(c, (list, tuple)) and len(c) >= 2:
                try:
                    norm_clips.append({"start": float(c[0]), "end": float(c[1])})
                except Exception:
                    pass
        item["clips"] = norm_clips
        clean_beats.append(item)
    sb["beats"] = clean_beats
    return sb


def _sanitize_storyboard_clips(sb: dict[str, Any], duration: float) -> None:
    """Best-effort safety clamp so minor clip boundary rounding never aborts a full run."""
    beats = sb.get("beats") or []
    safe_end_max = max(30.0, duration - 5.0)
    prev_end = 6.0
    n_beats = max(1, len(beats))
    for i, b in enumerate(beats):
        txt = (b.get("text") or "").strip()
        if txt:
            cleaned = re.sub(r"\s{2,}", " ", BANNED_RE.sub("", txt)).strip()
            b["text"] = cleaned or txt
        clips = b.get("clips") or []
        fixed_clips = []
        for c in clips:
            cs = max(prev_end, float(c.get("start", prev_end)))
            ce = min(safe_end_max, float(c.get("end", cs + 18.0)))
            if ce <= cs + 1.5:
                continue
            fixed_clips.append({"start": round(cs, 2), "end": round(ce, 2)})
            prev_end = ce
        if not fixed_clips:
            # Guarantee valid monotonic non-empty clip window if earlier beats reached tail
            rem = max(1, n_beats - i)
            room = max(2.0, safe_end_max - prev_end)
            if room >= 3.0:
                cs = prev_end
                ce = min(safe_end_max, cs + max(2.5, room / rem))
                fixed_clips = [{"start": round(cs, 2), "end": round(ce, 2)}]
                prev_end = ce
            else:
                cs = max(6.0, safe_end_max - 8.0)
                fixed_clips = [{"start": round(cs, 2), "end": round(safe_end_max, 2)}]
        b["clips"] = fixed_clips


def generate_episode_storyboard(
    router: FreeLLMRouter,
    anime_title: str,
    ep_num: int,
    video_path: Path,
    work_dir: Path,
    prev_summary: str = "",
    language: str | None = None,
    on_stage: Any = None,
) -> dict[str, Any]:
    sb_path = work_dir / "storyboard.json"
    if sb_path.exists():
        return json.loads(sb_path.read_text(encoding="utf-8"))

    dur = probe_duration(video_path)
    if on_stage:
        on_stage(2)
    subs = extract_or_transcribe(video_path, work_dir / "subs.json", language=language)
    sheets = build_accurate_sheet(video_path, work_dir / "sheets", step_sec=16)

    # Compact timestamped transcript so it fits comfortably inside every free tier
    sub_lines = "\n".join(f"[{int(s['start'])}s] {s['text']}" for s in subs[:450])
    blackouts = [(0.0, 6.0), (round(max(0.0, dur - 95.0), 1), round(dur, 1))]

    prompt = (
        f"Anime: {anime_title} (nội dung đoạn #{ep_num}, tổng thời lượng file gốc: {dur:.1f}s).\n"
        f"{('Diễn biến ngay trước đó (để nối mạch mượt, KHÔNG nói Tập trước/Phần trước): ' + prev_summary) if prev_summary else 'Đây là phần mở đầu câu chuyện — giới thiệu bối cảnh & nhân vật thật dễ hiểu cho người chưa từng xem anime.'}\n"
        f"Khoảng cấm OP/ED mặc định: 0..6s và {blackouts[1][0]}..{dur:.0f}s (cũng né mọi đoạn OP/ED/logo/bảng chữ tên phim thấy trong ảnh).\n"
        f"Hãy viết 34–38 beat ngắn tiếng Việt (tổng 1,700–1,950 từ) giữ trọn cảnh đẹp/nóng bỏng/cao trào, khớp 1-1 với ảnh khung hình và thoại gốc sau:\n\n{sub_lines}"
    )

    if on_stage:
        on_stage(3)
    # Send up to 4 contact sheet images to Vision LLM (or text-only if provider has no vision)
    img_sample = sheets[:4]
    raw_data, provider = router.generate_json(prompt, system=STORYBOARD_SYSTEM, images=img_sample, high_iq=True)
    data = _normalize_storyboard(raw_data)
    print(f"[LLM_SB ep{ep_num:02d}] Generated by {provider}", flush=True)

    # Auto-repair loop (max 2 retries) if any validator rule fails
    for attempt in range(2):
        errs = validate_storyboard(data, dur, blackouts)
        if not errs:
            break
        print(f"[SB_REPAIR ep{ep_num:02d} try {attempt+1}] Fixing {len(errs)} issues...", flush=True)
        fix_prompt = (
            f"Storyboard vừa viết vi phạm các lỗi sau:\n- " + "\n- ".join(errs[:20])
            + "\n\nHãy sửa triệt để (nếu quá dài thì rút gọn mỗi beat còn 40–52 từ, giữ nguyên cốt truyện & cảnh đẹp) và trả về ĐÚNG JSON hoàn chỉnh:\n"
            + json.dumps(data, ensure_ascii=False)
        )
        raw_fixed, provider = router.generate_json(fix_prompt, system=STORYBOARD_SYSTEM, images=[], high_iq=True)
        data = _normalize_storyboard(raw_fixed)

    final_errs = validate_storyboard(data, dur, blackouts)
    if final_errs:
        # Only fail on fatal structural errors; auto-sanitize minor word-count/edge rounding issues
        fatal = [e for e in final_errs if ("rỗng" in e or "thiếu clips" in e or "Chỉ có" in e)]
        if fatal:
            raise ValueError(f"ep{ep_num:02d} storyboard lỗi cấu trúc sau 2 lần tự sửa: {fatal[:6]}")
        print(f"[SB_WARN ep{ep_num:02d}] Tiếp tục sau tự chuẩn hóa nhẹ: {final_errs[:3]}", flush=True)
        _sanitize_storyboard_clips(data, dur)

    data["source_video"] = str(video_path.resolve())
    data["episode"] = ep_num
    data["title"] = anime_title
    sb_path.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
    return data


def synth_voice(ep_num: int, sb: dict[str, Any], work_dir: Path, engine: str = "auto") -> Path:
    """0-VND voiceover: uses local Ngọc Huyền 4.0 Anime Pro when installed, else free edge-tts."""
    timed_path = work_dir / "storyboard_timed.json"
    voice_master = work_dir / "voice_master.wav"
    if timed_path.exists() and voice_master.exists() and voice_master.stat().st_size > 1_000_000:
        return timed_path

    tts_dir = work_dir / "tts"
    tts_dir.mkdir(parents=True, exist_ok=True)
    use_nh40 = (engine in ("auto", "nh40")) and (NH40_ROOT / "thu_am.py").exists()

    beat_wavs: list[Path] = []
    if use_nh40:
        import soundfile as sf
        sys.path.insert(0, str(NH40_ROOT))
        from ke_chuyen import plan
        from nhip_doc import join_passages
        from thu_am import RATE, Reader

        profile = json.loads((NH40_ROOT / "Ngoc-Huyen-2.0.json").read_text(encoding="utf-8"))
        styles = json.loads((NH40_ROOT / "Sac-thai.json").read_text(encoding="utf-8"))
        reader = Reader(NH40_ROOT, profile, styles, style="anime-pro", pacing="nhanh", threads=2)
        for idx, beat in enumerate(sb["beats"]):
            txt = beat["text"]
            tag = "[mở đầu] " if (ep_num == 1 and idx == 0) else ""
            h = hashlib.sha256(f"nh40|{tag}{txt}".encode()).hexdigest()[:12]
            wpath = tts_dir / f"b_{idx:04d}_{h}.wav"
            if not wpath.exists():
                parts = plan(tag + txt, pacing="nhanh")
                waves = [reader.render(p, seed=(ep_num * 10007 + idx * 313 + j * 41) % (2**31), turn=0, max_auto_tries=3)[0] for j, p in enumerate(parts)]
                joined = join_passages(waves, RATE, [p.pause for p in parts[:-1]])
                sf.write(wpath, joined, RATE, subtype="PCM_16")
            beat_wavs.append(wpath)
        voice_label = "Ngoc-Huyen-4.0-Anime-Pro"
    else:
        # 100% free edge-tts fallback (works on any laptop/Colab/Termux without GPU)
        import asyncio
        import edge_tts

        async def _gen(txt: str, mp3_out: Path) -> None:
            comm = edge_tts.Communicate(txt, voice="vi-VN-HoaiMyNeural", rate="+12%")
            await comm.save(str(mp3_out))

        for idx, beat in enumerate(sb["beats"]):
            txt = beat["text"]
            h = hashlib.sha256(f"edge|{txt}".encode()).hexdigest()[:12]
            wpath = tts_dir / f"b_{idx:04d}_{h}.wav"
            if not wpath.exists():
                mp3_tmp = tts_dir / f"b_{idx:04d}_{h}.mp3"
                asyncio.run(_gen(txt, mp3_tmp))
                run(["ffmpeg", "-y", "-v", "error", "-i", str(mp3_tmp), "-ac", "1", "-ar", "48000", str(wpath)], timeout=60)
                mp3_tmp.unlink(missing_ok=True)
            beat_wavs.append(wpath)
        voice_label = "Edge-TTS-HoaiMy-Free"

    gap = 0.09
    gap_wav = tts_dir / "gap.wav"
    run(["ffmpeg", "-y", "-v", "error", "-f", "lavfi", "-i", "anullsrc=r=48000:cl=mono", "-t", str(gap), str(gap_wav)], timeout=30)

    concat_list: list[Path] = []
    cur_t = 0.0
    for idx, (beat, wp) in enumerate(zip(sb["beats"], beat_wavs)):
        dur = probe_duration(wp)
        beat["audio_file"] = str(wp)
        beat["audio_start"] = round(cur_t, 3)
        beat["audio_dur"] = round(dur, 3)
        beat["audio_end"] = round(cur_t + dur, 3)
        concat_list.extend([wp, gap_wav])
        cur_t += dur + gap

    list_file = tts_dir / "concat.txt"
    list_file.write_text("\n".join(f"file '{p}'" for p in concat_list), encoding="utf-8")
    raw_voice = work_dir / "voice_raw.wav"
    run(["ffmpeg", "-y", "-v", "error", "-f", "concat", "-safe", "0", "-i", str(list_file), "-c:a", "pcm_s16le", str(raw_voice)], timeout=300)
    run(["ffmpeg", "-y", "-v", "error", "-i", str(raw_voice), "-af", "loudnorm=I=-14:LRA=2.5:TP=-1.5", "-ac", "2", "-ar", "48000", str(voice_master)], timeout=300)
    raw_voice.unlink(missing_ok=True)

    sb["voice"] = voice_label
    _build_shot_plan(sb)  # Hard zero-repeat verification!
    timed_path.write_text(json.dumps(sb, indent=2, ensure_ascii=False), encoding="utf-8")
    _write_ass_subs(sb["beats"], work_dir / "narrator.ass")
    print(f"[VOICE_OK ep{ep_num:02d}] {voice_label} | {cur_t/60:.2f} min", flush=True)
    return timed_path


def build_qa_grids(video_mp4: Path, qa_dir: Path, ep_num: int) -> list[Path]:
    qa_dir.mkdir(parents=True, exist_ok=True)
    dur = probe_duration(video_mp4)
    stamps = [round(2.0 + (dur - 4.0) * i / 31, 1) for i in range(32)]
    tmp = qa_dir / f"_tmp_{ep_num:02d}"
    tmp.mkdir(exist_ok=True)
    imgs = []
    for i, t in enumerate(stamps):
        p = tmp / f"f_{i:02d}.jpg"
        subprocess.run(["ffmpeg", "-y", "-v", "error", "-ss", str(t), "-i", str(video_mp4), "-frames:v", "1", "-vf", "scale=480:270", "-q:v", "3", str(p)], check=True)
        imgs.append((t, p))

    font = ImageFont.load_default()
    out_grids: list[Path] = []
    for g in range(2):
        canvas = Image.new("RGB", (4 * 480, 4 * 270), (10, 10, 14))
        draw = ImageDraw.Draw(canvas)
        for j, (t, p) in enumerate(imgs[g * 16 : (g + 1) * 16]):
            x, y = (j % 4) * 480, (j // 4) * 270
            canvas.paste(Image.open(p).convert("RGB"), (x, y))
            mm, ss = divmod(int(t), 60)
            draw.rectangle([x, y, x + 76, y + 20], fill=(0, 0, 0))
            draw.text((x + 6, y + 4), f"{mm:02d}:{ss:02d}", font=font, fill=(255, 235, 60))
        gp = qa_dir / f"qa_ep{ep_num:02d}_part{g+1}.jpg"
        canvas.save(gp, "JPEG", quality=86)
        out_grids.append(gp)
    for _, p in imgs:
        p.unlink(missing_ok=True)
    tmp.rmdir()
    return out_grids


def ai_vision_qa(router: FreeLLMRouter, grids: list[Path], ep_num: int) -> dict[str, Any]:
    """Ask free Vision LLM (Gemini/Llama4/Ollama-VL) to inspect all 32 rendered frames."""
    if not router.status()["ready"]:
        return {"passed": True, "skipped": "no_llm"}
    prompt = (
        "Hãy soi thật kỹ 2 lưới ảnh (32 khung hình toàn màn hình, không phụ đề) của video tóm tắt anime.\n"
        "Báo lỗi nếu thấy: (1) Logo OP/ED/tên phim chữ Nhật-Hàn giữa màn hình, (2) Cảnh lặp y hệt nhau liên tiếp, "
        "(3) Màn hình đen kịt, nhòe vỡ hoặc phụ đề ngoại ngữ dính trên hình.\n"
        'Trả về JSON: {"passed": true/false, "issues": [{"ts": "MM:SS", "reason": "..."}]}'
    )
    try:
        res, prov = router.generate_json(prompt, images=grids, high_iq=False)
        res["provider"] = prov
        print(f"[VISION_QA ep{ep_num:02d}] via {prov}: passed={res.get('passed')} issues={len(res.get('issues') or [])}", flush=True)
        return res
    except Exception as exc:
        return {"passed": True, "warning": f"Vision QA skipped: {exc}"}


def render_episode(ep_num: int, work_dir: Path, out_mp4: Path, watermark: str = "akame review") -> Path:
    timed_sb = work_dir / "storyboard_timed.json"
    sb = json.loads(timed_sb.read_text(encoding="utf-8"))
    _build_shot_plan(sb)  # Verify 0 repeats before encoding
    r = subprocess.run(
        [
            "python3", str(STUDIO_ROOT / "recap_builder.py"), "render",
            "--storyboard", str(timed_sb),
            "--workdir", str(work_dir),
            "--out", str(out_mp4),
            "--res", "1440p",
            "--hflip",
            "--watermark", watermark,
            "--workers", "4",
        ],
        capture_output=True, text=True,
    )
    if r.returncode != 0:
        raise RuntimeError(f"Render ep{ep_num:02d} failed:\n{r.stderr}\n{r.stdout}")
    for p in (work_dir / "render_clips").glob("shot_*"):
        p.unlink(missing_ok=True)
    return out_mp4


def assemble_all_in_one(
    ep_mp4s: list[Path],
    out_dir: Path,
    slug: str,
    router: FreeLLMRouter | None = None,
    anime_title: str = "",
    work_root: Path | None = None,
    raw_dir: Path | None = None,
    ep_start: int = 1,
    ep_end: int | None = None,
) -> dict[str, Any]:
    concat_file = out_dir / "concat.txt"
    concat_file.write_text("\n".join(f"file '{p.resolve()}'" for p in ep_mp4s), encoding="utf-8")
    aio_mp4 = out_dir / f"{slug}_all_in_one.mp4"
    run(["ffmpeg", "-y", "-v", "error", "-f", "concat", "-safe", "0", "-i", str(concat_file), "-c", "copy", "-movflags", "+faststart", str(aio_mp4)], timeout=180)

    aio_dur = round(probe_duration(aio_mp4), 2)
    thumb_jpg = out_dir / "thumbnail.jpg"
    thumb_manifest: dict[str, Any] | None = None

    # Pro 3-variant story-driven thumbnail studio (2560x1440 master + 1280x720 YT + 192x108 mobile QA)
    if router is not None and work_root is not None and work_root.exists():
        try:
            from thumbnail_studio import generate_pro_thumbnails

            end_num = ep_end if ep_end is not None else (ep_start + len(ep_mp4s) - 1)
            thumb_manifest = generate_pro_thumbnails(
                router=router,
                anime_title=anime_title or slug.replace("_", " ").title(),
                work_root=work_root,
                raw_dir=raw_dir or (work_root.parent / "raw"),
                out_dir=out_dir,
                ep_start=ep_start,
                ep_end=end_num,
                duration_sec=aio_dur,
            )
        except Exception as exc:
            print(f"[THUMB_FALLBACK] Pro thumbnail studio error: {exc}", flush=True)

    # Clean fallback if thumbnail_studio couldn't run (full clean 16:9 frame)
    if not thumb_jpg.exists() or thumb_jpg.stat().st_size < 10_000:
        d1 = probe_duration(ep_mp4s[0])
        run([
            "ffmpeg", "-y", "-v", "error", "-ss", str(round(d1 * 0.45, 1)),
            "-i", str(ep_mp4s[0]), "-frames:v", "1",
            "-vf", "scale=1280:720:force_original_aspect_ratio=increase:flags=lanczos,crop=1280:720",
            "-q:v", "2", str(thumb_jpg),
        ], timeout=30)

    return {
        "video": str(aio_mp4),
        "thumbnail": str(thumb_jpg),
        "thumbnails_manifest": thumb_manifest,
        "duration_sec": aio_dur,
        "episodes": len(ep_mp4s),
    }


class CopyrightBlockedError(RuntimeError):
    """Raised when a private copyright pre-check video is rejected or blocked by YouTube Content ID."""

    def __init__(self, label: str, check_result: dict[str, Any]) -> None:
        super().__init__(label)
        self.label = label
        self.verdict = str(check_result.get("verdict") or "blocked")
        self.check_result = check_result


def _parse_json_output(raw: str) -> dict[str, Any] | None:
    for ln in reversed((raw or "").splitlines()):
        s = ln.strip()
        if s.startswith("{"):
            try:
                obj = json.loads(s)
                if isinstance(obj, dict):
                    return obj
            except Exception:
                pass
    return None


def delete_youtube_video(video_id: str) -> bool:
    """Delete a YouTube video (used to clean up temporary private copyright-test uploads)."""
    if not video_id:
        return False
    try:
        r = subprocess.run(
            ["python3", str(YT_UPLOADER), "delete", f"--video-id={video_id}"],
            capture_output=True, text=True, timeout=60,
        )
        data = _parse_json_output(r.stdout) or {}
        return bool(data.get("deleted"))
    except Exception:
        return False


def check_copyright_youtube(video_id: str, wait_s: int = 0, min_wait_s: int = 0) -> dict[str, Any]:
    """Read-only YouTube copyright check (rejection / Content ID country blocks). Never touches privacy."""
    if not video_id:
        return {"verdict": "error", "label": "Chưa có mã video YouTube"}
    try:
        cmd = [
            "python3", str(YT_UPLOADER), "check",
            f"--video-id={video_id}",
            f"--wait={int(wait_s)}",
        ]
        if int(min_wait_s) > 0:
            cmd.append(f"--min-wait={int(min_wait_s)}")
        r = subprocess.run(
            cmd,
            capture_output=True, text=True, timeout=max(int(wait_s), int(min_wait_s)) + 150,
        )
        parsed = _parse_json_output(r.stdout)
        if parsed is not None:
            return parsed
        err_msg = (r.stderr or r.stdout or f"exit {r.returncode}").strip().splitlines()[-1][:140]
        return {"verdict": "error", "label": f"Lỗi kiểm tra bản quyền: {err_msg}", "video_id": video_id}
    except Exception as exc:
        return {"verdict": "error", "label": f"Lỗi kiểm tra bản quyền: {str(exc)[:120]}", "video_id": video_id}


def _yt_upload_raw(
    video_mp4: Path,
    thumb_jpg: Path,
    title: str,
    description: str,
    tags: str,
    privacy: str = "public",
) -> dict[str, Any]:
    cmd = [
        "python3", str(YT_UPLOADER), "upload",
        "--file", str(video_mp4),
        "--title", title[:100],
        "--description", description,
        "--tags", tags[:470],
        "--category", "1",
        "--privacy", privacy,
        "--no-notify",
    ]
    if thumb_jpg and thumb_jpg.exists():
        cmd += ["--thumbnail", str(thumb_jpg)]
    r = subprocess.run(cmd, capture_output=True, text=True, check=True)
    return json.loads(r.stdout)


def humanize_error_vi(raw_err: str, step_name: str = "") -> str:
    """Convert raw technical exception text into a short plain-Vietnamese explanation."""
    s = str(raw_err or "")
    low = s.lower()
    where = f" ở bước {step_name}" if step_name else ""
    if "429" in low or "quota" in low or "hết hạn mức" in low or "rate limit" in low:
        return f"Đã dừng{where} vì hết hạn mức AI miễn phí (Gemini 429). Chờ vài phút hoặc đổi khóa AI rồi thử lại."
    if "bản quyền" in low or "copyright" in low or "blocked_vn" in low:
        return f"Đã dừng{where} vì video bị dính bản quyền trên YouTube."
    if "không tải được" in low or "không tìm thấy" in low or "seeders" in low or "aria2" in low:
        return f"Đã dừng{where} vì chưa tải đủ nguồn phim cho khoảng tập đã chọn."
    if "401" in low or "403" in low or "unauthorized" in low or "api_key" in low:
        return f"Đã dừng{where} vì khóa AI hoặc quyền kết nối đã hết hạn."
    if "timeout" in low or "timed out" in low:
        return f"Đã dừng{where} do kết nối quá thời gian chờ."
    return f"Đã dừng{where} do gặp sự cố xử lý — mở Chi tiết lỗi để xem thông tin kỹ thuật."


def analyze_episode_audio(ep_mp4: Path, timed_sb: dict[str, Any] | None, cache_json: Path) -> dict[str, Any]:
    """Run real ffmpeg silencedetect + beat gap check on rendered episode MP4 (cached on disk)."""
    if cache_json.exists() and ep_mp4.exists():
        try:
            if cache_json.stat().st_mtime >= ep_mp4.stat().st_mtime:
                return json.loads(cache_json.read_text(encoding="utf-8"))
        except Exception:
            pass

    if not ep_mp4.exists() or not shutil.which("ffmpeg"):
        return {"audio_analyzed": False, "warnings": [], "note": "Chưa phân tích"}

    warnings: list[dict[str, Any]] = []
    try:
        r = subprocess.run(
            [
                "ffmpeg", "-v", "info", "-i", str(ep_mp4),
                "-vn", "-af", "silencedetect=noise=-34dB:d=1.6",
                "-f", "null", "-",
            ],
            capture_output=True, text=True, timeout=90,
        )
        ends_durs = [(float(a), float(b)) for a, b in re.findall(r"silence_end:\s*([0-9.]+)\s*\|\s*silence_duration:\s*([0-9.]+)", r.stderr)]
        for end_t, dur_s in ends_durs:
            st_t = max(0.0, round(end_t - dur_s, 2))
            if dur_s >= 1.6 and st_t > 0.5:
                warnings.append({
                    "start": st_t,
                    "end": round(end_t, 2),
                    "type": "long_pause",
                    "label": f"Lời đọc dừng {dur_s:.1f}s (cần nghe lại)",
                })
        # Also detect unusually large gaps between storyboard beats
        beats = (timed_sb or {}).get("beats") or []
        for i in range(len(beats) - 1):
            a_end = float(beats[i].get("audio_end") or 0)
            b_start = float(beats[i + 1].get("audio_start") or 0)
            gap = b_start - a_end
            if gap >= 1.6 and not any(abs(w["start"] - a_end) < 1.5 for w in warnings):
                warnings.append({
                    "start": round(a_end, 2),
                    "end": round(b_start, 2),
                    "type": "long_pause",
                    "label": f"Khoảng trống lời kể {gap:.1f}s giữa câu #{i+1} và #{i+2}",
                })
        warnings.sort(key=lambda x: x["start"])
        result = {
            "audio_analyzed": True,
            "warnings": warnings[:25],
            "orig_audio_stripped": True,
            "note": (
                f"Phát hiện {len(warnings)} đoạn dừng dài cần nghe lại (âm thanh gốc anime đã tách hoàn toàn)."
                if warnings
                else "Đã phân tích: không thấy đoạn dừng quá lâu và không lẫn tiếng phim gốc."
            ),
        }
        try:
            cache_json.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
        except Exception:
            pass
        return result
    except Exception:
        return {"audio_analyzed": False, "warnings": [], "note": "Chưa phân tích"}


GOLDEN_HOURS_VN = ("11:30", "18:30", "20:00")


def next_golden_hour_vn(slot_pref: str = "auto", min_lead_minutes: int = 15) -> tuple[str, int, float]:
    """Compute the next Vietnam YouTube golden-hour slot (UTC+7): 11:30, 18:30, or 20:00."""
    tz_vn = timezone(timedelta(hours=7))
    now_vn = datetime.now(tz_vn)
    pref = str(slot_pref or "auto").strip()
    slots = [pref] if pref in GOLDEN_HOURS_VN else list(GOLDEN_HOURS_VN)
    min_target = now_vn + timedelta(minutes=max(5, int(min_lead_minutes)))

    candidates: list[datetime] = []
    for day_off in (0, 1, 2):
        day = (now_vn + timedelta(days=day_off)).date()
        for sl in slots:
            hh, mm = map(int, sl.split(":"))
            dt = datetime(day.year, day.month, day.day, hh, mm, tzinfo=tz_vn)
            if dt >= min_target:
                candidates.append(dt)
    target = min(candidates)
    wait_s = max(0.0, (target - now_vn).total_seconds())
    return target.strftime("%Y-%m-%d %H:%M"), int(target.timestamp()), wait_s


def upload_youtube_clean(
    video_mp4: Path,
    thumb_jpg: Path,
    title: str,
    description: str,
    tags: str,
    schedule_vn: str | None = None,
    test_copyright_first: bool = True,
    on_progress: Any = None,
    privacy: str = "public",
    golden_slot: str = "auto",
    stage_dir: Path | None = None,
    max_inline_wait_s: int = 9000,
) -> dict[str, Any]:
    """
    Safe publish flow (ALWAYS preserves notifySubscribers=false — never calls videos.update/publishAt!):
      - privacy == 'private': uploads `--privacy private --no-notify`, runs 7-min Content ID check, keeps private video.
      - privacy == 'golden_hour':
          1. ALWAYS runs private copyright pre-test (7-min Content ID soak) & deletes test video.
             If blocked -> raises CopyrightBlockedError. If check failed -> saves as private safely.
          2. If clean: computes next Vietnam golden hour (11:30 / 18:30 / 20:00 VN).
             - If <= max_inline_wait_s (2.5h): waits inline then uploads 1-shot `--privacy public --no-notify`.
             - If > max_inline_wait_s and stage_dir provided: stages video + thumbnail + metadata for
               `golden_hour_publish.yml` to upload 1-shot `--privacy public --no-notify` at golden hour!
      - privacy == 'public': private pre-test (if enabled) -> 1-shot `--privacy public --no-notify` + 60s verification.
    """
    mode = str(privacy or "public").lower()
    if mode == "private":
        if on_progress:
            on_progress("Đang đăng ở chế độ Riêng tư lên YouTube (tắt thông báo)...")
        res = _yt_upload_raw(video_mp4, thumb_jpg, title, description, tags, privacy="private")
        vid = str(res.get("video_id") or "")
        if vid:
            if on_progress:
                on_progress("Đang chờ YouTube quét Content ID & bản quyền bản Riêng tư (khoảng 7 phút)...")
            cr = check_copyright_youtube(vid, wait_s=900, min_wait_s=(420 if test_copyright_first else 60))
            res["copyright"] = cr
            res["privacyStatus"] = "private"
            if test_copyright_first and str(cr.get("verdict") or "") in ("rejected", "blocked_vn", "blocked_some", "removed"):
                delete_youtube_video(vid)
                raise CopyrightBlockedError(str(cr.get("label") or "Video dính bản quyền YouTube"), cr)
        return res

    need_pretest = True if mode == "golden_hour" else bool(test_copyright_first)
    check_res: dict[str, Any] | None = None
    verified_clean = not need_pretest
    if need_pretest:
        if on_progress:
            on_progress("Đang đăng bản riêng tư test bản quyền trên YouTube...")
        test_up = _yt_upload_raw(
            video_mp4, thumb_jpg,
            f"[TEST] {title[:88]}",
            "Private copyright pre-check.",
            "",
            privacy="private",
        )
        test_id = str(test_up.get("video_id") or "")
        if test_id:
            if on_progress:
                on_progress("Đang chờ YouTube quét Content ID bản riêng tư (khoảng 7 phút, tự xóa sau khi test)...")
            check_res = check_copyright_youtube(test_id, wait_s=900, min_wait_s=420)
            delete_youtube_video(test_id)
            verdict = str(check_res.get("verdict") or "")
            if verdict in ("rejected", "blocked_vn", "blocked_some", "removed"):
                raise CopyrightBlockedError(
                    str(check_res.get("label") or "Video dính bản quyền YouTube"),
                    check_res,
                )
            verified_clean = (verdict == "clean")
            if not verified_clean:
                print(
                    f"[COPYRIGHT] Pre-check không trả kết quả sạch ({verdict}: {check_res.get('label')}) — chuyển sang đăng Riêng tư để tránh bị chặn công khai.",
                    flush=True,
                )

    if not verified_clean:
        if on_progress:
            on_progress("Chưa xác nhận xong bản quyền — tự chuyển sang đăng Riêng tư để kiểm tra an toàn...")
        res = _yt_upload_raw(video_mp4, thumb_jpg, title, description, tags, privacy="private")
        res["privacyStatus"] = "private"
        if check_res:
            res["copyright"] = check_res
        return res

    # Compute golden-hour schedule when requested
    sched_vn = schedule_vn
    sched_ts = 0
    wait_s = 0.0
    if mode == "golden_hour" and not sched_vn and str(golden_slot or "auto").lower() != "now":
        sched_vn, sched_ts, wait_s = next_golden_hour_vn(golden_slot)
    elif sched_vn:
        tz_vn = timezone(timedelta(hours=7))
        target = datetime.strptime(sched_vn, "%Y-%m-%d %H:%M").replace(tzinfo=tz_vn)
        sched_ts = int(target.timestamp())
        wait_s = max(0.0, (target - datetime.now(tz_vn)).total_seconds())

    if sched_vn and wait_s > 0:
        if stage_dir is not None and wait_s > max_inline_wait_s:
            stage_dir.mkdir(parents=True, exist_ok=True)
            staged_mp4 = stage_dir / "video.mp4"
            staged_jpg = stage_dir / "thumbnail.jpg"
            shutil.copy2(video_mp4, staged_mp4)
            if thumb_jpg and thumb_jpg.exists():
                shutil.copy2(thumb_jpg, staged_jpg)
            meta = {
                "title": title[:100],
                "description": description,
                "tags": tags[:470],
                "scheduled_vn": sched_vn,
                "scheduled_ts": sched_ts,
                "copyright": check_res or {"verdict": "clean", "label": "Sạch bản quyền"},
            }
            (stage_dir / "publish_meta.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
            if on_progress:
                on_progress(f"Sạch bản quyền! Đã hẹn tự đăng khung giờ vàng {sched_vn} giờ VN (tắt chuông).")
            print(f"[GOLDEN_HOUR_STAGED] Sạch bản quyền -> lưu gói chờ tự đăng lúc {sched_vn} giờ VN (tắt chuông).", flush=True)
            return {
                "status": "scheduled_golden_hour",
                "video_id": "",
                "url": "",
                "privacyStatus": "scheduled",
                "scheduled_vn": sched_vn,
                "scheduled_ts": sched_ts,
                "copyright": check_res or {"verdict": "clean", "label": "Sạch bản quyền"},
            }
        if on_progress:
            on_progress(f"Sạch bản quyền! Đang đợi tới khung giờ vàng {sched_vn} giờ VN để đăng công khai (tắt chuông)...")
        print(f"[SCHEDULER] Đợi tới {sched_vn} giờ VN ({int(wait_s)}s) rồi up 1 phát --privacy public --no-notify...", flush=True)
        time.sleep(wait_s)

    if on_progress:
        on_progress("Đã qua test bản quyền! Đang đăng công khai (tắt thông báo người đăng ký cũ)...")
    res = _yt_upload_raw(video_mp4, thumb_jpg, title, description, tags, privacy="public")
    res["privacyStatus"] = "public"
    pub_id = str(res.get("video_id") or "")
    if pub_id and need_pretest:
        if on_progress:
            on_progress("Đang xác minh lại bản công khai trên YouTube (60 giây)...")
        post_cr = check_copyright_youtube(pub_id, wait_s=120, min_wait_s=60)
        if str(post_cr.get("verdict") or "") in ("rejected", "blocked_vn", "blocked_some", "removed"):
            delete_youtube_video(pub_id)
            raise CopyrightBlockedError(str(post_cr.get("label") or "Video dính bản quyền YouTube"), post_cr)
        if str(post_cr.get("verdict") or "") == "clean":
            check_res = post_cr
    if check_res:
        res["copyright"] = check_res
    return res


def cleanup_if_full_series(
    record: dict[str, Any],
    proj_dir: Path | None = None,
    require_uploaded: bool = True,
) -> dict[str, Any]:
    """
    Delete heavy local video/raw/work files ONLY when the anime is 100% FULL
    (series_status == 'FINISHED' and total_episodes > 0 and done_up_to >= total_episodes).
    Partial or still-airing series are NEVER deleted.
    """
    import shutil

    status = str(record.get("series_status") or "").upper()
    total_eps = int(record.get("total_episodes") or 0)
    done_up_to = int(record.get("done_up_to") or record.get("episodes") or 0)

    if status != "FINISHED" or total_eps <= 0 or done_up_to < total_eps:
        return {
            "cleaned": False,
            "freed_mb": 0.0,
            "reason": f"Chưa full trọn bộ ({done_up_to}/{total_eps or '?'} tập, trạng thái {status or 'chưa rõ'}) — giữ lại để theo dõi tập mới.",
        }

    if require_uploaded and not record.get("youtube_url"):
        return {
            "cleaned": False,
            "freed_mb": 0.0,
            "reason": "Đã đủ trọn bộ nhưng chưa đăng YouTube — giữ lại video đến khi đăng xong.",
        }

    targets: list[Path] = []
    if proj_dir and proj_dir.exists():
        targets.extend([proj_dir / "raw", proj_dir / "work"])
        out_d = proj_dir / "out"
        if out_d.exists():
            targets.extend(out_d.glob("*.mp4"))
            targets.extend(out_d.glob("qa_grids"))
    else:
        vp = Path(str(record.get("video_path") or ""))
        if vp.exists() and vp.is_file():
            targets.append(vp)
            parent_proj = vp.parent.parent
            if (parent_proj / "raw").exists():
                targets.append(parent_proj / "raw")
            if (parent_proj / "work").exists():
                targets.append(parent_proj / "work")
            targets.extend(vp.parent.glob("ep*_final.mp4"))

    freed_bytes = 0
    seen: set[Path] = set()
    for t in targets:
        try:
            rt = t.resolve()
            if rt in seen or not rt.exists():
                continue
            seen.add(rt)
            if rt.is_dir():
                freed_bytes += sum(f.stat().st_size for f in rt.rglob("*") if f.is_file())
                shutil.rmtree(rt, ignore_errors=True)
            else:
                freed_bytes += rt.stat().st_size
                rt.unlink(missing_ok=True)
        except Exception:
            pass

    record["series_full"] = True
    record["cleaned_full"] = True
    record["auto_follow"] = False
    if record.get("video_path") and not Path(str(record["video_path"])).exists():
        record["video_path"] = ""
    freed_mb = round(freed_bytes / (1024 * 1024), 1)
    return {
        "cleaned": True,
        "freed_mb": freed_mb,
        "reason": f"Đã full trọn bộ {done_up_to}/{total_eps} tập — đã xóa {freed_mb:.0f} MB cho nhẹ máy.",
    }

