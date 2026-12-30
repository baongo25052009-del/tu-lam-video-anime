#!/usr/bin/env python3
"""
Anime Recap Studio — Transformative Vietnamese Anime Recap Pipeline.

Calibrated from empirical forensics of 7 monetized Vietnamese anime recap channels
(XiaoLin Review, Chu Be M, Bo Kin, Hiep Si Anime, Ranker Anime, Tra Sua Studio, Meo Gay Anime):
  - 100% strips original anime audio (zero Japanese audio leakage)
  - Fast, tight Vietnamese narration (91-94% speech density, -13 LUFS, LRA ~1.5 LU)
  - Hard shot cap 1.5s-3.5s (never >4.5s unmodified clip), 30fps re-timing
  - Clean transformative visual grading (subtle zoom/crop, optional hflip, watermark, narrator sub bar)
  - Automated QA audit + direct upload via yt_uploader.py

Commands:
  ingest   --input raw.mp4 --outdir workdir         Extract subs/scenes/contact sheets
  tts      --storyboard sb.json --outdir workdir    Generate tightly paced VN voiceover + timings
  render   --storyboard sb.json --workdir workdir --out final.mp4 [options]
  qa       --video final.mp4                        Verify cut rhythm, loudness, contact sheet
"""

import argparse
import asyncio
import json
import math
import re
import statistics
import subprocess
import sys
from pathlib import Path
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))
from video_profile import (  # noqa: E402
    AUDIO_BITRATE,
    AUDIO_CHANNELS,
    AUDIO_CODEC,
    AUDIO_SAMPLE_RATE,
    VIDEO_CRF,
    VIDEO_FPS,
    VIDEO_HEIGHT,
    VIDEO_LEVEL,
    VIDEO_MIN_SHOT_SPEED,
    VIDEO_PIX_FMT,
    VIDEO_PLAYBACK_SPEED,
    VIDEO_PRESET,
    VIDEO_PROFILE,
    VIDEO_RES_LABEL,
    VIDEO_TIMESCALE,
    VIDEO_TUNE,
    VIDEO_WIDTH,
    FrameExtractError,
    extract_video_frame,
    probe_media_bounds,
)

VOICE_DEFAULT = "vi-VN-HoaiMyNeural"
RATE_DEFAULT = "+22%"
MAX_SHOT_SEC = 2.4
INTRO_MAX_SHOT_SEC = 1.75
MIN_SHOT_SEC = 1.0


def run(cmd: list[str], timeout: int = 1800) -> subprocess.CompletedProcess:
    r = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
    if r.returncode != 0:
        raise RuntimeError(f"Command failed ({r.returncode}): {' '.join(cmd[:6])}\n{r.stderr[-800:]}")
    return r


def probe_duration(path: Path) -> float:
    r = run([
        "ffprobe", "-v", "error", "-show_entries", "format=duration",
        "-of", "default=noprint_wrappers=1:nokey=1", str(path),
    ], timeout=30)
    return float(r.stdout.strip())


def cmd_ingest(args: argparse.Namespace) -> None:
    inp = Path(args.input).resolve()
    out = Path(args.outdir).resolve()
    out.mkdir(parents=True, exist_ok=True)
    if not inp.is_file():
        sys.exit(f"Input file not found: {inp}")

    # 1. Probe streams (check embedded subtitles)
    r = run([
        "ffprobe", "-v", "quiet", "-print_format", "json",
        "-show_format", "-show_streams", str(inp),
    ], timeout=60)
    meta = json.loads(r.stdout)
    dur = float(meta["format"]["duration"])
    sub_streams = [s for s in meta["streams"] if s.get("codec_type") == "subtitle"]

    extracted_subs = []
    for idx, s in enumerate(sub_streams):
        lang = s.get("tags", {}).get("language", f"sub{idx}")
        sub_file = out / f"sub_{idx}_{lang}.srt"
        try:
            run(["ffmpeg", "-y", "-v", "error", "-i", str(inp), "-map", f"0:s:{idx}", str(sub_file)], timeout=120)
            extracted_subs.append(str(sub_file))
        except RuntimeError:
            pass

    # 2. Scene detection
    r_sc = subprocess.run([
        "ffmpeg", "-v", "info", "-i", str(inp),
        "-vf", f"fps=3,scale=320:-2,select='gt(scene,{args.scene_thresh})',showinfo",
        "-an", "-f", "null", "-",
    ], capture_output=True, text=True, timeout=600)
    cuts = sorted(set(
        round(float(m.group(1)), 2)
        for m in re.finditer(r"pts_time:([0-9.]+)", r_sc.stderr)
        if 0 < float(m.group(1)) < dur
    ))
    pts = [0.0] + cuts + [round(dur, 2)]
    scenes = [
        {"id": i, "start": pts[i], "end": pts[i + 1], "dur": round(pts[i + 1] - pts[i], 2)}
        for i in range(len(pts) - 1)
        if pts[i + 1] - pts[i] >= 0.4
    ]

    # 3. Visual contact sheets every `grid_step` seconds (16 frames per sheet)
    sheets_dir = out / "sheets"
    sheets_dir.mkdir(exist_ok=True)
    step = args.grid_step
    bounds = probe_media_bounds(inp)
    safe_dur = float(bounds.get("safe_end_sec") or 0.0) or dur
    stamps = [t for t in range(2, max(3, int(safe_dur) - 2), step)]
    sheet_files = []
    for s_idx in range(0, len(stamps), 16):
        batch = stamps[s_idx:s_idx + 16]
        tmp_imgs = []
        for j, ts in enumerate(batch):
            img = sheets_dir / f"tmp_{s_idx}_{j:02d}.jpg"
            mm, ss = divmod(ts, 60)
            try:
                extract_video_frame(
                    inp,
                    float(ts),
                    img,
                    vf=f"scale=320:180,drawbox=0:0:78:20:black@0.75:t=fill,drawtext=text='{mm:02d}\\:{ss:02d}':x=4:y=3:fontsize=14:fontcolor=yellow",
                    quality=4,
                    per_attempt_timeout=10.0,
                    total_timeout=22.0,
                    threads=1,
                    pre_roll_sec=8.0,
                    allow_earlier=True,
                    min_ts=max(0.0, float(ts) - 4.0),
                    bounds=bounds,
                )
                tmp_imgs.append(img)
            except FrameExtractError:
                img.unlink(missing_ok=True)
        if tmp_imgs:
            while len(tmp_imgs) < 16:
                tmp_imgs.append(tmp_imgs[-1])
            grid_path = sheets_dir / f"sheet_{s_idx // 16:02d}.jpg"
            inputs = []
            for img in tmp_imgs[:16]:
                inputs += ["-i", str(img)]
            layout = "|".join(f"{(i % 4) * 320}_{(i // 4) * 180}" for i in range(16))
            fc = "".join(f"[{i}:v]" for i in range(16)) + f"xstack=inputs=16:layout={layout}[out]"
            run(["ffmpeg", "-y", "-v", "error", *inputs, "-filter_complex", fc, "-map", "[out]", "-frames:v", "1", str(grid_path)], timeout=60)
            sheet_files.append(str(grid_path))
            for img in set(tmp_imgs):
                img.unlink(missing_ok=True)

    manifest = {
        "source": str(inp),
        "duration_sec": round(dur, 2),
        "subtitles": extracted_subs,
        "scene_count": len(scenes),
        "scenes": scenes,
        "contact_sheets": sheet_files,
    }
    (out / "ingest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False))
    print(json.dumps({
        "status": "ingested",
        "duration_sec": round(dur, 2),
        "subtitles": extracted_subs,
        "scene_count": len(scenes),
        "contact_sheets": sheet_files,
    }, indent=2, ensure_ascii=False))


async def _synth_edge_tts(text: str, out_mp3: Path, voice: str) -> None:
    import random
    import edge_tts
    last_err = None
    tmp_mp3 = out_mp3.with_suffix(".mp3.tmp")
    for attempt in range(1, 17):
        try:
            comm = edge_tts.Communicate(text=text, voice=voice)
            await comm.save(str(tmp_mp3))
            if tmp_mp3.exists() and tmp_mp3.stat().st_size > 500:
                tmp_mp3.replace(out_mp3)
                return
        except Exception as exc:
            last_err = exc
            if tmp_mp3.exists():
                tmp_mp3.unlink(missing_ok=True)
        await asyncio.sleep(min(6.0, 0.8 + 0.4 * attempt + random.uniform(0.2, 1.2)))
    raise RuntimeError(f"edge-tts failed after 16 attempts: {last_err}")


def _tighten_voice_clip(raw_mp3: Path, clean_wav: Path, tempo: float = 1.24) -> float:
    """Speed up cleanly with atempo, trim dead air (>0.16s), and apply broadcast voice compression -> ~275 WPM, 92%+ speech density."""
    af = (
        f"atempo={tempo:.3f},"
        "highpass=f=80,"
        "silenceremove=start_periods=1:start_threshold=-38dB:start_silence=0.04,"
        "acompressor=threshold=-20dB:ratio=4:attack=5:release=60:makeup=3,"
        "aresample=48000"
    )
    run(["ffmpeg", "-y", "-v", "error", "-i", str(raw_mp3), "-af", af, "-ac", "1", "-ar", "48000", str(clean_wav)], timeout=60)
    return probe_duration(clean_wav)


def _fmt_ass_time(sec: float) -> str:
    h = int(sec // 3600)
    m = int((sec % 3600) // 60)
    s = sec % 60
    return f"{h}:{m:02d}:{s:05.2f}"


ASS_HEADER = """[Script Info]
ScriptType: v4.00+
PlayResX: 1920
PlayResY: 1080
WrapStyle: 2

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: Narrator,Roboto,40,&H00FFFFFF,&H000000FF,&H00000000,&H99000000,-1,0,0,0,100,100,0,0,1,2,0,2,80,80,22,1

[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
"""


def _build_sub_events(beats: list[dict]) -> list[tuple[float, float, str]]:
    events: list[tuple[float, float, str]] = []
    for b in beats:
        text = b["text"].strip().replace("\n", " ").replace("{", "(").replace("}", ")")
        start, end = float(b["audio_start"]), float(b["audio_end"])
        words = text.split()
        if not words or end <= start:
            continue
        chunk_words = 11
        chunks = [" ".join(words[i:i + chunk_words]) for i in range(0, len(words), chunk_words)]
        total_chars = max(1, sum(len(c) for c in chunks))
        cur = start
        for c in chunks:
            dur = (end - start) * (len(c) / total_chars)
            nxt = min(end, cur + dur)
            events.append((cur, nxt, c))
            cur = nxt
    return events


def _write_ass_subs(beats: list[dict], out_ass: Path) -> None:
    lines = [ASS_HEADER]
    for s, e, c in _build_sub_events(beats):
        lines.append(f"Dialogue: 0,{_fmt_ass_time(s)},{_fmt_ass_time(e)},Narrator,,0,0,0,,{c}\n")
    out_ass.write_text("".join(lines), encoding="utf-8")


TTS_PRON_MAP = [
    ("akame review", "A-ka-mê ri-viu"),
    ("Akame Review", "A-ka-mê ri-viu"),
    ("Chitose", "Chi-tô-sê"),
    ("Nanase", "Na-na-sê"),
    ("Yuzuki", "Yu-du-ki"),
    ("Aomi", "A-ô-mi"),
    ("Yuuko", "Yưu-kô"),
    ("Hiiragi", "Hi-i-ra-ghi"),
    ("Uchida", "U-chi-đa"),
    ("Nazuna", "Na-du-na"),
    ("Ayase", "A-ya-sê"),
    ("Ezaki", "Ê-da-ki"),
    ("Wataya", "Oa-ta-ya"),
    ("Kuranosuke", "Ku-ra-nô-su-kê"),
    ("Kura-sensei", "thầy Ku-ra"),
    ("Misaki", "Mi-sa-ki"),
    ("Mai Todo", "Mai Tô-đô"),
    ("Ashiba", "A-shi-ba"),
    ("Ashitaka", "A-shi-ta-ka"),
    ("Fujishi", "Fu-ji-shi"),
    ("Fukui", "Fu-ku-i"),
    ("Asuwa", "A-su-oa"),
    ("Ashiwa", "A-shi-oa"),
    ("Echizen", "Ê-chi-den"),
    ("Jimbocho", "Jim-bô-chô"),
    ("Takadanobaba", "Ta-ka-đa-nô-ba-ba"),
    ("Kabukicho", "Ka-bu-ki-chô"),
    ("Kinokuniya", "Ki-nô-ku-ni-ya"),
    ("Shinkansen", "Shin-kan-sen"),
    ("Ramune", "Ra-mu-nê"),
    ("Inter-High", "In-tơ Hai"),
    ("Team", "nhóm"),
    ("Papico", "Pa-pi-kô"),
    ("Love Hotel", "khách sạn tình yêu"),
    ("tsundere", "ngoài lạnh trong nóng"),
    ("senpai", "đàn chị"),
    ("All In One", "trọn bộ"),
]


def _tts_phonetic(text: str, lexicon: dict[str, Any] | None = None) -> str:
    try:
        repo_root = str(Path(__file__).resolve().parents[1])
        if repo_root not in sys.path:
            sys.path.insert(0, repo_root)
        from pronunciation import prepare_spoken_text

        merged = dict(TTS_PRON_MAP)
        if isinstance(lexicon, dict):
            src = lexicon.get("entries") if isinstance(lexicon.get("entries"), dict) else lexicon
            for k, v in src.items():
                if isinstance(k, str) and isinstance(v, str) and k.strip() and v.strip():
                    merged[k.strip()] = v.strip()
        return prepare_spoken_text(text, merged, auto_transliterate_unknown=True, sanitize_punct=True)
    except Exception:
        out = text
        for src, dst in TTS_PRON_MAP:
            out = out.replace(src, dst)
        return out


def cmd_tts(args: argparse.Namespace) -> None:
    sb_path = Path(args.storyboard).resolve()
    out = Path(args.outdir).resolve()
    tts_dir = out / "tts"
    tts_dir.mkdir(parents=True, exist_ok=True)
    sb = json.loads(sb_path.read_text(encoding="utf-8"))

    voice = args.voice or sb.get("voice", VOICE_DEFAULT)
    tempo = float(args.tempo if args.tempo is not None else sb.get("tempo", 1.24))

    gap = 0.08  # crisp 80ms inter-beat breath -> ~92-94% speech density
    gap_wav = tts_dir / "gap.wav"
    run(["ffmpeg", "-y", "-v", "error", "-f", "lavfi", "-i", "anullsrc=r=48000:cl=mono", "-t", str(gap), str(gap_wav)], timeout=30)

    # 1. Concurrently synthesize any missing raw MP3 files (network-bound)
    async def synth_all() -> None:
        sem = asyncio.Semaphore(4)
        total = len(sb["beats"])

        async def one(idx: int, txt: str) -> None:
            raw_mp3 = tts_dir / f"beat_{idx:04d}.mp3"
            if args.resume and raw_mp3.exists() and raw_mp3.stat().st_size > 1000:
                return
            async with sem:
                await _synth_edge_tts(_tts_phonetic(txt), raw_mp3, voice)
                print(f"[tts] {sb_path.parent.name} beat {idx+1}/{total} ok", file=sys.stderr, flush=True)

        await asyncio.gather(*(one(i, b["text"]) for i, b in enumerate(sb["beats"])))

    asyncio.run(synth_all())

    # 2. Tighten tempo/silence & compute exact timeline
    concat_list = []
    cur_t = 0.0
    for i, beat in enumerate(sb["beats"]):
        raw_mp3 = tts_dir / f"beat_{i:04d}.mp3"
        clean_wav = tts_dir / f"beat_{i:04d}.wav"
        dur = _tighten_voice_clip(raw_mp3, clean_wav, tempo=tempo)
        beat["audio_file"] = str(clean_wav)
        beat["audio_start"] = round(cur_t, 3)
        beat["audio_dur"] = round(dur, 3)
        beat["audio_end"] = round(cur_t + dur, 3)
        concat_list.append(clean_wav)
        concat_list.append(gap_wav)
        cur_t += dur + gap

    # Concatenate & loudnorm entire voice track to -13 LUFS, LRA 1.8 LU
    list_file = tts_dir / "concat.txt"
    list_file.write_text("\n".join(f"file '{p}'" for p in concat_list), encoding="utf-8")
    voice_raw = out / "voice_raw.wav"
    voice_norm = out / "voice_master.wav"
    run(["ffmpeg", "-y", "-v", "error", "-f", "concat", "-safe", "0", "-i", str(list_file), "-c:a", "pcm_s16le", str(voice_raw)], timeout=300)
    run([
        "ffmpeg", "-y", "-v", "error", "-i", str(voice_raw),
        "-af", "loudnorm=I=-13:LRA=2:TP=-1.5", "-ac", "2", "-ar", "48000", str(voice_norm),
    ], timeout=300)

    timed_sb = out / "storyboard_timed.json"
    timed_sb.write_text(json.dumps(sb, indent=2, ensure_ascii=False), encoding="utf-8")
    _write_ass_subs(sb["beats"], out / "narrator.ass")

    print(json.dumps({
        "status": "tts_ready",
        "beats": len(sb["beats"]),
        "total_duration_sec": round(cur_t, 2),
        "voice_master": str(voice_norm),
        "narrator_ass": str(out / "narrator.ass"),
        "storyboard_timed": str(timed_sb),
    }, indent=2, ensure_ascii=False))


_SEAM_CONTINUOUS_MOMENTS = {"impact", "reveal", "adult_charm", "adult_romance"}


def _is_seam_pair(cur_beat: dict, nxt_beat: dict, default_src: str) -> bool:
    """True when two consecutive matched beats continue the same source shot across a sentence split."""
    if not (cur_beat.get("phrase_id") and cur_beat.get("edit_role") and nxt_beat.get("phrase_id") and nxt_beat.get("edit_role")):
        return False
    if cur_beat.get("flashback") or nxt_beat.get("flashback"):
        return False
    cur_clips = cur_beat.get("clips") or []
    nxt_clips = nxt_beat.get("clips") or []
    if not cur_clips or not nxt_clips:
        return False
    c_last = cur_clips[-1]
    n_first = nxt_clips[0]
    if c_last.get("source", default_src) != n_first.get("source", default_src):
        return False
    if abs(float(n_first["start"]) - float(c_last["end"])) > 0.15:
        return False
    def _cont_ok(b: dict) -> bool:
        return (
            str(b.get("edit_role") or "").strip().lower() == "action"
            or str(b.get("moment") or "").strip().lower() in _SEAM_CONTINUOUS_MOMENTS
        )
    return _cont_ok(cur_beat) and _cont_ok(nxt_beat)


def _matched_shots(
    beat, beat_index, default_source, first_frame, end_frame, first_index, previous,
    *, seam_start: bool = False, seam_end: bool = False, target_speed: float = VIDEO_PLAYBACK_SPEED,
):
    """Place measured speech over its selected camera takes without jumping past the action."""
    clips = beat["clips"]
    frames = end_frame - first_frame
    spans = [c["end"] - c["start"] for c in clips]
    if not clips or frames < len(clips) or min(spans) <= 0:
        raise ValueError(f"Cụm {beat.get('phrase_id')} có số khung hình không hợp lệ.")
    fps = 30
    total = sum(spans)
    if total < frames / fps * VIDEO_MIN_SHOT_SPEED:
        raise ValueError(f"Cụm {beat.get('phrase_id')} thiếu hình khớp cho {frames/fps:.1f}s lời đọc thực.")
    eff_target_speed = max(0.75, min(1.50, float(target_speed or VIDEO_PLAYBACK_SPEED)))
    # Preserve real motion at eff_target_speed (default 1.05x) where footage allows.
    # Weight time by available footage and rebalance integer frame boundaries so 30fps rounding
    # never pushes an individual clip below VIDEO_MIN_SHOT_SPEED when sibling clips have headroom.
    frame_counts: list[int] = []
    c_cur = first_frame
    cumulative = 0.0
    for i, span in enumerate(spans):
        cumulative += span
        stop = max(c_cur + 1, min(end_frame - (len(clips) - i - 1), first_frame + round(frames * cumulative / total)))
        frame_counts.append(stop - c_cur)
        c_cur = stop
    if len(clips) > 1:
        for _ in range(len(clips) * 3):
            worst_i = min(range(len(clips)), key=lambda idx: spans[idx] / (frame_counts[idx] / fps))
            worst_spd = spans[worst_i] / (frame_counts[worst_i] / fps)
            if worst_spd >= VIDEO_MIN_SHOT_SPEED or frame_counts[worst_i] <= 1:
                break
            donors = [
                idx for idx in range(len(clips))
                if idx != worst_i and (spans[idx] / ((frame_counts[idx] + 1) / fps)) >= VIDEO_MIN_SHOT_SPEED
            ]
            if donors:
                best_j = max(donors, key=lambda idx: spans[idx] / ((frame_counts[idx] + 1) / fps))
                frame_counts[worst_i] -= 1
                frame_counts[best_j] += 1
                continue
            # Even when sum(floor(span*30/0.72)) == frames - 1, maximize minimum clip speed across the beat.
            best_j = max(
                (idx for idx in range(len(clips)) if idx != worst_i),
                key=lambda idx: spans[idx] / ((frame_counts[idx] + 1) / fps),
            )
            if (spans[best_j] / ((frame_counts[best_j] + 1) / fps)) > worst_spd + 1e-4:
                frame_counts[worst_i] -= 1
                frame_counts[best_j] += 1
            else:
                break

    out = []
    cursor = first_frame
    is_flashback = bool(beat.get("flashback"))
    mom = str(beat.get("moment") or "").strip().lower()
    role = str(beat.get("edit_role") or "").strip().lower()
    for i, (clip, span, fc) in enumerate(zip(clips, spans, frame_counts)):
        stop = cursor + fc
        length = fc / fps
        speed = min(eff_target_speed, span / length)
        take = min(span, length * speed)
        focus = float(clip["focus"])
        if not clip["start"] <= focus <= clip["end"]:
            raise ValueError(f"Cụm {beat.get('phrase_id')} có điểm hành động ngoài cảnh.")
        # Leave generous follow-through after an impact, reveal, comedy punchline, charming entrance, or romantic spark.
        # For a visual_cue (silent visual gag / reversal detail), surface the detail early so viewers spot it before the punchline.
        if clip.get("milestone") == "visual_cue":
            lead = 0.25
        elif role == "action" or mom == "impact":
            lead = 0.40
        elif role == "reaction" or mom in ("reveal", "emotion", "comedy", "romance", "adult_charm", "adult_romance"):
            lead = 0.34
        elif role == "detail":
            lead = 0.40
        else:
            lead = 0.48
        start = max(clip["start"], min(focus - take * lead, clip["end"] - take))
        # Keep continuous motion flush across split-sentence seams whenever the marked focus stays visible!
        if i == 0 and seam_start and clip["start"] <= focus <= clip["start"] + take + 0.001:
            start = clip["start"]
        elif i == len(clips) - 1 and seam_end and clip["end"] - take - 0.001 <= focus <= clip["end"]:
            start = max(clip["start"], clip["end"] - take)
        source = clip.get("source", default_source)
        if not is_flashback and start < previous.get(source, -1) - 0.001:
            raise ValueError(f"Cụm {beat.get('phrase_id')} dùng lại khung hình nguồn.")
        if not is_flashback:
            previous[source] = start+take
        shot_obj = {
            "index": first_index+i, "beat_index": beat_index, "source": source,
            "start": start, "src_end": start+take, "clip_span": span, "focus": focus,
            "zoom": 1.0, "hflip": False, "speed": speed, "frames": stop-cursor,
            "timeline_start": cursor/fps, "timeline_end": stop/fps, "render_dur": length,
            "flashback": is_flashback, "is_intro": bool(beat.get("is_intro")),
            "phrase_id": beat["phrase_id"], "edit_role": beat["edit_role"],
            "moment": mom or "normal",
        }
        if clip.get("key_shot"):
            shot_obj["key_shot"] = True
        if clip.get("reaction_shot"):
            shot_obj["reaction_shot"] = True
        if clip.get("milestone"):
            shot_obj["milestone"] = clip["milestone"]
        out.append(shot_obj)
        cursor = stop
    return out


def _build_shot_plan(sb: dict) -> list[dict]:
    """Expand storyboard beats into strictly chronological, ZERO-REPEAT 30fps shots (<= MAX_SHOT_SEC).

    Guarantees:
      1. NEVER modulo-wraps or loops backwards over a beat's clips.
      2. Every shot stays 100% inside a single verified source clip interval [c_start, c_end].
      3. Across non-flashback beats, source intervals NEVER overlap and strictly progress forward.
      4. Raises ValueError if a beat lacks enough unique source footage (>= 80% of beat audio duration).
    """
    default_src = sb["source_video"]
    target_speed = max(0.75, min(1.50, float(sb.get("playback_speed") or VIDEO_PLAYBACK_SPEED)))
    shots: list[dict] = []
    cur_frame = 0
    prev_global_end_by_src: dict[str, float] = {}
    all_beats = sb["beats"]

    for b_idx, beat in enumerate(all_beats):
        # Match exact beat timeline: end at next beat's audio_start (or audio_end + 0.11 for last beat)
        if b_idx + 1 < len(all_beats):
            next_start = float(all_beats[b_idx + 1]["audio_start"])
            target_end_frame = round(next_start * 30)
        else:
            target_end_frame = round(float(sb.get("audio_duration", float(beat["audio_end"]) + 0.11)) * 30)
        if beat.get("phrase_id") and beat.get("edit_role"):
            seam_s = b_idx > 0 and _is_seam_pair(all_beats[b_idx - 1], beat, default_src)
            seam_e = b_idx + 1 < len(all_beats) and _is_seam_pair(beat, all_beats[b_idx + 1], default_src)
            shots.extend(_matched_shots(beat, b_idx, default_src, cur_frame, target_end_frame,
                                        len(shots), prev_global_end_by_src,
                                        seam_start=seam_s, seam_end=seam_e, target_speed=target_speed))
            cur_frame = target_end_frame
            continue
        beat_frames = max(15, target_end_frame - cur_frame)
        target_dur = beat_frames / 30.0

        raw_clips = beat.get("clips") or []
        if not raw_clips:
            raise ValueError(f"Beat {b_idx+1} missing clips: {beat.get('text', '')[:60]}")

        # Normalize and merge overlapping clips within the beat (preserving chronological order)
        norm_clips: list[dict] = []
        for c in raw_clips:
            src = c.get("source", default_src)
            cs = float(c["start"])
            ce = float(c["end"])
            if ce <= cs + 0.25:
                raise ValueError(f"Beat {b_idx+1} has invalid clip [{cs}, {ce}]")
            if norm_clips and norm_clips[-1]["source"] == src and cs < norm_clips[-1]["end"]:
                norm_clips[-1]["end"] = max(norm_clips[-1]["end"], ce)
            else:
                norm_clips.append({
                    "source": src,
                    "start": cs,
                    "end": ce,
                    "hflip": c.get("hflip"),
                    "zoom": c.get("zoom"),
                    "speed": c.get("speed"),
                })

        # Ensure non-flashback clips don't rewind before previous beat's last used timestamp
        is_flashback = bool(beat.get("flashback", False))
        if not is_flashback:
            for nc in norm_clips:
                prev_end = prev_global_end_by_src.get(nc["source"], -1.0)
                if nc["start"] < prev_end - 0.05:
                    # Trim start forward if overlap is minor and enough footage remains; else error loudly
                    if nc["end"] - prev_end >= 0.8:
                        nc["start"] = round(prev_end, 2)
                    else:
                        raise ValueError(
                            f"Beat {b_idx+1} rewinds/overlaps previous beat! "
                            f"clip=[{nc['start']:.2f}, {nc['end']:.2f}] < prev_end={prev_end:.2f}"
                        )

        spans = [max(0.0, nc["end"] - nc["start"]) for nc in norm_clips]
        total_src = sum(spans)
        if total_src < target_dur * 0.78:
            raise ValueError(
                f"Beat {b_idx+1} has only {total_src:.2f}s unique footage for {target_dur:.2f}s audio "
                f"(refusing to loop!). Text: {beat.get('text', '')[:70]}"
            )

        # Number of shots needed: ultra-snappy montage during intro (<=1.75s) and tight body cuts (<=2.4s)
        is_intro_beat = bool(beat.get("is_intro", False))
        shot_cap = INTRO_MAX_SHOT_SEC if is_intro_beat else MAX_SHOT_SEC
        max_f = math.floor(shot_cap * 30)
        needed = max(len(norm_clips), math.ceil(beat_frames / max_f))
        if needed > beat_frames:
            raise ValueError(f"Beat {b_idx+1} has more source clips than output frames")
        # Distribute `needed` shots across `norm_clips` proportionally to each clip's span (at least 1 per clip)
        alloc = [1] * len(norm_clips)
        extra = needed - len(norm_clips)
        while extra > 0:
            # Give extra shot to clip with largest average span per currently allocated shot
            best_j = max(range(len(norm_clips)), key=lambda j: spans[j] / alloc[j])
            alloc[best_j] += 1
            extra -= 1

        shot_specs: list[tuple[dict, float, float, float]] = []
        for nc, k_cnt in zip(norm_clips, alloc):
            sp = nc["end"] - nc["start"]
            bucket = sp / k_cnt
            for j in range(k_cnt):
                b_lo = nc["start"] + j * bucket
                b_hi = nc["start"] + (j + 1) * bucket
                shot_specs.append((nc, b_lo, b_hi, bucket))

        # Organic varied shot rhythm (avoids robotic equal-length cuts while respecting shot_cap)
        n_sh = len(shot_specs)
        rhythm_pat = (0.86, 1.12, 0.92, 1.10, 0.96, 1.04)
        raw_w = [rhythm_pat[(len(shots) + k) % len(rhythm_pat)] for k in range(n_sh)]
        w_sum = sum(raw_w) or 1.0
        min_f = min(max(1, round(MIN_SHOT_SEC * 30)), beat_frames // n_sh)
        frame_alloc = [max(min_f, min(max_f, int(round(beat_frames * w / w_sum)))) for w in raw_w]
        diff_f = beat_frames - sum(frame_alloc)
        idx_adj = 0
        while diff_f:
            j = idx_adj % n_sh
            if diff_f > 0 and frame_alloc[j] < max_f:
                frame_alloc[j] += 1
                diff_f -= 1
            elif diff_f < 0 and frame_alloc[j] > min_f:
                frame_alloc[j] -= 1
                diff_f += 1
            idx_adj += 1

        # Center-staggered editorial jump-cuts so consecutive shots skip dead filler between cuts
        zoom_cycle = (1.08, 1.13, 1.10, 1.15)
        speed_cycle = (1.06, 1.10, 1.08, 1.12)
        drift_cycle = (
            (0.42, 0.58, 0.48, 0.46),
            (0.58, 0.42, 0.46, 0.50),
            (0.45, 0.55, 0.52, 0.46),
            (0.55, 0.45, 0.46, 0.52),
        )
        for k, ((nc, b_lo, b_hi, bucket), sf) in enumerate(zip(shot_specs, frame_alloc)):
            if sf < 1:
                continue
            render_dur = sf / 30.0
            default_spd = (1.12 if k % 2 == 0 else 1.16) if is_intro_beat else speed_cycle[len(shots) % len(speed_cycle)]
            req_speed = float(nc["speed"]) if nc["speed"] is not None else default_spd
            avail = b_hi - b_lo

            # Center slice inside each bucket (with mild stagger) to maximize non-contiguous jump-cut gaps
            if avail >= render_dur * req_speed:
                slack = avail - render_dur * req_speed
                frac = (0.44, 0.56, 0.40, 0.60)[k % 4]
                s_start = b_lo + slack * frac
                src_dur = render_dur * req_speed
                speed = req_speed
            else:
                s_start = b_lo
                src_dur = avail
                speed = avail / render_dur

            zoom = nc.get("zoom")
            if zoom is None:
                zoom = zoom_cycle[len(shots) % len(zoom_cycle)]
            px0, px1, py0, py1 = drift_cycle[len(shots) % len(drift_cycle)]

            shots.append({
                "index": len(shots),
                "beat_index": b_idx,
                "source": nc["source"],
                "start": round(s_start, 3),
                "src_end": round(s_start + src_dur, 3),
                "clip_span": round(avail, 3),
                "hflip": nc.get("hflip"),
                "zoom": float(zoom),
                "pan_x": px0,
                "pan_x1": px1,
                "pan_y": py0,
                "pan_y1": py1,
                "speed": round(float(speed), 4),
                "frames": sf,
                "render_dur": round(render_dur, 4),
                "timeline_start": round(cur_frame / 30.0, 4),
                "timeline_end": round((cur_frame + sf) / 30.0, 4),
                "flashback": is_flashback,
                "is_intro": is_intro_beat,
            })
            cur_frame += sf
            if not is_flashback:
                prev_global_end_by_src[nc["source"]] = max(
                    prev_global_end_by_src.get(nc["source"], 0.0),
                    s_start + src_dur,
                )

    # Final ironclad invariant check: ZERO overlapping non-flashback shots across entire episode!
    by_src: dict[str, list[dict]] = {}
    for sh in shots:
        if not sh["flashback"]:
            by_src.setdefault(sh["source"], []).append(sh)
    for src, s_list in by_src.items():
        for i in range(1, len(s_list)):
            prev_sh, cur_sh = s_list[i - 1], s_list[i]
            if cur_sh["start"] < prev_sh["src_end"] - 0.05:
                raise RuntimeError(
                    f"INVARIANT VIOLATION: Shot {cur_sh['index']} ({cur_sh['start']:.2f}s) overlaps "
                    f"Shot {prev_sh['index']} (ends {prev_sh['src_end']:.2f}s)!"
                )
    return shots


def _mux_timed_shots(entries, shots, audio, video, vlist):
    """Mux losslessly. Build the 30 fps timeline from frame numbers, not
    the rounded millisecond duration in each intermediate MP4 header."""
    if not entries or len(entries) != len(shots):
        raise ValueError("Thiếu tệp cảnh khi ghép video.")
    lines = ["ffconcat version 1.0"]
    frames = prev_us = 0
    for path, shot in zip(entries, shots):
        if type(shot["frames"]) is not int or shot["frames"] <= 0:
            raise ValueError("Thời lượng cảnh không hợp lệ.")
        frames += shot["frames"]
        end_us = (frames*1000000+15)//30
        escaped = str(Path(path).resolve()).replace("'", "'\\''")
        lines.extend([f"file '{escaped}'", f"duration {(end_us-prev_us)/1000000:.6f}"])
        prev_us = end_us
    vlist.write_text("\n".join(lines)+"\n", encoding="utf-8")
    # AAC packets and reordered video frames can end at different DTS.
    # -shortest would discard the last frames on long, multi-cut episodes.
    run([
        "ffmpeg", "-y", "-v", "error", "-f", "concat", "-safe", "0", "-i", str(vlist),
        "-i", str(audio), "-map", "0:v:0", "-map", "1:a:0",
        "-c", "copy", "-sn", "-movie_timescale", "30000", "-video_track_timescale", "30000",
        "-movflags", "+faststart", str(video),
    ], timeout=300)


def cmd_render(args: argparse.Namespace) -> None:
    import concurrent.futures

    workdir = Path(args.workdir).resolve()
    sb = json.loads(Path(args.storyboard).resolve().read_text(encoding="utf-8"))
    out_mp4 = Path(args.out).resolve()
    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    clips_dir = workdir / "render_clips"
    clips_dir.mkdir(parents=True, exist_ok=True)

    shots = _build_shot_plan(sb)
    sub_events = _build_sub_events(sb["beats"]) if args.sub_bar else []
    bundled_vi = Path(__file__).resolve().parent / "fonts" / "BeVietnamPro-ExtraBold.ttf"
    if bundled_vi.is_file():
        font_bold = str(bundled_vi)
    elif Path("/usr/share/fonts/truetype/roboto/unhinted/RobotoTTF/Roboto-Bold.ttf").is_file():
        font_bold = "/usr/share/fonts/truetype/roboto/unhinted/RobotoTTF/Roboto-Bold.ttf"
    else:
        font_bold = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
    res_choice = str(getattr(args, "res", VIDEO_RES_LABEL) or VIDEO_RES_LABEL).strip().lower()
    out_w, out_h = (VIDEO_WIDTH, VIDEO_HEIGHT)
    scale_ratio = out_h / 1080.0
    intro_title = str(getattr(args, "intro_title", "") or "").strip()
    intro_title_file = clips_dir / "intro_title.txt"
    if intro_title:
        intro_title_file.write_text(intro_title[:42].strip(), encoding="utf-8")

    def _esc_dt(s: str) -> str:
        return s.replace("\\", "\\\\").replace("'", "\\'").replace(":", "\\:").replace("%", "\\%")

    def render_one(sh: dict) -> Path:
        i = sh["index"]
        clip_out = clips_dir / f"shot_{i:04d}.mp4"
        zoom = float(sh["zoom"])
        speed = float(sh["speed"])
        px0 = float(sh.get("pan_x", 0.46))
        px1 = float(sh.get("pan_x1", px0))
        py0 = float(sh.get("pan_y", 0.48))
        py1 = float(sh.get("pan_y1", py0))
        rdur = max(0.3, float(sh["render_dur"]))
        dx_rate = (px1 - px0) / rdur
        dy_rate = (py1 - py0) / rdur
        use_hflip = args.hflip if sh["hflip"] is None else bool(sh["hflip"])

        req_src_dur = sh["render_dur"] * speed
        if not sh.get("phrase_id") and sh["clip_span"] < req_src_dur and sh["clip_span"] > 0.6:
            speed = max(0.76, sh["clip_span"] / sh["render_dur"])

        sw = max(out_w, int(round(out_w * zoom / 2.0)) * 2)
        sh_px = max(out_h, int(round(out_h * zoom / 2.0)) * 2)
        x_expr = f"(iw-ow)*({px0:.3f}+{dx_rate:+.4f}*t)"
        y_expr = f"(ih-oh)*({py0:.3f}+{dy_rate:+.4f}*t)"
        vf_parts = [
            f"setpts=PTS/{speed:.4f}",
            f"scale={sw}:{sh_px}:force_original_aspect_ratio=increase:flags=lanczos+accurate_rnd+full_chroma_int",
            f"crop={out_w}:{out_h}:'{x_expr}':'{y_expr}'",
            "setsar=1",
            "unsharp=5:5:0.48:5:5:0.0",
            "eq=contrast=1.06:saturation=1.13:gamma=1.01:brightness=0.01",
            f"fps={VIDEO_FPS}",
        ]
        if sh.get("phrase_id"):
            vf_parts = [
                f"trim=duration={sh['src_end']-sh['start']:.6f}",
                f"setpts=(PTS-STARTPTS)/{speed:.8f}",
                f"scale={out_w}:{out_h}:force_original_aspect_ratio=decrease:force_divisible_by=2:flags=lanczos+accurate_rnd+full_chroma_int",
                f"pad={out_w}:{out_h}:(ow-iw)/2:(oh-ih)/2", "setsar=1", f"fps={VIDEO_FPS}",
                "tpad=stop_mode=clone:stop_duration=0.12",
            ]
        if use_hflip:
            vf_parts.insert(1, "hflip")

        t0, t1 = sh["timeline_start"], sh["timeline_end"]
        if args.sub_bar:
            bar_h = int(round(76 * scale_ratio))
            vf_parts.append(f"drawbox=x=0:y={out_h - bar_h}:w={out_w}:h={bar_h}:color=black@1.0:t=fill")
            shot_ev = []
            for s, e, txt in sub_events:
                if e > t0 and s < t1:
                    ls = max(0.0, s - t0)
                    le = min(sh["render_dur"], e - t0)
                    if le > ls + 0.02:
                        shot_ev.append((ls, le, txt))
            if shot_ev:
                shot_ass = clips_dir / f"shot_{i:04d}.ass"
                lines = [ASS_HEADER] + [
                    f"Dialogue: 0,{_fmt_ass_time(ls)},{_fmt_ass_time(le)},Narrator,,0,0,0,,{txt}\n"
                    for ls, le, txt in shot_ev
                ]
                shot_ass.write_text("".join(lines), encoding="utf-8")
                escaped = str(shot_ass).replace("\\", "\\\\").replace(":", "\\:")
                vf_parts.append(f"ass='{escaped}'")

        if args.watermark:
            wm = _esc_dt(args.watermark)
            wm_fs = int(round(23 * scale_ratio))
            wm_pad_x = int(round(28 * scale_ratio))
            wm_pad_y = int(round(22 * scale_ratio))
            vf_parts.append(
                f"drawtext=fontfile={font_bold}:"
                f"text='{wm}':x=w-tw-{wm_pad_x}:y={wm_pad_y}:fontsize={wm_fs}:"
                f"fontcolor=white@0.82:box=1:boxcolor=black@0.48:boxborderw={int(round(9*scale_ratio))}"
            )

        if intro_title and t0 < 8.0 and t1 > 0.3:
            es = max(0.0, 0.35 - t0)
            ee = min(sh["render_dur"], 7.8 - t0)
            if ee > es + 0.05:
                en = f"between(t,{es:.2f},{ee:.2f})"
                short_name = intro_title[:42].strip()
                kicker = _esc_dt("GIỚI THIỆU ANIME")
                title_path = _esc_dt(str(intro_title_file))
                bx = int(round(32 * scale_ratio))
                by = int(round(28 * scale_ratio))
                bw = int(round((max(260, min(680, len(short_name) * 16 + 48))) * scale_ratio))
                bh = int(round(82 * scale_ratio))
                vf_parts.append(f"drawbox=x={bx}:y={by}:w={bw}:h={bh}:color=0x0b0e14@0.76:t=fill:enable='{en}'")
                vf_parts.append(f"drawbox=x={bx}:y={by}:w={int(round(6*scale_ratio))}:h={bh}:color=0xe5a93c@1.0:t=fill:enable='{en}'")
                vf_parts.append(
                    f"drawtext=fontfile={font_bold}:text='{kicker}':x={bx + int(round(18*scale_ratio))}:y={by + int(round(12*scale_ratio))}:"
                    f"fontsize={int(round(17*scale_ratio))}:fontcolor=0xe5a93c:enable='{en}'"
                )
                vf_parts.append(
                    f"drawtext=fontfile={font_bold}:textfile='{title_path}':expansion=none:x={bx + int(round(18*scale_ratio))}:y={by + int(round(38*scale_ratio))}:"
                    f"fontsize={int(round(26*scale_ratio))}:fontcolor=white:shadowcolor=black@0.6:shadowx=1:shadowy=1:enable='{en}'"
                )

        if args.ep_label and t0 < 4.5 and t1 > 0.2:
            ep_txt = _esc_dt(args.ep_label)
            es = max(0.0, 0.25 - t0)
            ee = min(sh["render_dur"], 4.25 - t0)
            if ee > es + 0.05:
                en = f"between(t,{es:.2f},{ee:.2f})"
                vf_parts.append(f"drawbox=x={int(28*scale_ratio)}:y={int(24*scale_ratio)}:w={int(148*scale_ratio)}:h={int(52*scale_ratio)}:color=black@0.68:t=fill:enable='{en}'")
                vf_parts.append(
                    f"drawtext=fontfile={font_bold}:text='{ep_txt}':x={int(48*scale_ratio)}:y={int(35*scale_ratio)}:fontsize={int(30*scale_ratio)}:"
                    f"fontcolor=white:shadowcolor=black@0.6:shadowx=2:shadowy=2:enable='{en}'"
                )

        vf_parts.append(f"format={VIDEO_PIX_FMT}")

        cmd = [
            "ffmpeg", "-y", "-v", "error",
            "-ss", f"{sh['start']:.3f}", "-i", str(sh["source"]),
            "-vf", ",".join(vf_parts),
            "-frames:v", str(sh["frames"]),
            "-an", "-sn",
            "-c:v", "libx264", "-preset", VIDEO_PRESET, "-tune", VIDEO_TUNE, "-crf", str(VIDEO_CRF),
            "-profile:v", VIDEO_PROFILE, "-level", VIDEO_LEVEL,
            "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709", "-color_range", "tv",
            "-r", str(VIDEO_FPS), "-g", str(VIDEO_FPS * 2), "-bf", "2",
            "-video_track_timescale", str(VIDEO_TIMESCALE), "-movie_timescale", str(VIDEO_TIMESCALE),
            "-threads", "1",
            str(clip_out),
        ]
        run(cmd, timeout=240)
        return clip_out

    with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, args.workers)) as ex:
        # Count finished encodes in completion order, concatenate in timeline order.
        pending = {ex.submit(render_one, sh): i for i, sh in enumerate(shots)}
        concat_entries = [None] * len(shots)
        for done, future in enumerate(concurrent.futures.as_completed(pending), 1):
            concat_entries[pending[future]] = future.result()
            print(f"[SHOT_OK] {done}/{len(shots)}", file=sys.stderr, flush=True)

    vlist = clips_dir / "vlist.txt"

    # Audio mixing (voice_master + optional subtle copyright-free BGM at -24dB below voice, YouTube -14 LUFS)
    voice_master = workdir / "voice_master.wav"
    audio_final = workdir / "audio_final.m4a"
    if args.bgm and Path(args.bgm).is_file():
        run([
            "ffmpeg", "-y", "-v", "error",
            "-i", str(voice_master),
            "-stream_loop", "-1", "-i", str(Path(args.bgm).resolve()),
            "-filter_complex",
            "[1:a]volume=-24dB,highpass=f=60,lowpass=f=12000[bgm];[0:a][bgm]amix=inputs=2:duration=first:dropout_transition=2,loudnorm=I=-14:LRA=2.5:TP=-1.5[aout]",
            "-map", "[aout]", "-c:a", AUDIO_CODEC, "-b:a", AUDIO_BITRATE, "-ar", str(AUDIO_SAMPLE_RATE), "-ac", str(AUDIO_CHANNELS), str(audio_final),
        ], timeout=300)
    else:
        run(["ffmpeg", "-y", "-v", "error", "-i", str(voice_master), "-c:a", AUDIO_CODEC, "-b:a", AUDIO_BITRATE, "-ar", str(AUDIO_SAMPLE_RATE), "-ac", str(AUDIO_CHANNELS), str(audio_final)], timeout=180)

    _mux_timed_shots(concat_entries, shots, audio_final, out_mp4, vlist)

    print(json.dumps({
        "status": "rendered",
        "output": str(out_mp4),
        "resolution": f"{out_w}x{out_h}",
        "res_label": res_choice if res_choice == VIDEO_RES_LABEL else VIDEO_RES_LABEL,
        "subtitles_burned": bool(args.sub_bar),
        "shots": len(shots),
        "duration_sec": round(probe_duration(out_mp4), 2),
        "size_mb": round(out_mp4.stat().st_size / 1e6, 2),
    }, indent=2, ensure_ascii=False))


def cmd_qa(args: argparse.Namespace) -> None:
    vid = Path(args.video).resolve()
    dur = probe_duration(vid)
    r_sc = subprocess.run([
        "ffmpeg", "-v", "info", "-i", str(vid),
        "-vf", "fps=4,scale=320:-2,select='gt(scene,0.22)',showinfo",
        "-an", "-f", "null", "-",
    ], capture_output=True, text=True, timeout=300)
    times = sorted(set(float(m.group(1)) for m in re.finditer(r"pts_time:([0-9.]+)", r_sc.stderr) if 0 < float(m.group(1)) < dur))
    pts = [0.0] + times + [dur]
    shots = [round(pts[i + 1] - pts[i], 2) for i in range(len(pts) - 1) if pts[i + 1] - pts[i] >= 0.25]

    r_eb = subprocess.run([
        "ffmpeg", "-v", "info", "-i", str(vid), "-vn", "-af", "ebur128=peak=true", "-f", "null", "-",
    ], capture_output=True, text=True, timeout=180)
    summary = r_eb.stderr.split("Summary:")[-1]
    lufs = re.search(r"I:\s*(-?[0-9.]+)\s*LUFS", summary)
    lra = re.search(r"LRA:\s*([0-9.]+)\s*LU", summary)

    report = {
        "video": str(vid),
        "duration_sec": round(dur, 2),
        "cuts_per_min": round(len(times) / max(dur / 60.0, 0.01), 1),
        "median_shot_sec": round(statistics.median(shots), 2) if shots else None,
        "max_shot_sec": round(max(shots), 2) if shots else None,
        "pct_le_5s": round(100.0 * sum(1 for s in shots if s <= 5.0) / len(shots), 1) if shots else 0,
        "lufs": float(lufs.group(1)) if lufs else None,
        "lra_lu": float(lra.group(1)) if lra else None,
        "pass_shot_cap": (max(shots) <= 5.5) if shots else False,
    }
    print(json.dumps(report, indent=2, ensure_ascii=False))


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Anime Recap Studio Pipeline")
    sub = p.add_subparsers(dest="cmd", required=True)

    p_in = sub.add_parser("ingest", help="Extract subtitles, scene cuts, and contact sheets from raw anime")
    p_in.add_argument("--input", required=True)
    p_in.add_argument("--outdir", required=True)
    p_in.add_argument("--scene-thresh", type=float, default=0.28)
    p_in.add_argument("--grid-step", type=int, default=15)
    p_in.set_defaults(func=cmd_ingest)

    p_tts = sub.add_parser("tts", help="Generate tightly paced Vietnamese TTS narration and ASS subtitles")
    p_tts.add_argument("--storyboard", required=True)
    p_tts.add_argument("--outdir", required=True)
    p_tts.add_argument("--voice", default=None)
    p_tts.add_argument("--tempo", type=float, default=None, help="FFmpeg atempo factor (default 1.24 -> ~275 WPM)")
    p_tts.add_argument("--resume", action="store_true", help="Reuse existing synthesized beat wav files if present")
    p_tts.set_defaults(func=cmd_tts)

    p_r = sub.add_parser("render", help="Render crisp Full HD 1080p 30fps H.264 recap video (no subtitles by default)")
    p_r.add_argument("--storyboard", required=True)
    p_r.add_argument("--workdir", required=True)
    p_r.add_argument("--out", required=True)
    p_r.add_argument("--res", choices=["1080p"], default=VIDEO_RES_LABEL, help="Output resolution (canonical Full HD 1920x1080)")
    p_r.add_argument("--hflip", action="store_true", help="Horizontally flip footage (XiaoLin/Ranker/MeoGay style)")
    p_r.add_argument("--sub-bar", action="store_true", help="Optional narrator subtitle bar (disabled by default for clean full-screen anime)")
    p_r.add_argument("--watermark", default="akame review", help="Subtle top-right watermark text (empty to disable)")
    p_r.add_argument("--intro-title", default="", help="Clean top-left anime title card during opening intro (0.4s-7.8s)")
    p_r.add_argument("--ep-label", default="", help="Optional episode badge text at top-left for first 4s (e.g. 'TẬP 1')")
    p_r.add_argument("--workers", type=int, default=4, help="Parallel ffmpeg shot encoders")
    p_r.add_argument("--bgm", default=None, help="Optional royalty-free BGM audio path")
    p_r.set_defaults(func=cmd_render)

    p_qa = sub.add_parser("qa", help="Run automated QA check on rendered recap video")
    p_qa.add_argument("--video", required=True)
    p_qa.set_defaults(func=cmd_qa)

    return p


if __name__ == "__main__":
    args = build_parser().parse_args()
    args.func(args)
