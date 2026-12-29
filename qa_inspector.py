#!/usr/bin/env python3
"""
Akame Studio — Independent Voice/Audio ASR & Visual QA Inspector (P2).

Code-first, 0-VND verification gate covering:
  1. Audio & ASR QA: silence gaps, clipping/distortion, loudness/LRA, tail-sentence cutoff,
     and optional local faster-whisper transcript vs intended script (proper nouns & recall).
  2. Visual QA: Full HD 1080p (1920x1080) + full-file decode check, zero subtitle streams, black-frame detection (`blackdetect`),
     bottom-strip hardsub detection heuristic, and per-phrase frame alignment report verification.
"""
from __future__ import annotations

import argparse
import json
import re
import shutil
import subprocess
from pathlib import Path
from typing import Any

from PIL import Image, ImageFilter, ImageStat

from video_profile import FrameExtractError, extract_video_frame, probe_media_bounds

try:
    import numpy as _np
except Exception:
    _np = None

_WHISPER_MODEL_CACHE: dict[tuple[Any, str], Any] = {}


def _run_cmd(cmd: list[str], timeout: int = 180) -> subprocess.CompletedProcess:
    return subprocess.run(cmd, capture_output=True, text=True, check=False, timeout=timeout)


def _extract_proper_nouns(text: str) -> list[str]:
    """Extract likely character/place proper nouns (capitalized tokens not at sentence start)."""
    nouns: set[str] = set()
    for sent in re.split(r"[.!?…\n]+", str(text or "")):
        words = [w.strip(".,;:!?\"'()[]{}-—") for w in sent.strip().split()]
        for w in words[1:]:
            if len(w) >= 3 and w[0].isupper() and any(ch.islower() for ch in w[1:]):
                nouns.add(w)
    return sorted(nouns)


def _tokenize_vi(text: str) -> list[str]:
    return re.findall(r"[0-9A-Za-zÀ-ỹ]+", str(text or "").lower())


def _fold_vi_qa(text: str) -> str:
    import unicodedata as _ud
    s = _ud.normalize("NFD", str(text or "").casefold().replace("đ", "d"))
    return "".join(ch for ch in s if not _ud.combining(ch))


def _levenshtein_le1(a: str, b: str) -> bool:
    if a == b:
        return True
    la, lb = len(a), len(b)
    if abs(la - lb) > 1 or min(la, lb) < 3:
        return False
    if la == lb:
        return sum(1 for x, y in zip(a, b) if x != y) <= 1
    shorter, longer = (a, b) if la < lb else (b, a)
    i = j = diffs = 0
    while i < len(shorter) and j < len(longer):
        if shorter[i] == longer[j]:
            i += 1
            j += 1
        else:
            diffs += 1
            if diffs > 1:
                return False
            j += 1
    return True


_QA_CORRUPTED_META_RE = re.compile(
    r"(?:"
    r"\{\s*['\"][A-Za-z_][A-Za-z0-9_]*['\"]\s*:"
    r"|['\"](?:featured_adults|romance_pair|adult_pair|verified_adults|key_shot|visual_cue|punchline_of|is_intro|flashback|phrase_id|edit_role|spoken_text|clips)['\"]\s*:"
    r"|\b(?:featured_adults|romance_pair|adult_pair|verified_adults|punchline_of|scene_edit_version)\b"
    r"|^\s*[\{\[].*[\}\]]\.?\s*$"
    r")",
    re.IGNORECASE,
)


def _is_corrupted_narration_text(raw: Any) -> bool:
    if not isinstance(raw, str):
        return True
    s = raw.strip()
    if not s:
        return False
    if _QA_CORRUPTED_META_RE.search(s):
        return True
    if ("{" in s and "}" in s) or (re.search(r"\['[^']+'(?:,\s*'[^']+')*\]", s)):
        return True
    return False


def _asr_phrase_match_score(
    display_text: str,
    spoken_text: str,
    win_tokens_raw: set[str],
    win_tokens_folded: set[str],
    proper_name_folded: set[str],
) -> float:
    """Compare ASR window tokens against both display and spoken forms, with phonetic tolerance ONLY on proper names."""
    def _score_variant(ref_txt: str, extra_fuzzy: set[str]) -> float:
        toks = _tokenize_vi(ref_txt)
        if not toks:
            return 0.0
        hits = 0.0
        for tok in toks:
            ft = _fold_vi_qa(tok)
            if tok in win_tokens_raw or ft in win_tokens_folded:
                hits += 1.0
            elif ft in extra_fuzzy:
                # Controlled ASR tolerance for foreign proper-noun syllables (e.g. Ageha / Sakurako)
                if any(_levenshtein_le1(ft, wt) for wt in win_tokens_folded):
                    hits += 0.85
        return round(hits / max(1, len(toks)), 3)

    s_disp = _score_variant(display_text, proper_name_folded)
    if spoken_text and spoken_text.strip().casefold() != display_text.strip().casefold():
        disp_folded = {_fold_vi_qa(t) for t in _tokenize_vi(display_text)}
        spoken_only = {_fold_vi_qa(t) for t in _tokenize_vi(spoken_text)} - disp_folded
        s_spkn = _score_variant(spoken_text, proper_name_folded | spoken_only)
        return max(s_disp, s_spkn)
    return s_disp


def audit_audio_and_asr(
    video_mp4: Path,
    timed_sb: dict[str, Any] | None = None,
    *,
    run_asr: bool = False,
    whisper_model: str = "tiny",
) -> dict[str, Any]:
    """Independent audio integrity + optional ASR verification against intended narration."""
    video_mp4 = Path(video_mp4)
    if not video_mp4.is_file():
        return {"passed": False, "error": f"Không tìm thấy tệp video: {video_mp4}"}

    issues: list[dict[str, Any]] = []
    metrics: dict[str, Any] = {}

    # 1. Probe audio stream & duration
    pr = _run_cmd([
        "ffprobe", "-v", "quiet", "-print_format", "json",
        "-show_format", "-show_streams", str(video_mp4),
    ], timeout=30)
    meta = json.loads(pr.stdout or "{}") if pr.returncode == 0 else {}
    streams = meta.get("streams") or []
    a_streams = [s for s in streams if s.get("codec_type") == "audio"]
    vid_dur = float((meta.get("format") or {}).get("duration") or 0.0)
    metrics["audio_streams"] = len(a_streams)
    metrics["duration_sec"] = round(vid_dur, 2)
    if len(a_streams) != 1:
        issues.append({"type": "audio_stream_count", "severity": "error", "detail": f"Có {len(a_streams)} luồng âm thanh (yêu cầu đúng 1)."})

    # 2. Silencedetect + Volumedetect (clipping / dead air)
    r_vol = _run_cmd([
        "ffmpeg", "-nostdin", "-v", "info", "-i", str(video_mp4),
        "-vn", "-af", "silencedetect=noise=-34dB:d=1.6,volumedetect",
        "-f", "null", "-",
    ], timeout=120)
    stderr = r_vol.stderr or ""
    silences = []
    for end_s, dur_s in re.findall(r"silence_end:\s*([0-9.]+)\s*\|\s*silence_duration:\s*([0-9.]+)", stderr):
        e_f, d_f = float(end_s), float(dur_s)
        s_f = max(0.0, round(e_f - d_f, 2))
        if d_f >= 1.6 and s_f > 0.4 and e_f < max(0.0, vid_dur - 0.5):
            silences.append({"start": s_f, "end": round(e_f, 2), "duration": round(d_f, 2)})
            issues.append({
                "type": "long_silence",
                "severity": "warning",
                "timestamp": s_f,
                "detail": f"Khoảng lặng {d_f:.1f}s tại {s_f:.1f}s–{e_f:.1f}s",
            })
    m_mean = re.search(r"mean_volume:\s*([-\d.]+)\s*dB", stderr)
    m_max = re.search(r"max_volume:\s*([-\d.]+)\s*dB", stderr)
    mean_db = float(m_mean.group(1)) if m_mean else None
    max_db = float(m_max.group(1)) if m_max else None
    metrics["silence_count"] = len(silences)
    metrics["silences"] = silences[:20]
    metrics["mean_volume_db"] = mean_db
    metrics["max_volume_db"] = max_db
    if max_db is not None and max_db >= -0.1:
        issues.append({"type": "clipping_risk", "severity": "warning", "detail": f"Âm đỉnh {max_db:.1f} dB có nguy cơ méo/rè tiếng."})
    if mean_db is not None and mean_db < -28.0:
        issues.append({"type": "too_quiet", "severity": "warning", "detail": f"Âm lượng trung bình quá nhỏ ({mean_db:.1f} dB)."})

    # 3. Tail-sentence cutoff & metadata-leak corruption check against timed storyboard
    beats = (timed_sb or {}).get("beats") or []
    corrupted_beats: list[dict[str, Any]] = []
    for idx_c, b in enumerate(beats, 1):
        if not isinstance(b, dict):
            continue
        raw_t = b.get("text")
        if _is_corrupted_narration_text(raw_t):
            pid = str(b.get("phrase_id") or idx_c)
            bs_c = round(float(b.get("audio_start") or 0.0), 2)
            corrupted_beats.append({"beat_index": idx_c - 1, "phrase_id": pid, "audio_start": bs_c, "text": str(raw_t)[:120]})
            issues.append({
                "type": "corrupted_narration_text",
                "severity": "error",
                "timestamp": bs_c,
                "beat_index": idx_c - 1,
                "detail": f"Cụm {pid} tại {bs_c}s chứa dữ liệu cấu trúc/metadata hỏng thay vì lời kể ({str(raw_t)[:80]}).",
            })
    metrics["corrupted_beats"] = corrupted_beats

    intended_text = " ".join(str(b.get("text") or "").strip() for b in beats if isinstance(b, dict) and isinstance(b.get("text"), str)).strip()
    if beats and vid_dur > 0:
        last_end = float(beats[-1].get("audio_end") or 0.0)
        tail_delta = round(vid_dur - last_end, 3)
        metrics["tail_delta_sec"] = tail_delta
        if last_end > 0 and tail_delta < -0.15:
            issues.append({
                "type": "tail_cutoff",
                "severity": "error",
                "timestamp": round(vid_dur, 2),
                "detail": f"Video kết thúc sớm hơn câu cuối {-tail_delta:.2f}s (nguy cơ mất chữ cuối).",
            })

    # 4. Real local ASR comparison when enabled/available (0 VND faster-whisper)
    asr_report: dict[str, Any] = {"ran": False, "status": "not_run", "reason": "Chưa bật so lời ASR", "defective_beats": []}
    if run_asr and intended_text:
        try:
            np = _np
            if np is None:
                import numpy as np
            from faster_whisper import WhisperModel
            try:
                from pronunciation import prepare_spoken_text as _prep_spoken
            except Exception:
                _prep_spoken = None

            # Decode via ffmpeg -> 16kHz mono float32 numpy array to bypass PyAV >=14 `metadata_errors` TypeError!
            dec_r = subprocess.run(
                ["ffmpeg", "-nostdin", "-v", "error", "-i", str(video_mp4), "-vn", "-ac", "1", "-ar", "16000", "-f", "f32le", "-"],
                capture_output=True, check=False, timeout=120,
            )
            if dec_r.returncode != 0 or not dec_r.stdout:
                raise RuntimeError(f"ffmpeg decode 16kHz thất bại (rc={dec_r.returncode})")
            audio_np = np.frombuffer(dec_r.stdout, dtype=np.float32)

            cache_key = (WhisperModel, whisper_model)
            model = _WHISPER_MODEL_CACHE.get(cache_key)
            if model is None:
                model = WhisperModel(whisper_model, device="cpu", compute_type="int8")
                _WHISPER_MODEL_CACHE[cache_key] = model
            try:
                segs_raw, _ = model.transcribe(audio_np, language="vi", vad_filter=True)
                segs = list(segs_raw)
            except Exception:
                segs_raw, _ = model.transcribe(audio_np, language="vi", vad_filter=False)
                segs = list(segs_raw)
            hyp_text = " ".join(s.text.strip() for s in segs if s.text.strip())
            hyp_toks = set(_tokenize_vi(hyp_text))
            hyp_folded = {_fold_vi_qa(t) for t in hyp_toks}

            series_lex = (timed_sb or {}).get("pronunciation_lexicon") if isinstance(timed_sb, dict) else None
            proper_nouns = _extract_proper_nouns(intended_text)
            proper_folded = {_fold_vi_qa(n) for n in proper_nouns}
            if isinstance(series_lex, dict):
                for nk, nv in (series_lex.get("names") or {}).items():
                    for t_n in _tokenize_vi(str(nk)) + _tokenize_vi(str(nv)):
                        proper_folded.add(_fold_vi_qa(t_n))

            spoken_all = " ".join(
                (str(b.get("spoken_text") or "").strip() or (_prep_spoken(str(b.get("text") or ""), series_lex) if _prep_spoken else str(b.get("text") or "")))
                for b in beats if isinstance(b, dict)
            ).strip()
            overlap = _asr_phrase_match_score(intended_text, spoken_all, hyp_toks, hyp_folded, proper_folded)

            # Check proper nouns against BOTH raw spelling and phonetic spoken form
            missed_nouns: list[str] = []
            for n in proper_nouns:
                n_spkn = _prep_spoken(n, series_lex) if _prep_spoken else n
                n_toks = [_fold_vi_qa(t) for t in _tokenize_vi(n_spkn)] or [_fold_vi_qa(n)]
                found_raw = _fold_vi_qa(n) in hyp_folded
                found_spkn = sum(1 for nt in n_toks if nt in hyp_folded or any(_levenshtein_le1(nt, wt) for wt in hyp_folded)) >= max(1, (len(n_toks) + 1) // 2)
                if not (found_raw or found_spkn):
                    missed_nouns.append(n)

            last_b = beats[-1] if beats and isinstance(beats[-1], dict) else {}
            last_sent = str(last_b.get("text") or "")
            last_spkn = str(last_b.get("spoken_text") or "") or (_prep_spoken(last_sent, series_lex) if _prep_spoken else last_sent)
            tail_recall = _asr_phrase_match_score(last_sent, last_spkn, hyp_toks, hyp_folded, proper_folded) if _tokenize_vi(last_sent) else None

            # Pinpoint individual beats whose spoken words dropped or mismatched
            defective_beats: list[dict[str, Any]] = []
            zero_match_beats: list[dict[str, Any]] = []
            for idx, b in enumerate(beats, 1):
                if not isinstance(b, dict):
                    continue
                bt = str(b.get("text") or "").strip()
                bt_spkn = str(b.get("spoken_text") or "").strip() or (_prep_spoken(bt, series_lex) if _prep_spoken else bt)
                bt_toks = _tokenize_vi(bt)
                if len(bt_toks) < 4:
                    continue
                bs = float(b.get("audio_start") or 0.0)
                be = float(b.get("audio_end") or 0.0)
                if be > bs:
                    win_txt = " ".join(
                        s.text.strip() for s in segs
                        if float(getattr(s, "end", 0.0)) >= bs - 0.6 and float(getattr(s, "start", 0.0)) <= be + 0.6
                    )
                    win_toks = set(_tokenize_vi(win_txt))
                    win_folded = {_fold_vi_qa(t) for t in win_toks}
                else:
                    win_toks = hyp_toks
                    win_folded = hyp_folded
                b_ov = _asr_phrase_match_score(bt, bt_spkn, win_toks, win_folded, proper_folded)
                if b_ov < 0.28:
                    entry = {
                        "beat_index": idx - 1,
                        "phrase_id": str(b.get("phrase_id") or idx),
                        "overlap": b_ov,
                        "audio_start": round(bs, 2),
                        "audio_end": round(be, 2),
                        "expected_text": bt[:160],
                        "spoken_text": bt_spkn[:180],
                    }
                    defective_beats.append(entry)
                    if b_ov <= 0.05:
                        zero_match_beats.append(entry)

            asr_has_issues = (overlap < 0.45) or (tail_recall is not None and tail_recall < 0.35) or bool(defective_beats)
            asr_report = {
                "ran": True,
                "status": "failed" if zero_match_beats else ("issues" if asr_has_issues else "passed"),
                "word_overlap": overlap,
                "tail_recall": tail_recall,
                "proper_nouns_total": len(proper_nouns),
                "proper_nouns_missed": missed_nouns[:15],
                "defective_beats": defective_beats[:12],
                "zero_match_beats": zero_match_beats[:8],
                "transcript_preview": hyp_text[:300],
            }
            if overlap < 0.45:
                issues.append({"type": "asr_low_overlap", "severity": "warning", "detail": f"Độ khớp ASR với kịch bản thấp ({overlap:.0%})."})
            if tail_recall is not None and tail_recall < 0.35:
                issues.append({"type": "asr_tail_missing", "severity": "warning", "detail": f"Câu cuối chỉ khớp ASR {tail_recall:.0%} — kiểm tra ngắt lời cuối."})
            for zb in zero_match_beats[:5]:
                issues.append({
                    "type": "asr_beat_zero_match",
                    "severity": "error",
                    "timestamp": zb["audio_start"],
                    "beat_index": zb["beat_index"],
                    "detail": f"Câu/đoạn {zb['phrase_id']} tại {zb['audio_start']}s khớp ASR {zb['overlap']:.0%} (mất tiếng hoặc đọc sai hoàn toàn).",
                })
            zero_ids = {z["phrase_id"] for z in zero_match_beats}
            for db in defective_beats[:5]:
                if db["phrase_id"] in zero_ids:
                    continue
                issues.append({
                    "type": "asr_beat_mismatch",
                    "severity": "warning",
                    "timestamp": db["audio_start"],
                    "beat_index": db["beat_index"],
                    "detail": f"Câu/đoạn {db['phrase_id']} tại {db['audio_start']}s chỉ khớp ASR {db['overlap']:.0%}.",
                })
        except Exception as exc:
            print(f"[ASR_WARN] Chưa chạy được ASR cục bộ: {str(exc)[:160]}", flush=True)
            asr_report = {
                "ran": False,
                "status": "not_run",
                "reason": f"Chưa chạy được ASR ({str(exc)[:120]})",
                "defective_beats": [],
            }
    elif run_asr and not intended_text:
        asr_report = {"ran": False, "status": "not_run", "reason": "Thiếu kịch bản lời kể để so ASR", "defective_beats": []}

    metrics["asr"] = asr_report
    hard_errors = [i for i in issues if i.get("severity") == "error"]
    return {
        "passed": len(hard_errors) == 0,
        "asr_status": asr_report["status"],
        "asr_ran": bool(asr_report["ran"]),
        "defective_beats": asr_report.get("defective_beats") or [],
        "metrics": metrics,
        "issues": issues,
    }


def _bottom_strip_edge_score(img: Image.Image) -> float:
    """Estimate high-contrast horizontal/text edge density in the bottom 16% subtitle zone."""
    w, h = img.size
    strip = img.crop((int(w * 0.12), int(h * 0.80), int(w * 0.88), int(h * 0.96))).convert("L")
    edges = strip.filter(ImageFilter.FIND_EDGES)
    mean_edge = ImageStat.Stat(edges).mean[0]
    # Also check high-brightness pixel ratio typical of white hardsubs
    bright = sum(1 for px in strip.tobytes() if px >= 235) / max(1, strip.width * strip.height)
    return round(mean_edge * (1.0 + 4.0 * bright), 2)


def audit_visual_frames(
    video_mp4: Path,
    frame_alignment_json: Path | None = None,
    *,
    expect_width: int = 1920,
    expect_height: int = 1080,
) -> dict[str, Any]:
    """Independent visual QA: Full HD 1080p resolution, 0 subtitle streams, full decode, black frames, hardsub zone, frame alignment."""
    from video_profile import VIDEO_HEIGHT, VIDEO_WIDTH, verify_full_decode

    if expect_width is None:
        expect_width = VIDEO_WIDTH
    if expect_height is None:
        expect_height = VIDEO_HEIGHT

    video_mp4 = Path(video_mp4)
    if not video_mp4.is_file():
        return {"passed": False, "error": f"Không tìm thấy tệp video: {video_mp4}"}

    issues: list[dict[str, Any]] = []
    metrics: dict[str, Any] = {}

    pr = _run_cmd([
        "ffprobe", "-v", "quiet", "-print_format", "json",
        "-show_format", "-show_streams", str(video_mp4),
    ], timeout=30)
    meta = json.loads(pr.stdout or "{}") if pr.returncode == 0 else {}
    streams = meta.get("streams") or []
    v = next((s for s in streams if s.get("codec_type") == "video"), {})
    subs_cnt = sum(1 for s in streams if s.get("codec_type") == "subtitle")
    dur = float((meta.get("format") or {}).get("duration") or 0.0)
    w, h = int(v.get("width") or 0), int(v.get("height") or 0)
    metrics.update({"width": w, "height": h, "subtitle_streams": subs_cnt, "duration_sec": round(dur, 2)})

    if subs_cnt > 0:
        issues.append({"type": "subtitle_stream_present", "severity": "error", "detail": f"Phát hiện {subs_cnt} luồng phụ đề (yêu cầu 0)."})
    if expect_width and expect_height and (w != expect_width or h != expect_height):
        issues.append({"type": "resolution_mismatch", "severity": "error", "detail": f"Độ phân giải {w}x{h} khác mục tiêu {expect_width}x{expect_height}."})

    dec_chk = verify_full_decode(video_mp4, expect_1080p=False, min_duration_sec=0.5, timeout=180)
    metrics["full_decode_ok"] = bool(dec_chk.get("ok"))
    if not dec_chk.get("ok"):
        issues.append({"type": "decode_error", "severity": "error", "detail": str(dec_chk.get("reason") or "Lỗi giải mã toàn tệp MP4.")})

    # 1. Black frame detection (strict dead-black pix_th=0.05/pic_th=0.99 to avoid false positives on dark night/space anime)
    r_blk = _run_cmd([
        "ffmpeg", "-nostdin", "-v", "info", "-i", str(video_mp4),
        "-an", "-vf", "blackdetect=d=0.45:pix_th=0.05:pic_th=0.99",
        "-f", "null", "-",
    ], timeout=120)
    blacks = []
    for bs, be, bd in re.findall(r"black_start:([0-9.]+)\s+black_end:([0-9.]+)\s+black_duration:([0-9.]+)", r_blk.stderr or ""):
        bs_f, be_f, bd_f = float(bs), float(be), float(bd)
        is_interior = bs_f > 0.3 and be_f < max(0.0, dur - 0.3)
        if (bd_f >= 0.45 and is_interior) or bd_f >= 1.5:
            blacks.append({"start": round(bs_f, 2), "end": round(be_f, 2), "duration": round(bd_f, 2)})
            issues.append({
                "type": "black_frame",
                "severity": "error" if bd_f >= 1.5 else "warning",
                "timestamp": round(bs_f, 2),
                "end": round(be_f, 2),
                "duration": round(bd_f, 2),
                "detail": f"Khung hình đen {bd_f:.2f}s tại {bs_f:.2f}s–{be_f:.2f}s",
            })
    metrics["black_segments"] = blacks

    # 2. Sample 8 frames for bottom-strip hardsub heuristic
    hardsub_scores: list[dict[str, Any]] = []
    if dur >= 2.0 and shutil.which("ffmpeg"):
        bounds = probe_media_bounds(video_mp4)
        eff_dur = float(bounds.get("safe_end_sec") or 0.0) or dur
        stamps = [round(eff_dur * (i + 0.5) / 8, 2) for i in range(8)]
        import tempfile
        with tempfile.TemporaryDirectory(prefix="akame-vqa-") as td:
            for idx, ts in enumerate(stamps):
                fp = Path(td) / f"f_{idx}.jpg"
                try:
                    extract_video_frame(
                        video_mp4,
                        ts,
                        fp,
                        vf="scale=640:360",
                        quality=3,
                        per_attempt_timeout=10.0,
                        total_timeout=22.0,
                        threads=1,
                        pre_roll_sec=6.0,
                        allow_earlier=True,
                        min_ts=max(0.0, ts - 1.5),
                        bounds=bounds,
                    )
                    with Image.open(fp) as im:
                        sc = _bottom_strip_edge_score(im)
                        hardsub_scores.append({"ts": ts, "score": sc})
                except FrameExtractError:
                    continue
    high_sub_frames = [x for x in hardsub_scores if x["score"] >= 58.0]
    metrics["hardsub_probe"] = hardsub_scores
    if len(high_sub_frames) >= 4:
        issues.append({
            "type": "possible_hardsub",
            "severity": "warning",
            "timestamps": [x["ts"] for x in high_sub_frames],
            "detail": f"Nghi ngờ chữ/phụ đề cứng ở vùng đáy ({len(high_sub_frames)}/8 khung vượt ngưỡng).",
        })

    # 3. Frame alignment report audit
    if frame_alignment_json and Path(frame_alignment_json).is_file():
        try:
            fa = json.loads(Path(frame_alignment_json).read_text(encoding="utf-8"))
            metrics["frame_alignment"] = {
                "checked": fa.get("checked"),
                "total_phrases": fa.get("total_phrases"),
                "passed": fa.get("passed", True),
                "mismatches": fa.get("mismatches") or [],
            }
            if not fa.get("passed", True):
                for mm in (fa.get("mismatches") or [])[:5]:
                    issues.append({
                        "type": "frame_mismatch",
                        "severity": "error",
                        "timestamp": mm.get("output_sec"),
                        "detail": f"Lệch hình câu {mm.get('phrase_id')} tại {mm.get('output_sec')}s (nguồn {mm.get('source_sec')}s).",
                    })
        except Exception as exc:
            issues.append({"type": "alignment_unreadable", "severity": "warning", "detail": str(exc)[:120]})

    hard_errors = [i for i in issues if i.get("severity") == "error"]
    return {
        "passed": len(hard_errors) == 0,
        "metrics": metrics,
        "issues": issues,
    }


def is_asr_available() -> bool:
    import importlib.util
    import os
    if os.environ.get("AKAME_SKIP_ASR", "").strip().lower() in ("1", "true", "yes"):
        return False
    return importlib.util.find_spec("faster_whisper") is not None


def run_full_qa(
    video_mp4: Path,
    timed_sb: dict[str, Any] | None = None,
    frame_alignment_json: Path | None = None,
    *,
    run_asr: bool | str = "auto",
    narration_qa: dict[str, Any] | None = None,
    vision_qa: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Run independent audio + visual QA and combine truthfully with narration & vision QA.

    Never claims passed=True when any checked stage failed or narration failed; distinguishes
    `passed`, `failed`, `skipped`, and `not_run` per dimension.
    """
    eff_asr = is_asr_available() if run_asr == "auto" else bool(run_asr)
    audio_qa = audit_audio_and_asr(video_mp4, timed_sb, run_asr=eff_asr)
    visual_qa = audit_visual_frames(video_mp4, frame_alignment_json)
    asr_st = str(audio_qa.get("asr_status") or "not_run")
    audio_state = "failed" if not audio_qa.get("passed") else ("issues" if asr_st == "issues" else ("passed" if audio_qa.get("asr_ran") else "passed_no_asr"))
    visual_state = "passed" if visual_qa.get("passed") else "failed"

    if narration_qa is None:
        narration_state = "not_run"
        narration_ok = True
    else:
        narration_ok = bool(narration_qa.get("passed"))
        narration_state = "passed" if narration_ok else "failed"

    if vision_qa is None:
        vision_state = "not_run"
        vision_failed = False
    else:
        v_raw_status = str(vision_qa.get("status") or "").strip().lower()
        if v_raw_status in ("skipped_no_ai", "skipped", "not_run"):
            vision_state = "skipped"
            vision_failed = False
        elif v_raw_status == "error":
            vision_state = "error"
            vision_failed = False  # AI outage/error is reported honestly as error/unverified, not fake pass
        elif vision_qa.get("passed") is True:
            vision_state = "passed"
            vision_failed = False
        else:
            vision_state = "failed"
            vision_failed = True

    core_passed = bool(audio_qa.get("passed") and visual_qa.get("passed") and narration_ok and not vision_failed)
    all_verified = bool(
        core_passed
        and audio_qa.get("asr_ran")
        and narration_state == "passed"
        and vision_state == "passed"
    )
    overall_status = (
        "failed" if not core_passed
        else ("passed" if all_verified else "passed_partial")
    )
    return {
        "passed": core_passed,
        "all_verified": all_verified,
        "overall_status": overall_status,
        "audio_state": audio_state,
        "visual_state": visual_state,
        "narration_state": narration_state,
        "vision_state": vision_state,
        "asr_ran": bool(audio_qa.get("asr_ran")),
        "asr_status": asr_st,
        "defective_beats": audio_qa.get("defective_beats") or [],
        "audio": audio_qa,
        "visual": visual_qa,
        "narration": narration_qa,
        "vision": vision_qa,
    }


def collect_qa_failure_reasons(qa_full: dict[str, Any] | None) -> list[str]:
    """Extract concise human-readable failure details from all failed QA stages."""
    if not isinstance(qa_full, dict):
        return ["Thiếu báo cáo QA."]
    reasons: list[str] = []
    if qa_full.get("error"):
        reasons.append(str(qa_full["error"])[:180])
    for section_key, label in (("visual", "Hình"), ("audio", "Âm thanh"), ("narration", "Lời kể"), ("vision", "Vision QA")):
        sec = qa_full.get(section_key)
        if not isinstance(sec, dict):
            continue
        if sec.get("error"):
            reasons.append(f"{label}: {str(sec['error'])[:160]}")
        for iss in (sec.get("issues") or []):
            if isinstance(iss, dict):
                sev = str(iss.get("severity") or "").lower()
                if section_key in ("narration", "vision") or sev == "error":
                    txt = str(iss.get("detail") or iss.get("reason") or iss.get("type") or "").strip()
                    if txt:
                        reasons.append(f"{label}: {txt[:160]}")
            elif isinstance(iss, str) and iss.strip():
                reasons.append(f"{label}: {iss.strip()[:160]}")
    if not reasons:
        for st_key, lbl in (
            ("visual_state", "QA hình ảnh"),
            ("audio_state", "QA âm thanh"),
            ("narration_state", "QA lời kể"),
            ("vision_state", "Vision QA"),
        ):
            st_val = str(qa_full.get(st_key) or "")
            if st_val in ("failed", "error"):
                reasons.append(f"{lbl} trạng thái {st_val}")
    # Deduplicate preserving order
    seen: set[str] = set()
    uniq: list[str] = []
    for r in reasons:
        if r not in seen:
            seen.add(r)
            uniq.append(r)
    return uniq


def main() -> None:
    ap = argparse.ArgumentParser(description="Akame Studio Independent Audio/Visual QA Inspector")
    ap.add_argument("--video", required=True)
    ap.add_argument("--storyboard", default="")
    ap.add_argument("--alignment", default="")
    ap.add_argument("--asr", action="store_true")
    args = ap.parse_args()
    sb = json.loads(Path(args.storyboard).read_text(encoding="utf-8")) if args.storyboard and Path(args.storyboard).is_file() else None
    align = Path(args.alignment) if args.alignment else None
    rep = run_full_qa(Path(args.video), sb, align, run_asr=args.asr)
    print(json.dumps(rep, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
