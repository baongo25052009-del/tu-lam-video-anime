"""Ngọc Huyền 3.0 — Đánh dấu khoảng yên, siết nhịp review anime và ghép mượt không tiếng lách tách."""
import re
import numpy as np

# Cấu hình nhịp đọc: nhanh (TikTok/Shorts/recap dồn dập), chuan (YouTube kể chuyện), cham (tâm sự/lắng).
PACING_REST = {
    "nhanh": {"default": 0.16, "gentle": 0.22, "max_trim": 0.32},
    "chuan": {"default": 0.22, "gentle": 0.28, "max_trim": 0.22},
    "cham": {"default": 0.27, "gentle": 0.34, "max_trim": 0.16},
}


def _quiet(wave, rate):
    hop = max(1, round(0.005 * rate))
    padded = np.pad(wave, (0, (-len(wave)) % hop))
    frames = padded.reshape(-1, hop)
    rms = np.sqrt(np.mean(frames * frames, axis=1))
    threshold = max(0.00035, 0.004 * np.percentile(rms, 86)) if len(rms) else 0.00035
    return rms <= threshold, hop


def pause_cost(wave, rate, script):
    silent, hop = _quiet(wave, rate)
    changes = np.diff(np.r_[False, silent, False].astype(int))
    starts = np.flatnonzero(changes == 1)
    ends = np.flatnonzero(changes == -1)
    seconds = (ends - starts)[(starts > 0) & (ends < len(silent))] * hop / rate
    expected = len(re.findall(r"[.!?…,:;]+\s+", script))
    long = np.sort(seconds[seconds > 0.26])[::-1]
    return float(2.0 * np.maximum(0, long - 0.39).sum() + 2.0 * np.maximum(0, long[expected:] - 0.26).sum())


def ease_internal_pauses(wave, rate, part, pacing="chuan"):
    """Rút gọn mượt mọi khoảng trống thừa bên trong câu (không bỏ sót dấu ba chấm) với crossfade 8ms chống click."""
    if not len(wave):
        return wave
    quiet, hop = _quiet(wave, rate)
    changes = np.diff(np.r_[False, quiet, False].astype(int))
    cfg = PACING_REST.get(pacing, PACING_REST["chuan"])
    rest = cfg["gentle"] if part.mood in ("lắng", "dịu") else cfg["default"]
    threshold = rest + 0.06
    pieces = []
    last = 0
    for left, right in zip(np.flatnonzero(changes == 1), np.flatnonzero(changes == -1)):
        duration = (right - left) * hop / rate
        if left == 0 or right == len(quiet) or not threshold < duration < 2.40:
            continue
        excess = duration - rest
        trim = round(min(max(cfg["max_trim"], excess * 0.82), excess) * rate)
        mid = (left + right) * hop // 2
        start = mid - trim // 2
        end = start + trim
        fade = min(round(0.008 * rate), max(0, start - last))
        if fade <= 0 or start < last:
            continue
        ramp = np.linspace(0.0, 1.0, fade, dtype=np.float32)
        pieces.append(wave[last : start - fade])
        pieces.append(wave[start - fade : start] * (1.0 - ramp) + wave[end - fade : end] * ramp)
        last = end
    return np.concatenate([*pieces, wave[last:]]) if pieces else wave


def _trim_edges(wave, rate):
    wave = np.asarray(wave, np.float32)
    if not len(wave):
        return wave, 0, 0
    silent, hop = _quiet(wave, rate)
    active = np.flatnonzero(~silent)
    if not len(active):
        return wave[:0], 0, 0
    first, last = active[0] * hop, min(len(wave), (active[-1] + 1) * hop)
    guard = round(0.032 * rate)
    left, right = max(0, first - guard), min(len(wave), last + guard)
    result = wave[left:right].copy()
    fade = min(round(0.004 * rate), len(result) // 2, first - left, right - last)
    if fade:
        result[:fade] *= np.linspace(0.0, 1.0, fade, dtype=np.float32)
        result[-fade:] *= np.linspace(1.0, 0.0, fade, dtype=np.float32)
    return result, first - left, right - last


def join_passages(waves, rate, pauses):
    if len(pauses) != max(0, len(waves) - 1):
        raise ValueError("Số khoảng nghỉ phải khớp với số điểm nối.")
    pieces = []
    end_quiet = 0
    for i, wave in enumerate(waves):
        clip, head, tail = _trim_edges(wave, rate)
        if not len(clip):
            raise ValueError(f"Đoạn {i + 1} chưa có tiếng đọc.")
        if i:
            gap = max(0, round(pauses[i - 1] * rate) - end_quiet - head)
            pieces.append(np.zeros(gap, np.float32))
        pieces.append(clip)
        end_quiet = tail
    return np.concatenate(pieces) if pieces else np.empty(0, np.float32)
