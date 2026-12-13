"""Ngọc Huyền 4.0 — Đánh giá độ mượt âm tiết, độ rõ phổ âm (chống mờ chữ) và phát hiện vấp/hụt hơi."""
import numpy as np
import soxr


def clarity_cost(audio, rate):
    """Phạt các lượt đọc bị mờ phụ âm (mất dải 2-6 kHz) hoặc có khoảng sụt năng lượng đột ngột."""
    x = np.asarray(audio, dtype=np.float32)
    if len(x) < round(0.35 * rate):
        return 2.0
    n_fft = 2048
    hop = 512
    if len(x) < n_fft:
        return 0.0
    frames = np.lib.stride_tricks.sliding_window_view(x, n_fft)[::hop]
    rms = np.sqrt(np.mean(frames * frames, axis=1))
    active = frames[rms > max(0.01, np.percentile(rms, 80) * 0.15)]
    if len(active) < 3:
        return 2.0
    win = np.hanning(n_fft).astype(np.float32)
    spec = np.abs(np.fft.rfft(active * win, axis=1)) ** 2
    freqs = np.fft.rfftfreq(n_fft, 1.0 / rate)
    body = spec[:, (freqs >= 150) & (freqs < 850)].sum(axis=1)
    pres = spec[:, (freqs >= 2000) & (freqs < 6200)].sum(axis=1)
    ratio_db = 10.0 * np.log10((pres + 1e-10) / (body + 1e-10))
    # Đo độ sắc phụ âm ở bách phân vị 85 (giọng rõ chữ đạt >= -16 dB; dưới -20 dB là bị mờ/đục bất thường)
    p85_db = float(np.percentile(ratio_db, 85))
    muffle_pen = max(0.0, -19.5 - p85_db) * 0.12
    # Kiểm tra méo vỡ đột biến (clipping/glitch)
    clip_pen = float(np.mean(np.abs(x) > 0.985) * 40.0)
    return muffle_pen + clip_pen


def acoustic_cost(audio, rate, syllables):
    x = soxr.resample(np.asarray(audio, dtype=np.float32), rate, 8000)
    if len(x) < 320:
        return 10.0
    frames = np.lib.stride_tricks.sliding_window_view(x, 320)[::80]
    level = np.sqrt(np.mean(frames * frames, axis=1))
    active = np.flatnonzero(level > max(0.008, np.percentile(level, 85) * 0.10))
    if not len(active):
        return 10.0
    duration = (active[-1] - active[0]) * 0.01 + 0.04
    pace = syllables / duration
    # Nhịp kể anime chuẩn 3.6 - 5.6 âm tiết/giây (nhanh mượt mà không nuốt chữ)
    pace_cost = 1.2 * max(0.0, 3.5 - pace) + 1.6 * max(0.0, pace - 5.7)
    loud = frames[level >= max(0.018, np.percentile(level, 62))].astype(np.float64)
    if not len(loud):
        return 4.0 + pace_cost
    loud -= loud.mean(axis=1, keepdims=True)
    ac = np.fft.irfft(abs(np.fft.rfft(loud, n=640, axis=1)) ** 2, n=640, axis=1)
    energy = np.column_stack([np.zeros(len(loud)), np.cumsum(loud * loud, axis=1)])
    lag = np.arange(16, 91)
    denominator = np.sqrt(np.maximum(1e-14, energy[:, 320 - lag] * (energy[:, -1:] - energy[:, lag])))
    periodicity = np.max(ac[:, lag] / denominator, axis=1)
    unstable = np.maximum(0, 0.87 - periodicity)
    return float(0.85 * pace_cost + 1.8 * np.mean(unstable) + 0.75 * np.percentile(unstable, 85) + clarity_cost(audio, rate))
