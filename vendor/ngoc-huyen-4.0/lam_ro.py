"""Ngọc Huyền 3.0 — Giảm âm sạn giữa các họa âm nhưng giữ độ trong, sắc nét của giọng kể anime."""
import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.signal import butter, sosfilt, sosfiltfilt, windows


def _pitch(frames, rate):
    step = max(1, int(round(rate / 8000)))
    x = frames[:, ::step].astype(np.float64)
    x -= x.mean(axis=1, keepdims=True)
    n = x.shape[1]
    local_rate = rate / step
    lags = np.arange(max(3, int(local_rate / 470)), min(n // 2, int(local_rate / 82)) + 1)
    corr = np.fft.irfft(abs(np.fft.rfft(x, 2 * n, axis=1)) ** 2, 2 * n, axis=1)
    power = np.column_stack([np.zeros(len(x)), np.cumsum(x * x, axis=1)])
    denom = np.sqrt(np.maximum(1e-14, power[:, n - lags] * (power[:, -1:] - power[:, lags])))
    values = corr[:, lags] / denom
    peaks = np.zeros_like(values, dtype=bool)
    peaks[:, 1:-1] = (values[:, 1:-1] > values[:, :-2]) & (values[:, 1:-1] >= values[:, 2:])
    good = peaks & (values >= np.maximum(0.55, 0.93 * values.max(axis=1, keepdims=True)))
    ix = np.where(good.any(axis=1), np.argmax(good, axis=1), np.argmax(values, axis=1))
    rows = np.arange(len(x))
    centre = values[rows, ix]
    left = values[rows, np.maximum(0, ix - 1)]
    right = values[rows, np.minimum(len(lags) - 1, ix + 1)]
    shift = np.clip(0.5 * (right - left) / np.maximum(1e-6, 2 * centre - right - left), -0.5, 0.5)
    return local_rate / (lags[ix] + shift), np.clip(centre, 0, 1)


def _steady_vowels(y, rate, voiced, hop):
    step = max(1, round(rate / 1000))
    n = (len(y) + step - 1) // step
    if n < 32:
        return y
    mean_square = np.mean(np.pad(y * y, (0, n * step - len(y))).reshape(n, step), axis=1)
    env_rate = rate / step

    def envelope(hz):
        sos = butter(3, hz, fs=env_rate, output="sos")
        return np.sqrt(np.maximum(1e-7, sosfiltfilt(sos, mean_square)))

    fast = envelope(82)
    slow = envelope(22)
    delta = 20 * np.log10(slow / fast)
    t = (np.arange(n) + 0.5) * step
    voiced = np.interp(t, np.arange(len(voiced)) * hop, voiced)
    weight = voiced * np.clip((fast - 0.025) / 0.04, 0, 1) * np.clip((slow - 0.02) / 0.035, 0, 1)
    gain = np.clip(delta, -3.5, 2.8) * 0.58 * weight
    return y * np.interp(np.arange(len(y)), t, 10 ** (gain / 20)).astype(np.float32)


def polish(audio, rate, mode="sac-net"):
    """Giảm sạn/khàn giữa các họa âm nhưng không làm bí dải trung-cao (2–8 kHz)."""
    x = np.asarray(audio, dtype=np.float32)
    if not x.size:
        return x
    # Lọc tạp âm siêu trầm dưới 65 Hz.
    x = sosfilt(butter(2, 65, "highpass", fs=rate, output="sos"), x).astype(np.float32)
    hop = max(1, round(rate * 0.008))
    size = hop * 6
    win = windows.hann(size, sym=False)
    extra = (-len(x)) % hop
    padded = np.pad(x, (size // 2, size // 2 + extra))
    frames = np.lib.stride_tricks.sliding_window_view(padded, size)[::hop]
    freqs = np.fft.rfftfreq(size, 1 / rate)

    # Thu hẹp vùng cắt dải giữa để bảo toàn độ sáng và phụ âm rõ nét.
    mids = np.clip((freqs - 340) / 520, 0, 1) * np.clip((8500 - freqs) / 3000, 0, 1)
    harsh_band = np.exp(-0.5 * (np.log2(np.maximum(freqs, 30) / 1750) / 0.85) ** 2)
    if mode == "anime-pro":
        # Ngọc Huyền 4.0: lọc sạn nhẹ tay, bảo toàn tối đa độ rõ phụ âm 1.8–6 kHz
        flat_cut = 0.18
        valley_depth = 4.2
        harsh_depth = 1.35
    elif mode == "ngot":
        flat_cut = 1.10
        valley_depth = 6.8
        harsh_depth = 2.8
    else:
        flat_cut = 0.42
        valley_depth = 5.8
        harsh_depth = 2.1

    output = np.zeros(len(padded), np.float64)
    sums = np.zeros_like(output)
    previous_gain = 0.0
    voiced_frames = []

    for start in range(0, len(frames), 96):
        block = frames[start : start + 96]
        pitch, correlation = _pitch(block, rate)
        spec = np.fft.rfft(block * win, axis=1)
        power = abs(spec) ** 2
        rms = np.sqrt(np.mean(block * block, axis=1))
        level_db = 20 * np.log10(np.maximum(rms, 1e-9))
        voicing = np.clip((correlation - 0.46) / 0.38, 0, 1) * np.clip((level_db + 48) / 19, 0, 1)
        voiced_frames.append(voicing)

        phase = freqs[None, :] / pitch[:, None]
        distance = np.abs(phase - np.round(phase))
        valleys = np.clip((distance - 0.12) / 0.30, 0, 1) ** 1.3
        loss = -valley_depth * voicing[:, None] * mids * valleys

        # Chỉ hạ cộng hưởng gắt khi dải trung-mũi thực sự vượt ngưỡng.
        central = power[:, (freqs >= 950) & (freqs < 3000)].sum(1)
        body = power[:, (freqs >= 140) & (freqs < 950)].sum(1)
        ratio_db = 10 * np.log10((central + 1e-9) / (body + 1e-9))
        resonance = np.clip((ratio_db + 11.5) / 11.0, 0, 1)
        loss -= harsh_depth * voicing[:, None] * resonance[:, None] * harsh_band
        loss -= flat_cut * voicing[:, None] * mids
        loss = gaussian_filter1d(loss, 0.60, axis=1, mode="nearest")

        quiet_boost = np.clip((-15.5 - level_db) * 0.20, 0, 2.4) * np.clip((level_db + 46) / 14, 0, 1)
        for j, target in enumerate(quiet_boost):
            previous_gain += (0.22 if target > previous_gain else 0.12) * (target - previous_gain)
            loss[j] += previous_gain

        processed = np.fft.irfft(spec * 10 ** (loss / 20), size, axis=1) * win
        for j, frame in enumerate(processed):
            pos = (start + j) * hop
            output[pos : pos + size] += frame
            sums[pos : pos + size] += win * win

    y = (output[size // 2 : size // 2 + len(x)] / np.maximum(1e-9, sums[size // 2 : size // 2 + len(x)])).astype(
        np.float32
    )
    y = _steady_vowels(y, rate, np.concatenate(voiced_frames), hop)
    return y * min(1.0, 0.92 / max(1e-9, float(np.max(np.abs(y)))))
