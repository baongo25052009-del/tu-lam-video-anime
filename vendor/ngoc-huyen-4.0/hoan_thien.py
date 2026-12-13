"""Ngọc Huyền 3.0 Siêu Ngọt — Chuỗi hậu kỳ giọng kể anime ngọt mượt, chống chói gắt, chuẩn Muse/YouTube."""
import numpy as np
from scipy.signal import butter, lfilter, sosfilt, sosfiltfilt
from tong_hop import clean_audio

LEVEL_DB = {
    "kể": 0.0,
    "mở đầu": 0.35,
    "tò mò": 0.15,
    "phát hiện": 0.30,
    "bất ngờ": 0.45,
    "hồi hộp": 0.55,
    "cao trào": 0.70,
    "hài": 0.25,
    "lắng": -0.50,
    "dịu": -0.80,
}

# Cấu hình âm sắc: anime-pro (4.0 mặc định — ngọt ấm nhưng rõ chữ 100%, nổi trên điện thoại/loa YouTube), sieu-ngot, sac-net, phat-thanh, ngot.
STYLE_PRESETS = {
    "anime-pro": {
        "hp_hz": 76,
        "bells": [
            (225, 1.0, -1.8),   # Làm sạch tiếng đục/bí dải trầm-trung
            (360, 0.85, 0.55),  # Giữ trọn chất giọng ngọt ấm đặc trưng Ngọc Huyền
            (1950, 2.2, -0.7),  # Gọt nhẹ cộng hưởng mũi hẹp mà không làm mờ phụ âm
            (3150, 0.90, 2.4),  # Bật rõ độ sắc nét phụ âm & độ trong tiếng Việt
            (5400, 1.0, 1.3),   # Tạo độ thoáng và sáng như micro condenser phòng thu
        ],
        "air_hz": 9600,
        "air_db": 1.8,
        "air_slope": 0.72,
        "comp_thresh": -19.5,
        "comp_ratio": 2.4,
        "target_rms": -14.2,
        "lim_thresh": 0.80,
        "lim_ceil": 0.885,
        "polish_mode": "anime-pro",
    },
    "sieu-ngot": {
        "hp_hz": 70,
        "bells": [(240, 0.9, -0.8), (420, 0.8, 1.0), (2300, 1.1, -1.5), (4200, 0.9, 1.2)],
        "air_hz": 9500,
        "air_db": 1.6,
        "air_slope": 0.70,
        "comp_thresh": -21.0,
        "comp_ratio": 1.9,
        "target_rms": -15.5,
        "lim_thresh": 0.78,
        "lim_ceil": 0.87,
        "polish_mode": "ngot",
    },
    "ngot": {
        "hp_hz": 70,
        "bells": [(280, 0.9, -1.0), (3000, 0.85, 1.4)],
        "air_hz": 8500,
        "air_db": 1.0,
        "air_slope": 0.75,
        "comp_thresh": -20.5,
        "comp_ratio": 2.0,
        "target_rms": -15.0,
        "lim_thresh": 0.79,
        "lim_ceil": 0.88,
        "polish_mode": "ngot",
    },
    "sac-net": {
        "hp_hz": 75,
        "bells": [(255, 0.9, -2.4), (3250, 0.85, 3.4)],
        "air_hz": 8500,
        "air_db": 2.2,
        "air_slope": 0.75,
        "comp_thresh": -20.0,
        "comp_ratio": 2.3,
        "target_rms": -14.5,
        "lim_thresh": 0.80,
        "lim_ceil": 0.891,
        "polish_mode": "sac-net",
    },
    "phat-thanh": {
        "hp_hz": 75,
        "bells": [(240, 0.9, -3.0), (3500, 0.80, 4.2)],
        "air_hz": 9000,
        "air_db": 2.6,
        "air_slope": 0.75,
        "comp_thresh": -19.5,
        "comp_ratio": 2.5,
        "target_rms": -14.2,
        "lim_thresh": 0.80,
        "lim_ceil": 0.891,
        "polish_mode": "sac-net",
    },
}


def _bell(audio, rate, center, q, gain_db):
    if abs(gain_db) < 1e-4 or center >= 0.48 * rate:
        return audio
    amp = 10 ** (gain_db / 40.0)
    omega = 2.0 * np.pi * center / rate
    alpha = np.sin(omega) / (2.0 * q)
    a0 = 1.0 + alpha / amp
    b = [(1.0 + alpha * amp) / a0, (-2.0 * np.cos(omega)) / a0, (1.0 - alpha * amp) / a0]
    a = [1.0, (-2.0 * np.cos(omega)) / a0, (1.0 - alpha / amp) / a0]
    return lfilter(b, a, audio)


def _high_shelf(audio, rate, center, gain_db, slope=0.70):
    if abs(gain_db) < 1e-4 or center >= 0.48 * rate:
        return audio
    amp = 10 ** (gain_db / 40.0)
    w0 = 2.0 * np.pi * center / rate
    cos_w0 = np.cos(w0)
    sin_w0 = np.sin(w0)
    alpha = (sin_w0 / 2.0) * np.sqrt((amp + 1.0 / amp) * (1.0 / slope - 1.0) + 2.0)
    beta = 2.0 * np.sqrt(amp) * alpha
    a0 = (amp + 1.0) - (amp - 1.0) * cos_w0 + beta
    b = [
        (amp * ((amp + 1.0) + (amp - 1.0) * cos_w0 + beta)) / a0,
        (-2.0 * amp * ((amp - 1.0) + (amp + 1.0) * cos_w0)) / a0,
        (amp * ((amp + 1.0) + (amp - 1.0) * cos_w0 - beta)) / a0,
    ]
    a = [
        1.0,
        (2.0 * ((amp - 1.0) - (amp + 1.0) * cos_w0)) / a0,
        ((amp + 1.0) - (amp - 1.0) * cos_w0 - beta) / a0,
    ]
    return lfilter(b, a, audio)


def _de_ess(audio, rate, threshold_db=-22.5, max_cut_db=4.0):
    if len(audio) < 256 or rate < 22000:
        return audio
    sos = butter(2, [6000, min(9600, rate * 0.45)], btype="bandpass", fs=rate, output="sos")
    sib = sosfilt(sos, audio)
    hop = max(1, round(rate * 0.005))
    n = (len(sib) + hop - 1) // hop
    env = np.sqrt(np.mean(np.pad(sib * sib, (0, n * hop - len(sib))).reshape(n, hop), axis=1) + 1e-12)
    env_db = 20.0 * np.log10(env)
    over = np.maximum(0.0, env_db - threshold_db)
    cut_db = np.minimum(max_cut_db, over * 0.60)
    smooth = np.empty_like(cut_db)
    acc = 0.0
    for i, val in enumerate(cut_db):
        acc += (0.42 if val > acc else 0.18) * (val - acc)
        smooth[i] = acc
    gain = 10 ** (-smooth / 20.0)
    t = (np.arange(n) + 0.5) * hop
    gain_full = np.interp(np.arange(len(audio)), t, gain)
    return (audio - sib * (1.0 - gain_full)).astype(np.float32)


def _compress(audio, rate, threshold_db=-21.0, ratio=1.9, knee_db=7.5, attack_ms=15.0, release_ms=95.0):
    if len(audio) < 256:
        return audio
    hop = max(1, round(rate * 0.004))
    n = (len(audio) + hop - 1) // hop
    rms = np.sqrt(np.mean(np.pad(audio * audio, (0, n * hop - len(audio))).reshape(n, hop), axis=1) + 1e-12)
    level_db = 20.0 * np.log10(rms)
    half_knee = knee_db / 2.0
    diff = level_db - threshold_db
    gr_db = np.zeros_like(level_db)
    above = diff > half_knee
    in_knee = (diff >= -half_knee) & (~above)
    gr_db[above] = diff[above] * (1.0 - 1.0 / ratio)
    gr_db[in_knee] = ((diff[in_knee] + half_knee) ** 2) / (2.0 * knee_db) * (1.0 - 1.0 / ratio)
    gr_db = np.minimum(gr_db, 6.5)

    hop_ms = hop * 1000.0 / rate
    a_coeff = 1.0 - np.exp(-hop_ms / max(attack_ms, 1.0))
    r_coeff = 1.0 - np.exp(-hop_ms / max(release_ms, 1.0))
    smooth_gr = np.empty_like(gr_db)
    state = 0.0
    for i, target in enumerate(gr_db):
        state += (a_coeff if target > state else r_coeff) * (target - state)
        smooth_gr[i] = state

    gain = 10 ** (-smooth_gr / 20.0)
    t = (np.arange(n) + 0.5) * hop
    gain_full = np.interp(np.arange(len(audio)), t, gain)
    return (audio * gain_full).astype(np.float32)


def _active_rms_db(audio, rate):
    hop = max(1, round(rate * 0.02))
    n = (len(audio) + hop - 1) // hop
    if n == 0:
        return -60.0
    blocks = np.pad(audio, (0, n * hop - len(audio))).reshape(n, hop)
    power = np.mean(blocks * blocks, axis=1)
    active = power[power > max(1e-6, np.percentile(power, 85) * 0.03)]
    if not len(active):
        return -60.0
    return 10.0 * np.log10(max(float(np.mean(active)), 1e-12))


def _soft_limit(audio, threshold=0.78, ceiling=0.87):
    x = np.asarray(audio, dtype=np.float64)
    mag = np.abs(x)
    over = mag > threshold
    if np.any(over):
        headroom = ceiling - threshold
        x[over] = np.sign(x[over]) * (threshold + headroom * np.tanh((mag[over] - threshold) / headroom))
    return x.astype(np.float32)


def target_rms_for(style="sieu-ngot"):
    return STYLE_PRESETS.get(style, STYLE_PRESETS["sieu-ngot"])["target_rms"]


def studio_enhance(audio, rate, style="sieu-ngot", target_rms_db=None):
    """Áp dụng chuỗi hậu kỳ phòng thu 3.0 theo phong cách đã chọn."""
    x = np.asarray(audio, dtype=np.float64)
    if not len(x):
        return np.empty(0, dtype=np.float32)
    cfg = STYLE_PRESETS.get(style, STYLE_PRESETS["sieu-ngot"])
    if len(x) > 32:
        x = sosfiltfilt(butter(2, cfg["hp_hz"], btype="highpass", fs=rate, output="sos"), x)
    for fc, q, gain_db in cfg["bells"]:
        x = _bell(x, rate, fc, q, gain_db)
    x = _high_shelf(x, rate, cfg["air_hz"], cfg["air_db"], slope=cfg["air_slope"])
    x = x.astype(np.float32)
    x = _de_ess(x, rate)
    x = _compress(x, rate, threshold_db=cfg["comp_thresh"], ratio=cfg["comp_ratio"])
    cur_db = _active_rms_db(x, rate)
    goal_db = cfg["target_rms"] if target_rms_db is None else target_rms_db
    if cur_db > -55.0:
        gain_db = float(np.clip(goal_db - cur_db, -6.0, 8.0))
        x = x * float(10 ** (gain_db / 20.0))
    return _soft_limit(x, threshold=cfg["lim_thresh"], ceiling=cfg["lim_ceil"])


def prepare_take(audio, rate, mood, style="sieu-ngot"):
    x = np.asarray(audio, dtype=np.float64)
    if not len(x):
        return np.empty(0, dtype=np.float32)
    gentle = mood in ("dịu", "lắng")
    intense = mood in ("hồi hộp", "cao trào", "bất ngờ", "mở đầu")
    if gentle:
        x = _bell(x, rate, 380, 0.85, 0.45)
        x = _bell(x, rate, 3200, 0.90, -0.45)
    elif intense:
        x = _bell(x, rate, 260, 0.90, -0.40)
        x = _bell(x, rate, 3500, 0.85, 0.55)
    return np.asarray(x * 10 ** (LEVEL_DB.get(mood, 0.0) / 20.0), dtype=np.float32)


def master(audio, rate, style="sieu-ngot"):
    cfg = STYLE_PRESETS.get(style, STYLE_PRESETS["sieu-ngot"])
    audio = clean_audio(audio, rate, mode=cfg["polish_mode"])
    if not len(audio):
        return audio
    return studio_enhance(audio, rate, style=style)
