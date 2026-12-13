"""Ngọc Huyền 3.0 — Chọn nhịp kể, 10 sắc thái tóm tắt anime, kiểm lời tự động và đọc lại cụm dễ vấp."""
import re
import unicodedata
from dataclasses import dataclass
from collections import Counter
import numpy as np
import soxr
from nhip_doc import pause_cost, join_passages
from vieneu_utils.phonemize_text import normalize_to_chunks_v3_with_gaps
from phat_am import prepare_text
from tong_hop import render
from kiem_am import acoustic_cost

TEMPERATURE = {
    "kể": 0.45,
    "mở đầu": 0.48,
    "tò mò": 0.47,
    "phát hiện": 0.48,
    "bất ngờ": 0.49,
    "hồi hộp": 0.49,
    "cao trào": 0.50,
    "hài": 0.48,
    "lắng": 0.43,
    "dịu": 0.42,
}

# Ánh xạ 4 sắc thái review anime mới về các mã tham chiếu đã tinh chỉnh trong Sac-thai.json.
MOOD_CODE_FALLBACK = {
    "mở đầu": "tò mò",
    "cao trào": "hồi hộp",
    "bất ngờ": "phát hiện",
    "hài": "tò mò",
}

PAUSE_PROFILES = {
    "nhanh": {"minor": 0.08, "sentence": 0.13, "para": 0.18, "gentle_extra": 0.025},
    "chuan": {"minor": 0.12, "sentence": 0.17, "para": 0.23, "gentle_extra": 0.035},
    "cham": {"minor": 0.16, "sentence": 0.22, "para": 0.30, "gentle_extra": 0.05},
}


@dataclass
class Passage:
    text: str
    mood: str
    pause: float


def plan(script, dictionary=None, pacing="chuan"):
    parts = []
    profile = PAUSE_PROFILES.get(pacing, PAUSE_PROFILES["chuan"])
    for paragraph in re.split(r"\n\s*\n|\n(?=\s*\[)", unicodedata.normalize("NFC", script).strip()):
        paragraph = paragraph.strip()
        if not paragraph:
            continue
        tag = re.match(r"^\[([^\]]+)\]\s*", paragraph)
        mood = None
        if tag and tag[1].casefold() in TEMPERATURE:
            mood = tag[1].casefold()
            paragraph = paragraph[tag.end() :]
        normalized = prepare_text(" ".join(paragraph.splitlines()), dictionary)
        # Ngọc Huyền 4.0: cắt mệnh đề gọn tối đa 96 ký tự (~18-22 chữ) để triệt tiêu hoàn toàn lỗi vấp/nuốt chữ ở câu dài
        chunks, gaps = normalize_to_chunks_v3_with_gaps(normalized, max_chars=96)
        for i, phrase in enumerate(chunks):
            lower = phrase.casefold()
            if "?" in phrase:
                inferred = "tò mò"
            elif any(k in lower for k in ("bùng nổ", "thịnh nộ", "gào lên", "túm chặt", "chạy thục mạng", "phát nổ", "tức giận", "phẫn nộ", "đối đầu")):
                inferred = "cao trào"
            elif "!" in phrase or any(k in lower for k in ("đuổi theo", "tấn công", "thức tỉnh", "lao tới", "nghẹt thở", "căng thẳng")):
                inferred = "hồi hộp"
            elif any(k in lower for k in ("ai ngờ", "không ngờ", "bất ngờ", "hóa ra", "sự thật là", "cú sốc", "chấn động")):
                inferred = "bất ngờ"
            elif any(k in lower for k in ("bật cười", "cà khịa", "đập gối", "hài hước", "ngơ ngác", "cười nghiêng ngả")):
                inferred = "hài"
            elif any(k in lower for k in ("bật khóc", "nước mắt", "nhói lòng", "đau đớn", "tổn thương", "cô đơn", "cay đắng", "xót xa", "thở phào", "lặng im")):
                inferred = "lắng"
            elif any(k in lower for k in ("dịu dàng", "ấm áp", "nắm chặt tay", "ôm chặt", "mỉm cười", "ngọt ngào", "bình yên")):
                inferred = "dịu"
            else:
                inferred = "kể"
            style = mood or inferred
            boundary = gaps[i] if i < len(gaps) else "para"
            pause = profile.get(boundary, profile["sentence"])
            if style in ("lắng", "dịu") or phrase.endswith("?"):
                pause += profile["gentle_extra"]
            elif style in ("cao trào", "mở đầu"):
                pause = max(0.07, pause - 0.025)
            parts.append(Passage(phrase, style, pause))
    return parts


def tokens(text):
    text = prepare_text(text).casefold()
    text = re.sub(r"\bn[oô]\s+bita\b", "nô bi ta", text)
    text = re.sub(r"\bshi\s+zuka\b", "shi du ca", text)
    text = re.sub(r"\b(suka|su ca|xu ka)\b", "xu ca", text)
    return re.findall(r"[^\W_]+", text)


def edits(expected, observed):
    left, right = tokens(expected), tokens(observed)
    row = list(range(len(right) + 1))
    for i, word in enumerate(left, 1):
        next_row = [i]
        for j, other in enumerate(right, 1):
            next_row.append(min(next_row[-1] + 1, row[j] + 1, row[j - 1] + (word != other)))
        row = next_row
    return row[-1]


def repeated_run_count(expected, heard):
    def runs(seq):
        result = Counter()
        for width in range(1, min(4, len(seq) // 2) + 1):
            for i in range(len(seq) - 2 * width + 1):
                phrase = tuple(seq[i : i + width])
                if phrase == tuple(seq[i + width : i + 2 * width]):
                    result[phrase] += 1
        return result

    return sum((runs(tokens(heard)) - runs(tokens(expected))).values())


def recognize(checker, audio, rate):
    speech = soxr.resample(audio, rate, 16000)
    segments, _ = checker.transcribe(
        np.pad(speech, (2400, 1600)),
        language="vi",
        beam_size=3,
        condition_on_previous_text=False,
        temperature=0.0,
        word_timestamps=True,
    )
    segments = list(segments)
    words = [word for segment in segments for word in segment.words]
    probs = [w.probability for w in words]
    confidence = float(0.55 * np.percentile(probs, 25) + 0.45 * np.percentile(probs, 10)) if probs else 0.0
    return " ".join(s.text.strip() for s in segments), confidence


def connected_reading(text):
    statements = text.split(". ")
    if len(statements) < 2:
        return text
    groups = [statements[0]]
    for statement in statements[1:]:
        if len(groups[-1].split()) <= 9 and len(groups[-1].split()) + len(statement.split()) <= 24:
            groups[-1] += ", " + statement
        else:
            groups.append(statement)
    return ". ".join(groups)


def candidates(engine, part, profile, styles, index):
    base = profile["meta"]
    preset = profile["presets"][profile["default_voice"]]
    speaker = np.asarray(preset["speaker_emb"], np.float32)
    code_key = MOOD_CODE_FALLBACK.get(part.mood, part.mood)
    mood_codes = styles.get(code_key, preset["codes"])
    alternatives = (
        (0, -0.025, mood_codes),
        (29, -0.07, mood_codes),
        (71, -0.05, preset["codes"]),
        (151, 0.015, mood_codes),
    )
    tuned_pair = re.search(r"\bghé\s+tai\b", part.text, flags=re.IGNORECASE)
    connected = connected_reading(part.text)
    if connected != part.text:
        alternatives += ((181, -0.055, mood_codes),)
    for take, (offset, delta, codes) in enumerate(alternatives, 1):
        voice = {"speaker_emb": speaker, "codes": np.asarray(codes, np.int64)}
        seed = (base["seed"] + 37 * index + offset) % 2**32
        temperature = TEMPERATURE.get(part.mood, 0.54) + delta
        if tuned_pair and take == 1:
            seed, temperature = 70, 0.53
        np.random.seed(seed)
        settings = dict(base, temperature=temperature)
        spoken = connected if take == 5 else part.text
        wave = render(engine, spoken, voice, settings, clear_vowels=(take == 2))
        if wave.size and np.isfinite(wave).all() and np.max(np.abs(wave)) >= 0.005:
            yield take, wave


def evaluate(wave, rate, text, checker):
    words, confidence = recognize(checker, wave, rate) if checker else ("", 0.0)
    errors = edits(text, words) + 2 * repeated_run_count(text, words) if checker else 0
    sound = acoustic_cost(wave, rate, len(text.split())) + pause_cost(wave, rate, text)
    return (errors, sound + 0.85 * (1 - confidence)), words, confidence


def retake_boundary(text):
    for marks in (r"[.!?…]", r"[,:;]"):
        stops = [
            m.end()
            for m in re.finditer(marks + r"\s+", text)
            if min(len(text[: m.end()].split()), len(text[m.end() :].split())) >= 3
        ]
        if stops:
            return min(stops, key=lambda pos: abs(len(text) / 2 - pos))
    return None


def narrate(engine, part, profile, styles, index, checker=None):
    rate = engine.sample_rate
    best = None
    for take, wave in candidates(engine, part, profile, styles, index):
        cost, words, confidence = evaluate(wave, rate, part.text, checker)
        if best is None or cost < best[0]:
            best = cost, wave, words, take, confidence
        if take >= 2 and (
            (not checker and best[0][1] - 0.85 < 0.30)
            or (checker and best[0][0] == 0 and best[0][1] < 0.29 and best[4] >= 0.78)
        ):
            break
    if best is None:
        raise RuntimeError(f"Đoạn {index + 1} chưa tạo được tiếng nói.")
    if checker and (best[0][0] or best[4] < 0.78) and len(part.text.split()) >= 9:
        cut = retake_boundary(part.text)
        if cut:
            left, right = part.text[:cut].strip(), part.text[cut:].strip()
            partials = []
            for j, phrase in enumerate((left, right)):
                half = Passage(phrase, part.mood, part.pause)
                picked = None
                for attempt, wave in candidates(engine, half, profile, styles, index + 101 + j * 53):
                    cost, _, confidence = evaluate(wave, rate, phrase, checker)
                    if picked is None or cost < picked[0]:
                        picked = cost, wave
                    if attempt >= 2 or (cost[0] == 0 and confidence >= 0.84):
                        break
                if picked is None:
                    break
                partials.append(picked[1])
            if len(partials) == 2:
                rest = 0.14 if left.endswith((",", ":", ";")) else 0.19
                wave = join_passages(partials, rate, [rest])
                cost, words, confidence = evaluate(wave, rate, part.text, checker)
                if cost < best[0]:
                    best = cost, wave, words, 6, confidence
    return best[1:4]
