"""Ngọc Huyền 4.0 Anime Pro — Đa lượt thông minh tự lọc vấp/mờ chữ và chuẩn hóa phòng thu."""
import numpy as np
import soundfile as sf
from ke_chuyen import Passage, candidates, retake_boundary
from kiem_am import acoustic_cost
from nhip_doc import _trim_edges, join_passages, ease_internal_pauses, pause_cost
from hoan_thien import master, prepare_take, LEVEL_DB, target_rms_for

RATE = 48000


def level(w):
    b = np.pad(w, (0, -len(w) % 960)).reshape(-1, 960)
    power = np.mean(b * b, axis=1)
    active = power[power > max(1e-6, np.percentile(power, 85) * 0.03)]
    return 10 * np.log10(max(float(np.mean(active)) if len(active) else 0.0, 1e-12))


def embedding(engine, w):
    v = engine.engine.extract_speaker_emb(w, sr=RATE).ravel()
    return v / max(np.linalg.norm(v), 1e-10)


class Reader:
    def __init__(self, folder, profile, styles, style="anime-pro", pacing="nhanh", threads=2):
        from vieneu import Vieneu

        self.engine = Vieneu(mode="v3turbo", backend="onnx", precision="fp32", device="cpu", threads=threads)
        # Tinh chỉnh top_k gọn hơn (32) giúp ổn định phát âm tiếng Việt, tránh lặp/vấp âm tiết
        self.profile = dict(profile)
        self.profile["meta"] = dict(profile["meta"], top_k=min(32, int(profile["meta"].get("top_k", 40))), max_chars=112)
        self.styles = styles
        self.style = style
        self.pacing = pacing
        sample, rate = sf.read(folder / "Ke-anime-48k.wav", dtype="float32")
        assert rate == RATE
        width = 5 * RATE
        slices = [sample[j : j + width] for j in range(0, len(sample) - width + 1, width)]
        vectors = np.stack([embedding(self.engine, s) for s in slices])
        self.center = vectors.mean(axis=0)
        self.center /= np.linalg.norm(self.center)
        self.floor = float(np.percentile(vectors @ self.center, 10) - 0.10)
        self.volume = target_rms_for(style)

    def _finalize(self, raw, part):
        w = master(
            ease_internal_pauses(prepare_take(raw, RATE, part.mood, style=self.style), RATE, part, pacing=self.pacing),
            RATE,
            style=self.style,
        )
        w, head, tail = _trim_edges(w, RATE)
        if not len(w) or not np.isfinite(w).all() or np.max(abs(w)) < 0.006:
            return None
        gain = np.clip(self.volume + LEVEL_DB.get(part.mood, 0.0) - level(w), -2.5, 2.5)
        w = w * min(10 ** (gain / 20), 0.88 / np.max(abs(w)))
        # Đo độ giống âm sắc trên bản chưa nâng treble để tránh EQ sáng làm lệch embedding
        cosine = float(embedding(self.engine, raw) @ self.center) if len(raw) >= 2.0 * RATE else None
        ac_score = acoustic_cost(w, RATE, len(part.text.split()))
        p_cost = pause_cost(w, RATE, part.text)
        pace = len(part.text.split()) * RATE / len(w)
        flags = []
        if cosine is not None and cosine < (self.floor - 0.04):
            flags.append("am_sac")
        if p_cost > 0.42:
            flags.append("ngat_dai")
        if len(part.text.split()) >= 6 and not 2.7 <= pace <= 5.9:
            flags.append("toc_do")
        if ac_score > 0.55:
            flags.append("on_dinh")
        score = len(flags) * 2.0 + ac_score + p_cost + (max(0.0, self.floor - cosine) * 4.0 if cosine is not None else 0.0)
        row = dict(
            frames=len(w),
            head=int(head),
            tail=int(tail),
            voice_cosine=cosine,
            voice_floor=self.floor,
            acoustic=flags,
            score=round(float(score), 4),
            pace=round(float(pace), 2),
        )
        return score, w, row

    def _single_pass(self, part, seed, split_mid=False, alt_skip=0):
        cut = retake_boundary(part.text) if split_mid else None
        texts = [part.text[:cut].strip(), part.text[cut:].strip()] if cut else [part.text]
        clips = []
        for j, t in enumerate(texts):
            item = Passage(t, part.mood, part.pause)
            stream = candidates(self.engine, item, self.profile, self.styles, seed + j * 29)
            for _ in range(alt_skip):
                next(stream, None)
            take = next(stream, None)
            if take is None:
                return None
            clips.append(take[1])
        gap = 0.09 if texts[0].endswith(",") else 0.14
        return join_passages(clips, RATE, [gap] * (len(clips) - 1))

    def render(self, part, seed, turn=0, max_auto_tries=3):
        """Ngọc Huyền 4.0: chấm điểm âm học + độ rõ từng lượt; tự đọc lại tối đa 3 lượt (kể cả tách đôi câu) nếu có dấu hiệu vấp/mờ."""
        base_seed = seed + turn * 104729
        plans = [
            (False, 0),  # Lượt 1: giọng cảm xúc chuẩn
            (False, 1),  # Lượt 2: hạ nhẹ nhiệt độ + clear_vowels=True (rõ nguyên âm/phụ âm)
            (True, 0),   # Lượt 3: tách đôi tại dấu phẩy/mệnh đề chống vấp câu dài
            (False, 2),  # Lượt 4: dùng reference codes trung tính siêu sạch
        ]
        best = None
        for idx, (split_mid, alt_skip) in enumerate(plans[: max(1, max_auto_tries)]):
            raw = self._single_pass(part, base_seed + idx * 97, split_mid=split_mid, alt_skip=alt_skip)
            if raw is None:
                continue
            res = self._finalize(raw, part)
            if res is None:
                continue
            if best is None or res[0] < best[0]:
                best = res
            # Lượt đầu đạt chuẩn sạch (0 cờ lỗi, điểm ổn định < 0.50) -> duyệt ngay!
            if not res[2]["acoustic"] and res[0] < 0.50:
                break
        if best is None:
            raise ValueError("Đoạn âm thanh không hợp lệ: " + part.text)
        return best[1], best[2]
