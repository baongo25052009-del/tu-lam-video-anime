"""Tổng hợp với phiên âm riêng và lọc âm thanh đầu ra Ngọc Huyền 3.0."""
import re
from lam_ro import polish

import numpy as np
from vieneu_utils.core_utils import gaps_to_silence, join_audio_chunks
from vieneu_utils.phonemize_text import normalize_to_chunks_v3_with_gaps, phonemize_text_with_emotions

STANDARD_ROBOT = re.compile(r"(?<![\wˈ])ɹˈo bˈoɜt̪(?!\w)")
GHE_TAI = re.compile(r"(?<!\w)ɣˈɛɜ t̪ˈaːj(?!\w)")


def render(tts, text, voice, settings, clear_vowels=False):
    options = {"temperature": settings["temperature"], "top_k": settings["top_k"]}
    max_chars = settings["max_chars"]
    chunks, gaps = normalize_to_chunks_v3_with_gaps(text, max_chars=max_chars)
    phonemes = [phonemize_text_with_emotions(chunk) for chunk in chunks]
    corrected = []
    for chunk, phrase in zip(chunks, phonemes):
        phrase = STANDARD_ROBOT.sub(settings["robot_phonemes"], phrase)
        phrase = GHE_TAI.sub("ɣˈɛːɜ t̪ˈaːj", phrase)
        spellings = iter(re.findall(r"\bdòng\s+([sx]ông)\b", chunk.casefold()))
        phrase = re.sub(
            r"(?<!\w)zˈɔ2ŋ sˈoŋ(?!\w)",
            lambda m: "zˈɔ2ŋ ʃˈoŋ" if next(spellings, "") == "sông" else m[0],
            phrase,
        )
        if clear_vowels and re.search(r"\bcòn\s+run\b", chunk.casefold()):
            phrase = re.sub(r"(k[ˈˌ]ɔ2n\s+ɹ[ˈˌ])un(?![\wː])", r"\1uːn", phrase)
        corrected.append(phrase)
    if corrected == phonemes:
        return tts.infer(text=text, voice=voice, max_chars=max_chars, **options)

    audio = [
        tts.engine.infer(
            phonemes=phrase,
            speaker_emb=voice["speaker_emb"],
            ref_codes=voice["codes"],
            **options,
        )
        for phrase in corrected
    ]
    return join_audio_chunks(audio, tts.sample_rate, silence_ps=gaps_to_silence(gaps))


def clean_audio(audio, sample_rate, mode="sac-net"):
    return polish(audio, sample_rate, mode=mode)
