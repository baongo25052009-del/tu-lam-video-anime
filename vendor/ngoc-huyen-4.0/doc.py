"""Ngọc Huyền 3.0 Siêu Ngọt — Đọc tóm tắt anime."""
import argparse
import json
from pathlib import Path
import sys
from vieneu import Vieneu
from nhip_doc import ease_internal_pauses, join_passages
from ke_chuyen import plan, narrate, edits
from hoan_thien import master, prepare_take


def main():
    parser = argparse.ArgumentParser(description="Ngọc Huyền 3.0 Siêu Ngọt đọc tóm tắt anime")
    parser.add_argument("van_ban", help="Lời kể hoặc đường dẫn khi dùng --tep")
    parser.add_argument("tep_wav", help="Tệp WAV đầu ra")
    parser.add_argument("--tep", action="store_true", help="Đọc văn bản từ tệp UTF-8")
    parser.add_argument("--tu-dien", type=Path, help="Từ điển cách đọc JSON")
    parser.add_argument("--asr", help="Đối chiếu và chọn lượt đọc với faster-whisper, ví dụ small")
    parser.add_argument(
        "--phong-cach",
        choices=("anime-pro", "sieu-ngot", "sac-net", "phat-thanh", "ngot"),
        default="anime-pro",
        help="Âm sắc hậu kỳ: anime-pro (4.0 mặc định), sieu-ngot, sac-net, phat-thanh, ngot",
    )
    parser.add_argument(
        "--nhip",
        choices=("nhanh", "chuan", "cham"),
        default="nhanh",
        help="Nhịp ngắt nghỉ: nhanh (review anime), chuan (YouTube), cham (tâm sự)",
    )
    parser.add_argument("--giu-am-goc", action="store_true", help="Xuất âm thanh trước lọc")
    args = parser.parse_args()
    folder = Path(__file__).resolve().parent
    try:
        text = Path(args.van_ban).read_text(encoding="utf-8-sig") if args.tep else args.van_ban
        dictionary = json.loads(args.tu_dien.read_text(encoding="utf-8-sig")) if args.tu_dien else None
        if args.tu_dien and not isinstance(dictionary, dict):
            raise ValueError("Từ điển phải là đối tượng JSON.")
        parts = plan(text, dictionary, pacing=args.nhip)
        if not parts:
            raise ValueError("Kịch bản cần có lời đọc.")
        profile = json.loads((folder / "Ngoc-Huyen-2.0.json").read_text(encoding="utf-8"))
        styles = json.loads((folder / "Sac-thai.json").read_text(encoding="utf-8"))
        checker = None
        if args.asr:
            from faster_whisper import WhisperModel

            checker = WhisperModel(args.asr, device="cpu", compute_type="int8", cpu_threads=3)
        engine = Vieneu(mode="v3turbo", device="cpu", backend="onnx", precision="fp32", threads=3)
        waves = []
        for i, part in enumerate(parts):
            wave, recognized, take = narrate(engine, part, profile, styles, i, checker)
            prepared = wave if args.giu_am_goc else prepare_take(wave, engine.sample_rate, part.mood, style=args.phong_cach)
            waves.append(ease_internal_pauses(prepared, engine.sample_rate, part, pacing=args.nhip))
            if checker:
                status = "khớp chữ" if not edits(part.text, recognized) else "cần nghe lại"
                print(f"Đoạn {i + 1}, lượt {take}, {status} — {recognized}", file=sys.stderr)
        joined = join_passages(waves, engine.sample_rate, [p.pause for p in parts[:-1]])
        audio = joined if args.giu_am_goc else master(joined, engine.sample_rate, style=args.phong_cach)
        engine.save(audio, args.tep_wav)
    except (OSError, ValueError, ImportError, RuntimeError) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
