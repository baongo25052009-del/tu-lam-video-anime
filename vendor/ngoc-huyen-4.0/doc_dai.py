"""Ngọc Huyền 3.0 Siêu Ngọt — Đọc kịch bản dài cho Muse, lưu từng đoạn, kiểm lời, xuất WAV + phụ đề SRT."""
import argparse, hashlib, json, re, sys, tempfile, textwrap
from pathlib import Path
from importlib.metadata import version
from filelock import FileLock, Timeout
import numpy as np
import soundfile as sf
from thu_am import RATE, Reader
from ke_chuyen import plan

ROOT = Path(__file__).resolve().parent


def read(p):
    return json.loads(p.read_text(encoding="utf-8-sig"))


def save(p, obj):
    with tempfile.NamedTemporaryFile(
        mode="w", encoding="utf-8", dir=p.parent, prefix=p.name + ".", suffix=".tmp", delete=False
    ) as f:
        tmp = Path(f.name)
        try:
            json.dump(obj, f, ensure_ascii=False, indent=1)
        except BaseException:
            f.close()
            tmp.unlink(missing_ok=True)
            raise
    try:
        tmp.replace(p)
    finally:
        tmp.unlink(missing_ok=True)


def sha(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def key(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def config(style="sieu-ngot", pacing="chuan"):
    files = [
        "thu_am.py",
        "ke_chuyen.py",
        "nhip_doc.py",
        "phat_am.py",
        "tong_hop.py",
        "hoan_thien.py",
        "lam_ro.py",
        "kiem_am.py",
        "Ngoc-Huyen-2.0.json",
        "Sac-thai.json",
        "Ke-anime-48k.wav",
    ]
    return key([31, style, pacing, [sha(ROOT / f) for f in files], [version(x) for x in ("vieneu", "onnxruntime", "sea-g2p")]])


def _srt_time(seconds):
    ms = max(0, int(round(seconds * 1000)))
    h, rem = divmod(ms, 3600000)
    m, rem = divmod(rem, 60000)
    s, ms = divmod(rem, 1000)
    return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"


def write_srt(path, rows):
    lines = []
    for row in rows:
        wrapped = "\n".join(textwrap.wrap(row["text"].strip(), width=42)) or row["text"].strip()
        lines.append(f"{row['number']}\n{_srt_time(row['start_s'])} --> {_srt_time(row['end_s'])}\n{wrapped}\n")
    path.write_text("\n".join(lines), encoding="utf-8")


def cached(cache, label):
    try:
        row = read(cache / (label + ".json"))
        if row.get("label") != label:
            return None
        h = row["hash"]
        if not re.fullmatch("[0-9a-f]{64}", h):
            return None
        wav = cache / (h + ".wav")
        info = sf.info(wav)
        if (
            info.samplerate == RATE
            and info.channels == 1
            and info.frames == row["frames"]
            and sha(wav) == h
            and 0 <= row["head"] + row["tail"] < info.frames
            and row["last_try"] >= 0
        ):
            return row
    except (KeyError, OSError, ValueError, RuntimeError, TypeError):
        pass
    return None


def create_take(reader, part, cache, label, turn):
    seed = int(label[:7], 16)
    if turn:
        from cau_duyet import repair

        w, row = repair(reader, part, seed, turn, ROOT)
    else:
        w, row = reader.render(part, seed, turn)
    tmp = cache / "en-cours.wav"
    sf.write(tmp, w, RATE, subtype="PCM_16")
    h = sha(tmp)
    tmp.replace(cache / (h + ".wav"))
    return dict(row, hash=h, text=part.text, mood=part.mood, last_try=turn, selected_try=turn, label=label)


def assemble(project, rows):
    cache = project / "doan"
    total = 0
    prev = None
    for row in rows:
        gap = max(0, round(prev["pause"] * RATE) - prev["tail"] - row["head"]) if prev else 0
        row["gap"] = int(gap)
        total += gap
        row["start_sample"] = total
        row["start_s"] = round(total / RATE, 4)
        total += row["frames"]
        row["end_s"] = round(total / RATE, 4)
        prev = row
    tag = key([(r["hash"], r["gap"]) for r in rows])[:16]
    target = project / f"giong-{tag}.wav"
    tmp = project / "ghep-tam.wav"
    with sf.SoundFile(tmp, "w", RATE, 1, format="RF64" if total * 2 + 4096 >= 2**32 else "WAV", subtype="PCM_16") as fd:
        for row in rows:
            if row["gap"]:
                fd.write(np.zeros(row["gap"], np.int16))
            audio, _ = sf.read(cache / (row["hash"] + ".wav"), dtype="int16")
            fd.write(audio)
    if sf.info(tmp).frames != total:
        raise ValueError("Thiếu mẫu khi ghép.")
    tmp.replace(target)
    srt_path = project / "phu-de.srt"
    write_srt(srt_path, rows)
    report = dict(
        audio_file=target.name,
        subtitle_file=srt_path.name,
        sha256=sha(target),
        frames=total,
        duration_s=total / RATE,
        sample_rate=RATE,
        checked=all(r.get("review") is not None for r in rows),
        review=[r["number"] for r in rows if r.get("review")] if all(r.get("review") is not None for r in rows) else None,
        passages=rows,
    )
    save(project / "bao-cao.json", report)
    return report


def run(a):
    from kiem_loi_dai import Checker

    cache = a.thu_muc / "doan"
    cache.mkdir(exist_ok=True)
    parts = plan(a.kich_ban.read_text(encoding="utf-8-sig"), read(a.tu_dien) if a.tu_dien else None, pacing=a.nhip)
    if not parts or not any(s.text.strip(". ") for s in parts):
        raise ValueError("Kịch bản chưa có lời.")
    forced = set(a.doc_lai or [])
    if forced and not (min(forced) >= 1 and max(forced) <= len(parts)):
        raise ValueError("Số đoạn cần đọc lại nằm ngoài kịch bản.")
    profile, styles = read(ROOT / "Ngoc-Huyen-2.0.json"), read(ROOT / "Sac-thai.json")
    prefix = config(style=a.phong_cach, pacing=a.nhip)
    reader = None
    check = None
    rows = []
    attempted = set()
    for i, part in enumerate(parts, 1):
        label = key([prefix, part.text, part.mood])
        row = cached(cache, label)
        action = "dùng lại"
        if row and (row.get("text"), row.get("mood")) != (part.text, part.mood):
            row = None
        if row is None:
            reader = reader or Reader(ROOT, profile, styles, style=a.phong_cach, pacing=a.nhip)
            row = create_take(reader, part, cache, label, 0)
            save(cache / (label + ".json"), row)
            action = "đọc mới"
        if not a.chi_doc:
            check = check or Checker(a.asr, a.asr_phu, a.thu_muc / "kiem-loi")
            row.update(check.assess(row, cache))
            if (i in forced or (a.sua_loi and row["review"])) and label not in attempted:
                attempted.add(label)
                reader = reader or Reader(ROOT, profile, styles, style=a.phong_cach, pacing=a.nhip)
                for _retry in range(3):
                    nxt = row["last_try"] + 1
                    alt = create_take(reader, part, cache, label, nxt)
                    alt.update(check.assess(alt, cache))
                    if alt["rank"] < row["rank"]:
                        row = alt
                    row["last_try"] = nxt
                    if not row["review"]:
                        break
                action = "đã sửa vấp" if not row["review"] else "đã thử lại"
            save(cache / (label + ".json"), row)
        else:
            row = dict(row, review=None)
        rows.append(dict(row, number=i, pause=part.pause))
        print(f"{i}/{len(parts)} {action}", file=sys.stderr, flush=True)
    report = assemble(a.thu_muc, rows)
    print(report["audio_file"], flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("kich_ban", type=Path)
    parser.add_argument("thu_muc", type=Path)
    parser.add_argument("--tu-dien", type=Path)
    parser.add_argument("--asr", default="small")
    parser.add_argument("--asr-phu")
    parser.add_argument("--chi-doc", action="store_true")
    parser.add_argument("--sua-loi", action="store_true")
    parser.add_argument("--doc-lai", type=int, nargs="+")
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
    a = parser.parse_args()
    a.thu_muc.mkdir(parents=True, exist_ok=True)
    if a.chi_doc and (a.doc_lai or a.sua_loi):
        parser.error("Đọc lại có chọn lọc cần bật kiểm lời.")
    try:
        with FileLock(str(a.thu_muc / "dang-chay.lock"), timeout=0):
            run(a)
    except Timeout:
        parser.exit(1, "Thư mục này đang được một lượt đọc khác sử dụng.\n")
    except (OSError, RuntimeError, ValueError, ImportError) as err:
        parser.exit(1, str(err) + "\n")


if __name__ == "__main__":
    main()
