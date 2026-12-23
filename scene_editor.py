"""Ground narration in visible source shots before recording the final voice."""
from __future__ import annotations

import bisect
import hashlib
import json
import math
import re
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from PIL import Image, ImageDraw
from checkpoint_utils import EDIT_VERSION
from llm_router import LLMUnavailableError, PRODUCTION_MODEL

ROLES = {"action", "reaction", "dialogue", "setting", "detail"}


PACE_VERSION = "event-hold-v1"


def _protected(row):
    return row.get("edit_role") in ("action", "reaction") or row.get("moment") in (
        "impact", "reveal", "emotion", "comedy")


def add_reaction_time(rows, base_gap=.08):
    """Only extend complete sentences that have unused, approved footage."""
    budget = min(6.0, max(0.0, 360 - sum(b["audio_dur"] + base_gap for b in rows)))
    changed = False
    for row in rows:
        row.pop("hold_extra", None)
        dur = row["audio_dur"] + base_gap
        if (not _protected(row) or not row["text"].rstrip().endswith((".", "!", "?", "…"))
                or dur >= 3.2 or budget < .2):
            continue
        spare = sum(c["end"] - c["start"] for c in row["clips"]) - dur
        extra = next((v for v in (.4, .2) if v <= min(spare - .04, budget)), 0)
        if extra:
            row["hold_extra"] = extra
            budget -= extra
            changed = True
    return changed


def _pace_clips(row, duration):
    """Reserve the key take first. Never extend beyond a verified source window.

    The renderer allocates frames proportionally to the supplied spans. When
    there is spare footage, trim the inputs to the desired on-screen lengths
    around their anchors. For scarce footage retain its existing speed budget.
    """
    clips = row["clips"]
    spans = [c["end"] - c["start"] for c in clips]
    if len(clips) < 2 or duration <= 0 or min(spans) <= 0:
        return clips
    peak = next((i for i, c in enumerate(clips) if c.get("key_shot")), None)
    if peak is None:
        peak = max(range(len(spans)), key=lambda i: (not clips[i].get("support_only"), spans[i]))
    important = _protected(row)
    main_goal = 2.25 if important else 1.45
    side_goal = 1.05 if important else .85
    keep = list(range(len(spans)))
    # Protect the marked payoff, even when it is a very brief original shot.
    # Drop excess inserts only if the others can still cover the entire line.
    total = sum(spans)
    for i in sorted(keep, key=lambda i: (not clips[i].get("support_only"), spans[i], -abs(i-peak))):
        if i == peak or total - spans[i] < duration:
            continue
        projected = spans[i] * duration / total
        crowded = duration < min(main_goal, spans[peak]) + (len(keep)-1)*side_goal
        if crowded or (projected < side_goal and (spans[i] < side_goal or clips[i].get("support_only"))):
            keep.remove(i)
            total -= spans[i]
    if total <= duration + 1e-7:
        return [clips[i] for i in keep]

    # Distribute the remaining time without starving a short, crucial impact
    # just because a less important establishing shot is much longer.
    targets = {i: min(spans[i], main_goal if i == peak else side_goal) for i in keep}
    required = sum(targets.values())
    if required > duration:
        factor = duration / required
        targets = {i: v * factor for i, v in targets.items()}
    else:
        remaining = duration - required
        while remaining > 1e-7:
            active = [i for i in keep if spans[i] - targets[i] > 1e-7]
            if not active:
                break
            weights = {i: (1.6 if important else 1.25) if i == peak else 1.0 for i in active}
            unit = remaining / sum(weights.values())
            for i in active:
                delta = min(spans[i] - targets[i], unit * weights[i])
                targets[i] += delta
                remaining -= delta

    result = []
    for i in keep:
        c = clips[i]
        focus = c["focus"]
        if not c["start"] <= focus <= c["end"]:
            raise ValueError("Điểm nhấn nằm ngoài cảnh đã chọn.")
        # Leave room after the hit, glance or punchline to see its result.
        lead = .43 if row["edit_role"] == "action" else .34 if important else .5
        take = targets[i]
        left = max(c["start"], min(focus - lead*take, c["end"] - take))
        result.append({**c, "start": left, "end": min(c["end"], left+take)})
    return result


def pace_sequence(sb):
    """Use the exact cumulative frame boundaries of the 30 fps renderer."""
    beats = sb["beats"]
    cursor = 0
    for i, row in enumerate(beats):
        stop = round(30 * (beats[i+1]["audio_start"] if i+1 < len(beats) else sb["audio_duration"]))
        row["clips"] = _pace_clips(row, (stop-cursor)/30)
        cursor = stop
    sb["pace_version"] = PACE_VERSION


def _event_bounds(bounds):
    # A fast pan or a chain of impacts can generate a cut every few frames.
    # Present consecutive short fragments as ONE selectable sequence. Never
    # bridge source clips or a rejected row after the model has made its picks.
    out = [bounds[0]]
    for i, point in enumerate(bounds[1:-1], 1):
        if point - out[-1] < 1.45 and point - bounds[i-1] < .76 and bounds[i+1] - point < .76:
            continue
        out.append(point)
    out.append(bounds[-1])
    return out


def camera_cuts(source: Path) -> list[float]:
    result = subprocess.run([
        "ffmpeg", "-hide_banner", "-nostats", "-loglevel", "info", "-i", str(source),
        "-an", "-sn", "-vf", r"scale=160:-2,select=gt(scene\,0.07),showinfo",
        "-fps_mode", "vfr", "-f", "null", "-",
    ], capture_output=True, text=True, timeout=900)
    if result.returncode:
        raise RuntimeError(f"Không dò được điểm chuyển cảnh: {result.stderr[-400:]}")
    return sorted({float(v) for v in re.findall(r"pts_time:([\d.]+)", result.stderr)})


def candidate_windows(clips, cuts, max_rows=12):
    windows = []
    for clip in clips:
        start, end = clip["start"], clip["end"]
        bounds = [start, *cuts[bisect.bisect_right(cuts, start):bisect.bisect_left(cuts, end)], end]
        bounds = _event_bounds(bounds)
        for lo, hi in zip(bounds, bounds[1:]):
            # Leave one frame of headroom at each edge of a detected camera change.
            lo, hi = lo + 0.05, hi - 0.05
            if hi - lo < 0.30:
                continue
            count = math.ceil((hi - lo) / 7)
            for i in range(count):
                windows.append((round(lo + (hi-lo)*i/count, 3), round(lo + (hi-lo)*(i+1)/count, 3)))
    if len(windows) > max_rows:
        windows = [windows[round(i*(len(windows)-1)/(max_rows-1))] for i in range(max_rows)]
    return windows


def narration_phrases(text):
    # Keep the wording and punctuation. Short clauses stay with their sentence.
    units = re.split(r"(?<=[.!?…])\s+|\s+(?=(?:nhưng rồi|đúng lúc ấy|ngay sau đó|cùng lúc đó)\b)",
                     text.strip(), flags=re.IGNORECASE)
    phrases = []
    for unit in units:
        parts = re.split(r"(?<=[,;:])\s+|\s+(?=(?:nhưng rồi|đúng lúc ấy|ngay sau đó)\b)", unit) if len(unit.split()) > 22 else [unit]
        joined = ""
        for part in parts:
            if joined and len(joined.split()) >= 8 and len((joined + " " + part).split()) > 18:
                phrases.append(joined)
                joined = ""
            joined = (joined + " " + part).strip()
        if joined:
            phrases.append(joined)
    return phrases


def nearby_clips(sb, index, seconds=7):
    """Use unassigned frames around a draft range, without borrowing the next event."""
    beats = sb["beats"]
    beat = beats[index]
    ranges = sorted((c["start"], c["end"]) for c in beat["clips"])
    lo, hi = 0.0, float(sb["source_duration"])
    if not beat.get("flashback"):
        before = (b for b in reversed(beats[:index]) if not b.get("flashback") and b["clips"])
        after = (b for b in beats[index+1:] if not b.get("flashback") and b["clips"])
        prev, following = next(before, None), next(after, None)
        if prev:
            lo = (prev["clips"][-1]["end"] + ranges[0][0]) / 2
        if following:
            hi = (following["clips"][0]["start"] + ranges[-1][1]) / 2
    enlarged = []
    for i, (a,b) in enumerate(ranges):
        left = max(lo, a-seconds, (ranges[i-1][1]+a)/2 if i else lo)
        right = min(hi, b+seconds, (b+ranges[i+1][0])/2 if i+1 < len(ranges) else hi)
        for x,y in sb.get("blackouts", []):
            if y <= a:
                left = max(left,y)
            elif x >= b:
                right = min(right,x)
        enlarged.append({"start": left, "end": right})
    return enlarged


def evidence_sheet(source, windows, beat_no, folder, pool):
    if not windows:
        raise ValueError(f"Đoạn {beat_no} không có cảnh nguồn dùng được.")
    width, height = 224, 126
    canvas = Image.new("RGB", (width*3, (height+20)*len(windows)), "#15171a")
    draw = ImageDraw.Draw(canvas)

    def frame(t):
        path = folder / f"frame_{round(t*1000)}.jpg"
        if not path.is_file():
            subprocess.run(["ffmpeg", "-nostdin", "-y", "-loglevel", "error", "-ss", f"{t:.3f}", "-i", str(source),
                            "-map", "0:v:0", "-an", "-sn", "-frames:v", "1", "-vf",
                            f"scale={width}:{height}:force_original_aspect_ratio=decrease,pad={width}:{height}:(ow-iw)/2:(oh-ih)/2",
                            "-threads", "1", str(path)], check=True, timeout=40)
        with Image.open(path) as image:
            return image.convert("RGB")

    times = [a+(b-a)*fraction for a,b in windows for fraction in (0.16, 0.50, 0.84)]
    for n, image in enumerate(pool.map(frame, times)):
        row, col = divmod(n, 3)
        y = row*(height+20)
        canvas.paste(image, (col*width, y+20))
        if col == 0:
            a,b = windows[row]
            draw.text((4,y+2), f"B{beat_no} / {row+1}    {a:.2f} - {b:.2f} s", fill="white")
    path = folder / f"beat_{beat_no}.jpg"
    canvas.save(path, quality=86)
    return path


def _continuous_picks(decision):
    """Several snapshots on one camera take are evidence for one continuous shot."""
    picks = decision.get("shots")
    if not isinstance(picks, list):
        raise ValueError("Danh sách cảnh không hợp lệ.")
    groups = []
    for pick in picks:
        if not isinstance(pick, dict) or type(pick.get("row")) is not int:
            raise ValueError("Mã cảnh không hợp lệ.")
        if pick.get("focus") not in ("early", "middle", "late"):
            raise ValueError("Thiếu thời điểm hành động.")
        if groups and groups[-1][0]["row"] == pick["row"]:
            groups[-1].append(pick)
        else:
            groups.append([pick])
    result = []
    for group in groups:
        labels = {p["focus"] for p in group}
        focus = ("middle" if "middle" in labels or len(labels) > 1 else group[0]["focus"])
        result.append({"row":group[0]["row"], "focus":focus})
    return result


def _fit_phrases(beat, phrases, decisions, windows, timed, context=False):
    """Find the best forward-only cut points across a beat, in source seconds.

    Each phrase has its own set of approved shots. A cut may skip unrelated
    shots, split a long take, or share it with the next phrase, never rewind it.
    """
    states = {-1.0: (0.0, [])}
    for phrase, decision in zip(phrases, decisions):
        key = decision["id"]
        primary = {s["row"]: s["focus"] for s in decision["shots"]}
        support = {i for i in decision.get("support", []) if type(i) is int and 1 <= i <= len(windows)}
        # Context comes only from the original validated storyboard, never
        # unselected footage added by the search expansion.
        allowed = set(primary) | support
        if context:
            allowed.update(i for i, (a,b) in enumerate(windows, 1)
                           if any(c["start"] <= a and b <= c["end"] for c in beat["clips"]))
        dur = timed[key]["audio_dur"] + 0.10
        minimum = dur * 0.74
        if not allowed:
            raise ValueError(f"{key}: thiếu hình cho «{phrase}».")
        # Source intervals can be discontinuous. Enumerate possible starts and
        # ends on a compressed timeline that contains eligible intervals only.
        strips, cursor = [], 0.0
        for i in sorted(allowed):
            a, b = windows[i-1]
            focus = a + (b-a)*{"early": .16, "middle": .50, "late": .84}[primary.get(i,"middle")]
            strips.append((cursor, cursor+b-a, a, i, focus))
            cursor += b-a
        prev = sorted(states.items())
        prior = None
        j = 0
        states = {}
        for off, limit, start, _, _ in strips:
            # Include both ends and focus-aligned positions even on a short shot.
            offsets = {off + k*.10 for k in range(math.ceil((limit-off)/.10))}
            offsets.update(max(off, limit-dur*r) for r in (1, .9, .74))
            for x in sorted(offsets):
                begin = start + x-off
                while j < len(prev) and prev[j][0] <= begin + 1e-7:
                    if prior is None or prev[j][1][0] > prior[0]:
                        prior = prev[j][1]
                    j += 1
                if prior is None or cursor-x < minimum-1e-7:
                    continue
                for length in (dur, dur*.90, minimum):
                    end = min(cursor, x+length)
                    clips = []
                    hit = set()
                    fallback = False
                    score = prior[0] - 3*(1-(end-x)/dur)
                    for p, q, a, i, focus in strips:
                        lo, hi = max(x,p), min(end,q)
                        if hi-lo < 1e-6:
                            continue
                        left, right = a+(lo-p), a+(hi-p)
                        key_shot = i in primary and decision.get("key_row") == i
                        if i in primary:
                            hit.add(i)
                            if key_shot:
                                score += 8 if left <= focus <= right else -8
                                score += 2*min(hi-lo, 2.25)
                            score += 5*(hi-lo)/dur + (1.5 if left <= focus <= right else 0)
                            score -= abs((left+right)*.5-focus)*.20
                        elif i not in support:
                            fallback = True
                            score -= 3*(hi-lo)/dur
                        if hi-lo < min(.40, minimum*.6) and not key_shot:
                            score -= 5
                        piece = {"start": left, "end": right, "focus": max(left,min(right,focus))}
                        if key_shot:
                            piece["key_shot"] = True
                        elif i not in primary:
                            piece["support_only"] = True
                        clips.append(piece)
                    if decision.get("key_row") in primary and not any(c.get("key_shot") for c in clips):
                        continue
                    if not clips or (not hit and not context):
                        continue
                    if len(clips) > 1 and any(c["end"] - c["start"] < .15 for c in clips):
                        continue
                    score -= 2*len(primary.keys()-hit) + .35*len(clips)
                    if not hit:
                        score -= 12
                    last = clips[-1]["end"]
                    if last not in states or states[last][0] < score:
                        note = decision["visible"].strip() if hit else ""
                        if fallback or not hit:
                            note = "Cần duyệt cảnh bổ trợ theo phân đoạn gốc. " + note
                        row = {**beat, "text":phrase, "phrase_id":key, "clips":clips,
                               "moment":decision.get("moment"), "edit_role":decision["role"], "visual_evidence":note.strip(),
                               "match_method":"context" if fallback or not hit else "refit"}
                        states[last] = (score, prior[1]+[row])
        if not states:
            raise ValueError(f"{key}: cần thêm góc quay cùng sự kiện cho {dur:.2f}s lời.")
    return max(states.values(), key=lambda s:s[0])[1]


def decode_edit(response, entries, timed, *, context=False):
    expected = [f"{n}.{i}" for n, beat, phrases, windows in entries for i in range(1, len(phrases)+1)]
    indexed = _index_rows(response, entries)
    missing = [key for key in expected if key not in indexed]
    if missing:
        raise ValueError("Thiếu hoặc sai dữ liệu cho cụm lời " + ", ".join(missing))
    decisions = [indexed[k] for k in expected]
    result = []
    pos = 0
    for entry in entries:
        n, beat, phrases, windows = entry
        rows = decisions[pos:pos+len(phrases)]
        pos += len(phrases)
        try:
            result.extend(_direct_edit(rows, entry, timed))
        except ValueError:
            result.extend(_fit_phrases(beat, phrases, rows, windows, timed, context))
    return result


def _direct_edit(decisions, entry, timed):
    n, beat, phrases, windows = entry
    decisions = [{**d, "shots": _continuous_picks(d)} for d in decisions]
    result = []
    pos = 0
    used_end = -1.0
    # Allocate the full take when selected once. Split a shared take at the
    # midpoint of successive visible action anchors instead of asking a
    # language model to calculate half-clip durations.
    anchors = {}
    for decision in decisions[pos:pos+len(phrases)]:
        for choice in decision.get("shots") or []:
            if not isinstance(choice, dict) or type(choice.get("row")) is not int:
                raise ValueError("Mã cảnh không hợp lệ.")
            point = {"early": 0.16, "middle": 0.50, "late": 0.84}.get(str(choice.get("focus")))
            if point is None:
                raise ValueError("Thiếu thời điểm hành động.")
            seq = anchors.setdefault(choice["row"], [])
            if seq and point <= seq[-1]:
                raise ValueError(f"{decision['id']}: cảnh dùng lại cần có hành động tiếp theo ở mốc muộn hơn.")
            seq.append(point)
    for phrase in phrases:
        row = decisions[pos]
        pos += 1
        picks = row.get("shots")
        role = row.get("role")
        if not isinstance(role, str) or role not in ROLES or not isinstance(picks, list) or not picks:
            raise ValueError(f"{row['id']}: chưa xác định được cảnh khớp với «{phrase}».")
        clips = []
        for pick in picks:
            if not isinstance(pick, dict) or type(pick.get("row")) is not int or not 1 <= pick["row"] <= len(windows):
                raise ValueError(f"{row['id']}: mã cảnh không có trong bảng.")
            a,b = windows[pick["row"]-1]
            fractions = anchors[pick["row"]]
            fraction = {"early":0.16,"middle":0.5,"late":0.84}[pick["focus"]]
            k = fractions.index(fraction)
            span = b-a
            focus = a + span*fraction
            left = a if k == 0 else a + span*(fractions[k-1] + fraction)/2
            right = b if k == len(fractions)-1 else a + span*(fraction + fractions[k+1])/2
            a, b = left, right
            if a < used_end - 0.001 and not beat.get("is_intro"):
                raise ValueError(f"{row['id']}: chọn lại đúng thứ tự, tránh dùng trùng hình.")
            if any(a < c["end"] and b > c["start"] for c in clips):
                raise ValueError(f"{row['id']}: dùng trùng cảnh.")
            used_end = b
            clips.append({"start": a, "end": b, "focus": focus})
            if row.get("key_row") == pick["row"]:
                clips[-1]["key_shot"] = True
        duration = timed[row["id"]]["audio_dur"]
        if sum(c["end"]-c["start"] for c in clips) < (duration + 0.10) * 0.74:
            available = sum(c["end"]-c["start"] for c in clips)
            raise ValueError(f"{row['id']}: chỉ chọn {available:.2f}s hình cho {duration:.2f}s lời, bổ sung hàng liên quan.")
        evidence = row.get("visible")
        if not isinstance(evidence, str) or not evidence.strip():
            raise ValueError(f"{row['id']}: thiếu mô tả bằng chứng trên hình.")
        result.append({**beat, "text": phrase, "clips": clips, "edit_role": role,
                       "moment": row.get("moment"), "visual_evidence": evidence.strip(), "phrase_id": row["id"]})
    return result


def _index_rows(response, entries):
    """Join using stable IDs. Never align a partial or shuffled array by position."""
    if isinstance(response, dict):
        response = response.get("edits", [response])
    if not isinstance(response, list):
        return {}
    limits = {f"{n}.{i}": len(windows) for n, _, phrases, windows in entries
              for i in range(1, len(phrases)+1)}
    valid, conflicts = {}, set()
    for row in response:
        if not isinstance(row, dict):
            continue
        key = str(row.get("id", "")).strip()
        if key not in limits or not isinstance(row.get("role"), str) or row["role"] not in ROLES:
            continue
        if not isinstance(row.get("visible"), str) or not row["visible"].strip():
            continue
        try:
            picks = _continuous_picks(row)
        except ValueError:
            continue
        if not picks or any(not 1 <= p["row"] <= limits[key] for p in picks):
            continue
        if key in valid and valid[key]["shots"] != picks:
            conflicts.add(key)
        peak = row.get("key_row")
        if type(peak) is not int or peak not in {p["row"] for p in picks}:
            peak = None
        valid[key] = {**row, "id": key, "shots": picks, "key_row": peak,
                      "support": row["support"] if isinstance(row.get("support"), list) else []}
    return {key:row for key,row in valid.items() if key not in conflicts}


def _keys(entry):
    n, _, phrases, _ = entry
    return [f"{n}.{i}" for i in range(1, len(phrases)+1)]


def _merge_spans(clips, blackouts=None):
    """Normalize sorted clips into non-overlapping spans, subtracting any OP/ED blackouts."""
    bl = sorted((float(a), float(b)) for a, b in (blackouts or []) if float(b) > float(a))
    raw = []
    for c in sorted(clips, key=lambda x: float(x["start"])):
        lo, hi = float(c["start"]), float(c["end"])
        if hi <= lo:
            continue
        if raw and lo <= raw[-1][1] + 0.05:
            raw[-1] = (raw[-1][0], max(raw[-1][1], hi))
        else:
            raw.append((lo, hi))
    out = []
    for lo, hi in raw:
        segs = [(lo, hi)]
        for ba, bb in bl:
            nxt = []
            for s, e in segs:
                if bb <= s or ba >= e:
                    nxt.append((s, e))
                else:
                    if s < ba:
                        nxt.append((s, ba))
                    if bb < e:
                        nxt.append((bb, e))
            segs = nxt
        for s, e in segs:
            if e - s > 0.25:
                out.append((round(s, 3), round(e, 3)))
    return out


def _available_event_spans(sb, n: int, beat: dict, min_lo: float = 0.0) -> list[tuple[float, float]]:
    """Compute all clean, unused, non-blackout footage inside beat n's event boundary."""
    blackouts = sb.get("blackouts", []) if sb else []
    is_fb = bool(beat.get("flashback") or beat.get("is_intro"))
    floor_lo = 0.0 if is_fb else max(0.0, float(min_lo))
    if sb is not None and 1 <= n <= len(sb.get("beats") or []):
        beats = sb.get("beats") or []
        src_dur = float(sb.get("source_duration") or 0.0)
        lo, hi = floor_lo, max(src_dur - 1.0, 0.0)
        if not is_fb:
            prev = next((b for b in reversed(beats[:n - 1]) if not b.get("flashback") and not b.get("is_intro") and b.get("clips")), None)
            nxt = next((b for b in beats[n:] if not b.get("flashback") and not b.get("is_intro") and b.get("clips")), None)
            if prev:
                lo = max(lo, max(float(c["end"]) for c in prev["clips"]) + 0.05)
            if nxt:
                hi = min(hi, min(float(c["start"]) for c in nxt["clips"]) - 0.05)
        # Never jump across an OP/ED blackout into another act or post-ED preview!
        if beat.get("clips"):
            c_lo = min(float(c["start"]) for c in beat["clips"])
            c_hi = max(float(c["end"]) for c in beat["clips"])
            for bx, by in blackouts:
                bx, by = float(bx), float(by)
                if by <= c_lo:
                    lo = max(lo, by)
                elif bx >= c_hi:
                    hi = min(hi, bx)
        if hi - lo > 0.4:
            spans = _merge_spans([{"start": lo, "end": hi}], blackouts)
            if spans:
                return spans
    clamped = [
        {"start": max(floor_lo, float(c["start"])), "end": float(c["end"])}
        for c in (beat.get("clips") or []) if float(c["end"]) > max(floor_lo, float(c["start"])) + 0.25
    ]
    return _merge_spans(clamped, blackouts)


def _rescue_nearby(sb, entry, timed, min_lo: float = 0.0):
    """Last-resort recovery for a beat whose own clips are slightly shorter than its TTS voiceover.
    Expands ONLY into unused non-blackout footage between neighboring beats (never crosses neighbors).
    """
    n, beat, phrases, _ = entry
    rows = [dict(id=k, shots=[], visible="", role="setting") for k in _keys(entry)]
    blackouts = sb.get("blackouts", []) if sb else []
    is_fb = bool(beat.get("flashback") or beat.get("is_intro"))
    floor_lo = 0.0 if is_fb else max(0.0, float(min_lo))
    # Tier 1: nearby_clips expansion (respects midpoints to prev/next beats and blackouts)
    if sb is not None and 1 <= n <= len(sb.get("beats") or []):
        for pad_s in (14, 28):
            try:
                expanded = nearby_clips(sb, n - 1, seconds=pad_s)
                clamped = [
                    {"start": max(floor_lo, float(c["start"])), "end": float(c["end"])}
                    for c in expanded if float(c["end"]) > max(floor_lo, float(c["start"])) + 0.25
                ]
                spans = _merge_spans(clamped, blackouts)
                if spans:
                    b_copy = {**beat, "clips": [{"start": a, "end": b} for a, b in spans]}
                    return _fit_phrases(b_copy, phrases, rows, spans, timed, context=True)
            except ValueError:
                pass
        # Tier 2: full unused gap between previous beat end and next beat start (still zero-repeat!)
        spans = _available_event_spans(sb, n, beat, min_lo=floor_lo)
        if spans:
            b_copy = {**beat, "clips": [{"start": a, "end": b} for a, b in spans]}
            return _fit_phrases(b_copy, phrases, rows, spans, timed, context=True)
    raise ValueError(f"Đoạn {n} không đủ hình liền kề ngoài OP/ED để bù thời lượng lời.")


def _review_only(entry, timed):
    """Retain the approved beat when cut detection removed too much footage."""
    n, beat, phrases, _ = entry
    # A whole camera take can contain several cuts. Do not cross the validated
    # storyboard boundaries or insert material from the next beat or blackout.
    spans = []
    for c in sorted(beat["clips"], key=lambda c: c["start"]):
        lo = max(float(c["start"]), spans[-1][1] if spans else 0)
        hi = float(c["end"])
        if hi-lo > .25:
            spans.append((lo,hi))
    rows = [dict(id=k, shots=[], visible="", role="setting") for k in _keys(entry)]
    return _fit_phrases(beat, phrases, rows, spans, timed, context=True)


def _source_rows(sb, index, cuts, timed):
    beat = sb["beats"][index]
    windows = candidate_windows(beat["clips"], cuts, max_rows=20)
    required = sum(timed[f"{index+1}.{i}"]["audio_dur"]+.10
                   for i,_ in enumerate(narration_phrases(beat["text"]),1))
    if sum(b-a for a,b in windows) < required * .80:
        # Show neighbouring unused footage to the model only when needed.
        # Keep original IDs stable across retries. Never use it as a fallback.
        extra = []
        for (a,b), wide in zip(sorted((c["start"],c["end"]) for c in beat["clips"]),
                              nearby_clips(sb,index)):
            if wide["start"] < a:
                extra.append({"start":wide["start"],"end":a})
            if wide["end"] > b:
                extra.append({"start":b,"end":wide["end"]})
        windows = sorted(windows + candidate_windows(extra, cuts, max_rows=6))
    return windows


def _expanded_event_windows(sb, n: int, beat: dict, cuts: list[float], min_lo: float = 0.0) -> list[tuple[float, float]]:
    """Build clean camera-cut windows across unused non-blackout footage in beat n's same-event boundary."""
    spans = _available_event_spans(sb, n, beat, min_lo=min_lo)
    if not spans:
        return []
    clips = [{"start": a, "end": b} for a, b in spans]
    wins = candidate_windows(clips, cuts or [], max_rows=14)
    return wins or [(round(a, 3), round(b, 3)) for a, b in spans if b - a >= 0.65]


def _timed_dialogue(subs, windows, phrases, keys, budget=1100):
    """Map subtitle timestamps to numbered rows. Lexical hits never approve a cut."""
    def grams(text):
        words = re.findall(r"[^\W_]+", text.casefold())
        return set(zip(words, words[1:]))

    lines, matches = [], []
    for sub in subs:
        start = float(sub["start"])
        end = float(sub.get("end", start + 1))
        ids = [i for i, (a, b) in enumerate(windows, 1) if start < b and end > a]
        text = " ".join(str(sub["text"]).split())
        if not ids or not text:
            continue
        label = ",".join(map(str, ids))
        lines.append(f"[{label}] {text}")
        matches.append((ids, grams(text)))
    hints = []
    for key, phrase in zip(keys, phrases):
        terms = grams(phrase)
        # At least two matching word pairs in an unambiguous source row.
        scores = [len(terms & words) for _, words in matches]
        best = max(scores, default=0)
        if best >= 2 and scores.count(best) == 1:
            ids = matches[scores.index(best)][0]
            if len(ids) == 1:
                hints.append(f"{key}→{ids[0]}")
    note = ("Trùng lời (vẫn phải kiểm tra hình) " + ", ".join(hints) + "\n") if hints else ""
    return (note + "Thoại [hàng] " + " ".join(lines))[:budget]


class _SceneProgress:
    """Small, revalidated per-beat decisions, portable across ephemeral runners."""
    def __init__(self, path, signature):
        self.path = path
        self.signature = signature
        self.rows = {}
        try:
            saved = json.loads(path.read_text(encoding="utf-8"))
            if (isinstance(saved, dict) and saved.get("signature") == signature
                    and isinstance(saved.get("rows"), dict)):
                self.rows = saved["rows"]
        except (OSError, ValueError):
            pass

    @staticmethod
    def key(entry, timed):
        payload = [entry, {k: timed[k]["audio_dur"] for k in _keys(entry)}]
        return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()

    def restore(self, entry, timed):
        records = self.rows.get(self.key(entry, timed))
        if isinstance(records, list):
            try:
                return decode_edit({"edits": records}, [entry], timed)
            except (ValueError, TypeError, KeyError, IndexError, AttributeError, OverflowError):
                pass
        return None

    def save(self, entry, timed, records):
        self.rows[self.key(entry, timed)] = records
        tmp = self.path.with_suffix(".json.tmp")
        try:
            tmp.write_text(json.dumps({"signature": self.signature, "rows": self.rows},
                                      ensure_ascii=False), encoding="utf-8")
            tmp.replace(self.path)
        except OSError as exc:
            print(f"[SCENE_RESUME] Không lưu được tiến độ ({type(exc).__name__})", flush=True)


def _choose_batch(router, entries, source, folder, pool, subs, timed, prompt, *, sb=None, min_lo: float = 0.0, resynth_beat=None, cuts=None, memo=None):
    """Commit good beats once. Ask for missing IDs only, keeping the same row numbers."""
    rows, finished, problems, sheets = {}, {}, {}, {}
    provider = "storyboard"
    if memo is not None:
        for entry in entries:
            cached = memo.restore(entry, timed)
            if cached:
                finished[entry[0]] = cached
        if finished:
            provider = "scene_progress"
            print(f"[SCENE_RESUME] Khôi phục {len(finished)}/{len(entries)} đoạn đã khớp.", flush=True)
    for attempt in range(3):
        pending = [e for e in entries if e[0] not in finished and e[3]]
        if not pending:
            break
        notes, images, requested = [], [], set()
        for entry in pending:
            n, beat, phrases, windows = entry
            if n not in sheets:
                sheets[n] = evidence_sheet(source, windows, n, folder, pool)
            images.append(sheets[n])
            keys = _keys(entry)
            missing = [k for k in keys if k not in rows]
            wanted = missing or keys
            requested.update(wanted)
            lines = [f"{k} ({timed[k]['audio_dur']:.2f}s): {p}" for k,p in zip(keys,phrases)]
            dialogue = _timed_dialogue(subs, windows, phrases, keys)
            durations = ", ".join(f"{i}={b-a:.2f}s" for i,(a,b) in enumerate(windows,1))
            notes.append(f"B{n} — thời lượng từng hàng: {durations}\n" + "\n".join(lines)
                         + "\n" + dialogue
                         + "\n" + problems.get(n,"") + "\nChỉ trả các mã " + ", ".join(wanted))
        raw, provider = router.generate_json(prompt+"\n\n".join(notes), images=images, high_iq=True)
        incoming = _index_rows(raw,pending)
        rows.update({k:v for k,v in incoming.items() if k in requested})
        for entry in pending:
            n, beat, phrases, windows = entry
            keys = _keys(entry)
            missing = [k for k in keys if k not in rows]
            if missing:
                problems[n] = "Thiếu mã hoặc sai dữ liệu cho " + ", ".join(missing)
                continue
            try:
                records = [rows[k] for k in keys]
                finished[n] = decode_edit({"edits": records}, [entry], timed)
                if memo is not None:
                    memo.save(entry, timed, records)
            except ValueError as exc:
                problems[n] = str(exc)
        print(f"[SCENE_IDS] Lần {attempt+1}: nhận {len(requested & incoming.keys())}/{len(requested)} mã,"
              f" đã khớp {len(finished)}/{len(entries)} đoạn.", flush=True)
        if len(finished) == len(entries):
            break
    running_lo = float(min_lo)
    for entry in entries:
        n, beat, phrases, windows = entry
        is_fb = bool(beat.get("flashback") or beat.get("is_intro"))
        if n in finished:
            if not is_fb:
                ends = [float(c["end"]) for b in finished[n] for c in b.get("clips") or []]
                if ends:
                    running_lo = max(running_lo, max(ends) + 0.05)
            continue
        ordered = [rows.get(k,dict(id=k, shots=[], visible="", role="setting")) for k in _keys(entry)]
        candidate = None
        try:
            candidate = _fit_phrases(beat, phrases, ordered, windows, timed, context=True)
            if (sb is not None and source is not None and Path(source).is_file()
                    and any(row.get("match_method") == "context" for row in candidate)):
                raise ValueError("Hình bổ trợ chưa được xác minh, cần tìm thêm góc cùng sự kiện.")
            finished[n] = candidate
        except ValueError as exc:
            rescued = False
            # Tier 1: Search expanded same-event angles (unused non-blackout footage inside beat n's event)
            # and re-verify visually with the model for character, action, object & result BEFORE any fallback!
            exp_sheet_path = sheets.get(n)
            if sb is not None and source is not None and Path(source).is_file():
                exp_wins = _expanded_event_windows(sb, n, beat, cuts or [], min_lo=running_lo)
                if exp_wins and sum(b - a for a, b in exp_wins) > sum(b - a for a, b in windows) + 0.5:
                    try:
                        exp_sheet_path = evidence_sheet(source, exp_wins, f"{n}_exp", folder, pool)
                        exp_entry = (n, {**beat, "clips": [{"start": a, "end": b} for a, b in exp_wins]}, phrases, exp_wins)
                        keys = _keys(exp_entry)
                        lines = [f"{k} ({timed[k]['audio_dur']:.2f}s): {p}" for k, p in zip(keys, phrases)]
                        dialogue = _timed_dialogue(subs, exp_wins, phrases, keys)
                        durations = ", ".join(f"{i}={b-a:.2f}s" for i, (a, b) in enumerate(exp_wins, 1))
                        exp_note = (
                            f"B{n} (MỞ RỘNG GÓC QUAY CÙNG SỰ KIỆN) — thời lượng từng hàng: {durations}\n"
                            + "\n".join(lines)
                            + "\n" + dialogue
                            + f"\nLỗi trước đó: {problems.get(n) or exc}\n"
                            + "Hãy chọn đủ góc quay cùng sự kiện (đúng nhân vật, hành động, đồ vật, địa điểm, thứ tự thời gian) "
                            + "và ghi đủ support cho các mã: " + ", ".join(keys)
                        )
                        raw_exp, provider = router.generate_json(prompt + exp_note, images=[exp_sheet_path], high_iq=True)
                        inc_exp = _index_rows(raw_exp, [exp_entry])
                        if all(k in inc_exp for k in keys):
                            fitted_exp = decode_edit({"edits": [inc_exp[k] for k in keys]}, [exp_entry], timed)
                            for f_row in fitted_exp:
                                f_row["match_method"] = "expanded_vision"
                            finished[n] = fitted_exp
                            print(
                                f"[SCENE_EXPAND] Đoạn {n}: đã chọn thêm góc quay sau khi kiểm tra hình ({len(exp_wins)} hàng).",
                                flush=True,
                            )
                            rescued = True
                    except LLMUnavailableError:
                        raise
                    except Exception:
                        pass

            # Tier 2: Strict validated storyboard / unused same-event gap (never crosses neighbors or OP/ED)
            error = exc
            if not rescued:
                try:
                    finished[n] = candidate or _review_only(entry, timed)
                    rescued = True
                except ValueError as err_rev:
                    error = err_rev
                    if sb is not None:
                        try:
                            finished[n] = _rescue_nearby(sb, entry, timed, min_lo=running_lo)
                            print(f"[SCENE_RESCUE] Đoạn {n}: đã tự mở rộng cảnh liền kề an toàn (không trùng/không OP-ED).", flush=True)
                            rescued = True
                        except ValueError:
                            pass

            # Tier 3 (4/11 beat 20.1 & Firefly 26.4 regression recovery): when real non-blackout footage
            # in this event is physically shorter than spoken audio, tighten/rewrite ONLY this beat grounded
            # in visual evidence + dialogue, re-synthesize ONLY this beat's voice, and re-fit strictly!
            if not rescued and resynth_beat is not None:
                avail_spans = _available_event_spans(sb, n, beat, min_lo=running_lo)
                avail_sec = sum(b - a for a, b in avail_spans)
                if avail_spans and avail_sec >= 1.5:
                    target_speech_sec = max(1.4, avail_sec / 0.86 - 0.12)
                    max_words = max(6, int(target_speech_sec * 3.5))
                    try:
                        res = resynth_beat(n, beat, avail_spans, target_speech_sec, max_words, subs, evidence_img=exp_sheet_path)
                    except TypeError:
                        res = resynth_beat(n, beat, avail_spans, target_speech_sec, max_words, subs)
                    if res:
                        new_phrases, new_timed_rows = res
                        if new_phrases and new_timed_rows:
                            for k in [k for k in list(timed.keys()) if k.startswith(f"{n}.")]:
                                del timed[k]
                            for row_t in new_timed_rows:
                                timed[row_t["phrase_id"]] = row_t
                            new_rows = [
                                dict(id=row_t["phrase_id"], shots=[], visible="Cảnh đã rút gọn lời khớp đúng bằng chứng hình nguồn.", role="action")
                                for row_t in new_timed_rows
                            ]
                            b_tight = {
                                **beat,
                                "text": " ".join(new_phrases),
                                "clips": [{"start": a, "end": b} for a, b in avail_spans],
                                "beat_rewritten_for_footage": True,
                            }
                            fitted = _fit_phrases(b_tight, new_phrases, new_rows, avail_spans, timed, context=True)
                            for f_row in fitted:
                                f_row["beat_rewritten_for_footage"] = True
                                f_row["match_method"] = "tightened_evidence"
                            finished[n] = fitted
                            print(
                                f"[SCENE_TIGHTEN] Đoạn {n}: nguồn sạch chỉ có {avail_sec:.2f}s -> "
                                f"đã rút gọn & đọc lại riêng đoạn {n} ({len(new_phrases)} cụm, cần xác nhận lại hình).",
                                flush=True,
                            )
                            rescued = True
            if not rescued:
                raise ValueError(f"Không thể ghép lời với hình nguồn ở đoạn {n}: {error}") from exc
        if not is_fb:
            ends = [float(c["end"]) for b in finished[n] for c in b.get("clips") or []]
            if ends:
                running_lo = max(running_lo, max(ends) + 0.05)
    return [b for n, *_ in entries for b in finished[n]], provider


def _verify_rescue_shots(chosen, router, source, folder, pool, subs):
    """Check the exact images of uncertain inserts or re-voiced lines before rendering."""
    pending = [b for b in chosen if b.get("match_method") in ("context", "tightened_evidence")]
    if not pending:
        return chosen
    approved = {}
    for start in range(0, len(pending), 4):
        batch = pending[start:start+4]
        notes, sheets = [], []
        for b in batch:
            key = b["phrase_id"]
            windows = [(c["start"], c["end"]) for c in b["clips"]]
            sheets.append(evidence_sheet(source, windows, key, folder, pool))
            dialogue = _timed_dialogue(subs, windows, [b["text"]], [key])
            notes.append(f"B{key} ({len(windows)} hàng), lời kể: {b['text']}\n{dialogue}")
        prompt = """Kiểm tra từng hàng hình cho đúng mã B. Mỗi hàng là một cảnh thực sự sắp dùng,
gồm ba ảnh theo thứ tự thời gian. Chỉ đánh dấu matches=true nếu mọi hàng đều thuộc đúng sự kiện,
đúng nhân vật, hành động và kết quả được kể. Cảnh phụ phải nối tiếp trực tiếp động tác hoặc phản ứng.
Không suy từ lời thoại thay cho hình. Nếu thiếu hình, sai thứ tự, mờ, khác sự việc hay không chắc, trả false.
Ghi visible là chi tiết cụ thể mắt thấy, không chép lại câu kể. rows phải liệt kê các hàng đã kiểm tra từ 1.
key_row là hàng quan trọng nhất. focus là early/middle/late. role là action/reaction/dialogue/setting/detail.
moment là impact/reveal/emotion/comedy/normal. Trả JSON theo mẫu, giữ nguyên mã từng cụm:
{"checks":[{"id":"1.1","matches":true,"rows":[1,2],"visible":"...","key_row":2,"focus":"middle","role":"action","moment":"impact"}]}
""" + "\n".join(notes)
        raw, _ = router.generate_json(prompt, images=sheets, high_iq=True)
        checks = raw.get("checks") if isinstance(raw, dict) else None
        if not isinstance(checks, list) or len(checks) != len(batch):
            checks = []
        for b in batch:
            key = b["phrase_id"]
            records = [r for r in checks if isinstance(r, dict) and r.get("id") == key]
            check = records[0] if len(records) == 1 else {}
            seen, peak = check.get("rows"), check.get("key_row")
            visible = check.get("visible")
            anchors = {"early": .16, "middle": .50, "late": .84}
            if (check.get("matches") is not True or seen != list(range(1, len(b["clips"])+1))
                    or not all(type(i) is int for i in seen) or type(peak) is not int or peak not in seen
                    or check.get("role") not in tuple(ROLES) or check.get("focus") not in tuple(anchors)
                    or check.get("moment") not in ("impact", "emotion", "reveal", "comedy", "normal")
                    or not isinstance(visible, str) or len(visible.strip()) < 8
                    or visible.strip().casefold() == b["text"].strip().casefold()):
                raise LLMUnavailableError(
                    f"Chưa xác nhận hình cho cụm {key}. Đã giữ lời và các cảnh khớp trước đó.",
                    state="unverified", retry_after_sec=300)
            clips = [dict(c) for c in b["clips"]]
            for i, clip in enumerate(clips, 1):
                clip["key_shot"] = i == peak
                if i == peak:
                    clip.pop("support_only", None)
                    clip["focus"] = clip["start"] + (clip["end"]-clip["start"])*anchors[check["focus"]]
            approved[key] = {**b, "clips": clips, "match_method": "verified_insert",
                             "edit_role": check["role"], "visual_evidence": visible.strip(), "moment": check["moment"]}
    return [approved.get(b["phrase_id"], b) for b in chosen]


def match_storyboard(router, sb, source, work_dir, subs, timed, progress=None, *, resynth_beat=None):
    from local_vision import source_signature
    ep_num = int(sb.get("episode") or 0)
    src_sig = source_signature(source, ep_num, EDIT_VERSION)
    signature = hashlib.sha256(json.dumps([PACE_VERSION, "row-dialogue-v2", PRODUCTION_MODEL, EDIT_VERSION, src_sig, subs,
                                          sb["beats"], {k: v["audio_dur"] for k, v in timed.items()}],
                                         sort_keys=True, ensure_ascii=False).encode()).hexdigest()[:20]
    memo = _SceneProgress(work_dir / "scene_progress.json", signature)
    folder = work_dir / "scene_evidence" / signature
    folder.mkdir(parents=True, exist_ok=True)
    if progress:
        progress(0, len(sb["beats"]))
    cuts_path = folder / "cuts.json"
    if cuts_path.exists():
        cuts = json.loads(cuts_path.read_text())
    else:
        cuts = camera_cuts(source)
        cuts_path.write_text(json.dumps(cuts))
    edited = []
    committed_end = 0.0
    with ThreadPoolExecutor(max_workers=2) as pool:
        for start in range(0, len(sb["beats"]), 4):
            entries = [(n, beat, narration_phrases(beat["text"]),
                        _source_rows(sb, n-1, cuts, timed))
                       for n,beat in enumerate(sb["beats"][start:start+4], start+1)]
            cache = folder / f"edit_{start}.json"
            prompt = """Ghép từng cụm lời kể với hình trong bảng B tương ứng. Mỗi hàng là một đoạn nguồn,
ba ảnh theo thứ tự đầu, giữa, cuối. Chọn đúng người, vật, hành động và kết quả; khi nhân vật phản ứng,
chọn đúng biểu cảm ngay sau sự việc, không lấy cảnh nền thay hành động. Đối thoại phải đúng người nói/nghe. Thời lượng cạnh mã là giọng đã thu.
Chọn đủ hình để phủ toàn bộ câu. Loại logo, credit, cảnh đen và cảnh mờ khi chuyển hình.
Đi theo thứ tự thời gian trong từng beat. Có thể dùng lại cùng một hàng dài nếu hành động thật sự nối tiếp: cụm sau phải chọn mốc muộn hơn.
Để giữ hành động liền mạch, mỗi hàng chỉ cần xuất hiện một lần trong mỗi cụm lời; chọn mốc early/middle/late quan trọng nhất. Khi một góc quay quá ngắn, thêm góc khác cùng sự kiện ngay trong câu.
Không dùng một hàng chỉ vì màu hoặc chuyển động tương tự. Nếu không có hình phù hợp, trả shots rỗng.
Mỗi cụm ghi key_row là số hàng chính trong shots và moment là impact (trúng đòn), reveal (bất ngờ), emotion (cảm xúc), comedy (cú chốt hài) hoặc normal.
Ưu tiên một đoạn liên tục cho câu ngắn. Giao đấu cần thấy lấy đà, ra đòn, kết quả. Giữ đúng điểm va chạm trong key_row.
Khi nhân vật nhìn nhau, ngượng ngùng, căng thẳng hoặc có tình huống hài, giữ tới lúc thấy rõ phản ứng. Không cắt sang cảnh khác giữa động tác.
Chọn ít góc đủ kể đúng sự việc. Đưa góc phụ dư thời gian vào support thay vì nhồi hết vào shots.
Ghi thêm support cho từng câu: liệt kê TẤT CẢ các hàng khác cùng sự kiện có thể dùng nối cảnh (phản ứng, chi tiết, toàn cảnh). Chỉ ghi số hàng, bỏ qua các hàng sai nhân vật, chữ, tối hoặc không liên quan. Máy sẽ chia thời lượng chính xác, không cần lặp cảnh.
Trả JSON với một mảng edits. Mỗi phần tử có id (chuỗi mã được yêu cầu, giữ nguyên cả phần trước dấu chấm),
role (action, reaction, dialogue, setting hoặc detail), visible (mô tả ai làm gì), shots (danh sách đối tượng có row là số hàng và focus là early, middle hoặc late) và support (danh sách số hàng).
Không tự đánh lại số từ đầu. Các câu không yêu cầu trả lại chỉ để tham khảo ngữ cảnh.\n"""
            if cache.exists():
                chosen = json.loads(cache.read_text())["chosen"]
                provider = "cache"
            else:
                chosen, provider = _choose_batch(
                    router, entries, source, folder, pool, subs, timed, prompt,
                    sb=sb, min_lo=committed_end, resynth_beat=resynth_beat, cuts=cuts, memo=memo,
                )
            if any(b.get("match_method") in ("context", "tightened_evidence") for b in chosen):
                cache.unlink(missing_ok=True)
                chosen = _verify_rescue_shots(chosen, router, source, folder, pool, subs)
            if not cache.exists() and not any(b.get("beat_rewritten_for_footage") for b in chosen):
                tmp = cache.with_suffix(".tmp")
                tmp.write_text(json.dumps({"chosen":chosen}, ensure_ascii=False))
                tmp.replace(cache)
            edited.extend(chosen)
            non_fb_ends = [float(c["end"]) for b in chosen if not (b.get("flashback") or b.get("is_intro")) for c in b.get("clips") or []]
            if non_fb_ends:
                committed_end = max(committed_end, max(non_fb_ends) + 0.05)
            if progress:
                progress(entries[-1][0], len(sb["beats"]))
            refits = sum(b.get("match_method") == "refit" for b in chosen)
            verified = sum(b.get("match_method") == "verified_insert" for b in chosen)
            print(f"[SCENE_FIT] Tự cân {refits} cụm, xác minh riêng {verified} cụm.", flush=True)
            print(f"[SCENE_MATCH] {provider} · đoạn {start+1}–{entries[-1][0]} · {len(chosen)} cụm lời", flush=True)
    return {**sb, "beats": edited, "scene_edit_version": EDIT_VERSION}
