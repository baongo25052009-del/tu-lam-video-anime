"""Ground narration in visible source shots before recording the final voice."""
from __future__ import annotations

import bisect
import hashlib
import json
import math
import os
import re
import subprocess
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from PIL import Image, ImageDraw
from checkpoint_utils import EDIT_VERSION
from llm_router import LLMUnavailableError, PRODUCTION_MODEL
from video_profile import FrameExtractError, extract_video_frame, probe_media_bounds

ROLES = {"action", "reaction", "dialogue", "setting", "detail"}
_ROLE_SYNONYMS = {
    "emotion": "reaction",
    "comedy": "reaction",
    "expression": "reaction",
    "shock": "reaction",
    "reveal": "action",
    "impact": "action",
    "climax": "action",
    "setup": "setting",
    "intro": "setting",
    "establishing": "setting",
    "closeup": "detail",
    "close_up": "detail",
    "object": "detail",
    "talk": "dialogue",
    "speech": "dialogue",
    "conversation": "dialogue",
}


def _norm_role(raw_role) -> str:
    if not isinstance(raw_role, str):
        return ""
    r = raw_role.strip().lower()
    if r in ROLES:
        return r
    return _ROLE_SYNONYMS.get(r, "")


PACE_VERSION = "event-hold-v2"

_VALID_MOMENTS = {"impact", "reveal", "emotion", "comedy", "romance", "adult_charm", "adult_romance", "normal"}
_MOMENT_SYNONYMS = {
    "fight": "impact",
    "combat": "impact",
    "battle": "impact",
    "clash": "impact",
    "action": "impact",
    "hit": "impact",
    "strike": "impact",
    "climax": "impact",
    "explosion": "impact",
    "spell": "impact",
    "magic": "impact",
    "cast": "impact",
    "chase": "impact",
    "dodge": "impact",
    "counter": "impact",
    "parry": "impact",
    "duel": "impact",
    "twist": "reveal",
    "shock": "reveal",
    "surprise": "reveal",
    "power_up": "reveal",
    "transformation": "reveal",
    "entrance": "reveal",
    "funny": "comedy",
    "humor": "comedy",
    "gag": "comedy",
    "punchline": "comedy",
    "sad": "emotion",
    "drama": "emotion",
    "dramatic": "emotion",
    "touching": "emotion",
    "tension": "emotion",
    "romantic": "romance",
    "flirt": "romance",
    "intimate": "romance",
    "kiss": "romance",
    "confession": "romance",
}


def _norm_moment(raw_moment) -> str | None:
    """Normalize moment labels into canonical values; NEVER auto-promote anything to adult_romance or adult_charm."""
    if not isinstance(raw_moment, str):
        return None
    m = raw_moment.strip().lower()
    if not m:
        return None
    if m in _VALID_MOMENTS:
        return m
    return _MOMENT_SYNONYMS.get(m, "normal")


def _protected(row):
    return row.get("edit_role") in ("action", "reaction") or row.get("moment") in (
        "impact", "reveal", "emotion", "comedy", "romance", "adult_charm", "adult_romance")


def _moment_priority(row) -> int:
    m = row.get("moment")
    if m == "adult_romance":
        return 0
    if m in ("romance", "adult_charm"):
        return 1
    if m in ("impact", "reveal"):
        return 2
    if m in ("emotion", "comedy"):
        return 3
    return 4


def add_reaction_time(rows, base_gap=.08):
    """Only extend complete sentences that have unused, approved footage.

    Prioritizes romantic, verified adult charm, silent visual-humor reveals, combat impact,
    reveal, emotional, and comedy peaks so viewers catch the cue/payoff before cutting away.
    """
    budget = min(6.0, max(0.0, 360 - sum(b["audio_dur"] + base_gap for b in rows)))
    changed = False
    for row in sorted(rows, key=_moment_priority):
        row.pop("hold_extra", None)
        dur = row["audio_dur"] + base_gap
        warm = row.get("moment") in ("romance", "adult_charm", "adult_romance")
        has_cue = any(isinstance(c, dict) and c.get("milestone") == "visual_cue" for c in (row.get("clips") or []))
        max_eligible_dur = 7.2 if (warm or has_cue) else 6.2
        if (not _protected(row) or not row["text"].rstrip().endswith((".", "!", "?", "…"))
                or dur >= max_eligible_dur or budget < .2):
            continue
        spare = sum(c["end"] - c["start"] for c in row["clips"]) - dur
        options = (.8, .6, .4, .2) if has_cue else ((.6, .4, .2) if warm else (.4, .2))
        extra = next((v for v in options if v <= min(spare - .04, budget)), 0)
        if extra:
            row["hold_extra"] = extra
            budget -= extra
            changed = True
    return changed


def _is_action_phase_row(row) -> bool:
    return (
        str(row.get("edit_role") or "").strip().lower() == "action"
        or str(row.get("moment") or "").strip().lower() == "impact"
    )


def _pace_clips(
    row,
    duration,
    *,
    seam_start: bool = False,
    seam_end: bool = False,
    target_speed: float | None = None,
):
    """Reserve the key take first. Never extend beyond a verified source window.

    Keeps fight combos (wind-up -> strike -> hit/dodge -> reaction), spells, chases,
    reveals, silent visual-humor cues, comedy payoffs, and verified-adult standout moments
    readable on screen without choppy flash-cuts or teleporting across split-sentence seams.
    """
    from video_profile import VIDEO_PLAYBACK_SPEED

    eff_speed = max(0.75, min(1.50, float(target_speed if target_speed is not None else VIDEO_PLAYBACK_SPEED)))
    src_duration = duration * eff_speed
    clips = row["clips"]
    spans = [c["end"] - c["start"] for c in clips]
    if len(clips) < 2 or duration <= 0 or min(spans) <= 0:
        # Only trim single-clip beats when matched via scene_editor (phrase_id + edit_role);
        # legacy unmatched beats need full span for _build_shot_plan's 15-frame (0.50s) floor.
        if (clips and row.get("phrase_id") and row.get("edit_role")
                and duration >= 0.50 and spans[0] > src_duration):
            c = clips[0]
            focus = float(c["focus"])
            if not c["start"] <= focus <= c["end"]:
                raise ValueError("Điểm nhấn nằm ngoài cảnh đã chọn.")
            if c.get("milestone") == "visual_cue":
                lead = 0.25
            elif _is_action_phase_row(row):
                lead = 0.40
            elif _protected(row):
                lead = 0.34
            else:
                lead = 0.48
            left = max(c["start"], min(focus - lead * src_duration, c["end"] - src_duration))
            if seam_start and c["start"] <= focus <= c["start"] + src_duration + 0.001:
                left = c["start"]
            elif seam_end and c["end"] - src_duration - 0.001 <= focus <= c["end"]:
                left = max(c["start"], c["end"] - src_duration)
            return [{**c, "start": left, "end": min(c["end"], left + src_duration)}]
        return clips
    peak = next((i for i, c in enumerate(clips) if c.get("key_shot")), None)
    if peak is None:
        peak = max(range(len(spans)), key=lambda i: (not clips[i].get("support_only"), spans[i]))
    mom = row.get("moment")
    important = _protected(row)
    is_action_phase = _is_action_phase_row(row)
    warm = mom in ("romance", "adult_charm", "adult_romance")
    high_payoff = mom in ("impact", "reveal", "emotion", "romance", "adult_charm")
    if mom == "adult_romance":
        main_goal, reaction_goal, side_goal = 3.20, 1.60, 1.25
    elif high_payoff:
        main_goal, reaction_goal, side_goal = 2.85, (1.50 if warm else 1.35), 1.30
    elif important:
        main_goal, reaction_goal, side_goal = 2.50, 1.35, 1.25
    else:
        main_goal, reaction_goal, side_goal = 2.15, 1.25, 1.20
    main_src = main_goal * eff_speed
    reaction_src = reaction_goal * eff_speed
    side_src = side_goal * eff_speed

    def _is_visual_cue(idx: int) -> bool:
        return clips[idx].get("milestone") == "visual_cue"

    def _is_action_neighbor(idx: int) -> bool:
        # Require ACTUAL source film contiguity (<=0.04s single-frame gap on same source), never mere list adjacency or repair margins!
        if (not is_action_phase or abs(idx - peak) != 1
                or clips[idx].get("support_only") or spans[idx] < 0.65):
            return False
        lo_i, hi_i = (idx, peak) if idx < peak else (peak, idx)
        a_c, b_c = clips[lo_i], clips[hi_i]
        if a_c.get("source") != b_c.get("source"):
            return False
        return abs(float(b_c["start"]) - float(a_c["end"])) <= 0.04

    has_reaction = any(clips[i].get("reaction_shot") for i in range(len(clips)) if i != peak)
    neighbor_cnt = sum(1 for i in range(len(clips)) if i != peak and _is_action_neighbor(i))
    cue_cnt = sum(1 for i in range(len(clips)) if i != peak and _is_visual_cue(i))
    # Prevent frantic 4-7 shot slideshows, yet preserve multi-angle action wind-up -> strike -> hit/dodge and visual cues!
    base_cap = min(4 if is_action_phase else 3, max(2 if (important and (has_reaction or cue_cnt)) else 1, round(duration / 1.55)))
    max_cuts = max(base_cap, min(len(spans), 1 + neighbor_cnt + cue_cnt + (1 if has_reaction else 0))) if (is_action_phase or cue_cnt) else base_cap

    keep = list(range(len(spans)))
    # Protect the marked payoff, visual_cue reveal, paired reaction, direct contiguous action angles, and active seam edges.
    total = sum(spans)
    for i in sorted(keep, key=lambda i: (not clips[i].get("support_only"), spans[i], -abs(i - peak))):
        if (i == peak or _is_visual_cue(i) or (important and clips[i].get("reaction_shot"))
                or _is_action_neighbor(i)
                or (seam_start and i == 0)
                or (seam_end and i == len(clips) - 1)
                or total - spans[i] < src_duration):
            continue
        projected = spans[i] * duration / total
        crowded = (
            len(keep) > max_cuts
            or duration < min(main_goal, spans[peak] / eff_speed) + (len(keep) - 1) * side_goal
        )
        if crowded or (projected < side_goal and (spans[i] < side_src or clips[i].get("support_only"))):
            keep.remove(i)
            total -= spans[i]
    if total <= src_duration + 1e-7:
        return [clips[i] for i in keep]

    # Distribute the remaining source time without starving a short, crucial wind-up, visual_cue, impact, or reaction.
    targets = {
        i: min(
            spans[i],
            main_src if i == peak else (
                max(1.25 * eff_speed, min(spans[i], 1.85 * eff_speed)) if _is_visual_cue(i)
                else (reaction_src if important and clips[i].get("reaction_shot")
                      else (min(spans[i], 1.15 * eff_speed) if _is_action_neighbor(i) else side_src))
            ),
        )
        for i in keep
    }
    required = sum(targets.values())
    if required > src_duration:
        factor = src_duration / required
        targets = {i: v * factor for i, v in targets.items()}
    else:
        remaining = src_duration - required
        while remaining > 1e-7:
            active = [i for i in keep if spans[i] - targets[i] > 1e-7]
            if not active:
                break
            weights = {
                i: (1.75 if important else 1.35) if i == peak else (
                    1.45 if _is_visual_cue(i)
                    else (1.25 if important and clips[i].get("reaction_shot")
                          else (1.15 if _is_action_neighbor(i) else 1.0))
                )
                for i in active
            }
            unit = remaining / sum(weights.values())
            for i in active:
                delta = min(spans[i] - targets[i], unit * weights[i])
                targets[i] += delta
                remaining -= delta

    result = []
    for pos_k, i in enumerate(keep):
        c = clips[i]
        focus = c["focus"]
        if not c["start"] <= focus <= c["end"]:
            raise ValueError("Điểm nhấn nằm ngoài cảnh đã chọn.")
        # Leave generous follow-through after the strike, visual cue, glance, reveal, charming entrance, or punchline.
        if c.get("milestone") == "visual_cue":
            lead = 0.25
        elif is_action_phase:
            lead = 0.40
        elif important:
            lead = 0.34
        else:
            lead = 0.48
        take = targets[i]
        left = max(c["start"], min(focus - lead * take, c["end"] - take))
        if pos_k == 0 and seam_start and c["start"] <= focus <= c["start"] + take + 0.001:
            left = c["start"]
        elif pos_k == len(keep) - 1 and seam_end and c["end"] - take - 0.001 <= focus <= c["end"]:
            left = max(c["start"], c["end"] - take)
        result.append({**c, "start": left, "end": min(c["end"], left + take)})
    return result


def _snapshot_pre_pace_anchors(beats, default_src: str) -> list[dict]:
    anchors = []
    cont_moms = {"impact", "reveal", "adult_charm", "adult_romance"}
    for idx, b in enumerate(beats):
        clips = b.get("clips") or []
        key_c = next((c for c in clips if isinstance(c, dict) and c.get("key_shot")), None)
        rx_c = next((c for c in clips if isinstance(c, dict) and c.get("reaction_shot")), None)
        cue_c = next((c for c in clips if isinstance(c, dict) and c.get("milestone") == "visual_cue"), None)
        is_cont = (
            not b.get("flashback")
            and bool(clips)
            and (
                str(b.get("edit_role") or "").strip().lower() == "action"
                or str(b.get("moment") or "").strip().lower() in cont_moms
            )
        )
        anchors.append({
            "beat_index": idx,
            "phrase_id": str(b.get("phrase_id") or idx + 1),
            "source": str(clips[0].get("source", default_src)) if clips else default_src,
            "orig_first_start": float(clips[0]["start"]) if clips else None,
            "orig_last_end": float(clips[-1]["end"]) if clips else None,
            "last_source": str(clips[-1].get("source", default_src)) if clips else default_src,
            "is_cont": is_cont,
            "key_focus": float(key_c.get("focus", (float(key_c["start"]) + float(key_c["end"])) * 0.5)) if key_c else None,
            "reaction_focus": float(rx_c.get("focus", (float(rx_c["start"]) + float(rx_c["end"])) * 0.5)) if rx_c else None,
            "visual_cue_focus": float(cue_c.get("focus", (float(cue_c["start"]) + float(cue_c["end"])) * 0.5)) if cue_c else None,
            "punchline_of": str(b.get("punchline_of") or "").strip() or None,
            "must_keep_milestones": list(b.get("must_keep_milestones") or []),
        })
    return anchors


def pace_sequence(sb):
    """Use exact 30 fps frame boundaries, snapshot pre-pace anchors, and keep continuous action chains seamless."""
    from video_profile import VIDEO_PLAYBACK_SPEED

    beats = sb["beats"]
    default_src = sb.get("source_video", "")
    target_speed = max(0.75, min(1.50, float(sb.get("playback_speed") or VIDEO_PLAYBACK_SPEED)))
    sb.setdefault("playback_speed", round(target_speed, 4))
    cont_moms = {"impact", "reveal", "adult_charm", "adult_romance"}

    def _is_cont(b):
        return (
            not b.get("flashback")
            and bool(b.get("clips"))
            and (
                str(b.get("edit_role") or "").strip().lower() == "action"
                or str(b.get("moment") or "").strip().lower() in cont_moms
            )
        )

    existing_anchors = sb.get("pre_pace_anchors")
    cur_pids = [str(b.get("phrase_id") or idx + 1) for idx, b in enumerate(beats)]
    if not (isinstance(existing_anchors, list) and [a.get("phrase_id") for a in existing_anchors] == cur_pids):
        sb["pre_pace_anchors"] = _snapshot_pre_pace_anchors(beats, default_src)

    # Compute exact 30fps durations first
    durs = []
    cursor = 0
    for i, row in enumerate(beats):
        stop = round(30 * (beats[i + 1]["audio_start"] if i + 1 < len(beats) else sb["audio_duration"]))
        durs.append((stop - cursor) / 30.0)
        cursor = stop

    orig_first = [b["clips"][0] if b.get("clips") else None for b in beats]
    orig_last = [b["clips"][-1] if b.get("clips") else None for b in beats]

    def _clips_contiguous(clips):
        if not clips:
            return False
        src0 = clips[0].get("source", default_src)
        for idx_c in range(1, len(clips)):
            if clips[idx_c].get("source", default_src) != src0:
                return False
            if abs(float(clips[idx_c]["start"]) - float(clips[idx_c - 1]["end"])) > 0.04:
                return False
        return True

    def _beat_markers(clips):
        found = []
        for ck in clips:
            if ck.get("key_shot"):
                found.append(("key_shot", float(ck.get("focus", (float(ck["start"]) + float(ck["end"])) * 0.5)), ck))
            elif ck.get("reaction_shot"):
                found.append(("reaction_shot", float(ck.get("focus", (float(ck["start"]) + float(ck["end"])) * 0.5)), ck))
        return found

    # Solve contiguous multi-beat action chains (single-clip OR internally contiguous multi-clip!)
    # as ONE unbroken window [W, W + sum(durs * spd)] at target_speed (falling back to 1.0x if clip is ultra-tight).
    solved_indices: set[int] = set()
    i_scan = 0
    while i_scan < len(beats):
        b0 = beats[i_scan]
        if (not _is_cont(b0) or not _clips_contiguous(b0.get("clips") or [])
                or not (b0.get("phrase_id") and b0.get("edit_role"))
                or any(c.get("milestone") == "visual_cue" for c in (b0.get("clips") or []))):
            i_scan += 1
            continue
        chain = [i_scan]
        j_scan = i_scan + 1
        while j_scan < len(beats):
            bj = beats[j_scan]
            bp = beats[j_scan - 1]
            if (not _is_cont(bj) or not _clips_contiguous(bj.get("clips") or [])
                    or not (bj.get("phrase_id") and bj.get("edit_role"))
                    or any(c.get("milestone") == "visual_cue" for c in (bj.get("clips") or []))):
                break
            c_prev, c_cur = bp["clips"][-1], bj["clips"][0]
            if c_prev.get("source", default_src) != c_cur.get("source", default_src):
                break
            if abs(float(c_cur["start"]) - float(c_prev["end"])) > 0.04:
                break
            chain.append(j_scan)
            j_scan += 1
        if len(chain) >= 2 and all(durs[k] >= 0.50 for k in chain):
            c_lo = float(beats[chain[0]]["clips"][0]["start"])
            c_hi = float(beats[chain[-1]]["clips"][-1]["end"])
            speed_trials = [target_speed] + ([1.0] if abs(target_speed - 1.0) > 1e-4 else [])
            for try_spd in speed_trials:
                src_durs_k = {k: durs[k] * try_spd for k in chain}
                total_src = sum(src_durs_k.values())
                if total_src > (c_hi - c_lo) + 1e-6:
                    continue
                w_lo, w_hi = c_lo, c_hi - total_src
                off = 0.0
                for k in chain:
                    ck_list = beats[k]["clips"]
                    markers_k = _beat_markers(ck_list)
                    if markers_k:
                        req_focuses = [fk for _, fk, _ in markers_k]
                    else:
                        first_c = ck_list[0]
                        req_focuses = [float(first_c.get("focus", (float(first_c["start"]) + float(first_c["end"])) * 0.5))]
                    for fk in req_focuses:
                        w_lo = max(w_lo, fk - off - src_durs_k[k])
                        w_hi = min(w_hi, fk - off)
                    off += src_durs_k[k]
                if w_lo <= w_hi + 1e-6:
                    w_opt = (w_lo + w_hi) / 2.0
                    cur_src_t = w_opt
                    for k in chain:
                        ck_list = beats[k]["clips"]
                        nxt_src_t = cur_src_t + src_durs_k[k]
                        markers_k = sorted(_beat_markers(ck_list), key=lambda x: x[1])
                        if len(markers_k) >= 2:
                            new_cs = []
                            splits = [cur_src_t]
                            for m_i in range(len(markers_k) - 1):
                                f_a, f_b = markers_k[m_i][1], markers_k[m_i + 1][1]
                                mid_ab = (f_a + f_b) / 2.0
                                splits.append(max(splits[-1] + 0.05, min(nxt_src_t - 0.05, mid_ab)))
                            splits.append(nxt_src_t)
                            for m_i, (kind_m, fk_m, meta_m) in enumerate(markers_k):
                                piece = {x: v for x, v in meta_m.items() if x not in ("key_shot", "reaction_shot", "start", "end", "focus")}
                                piece["start"] = round(splits[m_i], 4)
                                piece["end"] = round(splits[m_i + 1], 4)
                                piece["focus"] = round(max(piece["start"], min(piece["end"], fk_m)), 4)
                                piece[kind_m] = True
                                new_cs.append(piece)
                            beats[k]["clips"] = new_cs
                        elif len(markers_k) == 1:
                            kind_m, fk_m, meta_m = markers_k[0]
                            piece = {x: v for x, v in meta_m.items() if x not in ("key_shot", "reaction_shot", "start", "end", "focus")}
                            piece["start"] = round(cur_src_t, 4)
                            piece["end"] = round(nxt_src_t, 4)
                            piece["focus"] = round(max(piece["start"], min(piece["end"], fk_m)), 4)
                            piece[kind_m] = True
                            beats[k]["clips"] = [piece]
                        else:
                            ck = ck_list[0]
                            fk = float(ck.get("focus", (float(ck["start"]) + float(ck["end"])) * 0.5))
                            beats[k]["clips"] = [{**ck, "start": round(cur_src_t, 4), "end": round(nxt_src_t, 4), "focus": round(max(cur_src_t, min(nxt_src_t, fk)), 4)}]
                        solved_indices.add(k)
                        cur_src_t = nxt_src_t
                    break
        i_scan = j_scan

    for i, row in enumerate(beats):
        if i in solved_indices:
            continue
        seam_s = (
            i > 0 and _is_cont(beats[i - 1]) and _is_cont(row)
            and orig_last[i - 1] is not None and orig_first[i] is not None
            and orig_last[i - 1].get("source", default_src) == orig_first[i].get("source", default_src)
            and abs(float(orig_first[i]["start"]) - float(orig_last[i - 1]["end"])) <= 0.04
        )
        seam_e = (
            i + 1 < len(beats) and _is_cont(row) and _is_cont(beats[i + 1])
            and orig_last[i] is not None and orig_first[i + 1] is not None
            and orig_last[i].get("source", default_src) == orig_first[i + 1].get("source", default_src)
            and abs(float(orig_first[i + 1]["start"]) - float(orig_last[i]["end"])) <= 0.04
        )
        row["clips"] = _pace_clips(row, durs[i], seam_start=seam_s, seam_end=seam_e, target_speed=target_speed)

    # Boundary seam closure pass for multi-clip beats with non-contiguous internal cuts:
    # if the touching seam clips stayed within reach of their combined durations while keeping both focuses,
    # slide them together to 0.000s gap without altering speed or dropping markers.
    for i in range(1, len(beats)):
        if (i - 1 in solved_indices) and (i in solved_indices):
            continue
        if not (_is_cont(beats[i - 1]) and _is_cont(beats[i])):
            continue
        if orig_last[i - 1] is None or orig_first[i] is None:
            continue
        if orig_last[i - 1].get("source", default_src) != orig_first[i].get("source", default_src):
            continue
        if abs(float(orig_first[i]["start"]) - float(orig_last[i - 1]["end"])) > 0.04:
            continue
        pc = beats[i - 1]["clips"][-1]
        cc = beats[i]["clips"][0]
        gap_now = float(cc["start"]) - float(pc["end"])
        if gap_now <= 0.04:
            continue
        take_p = float(pc["end"]) - float(pc["start"])
        take_c = float(cc["end"]) - float(cc["start"])
        fp = float(pc.get("focus", (float(pc["start"]) + float(pc["end"])) * 0.5))
        fc = float(cc.get("focus", (float(cc["start"]) + float(cc["end"])) * 0.5))
        lo_bound = float(orig_last[i - 1]["start"])
        if len(beats[i - 1]["clips"]) > 1:
            lo_bound = max(lo_bound, float(beats[i - 1]["clips"][-2]["end"]))
        else:
            for prev_j in range(i - 2, -1, -1):
                if not beats[prev_j].get("flashback") and beats[prev_j].get("clips"):
                    prev_c = beats[prev_j]["clips"][-1]
                    if prev_c.get("source", default_src) == pc.get("source", default_src):
                        lo_bound = max(lo_bound, float(prev_c["end"]))
                    break
        hi_bound = float(orig_first[i]["end"])
        if len(beats[i]["clips"]) > 1:
            hi_bound = min(hi_bound, float(beats[i]["clips"][1]["start"]))
        else:
            for next_j in range(i + 1, len(beats)):
                if not beats[next_j].get("flashback") and beats[next_j].get("clips"):
                    next_c = beats[next_j]["clips"][0]
                    if next_c.get("source", default_src) == cc.get("source", default_src):
                        hi_bound = min(hi_bound, float(next_c["start"]))
                    break
        w_lo = max(lo_bound, fp - take_p, fc - take_p - take_c)
        w_hi = min(hi_bound - take_p - take_c, fp, fc - take_p)
        if take_p + take_c <= (hi_bound - lo_bound) + 1e-6 and w_lo <= w_hi + 1e-6:
            ws = max(lo_bound, min(hi_bound - take_p - take_c, (w_lo + w_hi) / 2.0))
            seam_pt = ws + take_p
            if ws >= lo_bound - 1e-6 and seam_pt + take_c <= hi_bound + 1e-6:
                pc["start"], pc["end"] = round(ws, 4), round(seam_pt, 4)
                cc["start"], cc["end"] = round(seam_pt, 4), round(seam_pt + take_c, 4)
    sb["pace_version"] = PACE_VERSION


def _event_bounds(bounds):
    # Fast camera pans, impact flashes, aura bursts, and combat combos trigger
    # scene>0.07 cuts every 0.3-0.9s. Coalesce consecutive rapid flashes into ONE
    # unbroken selectable sequence (up to ~2.8s) and absorb isolated <0.55s flash
    # shards into their shorter neighbor so action/climax frames are never chopped out.
    if len(bounds) <= 2:
        return list(bounds)
    out = [bounds[0]]
    for i, point in enumerate(bounds[1:-1], 1):
        if point - out[-1] < 2.80 and point - bounds[i - 1] < 0.95 and bounds[i + 1] - point < 0.95:
            continue
        out.append(point)
    out.append(bounds[-1])

    # Second pass: absorb isolated ultra-short (<0.55s) micro-flash cuts inside a single clip
    # when merging keeps the combined continuous sequence <= 3.60s.
    while len(out) > 2:
        spans = [out[k + 1] - out[k] for k in range(len(out) - 1)]
        idx = min(range(len(spans)), key=lambda k: spans[k])
        if spans[idx] >= 0.55:
            break
        left_span = spans[idx - 1] if idx > 0 else 1e9
        right_span = spans[idx + 1] if idx + 1 < len(spans) else 1e9
        if left_span <= right_span and idx > 0 and left_span + spans[idx] <= 3.60:
            out.pop(idx)
        elif idx + 1 < len(spans) and right_span + spans[idx] <= 3.60:
            out.pop(idx + 1)
        else:
            break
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
        clip_wins = []
        for lo, hi in zip(bounds, bounds[1:]):
            # Leave one frame of headroom at each edge of a detected camera change.
            lo, hi = lo + 0.05, hi - 0.05
            if hi - lo < 0.30:
                continue
            count = math.ceil((hi - lo) / 8.5)
            for i in range(count):
                clip_wins.append((round(lo + (hi - lo) * i / count, 3), round(lo + (hi - lo) * (i + 1) / count, 3)))
        # Drop tiny <0.45s flash shards when the same clip already has meatier continuous windows
        solid = [w for w in clip_wins if w[1] - w[0] >= 0.45]
        windows.extend(solid if solid else clip_wins)
    if len(windows) > max_rows:
        # Prefer keeping substantial readable takes over <0.75s micro-shards before uniform sampling
        meaty = [w for w in windows if w[1] - w[0] >= 0.75]
        pool = meaty if len(meaty) >= max_rows else windows
        windows = [pool[round(i * (len(pool) - 1) / (max_rows - 1))] for i in range(max_rows)]
    return windows


_DANGLING_PHRASE_END_WORDS = frozenset({
    "của", "với", "và", "hay", "hoặc", "nhưng", "mà", "thì", "nên", "vì", "để", "rằng",
    "là", "bị", "được", "tại", "ở", "trong", "ngoài", "trên", "dưới", "giữa", "khi", "lúc",
    "ông", "bà", "cô", "chú", "anh", "chị", "cậu", "nhóm", "tên", "người", "chiếc", "tấm",
})


def narration_phrases(text):
    # Keep wording and punctuation intact; never split mid-sentence into choppy <7-word fragments
    # (e.g. "Meguru Chojo xuất hiện" | "ngay sau đó và phàn nàn..."), and never leave <4-word orphan tails.
    raw_units = re.split(r"(?<=[.!?…])\s+", text.strip())
    units = []
    for u in raw_units:
        u = u.strip()
        if not u:
            continue
        # Only split a single long sentence at transition markers when BOTH halves have >= 7 words
        if len(u.split()) >= 16:
            sub = re.split(r"\s+(?=(?:nhưng rồi|đúng lúc ấy|ngay sau đó|cùng lúc đó)\b)", u, flags=re.IGNORECASE)
            acc = ""
            for piece in sub:
                piece = piece.strip()
                if acc and len(acc.split()) >= 7 and len(piece.split()) >= 7:
                    units.append(acc)
                    acc = piece
                else:
                    acc = (acc + " " + piece).strip()
            if acc:
                units.append(acc)
        else:
            units.append(u)
    phrases = []
    for unit in units:
        parts = re.split(r"(?<=[,;:])\s+", unit) if len(unit.split()) > 24 else [unit]
        unit_phrases = []
        joined = ""
        for p_idx, part in enumerate(parts):
            rem_words = sum(len(x.split()) for x in parts[p_idx:])
            last_w = joined.split()[-1].strip(".,;:!?\"'()[]{}").lower() if joined.split() else ""
            can_split = (
                bool(joined)
                and len(joined.split()) >= 11
                and len((joined + " " + part).split()) > 22
                and rem_words >= 4
                and last_w not in _DANGLING_PHRASE_END_WORDS
            )
            if can_split:
                unit_phrases.append(joined)
                joined = ""
            joined = (joined + " " + part).strip()
        if joined:
            if unit_phrases and len(joined.split()) < 4:
                unit_phrases[-1] = (unit_phrases[-1] + " " + joined).strip()
            else:
                unit_phrases.append(joined)
        phrases.extend(unit_phrases)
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
            prev_end = max(float(c["end"]) for c in prev["clips"])
            lo = max(prev_end, (prev_end + ranges[0][0]) / 2.0)
        if following:
            next_start = min(float(c["start"]) for c in following["clips"])
            hi = min(next_start, (next_start + ranges[-1][1]) / 2.0)
        if hi < lo:
            lo, hi = ranges[0][0], ranges[-1][1]
    enlarged = []
    for i, (a,b) in enumerate(ranges):
        left = max(lo, a-seconds, (ranges[i-1][1]+a)/2 if i else lo)
        right = min(hi, b+seconds, (b+ranges[i+1][0])/2 if i+1 < len(ranges) else hi)
        if right < left:
            left, right = a, b
        for x,y in sb.get("blackouts", []):
            if y <= a:
                left = max(left,y)
            elif x >= b:
                right = min(right,x)
        enlarged.append({"start": left, "end": right})
    return enlarged


def _clamp_windows_to_bounds(
    windows: list[tuple[float, float]],
    safe_end_sec: float | None,
    *,
    min_span: float = 0.30,
) -> list[tuple[float, float]]:
    """Clamp candidate windows strictly inside real video track safe_end_sec (never borrow OP/ED or past EOF)."""
    if not windows:
        return []
    cap = float(safe_end_sec or 0.0)
    clamped: list[tuple[float, float]] = []
    for a, b in windows:
        lo = max(0.0, float(a))
        hi = min(float(b), cap) if cap > 0.0 else float(b)
        if hi - lo >= min_span:
            clamped.append((round(lo, 3), round(hi, 3)))
    return clamped


def _clamp_clip_dicts(
    clips: list[dict[str, Any]],
    safe_end_sec: float | None,
    *,
    min_span: float = 0.30,
) -> list[dict[str, Any]]:
    """Clamp clip dicts to [0, safe_end_sec] and keep any focus timestamp strictly inside its clamped range."""
    if not clips:
        return []
    cap = float(safe_end_sec or 0.0)
    clamped: list[dict[str, Any]] = []
    for raw in clips:
        if not isinstance(raw, dict):
            continue
        try:
            lo = max(0.0, float(raw["start"]))
            hi = min(float(raw["end"]), cap) if cap > 0.0 else float(raw["end"])
        except (KeyError, TypeError, ValueError):
            continue
        if hi - lo < min_span:
            continue
        lo_r, hi_r = round(lo, 3), round(hi, 3)
        c = {**raw, "start": lo_r, "end": hi_r}
        if "focus" in c and c["focus"] is not None:
            try:
                f_val = float(c["focus"])
                if not (lo_r <= f_val <= hi_r):
                    c["focus"] = round(min(max(f_val, lo_r), hi_r), 3)
            except (TypeError, ValueError):
                c.pop("focus", None)
        clamped.append(c)
    return clamped


def _bounds_eof_error(
    source: Path | str,
    beat_label: Any,
    raw_windows: list[tuple[float, float]] | list[dict[str, Any]],
    safe_end_sec: float,
    *,
    ep_num: int = 0,
    bounds: dict | None = None,
    detail: str = "",
) -> FrameExtractError:
    src_name = Path(source).name if source else "unknown"
    ts0 = 0.0
    if raw_windows:
        w0 = raw_windows[0]
        try:
            ts0 = float(w0["start"]) if isinstance(w0, dict) else float(w0[0])
        except (KeyError, IndexError, TypeError, ValueError):
            ts0 = 0.0
    why = detail or f"toàn bộ cửa sổ đoạn {beat_label} vượt cuối track video ({safe_end_sec:.2f}s)"
    return FrameExtractError(
        f"Lỗi tách khung hình FFmpeg (tập {ep_num or '?'}, mốc {ts0:.2f}s, {src_name}): {why}",
        source_name=src_name,
        timestamp=ts0,
        episode=ep_num,
        ffmpeg_stderr=why[:240],
        is_eof=True,
        bounds=bounds,
    )


def evidence_sheet(source, windows, beat_no, folder, pool, *, ep_num: int = 0, bounds: dict | None = None):
    if not windows:
        raise ValueError(f"Đoạn {beat_no} không có cảnh nguồn dùng được.")
    src_path = Path(source)
    eff_bounds = bounds
    if eff_bounds is None and src_path.is_file():
        eff_bounds = probe_media_bounds(src_path)
    safe_end = float((eff_bounds or {}).get("safe_end_sec") or 0.0)
    if safe_end > 0.0:
        clamped = _clamp_windows_to_bounds(windows, safe_end)
        if not clamped:
            raise _bounds_eof_error(src_path, beat_no, windows, safe_end, ep_num=ep_num, bounds=eff_bounds)
        windows = clamped

    width, height = 224, 126
    canvas = Image.new("RGB", (width*3, (height+20)*len(windows)), "#15171a")
    draw = ImageDraw.Draw(canvas)
    vf = f"scale={width}:{height}:force_original_aspect_ratio=decrease,pad={width}:{height}:(ow-iw)/2:(oh-ih)/2"
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)

    def frame(item):
        t, win_lo, win_hi = item
        path = folder / f"frame_{round(t*1000)}.jpg"
        try:
            res = extract_video_frame(
                src_path,
                t,
                path,
                vf=vf,
                per_attempt_timeout=12.0,
                total_timeout=26.0,
                threads=1,
                pre_roll_sec=8.0,
                allow_earlier=True,
                backoffs=(0.35, 0.9, 1.8),
                min_ts=win_lo,
                episode=ep_num,
                bounds=eff_bounds,
            )
            used_path = res["path"]
        except FrameExtractError as exc:
            # One safe retry earlier inside the EXACT same window [win_lo, win_hi] if EOF/missing frame occurred
            if win_hi - win_lo >= 0.45 and t > win_lo + 0.25:
                alt_t = round(max(win_lo + 0.05, min(t - 0.5, win_lo + (win_hi - win_lo) * 0.5)), 3)
                alt_path = folder / f"frame_{round(alt_t*1000)}.jpg"
                try:
                    res = extract_video_frame(
                        src_path,
                        alt_t,
                        alt_path,
                        vf=vf,
                        per_attempt_timeout=10.0,
                        total_timeout=20.0,
                        threads=1,
                        pre_roll_sec=8.0,
                        allow_earlier=True,
                        backoffs=(0.35, 0.9),
                        min_ts=win_lo,
                        episode=ep_num,
                        bounds=eff_bounds,
                    )
                    used_path = res["path"]
                except FrameExtractError:
                    raise exc
            else:
                raise
        with Image.open(used_path) as image:
            return image.convert("RGB")

    items = [
        (a + (b - a) * fraction, float(a), float(b))
        for a, b in windows
        for fraction in (0.16, 0.50, 0.84)
    ]
    for n, image in enumerate(pool.map(frame, items)):
        row, col = divmod(n, 3)
        y = row*(height+20)
        canvas.paste(image, (col*width, y+20))
        if col == 0:
            a,b = windows[row]
            draw.text((4,y+2), f"B{beat_no} / {row+1}    {a:.2f} - {b:.2f} s", fill="white")
    path = folder / f"beat_{beat_no}.jpg"
    fd, tmp_name = tempfile.mkstemp(prefix=f".beat_{beat_no}.{os.getpid()}.", suffix=".tmp.jpg", dir=str(folder))
    os.close(fd)
    tmp_path = Path(tmp_name)
    try:
        canvas.save(tmp_path, quality=86)
        os.replace(tmp_path, path)
    finally:
        tmp_path.unlink(missing_ok=True)
    return path


def _as_strict_int(val):
    """Accept exact int or clean ASCII integer string (never bool or float)."""
    if type(val) is int:
        return val
    if isinstance(val, str):
        s = val.strip()
        if s.isdigit():
            return int(s)
    return None


def _norm_phrase_id(raw_id, valid_keys):
    """Normalize exact phrase ID (including optional leading 'B' echoed from prompt labels like 'B15.3')."""
    key = str(raw_id or "").strip()
    if key in valid_keys:
        return key
    if len(key) > 1 and key[0] in ("B", "b") and key[1:].strip() in valid_keys:
        return key[1:].strip()
    return ""


def _continuous_picks(decision):
    """Several snapshots on one camera take are evidence for one continuous shot."""
    picks = decision.get("shots")
    if not isinstance(picks, list):
        raise ValueError("Danh sách cảnh không hợp lệ.")
    groups = []
    for pick in picks:
        if not isinstance(pick, dict):
            raise ValueError("Mã cảnh không hợp lệ.")
        row_num = _as_strict_int(pick.get("row"))
        if row_num is None:
            raise ValueError("Mã cảnh không hợp lệ.")
        focus_val = str(pick.get("focus") or "").strip().lower()
        if focus_val not in ("early", "middle", "late"):
            raise ValueError("Thiếu thời điểm hành động.")
        norm_pick = {"row": row_num, "focus": focus_val}
        if groups and groups[-1][0]["row"] == row_num:
            groups[-1].append(norm_pick)
        else:
            groups.append([norm_pick])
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
                is_prot = decision.get("role") in ("action", "reaction") or decision.get("moment") in (
                    "impact", "reveal", "emotion", "comedy", "romance", "adult_charm", "adult_romance"
                )
                lengths = (dur * 1.18, dur, dur * .90, minimum) if is_prot else (dur, dur * .90, minimum)
                for length in lengths:
                    end = min(cursor, x + length)
                    clips = []
                    hit = set()
                    fallback = False
                    span_cov = min(1.0, (end - x) / dur)
                    score = prior[0] - 3 * (1 - span_cov)
                    if is_prot and (end - x) >= dur + 0.25:
                        score += 0.18
                    for p, q, a, i, focus in strips:
                        lo, hi = max(x, p), min(end, q)
                        if hi - lo < 1e-6:
                            continue
                        left, right = a + (lo - p), a + (hi - p)
                        key_shot = i in primary and decision.get("key_row") == i
                        if i in primary:
                            hit.add(i)
                            if key_shot:
                                score += 8 if left <= focus <= right else -8
                                score += 2 * min(hi - lo, 2.85)
                            score += 5 * min(hi - lo, dur) / dur + (1.5 if left <= focus <= right else 0)
                            score -= abs((left + right) * .5 - focus) * .20
                        elif i not in support:
                            fallback = True
                            score -= 3 * (hi - lo) / dur
                        if hi - lo < min(.50, minimum * .6) and not key_shot:
                            score -= 5
                        piece = {"start": left, "end": right, "focus": max(left, min(right, focus))}
                        if key_shot:
                            piece["key_shot"] = True
                        elif i == decision.get("reaction_row"):
                            piece["reaction_shot"] = True
                            score += 3 * min(hi - lo, 1.50)
                        elif i not in primary:
                            piece["support_only"] = True
                        if i == decision.get("visual_cue_row"):
                            piece["milestone"] = "visual_cue"
                            score += 2.5 * min(hi - lo, 1.50)
                        clips.append(piece)
                    if decision.get("key_row") in primary and not any(c.get("key_shot") for c in clips):
                        continue
                    if not clips or (not hit and not context):
                        continue
                    if len(clips) > 1 and any(c["end"] - c["start"] < .15 for c in clips):
                        continue
                    # Strongly prefer 1-2 clean continuous shots over frantic flash cuts,
                    # while allowing adjacent consecutive source angles in the same action phase.
                    if len(clips) > 1:
                        score -= sum(4.5 for c in clips if (c["end"] - c["start"]) < 0.50 and not c.get("key_shot"))
                    is_act = decision.get("role") == "action" or decision.get("moment") == "impact"
                    cut_pen = 0.0
                    for prev_c, cur_c in zip(clips, clips[1:]):
                        contiguous_act = is_act and abs(cur_c["start"] - prev_c["end"]) <= 0.15
                        cut_pen += 0.15 if contiguous_act else 0.90
                    score -= 2 * len(primary.keys() - hit) + cut_pen
                    if not hit:
                        score -= 12
                    last = clips[-1]["end"]
                    if last not in states or states[last][0] < score:
                        note = decision["visible"].strip() if hit else ""
                        if fallback or not hit:
                            note = "Cần duyệt cảnh bổ trợ theo phân đoạn gốc. " + note
                        row = {**beat, "text": phrase, "phrase_id": key, "clips": clips,
                               "moment": decision.get("moment"), "edit_role": decision["role"], "visual_evidence": note.strip(),
                               "match_method": "context" if fallback or not hit else "refit"}
                        for opt_k in ("punchline_of", "punchline_audio_offset", "neutral_text"):
                            if decision.get(opt_k) is not None:
                                row[opt_k] = decision[opt_k]
                        states[last] = (score, prior[1] + [row])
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
            if a < used_end - 0.001 and not beat.get("flashback"):
                raise ValueError(f"{row['id']}: chọn lại đúng thứ tự, tránh dùng trùng hình.")
            if any(a < c["end"] and b > c["start"] for c in clips):
                raise ValueError(f"{row['id']}: dùng trùng cảnh.")
            used_end = b
            clips.append({"start": a, "end": b, "focus": focus})
            if row.get("key_row") == pick["row"]:
                clips[-1]["key_shot"] = True
            elif row.get("reaction_row") == pick["row"]:
                clips[-1]["reaction_shot"] = True
            if row.get("visual_cue_row") == pick["row"]:
                clips[-1]["milestone"] = "visual_cue"
        duration = timed[row["id"]]["audio_dur"]
        if sum(c["end"]-c["start"] for c in clips) < (duration + 0.10) * 0.74:
            available = sum(c["end"]-c["start"] for c in clips)
            raise ValueError(f"{row['id']}: chỉ chọn {available:.2f}s hình cho {duration:.2f}s lời, bổ sung hàng liên quan.")
        evidence = row.get("visible")
        if not isinstance(evidence, str) or not evidence.strip():
            raise ValueError(f"{row['id']}: thiếu mô tả bằng chứng trên hình.")
        out_row = {**beat, "text": phrase, "clips": clips, "edit_role": role,
                   "moment": row.get("moment"), "visual_evidence": evidence.strip(), "phrase_id": row["id"]}
        for opt_k in ("punchline_of", "punchline_audio_offset", "neutral_text"):
            if row.get(opt_k) is not None:
                out_row[opt_k] = row[opt_k]
        result.append(out_row)
    return result


def _index_rows(response, entries):
    """Join using stable IDs. Never align a partial or shuffled array by position."""
    if isinstance(response, dict):
        response = response.get("edits", [response])
    if not isinstance(response, list):
        return {}
    limits = {f"{n}.{i}": len(windows) for n, _, phrases, windows in entries
              for i in range(1, len(phrases)+1)}
    owners = {k: entry[1] for entry in entries for k in _keys(entry)}
    valid, conflicts = {}, set()
    for row in response:
        if not isinstance(row, dict):
            continue
        key = _norm_phrase_id(row.get("id"), limits)
        role = _norm_role(row.get("role"))
        if not key or role not in ROLES:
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
        peak = _as_strict_int(row.get("key_row"))
        if peak is None or peak not in {p["row"] for p in picks}:
            peak = None
        raw_sup = row.get("support") if isinstance(row.get("support"), list) else []
        sup_ints = [sv for sv in (_as_strict_int(x) for x in raw_sup) if sv is not None and 1 <= sv <= limits[key]]
        mom = _norm_moment(row.get("moment"))
        reaction = _as_strict_int(row.get("reaction_row"))
        if mom == "adult_romance":
            pair = owners[key].get("adult_pair")
            if (not pair or row.get("confirmed_pair") != pair or row.get("safe_mutual") is not True
                    or owners[key].get("flashback") or owners[key].get("is_intro") or not peak):
                continue
        elif mom == "adult_charm":
            adults = owners[key].get("verified_adults")
            if not adults or owners[key].get("flashback"):
                # Unknown/minor age or flashback: downgrade safely to neutral instead of dropping the scene!
                mom = "normal"
                reaction = None
        if (mom not in ("impact", "reveal", "emotion", "comedy", "romance", "adult_charm", "adult_romance")
                or type(reaction) is not int or not peak or reaction <= peak
                or reaction not in {p["row"] for p in picks}):
            reaction = None
        visual_cue_row = _as_strict_int(row.get("visual_cue_row"))
        if type(visual_cue_row) is not int or visual_cue_row not in {p["row"] for p in picks}:
            visual_cue_row = None
        punchline_of = None
        raw_po = row.get("punchline_of")
        if isinstance(raw_po, str) and raw_po.strip():
            po_norm = _norm_phrase_id(raw_po, limits) or raw_po.strip().lstrip("Bb")
            if po_norm and po_norm != key:
                punchline_of = po_norm
        punchline_offset = None
        raw_off = row.get("punchline_audio_offset")
        if isinstance(raw_off, (int, float)) and not isinstance(raw_off, bool) and math.isfinite(float(raw_off)) and float(raw_off) >= 0.0:
            punchline_offset = round(float(raw_off), 3)
        neutral_text = None
        raw_nt = row.get("neutral_text")
        if isinstance(raw_nt, str) and raw_nt.strip():
            neutral_text = raw_nt.strip()
        idx_entry = {**row, "id": key, "role": role, "moment": mom, "shots": picks, "key_row": peak,
                     "reaction_row": reaction, "visual_cue_row": visual_cue_row, "support": sup_ints}
        if punchline_of is not None:
            idx_entry["punchline_of"] = punchline_of
        if punchline_offset is not None:
            idx_entry["punchline_audio_offset"] = punchline_offset
        if neutral_text is not None:
            idx_entry["neutral_text"] = neutral_text
        valid[key] = idx_entry
    return {key:row for key,row in valid.items() if key not in conflicts}


def _diagnose_dropped_rows(response, entries, requested, accepted_keys):
    """Return compact diagnostic tags explaining why requested phrase IDs were not accepted."""
    missing = sorted(requested - set(accepted_keys))
    if not missing:
        return ""
    if isinstance(response, dict):
        items = response.get("edits", [response])
    else:
        items = response
    if not isinstance(items, list):
        return f"non_list({type(response).__name__})"
    limits = {f"{n}.{i}": len(windows) for n, _, phrases, windows in entries
              for i in range(1, len(phrases)+1)}
    by_key = {}
    for row in items:
        if not isinstance(row, dict):
            continue
        k = _norm_phrase_id(row.get("id"), limits)
        if k:
            by_key[k] = row
    notes = []
    for k in missing[:6]:
        row = by_key.get(k)
        if row is None:
            notes.append(f"{k}=omitted")
            continue
        role = _norm_role(row.get("role"))
        if role not in ROLES:
            raw_r = str(row.get("role") or "").strip().lower()
            notes.append(f"{k}=bad_role({raw_r[:16]})")
            continue
        if not isinstance(row.get("visible"), str) or not row["visible"].strip():
            notes.append(f"{k}=no_visible")
            continue
        try:
            picks = _continuous_picks(row)
        except ValueError:
            notes.append(f"{k}=bad_shots_fmt")
            continue
        if not picks:
            notes.append(f"{k}=empty_shots")
        elif any(not 1 <= p["row"] <= limits[k] for p in picks):
            notes.append(f"{k}=row_oob(max={limits[k]})")
        else:
            notes.append(f"{k}=conflict")
    return ", ".join(notes)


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


def _clamp_windows_floor(
    windows: list[tuple[float, float]],
    min_lo: float = 0.0,
    max_hi: float = 0.0,
    *,
    min_span: float = 0.30,
) -> list[tuple[float, float]]:
    lo_f = max(0.0, float(min_lo or 0.0))
    hi_f = float(max_hi or 0.0)
    out: list[tuple[float, float]] = []
    for a, b in (windows or []):
        a2 = max(lo_f, float(a))
        b2 = min(float(b), hi_f) if hi_f > 0.0 else float(b)
        if b2 - a2 >= min_span:
            out.append((round(a2, 3), round(b2, 3)))
    return out


def _available_event_spans(
    sb, n: int, beat: dict, min_lo: float = 0.0, max_hi: float = 0.0,
) -> list[tuple[float, float]]:
    """Compute all clean, unused, non-blackout footage inside beat n's event boundary."""
    blackouts = sb.get("blackouts", []) if sb else []
    is_fb = bool(beat.get("flashback"))
    floor_lo = 0.0 if is_fb else max(0.0, float(min_lo))
    ceil_hi = 0.0 if is_fb else max(0.0, float(max_hi))
    if sb is not None and 1 <= n <= len(sb.get("beats") or []):
        beats = sb.get("beats") or []
        src_dur = float(sb.get("source_duration") or 0.0)
        hi_cap = src_dur if sb.get("safe_end_clamped") else max(src_dur - 1.0, 0.0)
        if ceil_hi > 0.0:
            hi_cap = min(hi_cap, ceil_hi) if hi_cap > 0.0 else ceil_hi
        lo, hi = floor_lo, max(hi_cap, 0.0)
        if not is_fb:
            prev = next((b for b in reversed(beats[:n - 1]) if not b.get("flashback") and b.get("clips")), None)
            nxt = next((b for b in beats[n:] if not b.get("flashback") and b.get("clips")), None)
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
    src_cap = float((sb or {}).get("source_duration") or 0.0)
    if ceil_hi > 0.0:
        src_cap = min(src_cap, ceil_hi) if src_cap > 0.0 else ceil_hi
    clamped = []
    for c in (beat.get("clips") or []):
        lo_c = max(floor_lo, float(c["start"]))
        hi_c = min(float(c["end"]), src_cap) if src_cap > 0.0 else float(c["end"])
        if hi_c > lo_c + 0.25:
            clamped.append({"start": lo_c, "end": hi_c})
    return _merge_spans(clamped, blackouts)


def _rescue_nearby(
    sb, entry, timed, min_lo: float = 0.0, *, max_hi: float = 0.0, safe_end_sec: float = 0.0,
):
    """Last-resort recovery for a beat whose own clips are slightly shorter than its TTS voiceover.
    Expands ONLY into unused non-blackout footage between neighboring beats (never crosses neighbors).
    """
    n, beat, phrases, _ = entry
    rows = [dict(id=k, shots=[], visible="", role="setting") for k in _keys(entry)]
    blackouts = sb.get("blackouts", []) if sb else []
    is_fb = bool(beat.get("flashback"))
    floor_lo = 0.0 if is_fb else max(0.0, float(min_lo))
    cap = float(safe_end_sec or 0.0)
    ceil_hi = 0.0 if is_fb else max(0.0, float(max_hi))
    eff_cap = min(cap, ceil_hi) if (cap > 0.0 and ceil_hi > 0.0) else (ceil_hi or cap)
    # Tier 1: nearby_clips expansion (respects midpoints to prev/next beats and blackouts)
    if sb is not None and 1 <= n <= len(sb.get("beats") or []):
        for pad_s in (14, 28):
            try:
                expanded = nearby_clips(sb, n - 1, seconds=pad_s)
                clamped = []
                for c in expanded:
                    lo_c = max(floor_lo, float(c["start"]))
                    hi_c = min(float(c["end"]), eff_cap) if eff_cap > 0.0 else float(c["end"])
                    if hi_c > lo_c + 0.25:
                        clamped.append({"start": lo_c, "end": hi_c})
                spans = _merge_spans(clamped, blackouts)
                if eff_cap > 0.0:
                    spans = _clamp_windows_to_bounds(spans, eff_cap)
                if spans:
                    b_copy = {**beat, "clips": [{"start": a, "end": b} for a, b in spans]}
                    return _fit_phrases(b_copy, phrases, rows, spans, timed, context=True)
            except ValueError:
                pass
        # Tier 2: full unused gap between previous beat end and next beat start (still zero-repeat!)
        spans = _available_event_spans(sb, n, beat, min_lo=floor_lo, max_hi=ceil_hi)
        if eff_cap > 0.0:
            spans = _clamp_windows_to_bounds(spans, eff_cap)
        if spans:
            b_copy = {**beat, "clips": [{"start": a, "end": b} for a, b in spans]}
            return _fit_phrases(b_copy, phrases, rows, spans, timed, context=True)
    raise ValueError(f"Đoạn {n} không đủ hình liền kề ngoài OP/ED để bù thời lượng lời.")


def _review_only(entry, timed, *, min_lo: float = 0.0, max_hi: float = 0.0, safe_end_sec: float = 0.0):
    """Retain the approved beat when cut detection removed too much footage."""
    n, beat, phrases, _ = entry
    is_fb = bool(beat.get("flashback"))
    floor_lo = 0.0 if is_fb else max(0.0, float(min_lo))
    cap = float(safe_end_sec or 0.0)
    ceil_hi = 0.0 if is_fb else max(0.0, float(max_hi))
    eff_cap = min(cap, ceil_hi) if (cap > 0.0 and ceil_hi > 0.0) else (ceil_hi or cap)
    # A whole camera take can contain several cuts. Do not cross the validated
    # storyboard boundaries or insert material from the next beat, blackout, or past video EOF.
    spans = []
    for c in sorted(beat["clips"], key=lambda c: c["start"]):
        lo = max(floor_lo, float(c["start"]), spans[-1][1] if spans else 0.0)
        hi = min(float(c["end"]), eff_cap) if eff_cap > 0.0 else float(c["end"])
        if hi-lo > .25:
            spans.append((round(lo, 3), round(hi, 3)))
    if eff_cap > 0.0:
        spans = _clamp_windows_to_bounds(spans, eff_cap)
    b_copy = {**beat, "clips": [{"start": a, "end": b} for a, b in spans]}
    rows = [dict(id=k, shots=[], visible="", role="setting") for k in _keys(entry)]
    return _fit_phrases(b_copy, phrases, rows, spans, timed, context=True)


def _source_rows(sb, index, cuts, timed, *, min_lo: float = 0.0, max_hi: float = 0.0):
    beat = sb["beats"][index]
    is_fb = bool(beat.get("flashback"))
    floor_lo = 0.0 if is_fb else max(0.0, float(min_lo))
    ceil_hi = 0.0 if is_fb else max(0.0, float(max_hi))
    windows = candidate_windows(beat["clips"], cuts, max_rows=20)
    if floor_lo > 0.0 or ceil_hi > 0.0:
        windows = _clamp_windows_floor(windows, floor_lo, ceil_hi)
    required = sum(timed[f"{index+1}.{i}"]["audio_dur"]+.10
                   for i,_ in enumerate(narration_phrases(beat["text"]),1))
    if sum(b-a for a,b in windows) < required * .80:
        # Show neighbouring unused footage to the model only when needed.
        # Keep original IDs stable across retries. Never use it as a fallback.
        extra = []
        for (a,b), wide in zip(sorted((c["start"],c["end"]) for c in beat["clips"]),
                              nearby_clips(sb,index)):
            if wide["start"] < a:
                ea = max(floor_lo, wide["start"])
                eb = min(a, ceil_hi) if ceil_hi > 0.0 else a
                if eb - ea >= 0.35:
                    extra.append({"start": ea, "end": eb})
            if wide["end"] > b:
                ea = max(floor_lo, b)
                eb = min(wide["end"], ceil_hi) if ceil_hi > 0.0 else wide["end"]
                if eb - ea >= 0.35:
                    extra.append({"start": ea, "end": eb})
        extra_wins = candidate_windows(extra, cuts, max_rows=6)
        if floor_lo > 0.0 or ceil_hi > 0.0:
            extra_wins = _clamp_windows_floor(extra_wins, floor_lo, ceil_hi)
        windows = sorted(windows + extra_wins)
    return windows


def _expanded_event_windows(
    sb, n: int, beat: dict, cuts: list[float], min_lo: float = 0.0, max_hi: float = 0.0,
) -> list[tuple[float, float]]:
    """Build clean camera-cut windows across unused non-blackout footage in beat n's same-event boundary."""
    spans = _available_event_spans(sb, n, beat, min_lo=min_lo, max_hi=max_hi)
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
    """Small, revalidated per-beat decisions, portable across ephemeral runners.

    Keys depend strictly on (source signature, beat text/clips, candidate windows),
    NOT volatile neural-TTS audio_dur. On restore, every saved decision is still
    strictly re-validated and re-timed against the current run's audio durations.
    """
    def __init__(self, path, signature):
        self.path = path
        self.signature = signature
        self.rows = {}
        self.durs = {}
        try:
            saved = json.loads(path.read_text(encoding="utf-8"))
            if (isinstance(saved, dict) and saved.get("signature") == signature
                    and isinstance(saved.get("rows"), dict)):
                self.rows = saved["rows"]
                if isinstance(saved.get("durs"), dict):
                    self.durs = saved["durs"]
        except (OSError, ValueError):
            pass

    @staticmethod
    def _win_sig(windows):
        return [[round(float(a), 3), round(float(b), 3)] for a, b in (windows or [])]

    @classmethod
    def key(cls, entry, timed=None):
        n, beat, phrases, windows = entry
        payload = [int(n), beat.get("text", ""), beat.get("clips", []), list(phrases), cls._win_sig(windows)]
        return hashlib.sha256(json.dumps(payload, sort_keys=True, ensure_ascii=False).encode()).hexdigest()

    @staticmethod
    def _durs_within_jitter(saved_durs, entry, timed):
        """Allow small neural-TTS jitter (<=0.35s or 18%), reject material duration changes (e.g. 2s -> 3s)."""
        if not isinstance(saved_durs, dict):
            return True
        for k in _keys(entry):
            if k not in timed or k not in saved_durs:
                return False
            old_d = float(saved_durs[k])
            cur_d = float(timed[k]["audio_dur"])
            if abs(cur_d - old_d) > max(0.35, old_d * 0.18):
                return False
        return True

    @staticmethod
    def _chosen_fits_timed(chosen, entry, timed, *, safe_end_sec: float = 0.0, min_lo: float = 0.0):
        """Strictly verify saved verified_insert/expanded_vision clips still cover current TTS durations and video bounds."""
        keys = _keys(entry)
        if not isinstance(chosen, list) or len(chosen) != len(keys):
            return False
        cap = float(safe_end_sec or 0.0)
        is_fb = bool(entry[1].get("flashback"))
        used_end = -1.0 if is_fb else max(-1.0, float(min_lo or 0.0))
        for row, k in zip(chosen, keys):
            if not isinstance(row, dict) or row.get("phrase_id") != k or k not in timed:
                return False
            clips = row.get("clips") or []
            if not clips:
                return False
            total = 0.0
            for c in clips:
                if not isinstance(c, dict):
                    return False
                try:
                    a, b = float(c.get("start", 0.0)), float(c.get("end", 0.0))
                except (TypeError, ValueError):
                    return False
                if a < 0.0 or b <= a or (a < used_end - 0.001 and not is_fb):
                    return False
                if cap > 0.0 and b > cap + 1e-3:
                    return False
                if "focus" in c and c["focus"] is not None:
                    try:
                        f_val = float(c["focus"])
                    except (TypeError, ValueError):
                        return False
                    if not (a - 1e-3 <= f_val <= b + 1e-3):
                        return False
                if not is_fb:
                    used_end = b
                total += b - a
            dur = float(timed[k]["audio_dur"]) + 0.10
            if total < dur * 0.74 - 0.005:
                return False
        return True

    def restore(self, entry, timed, *, safe_end_sec: float = 0.0, min_lo: float = 0.0):
        k_hash = self.key(entry, timed)
        item = self.rows.get(k_hash)
        if item is None or not self._durs_within_jitter(self.durs.get(k_hash), entry, timed):
            return None
        cap = float(safe_end_sec or 0.0)
        floor_lo = 0.0 if entry[1].get("flashback") else max(0.0, float(min_lo or 0.0))
        if isinstance(item, list):
            try:
                decoded = decode_edit({"edits": item}, [entry], timed)
                if cap > 0.0 or floor_lo > 0.0 or any("focus" in c for r in decoded for c in (r.get("clips") or [])):
                    if not self._chosen_fits_timed(decoded, entry, timed, safe_end_sec=cap, min_lo=floor_lo):
                        return None
                return decoded
            except (ValueError, TypeError, KeyError, IndexError, AttributeError, OverflowError):
                return None
        if isinstance(item, dict) and item.get("kind") == "chosen":
            if item.get("windows") == self._win_sig(entry[3]):
                chosen = item.get("chosen")
                if self._chosen_fits_timed(chosen, entry, timed, safe_end_sec=cap, min_lo=floor_lo):
                    return [dict(r) for r in chosen]
        return None

    def _flush(self):
        tmp = self.path.with_suffix(".json.tmp")
        try:
            tmp.write_text(json.dumps({"signature": self.signature, "rows": self.rows, "durs": self.durs},
                                      ensure_ascii=False), encoding="utf-8")
            tmp.replace(self.path)
        except OSError as exc:
            print(f"[SCENE_RESUME] Không lưu được tiến độ ({type(exc).__name__})", flush=True)

    def save(self, entry, timed, records):
        k_hash = self.key(entry, timed)
        self.rows[k_hash] = records
        self.durs[k_hash] = {k: round(float(timed[k]["audio_dur"]), 3) for k in _keys(entry) if k in timed}
        self._flush()

    def save_chosen(self, entry, chosen, timed=None):
        if any(b.get("match_method") in ("context", "tightened_evidence") for b in chosen):
            return
        k_hash = self.key(entry)
        self.rows[k_hash] = {
            "kind": "chosen",
            "windows": self._win_sig(entry[3]),
            "chosen": chosen,
        }
        if timed is not None:
            self.durs[k_hash] = {k: round(float(timed[k]["audio_dur"]), 3) for k in _keys(entry) if k in timed}
        self._flush()


def _trim_beat_rows_to_floor(
    beat_rows: list[dict[str, Any]],
    floor_lo: float,
    timed: dict[str, Any] | None = None,
    *,
    min_clip_span: float = 0.25,
) -> list[dict[str, Any]] | None:
    """Safely trim leading source-time overlap (< floor_lo) from a non-flashback beat's rows.

    Returns deep-copied trimmed rows ONLY when every key_shot, reaction_shot, and visual_cue
    focus stays inside its trimmed clip AND every phrase keeps >= 0.74x spoken coverage.
    Otherwise returns None so callers re-select clean footage starting >= floor_lo.
    """
    if not beat_rows:
        return None
    out_rows: list[dict[str, Any]] = []
    cur_lo = max(0.0, float(floor_lo or 0.0))
    for row in beat_rows:
        r_copy = dict(row)
        if r_copy.get("flashback"):
            r_copy["clips"] = [dict(c) for c in (r_copy.get("clips") or [])]
            out_rows.append(r_copy)
            continue
        new_clips: list[dict[str, Any]] = []
        for c in (r_copy.get("clips") or []):
            a, b = float(c["start"]), float(c["end"])
            is_marked = bool(c.get("key_shot") or c.get("reaction_shot") or c.get("milestone") == "visual_cue")
            if b <= cur_lo + min_clip_span:
                if is_marked:
                    return None
                continue
            c2 = dict(c)
            if a < cur_lo - 0.001:
                if is_marked and c2.get("focus") is not None and float(c2["focus"]) < cur_lo - 0.05:
                    return None
                a = round(cur_lo, 3)
                if b - a < min_clip_span:
                    if is_marked:
                        return None
                    continue
                c2["start"] = a
                if "focus" in c2 and c2["focus"] is not None:
                    c2["focus"] = round(max(a, min(b, float(c2["focus"]))), 3)
            new_clips.append(c2)
            cur_lo = max(cur_lo, b)
        if not new_clips:
            return None
        pid = str(r_copy.get("phrase_id") or "")
        if isinstance(timed, dict) and pid in timed:
            req_dur = float(timed[pid]["audio_dur"]) + 0.10
            avail = sum(float(c["end"]) - float(c["start"]) for c in new_clips)
            if avail < req_dur * 0.74 - 0.005:
                return None
        r_copy["clips"] = new_clips
        out_rows.append(r_copy)
    return out_rows


def _has_non_fb_overlap(rows: list[dict[str, Any]], *, min_lo: float = 0.0) -> bool:
    """Return True if any non-flashback clip starts before min_lo or a preceding non-flashback clip's end."""
    cur_end = max(0.0, float(min_lo or 0.0))
    for row in (rows or []):
        if not isinstance(row, dict) or row.get("flashback"):
            continue
        for c in (row.get("clips") or []):
            a, b = float(c["start"]), float(c["end"])
            if a < cur_end - 0.001:
                return True
            cur_end = max(cur_end, b)
    return False


def _enforce_non_overlapping_beats(
    rows: list[dict[str, Any]],
    timed: dict[str, Any] | None = None,
    *,
    min_lo: float = 0.0,
    source: Any = None,
    ep_num: int = 0,
    bounds: dict[str, Any] | None = None,
    strict_raise: bool = False,
) -> list[dict[str, Any]]:
    """Enforce strict zero-repeat chronology across non-flashback rows (<= 1ms tolerance matching _matched_shots).

    Safely trims leading margin overlaps when all markers and >= 0.74x spoken durations remain intact.
    When trimming would lose a marker or drop below spoken duration, raises a targeted recoverable
    FrameExtractError(insufficient_duration=True, is_eof=False) inside match_storyboard's recovery loop
    (or ValueError when strict_raise=True at final return).
    """
    out: list[dict[str, Any]] = []
    cur_end = max(0.0, float(min_lo or 0.0))
    for row in (rows or []):
        if not isinstance(row, dict) or row.get("flashback"):
            out.append(row)
            continue
        clips = row.get("clips") or []
        if not clips:
            out.append(row)
            continue
        first_a = min(float(c["start"]) for c in clips)
        if first_a < cur_end - 0.001:
            trimmed = _trim_beat_rows_to_floor([row], cur_end, timed)
            if trimmed is not None:
                row = trimmed[0]
            else:
                pid = str(row.get("phrase_id") or "")
                if strict_raise or source is None:
                    raise ValueError(
                        f"Cụm {pid or '?'} dùng lại khung hình nguồn ({first_a:.3f}s < {cur_end:.3f}s)."
                    )
                safe_end = float((bounds or {}).get("safe_end_sec") or 0.0)
                err = _bounds_eof_error(
                    source, pid, list(clips), safe_end, ep_num=ep_num, bounds=bounds,
                    detail=(
                        f"cụm {pid} chồng khung hình nguồn với cụm trước ({first_a:.2f}s < {cur_end:.2f}s), "
                        f"cần chọn lại cảnh sạch không trùng"
                    ),
                )
                err.is_eof = False
                err.failed_phrase_id = pid
                err.insufficient_duration = True
                raise err
        out.append(row)
        cur_end = max(cur_end, max(float(c["end"]) for c in (row.get("clips") or [])))
    return out


def _choose_batch(router, entries, source, folder, pool, subs, timed, prompt, *, sb=None, min_lo: float = 0.0, resynth_beat=None, cuts=None, memo=None, ep_num: int = 0, bounds: dict | None = None):
    """Commit good beats once. Ask for missing IDs only, keeping the same row numbers."""
    rows, finished, problems, sheets = {}, {}, {}, {}
    provider = "storyboard"
    safe_end = float((bounds or {}).get("safe_end_sec") or 0.0)
    floor_base = max(0.0, float(min_lo or 0.0))
    if safe_end > 0.0 or floor_base > 0.0:
        clamped_entries = []
        for entry in entries:
            n, beat, phrases, windows = entry
            is_fb = bool(beat.get("flashback"))
            c_wins = list(windows)
            if not is_fb and floor_base > 0.0:
                c_wins = _clamp_windows_floor(c_wins, floor_base)
            if safe_end > 0.0:
                c_wins = _clamp_windows_to_bounds(c_wins, safe_end)
            if not c_wins and windows and sb is not None:
                alt_spans = _available_event_spans(sb, n, beat, min_lo=(0.0 if is_fb else floor_base))
                alt_wins = candidate_windows([{"start": a, "end": b} for a, b in alt_spans], cuts or [], max_rows=12)
                c_wins = _clamp_windows_to_bounds(alt_wins, safe_end) if safe_end > 0.0 else alt_wins
            if c_wins and c_wins != list(windows):
                if safe_end > 0.0 and any(b > safe_end + 1e-3 for _, b in windows):
                    print(
                        f"[WINDOW_EOF_CLAMP ep{ep_num:02d}] Đoạn {n}: đã cắt cửa sổ vượt cuối video về <= {safe_end:.2f}s ({len(c_wins)} hàng).",
                        flush=True,
                    )
            elif not c_wins and windows and safe_end > 0.0 and all(a >= safe_end - 0.30 for a, _ in windows):
                print(
                    f"[WINDOW_EOF_EMPTY ep{ep_num:02d}] Đoạn {n}: toàn bộ cửa sổ ({windows}) nằm sau cuối video ({safe_end:.2f}s).",
                    flush=True,
                )
                raise FrameExtractError(
                    f"Lỗi tách khung hình FFmpeg (tập {ep_num or '?'}, mốc {windows[0][0]:.2f}s, {Path(source).name}): toàn bộ cửa sổ đoạn {n} vượt cuối track video ({safe_end:.2f}s)",
                    source_name=Path(source).name,
                    timestamp=float(windows[0][0]),
                    episode=ep_num,
                    is_eof=True,
                    bounds=bounds,
                )
            clamped_entries.append((n, beat, phrases, c_wins))
        entries = clamped_entries
    if memo is not None:
        memo_lo = floor_base
        for entry in entries:
            e_n, e_beat = entry[0], entry[1]
            e_fb = bool(e_beat.get("flashback"))
            try:
                cached = memo.restore(entry, timed, safe_end_sec=safe_end, min_lo=(0.0 if e_fb else memo_lo))
            except TypeError:
                try:
                    cached = memo.restore(entry, timed, safe_end_sec=safe_end)
                except TypeError:
                    cached = memo.restore(entry, timed)
            if cached:
                finished[e_n] = cached
                if not e_fb:
                    c_ends = [float(c["end"]) for b in cached for c in (b.get("clips") or [])]
                    if c_ends:
                        memo_lo = max(memo_lo, max(c_ends))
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
                try:
                    sheets[n] = evidence_sheet(source, windows, n, folder, pool, ep_num=ep_num, bounds=bounds)
                except TypeError:
                    sheets[n] = evidence_sheet(source, windows, n, folder, pool)
            images.append(sheets[n])
            keys = _keys(entry)
            missing = [k for k in keys if k not in rows]
            wanted = missing or keys
            requested.update(wanted)
            lines = [f"{k} ({timed[k]['audio_dur']:.2f}s): {p}" for k,p in zip(keys,phrases)]
            dialogue = _timed_dialogue(subs, windows, phrases, keys)
            durations = ", ".join(f"{i}={b-a:.2f}s" for i,(a,b) in enumerate(windows,1))
            pair_hint = f" — adult_pair={json.dumps(beat['adult_pair'], ensure_ascii=False)}" if beat.get("adult_pair") else ""
            if beat.get("verified_adults"):
                pair_hint += f" — verified_adults={json.dumps(beat['verified_adults'], ensure_ascii=False)}"
            notes.append(f"B{n}{pair_hint} — thời lượng từng hàng: {durations}\n" + "\n".join(lines)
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
        diag = _diagnose_dropped_rows(raw, pending, requested, incoming.keys())
        prob_notes = [f"B{n}: {problems[n]}" for n in sorted(problems) if n not in finished and problems.get(n)]
        extra_parts = [p for p in (diag, "; ".join(prob_notes[:3])) if p]
        diag_part = f" ({' | '.join(extra_parts)[:240]})" if extra_parts else ""
        print(f"[SCENE_IDS] Lần {attempt+1}: nhận {len(requested & incoming.keys())}/{len(requested)} mã,"
              f" đã khớp {len(finished)}/{len(entries)} đoạn.{diag_part}", flush=True)
        if len(finished) == len(entries):
            break
    running_lo = floor_base
    for idx_e, entry in enumerate(entries):
        n, beat, phrases, windows = entry
        is_fb = bool(beat.get("flashback"))
        # Upper bound from the next later already-finished non-flashback beat in this batch
        next_fin_lo = 0.0
        if not is_fb:
            for later_entry in entries[idx_e + 1:]:
                ln, lbeat = later_entry[0], later_entry[1]
                if lbeat.get("flashback") or ln not in finished:
                    continue
                l_starts = [float(c["start"]) for b in finished[ln] for c in (b.get("clips") or [])]
                if l_starts:
                    next_fin_lo = max(0.0, min(l_starts) - 0.05)
                    break
        if n in finished:
            if not is_fb:
                starts = [float(c["start"]) for b in finished[n] for c in (b.get("clips") or [])]
                if starts and min(starts) < running_lo - 0.001:
                    trimmed = _trim_beat_rows_to_floor(finished[n], running_lo, timed)
                    if trimmed is not None:
                        finished[n] = trimmed
                    else:
                        finished.pop(n, None)
                        print(
                            f"[SCENE_OVERLAP_EVICT ep{ep_num:02d}] Đoạn {n}: cảnh khớp trước chồng lên mốc {running_lo:.2f}s -> chọn lại từ >= {running_lo:.2f}s.",
                            flush=True,
                        )
            if n in finished:
                if not is_fb:
                    ends = [float(c["end"]) for b in finished[n] for c in b.get("clips") or []]
                    if ends:
                        running_lo = max(running_lo, max(ends))
                continue
        eff_lo = 0.0 if is_fb else running_lo
        eff_wins = _clamp_windows_floor(windows, eff_lo) if eff_lo > 0.0 else list(windows)
        if not is_fb and eff_lo > 0.0 and windows and windows[0][0] < eff_lo - 0.001:
            ordered = [dict(id=k, shots=[], visible="", role="setting") for k in _keys(entry)]
        else:
            ordered = [rows.get(k, dict(id=k, shots=[], visible="", role="setting")) for k in _keys(entry)]
        candidate = None
        try:
            if not eff_wins:
                raise ValueError(f"Đoạn {n} không còn cửa sổ sau mốc {eff_lo:.2f}s.")
            candidate = _fit_phrases(beat, phrases, ordered, eff_wins, timed, context=True)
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
                exp_wins = _clamp_windows_to_bounds(
                    _expanded_event_windows(sb, n, beat, cuts or [], min_lo=eff_lo, max_hi=next_fin_lo),
                    safe_end,
                )
                if not exp_wins and next_fin_lo > 0.0:
                    exp_wins = _clamp_windows_to_bounds(
                        _expanded_event_windows(sb, n, beat, cuts or [], min_lo=eff_lo, max_hi=0.0),
                        safe_end,
                    )
                has_new_angles = bool(
                    exp_wins and (
                        sum(b - a for a, b in exp_wins) > sum(b - a for a, b in eff_wins) + 0.3
                        or (len(exp_wins) > len(eff_wins) and sum(b - a for a, b in exp_wins) >= sum(b - a for a, b in eff_wins) - 0.1)
                        or (not eff_wins)
                    )
                )
                if has_new_angles:
                    try:
                        try:
                            exp_sheet_path = evidence_sheet(source, exp_wins, f"{n}_exp", folder, pool, ep_num=ep_num, bounds=bounds)
                        except TypeError:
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
                            if memo is not None and eff_wins == list(windows):
                                memo.save_chosen(entry, fitted_exp, timed=timed)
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
                if candidate is not None and (
                    is_fb
                    or next_fin_lo <= 0.0
                    or max((float(c["end"]) for b in candidate for c in (b.get("clips") or [])), default=0.0) <= next_fin_lo + 0.05
                ):
                    finished[n] = candidate
                    rescued = True
            if not rescued:
                for try_hi in ([next_fin_lo, 0.0] if next_fin_lo > 0.0 else [0.0]):
                    try:
                        finished[n] = _review_only(entry, timed, min_lo=eff_lo, max_hi=try_hi, safe_end_sec=safe_end)
                        rescued = True
                        break
                    except ValueError as err_rev:
                        error = err_rev
            if not rescued and sb is not None:
                for try_hi in ([next_fin_lo, 0.0] if next_fin_lo > 0.0 else [0.0]):
                    try:
                        finished[n] = _rescue_nearby(sb, entry, timed, min_lo=eff_lo, max_hi=try_hi, safe_end_sec=safe_end)
                        print(f"[SCENE_RESCUE] Đoạn {n}: đã tự mở rộng cảnh liền kề an toàn (không trùng/không OP-ED).", flush=True)
                        rescued = True
                        break
                    except ValueError:
                        pass

            # Tier 3 (4/11 beat 20.1 & Firefly 26.4 regression recovery): when real non-blackout footage
            # in this event is physically shorter than spoken audio, tighten/rewrite ONLY this beat grounded
            # in visual evidence + dialogue, re-synthesize ONLY this beat's voice, and re-fit strictly!
            if not rescued and resynth_beat is not None:
                avail_spans = _available_event_spans(sb, n, beat, min_lo=eff_lo, max_hi=next_fin_lo)
                if safe_end > 0.0:
                    avail_spans = _clamp_windows_to_bounds(avail_spans, safe_end)
                if (not avail_spans or sum(b - a for a, b in avail_spans) < 1.5) and next_fin_lo > 0.0:
                    avail_spans = _available_event_spans(sb, n, beat, min_lo=eff_lo, max_hi=0.0)
                    if safe_end > 0.0:
                        avail_spans = _clamp_windows_to_bounds(avail_spans, safe_end)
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
                running_lo = max(running_lo, max(ends))
    return [b for n, *_ in entries for b in finished[n]], provider


def _is_valid_chosen_batch(
    chosen: Any,
    entries: list[Any],
    timed: dict[str, Any],
    *,
    safe_end_sec: float = 0.0,
    min_lo: float = 0.0,
) -> bool:
    """Validate an entire cached `edit_*.json` batch against expected IDs, video EOF bounds, focus bounds, min_lo, and audio durations."""
    if not isinstance(chosen, list) or not chosen:
        return False
    expected = [k for entry in entries for k in _keys(entry)]
    if len(chosen) != len(expected):
        return False
    cap = float(safe_end_sec or 0.0)
    used_end = max(-1.0, float(min_lo or 0.0))
    for row, exp_k in zip(chosen, expected):
        if not isinstance(row, dict) or row.get("phrase_id") != exp_k or exp_k not in timed:
            return False
        clips = row.get("clips") or []
        if not isinstance(clips, list) or not clips:
            return False
        is_fb = bool(row.get("flashback"))
        total = 0.0
        for c in clips:
            if not isinstance(c, dict):
                return False
            try:
                a, b = float(c["start"]), float(c["end"])
            except (KeyError, TypeError, ValueError):
                return False
            if a < 0.0 or b <= a or (a < used_end - 0.001 and not is_fb):
                return False
            if cap > 0.0 and b > cap + 1e-3:
                return False
            if "focus" in c and c["focus"] is not None:
                try:
                    f_val = float(c["focus"])
                except (TypeError, ValueError):
                    return False
                if not (a - 1e-3 <= f_val <= b + 1e-3):
                    return False
            if not is_fb:
                used_end = b
            total += b - a
        dur = float(timed[exp_k]["audio_dur"]) + 0.10
        if total < dur * 0.74 - 0.005:
            return False
    return True


def _verify_rescue_shots(
    chosen,
    router,
    source,
    folder,
    pool,
    subs,
    *,
    ep_num: int = 0,
    bounds: dict | None = None,
    timed: dict | None = None,
):
    """Check the exact clamped images of uncertain inserts or re-voiced lines before rendering."""
    pending = [b for b in chosen if b.get("match_method") in ("context", "tightened_evidence")]
    if not pending:
        return chosen
    src_path = Path(source) if source else None
    eff_bounds = bounds
    if eff_bounds is None and src_path is not None and src_path.is_file():
        eff_bounds = probe_media_bounds(src_path)
    safe_end = float((eff_bounds or {}).get("safe_end_sec") or 0.0)
    approved = {}
    for start in range(0, len(pending), 4):
        batch = pending[start:start+4]
        batch_keys = {b["phrase_id"] for b in batch}
        # Build ONE canonical clamped clip/window list per beat BEFORE calling AI or drawing sheets!
        canon_by_key: dict[str, tuple[list[dict], list[tuple[float, float]]]] = {}
        for b in batch:
            key = b["phrase_id"]
            raw_clips = list(b.get("clips") or [])
            eff_clips = _clamp_clip_dicts(raw_clips, safe_end)
            if not eff_clips:
                err = _bounds_eof_error(
                    source, key, raw_clips, safe_end, ep_num=ep_num, bounds=eff_bounds,
                    detail=f"toàn bộ cảnh xác minh cụm {key} nằm ngoài hình hợp lệ (safe_end={safe_end:.2f}s)",
                )
                err.failed_phrase_id = key
                raise err
            if isinstance(timed, dict) and key in timed:
                req_dur = float(timed[key]["audio_dur"]) + 0.10
                min_needed = req_dur * 0.74 - 0.005
                avail = sum(float(c["end"]) - float(c["start"]) for c in eff_clips)
                if avail < min_needed:
                    actually_eof = bool(safe_end > 0.0 and any(float(c.get("end") or 0.0) > safe_end + 0.01 for c in raw_clips))
                    if actually_eof:
                        err = _bounds_eof_error(
                            source, key, raw_clips, safe_end, ep_num=ep_num, bounds=eff_bounds,
                            detail=(
                                f"cụm {key} thiếu thời lượng hình hợp lệ sau khi kẹp cuối video "
                                f"({avail:.2f}s < {req_dur * 0.74:.2f}s cần cho {float(timed[key]['audio_dur']):.2f}s lời)"
                            ),
                        )
                    else:
                        err = _bounds_eof_error(
                            source, key, raw_clips, safe_end, ep_num=ep_num, bounds=eff_bounds,
                            detail=(
                                f"cụm {key} thiếu thời lượng hình hợp lệ cùng sự kiện "
                                f"({avail:.2f}s < {req_dur * 0.74:.2f}s cần cho {float(timed[key]['audio_dur']):.2f}s lời)"
                            ),
                        )
                        err.is_eof = False
                    err.failed_phrase_id = key
                    err.insufficient_duration = True
                    raise err
            eff_windows = [(float(c["start"]), float(c["end"])) for c in eff_clips]
            canon_by_key[key] = (eff_clips, eff_windows)

        notes, sheets = [], []
        for b in batch:
            key = b["phrase_id"]
            _eff_clips, eff_windows = canon_by_key[key]
            sheets.append(evidence_sheet(source, eff_windows, key, folder, pool, ep_num=ep_num, bounds=eff_bounds))
            dialogue = _timed_dialogue(subs, eff_windows, [b["text"]], [key])
            notes.append(f"B{key} ({len(eff_windows)} hàng), lời kể: {b['text']}\n{dialogue}")
        prompt = """Kiểm tra từng hàng hình cho đúng mã B. Mỗi hàng là một cảnh thực sự sắp dùng,
gồm ba ảnh theo thứ tự thời gian. Chỉ đánh dấu matches=true nếu mọi hàng đều thuộc đúng sự kiện,
đúng nhân vật, hành động và kết quả được kể. Cảnh phụ phải nối tiếp trực tiếp động tác hoặc phản ứng (lấy đà -> ra đòn -> trúng/né -> hệ quả).
Chỉ chấp nhận góc trung tính cho cảnh tình cảm cần kiểm tra lại hoặc người dưới 18/chưa rõ tuổi. Loại hình gợi dục, khỏa thân và cận cảnh soi cơ thể; KHÔNG loại cảnh chỉ vì nhân vật trưởng thành mặc trang phục nổi bật/váy đẹp kín đáo hoặc có phản ứng ngượng ngùng/hài hước tự nhiên. Không suy từ lời thoại thay cho hình. Nếu thiếu hình, sai thứ tự, mờ, khác sự việc hay không chắc, trả false.
Ghi visible là chi tiết cụ thể mắt thấy, không chép lại câu kể. rows phải liệt kê các hàng đã kiểm tra từ 1.
key_row là hàng quan trọng nhất. focus là early/middle/late. role là action/reaction/dialogue/setting/detail.
moment là impact/reveal/emotion/comedy/romance/adult_charm/normal. Trả JSON theo mẫu, giữ nguyên mã cụm (không kèm chữ B ở id):
{"checks":[{"id":"1.1","matches":true,"rows":[1,2],"visible":"...","key_row":2,"focus":"middle","role":"action","moment":"impact"}]}
""" + "\n".join(notes)
        raw, _ = router.generate_json(prompt, images=sheets, high_iq=True)
        if isinstance(raw, dict) and isinstance(raw.get("checks"), list):
            checks = raw["checks"]
        elif isinstance(raw, list):
            checks = raw
        elif isinstance(raw, dict) and len(batch) == 1 and "matches" in raw:
            checks = [raw]
        else:
            checks = []
        for b in batch:
            key = b["phrase_id"]
            eff_clips, _eff_windows = canon_by_key[key]
            records = [r for r in checks if isinstance(r, dict) and _norm_phrase_id(r.get("id"), batch_keys) == key]
            check = records[0] if len(records) == 1 else {}
            raw_seen = check.get("rows")
            seen = [_as_strict_int(i) for i in raw_seen] if isinstance(raw_seen, list) else None
            peak = _as_strict_int(check.get("key_row"))
            role = _norm_role(check.get("role"))
            focus_lbl = str(check.get("focus") or "").strip().lower()
            moment_lbl = str(check.get("moment") or "").strip().lower()
            if moment_lbl == "adult_charm" and (not b.get("verified_adults") or b.get("flashback")):
                moment_lbl = "normal"
            visible = check.get("visible")
            anchors = {"early": .16, "middle": .50, "late": .84}
            reject_why = ""
            if not check:
                raw_ids = [r.get("id") for r in checks[:4] if isinstance(r, dict)]
                raw_info = list(raw.keys())[:4] if isinstance(raw, dict) else type(raw).__name__
                reject_why = f"missing_check(n={len(records)}, raw={raw_info}, ids={raw_ids})"
            elif check.get("matches") is not True:
                reject_why = f"matches={check.get('matches')!r}"
            elif seen != list(range(1, len(eff_clips)+1)):
                reject_why = f"rows={raw_seen!r} != 1..{len(eff_clips)}"
            elif peak is None or peak not in seen:
                reject_why = f"key_row={check.get('key_row')!r}"
            elif role not in tuple(ROLES):
                reject_why = f"role={check.get('role')!r}"
            elif focus_lbl not in tuple(anchors):
                reject_why = f"focus={focus_lbl!r}"
            elif moment_lbl not in ("impact", "emotion", "reveal", "comedy", "romance", "adult_charm", "normal"):
                reject_why = f"moment={moment_lbl!r}"
            elif not isinstance(visible, str) or len(visible.strip()) < 8 or visible.strip().casefold() == b["text"].strip().casefold():
                reject_why = "visible_invalid"
            if reject_why:
                print(f"[SCENE_VERIFY_REJECT] cụm {key}: {reject_why}", flush=True)
                err = LLMUnavailableError(
                    f"Chưa xác nhận hình cho cụm {key}. Đã giữ lời và các cảnh khớp trước đó.",
                    state="unverified", retry_after_sec=300)
                err.failed_phrase_id = key
                raise err
            clips = [dict(c) for c in eff_clips]
            for i, clip in enumerate(clips, 1):
                clip["key_shot"] = i == peak
                clip.pop("reaction_shot", None)
                if i == peak:
                    clip.pop("support_only", None)
                    clip["focus"] = round(clip["start"] + (clip["end"]-clip["start"])*anchors[focus_lbl], 3)
                if safe_end > 0.0 and float(clip["end"]) > safe_end + 1e-3:
                    raise _bounds_eof_error(source, key, clips, safe_end, ep_num=ep_num, bounds=eff_bounds)
            approved[key] = {**b, "clips": clips, "match_method": "verified_insert",
                             "edit_role": role, "visual_evidence": visible.strip(), "moment": moment_lbl}
    return [approved.get(b["phrase_id"], b) for b in chosen]


def match_storyboard(router, sb, source, work_dir, subs, timed, progress=None, *, resynth_beat=None):
    from local_vision import source_signature
    ep_num = int(sb.get("episode") or 0)
    src_sig = source_signature(source, ep_num, EDIT_VERSION)
    # Keep progress signature independent of stochastic neural-TTS audio_dur and media bound clamping
    # so [SCENE_RESUME] reliably restores already-matched beats across ephemeral runners while still
    # strictly re-validating durations via decode_edit() on restore.
    signature = hashlib.sha256(json.dumps([PACE_VERSION, "row-dialogue-v2", PRODUCTION_MODEL, EDIT_VERSION, src_sig, subs,
                                          sb["beats"]],
                                         sort_keys=True, ensure_ascii=False).encode()).hexdigest()[:20]
    bounds = probe_media_bounds(Path(source)) if Path(source).is_file() else {}
    safe_end = float(bounds.get("safe_end_sec") or 0.0)
    if bounds.get("ok"):
        print(
            f"[MEDIA_BOUNDS ep{ep_num:02d}] format={bounds.get('format_duration', 0):.2f}s "
            f"video={bounds.get('video_duration', 0):.2f}s last_pts={bounds.get('last_video_pts')} "
            f"last_kf={bounds.get('last_keyframe_pts')} a_v_gap={bounds.get('audio_video_gap_sec', 0):.2f}s "
            f"safe_end={safe_end:.2f}s codec={bounds.get('video_codec')}",
            flush=True,
        )
    sb_eff = sb
    if safe_end > 0.0 and float(sb.get("source_duration") or 0.0) > safe_end:
        sb_eff = {**sb, "source_duration": safe_end, "safe_end_clamped": True}
    elif safe_end > 0.0 and float(sb.get("source_duration") or 0.0) == safe_end:
        sb_eff = {**sb, "safe_end_clamped": True}
    memo = _SceneProgress(work_dir / "scene_progress.json", signature)
    folder = work_dir / "scene_evidence" / signature
    folder.mkdir(parents=True, exist_ok=True)
    if progress:
        progress(0, len(sb["beats"]))
    # Reuse src_sig-verified camera_cuts.json from draft cache to skip redundant 2-min scdet scan
    shared_cuts_path = work_dir / "camera_cuts.json"
    cuts_path = folder / "cuts.json"
    cuts = None
    if shared_cuts_path.is_file():
        try:
            saved_cuts = json.loads(shared_cuts_path.read_text(encoding="utf-8"))
            if isinstance(saved_cuts, dict) and saved_cuts.get("src_sig") == src_sig and isinstance(saved_cuts.get("cuts"), list):
                cuts = [float(x) for x in saved_cuts["cuts"]]
        except (OSError, ValueError, TypeError):
            cuts = None
    if cuts is None and cuts_path.exists():
        try:
            cuts = [float(x) for x in json.loads(cuts_path.read_text(encoding="utf-8"))]
        except (OSError, ValueError, TypeError):
            cuts = None
    if cuts is None:
        cuts = camera_cuts(source)
        cuts_path.write_text(json.dumps(cuts), encoding="utf-8")
        try:
            tmp_c = shared_cuts_path.with_suffix(".json.tmp")
            tmp_c.write_text(json.dumps({"src_sig": src_sig, "cuts": cuts}), encoding="utf-8")
            tmp_c.replace(shared_cuts_path)
        except OSError:
            pass
    edited = []
    committed_end = 0.0
    rewritten_counts: dict[int, int] = {}
    with ThreadPoolExecutor(max_workers=2) as pool:
        for start in range(0, len(sb["beats"]), 4):
            entries = [(n, beat, narration_phrases(beat["text"]),
                        _source_rows(sb_eff, n-1, cuts, timed, min_lo=committed_end))
                       for n,beat in enumerate(sb["beats"][start:start+4], start+1)]
            cache = folder / f"edit_{start}.json"
            prompt = """Ghép từng cụm lời kể với hình trong bảng B tương ứng. Mỗi hàng là một đoạn nguồn,
ba ảnh theo thứ tự đầu, giữa, cuối. Chọn đúng người, vật, hành động và kết quả; khi nhân vật phản ứng,
chọn đúng biểu cảm ngay sau sự việc, không lấy cảnh nền thay hành động. Đối thoại phải đúng người nói/nghe. Thời lượng cạnh mã là giọng đã thu.
Chọn đủ hình để phủ toàn bộ câu. Loại logo, credit, cảnh đen và cảnh mờ khi chuyển hình.
Đi theo thứ tự thời gian trong từng beat. Có thể dùng lại cùng một hàng dài nếu hành động thật sự nối tiếp: cụm sau phải chọn mốc muộn hơn.
Để giữ hành động liền mạch, mỗi hàng chỉ cần xuất hiện một lần trong mỗi cụm lời; chọn mốc early/middle/late quan trọng nhất. Khi một góc quay quá ngắn, thêm góc khác cùng sự kiện ngay trong câu.
Không dùng một hàng chỉ vì màu hoặc chuyển động tương tự. Nếu không có hình phù hợp, trả shots rỗng.
Với tình cảm, dùng moment=romance cho góc trung tính như nét mặt, lời tỏ tình, ánh mắt. Khi có verified_adults (dù không có adult_pair hoặc không đổi quan hệ), nếu cảnh là màn xuất hiện nổi bật, trang phục đẹp/táo bạo kín đáo, thả thính, ngượng ngùng hoặc đáp trả hài hước tự nhiên của đúng người trưởng thành đó (không khỏa thân, không tình dục rõ ràng, không soi cơ thể), dùng moment=adult_charm kèm key_row ở khoảnh khắc chính và reaction_row ở phản ứng ngay sau. Khi có adult_pair và ảnh, thoại xác nhận đúng hai người trưởng thành đó ở hiện tại, tự nguyện, kín đáo, không khỏa thân hoặc tình dục rõ ràng, có thể dùng moment=adult_romance cho nụ hôn hoặc khoảnh khắc táo bạo quan trọng với câu chuyện. Chỉ khi đủ điều kiện adult_romance, ghi confirmed_pair đúng thứ tự như adult_pair và safe_mutual=true. Không đoán tuổi theo ngoại hình. Nếu chưa rõ, có nhân vật nhỏ tuổi hoặc hồi tưởng, chỉ dùng góc trung tính (normal/emotion/comedy), tuyệt đối không dùng adult_charm/adult_romance và không lấy cận cảnh cơ thể.
BẮT BUỘC phân loại đúng moment cho từng cụm (KHÔNG dồn hết vào normal!):
- impact: giao đấu, lấy đà, tung đòn, né đòn, đỡ/phản công, thi triển phép, biến hình/bùng sức mạnh, truy đuổi và hành động ít thoại.
- reveal: lộ sự thật, lật kèo, nhân vật/vũ khí xuất hiện bất ngờ.
- emotion: xúc động, căng thẳng nghẹt thở, đối đầu ánh mắt.
- comedy: tình huống tréo ngoe, ý hài nằm TRONG HÌNH dù KHÔNG có thoại (chi tiết thật đảo ngược điều đang chờ từ cảnh trước), cú chốt hài, biểu cảm cạn lời.
- adult_charm: màn xuất hiện nổi bật, trang phục đẹp, thả thính, ngượng ngùng hay đáp trả có duyên của nhân vật trưởng thành đã xác minh (verified_adults), kể cả ít thoại hoặc chưa đổi quan hệ.
- romance / adult_romance: khoảnh khắc tình cảm, tỏ tình, gần gũi, táo bạo kín đáo giữa hai người lớn đã xác minh.
- normal: chỉ dùng cho câu dẫn chuyển cảnh bình thường.
Với hài hình ảnh KHÔNG thoại: giữ thứ tự gặp/dẫn -> hàng lộ chi tiết thật trên hình (ghi thêm visual_cue_row là số hàng chứa chi tiết gợi ý đó để hệ thống giữ đủ lâu trước câu chốt) -> phản ứng/câu chốt; thiếu bằng chứng trên hình thì chọn góc trung tính và KHÔNG tự suy diễn.
Với MỌI cụm impact/reveal/emotion/comedy/adult_charm/romance/adult_romance: ghi key_row là số hàng đắt giá nhất trong shots (phải thấy trọn lấy đà -> ra đòn/điểm nhấn -> trúng/né/kết quả), và nếu có góc biểu cảm/phản ứng ngay sau đó ở hàng lớn hơn trong shots thì ghi reaction_row là số hàng đó.
CHỐNG CẮT VỤN & GIỮ LIỀN MẠCH: với cảnh đánh nhau/biến hình/phép thuật/truy đuổi, giữ đủ các góc quay liên tiếp cùng một pha (tuyệt đối không vừa giơ kiếm đã nhảy sang đối thủ nằm đất!). Ưu tiên 1–3 hàng liền mạch rõ diễn biến (tối đa 4 hàng khi là chuỗi lấy đà -> tung đòn -> trúng/né -> phản ứng); nếu một pha vắt qua hai câu, dùng lại hàng dài với focus tăng dần để chuyển động mượt qua ranh giới câu. Đưa các góc phụ dư thời gian vào support.
Ghi thêm support cho từng câu: liệt kê TẤT CẢ các hàng khác cùng sự kiện có thể dùng nối cảnh (phản ứng, chi tiết, toàn cảnh). Chỉ ghi số hàng, bỏ qua các hàng sai nhân vật, chữ, tối hoặc không liên quan.
Trả JSON với một mảng edits. Mỗi phần tử BẮT BUỘC có đủ các trường:
- id (chuỗi mã được yêu cầu, giữ nguyên cả phần trước dấu chấm)
- role (action, reaction, dialogue, setting hoặc detail)
- moment (impact, reveal, emotion, comedy, adult_charm, romance, adult_romance hoặc normal)
- key_row (số hàng quan trọng nhất trong shots)
- reaction_row (tùy chọn, số hàng phản ứng sau key_row nếu có trong shots)
- visual_cue_row (tùy chọn, số hàng lộ chi tiết hài không thoại trong shots)
- punchline_of (tùy chọn, mã cụm chứa visual_cue nếu câu này là câu chốt hài cho cụm đó)
- punchline_audio_offset (tùy chọn, giây trong câu hiện tại bắt đầu đọc câu chốt)
- neutral_text (tùy chọn, câu kể trung tính thay thế nếu chi tiết hài không có đủ bằng chứng)
- visible (mô tả cụ thể ai đang làm gì trên hình)
- shots (danh sách đối tượng {row, focus} với focus là early/middle/late)
- support (danh sách số hàng bổ trợ cùng sự kiện)
Ví dụ mẫu: {"edits":[{"id":"1.1","role":"action","moment":"impact","key_row":2,"reaction_row":3,"visible":"Nhân vật vung kiếm chém vỡ lá chắn rồi đối thủ kinh ngạc lùi lại","shots":[{"row":2,"focus":"middle"},{"row":3,"focus":"late"}],"support":[1,4]}]}
Không tự đánh lại số từ đầu. Các câu không yêu cầu trả lại chỉ để tham khảo ngữ cảnh.\n"""
            if cache.exists():
                loaded_chosen = None
                try:
                    loaded_obj = json.loads(cache.read_text(encoding="utf-8"))
                    cand_chosen = loaded_obj.get("chosen") if isinstance(loaded_obj, dict) else None
                    if _is_valid_chosen_batch(cand_chosen, entries, timed, safe_end_sec=safe_end, min_lo=committed_end):
                        loaded_chosen = cand_chosen
                except (OSError, ValueError, TypeError):
                    loaded_chosen = None
                if loaded_chosen is not None:
                    chosen = loaded_chosen
                    provider = "cache"
                else:
                    print(f"[SCENE_CACHE_DROP ep{ep_num:02d}] Bỏ qua {cache.name} cũ/ngoài giới hạn hình hoặc lệch thời lượng lời.", flush=True)
                    cache.unlink(missing_ok=True)
                    chosen, provider = _choose_batch(
                        router, entries, source, folder, pool, subs, timed, prompt,
                        sb=sb_eff, min_lo=committed_end, resynth_beat=resynth_beat, cuts=cuts, memo=memo,
                        ep_num=ep_num, bounds=bounds,
                    )
            else:
                chosen, provider = _choose_batch(
                    router, entries, source, folder, pool, subs, timed, prompt,
                    sb=sb_eff, min_lo=committed_end, resynth_beat=resynth_beat, cuts=cuts, memo=memo,
                    ep_num=ep_num, bounds=bounds,
                )
            if (
                any(b.get("match_method") in ("context", "tightened_evidence") for b in chosen)
                or _has_non_fb_overlap(chosen, min_lo=committed_end)
            ):
                cache.unlink(missing_ok=True)
                reselected_eof: set[str] = set()
                while True:
                    try:
                        if _has_non_fb_overlap(chosen, min_lo=committed_end):
                            chosen = _enforce_non_overlapping_beats(
                                chosen, timed, min_lo=committed_end, source=source, ep_num=ep_num, bounds=bounds,
                            )
                        if any(b.get("match_method") in ("context", "tightened_evidence") for b in chosen):
                            try:
                                chosen = _verify_rescue_shots(
                                    chosen, router, source, folder, pool, subs,
                                    ep_num=ep_num, bounds=bounds, timed=timed,
                                )
                            except TypeError:
                                try:
                                    chosen = _verify_rescue_shots(
                                        chosen, router, source, folder, pool, subs,
                                        ep_num=ep_num, bounds=bounds,
                                    )
                                except TypeError:
                                    chosen = _verify_rescue_shots(chosen, router, source, folder, pool, subs)
                        if _has_non_fb_overlap(chosen, min_lo=committed_end):
                            chosen = _enforce_non_overlapping_beats(
                                chosen, timed, min_lo=committed_end, source=source, ep_num=ep_num, bounds=bounds,
                            )
                        break
                    except FrameExtractError as fe_exc:
                        failed_pid = str(getattr(fe_exc, "failed_phrase_id", "") or "")
                        bad_n = int(failed_pid.split(".")[0]) if failed_pid and failed_pid.split(".")[0].isdigit() else 0
                        entry_map = {e[0]: e for e in entries}
                        is_eof_err = bool(getattr(fe_exc, "is_eof", False))
                        is_insuff_err = bool(getattr(fe_exc, "insufficient_duration", False))
                        if (
                            not (is_eof_err or is_insuff_err)
                            or not failed_pid
                            or failed_pid in reselected_eof
                            or bad_n not in entry_map
                            or failed_pid not in timed
                        ):
                            raise
                        reselected_eof.add(failed_pid)
                        _, bad_beat, _, _bad_wins = entry_map[bad_n]

                        def _pid_key(pid_s: str) -> tuple[int, int]:
                            parts = str(pid_s or "").split(".")
                            if len(parts) == 2 and parts[0].isdigit() and parts[1].isdigit():
                                return (int(parts[0]), int(parts[1]))
                            return (int(parts[0]) if parts and parts[0].isdigit() else 0, 0)

                        def _calc_alt(pad_sec: float) -> list[tuple[float, float]]:
                            p_lo = committed_end
                            p_hi = safe_end if safe_end > 0.0 else float(sb_eff.get("source_duration") or 0.0)
                            fk = _pid_key(failed_pid)
                            for b_item in chosen:
                                b_pid = str(b_item.get("phrase_id") or "")
                                if b_pid == failed_pid or b_item.get("flashback"):
                                    continue
                                b_clips = b_item.get("clips") or []
                                if not b_clips:
                                    continue
                                cur_key = _pid_key(b_pid)
                                if cur_key < fk:
                                    p_lo = max(p_lo, max(float(c["end"]) for c in b_clips) + pad_sec)
                                elif cur_key > fk:
                                    cand_hi = min(float(c["start"]) for c in b_clips) - pad_sec
                                    if p_hi <= 0.0 or cand_hi < p_hi:
                                        p_hi = cand_hi
                            sp = _available_event_spans(sb_eff, bad_n, bad_beat, min_lo=p_lo, max_hi=p_hi)
                            if p_hi > 0.0:
                                sp = _clamp_windows_to_bounds(sp, min(safe_end, p_hi) if safe_end > 0.0 else p_hi)
                            elif safe_end > 0.0:
                                sp = _clamp_windows_to_bounds(sp, safe_end)
                            return sp

                        req_dur = float(timed[failed_pid]["audio_dur"]) + 0.10
                        min_needed = req_dur * 0.74 - 0.005
                        alt_spans = _calc_alt(0.05)
                        alt_sec = sum(b_e - a_s for a_s, b_e in alt_spans)
                        if not alt_spans or alt_sec < min_needed:
                            # Retry without shaving 50ms off neighboring beats (recovers tight 20ms cases like 3.25s vs 3.27s!)
                            tight_spans = _calc_alt(0.001)
                            tight_sec = sum(b_e - a_s for a_s, b_e in tight_spans)
                            if tight_sec > alt_sec:
                                alt_spans, alt_sec = tight_spans, tight_sec
                        if not alt_spans or alt_sec < min_needed:
                            if is_eof_err:
                                raise FrameExtractError(
                                    f"Lỗi tách khung hình FFmpeg (tập {ep_num or '?'}, cụm {failed_pid}, {Path(source).name}): "
                                    f"nguồn cùng sự kiện không đủ hình hợp lệ sau khi kẹp cuối video "
                                    f"({alt_sec:.2f}s < {req_dur * 0.74:.2f}s cần cho {float(timed[failed_pid]['audio_dur']):.2f}s lời; safe_end={safe_end:.2f}s)",
                                    source_name=Path(source).name,
                                    timestamp=float(getattr(fe_exc, "timestamp", 0.0) or 0.0),
                                    episode=ep_num,
                                    ffmpeg_stderr=f"nguồn không đủ hình ({alt_sec:.2f}s < {req_dur * 0.74:.2f}s)",
                                    is_eof=True,
                                    bounds=bounds,
                                ) from fe_exc
                            raise ValueError(
                                f"Lỗi ghép lời với hình (tập {ep_num or '?'}, cụm {failed_pid}): "
                                f"thiếu góc quay cùng sự kiện ({alt_sec:.2f}s < {req_dur * 0.74:.2f}s cần cho {float(timed[failed_pid]['audio_dur']):.2f}s lời)."
                            ) from fe_exc
                        tag_lbl = "SCENE_EOF_RESELECT" if is_eof_err else "SCENE_GAP_RESELECT"
                        print(
                            f"[{tag_lbl} ep{ep_num:02d}] Cụm {failed_pid}: chọn lại {len(alt_spans)} cảnh hợp lệ cùng sự kiện "
                            f"({alt_sec:.2f}s <= {safe_end:.2f}s) và xác minh lại.",
                            flush=True,
                        )
                        chosen = [
                            (
                                {**b_item, "clips": [{"start": a_s, "end": b_e} for a_s, b_e in alt_spans], "match_method": "context"}
                                if b_item.get("phrase_id") == failed_pid
                                else b_item
                            )
                            for b_item in chosen
                        ]
                    except LLMUnavailableError as ver_exc:
                        failed_pid = str(getattr(ver_exc, "failed_phrase_id", "") or "")
                        bad_n = int(failed_pid.split(".")[0]) if failed_pid and failed_pid.split(".")[0].isdigit() else 0
                        attempt_rew = rewritten_counts.get(bad_n, 0)
                        if (ver_exc.state != "unverified" or resynth_beat is None
                                or bad_n <= 0 or attempt_rew >= 2):
                            raise
                        entry_map = {e[0]: e for e in entries}
                        if bad_n not in entry_map:
                            raise
                        attempt_rew += 1
                        rewritten_counts[bad_n] = attempt_rew
                        _, bad_beat, _, bad_wins = entry_map[bad_n]
                        bad_is_fb = bool(bad_beat.get("flashback"))
                        # Compute exact safe lower and upper bounds between neighboring beats in this batch
                        prev_end = 0.0 if bad_is_fb else committed_end
                        next_start = 0.0
                        if not bad_is_fb:
                            for b_item in chosen:
                                b_pid = str(b_item.get("phrase_id") or "")
                                b_num = int(b_pid.split(".")[0]) if b_pid.split(".")[0].isdigit() else 0
                                if b_item.get("flashback"):
                                    continue
                                b_clips = b_item.get("clips") or []
                                if not b_clips:
                                    continue
                                if b_num < bad_n:
                                    prev_end = max(prev_end, max(float(c["end"]) for c in b_clips))
                                elif b_num > bad_n:
                                    cand_hi = min(float(c["start"]) for c in b_clips)
                                    if next_start <= 0.0 or cand_hi < next_start:
                                        next_start = cand_hi
                        eff_hi = min(safe_end, next_start) if (safe_end > 0.0 and next_start > 0.0) else (next_start or safe_end)
                        avail_spans = _available_event_spans(sb_eff, bad_n, bad_beat, min_lo=prev_end, max_hi=next_start)
                        if eff_hi > 0.0:
                            avail_spans = _clamp_windows_to_bounds(avail_spans, eff_hi)
                        if not avail_spans:
                            avail_spans = _clamp_windows_floor(list(bad_wins), prev_end, eff_hi)
                        avail_sec = sum(b - a for a, b in avail_spans)
                        if not avail_spans or avail_sec < 1.2:
                            raise
                        ev_wins = candidate_windows([{"start": a, "end": b} for a, b in avail_spans], cuts or [], max_rows=16) or avail_spans
                        if eff_hi > 0.0:
                            ev_wins = _clamp_windows_to_bounds(ev_wins, eff_hi)
                        ev_sec = sum(b - a for a, b in ev_wins)
                        if ev_sec < 1.2:
                            raise
                        ev_sheet = evidence_sheet(source, ev_wins, f"{bad_n}_rew{attempt_rew}", folder, pool, ep_num=ep_num, bounds=bounds)
                        # Size strictly from ev_sec (the actual visible rows on ev_sheet), NOT raw avail_sec,
                        # so Gemini's directly chosen matching shots easily cover 100% of the rewritten narration!
                        if attempt_rew == 1:
                            target_sec = min(max(2.4, ev_sec * 0.45), 10.5, max(2.2, ev_sec / 0.86 - 0.20))
                            max_words = max(8, min(36, int(target_sec * 3.2)))
                        else:
                            target_sec = min(max(2.0, ev_sec * 0.28), 5.5, max(1.8, ev_sec / 0.86 - 0.20))
                            max_words = max(7, min(18, int(target_sec * 3.0)))
                        try:
                            res = resynth_beat(bad_n, bad_beat, ev_wins, target_sec, max_words, subs, evidence_img=ev_sheet)
                        except TypeError:
                            res = resynth_beat(bad_n, bad_beat, ev_wins, target_sec, max_words, subs)
                        if not res or not res[0] or not res[1]:
                            raise
                        new_phrases, new_timed_rows = res
                        for k in [k for k in list(timed.keys()) if k.startswith(f"{bad_n}.")]:
                            del timed[k]
                        for row_t in new_timed_rows:
                            timed[row_t["phrase_id"]] = row_t
                        rewritten_beat = {
                            **bad_beat,
                            "text": " ".join(new_phrases),
                            "clips": [{"start": a, "end": b} for a, b in ev_wins],
                            "beat_rewritten_for_footage": True,
                        }
                        rew_entry = (bad_n, rewritten_beat, new_phrases, ev_wins)
                        print(
                            f"[SCENE_REWRITE_VERIFY] Cụm {failed_pid} không khớp hình (vòng {attempt_rew}/2) -> "
                            f"viết lại & đọc lại riêng đoạn {bad_n} từ ảnh nguồn ({len(new_phrases)} cụm, {ev_sec:.1f}s hình) rồi xác minh lại.",
                            flush=True,
                        )
                        rew_chosen, provider = _choose_batch(
                            router, [rew_entry], source, folder, pool, subs, timed, prompt,
                            sb=sb_eff, min_lo=prev_end, resynth_beat=None, cuts=cuts, memo=None,
                            ep_num=ep_num, bounds=bounds,
                        )
                        for rc in rew_chosen:
                            rc["beat_rewritten_for_footage"] = True
                        # Replace ONLY bad_n's phrases inside chosen and re-verify strictly!
                        rebuilt = []
                        inserted = False
                        for b_item in chosen:
                            b_pid = str(b_item.get("phrase_id") or "")
                            b_num = int(b_pid.split(".")[0]) if b_pid.split(".")[0].isdigit() else 0
                            if b_num == bad_n:
                                if not inserted:
                                    rebuilt.extend(rew_chosen)
                                    inserted = True
                            else:
                                rebuilt.append(b_item)
                        if not inserted:
                            rebuilt.extend(rew_chosen)
                        chosen = rebuilt
            # Save every verified beat into scene_progress.json so no verified work is ever lost on pause
            by_beat = {}
            for b_item in chosen:
                b_pid = str(b_item.get("phrase_id") or "")
                b_num = int(b_pid.split(".")[0]) if b_pid.split(".")[0].isdigit() else 0
                if b_num > 0:
                    by_beat.setdefault(b_num, []).append(b_item)
            save_lo = committed_end
            for entry in entries:
                b_list = by_beat.get(entry[0])
                e_fb = bool(entry[1].get("flashback"))
                if b_list and not any(b.get("beat_rewritten_for_footage") for b in b_list):
                    if memo.key(entry) not in memo.rows and memo._chosen_fits_timed(
                        b_list, entry, timed, safe_end_sec=safe_end, min_lo=(0.0 if e_fb else save_lo),
                    ):
                        memo.save_chosen(entry, b_list, timed=timed)
                if b_list and not e_fb:
                    b_ends = [float(c["end"]) for b in b_list for c in (b.get("clips") or [])]
                    if b_ends:
                        save_lo = max(save_lo, max(b_ends))
            if (
                not cache.exists()
                and not any(b.get("beat_rewritten_for_footage") for b in chosen)
                and _is_valid_chosen_batch(chosen, entries, timed, safe_end_sec=safe_end, min_lo=committed_end)
            ):
                tmp = cache.with_suffix(".tmp")
                tmp.write_text(json.dumps({"chosen":chosen}, ensure_ascii=False))
                tmp.replace(cache)
            edited.extend(chosen)
            non_fb_ends = [float(c["end"]) for b in chosen if not b.get("flashback") for c in b.get("clips") or []]
            if non_fb_ends:
                committed_end = max(committed_end, max(non_fb_ends))
            if progress:
                progress(entries[-1][0], len(sb["beats"]))
            refits = sum(b.get("match_method") == "refit" for b in chosen)
            verified = sum(b.get("match_method") == "verified_insert" for b in chosen)
            print(f"[SCENE_FIT] Tự cân {refits} cụm, xác minh riêng {verified} cụm.", flush=True)
            print(f"[SCENE_MATCH] {provider} · đoạn {start+1}–{entries[-1][0]} · {len(chosen)} cụm lời", flush=True)
    edited = _enforce_non_overlapping_beats(
        edited, timed, min_lo=0.0, source=source, ep_num=ep_num, bounds=bounds, strict_raise=True,
    )
    return {**sb, "beats": edited, "scene_edit_version": EDIT_VERSION}
