#!/usr/bin/env python3
"""
100% Free Anime Search & Multi-Source Web Downloader (0 VND forever).

Sources:
  - AniList GraphQL API (0 key): trending/popular/search anime metadata, episode counts, synopses
  - Nyaa.si RSS + aria2c (0 key, 0 Cloudflare): clean 1080p softsub/raw MKV (SubsPlease, Erai-raws, Batch)
  - Gofile public guest API: download gofile.io/d/<id> links directly
  - yt-dlp: download direct MP4/HLS/supported web streams
  - ani-cli / anipy-cli: optional fallback on residential IPs
  - Subtitle extractor: extracts MKV softsubs in <1s, auto-falls back to local faster-whisper (0 VND)
"""
from __future__ import annotations

import json
import re
import shutil
import subprocess
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

UA = "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"
NYAA_NS = {"nyaa": "https://nyaa.si/xmlns/nyaa"}
VIDEO_EXTS = {".mp4", ".mkv", ".webm", ".avi", ".mov", ".ts"}

_NYAA_LOCK = threading.Lock()
_NYAA_LAST_REQ = 0.0
_NYAA_MIN_INTERVAL_SEC = 1.25


def _nyaa_fetch(url: str, *, timeout: int = 15, max_retries: int = 4) -> bytes:
    """Thread-safe paced HTTP GET for nyaa.si with automatic HTTP 429/5xx retry/backoff."""
    global _NYAA_LAST_REQ
    last_exc: Exception | None = None
    for attempt in range(max_retries):
        with _NYAA_LOCK:
            now = time.monotonic()
            wait_gap = _NYAA_MIN_INTERVAL_SEC - (now - _NYAA_LAST_REQ)
            if wait_gap > 0:
                time.sleep(wait_gap)
            _NYAA_LAST_REQ = time.monotonic()
        try:
            req = urllib.request.Request(url, headers={"User-Agent": UA})
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return resp.read()
        except urllib.error.HTTPError as exc:
            last_exc = exc
            if exc.code in (429, 500, 502, 503, 504) and attempt + 1 < max_retries:
                ra = exc.headers.get("Retry-After") if exc.headers else None
                try:
                    delay = min(20.0, max(1.5, float(ra))) if ra else min(15.0, 2.5 * (2 ** attempt))
                except Exception:
                    delay = min(15.0, 2.5 * (2 ** attempt))
                time.sleep(delay)
                continue
            raise
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            last_exc = exc
            if attempt + 1 < max_retries:
                time.sleep(min(10.0, 2.0 * (attempt + 1)))
                continue
            raise
    if last_exc:
        raise last_exc
    raise RuntimeError(f"Không tải được URL: {url}")


def _anilist_query(query: str, variables: dict[str, Any]) -> dict[str, Any]:
    req = urllib.request.Request(
        "https://graphql.anilist.co",
        data=json.dumps({"query": query, "variables": variables}).encode("utf-8"),
        headers={"Content-Type": "application/json", "User-Agent": UA},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=15) as resp:
        return json.loads(resp.read().decode("utf-8"))


HIGH_RISK_COPYRIGHT_TERMS = (
    "black clover", "one piece", "naruto", "boruto", "bleach", "dragon ball",
    "detective conan", "case closed", "meitantei conan", "pokemon", "pokémon",
    "kimetsu no yaiba", "demon slayer", "jujutsu kaisen", "shingeki no kyojin",
    "attack on titan", "boku no hero", "my hero academia", "chainsaw man",
    "spy x family", "spy×family", "doraemon", "crayon shin-chan", "sazae-san",
    "gintama", "hunter x hunter", "fullmetal alchemist", "jojo's bizarre",
    "sword art online", "mobile suit gundam", "yu-gi-oh", "digimon",
    "sailor moon", "haikyuu", "haikyu!!", "slam dunk", "captain tsubasa",
    "kingdom", "fairy tail", "blue lock", "oshinoko", "oshi no ko",
)
HIGH_RISK_STUDIOS = {"toei animation", "tv tokyo", "tms entertainment", "shin-ei animation"}


def is_high_risk_copyright(title: str, alt_title: str = "", studios: list[str] | None = None) -> bool:
    """Return True if franchise or main studio is notoriously strict with worldwide Content ID blocks."""
    combo = f"{title} {alt_title}".lower()
    if any(term in combo for term in HIGH_RISK_COPYRIGHT_TERMS):
        return True
    for st in (studios or []):
        if str(st).strip().lower() in HIGH_RISK_STUDIOS:
            return True
    return False


def load_copyright_blacklist(path: Path) -> set[str]:
    if not path.exists():
        return set()
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(data, list):
            out = set()
            for x in data:
                nm = x.get("anime", "") if isinstance(x, dict) else str(x)
                if nm.strip():
                    out.add(nm.strip().lower())
            return out
    except Exception:
        pass
    return set()


def add_copyright_blacklist(path: Path, anime_name: str, reason: str = "") -> list[dict[str, Any]]:
    from datetime import datetime, timedelta, timezone

    items: list[dict[str, Any]] = []
    if path.exists():
        try:
            raw = json.loads(path.read_text(encoding="utf-8"))
            if isinstance(raw, list):
                items = [x for x in raw if isinstance(x, dict)]
        except Exception:
            pass
    low = anime_name.strip().lower()
    if low and not any(str(x.get("anime", "")).strip().lower() == low for x in items):
        items.insert(0, {
            "anime": anime_name.strip(),
            "reason": reason or "Dính bản quyền YouTube",
            "blocked_at": datetime.now(timezone(timedelta(hours=7))).strftime("%d/%m/%Y"),
        })
        path.write_text(json.dumps(items, indent=2, ensure_ascii=False), encoding="utf-8")
    return items


def resolve_aired_episodes(anime_name: str, ep_start: int = 1, max_cap: int = 24) -> tuple[int, dict[str, Any]]:
    """
    Resolve how many episodes have actually aired & are available right now ("ra bao nhiêu tập làm bấy nhiêu").
    Caps a single video at `max_cap` (24 eps) so 100-episode shows don't exceed YouTube/runner limits.
    """
    info = get_series_info(anime_name)
    aired = int(info.get("aired_episodes") or 0)
    total = int(info.get("total_episodes") or 0)
    names = [anime_name, info.get("search_name", ""), info.get("alt_search", "")]

    if aired >= ep_start:
        ep_end = min(aired, ep_start + max_cap - 1)
        # Verify the last episode actually exists on Nyaa/TokyoTosho; trim back if AniList is 1 ep ahead of fansubs
        while ep_end > ep_start and not _episode_downloadable(names, ep_end):
            ep_end -= 1
        return max(ep_start, ep_end), info

    # Fallback when AniList hasn't populated aired count yet: probe upward directly
    cap = min(total, ep_start + max_cap - 1) if total >= ep_start else (ep_start + min(12, max_cap) - 1)
    found_end = ep_start
    for ep in range(ep_start, cap + 1):
        if _episode_downloadable(names, ep):
            found_end = ep
        elif ep > ep_start:
            break
    return found_end, info


def trending_anime(limit: int = 10, *, page: int = 1) -> list[dict[str, Any]]:
    q = """
    query($page: Int, $perPage: Int) {
      Page(page: $page, perPage: $perPage) {
        media(type: ANIME, sort: TRENDING_DESC, isAdult: false) {
          id
          title { romaji english native }
          synonyms
          episodes
          status
          nextAiringEpisode { episode airingAt }
          studios(isMain: true) { nodes { name } }
          averageScore
          seasonYear
          genres
          coverImage { large }
          description(asHtml: false)
        }
      }
    }
    """
    data = _anilist_query(q, {"page": max(1, int(page)), "perPage": limit})
    return data["data"]["Page"]["media"]


def search_anime(query: str, limit: int = 8) -> list[dict[str, Any]]:
    q = """
    query($search: String, $perPage: Int) {
      Page(perPage: $perPage) {
        media(type: ANIME, search: $search, isAdult: false, sort: POPULARITY_DESC) {
          id
          title { romaji english native }
          synonyms
          episodes
          status
          nextAiringEpisode { episode airingAt }
          studios(isMain: true) { nodes { name } }
          averageScore
          seasonYear
          genres
          coverImage { large }
          description(asHtml: false)
        }
      }
    }
    """
    data = _anilist_query(q, {"search": query, "perPage": limit})
    return data["data"]["Page"]["media"]


def get_series_info(anime_name: str, anilist_id: int | None = None) -> dict[str, Any]:
    """Fetch exact episode count, airing status (FINISHED/RELEASING), aliases, and intro metadata from AniList."""
    if anilist_id:
        q = """
        query($id: Int) {
          Media(id: $id, type: ANIME) {
            id
            title { romaji english native }
            synonyms
            episodes
            status
            seasonYear
            genres
            description(asHtml: false)
            nextAiringEpisode { episode airingAt }
            coverImage { large }
          }
        }
        """
        m = (_anilist_query(q, {"id": int(anilist_id)}).get("data") or {}).get("Media")
    else:
        q = """
        query($search: String) {
          Page(perPage: 3) {
            media(type: ANIME, search: $search, isAdult: false, sort: POPULARITY_DESC) {
              id
              title { romaji english native }
              synonyms
              episodes
              status
              seasonYear
              genres
              description(asHtml: false)
              nextAiringEpisode { episode airingAt }
              coverImage { large }
            }
          }
        }
        """
        items = ((_anilist_query(q, {"search": anime_name}).get("data") or {}).get("Page") or {}).get("media") or []
        m = items[0] if items else None

    if not m:
        return {
            "anilist_id": anilist_id,
            "title": anime_name,
            "search_name": anime_name,
            "alt_search": "",
            "aliases": [anime_name] if anime_name else [],
            "total_episodes": 0,
            "aired_episodes": 0,
            "series_status": "UNKNOWN",
            "season_year": 0,
            "genres": [],
            "synopsis": "",
            "cover": "",
        }

    t_obj = m.get("title") or {}
    t_en = t_obj.get("english") or ""
    t_ro = t_obj.get("romaji") or ""
    t_na = t_obj.get("native") or ""
    syns = [str(s).strip() for s in (m.get("synonyms") or []) if str(s).strip()]
    aliases = list(dict.fromkeys([x for x in (t_en, t_ro, t_na, *syns) if x]))
    status = str(m.get("status") or "UNKNOWN").upper()
    total_eps = int(m.get("episodes") or 0)
    nxt = m.get("nextAiringEpisode") or {}
    if status == "FINISHED" and total_eps > 0:
        aired = total_eps
    elif nxt and nxt.get("episode"):
        aired = max(0, int(nxt["episode"]) - 1)
    else:
        aired = total_eps
    raw_desc = re.sub(r"<[^>]+>", " ", str(m.get("description") or ""))
    synopsis = re.sub(r"\s+", " ", raw_desc).strip()[:600]

    return {
        "anilist_id": m.get("id"),
        "title": t_en or t_ro or anime_name,
        "search_name": t_en or t_ro or anime_name,
        "alt_search": t_ro if t_ro and t_ro != t_en else "",
        "aliases": aliases,
        "total_episodes": total_eps,
        "aired_episodes": aired,
        "series_status": status,
        "season_year": int(m.get("seasonYear") or 0),
        "genres": list(m.get("genres") or []),
        "synopsis": synopsis,
        "cover": (m.get("coverImage") or {}).get("large") or "",
    }


_FRANCHISE_NODE_Q = """
query($id: Int) {
  Media(id: $id, type: ANIME) {
    id
    format
    status
    episodes
    seasonYear
    startDate { year month day }
    title { english romaji native }
    synonyms
    genres
    description(asHtml: false)
    nextAiringEpisode { episode airingAt }
    coverImage { large }
    relations {
      edges {
        relationType(version: 2)
        node {
          id
          type
          format
          status
          episodes
          seasonYear
        }
      }
    }
  }
}
"""


def _format_season_numbers_vi(nums: list[int]) -> str:
    clean = sorted({int(n) for n in nums if int(n) > 0})
    if not clean:
        return ""
    if len(clean) == 1:
        return f"Phần {clean[0]}"
    if clean == list(range(clean[0], clean[-1] + 1)):
        return f"Phần {clean[0]}–{clean[-1]}"
    return "Phần " + ", ".join(map(str, clean))


def get_franchise_seasons(
    anime_name: str,
    anilist_id: int | None = None,
    *,
    max_hops: int = 16,
) -> list[dict[str, Any]]:
    """Discover chronological aired TV seasons (Phần 1, 2, 3...) of an anime franchise via AniList PREQUEL/SEQUEL."""
    start_id = int(anilist_id) if anilist_id and str(anilist_id).isdigit() else 0
    if not start_id and (anime_name or "").strip():
        hits = search_anime(anime_name.strip(), limit=1)
        if hits:
            start_id = int(hits[0].get("id") or 0)
    if not start_id:
        return []

    visited: dict[int, dict[str, Any]] = {}
    queue: list[int] = [start_id]
    while queue and len(visited) < max_hops:
        cur_id = queue.pop(0)
        if cur_id in visited:
            continue
        try:
            m = (_anilist_query(_FRANCHISE_NODE_Q, {"id": cur_id}).get("data") or {}).get("Media")
        except Exception:
            continue
        if not m:
            continue
        visited[cur_id] = m
        for edge in (m.get("relations") or {}).get("edges") or []:
            rt = str(edge.get("relationType") or "").upper()
            nd = edge.get("node") or {}
            nid = int(nd.get("id") or 0)
            if (
                rt in ("PREQUEL", "SEQUEL")
                and nd.get("type") == "ANIME"
                and nid
                and nid not in visited
                and str(nd.get("format") or "").upper() in ("TV", "MOVIE", "OVA", "ONA", "TV_SHORT")
            ):
                queue.append(nid)

    tv_rows: list[tuple[tuple[int, int, int, int], dict[str, Any]]] = []
    for m in visited.values():
        if str(m.get("format") or "").upper() != "TV":
            continue
        status = str(m.get("status") or "").upper()
        if status not in ("FINISHED", "RELEASING"):
            continue
        tot = int(m.get("episodes") or 0)
        nxt = m.get("nextAiringEpisode") or {}
        if status == "FINISHED" and tot > 0:
            aired = tot
        elif nxt and nxt.get("episode"):
            aired = max(0, int(nxt["episode"]) - 1)
        else:
            aired = tot
        if aired <= 0:
            continue
        t_obj = m.get("title") or {}
        t_en = str(t_obj.get("english") or "").strip()
        t_ro = str(t_obj.get("romaji") or "").strip()
        t_na = str(t_obj.get("native") or "").strip()
        syns = [str(s).strip() for s in (m.get("synonyms") or []) if str(s).strip()]
        aliases = list(dict.fromkeys([x for x in (t_en, t_ro, t_na, *syns) if x]))
        sd = m.get("startDate") or {}
        sort_k = (
            int(sd.get("year") or m.get("seasonYear") or 9999),
            int(sd.get("month") or 12),
            int(sd.get("day") or 31),
            int(m.get("id") or 0),
        )
        raw_desc = re.sub(r"<[^>]+>", " ", str(m.get("description") or ""))
        synopsis = re.sub(r"\s+", " ", raw_desc).strip()[:600]
        tv_rows.append((sort_k, {
            "anilist_id": int(m["id"]),
            "title": t_en or t_ro or anime_name,
            "romaji": t_ro,
            "search_name": t_en or t_ro or anime_name,
            "alt_search": t_ro if t_ro and t_ro != t_en else "",
            "aliases": aliases,
            "total_episodes": tot,
            "aired_episodes": aired,
            "series_status": status,
            "season_year": int(m.get("seasonYear") or 0),
            "genres": list(m.get("genres") or []),
            "synopsis": synopsis,
            "cover": (m.get("coverImage") or {}).get("large") or "",
        }))

    tv_rows.sort(key=lambda x: x[0])
    out: list[dict[str, Any]] = []
    abs_acc = 0
    for idx, (_, row) in enumerate(tv_rows, 1):
        row["season_num"] = idx
        row["abs_offset"] = abs_acc
        abs_acc += int(row["aired_episodes"])
        out.append(row)
    return out


def build_multi_season_plan(
    anime_name: str,
    seasons_spec: str,
    *,
    anilist_id: int | None = None,
    max_total_eps: int = 60,
    chain_override: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Build a chronological multi-season episode mapping (Phần 1 → Phần 2 → Phần 3) for 1 combined recap video.

    Supported `seasons_spec` values:
      - "" / None: returns {} (normal single-season mode)
      - "from_s1": selects Phần 1 up to and including the target anime's season
      - "all": selects all aired TV seasons in the franchise (capped at max_total_eps)
      - "151807,176496": comma-separated AniList IDs in chronological order
    """
    spec = str(seasons_spec or "").strip()
    if not spec:
        return {}

    raw_ids: list[int] = [int(tok) for tok in re.findall(r"\d+", spec)] if spec.lower() not in ("all", "from_s1") else []
    seed_id = anilist_id or (raw_ids[0] if raw_ids else None)
    chain = list(chain_override) if chain_override is not None else get_franchise_seasons(anime_name, anilist_id=seed_id)
    if not chain:
        return {}

    low_spec = spec.lower()
    if low_spec == "all":
        selected = list(chain)
    elif low_spec == "from_s1":
        target_idx = len(chain) - 1
        q_low = (anime_name or "").strip().lower()
        for idx, s in enumerate(chain):
            if anilist_id and int(s.get("anilist_id") or 0) == int(anilist_id):
                target_idx = idx
                break
            if q_low and any(q_low == str(a).strip().lower() for a in [s.get("title"), s.get("romaji"), *(s.get("aliases") or [])]):
                target_idx = idx
                break
        selected = chain[: target_idx + 1]
    elif raw_ids:
        want_set = set(raw_ids)
        selected = [s for s in chain if int(s.get("anilist_id") or 0) in want_set]
        # Preserve explicitly requested IDs even if outside hop limit
        found_ids = {int(s["anilist_id"]) for s in selected}
        for rid in raw_ids:
            if rid not in found_ids:
                info = get_series_info(anime_name, anilist_id=rid)
                if info.get("anilist_id") and int(info.get("aired_episodes") or 0) > 0:
                    selected.append({
                        **info,
                        "season_num": len(selected) + 1,
                        "abs_offset": sum(int(x.get("aired_episodes") or 0) for x in selected),
                        "romaji": info.get("alt_search") or "",
                    })
    else:
        return {}

    if len(selected) < 2:
        return {}

    franchise_base = str(chain[0].get("title") or anime_name).strip()
    franchise_romaji = str(chain[0].get("romaji") or "").strip()
    ep_map: dict[int, dict[str, Any]] = {}
    planned_seasons: list[dict[str, Any]] = []
    all_aliases: list[str] = []
    extra_keys: list[str] = []
    g_cur = 1

    for s in selected:
        aired = int(s.get("aired_episodes") or s.get("total_episodes") or 0)
        if aired <= 0:
            continue
        remaining_cap = max_total_eps - (g_cur - 1)
        if remaining_cap <= 0:
            break
        take = min(aired, remaining_cap)
        sn = int(s.get("season_num") or (len(planned_seasons) + 1))
        abs_off = int(s.get("abs_offset") or (g_cur - 1))
        s_alts = list(dict.fromkeys([
            x for x in [s.get("search_name"), s.get("alt_search"), s.get("romaji"), *(s.get("aliases") or [])]
            if x and str(x).strip()
        ]))
        base_alts = [x for x in (franchise_base, franchise_romaji) if x and x not in s_alts]
        s_entry = {
            **s,
            "season_num": sn,
            "global_start": g_cur,
            "global_end": g_cur + take - 1,
            "local_start": 1,
            "local_end": take,
            "ep_count": take,
        }
        planned_seasons.append(s_entry)
        aid = int(s.get("anilist_id") or 0)
        if aid:
            extra_keys.append(f"anilist:{aid}")
        for a in s_alts:
            if a not in all_aliases:
                all_aliases.append(a)
        for lep in range(1, take + 1):
            gep = g_cur + lep - 1
            ep_map[gep] = {
                "global_ep": gep,
                "season_num": sn,
                "season_anilist_id": aid,
                "season_title": str(s.get("title") or franchise_base),
                "search_name": str(s.get("search_name") or s.get("title") or franchise_base),
                "alt_names": s_alts,
                "base_names": base_alts or [franchise_base],
                "local_ep": lep,
                "abs_ep": abs_off + lep,
                "is_season_start": (lep == 1 and sn > 1),
                "label": f"Phần {sn} · Tập {lep}",
            }
        g_cur += take

    if len(planned_seasons) < 2 or not ep_map:
        return {}

    season_nums = [int(s["season_num"]) for s in planned_seasons]
    season_ids = [int(s["anilist_id"]) for s in planned_seasons if int(s.get("anilist_id") or 0) > 0]
    all_finished = all(str(s.get("series_status") or "").upper() == "FINISHED" for s in planned_seasons)
    full_taken = all(int(s["ep_count"]) >= int(s.get("aired_episodes") or 0) for s in planned_seasons)
    return {
        "franchise_title": franchise_base,
        "display_title": franchise_base,
        "seasons": planned_seasons,
        "season_nums": season_nums,
        "season_range_label": _format_season_numbers_vi(season_nums),
        "seasons_id_str": ",".join(map(str, season_ids)),
        "total_eps": len(ep_map),
        "ep_map": ep_map,
        "all_aliases": all_aliases,
        "extra_series_keys": extra_keys,
        "primary_anilist_id": int(planned_seasons[0].get("anilist_id") or 0),
        "all_finished": all_finished and full_taken,
        "genres": planned_seasons[0].get("genres") or [],
        "synopsis": planned_seasons[0].get("synopsis") or "",
        "cover": planned_seasons[0].get("cover") or "",
    }


def _episode_downloadable(names: list[str], ep: int) -> str | None:
    """Return the first anime query name that has a downloadable episode `ep` right now."""
    for nm in dict.fromkeys(n.strip() for n in names if n and n.strip()):
        try:
            hits = find_nyaa(nm, ep=ep, limit=2)
            if hits and hits[0].get("seeders", 0) >= 2:
                return nm
        except Exception:
            pass
        try:
            thits = find_tokyotosho(nm, ep=ep, limit=2)
            if thits:
                return nm
        except Exception:
            pass
    return None


def find_new_episode_batch(entry: dict[str, Any], max_batch: int = 24) -> dict[str, Any] | None:
    """
    Check if a tracked anime has newly released episodes beyond contiguous `done_up_to` (or missing gaps).
    Updates `entry` metadata in-place and returns {anime, search_name, ep_start, ep_end, info} or None.
    """
    if not entry.get("auto_follow", True) or entry.get("series_full"):
        return None
    done_eps_set = {int(e) for e in (entry.get("done_eps") or []) if int(e) >= 1}
    if done_eps_set:
        contig = 0
        while (contig + 1) in done_eps_set:
            contig += 1
        done_up_to = contig
    else:
        done_up_to = int(entry.get("done_up_to") or 0)
    info = get_series_info(entry.get("anime", ""), anilist_id=entry.get("anilist_id"))
    if info.get("anilist_id"):
        entry["anilist_id"] = info["anilist_id"]
    if info.get("total_episodes"):
        entry["total_episodes"] = info["total_episodes"]
    if info.get("aired_episodes"):
        entry["aired_episodes"] = int(info["aired_episodes"])
    if info.get("series_status") != "UNKNOWN":
        entry["series_status"] = info["series_status"]
    if info.get("cover"):
        entry["cover"] = info["cover"]

    total_eps = int(entry.get("total_episodes") or 0)
    aired_eps = int(info.get("aired_episodes") or entry.get("aired_episodes") or 0)
    status = str(entry.get("series_status") or "UNKNOWN")
    missing_gaps = [int(x) for x in (entry.get("missing_eps") or []) if int(x) >= 1]
    if status == "FINISHED" and total_eps > 0 and done_up_to >= total_eps and not missing_gaps:
        entry["series_full"] = True
        return None

    next_ep = done_up_to + 1
    if aired_eps > 0 and next_ep > aired_eps:
        return None
    if total_eps > 0 and next_ep > total_eps:
        return None
    names = [entry.get("search_name", ""), entry.get("anime", ""), info.get("search_name", ""), info.get("alt_search", "")]
    matched_q = _episode_downloadable(names, next_ep)
    if not matched_q:
        return None

    eff_batch = max_batch if max_batch > 0 else 24
    cap = next_ep + eff_batch - 1
    if total_eps > 0:
        cap = min(cap, total_eps)
    if aired_eps >= next_ep:
        cap = min(cap, aired_eps)
    end_ep = next_ep
    for ep in range(next_ep + 1, cap + 1):
        if _episode_downloadable([matched_q] + names, ep):
            end_ep = ep
        else:
            break

    return {
        "anime": entry.get("anime") or info["title"],
        "anilist_id": entry.get("anilist_id") or info.get("anilist_id"),
        "aliases": info.get("aliases") or [entry.get("anime", "")],
        "search_name": matched_q,
        "ep_start": next_ep,
        "ep_end": end_ep,
        "info": info,
    }


def _size_mb(size_str: str) -> float:
    m = re.match(r"([\d.]+)\s*(GiB|GB|MiB|MB|KiB|KB)", size_str.strip(), re.I)
    if not m:
        return 0.0
    val = float(m.group(1))
    unit = m.group(2).lower()
    if unit.startswith("g"):
        return val * 1024.0
    if unit.startswith("k"):
        return val / 1024.0
    return val


def list_hot_anime_candidates(
    skip_titles: set[str],
    target_eps: int = 0,
    warning_history: set[str] | None = None,
    max_cap: int = 24,
    skip_series_keys: set[str] | None = None,
    max_candidates: int = 12,
) -> list[dict[str, Any]]:
    """Return ordered hot anime candidates ready for atomic lease claiming.

    P0 Policy: NEVER blocks an anime purely because of prior copyright warnings or studio reputation.
    Warning history is attached as metadata (`has_warning`) for transparent display in UI/logs.
    """
    from job_coordinator import canonical_series_key, normalize_alias_key

    skip_low = {s.strip().lower() for s in (skip_titles or set()) if s and s.strip()}
    skip_norm = {normalize_alias_key(s) for s in (skip_titles or set()) if s and s.strip()}
    skip_keys = set(skip_series_keys or set())
    warn_low = {s.strip().lower() for s in (warning_history or set()) if s and s.strip()}

    candidates = list(trending_anime(limit=40) or [])
    seen_ids: set[int] = {int(m["id"]) for m in candidates if isinstance(m, dict) and m.get("id")}

    def _scan_pool(pool: list[dict[str, Any]], min_seeders: int, out_list: list[dict[str, Any]], used_keys: set[str]) -> None:
        for m in pool:
            t_obj = m.get("title") or {}
            t_en = t_obj.get("english") or ""
            t_ro = t_obj.get("romaji") or ""
            t_na = t_obj.get("native") or ""
            syns = [str(s).strip() for s in (m.get("synonyms") or []) if str(s).strip()]
            title = t_en or t_ro
            if not title:
                continue
            aliases = list(dict.fromkeys([x for x in (t_en, t_ro, t_na, *syns) if x]))
            aid = m.get("id")
            s_key = canonical_series_key(title, anilist_id=aid, aliases=aliases)
            if s_key in skip_keys or s_key in used_keys:
                continue
            if any(a.lower() in skip_low or normalize_alias_key(a) in skip_norm for a in aliases):
                continue

            status = str(m.get("status") or "").upper()
            total_eps = int(m.get("episodes") or 0)
            nxt = m.get("nextAiringEpisode") or {}
            if status == "FINISHED" and total_eps > 0:
                aired = total_eps
            elif nxt and nxt.get("episode"):
                aired = max(0, int(nxt["episode"]) - 1)
            else:
                aired = total_eps
            if aired < 2:
                continue

            studios = [n.get("name", "") for n in ((m.get("studios") or {}).get("nodes") or [])]
            warned = any(a.lower() in warn_low for a in aliases) or is_high_risk_copyright(t_en, t_ro, studios)

            for q_name in dict.fromkeys([t_en, t_ro]):
                if not q_name:
                    continue
                try:
                    hits = find_nyaa(q_name, ep=1, limit=3)
                except Exception:
                    hits = []
                if hits and hits[0]["seeders"] >= min_seeders:
                    want_end = min(max_cap, aired) if target_eps <= 0 else min(target_eps, aired)
                    while want_end > 1 and not _episode_downloadable([q_name, t_en, t_ro], want_end):
                        want_end -= 1
                    if want_end < 2:
                        continue
                    used_keys.add(s_key)
                    out_list.append({
                        "anilist_id": aid,
                        "series_key": s_key,
                        "title": title,
                        "search_name": q_name,
                        "alt_search": t_ro if t_ro and t_ro != q_name else "",
                        "aliases": aliases,
                        "ep_start": 1,
                        "ep_end": want_end,
                        "episodes": want_end,
                        "aired_episodes": aired,
                        "total_episodes": total_eps,
                        "series_status": status,
                        "cover": (m.get("coverImage") or {}).get("large") or "",
                        "score": m.get("averageScore"),
                        "year": m.get("seasonYear"),
                        "has_warning": warned,
                    })
                    break
            if len(out_list) >= max_candidates:
                break

    ready: list[dict[str, Any]] = []
    used_keys: set[str] = set()
    _scan_pool(candidates, 5, ready, used_keys)
    # If page 1 trending yielded few unmade candidates, expand to page 2 so auto-pick never runs dry
    if len(ready) < min(4, max_candidates):
        try:
            page2 = [m for m in (trending_anime(limit=40, page=2) or []) if isinstance(m, dict) and int(m.get("id") or 0) not in seen_ids]
            if page2:
                candidates.extend(page2)
                _scan_pool(page2, 5, ready, used_keys)
        except Exception:
            pass
    # Secondary low-seeder fallback (seeders >= 2) if Nyaa seeders temporarily dip
    if not ready:
        _scan_pool(candidates, 2, ready, used_keys)
    # Prefer unwarned candidates first, while NEVER blocking warned titles from private testing!
    ready.sort(key=lambda x: (1 if x.get("has_warning") else 0))
    return ready


def pick_best_hot_anime(
    skip_titles: set[str],
    target_eps: int = 0,
    blacklist: set[str] | None = None,
    max_cap: int = 24,
    *,
    coordinator: Any = None,
    owner_run_id: str = "",
    server_id: str = "s2",
    skip_series_keys: set[str] | None = None,
) -> dict[str, Any]:
    """Choose the next hot anime not yet made; uses atomic CAS lease claiming when coordinator is provided."""
    candidates = list_hot_anime_candidates(
        skip_titles=skip_titles,
        target_eps=target_eps,
        warning_history=blacklist,
        max_cap=max_cap,
        skip_series_keys=skip_series_keys,
    )
    if not candidates:
        raise RuntimeError("Hiện chưa tìm thấy bộ anime mới có đủ nguồn tải nhanh, thử chọn tên phim trực tiếp.")
    if coordinator is not None and owner_run_id:
        picked, acq = coordinator.claim_next_candidate(
            candidates,
            owner_run_id=owner_run_id,
            server_id=server_id,
        )
        if picked is None:
            raise RuntimeError(acq.reason or "Tất cả phim ứng viên đều đang được máy khác xử lý — tạm chờ.")
        picked["lease"] = acq.lease
        return picked
    return candidates[0]


def _extract_expected_season(query: str) -> int:
    """Detect requested anime season from query (defaults to Season 1 when unspecified)."""
    low = (query or "").lower()
    for pat in (
        r"\bseason\s*(\d{1,2})\b",
        r"\b(\d{1,2})(?:nd|rd|th)\s+season\b",
        r"\bs(\d{1,2})\b",
    ):
        m = re.search(pat, low)
        if m:
            val = int(m.group(1))
            if 1 <= val <= 20:
                return val
    return 1


def _matches_exact_episode(title: str, ep: int, expected_season: int | None = None) -> bool:
    """Verify torrent title actually represents episode `ep` (and season) and not a CRC hash or batch range."""
    # Strip CRC32 hex tags like [048B4AB1] and resolution tags like 1080p/720p
    cleaned = re.sub(r"\[[0-9A-Fa-f]{8}\]", " ", title)
    cleaned = re.sub(r"\b(?:1080|720|480|2160)p\b", " ", cleaned, flags=re.I)
    low = cleaned.lower()
    # Reject batch / multi-episode packs (01-10, 01-12, 1-24, Batch, Complete, Season 1 pack)
    if any(w in low for w in ("batch", "complete", "full season")):
        return False
    if re.search(r"(?:^|[\s\[(])0?\d{1,2}\s*[-~–]\s*0?\d{2}(?:$|[\s\]),])", low):
        return False
    # Reject .5 / recap specials (e.g. "S01E13.5", "S01E13 5 Recap", "- 13.5", "Episode 13 Recap") without rejecting 5.1 audio tags
    if re.search(rf"\b(?:s\d{{1,2}}e0?{ep}|0?{ep})(?:\.5(?![.\d])\b|\s+5(?![.\d])\b|\s+recap\b)", low):
        return False
    if re.search(r"\brecap\b", low) and re.search(rf"\b(?:s\d{{1,2}}e0?{ep}|0?{ep})\b", low):
        return False
    # Check explicit SxxEyy pattern first (must match exact season when given + exact ep!)
    m_se = re.search(r"\bs(\d{1,2})e(\d{1,3})\b", low)
    if m_se:
        if expected_season is not None and int(m_se.group(1)) != expected_season:
            return False
        return int(m_se.group(2)) == ep
    if expected_season == 1:
        if re.search(r"\b(?:season\s*[2-9]|[2-9](?:nd|rd|th)\s+season|s0?[2-9])\b", low):
            return False
    elif expected_season is not None and expected_season >= 2:
        if re.search(r"\bseason\s*1\b", low):
            return False
    # Check "- 04", "Ep 04", "Episode 04", " 04 "
    ep2 = f"{ep:02d}"
    pat = rf"(?:-\s*|ep(?:isode)?\.?\s*|\s)(?:0?{ep}|{ep2})(?:v\d)?(?:\s|\[|\(|\.|_|$)"
    return bool(re.search(pat, low))


def find_nyaa(query: str, ep: int | None = None, limit: int = 12) -> list[dict[str, Any]]:
    """Search Nyaa.si RSS across all anime (sub/hardsub/raw, any resolution; favors fast high-seeder 1080p)."""
    base = query.strip()
    expected_season = _extract_expected_season(base)
    if ep is not None:
        sxx_eyy = f"S{expected_season:02d}E{ep:02d}"
        base_core = re.sub(
            r"\b(?:season\s*\d{1,2}|\d{1,2}(?:nd|rd|th)\s+season|s0?\d{1,2})\b",
            "",
            base,
            flags=re.I,
        )
        base_core = re.sub(r"\s{2,}", " ", base_core).strip(" -:") or base
        # Bare episode numbers like "10" match "1080p"/"10bit" in newer episodes and can push the target
        # episode off Nyaa's 75-item RSS page. Try exact SxxEyy and quoted "- EE" tokens alongside bare numbers!
        attempts = [
            (f"{base_core} {sxx_eyy} 1080p", "1_2"),
            (f'{base} "- {ep:02d}" 1080p', "1_2"),
            (f"{base} {ep:02d} 1080p", "1_2"),
            (f"{base_core} {sxx_eyy}", "1_0"),
            (f'{base} "- {ep:02d}"', "1_0"),
            (f"{base} {ep:02d}", "1_0"),
        ] + ([(f"{base} {ep}", "1_0")] if ep < 10 else [])
    else:
        attempts = [(f"{base} 1080p", "1_2"), (base, "1_0")]

    for q_val, cat in attempts:
        params = urllib.parse.urlencode({"page": "rss", "q": q_val, "c": cat, "f": "0"})
        url = f"https://nyaa.si/?{params}"
        try:
            raw = _nyaa_fetch(url, timeout=15)
            root = ET.fromstring(raw)
        except Exception:
            continue

        items: list[dict[str, Any]] = []
        for it in root.findall("./channel/item"):
            title = (it.findtext("title") or "").strip()
            torrent_url = (it.findtext("link") or "").strip()
            info_hash = (it.findtext("nyaa:infoHash", namespaces=NYAA_NS) or "").strip()
            seeders = int(it.findtext("nyaa:seeders", namespaces=NYAA_NS) or 0)
            size = (it.findtext("nyaa:size", namespaces=NYAA_NS) or "").strip()
            if not info_hash or seeders < 1:
                continue
            if _NON_VIDEO_TORRENT_RE.search(title):
                continue
            low_t = title.lower()
            mb = _size_mb(size)
            if ep is not None:
                if mb > 2800:
                    continue
                if not _matches_exact_episode(title, ep, expected_season=expected_season):
                    continue
            magnet = (
                f"magnet:?xt=urn:btih:{info_hash}&dn={urllib.parse.quote(title)}"
                "&tr=http://nyaa.tracker.wf:7777/announce"
                "&tr=udp://open.stealth.si:80/announce"
                "&tr=udp://tracker.opentrackr.org:1337/announce"
            )
            trusted = any(g in title for g in ("SubsPlease", "Erai-raws", "ASW", "EMBER", "Judas", "ToonsHub", "VARYG", "DKB", "LoliHouse"))
            bonus = 800 if trusted else 0
            if "1080" in low_t:
                bonus += 200
            if "english dub" in low_t or "eng dub" in low_t:
                bonus -= 250
            if not trusted and ("av1" in low_t or (0 < mb < 220)):
                bonus -= 300
            # Fast compact 1080p HEVC (220-750MB) from trusted groups with healthy seeders downloads 3-4x faster!
            if trusted and 220 <= mb <= 750 and seeders >= 5:
                bonus += 350
            elif mb > 2000:
                bonus -= 300
            items.append({
                "title": title,
                "seeders": seeders,
                "size": size,
                "size_mb": round(mb, 1),
                "magnet": magnet,
                "torrent_url": torrent_url,
                "score": min(seeders, 120) * 15 + bonus,
            })
        if items:
            items.sort(key=lambda x: x["score"], reverse=True)
            return items[:limit]
    return []


def download_gofile(url: str, out_dir: Path, filename: str | None = None) -> list[Path]:
    """Download all video files from a gofile.io/d/<id> link using Gofile's public guest API (2026 X-Website-Token)."""
    import hashlib
    import os
    import time

    out_dir.mkdir(parents=True, exist_ok=True)
    m = re.search(r"gofile\.io/d/([A-Za-z0-9]+)", url)
    if not m:
        raise ValueError(f"Link Gofile không hợp lệ: {url}")
    cid = m.group(1)

    gf_ua = os.environ.get("GOFILE_USER_AGENT", "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/126.0.0.0 Safari/537.36")
    gf_lang = os.environ.get("GOFILE_LANGUAGE", "en-US")
    gf_salt = os.environ.get("GOFILE_WT_SALT", "12af056dacea0b")

    acc_req = urllib.request.Request(
        "https://api.gofile.io/accounts",
        data=b"",
        headers={"User-Agent": gf_ua, "Origin": "https://gofile.io", "Referer": "https://gofile.io/"},
        method="POST",
    )
    token = json.loads(urllib.request.urlopen(acc_req, timeout=15).read())["data"]["token"]

    res = None
    for off in (0, -1):
        win = int(time.time() // 14400) + off
        wt = hashlib.sha256(f"{gf_ua}::{gf_lang}::{token}::{win}::{gf_salt}".encode()).hexdigest()
        info_req = urllib.request.Request(
            f"https://api.gofile.io/contents/{cid}?contentFilter=&page=1&pageSize=1000&sortField=createTime&sortDirection=-1",
            headers={
                "Authorization": f"Bearer {token}",
                "X-Website-Token": wt,
                "X-BL": gf_lang,
                "User-Agent": gf_ua,
                "Origin": "https://gofile.io",
                "Referer": "https://gofile.io/",
            },
        )
        res = json.loads(urllib.request.urlopen(info_req, timeout=20).read())
        if res.get("status") == "ok":
            break
    if not res or res.get("status") != "ok":
        raise RuntimeError(f"Gofile API lỗi cho {cid}: {res}")

    children = (res.get("data") or {}).get("children") or {}
    saved: list[Path] = []
    for item in children.values():
        if item.get("type") != "file" or not item.get("link"):
            continue
        out_name = filename if (filename and len(children) == 1) else item["name"]
        dst = out_dir / out_name
        subprocess.run(
            ["curl", "-fL", "--retry", "3", "-A", gf_ua, "-H", f"Cookie: accountToken={token}", "-H", "Referer: https://gofile.io/", "-o", str(dst), item["link"]],
            check=True,
        )
        saved.append(dst)
    return saved


def download_magnet(
    magnet_or_torrent: str,
    out_dir: Path,
    max_wait_sec: int = 360,
    *,
    fallback_magnet: str = "",
    listen_port_base: int | None = None,
) -> list[Path]:
    """Download anime from Nyaa .torrent URL or magnet via aria2c (zero seeding, fast stall timeout)."""
    if not shutil.which("aria2c"):
        raise RuntimeError("Thiếu aria2c — cài bằng: sudo apt-get install -y aria2")
    out_dir.mkdir(parents=True, exist_ok=True)
    before = {p.resolve() for p in out_dir.rglob("*") if p.suffix.lower() in VIDEO_EXTS}

    target = magnet_or_torrent
    tmp_torrent: Path | None = None
    if magnet_or_torrent.startswith(("http://", "https://")) and ".torrent" in magnet_or_torrent:
        tmp_torrent = out_dir / "_src.torrent"
        try:
            tmp_torrent.write_bytes(_nyaa_fetch(magnet_or_torrent, timeout=20))
            target = str(tmp_torrent)
        except Exception:
            tmp_torrent.unlink(missing_ok=True)
            tmp_torrent = None
            if fallback_magnet:
                target = fallback_magnet
            else:
                raise

    ok_dl = False
    try:
        aria_cmd = [
            "aria2c",
            "--dir", str(out_dir),
            "--seed-time=0",
            "--bt-stop-timeout=50",
            "--max-connection-per-server=8",
            "--bt-max-peers=100",
            "--enable-dht=true",
            "--bt-enable-lpd=false",
            "--file-allocation=none",
            "--summary-interval=15",
        ]
        if listen_port_base is not None:
            aria_cmd.append(f"--listen-port={listen_port_base}-{listen_port_base + 3}")
            aria_cmd.append(f"--dht-listen-port={listen_port_base + 200}-{listen_port_base + 203}")
        aria_cmd.append(target)
        r = subprocess.run(
            aria_cmd,
            capture_output=True,
            text=True,
            timeout=max_wait_sec,
        )
        if r.returncode != 0:
            tail = (r.stdout + "\n" + r.stderr).strip()[-280:]
            raise RuntimeError(f"aria2c lỗi ({r.returncode}): {tail}")
        ok_dl = True
    finally:
        if tmp_torrent:
            tmp_torrent.unlink(missing_ok=True)
        for leftover in out_dir.rglob("*.aria2"):
            leftover.unlink(missing_ok=True)
        if not ok_dl:
            for partial in out_dir.rglob("*"):
                if partial.is_file() and partial.suffix.lower() in VIDEO_EXTS and partial.resolve() not in before:
                    partial.unlink(missing_ok=True)

    after = sorted(
        (p for p in out_dir.rglob("*") if p.suffix.lower() in VIDEO_EXTS and p.resolve() not in before),
        key=lambda p: p.name,
    )
    return after


_NON_VIDEO_TORRENT_RE = re.compile(
    r"\b(?:flac|mp3|vorbis|aac\s*album|ost|soundtrack|character\s*song|hi-res|24bit|48khz|96khz|iso|dvd-iso|audio-4u|manga|cbz|epub|pdf)\b",
    re.I,
)
_STOP_WORDS = {"the", "of", "in", "on", "at", "to", "a", "an", "and", "or", "is", "are", "no", "wa", "ga", "wo", "ni", "de", "season", "part"}


def _title_matches_query(title: str, query: str) -> bool:
    """Verify torrent title is actually for `query` anime and not a random audio/unrelated upload."""
    if _NON_VIDEO_TORRENT_RE.search(title):
        return False
    low_t = re.sub(r"[^a-z0-9]+", " ", title.lower())
    tokens = [w for w in re.findall(r"[a-z0-9]{3,}", query.lower()) if w not in _STOP_WORDS]
    if not tokens:
        return True
    matched = sum(1 for w in tokens if w in low_t)
    need = 1 if len(tokens) == 1 else max(2, (len(tokens) + 1) // 2)
    return matched >= min(need, len(tokens))


def find_tokyotosho(query: str, ep: int | None = None, limit: int = 6) -> list[dict[str, Any]]:
    """Backup anime source via TokyoTosho RSS (strict anime-title + video filter)."""
    terms = f"{query.strip()} {ep:02d}" if ep is not None else query.strip()
    params = urllib.parse.urlencode({"terms": terms, "type": "1"})
    url = f"https://www.tokyotosho.info/rss.php?{params}"
    try:
        raw = urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": UA}), timeout=12).read()
        root = ET.fromstring(raw)
    except Exception:
        return []
    out: list[dict[str, Any]] = []
    for it in root.findall("./channel/item"):
        title = (it.findtext("title") or "").strip()
        desc = (it.findtext("description") or "")
        if not _title_matches_query(title, query):
            continue
        if ep is not None and not _matches_exact_episode(title, ep, expected_season=_extract_expected_season(query)):
            continue
        m_tor = re.search(r'href="(https?://[^"]+\.torrent)"', desc)
        m_mag = re.search(r'href="(magnet:\?xt=urn:btih:[^"]+)"', desc)
        tor_u = m_tor.group(1).replace("&amp;", "&") if m_tor else ""
        mag_u = m_mag.group(1).replace("&amp;", "&") if m_mag else ""
        if not tor_u and not mag_u:
            continue
        out.append({
            "title": title,
            "seeders": 10,
            "size": "unknown",
            "size_mb": 0.0,
            "magnet": mag_u,
            "torrent_url": tor_u,
            "score": 100,
        })
        if len(out) >= limit:
            break
    return out


def _scan_streams_recursive(url: str, referer: str = "", depth: int = 0) -> list[tuple[str, str]]:
    """Follow up to 2 nested <iframe> embeds on anime sites (animotvslash, 9anime, zorotv...) to locate .m3u8/.mp4."""
    import html as html_lib

    hdr = {"User-Agent": UA}
    if referer:
        hdr["Referer"] = referer
    try:
        page = urllib.request.urlopen(urllib.request.Request(url, headers=hdr), timeout=12).read().decode("utf-8", "replace")
    except Exception:
        return []
    unesc = page.replace(r"\/", "/")
    found = [(u, url) for u in re.findall(r'https?://[^\s"\'<>\\]+\.(?:m3u8|mp4)(?:\?[^\s"\'<>\\]*)?', unesc)]
    if found or depth >= 2:
        return found
    for ifr in re.findall(r'<iframe[^>]+src=["\'](https?://[^"\']+)["\']', page, re.I)[:4]:
        ifr_url = html_lib.unescape(ifr)
        sub = _scan_streams_recursive(ifr_url, referer=url, depth=depth + 1)
        if sub:
            return sub
    return []


def download_web_url(url: str, out_dir: Path, out_template: str = "%(title)s.%(ext)s") -> list[Path]:
    """Download video from Gofile, magnet/torrent, yt-dlp sites, or anime web pages (animotvslash/9anime/zorotv/m3u8)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    if url.startswith("magnet:") or url.endswith(".torrent"):
        return download_magnet(url, out_dir)
    if "gofile.io/d/" in url:
        return download_gofile(url, out_dir)
    if not shutil.which("yt-dlp"):
        raise RuntimeError("Thiếu yt-dlp — cài bằng: pip install yt-dlp")
    before = {p.resolve() for p in out_dir.rglob("*") if p.suffix.lower() in VIDEO_EXTS}
    cmd = [
        "yt-dlp",
        "-N", "8",
        "-f", "bestvideo[height<=1080]+bestaudio/best[height<=1080]/best",
        "--merge-output-format", "mp4",
        "-o", str(out_dir / out_template),
        url,
    ]
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0:
        # Fallback: recursively scan page + embedded player iframes for .m3u8 / .mp4 streams
        streams = _scan_streams_recursive(url)
        if not streams:
            raise RuntimeError(f"Không lấy được video trực tiếp từ trang này: {r.stderr[:220]}")
        stream_u, ref_u = streams[0]
        subprocess.run(
            ["yt-dlp", "-N", "8", "--add-header", f"Referer:{ref_u}", "--merge-output-format", "mp4", "-o", str(out_dir / "web_video.%(ext)s"), stream_u],
            check=True,
        )
    return sorted(
        (p for p in out_dir.rglob("*") if p.suffix.lower() in VIDEO_EXTS and p.resolve() not in before),
        key=lambda p: p.name,
    )


def _download_single_episode(
    anime_name: str,
    ep: int,
    out_dir: Path,
    alt_names: list[str] | None = None,
) -> Path:
    existing = list(out_dir.glob(f"ep{ep:02d}.*"))
    if existing and existing[0].stat().st_size > 10_000_000:
        return existing[0]
    queries = list(dict.fromkeys(
        q.strip() for q in ([anime_name] + list(alt_names or [])) if q and q.strip()
    ))
    hits: list[dict[str, Any]] = []
    seen_uri: set[str] = set()
    for q in queries:
        for h in find_nyaa(q, ep=ep, limit=5):
            u = str(h.get("torrent_url") or h.get("magnet") or h.get("title") or "")
            if u and u not in seen_uri:
                seen_uri.add(u)
                hits.append(h)
    hits.sort(
        key=lambda x: (
            1 if "1080" in str(x.get("title") or "") else 0,
            int(x.get("seeders") or 0),
        ),
        reverse=True,
    )
    if len(hits) < 2:
        for q in queries:
            for h in find_tokyotosho(q, ep=ep, limit=3):
                u = str(h.get("torrent_url") or h.get("magnet") or h.get("title") or "")
                if u and u not in seen_uri:
                    seen_uri.add(u)
                    hits.append(h)
    if not hits:
        raise RuntimeError(f"Không tìm thấy '{anime_name}' tập {ep:02d} — thử gõ tên tiếng Anh/Nhật hoặc dán link web anime trực tiếp.")

    last_err = ""
    port_base = 6881 + (int(ep) % 20) * 4
    for cand in hits[:5]:
        dl_dir = out_dir / f"_dl_ep{ep:02d}"
        if dl_dir.exists():
            shutil.rmtree(dl_dir, ignore_errors=True)
        src_uri = cand.get("torrent_url") or cand["magnet"]
        print(f"[DL ep{ep:02d}] {cand['title']} ({cand['size']}, {cand['seeders']} seeds)", flush=True)
        try:
            files = download_magnet(
                src_uri,
                dl_dir,
                fallback_magnet=str(cand.get("magnet") or ""),
                listen_port_base=port_base,
            )
            if files:
                src = max(files, key=lambda p: p.stat().st_size)
                dst = out_dir / f"ep{ep:02d}{src.suffix.lower()}"
                src.replace(dst)
                shutil.rmtree(dl_dir, ignore_errors=True)
                return dst
        except Exception as exc:
            last_err = str(exc)
            shutil.rmtree(dl_dir, ignore_errors=True)
            continue
    raise RuntimeError(f"Tải tập {ep:02d} thất bại sau nhiều nguồn ({last_err[:160]})")


def auto_download_episodes(
    anime_name: str,
    eps: list[int],
    out_dir: Path,
    max_workers: int = 3,
    on_ep_done: Any = None,
    missing_out: list[int] | None = None,
    alt_names: list[str] | None = None,
) -> list[Path]:
    """Automatically find and download requested episodes (bounded concurrency + sequential retry on transient misses)."""
    from concurrent.futures import ThreadPoolExecutor, as_completed

    out_dir.mkdir(parents=True, exist_ok=True)
    if missing_out is not None:
        missing_out.clear()
    if len(eps) <= 1 or max_workers <= 1:
        saved = []
        for ep in eps:
            p = _download_single_episode(anime_name, ep, out_dir, alt_names=alt_names)
            if on_ep_done:
                on_ep_done(ep, p)
            saved.append(p)
        return saved

    results: dict[int, Path] = {}
    errors: dict[int, Exception] = {}
    with ThreadPoolExecutor(max_workers=min(max_workers, len(eps))) as pool:
        futs = {
            pool.submit(_download_single_episode, anime_name, ep, out_dir, alt_names): ep
            for ep in eps
        }
        for fut in as_completed(futs):
            ep = futs[fut]
            try:
                p = fut.result()
                results[ep] = p
                if on_ep_done:
                    on_ep_done(ep, p)
            except Exception as exc:
                errors[ep] = exc

    # Sequential 1-by-1 rescue pass for any episode dropped by parallel Nyaa/tracker burst
    if errors:
        retry_eps = sorted(errors.keys())
        print(f"[DL_RETRY] Thử tải lại tuần tự {len(retry_eps)} tập bị lỗi tải song song: {retry_eps}", flush=True)
        time.sleep(3.0)
        for ep in retry_eps:
            try:
                p = _download_single_episode(anime_name, ep, out_dir, alt_names=alt_names)
                results[ep] = p
                errors.pop(ep, None)
                if on_ep_done:
                    on_ep_done(ep, p)
            except Exception as exc:
                errors[ep] = exc

    if missing_out is not None and errors:
        missing_out.extend(sorted(errors.keys()))
    ordered = [results[ep] for ep in sorted(results)]
    if ordered:
        return ordered
    first_ep = min(errors)
    raise errors[first_ep]


def _download_mapped_single(
    spec: dict[str, Any],
    out_dir: Path,
) -> Path:
    """Download one episode from a multi-season plan (tries season-local ep first, then absolute ep fallback) -> ep{global_ep:02d}.ext."""
    gep = int(spec["global_ep"])
    existing = list(out_dir.glob(f"ep{gep:02d}.*"))
    if existing and existing[0].stat().st_size > 10_000_000:
        return existing[0]

    local_ep = int(spec.get("local_ep") or gep)
    abs_ep = int(spec.get("abs_ep") or gep)
    s_name = str(spec.get("search_name") or spec.get("season_title") or "").strip()
    alt_names = [str(x).strip() for x in (spec.get("alt_names") or []) if str(x).strip()]
    base_names = [str(x).strip() for x in (spec.get("base_names") or []) if str(x).strip()]

    # Build ordered (query_list, ep_num) pairs: season-specific local_ep first, then franchise absolute ep_num!
    search_plans: list[tuple[list[str], int]] = [
        (list(dict.fromkeys([s_name, *alt_names])), local_ep),
    ]
    if abs_ep != local_ep:
        search_plans.append((list(dict.fromkeys([*base_names, s_name, *alt_names])), abs_ep))

    hits: list[dict[str, Any]] = []
    seen_uri: set[str] = set()
    for q_list, ep_q in search_plans:
        for q in q_list:
            if not q:
                continue
            for h in find_nyaa(q, ep=ep_q, limit=5):
                u = str(h.get("torrent_url") or h.get("magnet") or h.get("title") or "")
                if u and u not in seen_uri:
                    seen_uri.add(u)
                    hits.append(h)
        if len(hits) >= 2:
            break
    hits.sort(
        key=lambda x: (
            1 if "1080" in str(x.get("title") or "") else 0,
            int(x.get("seeders") or 0),
        ),
        reverse=True,
    )
    if len(hits) < 2:
        for q_list, ep_q in search_plans:
            for q in q_list[:3]:
                if not q:
                    continue
                for h in find_tokyotosho(q, ep=ep_q, limit=3):
                    u = str(h.get("torrent_url") or h.get("magnet") or h.get("title") or "")
                    if u and u not in seen_uri:
                        seen_uri.add(u)
                        hits.append(h)
    if not hits:
        lbl = spec.get("label") or f"Tập {gep}"
        raise RuntimeError(f"Không tìm thấy '{s_name}' ({lbl}) trên nguồn tải tự động.")

    last_err = ""
    port_base = 6881 + (gep % 20) * 4
    for cand in hits[:5]:
        dl_dir = out_dir / f"_dl_ep{gep:02d}"
        if dl_dir.exists():
            shutil.rmtree(dl_dir, ignore_errors=True)
        src_uri = cand.get("torrent_url") or cand["magnet"]
        print(f"[DL ep{gep:02d} ({spec.get('label') or gep})] {cand['title']} ({cand['size']}, {cand['seeders']} seeds)", flush=True)
        try:
            files = download_magnet(
                src_uri,
                dl_dir,
                fallback_magnet=str(cand.get("magnet") or ""),
                listen_port_base=port_base,
            )
            if files:
                src = max(files, key=lambda p: p.stat().st_size)
                dst = out_dir / f"ep{gep:02d}{src.suffix.lower()}"
                src.replace(dst)
                shutil.rmtree(dl_dir, ignore_errors=True)
                return dst
        except Exception as exc:
            last_err = str(exc)
            shutil.rmtree(dl_dir, ignore_errors=True)
            continue
    raise RuntimeError(f"Tải {spec.get('label') or f'tập {gep:02d}'} thất bại sau nhiều nguồn ({last_err[:160]})")


def download_mapped_episodes(
    ep_plan_map: dict[int, dict[str, Any]],
    eps: list[int],
    out_dir: Path,
    max_workers: int = 3,
    on_ep_done: Any = None,
    missing_out: list[int] | None = None,
) -> list[Path]:
    """Download multi-season mapped global episodes with bounded parallelism + sequential rescue pass."""
    from concurrent.futures import ThreadPoolExecutor, as_completed

    out_dir.mkdir(parents=True, exist_ok=True)
    if missing_out is not None:
        missing_out.clear()
    valid_eps = [int(e) for e in eps if int(e) in ep_plan_map]
    if not valid_eps:
        return []
    if len(valid_eps) <= 1 or max_workers <= 1:
        saved = []
        for gep in valid_eps:
            p = _download_mapped_single(ep_plan_map[gep], out_dir)
            if on_ep_done:
                on_ep_done(gep, p)
            saved.append(p)
        return saved

    results: dict[int, Path] = {}
    errors: dict[int, Exception] = {}
    with ThreadPoolExecutor(max_workers=min(max_workers, len(valid_eps))) as pool:
        futs = {pool.submit(_download_mapped_single, ep_plan_map[gep], out_dir): gep for gep in valid_eps}
        for fut in as_completed(futs):
            gep = futs[fut]
            try:
                p = fut.result()
                results[gep] = p
                if on_ep_done:
                    on_ep_done(gep, p)
            except Exception as exc:
                errors[gep] = exc

    if errors:
        retry_eps = sorted(errors.keys())
        print(f"[DL_RETRY_MULTI] Thử tải lại tuần tự {len(retry_eps)} tập nhiều phần: {retry_eps}", flush=True)
        time.sleep(3.0)
        for gep in retry_eps:
            try:
                p = _download_mapped_single(ep_plan_map[gep], out_dir)
                results[gep] = p
                errors.pop(gep, None)
                if on_ep_done:
                    on_ep_done(gep, p)
            except Exception as exc:
                errors[gep] = exc

    if missing_out is not None and errors:
        missing_out.extend(sorted(errors.keys()))
    ordered = [results[gep] for gep in sorted(results)]
    if ordered:
        return ordered
    first_ep = min(errors)
    raise errors[first_ep]


def _parse_srt(text: str) -> list[dict[str, Any]]:
    segs = []
    for block in re.split(r"\r?\n\r?\n+", text.strip()):
        lines = [ln.strip() for ln in block.splitlines() if ln.strip()]
        if len(lines) < 2:
            continue
        ts_line = next((ln for ln in lines if "-->" in ln), None)
        if not ts_line:
            continue
        m = re.match(r"(\d+):(\d+):(\d+)[,.](\d+)\s*-->\s*(\d+):(\d+):(\d+)[,.](\d+)", ts_line)
        if not m:
            continue
        h1, m1, s1, ms1, h2, m2, s2, ms2 = map(int, m.groups())
        t0 = h1 * 3600 + m1 * 60 + s1 + ms1 / 1000.0
        t1 = h2 * 3600 + m2 * 60 + s2 + ms2 / 1000.0
        idx = lines.index(ts_line)
        txt = re.sub(r"<[^>]+>|\{[^}]+\}", "", " ".join(lines[idx + 1 :])).strip()
        if txt:
            segs.append({"start": round(t0, 2), "end": round(t1, 2), "text": txt})
    return segs


def extract_or_transcribe(video_path: Path, out_json: Path, language: str | None = None) -> list[dict[str, Any]]:
    """
    0-VND dialogue extraction:
      1. Try instant (<1s) embedded MKV softsub extraction via ffmpeg (SubsPlease/Erai-raws = 100% accurate!).
      2. Fall back to local faster-whisper (CPU/GPU, 0 VND) if raw video has no softsub track.
    """
    if out_json.exists() and out_json.stat().st_size > 200:
        return json.loads(out_json.read_text(encoding="utf-8"))

    # Step 1: Try instant embedded subtitle extraction
    srt_tmp = out_json.with_suffix(".srt")
    probe = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "s", "-show_entries", "stream=index:stream_tags=language", "-of", "json", str(video_path)],
        capture_output=True, text=True,
    )
    streams = json.loads(probe.stdout or "{}").get("streams", []) if probe.returncode == 0 else []
    if streams:
        # Prefer Vietnamese or English softsub track
        sub_idx = 0
        for i, st in enumerate(streams):
            lang = (st.get("tags", {}).get("language") or "").lower()
            if lang in ("vie", "vi"):
                sub_idx = i
                break
            if lang in ("eng", "en"):
                sub_idx = i
        r = subprocess.run(
            ["ffmpeg", "-y", "-v", "error", "-i", str(video_path), "-map", f"0:s:{sub_idx}", str(srt_tmp)],
            capture_output=True, text=True,
        )
        if r.returncode == 0 and srt_tmp.exists() and srt_tmp.stat().st_size > 200:
            segs = _parse_srt(srt_tmp.read_text(encoding="utf-8", errors="replace"))
            if len(segs) >= 30:
                out_json.write_text(json.dumps(segs, indent=2, ensure_ascii=False), encoding="utf-8")
                srt_tmp.unlink(missing_ok=True)
                print(f"[SUB_MKV_OK] {video_path.name}: {len(segs)} lines extracted in <1s!", flush=True)
                return segs
        srt_tmp.unlink(missing_ok=True)

    # Step 2: Local faster-whisper fallback (0 VND forever)
    import soundfile as sf
    from faster_whisper import WhisperModel

    wav_tmp = out_json.with_suffix(".16k.wav")
    subprocess.run(
        ["ffmpeg", "-y", "-v", "error", "-i", str(video_path), "-vn", "-ac", "1", "-ar", "16000", "-f", "wav", str(wav_tmp)],
        check=True,
    )
    audio, _ = sf.read(str(wav_tmp), dtype="float32")
    wav_tmp.unlink(missing_ok=True)

    model = WhisperModel("base", device="cpu", compute_type="int8")
    kw: dict[str, Any] = {"task": "translate", "vad_filter": True}
    if language:
        kw["language"] = language
    seg_iter, _ = model.transcribe(audio, **kw)
    segs = [{"start": round(s.start, 2), "end": round(s.end, 2), "text": s.text.strip()} for s in seg_iter if s.text.strip()]
    out_json.write_text(json.dumps(segs, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[WHISPER_OK] {video_path.name}: {len(segs)} lines transcribed locally (0 VND)!", flush=True)
    return segs
