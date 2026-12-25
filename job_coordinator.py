#!/usr/bin/env python3
"""
Akame Studio — Distributed Atomic Shared Queue & Lease Coordinator (P0 Anti-Duplicate).

Guarantees across Server 1 (ARM64), Server 2 (x64), cron, new-episode watch, manual runs,
double-clicks, multi-device dispatch, retries, and job replacements:
  - Canonical series identity via AniList ID + normalized season/part + EN/JP/VI alias registry
  - Never merges distinct seasons (Season 1 != Season 2 != Season 4 != Part 2)
  - Atomic Compare-And-Swap (CAS) on versioned `active_queue.json` (GitHub Contents SHA or local lock)
  - Non-overlapping episode ranges on the same series OR distinct series run in parallel
  - Owner run_id + fencing_token, lease renewal, safe expiry, mandatory pre-upload ownership check
  - Only the owning run_id (or confirmed-completed reap) may release a lease
"""
from __future__ import annotations

import base64
import json
import os
import re
import threading
import time
import unicodedata
import urllib.error
import urllib.request
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

TZ_VN = timezone(timedelta(hours=7))
DEFAULT_TTL_SEC = 2700  # 45 minutes between renewals


def _strip_accents(s: str) -> str:
    s = s.replace("đ", "d").replace("Đ", "D")
    nfd = unicodedata.normalize("NFD", s)
    return "".join(ch for ch in nfd if unicodedata.category(ch) != "Mn")


_ROMAN_SEASON = {"ii": 2, "iii": 3, "iv": 4, "v": 5, "vi": 6}


def extract_season_part(title: str) -> tuple[str, int, int]:
    """Return (base_slug, season_num, part_num) so Season 1/2/4 & Part 1/2 never collide."""
    raw = _strip_accents(str(title or "")).lower()
    raw = re.sub(r"[‐‑‒–—−]", "-", raw)

    season = 1
    part = 1

    # Explicit season patterns: Season 2, S2, 2nd Season, Mùa 2, Phần 2 (when no Season present)
    m_s = re.search(r"\b(?:season|ss|mua)\s*(\d{1,2})\b", raw)
    if not m_s:
        m_s = re.search(r"\bs(\d{1,2})\b(?!e\d)", raw)
    if not m_s:
        m_s = re.search(r"\b(\d{1,2})(?:st|nd|rd|th)\s+season\b", raw)
    if m_s:
        season = max(1, int(m_s.group(1)))
        raw = raw[: m_s.start()] + " " + raw[m_s.end() :]
    else:
        # Trailing Roman numeral (e.g. "Overlord IV", "Mob Psycho 100 II")
        m_rom = re.search(r"(?:^|\s)(ii|iii|iv|v|vi)\s*$", raw.strip())
        if m_rom:
            season = _ROMAN_SEASON[m_rom.group(1)]
            raw = raw[: m_rom.start()]

    # Explicit part / cour patterns: Part 2, Cour 2, Phan 2
    m_p = re.search(r"\b(?:part|cour|phan)\s*(\d{1,2})\b", raw)
    if m_p:
        part = max(1, int(m_p.group(1)))
        raw = raw[: m_p.start()] + " " + raw[m_p.end() :]

    # Normalize remaining title slug
    base = re.sub(r"[^a-z0-9]+", " ", raw).strip()
    base = re.sub(r"\s+", "_", base)
    return base or "untitled", season, part


def normalize_alias_key(title: str) -> str:
    base, season, part = extract_season_part(title)
    return f"{base}::s{season}p{part}"


def canonical_series_key(
    title: str,
    anilist_id: int | str | None = None,
    aliases: list[str] | None = None,
    alias_registry: dict[str, str] | None = None,
) -> str:
    """Compute stable canonical identity: AniList ID first, else alias registry hit, else normalized slug+season+part."""
    if anilist_id is not None and str(anilist_id).strip().isdigit() and int(anilist_id) > 0:
        return f"anilist:{int(anilist_id)}"
    reg = alias_registry or {}
    for cand in [title, *(aliases or [])]:
        if not cand or not str(cand).strip():
            continue
        ak = normalize_alias_key(str(cand))
        if ak in reg:
            return reg[ak]
    return f"title:{normalize_alias_key(title)}"


def ranges_overlap(s1: int, e1: int, s2: int, e2: int) -> bool:
    """True when episode intervals [s1, e1] and [s2, e2] intersect (0 end means open-ended to +inf)."""
    hi1 = float("inf") if int(e1) <= 0 else int(e1)
    hi2 = float("inf") if int(e2) <= 0 else int(e2)
    return max(int(s1), int(s2)) <= min(hi1, hi2)


def _all_alias_keys(title: str, aliases: list[str] | None = None) -> list[str]:
    out: list[str] = []
    seen: set[str] = set()
    for raw in [title, *(aliases or [])]:
        if not raw or not str(raw).strip():
            continue
        k = normalize_alias_key(str(raw))
        if k not in seen:
            seen.add(k)
            out.append(k)
    return out


class CASConflictError(RuntimeError):
    """Raised when a concurrent writer updated the queue state first."""


class LeaseLostError(RuntimeError):
    """Raised when a worker's lease expired or was reclaimed by another run_id."""


@dataclass
class AcquireResult:
    acquired: bool
    lease: dict[str, Any] | None = None
    conflict: dict[str, Any] | None = None
    reason: str = ""


class InMemoryCASStore:
    """Thread-safe atomic versioned store for deterministic 100-pair concurrency testing."""

    def __init__(self, initial: dict[str, Any] | None = None) -> None:
        self._lock = threading.Lock()
        self._state: dict[str, Any] = json.loads(json.dumps(initial or _empty_queue()))
        self._rev = 1

    def read(self) -> tuple[dict[str, Any], str]:
        with self._lock:
            return json.loads(json.dumps(self._state)), str(self._rev)

    def cas_write(self, new_state: dict[str, Any], expected_token: str | None, message: str = "") -> str:
        with self._lock:
            if expected_token is not None and expected_token != str(self._rev):
                raise CASConflictError(f"Expected rev {expected_token}, actual {self._rev}")
            self._rev += 1
            self._state = json.loads(json.dumps(new_state))
            return str(self._rev)


class LocalFileCASStore:
    """Process-safe local JSON CAS store using fcntl exclusive lock + version token."""

    def __init__(self, path: Path) -> None:
        self.path = Path(path).resolve()
        self.lock_path = self.path.with_suffix(self.path.suffix + ".lock")

    def _with_lock(self, fn):
        import fcntl

        self.path.parent.mkdir(parents=True, exist_ok=True)
        with open(self.lock_path, "a+", encoding="utf-8") as lf:
            fcntl.flock(lf.fileno(), fcntl.LOCK_EX)
            try:
                return fn()
            finally:
                fcntl.flock(lf.fileno(), fcntl.LOCK_UN)

    def read(self) -> tuple[dict[str, Any], str]:
        def _do():
            if not self.path.exists():
                return _empty_queue(), "0"
            data = json.loads(self.path.read_text(encoding="utf-8"))
            return data, str(data.get("version", 0))
        return self._with_lock(_do)

    def cas_write(self, new_state: dict[str, Any], expected_token: str | None, message: str = "") -> str:
        def _do():
            cur_ver = "0"
            if self.path.exists():
                cur = json.loads(self.path.read_text(encoding="utf-8"))
                cur_ver = str(cur.get("version", 0))
            if expected_token is not None and expected_token != cur_ver:
                raise CASConflictError(f"Local CAS mismatch: expected {expected_token}, actual {cur_ver}")
            tmp = self.path.with_suffix(".tmp")
            tmp.write_text(json.dumps(new_state, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
            tmp.replace(self.path)
            return str(new_state.get("version", 0))
        return self._with_lock(_do)


class GitHubCASStore:
    """True distributed atomic Compare-And-Swap backed by GitHub Contents API blob SHA on branch `s2-status`."""

    def __init__(
        self,
        repo: str,
        token: str,
        branch: str = "s2-status",
        rel_path: str = "active_queue.json",
        api_base: str = "",
    ) -> None:
        self.repo = repo.strip()
        self.token = token.strip()
        self.branch = branch
        self.rel_path = rel_path.strip().lstrip("/")
        self.api_base = (api_base or os.environ.get("GITHUB_API_URL") or "https://api.github.com").strip().rstrip("/")
        self._branch_ready = False

    def _api(self, method: str, path: str, body: dict | None = None, timeout: int = 20) -> Any:
        data = json.dumps(body).encode("utf-8") if body is not None else None
        req = urllib.request.Request(
            f"{self.api_base}/repos/{self.repo}{path}",
            data=data,
            method=method,
            headers={
                "Authorization": f"Bearer {self.token}",
                "Accept": "application/vnd.github+json",
                "User-Agent": "AkameQueueCAS/1.0",
                **({"Content-Type": "application/json"} if data is not None else {}),
            },
        )
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw = resp.read()
            return json.loads(raw) if raw else {}

    def _ensure_branch(self) -> None:
        if self._branch_ready:
            return
        try:
            self._api("GET", f"/git/ref/heads/{self.branch}")
            self._branch_ready = True
        except urllib.error.HTTPError as exc:
            if exc.code == 404:
                main_ref = self._api("GET", "/git/ref/heads/main")
                self._api("POST", "/git/refs", {"ref": f"refs/heads/{self.branch}", "sha": main_ref["object"]["sha"]})
                self._branch_ready = True
            else:
                raise

    def read(self) -> tuple[dict[str, Any], str | None]:
        self._ensure_branch()
        is_queue = self.rel_path == "active_queue.json"
        try:
            obj = self._api("GET", f"/contents/{self.rel_path}?ref={self.branch}")
            sha = str(obj.get("sha") or "")
            raw = base64.b64decode(obj.get("content", "")).decode("utf-8")
            parsed = json.loads(raw)
            if not isinstance(parsed, dict):
                parsed = _empty_queue() if is_queue else {}
            return parsed, sha
        except urllib.error.HTTPError as exc:
            if exc.code == 404:
                return (_empty_queue() if is_queue else {}), None
            raise

    def cas_write(self, new_state: dict[str, Any], expected_token: str | None, message: str = "") -> str:
        self._ensure_branch()
        body: dict[str, Any] = {
            "message": message or f"CAS update {self.rel_path} v{new_state.get('version', 0)}",
            "content": base64.b64encode(json.dumps(new_state, indent=2, ensure_ascii=False).encode("utf-8")).decode("ascii"),
            "branch": self.branch,
        }
        if expected_token:
            body["sha"] = expected_token
        try:
            res = self._api("PUT", f"/contents/{self.rel_path}", body)
            return str((res.get("content") or {}).get("sha") or "")
        except urllib.error.HTTPError as exc:
            if exc.code in (409, 422):
                raise CASConflictError(f"GitHub CAS conflict on {self.rel_path} (HTTP {exc.code})") from exc
            raise


def _empty_queue() -> dict[str, Any]:
    return {
        "schema_version": 2,
        "version": 0,
        "next_fencing_token": 1,
        "updated_at": "",
        "leases": [],
        "alias_registry": {},
    }


def _now_vn_str(ts: float | None = None) -> str:
    dt = datetime.fromtimestamp(ts if ts is not None else time.time(), TZ_VN)
    return dt.strftime("%H:%M:%S %d/%m/%Y")


class SharedQueueCoordinator:
    """Atomic cross-server lease coordinator with zero reliance on random delays or localStorage."""

    def __init__(self, store: Any, clock=time.time) -> None:
        self.store = store
        self._clock = clock

    def _prune_expired(self, state: dict[str, Any], now: float) -> list[dict[str, Any]]:
        active = []
        for l in state.get("leases") or []:
            if not isinstance(l, dict):
                continue
            if float(l.get("expires_at") or 0.0) > now:
                active.append(l)
        return active

    def _find_conflict(
        self,
        active_leases: list[dict[str, Any]],
        series_key: str,
        alias_keys: list[str],
        ep_start: int,
        ep_end: int,
        owner_run_id: str,
        extra_series_keys: list[str] | None = None,
    ) -> dict[str, Any] | None:
        alias_set = set(alias_keys)
        my_keys = {str(k).strip() for k in [series_key, *(extra_series_keys or [])] if str(k or "").strip()}
        for lease in active_leases:
            if str(lease.get("owner_run_id") or "") == str(owner_run_id):
                continue
            lease_skey = str(lease.get("series_key") or "").strip()
            lease_keys = {
                str(k).strip()
                for k in [lease_skey, *(lease.get("extra_series_keys") or [])]
                if str(k or "").strip()
            }
            direct_overlap = bool(my_keys & lease_keys)
            if direct_overlap:
                # Multi-season runs use global episode numbering while single-season uses local numbering:
                # any shared season key with a multi-season lease is an immediate cross-machine conflict.
                if len(my_keys) > 1 or len(lease_keys) > 1:
                    return lease
                if ranges_overlap(ep_start, ep_end, int(lease.get("ep_start") or 1), int(lease.get("ep_end") or 0)):
                    return lease
                continue
            same_alias = bool(alias_set & set(lease.get("alias_keys") or []))
            if not same_alias:
                continue
            # Guard: if BOTH have explicit distinct AniList IDs (and no shared multi-season key), never merge!
            my_has_anilist = any(k.startswith("anilist:") for k in my_keys)
            lease_has_anilist = any(k.startswith("anilist:") for k in lease_keys)
            if my_has_anilist and lease_has_anilist:
                continue
            if ranges_overlap(ep_start, ep_end, int(lease.get("ep_start") or 1), int(lease.get("ep_end") or 0)):
                return lease
        return None

    def acquire_lease(
        self,
        *,
        anime: str,
        owner_run_id: str,
        server_id: str,
        ep_start: int = 1,
        ep_end: int = 0,
        anilist_id: int | None = None,
        aliases: list[str] | None = None,
        extra_series_keys: list[str] | None = None,
        ttl_sec: int = DEFAULT_TTL_SEC,
        source_mode: str = "search",
        max_cas_attempts: int = 12,
    ) -> AcquireResult:
        """Atomically claim exclusive ownership of (canonical_series, episode_range) via CAS."""
        if not owner_run_id:
            raise ValueError("owner_run_id is required to acquire a shared queue lease.")
        alias_keys = _all_alias_keys(anime, aliases)
        clean_extra_keys = list(dict.fromkeys(str(k).strip() for k in (extra_series_keys or []) if str(k or "").strip()))

        for _ in range(max_cas_attempts):
            state, tok = self.store.read()
            now = float(self._clock())
            reg = dict(state.get("alias_registry") or {})
            s_key = canonical_series_key(anime, anilist_id=anilist_id, aliases=aliases, alias_registry=reg)
            active = self._prune_expired(state, now)

            # Check existing lease held by the SAME owner_run_id (idempotent re-acquire / double-click)
            existing_own = next(
                (l for l in active if str(l.get("owner_run_id")) == str(owner_run_id) and str(l.get("series_key")) == s_key),
                None,
            )
            if existing_own is not None:
                return AcquireResult(acquired=True, lease=dict(existing_own), reason="Đã giữ chỗ bởi chính lượt chạy này.")

            conflict = self._find_conflict(
                active, s_key, alias_keys, ep_start, ep_end, owner_run_id,
                extra_series_keys=clean_extra_keys,
            )
            if conflict is not None:
                return AcquireResult(
                    acquired=False,
                    conflict=dict(conflict),
                    reason=(
                        f"'{anime}' (tập {ep_start}–{ep_end or 'hết'}) đang được {conflict.get('server_id')} "
                        f"xử lý (run {conflict.get('owner_run_id')}, tập {conflict.get('ep_start')}–{conflict.get('ep_end') or 'hết'})."
                    ),
                )

            fencing = int(state.get("next_fencing_token") or 1)
            lease_id = f"{server_id}:{owner_run_id}:{fencing}"
            # Avoid polluting alias_registry with Season 2/3 aliases mapped to Season 1's key on multi-season runs
            if len(clean_extra_keys) <= 1:
                for ak in alias_keys:
                    reg[ak] = s_key
            new_lease = {
                "lease_id": lease_id,
                "series_key": s_key,
                **({"extra_series_keys": clean_extra_keys} if clean_extra_keys else {}),
                "anilist_id": int(anilist_id) if anilist_id and str(anilist_id).isdigit() else None,
                "anime": anime,
                "aliases": list(dict.fromkeys([anime, *(aliases or [])])),
                "alias_keys": alias_keys,
                "ep_start": int(ep_start),
                "ep_end": int(ep_end),
                "owner_run_id": str(owner_run_id),
                "server_id": str(server_id),
                "source_mode": str(source_mode),
                "fencing_token": fencing,
                "acquired_at": round(now, 3),
                "heartbeat_at": round(now, 3),
                "expires_at": round(now + max(60, int(ttl_sec)), 3),
                "updated_at": _now_vn_str(now),
            }
            next_state = {
                "schema_version": 2,
                "version": int(state.get("version") or 0) + 1,
                "next_fencing_token": fencing + 1,
                "updated_at": _now_vn_str(now),
                "leases": active + [new_lease],
                "alias_registry": reg,
            }
            try:
                self.store.cas_write(next_state, tok, message=f"Queue lease: {server_id} claims {anime} ({owner_run_id})")
                return AcquireResult(acquired=True, lease=new_lease, reason="Đã đặt chỗ nguyên tử thành công.")
            except CASConflictError:
                continue

        return AcquireResult(acquired=False, reason="Tranh chấp hàng chờ quá nhiều lần, vui lòng thử lại.")

    def claim_next_candidate(
        self,
        candidates: list[dict[str, Any]],
        *,
        owner_run_id: str,
        server_id: str,
        ttl_sec: int = DEFAULT_TTL_SEC,
    ) -> tuple[dict[str, Any] | None, AcquireResult]:
        """Atomically claim the first non-conflicting candidate; on CAS race loss, re-read and take the next."""
        last_reason = "Chưa có phim ứng viên phù hợp."
        for cand in candidates:
            anime = str(cand.get("title") or cand.get("anime") or "").strip()
            if not anime:
                continue
            aliases = [x for x in (cand.get("aliases") or [cand.get("alt_title"), cand.get("search_name"), cand.get("alt_search")]) if x]
            res = self.acquire_lease(
                anime=anime,
                owner_run_id=owner_run_id,
                server_id=server_id,
                ep_start=int(cand.get("ep_start") or 1),
                ep_end=int(cand.get("ep_end") or cand.get("episodes") or 0),
                anilist_id=cand.get("anilist_id") or cand.get("id"),
                aliases=aliases,
                ttl_sec=ttl_sec,
            )
            if res.acquired:
                return cand, res
            last_reason = res.reason
        return None, AcquireResult(
            acquired=False,
            reason=f"Hết ứng viên trống trong hàng chờ ({last_reason}) — tạm chờ thay vì làm trùng.",
        )

    def renew_lease(self, lease_id: str, owner_run_id: str, fencing_token: int, ttl_sec: int = DEFAULT_TTL_SEC) -> dict[str, Any]:
        """Extend an active lease ONLY if owner_run_id + fencing_token still own it."""
        for _ in range(8):
            state, tok = self.store.read()
            now = float(self._clock())
            active = self._prune_expired(state, now)
            idx = next(
                (
                    i for i, l in enumerate(active)
                    if l.get("lease_id") == lease_id
                    and str(l.get("owner_run_id")) == str(owner_run_id)
                    and int(l.get("fencing_token") or -1) == int(fencing_token)
                ),
                None,
            )
            if idx is None:
                raise LeaseLostError(f"Lease {lease_id} đã hết hạn hoặc thuộc về lượt chạy khác (owner={owner_run_id}).")
            updated = dict(active[idx])
            updated["heartbeat_at"] = round(now, 3)
            updated["expires_at"] = round(now + max(60, int(ttl_sec)), 3)
            updated["updated_at"] = _now_vn_str(now)
            active[idx] = updated
            next_state = {
                **state,
                "version": int(state.get("version") or 0) + 1,
                "updated_at": _now_vn_str(now),
                "leases": active,
            }
            try:
                self.store.cas_write(next_state, tok, message=f"Queue renew: {lease_id}")
                return updated
            except CASConflictError:
                continue
        raise LeaseLostError(f"Không thể gia hạn lease {lease_id} do xung đột đồng thời.")

    def verify_lease_owner(self, lease_id: str, owner_run_id: str, fencing_token: int) -> dict[str, Any]:
        """Mandatory check right before upload: fails closed if an old/expired lease woke back up."""
        state, _ = self.store.read()
        now = float(self._clock())
        active = self._prune_expired(state, now)
        match = next(
            (
                l for l in active
                if l.get("lease_id") == lease_id
                and str(l.get("owner_run_id")) == str(owner_run_id)
                and int(l.get("fencing_token") or -1) == int(fencing_token)
            ),
            None,
        )
        if match is None:
            raise LeaseLostError(
                f"Không còn quyền giữ chỗ hợp lệ ({lease_id}) trước khi upload — dừng đăng để tránh trùng video."
            )
        return match

    def release_lease(
        self,
        lease_id: str,
        owner_run_id: str,
        *,
        fencing_token: int | None = None,
        confirmed_dead: bool = False,
    ) -> bool:
        """Release a lease. ONLY the owning run_id may release it, unless confirmed_dead=True from verified reaper."""
        for _ in range(8):
            state, tok = self.store.read()
            now = float(self._clock())
            leases = list(state.get("leases") or [])
            target = next((l for l in leases if l.get("lease_id") == lease_id), None)
            if target is None:
                return False
            if not confirmed_dead:
                if str(target.get("owner_run_id")) != str(owner_run_id):
                    raise PermissionError(
                        f"Chỉ chủ sở hữu ({target.get('owner_run_id')}) mới được nhả lease {lease_id} (nhận {owner_run_id})."
                    )
                if fencing_token is not None and int(target.get("fencing_token") or -1) != int(fencing_token):
                    raise PermissionError(f"Sai fencing_token khi nhả lease {lease_id}.")
            kept = [l for l in leases if l.get("lease_id") != lease_id and float(l.get("expires_at") or 0.0) > now]
            next_state = {
                **state,
                "version": int(state.get("version") or 0) + 1,
                "updated_at": _now_vn_str(now),
                "leases": kept,
            }
            try:
                self.store.cas_write(next_state, tok, message=f"Queue release: {lease_id}")
                return True
            except CASConflictError:
                continue
        return False

    def list_active_leases(self, now_ts: float | None = None) -> list[dict[str, Any]]:
        state, _ = self.store.read()
        return self._prune_expired(state, float(self._clock() if now_ts is None else now_ts))


def build_default_coordinator(local_fallback: Path | None = None) -> SharedQueueCoordinator:
    """Use GitHub CAS store on cloud runners (when GITHUB_TOKEN + GITHUB_REPOSITORY set), else local file CAS."""
    repo = os.environ.get("GITHUB_REPOSITORY", "").strip()
    token = os.environ.get("GITHUB_TOKEN", "").strip()
    if repo and token:
        return SharedQueueCoordinator(GitHubCASStore(repo, token))
    return SharedQueueCoordinator(LocalFileCASStore(local_fallback or (Path(__file__).resolve().parent / ".akame_queue.json")))
