#!/usr/bin/env python3
"""
Akame Studio — ID-Based Concurrent State Merger & Verified Git Push (P0 Zero Data Loss).

Prevents cross-server overwrites on done_history.json, tracked_series.json,
pending_publish.json, copyright_blacklist.json, and studio_config.json, and replaces
the silent-success `git pull --rebase && git push || sleep 3` shell loop with true
error-checked, conflict-free ID-based merging.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

from job_coordinator import canonical_series_key

STATE_FILES = (
    "done_history.json",
    "tracked_series.json",
    "pending_publish.json",
    "copyright_blacklist.json",
    "studio_config.json",
)


def _load_json(path: Path, default: Any) -> Any:
    if not path.exists():
        return default
    try:
        parsed = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(parsed, type(default)):
            return parsed
    except Exception:
        pass
    return default


def merge_done_history(remote: list[dict], local: list[dict]) -> list[dict]:
    """Merge video history records by stable ID / youtube_id without dropping records from either server."""
    by_key: dict[str, dict] = {}
    order: list[str] = []

    def _key(item: dict) -> str:
        iid = str(item.get("id") or "").strip()
        if iid:
            return f"id:{iid}"
        vid = str(item.get("youtube_id") or "").strip()
        if vid:
            return f"yt:{vid}"
        return f"anon:{item.get('anime','')}:{item.get('ep_range','')}:{item.get('created_at','')}"

    for src in (remote or []):
        if not isinstance(src, dict):
            continue
        k = _key(src)
        if k not in by_key:
            order.append(k)
        by_key[k] = dict(src)

    for loc in (local or []):
        if not isinstance(loc, dict):
            continue
        k = _key(loc)
        if k not in by_key:
            order.insert(0, k)
            by_key[k] = dict(loc)
        else:
            merged = dict(by_key[k])
            for fk, fv in loc.items():
                if fv is None or fv == "" or fv == []:
                    if fk not in merged:
                        merged[fk] = fv
                elif fk == "copyright" and isinstance(fv, dict) and isinstance(merged.get("copyright"), dict):
                    # Keep the newer copyright/status check timestamp
                    r_ts = int((merged["copyright"] or {}).get("checked_at") or 0)
                    l_ts = int(fv.get("checked_at") or 0)
                    if l_ts >= r_ts:
                        merged["copyright"] = fv
                else:
                    merged[fk] = fv
            by_key[k] = merged
    return [by_key[k] for k in order]


def _contiguous_up_to(done_eps: list[int]) -> int:
    s = set(int(x) for x in done_eps if int(x) >= 1)
    k = 0
    while (k + 1) in s:
        k += 1
    return k


def merge_tracked_series(remote: list[dict], local: list[dict]) -> list[dict]:
    """Merge tracked_series by canonical series key (AniList ID / normalized season) preserving exact episode sets."""
    by_key: dict[str, dict] = {}
    order: list[str] = []

    def _skey(entry: dict) -> str:
        return canonical_series_key(
            str(entry.get("anime") or entry.get("search_name") or ""),
            anilist_id=entry.get("anilist_id"),
            aliases=[str(entry.get("search_name") or "")],
        )

    for src in (remote or []):
        if not isinstance(src, dict):
            continue
        k = _skey(src)
        if k not in by_key:
            order.append(k)
        by_key[k] = dict(src)

    for loc in (local or []):
        if not isinstance(loc, dict):
            continue
        k = _skey(loc)
        if k not in by_key:
            order.insert(0, k)
            by_key[k] = dict(loc)
        else:
            r = dict(by_key[k])
            # Union exact done_eps sets cleanly
            r_eps = set(int(x) for x in (r.get("done_eps") or []) if int(x) >= 1)
            if not r_eps and int(r.get("done_up_to") or 0) > 0:
                r_eps = set(range(1, int(r["done_up_to"]) + 1))
            l_eps = set(int(x) for x in (loc.get("done_eps") or []) if int(x) >= 1)
            if not l_eps and int(loc.get("done_up_to") or 0) > 0:
                l_eps = set(range(1, int(loc["done_up_to"]) + 1))
            union_eps = sorted(r_eps | l_eps)
            contig = _contiguous_up_to(union_eps)
            merged = {**r, **{fk: fv for fk, fv in loc.items() if fv not in (None, "")}}
            if union_eps:
                merged["done_eps"] = union_eps
                merged["done_up_to"] = contig
                # Recompute missing gaps within 1..max(union_eps)
                max_ep = max(union_eps)
                merged["missing_eps"] = [e for e in range(1, max_ep + 1) if e not in set(union_eps)]
            tot = int(merged.get("total_episodes") or 0)
            st = str(merged.get("series_status") or "").upper()
            merged["series_full"] = bool(
                st == "FINISHED" and tot > 0 and contig >= tot and not merged.get("missing_eps")
            )
            by_key[k] = merged
    return [by_key[k] for k in order]


def merge_pending_publish(remote: list[dict], local: list[dict]) -> list[dict]:
    """Merge pending queue records by id without cross-server overwrite."""
    by_id: dict[str, dict] = {}
    order: list[str] = []
    for src in (remote or []):
        if isinstance(src, dict) and src.get("id"):
            iid = str(src["id"])
            if iid not in by_id:
                order.append(iid)
            by_id[iid] = dict(src)
    for loc in (local or []):
        if isinstance(loc, dict) and loc.get("id"):
            iid = str(loc["id"])
            if iid not in by_id:
                order.insert(0, iid)
            by_id[iid] = {**by_id.get(iid, {}), **loc}
    return [by_id[k] for k in order]


def merge_warning_history(remote: list[dict], local: list[dict]) -> list[dict]:
    """Merge copyright warning history (non-blocking) by canonical series key."""
    by_key: dict[str, dict] = {}
    order: list[str] = []
    for item in (remote or []) + (local or []):
        if not isinstance(item, dict):
            continue
        nm = str(item.get("anime") or "").strip()
        if not nm:
            continue
        k = canonical_series_key(nm, anilist_id=item.get("anilist_id"))
        if k not in by_key:
            order.append(k)
            by_key[k] = dict(item)
        else:
            by_key[k] = {**by_key[k], **{fk: fv for fk, fv in item.items() if fv not in (None, "")}}
    return [by_key[k] for k in order]


def merge_studio_config(remote: dict, local: dict) -> dict:
    """Field-level merge for studio_config.json preserving newest last_auto_date."""
    out = dict(remote or {})
    for k, v in (local or {}).items():
        if k == "last_auto_date":
            r_d = str(out.get(k) or "")
            l_d = str(v or "")
            out[k] = max(r_d, l_d)
        elif v is not None:
            out[k] = v
    return out


def merge_state_snapshots(remote_dir: Path, local_snapshot: dict[str, Any]) -> None:
    """Apply ID-based merges of `local_snapshot` onto files currently in `remote_dir`."""
    mergers = {
        "done_history.json": (list, merge_done_history),
        "tracked_series.json": (list, merge_tracked_series),
        "pending_publish.json": (list, merge_pending_publish),
        "copyright_blacklist.json": (list, merge_warning_history),
        "studio_config.json": (dict, merge_studio_config),
    }
    for fname, (typ, fn) in mergers.items():
        if fname not in local_snapshot:
            continue
        p = remote_dir / fname
        rem = _load_json(p, typ())
        merged = fn(rem, local_snapshot[fname])
        p.write_text(json.dumps(merged, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def _git(args: list[str], cwd: Path, check: bool = True) -> subprocess.CompletedProcess:
    return subprocess.run(["git", *args], cwd=str(cwd), capture_output=True, text=True, check=check)


def push_state_safely(repo_dir: Path, commit_message: str, max_attempts: int = 5, files: tuple[str, ...] = STATE_FILES) -> bool:
    """Snapshot modified JSON state files, fetch+merge by ID onto origin/main, commit, and verify push!

    Raises RuntimeError if push fails after all attempts (NEVER returns success after sleep!).
    """
    repo_dir = Path(repo_dir).resolve()
    # Detect which state files actually changed locally
    diff_out = _git(["status", "--porcelain", "--", *files], repo_dir).stdout.strip()
    if not diff_out:
        print("[STATE_SYNC] Không có thay đổi trạng thái cần đẩy.", flush=True)
        return False

    local_snap: dict[str, Any] = {}
    for fname in files:
        p = repo_dir / fname
        if p.exists():
            default = {} if fname.endswith("config.json") else []
            local_snap[fname] = _load_json(p, default)

    _git(["config", "user.name", "Anime Auto Bot"], repo_dir)
    _git(["config", "user.email", "bot@users.noreply.github.com"], repo_dir)

    last_err = ""
    for attempt in range(1, max_attempts + 1):
        # Reset working tree cleanly to latest origin/main then re-apply ID-based merge!
        f_res = _git(["fetch", "origin", "main"], repo_dir, check=False)
        if f_res.returncode != 0:
            last_err = f"git fetch failed: {f_res.stderr.strip()}"
            time.sleep(min(10, 2 * attempt))
            continue

        _git(["reset", "--hard", "origin/main"], repo_dir, check=True)
        merge_state_snapshots(repo_dir, local_snap)
        _git(["add", "--", *[f for f in files if (repo_dir / f).exists()]], repo_dir, check=True)

        chk = _git(["diff", "--cached", "--quiet"], repo_dir, check=False)
        if chk.returncode == 0:
            print("[STATE_SYNC] Sau khi gộp theo ID đã trùng khớp với origin/main.", flush=True)
            return True

        c_res = _git(["commit", "-m", commit_message], repo_dir, check=False)
        if c_res.returncode != 0:
            last_err = f"git commit failed: {c_res.stderr.strip()}"
            time.sleep(min(10, 2 * attempt))
            continue

        p_res = _git(["push", "origin", "main"], repo_dir, check=False)
        if p_res.returncode == 0:
            print(f"[STATE_SYNC] Đã gộp theo ID & đẩy lên origin/main thành công (lần {attempt}).", flush=True)
            return True

        last_err = f"git push failed (attempt {attempt}): {(p_res.stderr or p_res.stdout).strip()}"
        print(f"[STATE_SYNC_RETRY] {last_err}", flush=True)
        time.sleep(min(12, 2 * attempt))

    raise RuntimeError(f"STATE_SYNC FAILED after {max_attempts} attempts: {last_err}")


def main() -> None:
    ap = argparse.ArgumentParser(description="ID-based concurrent JSON state sync & verified git push")
    sub = ap.add_subparsers(dest="cmd", required=True)
    p_push = sub.add_parser("push-state")
    p_push.add_argument("--repo", default=".")
    p_push.add_argument("--message", required=True)
    p_push.add_argument("--retries", type=int, default=5)
    args = ap.parse_args()
    if args.cmd == "push-state":
        push_state_safely(Path(args.repo), args.message, max_attempts=args.retries)


if __name__ == "__main__":
    main()
