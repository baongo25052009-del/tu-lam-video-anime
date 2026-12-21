#!/usr/bin/env python3
"""
Akame Studio — Autonomous Self-Healing & Preflight Doctor Agent (0 VND · 24/7).

Commands:
  python3 self_heal.py preflight [--require-youtube] [--publish-mode ...] [--anime ...] [--is-cron] [--github-output ...]
  python3 self_heal.py auto-heal [--auto-retry] [--dry-run] [--publish]
"""
from __future__ import annotations

import argparse
import base64
import json
import os
import shutil
import subprocess
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent
YT_UPLOADER = ROOT / "vendor" / "yt_uploader.py"
TZ_VN = timezone(timedelta(hours=7))

JSON_DEFAULTS: dict[str, Any] = {
    "done_history.json": [],
    "tracked_series.json": [],
    "copyright_blacklist.json": [],
    "pending_publish.json": [],
    "studio_config.json": {
        "auto_pick_mode": False,
        "auto_follow_new_eps": True,
        "auto_clean_full": True,
        "auto_upload": True,
        "test_copyright_first": True,
        "cadence_days": 2,
        "ep_count": 0,
        "golden_hour_slot": "auto",
    },
}

SERVER_SPECS = [
    {"id": "s1", "label": "Máy chủ 1 (ARM64)", "workflow": "cloud_agent_1.yml", "status_file": "s1_status.json"},
    {"id": "s2", "label": "Máy chủ 2 (x64)", "workflow": "auto_anime.yml", "status_file": "s2_status.json"},
]

RETRYABLE_CLASSES = {"llm_429", "timeout", "transient"}
MAX_RETRIES_12H = 2
MAX_CRON_FAILS_24H = 3


def _vn_now() -> datetime:
    return datetime.now(TZ_VN)


def _vn_str(dt: datetime | None = None) -> str:
    return (dt or _vn_now()).strftime("%H:%M %d/%m/%Y")


def classify_error(raw_err: str) -> dict[str, Any]:
    """Classify a raw error or status text into a structured diagnostic bucket."""
    s = str(raw_err or "")
    low = s.lower()
    low_clean = low.replace("private copyright pre-check", "")
    if not low.strip():
        return {"code": "none", "retryable": False, "summary": "Không có lỗi"}
    if any(k in low_clean for k in (
        "invalid_grant", "youtube_token_json", "not authorized", "client_secret.json",
        "token.json", "token has been expired or revoked", "refresh_token", "phiên kết nối youtube",
    )):
        return {
            "code": "youtube_auth",
            "retryable": False,
            "summary": "Lỗi xác thực YouTube (token/secret)",
        }
    if any(k in low_clean for k in ("uploadlimitexceeded", "quotaexceeded", "exceeded the number of videos", "giới hạn đăng video")):
        return {
            "code": "youtube_quota",
            "retryable": False,
            "summary": "Kênh YouTube chạm giới hạn đăng trong ngày",
        }
    if any(k in low_clean for k in ("429", "resource_exhausted", "hết hạn mức", "rate limit", "quota")):
        return {
            "code": "llm_429",
            "retryable": True,
            "summary": "Hết hạn mức AI miễn phí tạm thời (429)",
        }
    if any(k in low_clean for k in (
        "copyrightblockederror", "dính bản quyền", "blocked_vn", "blocked_some",
        "content id", "bị chặn bản quyền", "bản quyền youtube",
    )):
        return {
            "code": "copyright",
            "retryable": False,
            "summary": "Video bị chặn bản quyền trên YouTube",
        }
    if any(k in low_clean for k in ("ghép lời với hình", "thiếu hình khớp", "scene_editor", "khung hình")):
        return {
            "code": "scene_match",
            "retryable": False,
            "summary": "Lỗi khớp cảnh với lời đọc",
        }
    if any(k in low_clean for k in ("không tải được", "không tìm thấy", "seeders", "aria2", "thiếu nguồn")):
        return {
            "code": "source_missing",
            "retryable": False,
            "summary": "Chưa tìm hoặc tải đủ nguồn phim",
        }
    if any(k in low_clean for k in (
        "timeout", "timed out", "connection reset", "connection aborted",
        "temporary failure", "502", "503", "504", "ngắt đột ngột", "canceled",
    )):
        return {
            "code": "timeout",
            "retryable": True,
            "summary": "Quá thời gian chờ hoặc lỗi mạng tạm thời",
        }
    return {
        "code": "transient" if "exit" in low_clean or "subprocess" in low_clean else "unknown",
        "retryable": False,
        "summary": "Sự cố xử lý chưa rõ — xem chi tiết kỹ thuật",
    }


def repair_json_files(repo_root: Path = ROOT) -> list[str]:
    """Validate and auto-repair core state JSON files so corrupt state never breaks a run."""
    repaired: list[str] = []
    for name, default_val in JSON_DEFAULTS.items():
        p = repo_root / name
        expected_type = type(default_val)
        needs_fix = False
        if not p.exists():
            needs_fix = True
        else:
            try:
                raw = p.read_text(encoding="utf-8").strip()
                if not raw:
                    needs_fix = True
                else:
                    parsed = json.loads(raw)
                    if not isinstance(parsed, expected_type):
                        needs_fix = True
            except Exception:
                needs_fix = True
        if needs_fix:
            p.write_text(json.dumps(default_val, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
            repaired.append(name)
    return repaired


def check_youtube_health(timeout_s: int = 25) -> dict[str, Any]:
    """Verify YouTube OAuth token refreshes and reaches the channel API."""
    if not YT_UPLOADER.is_file():
        return {"ok": False, "channel": "", "error": "Thiếu vendor/yt_uploader.py"}
    try:
        r = subprocess.run(
            [sys.executable, str(YT_UPLOADER), "status"],
            capture_output=True, text=True, timeout=timeout_s, check=False,
        )
        out = (r.stdout or "").strip()
        err = (r.stderr or "").strip()
        parsed = None
        if out:
            try:
                parsed = json.loads(out)
            except Exception:
                i0, i1 = out.find("{"), out.rfind("}")
                if i0 != -1 and i1 > i0:
                    try:
                        parsed = json.loads(out[i0 : i1 + 1])
                    except Exception:
                        parsed = None
        is_ok = isinstance(parsed, dict) and (
            str(parsed.get("status") or "").lower() == "connected" or bool(parsed.get("authorized"))
        )
        if r.returncode == 0 and is_ok:
            ch = parsed.get("channel") or {}
            return {
                "ok": True,
                "channel": str(ch.get("title") or "YouTube Channel"),
                "channel_id": str(ch.get("id") or ""),
                "long_uploads": str(ch.get("longUploadsStatus") or ""),
                "error": "",
            }
        detail = (err or out or f"exit {r.returncode}")[-240:]
        return {"ok": False, "channel": "", "error": detail}
    except Exception as exc:
        return {"ok": False, "channel": "", "error": str(exc)[:200]}


def check_llm_health() -> dict[str, Any]:
    """Check whether free LLM providers are configured."""
    try:
        from llm_router import FreeLLMRouter

        st = FreeLLMRouter().status()
        return {
            "ready": bool(st.get("ready")),
            "providers": [str(p.get("name")) for p in (st.get("providers") or []) if isinstance(p, dict)],
        }
    except Exception as exc:
        return {"ready": False, "providers": [], "error": str(exc)[:160]}


def clean_tmp_disk(keep_workdir: str = "", min_free_gb: float = 8.0) -> list[str]:
    """Free stale /tmp/akame_* folders when disk free space drops below min_free_gb."""
    actions: list[str] = []
    tmp_root = Path("/tmp")
    try:
        free_gb = shutil.disk_usage(tmp_root).free / (1024 ** 3)
        if free_gb >= min_free_gb:
            return actions
        keep_resolved = Path(keep_workdir).resolve() if keep_workdir else None
        for item in tmp_root.glob("akame_*"):
            if keep_resolved and item.resolve() == keep_resolved:
                continue
            try:
                if item.is_dir():
                    shutil.rmtree(item, ignore_errors=True)
                else:
                    item.unlink(missing_ok=True)
                actions.append(f"Đã dọn thư mục tạm {item.name} do ổ đĩa còn {free_gb:.1f} GB")
            except Exception:
                pass
    except Exception:
        pass
    return actions


class _GitHubClient:
    def __init__(self, repo: str, token: str, branch: str = "s2-status") -> None:
        self.repo = repo.strip()
        self.token = token.strip()
        self.branch = branch

    @property
    def enabled(self) -> bool:
        return bool(self.repo and self.token)

    def api(self, method: str, path: str, body: dict | None = None, timeout: int = 20) -> Any:
        data = json.dumps(body).encode("utf-8") if body is not None else None
        req = urllib.request.Request(
            f"https://api.github.com/repos/{self.repo}{path}",
            data=data,
            method=method,
            headers={
                "Authorization": f"Bearer {self.token}",
                "Accept": "application/vnd.github+json",
                "User-Agent": "AkameSelfHeal/1.0",
                **({"Content-Type": "application/json"} if data is not None else {}),
            },
        )
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw = resp.read()
            return json.loads(raw) if raw else {}

    def ensure_branch(self) -> bool:
        try:
            self.api("GET", f"/git/ref/heads/{self.branch}")
            return True
        except Exception:
            try:
                main_ref = self.api("GET", "/git/ref/heads/main")
                self.api("POST", "/git/refs", {"ref": f"refs/heads/{self.branch}", "sha": main_ref["object"]["sha"]})
                return True
            except Exception:
                return False

    def read_json(self, rel_path: str) -> tuple[dict[str, Any] | None, str | None]:
        clean = rel_path.strip().lstrip("/")
        try:
            obj = self.api("GET", f"/contents/{clean}?ref={self.branch}")
            sha = obj.get("sha")
            raw = base64.b64decode(obj.get("content", "")).decode("utf-8")
            parsed = json.loads(raw)
            return (parsed if isinstance(parsed, dict) else None), sha
        except Exception:
            return None, None

    def write_json(self, rel_path: str, payload: dict[str, Any], message: str, sha: str | None = None) -> bool:
        clean = rel_path.strip().lstrip("/")
        if not self.ensure_branch():
            return False
        cur_sha = sha
        for _ in range(3):
            try:
                if cur_sha is None:
                    try:
                        cur = self.api("GET", f"/contents/{clean}?ref={self.branch}")
                        cur_sha = cur.get("sha")
                    except Exception:
                        cur_sha = None
                body: dict[str, Any] = {
                    "message": message,
                    "content": base64.b64encode(json.dumps(payload, indent=2, ensure_ascii=False).encode("utf-8")).decode("ascii"),
                    "branch": self.branch,
                }
                if cur_sha:
                    body["sha"] = cur_sha
                self.api("PUT", f"/contents/{clean}", body)
                return True
            except Exception:
                cur_sha = None
        return False

    def list_runs(self, workflow_file: str, per_page: int = 8) -> list[dict[str, Any]]:
        try:
            res = self.api("GET", f"/actions/workflows/{workflow_file}/runs?per_page={per_page}")
            return list(res.get("workflow_runs") or [])
        except Exception:
            return []

    def dispatch_workflow(self, workflow_file: str, inputs: dict[str, str], ref: str = "main") -> bool:
        try:
            self.api("POST", f"/actions/workflows/{workflow_file}/dispatches", {"ref": ref, "inputs": inputs})
            return True
        except Exception:
            return False


def _parse_iso(ts: str) -> float:
    if not ts:
        return 0.0
    try:
        return datetime.fromisoformat(ts.replace("Z", "+00:00")).timestamp()
    except Exception:
        return 0.0


def should_skip_cron_anime(heal_state: dict[str, Any] | None, anime: str, now_ts: float | None = None) -> tuple[bool, str]:
    """Circuit-breaker: stop infinite 6h cron loops if the same anime failed >=3 times in 24h."""
    key = (anime or "").strip().lower()
    if not key or not isinstance(heal_state, dict):
        return False, ""
    now = now_ts if now_ts is not None else time.time()
    fail_map = heal_state.get("failure_events") or {}
    stamps = [float(t) for t in (fail_map.get(key) or []) if now - float(t) <= 86400]
    if len(stamps) >= MAX_CRON_FAILS_24H:
        return True, f"Tạm dừng tự chạy lại '{anime}' vì đã lỗi {len(stamps)} lần trong 24 giờ qua (chống lặp vô hạn)."
    return False, ""


def can_auto_retry(
    ledger: list[dict[str, Any]],
    server_id: str,
    anime: str,
    now_ts: float | None = None,
) -> tuple[bool, int]:
    """Strictly cap auto-retries to MAX_RETRIES_12H per (server, anime) in any 12-hour window."""
    now = now_ts if now_ts is not None else time.time()
    akey = (anime or "").strip().lower()
    recent = [
        item for item in (ledger or [])
        if str(item.get("server") or "") == server_id
        and str(item.get("anime") or "").strip().lower() == akey
        and (now - float(item.get("ts") or 0.0)) <= 12 * 3600
    ]
    return len(recent) < MAX_RETRIES_12H, len(recent)


def cmd_preflight(args: argparse.Namespace) -> None:
    """Fast pre-flight health check & auto-repair before Cloud Server 1 or 2 renders."""
    repaired = repair_json_files(ROOT)
    disk_actions = clean_tmp_disk(keep_workdir=args.workdir or "")
    bins = {b: bool(shutil.which(b)) for b in ("ffmpeg", "ffprobe", "aria2c")}
    missing_bins = [k for k, v in bins.items() if not v]

    req_pub = str(args.publish_mode or "golden_hour").strip().lower()
    eff_pub = req_pub
    yt_health: dict[str, Any] = {"ok": True, "channel": "", "error": "", "checked": False}
    warnings: list[str] = []

    if args.require_youtube or req_pub != "preview":
        yt_health = check_youtube_health(timeout_s=25)
        yt_health["checked"] = True
        if not yt_health["ok"]:
            eff_pub = "preview"
            warnings.append(
                f"YouTube OAuth đang lỗi ({yt_health['error'][:120]}) — tự chuyển sang chế độ xem trước (preview) "
                "để vẫn giữ video 2K an toàn, không mất công dựng!"
            )

    skip_cron = False
    skip_reason = ""
    if args.is_cron and args.anime:
        heal_state: dict[str, Any] | None = None
        gh = _GitHubClient(os.environ.get("GITHUB_REPOSITORY", ""), os.environ.get("GITHUB_TOKEN", ""))
        if gh.enabled:
            heal_state, _ = gh.read_json("heal_status.json")
        skip_cron, skip_reason = should_skip_cron_anime(heal_state, args.anime)
        if skip_cron:
            warnings.append(skip_reason)

    summary = {
        "ok": len(missing_bins) == 0,
        "repaired_json": repaired,
        "disk_actions": disk_actions,
        "missing_bins": missing_bins,
        "youtube": yt_health,
        "requested_publish_mode": req_pub,
        "effective_publish_mode": eff_pub,
        "skip_cron": skip_cron,
        "skip_reason": skip_reason,
        "warnings": warnings,
    }
    print("[PREFLIGHT]", json.dumps(summary, ensure_ascii=False), flush=True)

    gh_out = args.github_output or os.environ.get("GITHUB_OUTPUT", "")
    if gh_out:
        with open(gh_out, "a", encoding="utf-8") as fh:
            fh.write(f"youtube_ok={'true' if yt_health['ok'] else 'false'}\n")
            fh.write(f"effective_publish_mode={eff_pub}\n")
            fh.write(f"skip_cron={'true' if skip_cron else 'false'}\n")
            fh.write(f"skip_reason={skip_reason.replace(chr(10), ' ')}\n")

    if missing_bins and not args.soft:
        raise SystemExit(f"Thiếu công cụ bắt buộc: {', '.join(missing_bins)}")


def cmd_auto_heal(args: argparse.Namespace) -> None:
    """Autonomous 24/7 Doctor Agent: inspects YouTube, AI keys, Server 1 & 2, unlocks ghost jobs, and safely auto-retries transient failures."""
    now_ts = time.time()
    actions_taken: list[str] = []
    repaired_files = repair_json_files(ROOT)
    if repaired_files:
        actions_taken.append(f"Đã tự khôi phục tệp dữ liệu lỗi: {', '.join(repaired_files)}")

    yt_health = check_youtube_health(timeout_s=25)
    llm_health = check_llm_health()

    gh = _GitHubClient(
        os.environ.get("GITHUB_REPOSITORY", ""),
        os.environ.get("GITHUB_TOKEN", ""),
    )
    prev_heal: dict[str, Any] = {}
    prev_heal_sha: str | None = None
    if gh.enabled:
        loaded, prev_heal_sha = gh.read_json("heal_status.json")
        if isinstance(loaded, dict):
            prev_heal = loaded

    retry_ledger = [
        it for it in (prev_heal.get("retry_ledger") or [])
        if isinstance(it, dict) and (now_ts - float(it.get("ts") or 0.0)) <= 48 * 3600
    ]
    failure_events: dict[str, list[float]] = {}
    for k, vals in (prev_heal.get("failure_events") or {}).items():
        fresh = [float(t) for t in (vals or []) if (now_ts - float(t)) <= 86400]
        if fresh:
            failure_events[str(k).lower()] = fresh

    seen_run_ids = set(str(x) for x in (prev_heal.get("seen_failed_run_ids") or [])[-80:])
    servers_report: dict[str, Any] = {}

    for spec in SERVER_SPECS:
        sid = spec["id"]
        wf = spec["workflow"]
        st_file = spec["status_file"]
        srv_state: dict[str, Any] = {
            "label": spec["label"],
            "workflow": wf,
            "status": "unknown",
            "active_runs": 0,
            "last_conclusion": "",
            "last_run_id": "",
            "error_class": "none",
            "error_summary": "",
            "ghost_unlocked": False,
            "auto_retried": False,
        }
        if gh.enabled:
            runs = gh.list_runs(wf, per_page=6)
            active = [r for r in runs if str(r.get("status") or "") in ("in_progress", "queued", "waiting", "pending")]
            srv_state["active_runs"] = len(active)
            latest = runs[0] if runs else None
            if latest:
                srv_state["last_run_id"] = str(latest.get("id") or "")
                srv_state["last_conclusion"] = str(latest.get("conclusion") or latest.get("status") or "")
                srv_state["last_run_url"] = str(latest.get("html_url") or "")

            st_data, st_sha = gh.read_json(st_file)
            if isinstance(st_data, dict):
                cur_status = str(st_data.get("status") or "idle").lower()
                srv_state["status"] = cur_status
                srv_state["anime"] = str(st_data.get("anime") or "")
                srv_state["percent"] = int(st_data.get("percent") or 0)
                srv_state["completed_eps"] = int(st_data.get("completed_eps") or 0)
                raw_err = str(st_data.get("error_detail") or st_data.get("error_summary") or st_data.get("error") or "")
                diag = classify_error(raw_err)
                srv_state["error_class"] = diag["code"]
                srv_state["error_summary"] = diag["summary"]

                # 1. Ghost-state unlock: status says "running" but ZERO active GitHub Actions runs!
                if cur_status == "running" and len(active) == 0:
                    st_data["status"] = "error"
                    st_data["resumable"] = bool(st_data.get("completed_eps") or int(st_data.get("percent") or 0) >= 20)
                    msg = "Phiên chạy trước đã ngắt đột ngột trên máy chủ đám mây — Agent Tự Sửa Lỗi đã tự mở khóa trạng thái."
                    st_data["message"] = msg
                    st_data["error"] = msg
                    st_data["error_summary"] = msg
                    st_data["updated_at"] = _vn_str()
                    if not args.dry_run:
                        gh.write_json(st_file, st_data, f"Self-Heal: mở khóa trạng thái treo {sid}", sha=st_sha)
                    srv_state["status"] = "error"
                    srv_state["ghost_unlocked"] = True
                    srv_state["error_class"] = "timeout"
                    srv_state["error_summary"] = "Phiên chạy trước bị ngắt đột ngột (đã mở khóa)"
                    actions_taken.append(f"Đã tự mở khóa trạng thái treo trên {spec['label']} ({st_data.get('anime') or 'không rõ phim'})")

                # 2. Record failed run into 24h circuit-breaker map
                latest_id = srv_state["last_run_id"]
                if latest and srv_state["last_conclusion"] == "failure" and latest_id and latest_id not in seen_run_ids:
                    seen_run_ids.add(latest_id)
                    akey = str(st_data.get("anime") or "").strip().lower()
                    if akey:
                        failure_events.setdefault(akey, []).append(_parse_iso(str(latest.get("updated_at") or "")) or now_ts)

                # 3. Safe auto-retry for recent transient failures (capped 2x / 12h, resume=true)
                if args.auto_retry and len(active) == 0 and latest and srv_state["last_conclusion"] in ("failure", "timed_out"):
                    upd_ts = _parse_iso(str(latest.get("updated_at") or ""))
                    age_min = (now_ts - upd_ts) / 60.0 if upd_ts > 0 else 9999.0
                    err_code = srv_state["error_class"]
                    retryable_now = (err_code in RETRYABLE_CLASSES) or (err_code == "youtube_auth" and yt_health["ok"])
                    anime_nm = str(st_data.get("anime") or "").strip()
                    if age_min <= 90.0 and retryable_now and anime_nm:
                        allowed, used = can_auto_retry(retry_ledger, sid, anime_nm, now_ts=now_ts)
                        if allowed:
                            ep_s = str(int(st_data.get("selected_start") or 1))
                            ep_e = str(int(st_data.get("selected_end") or 0))
                            pub_m = str(st_data.get("publish_mode") or "golden_hour")
                            if pub_m not in ("preview", "golden_hour", "public", "private"):
                                pub_m = "golden_hour"
                            if not yt_health["ok"]:
                                pub_m = "preview"
                            inputs = {
                                "mode": "manual",
                                "anime": anime_nm,
                                "ep_start": ep_s,
                                "ep_end": ep_e,
                                "publish_mode": pub_m,
                                "auto_upload": "false" if pub_m == "preview" else "true",
                                "resume": "true",
                            }
                            dispatched = True if args.dry_run else gh.dispatch_workflow(wf, inputs)
                            if dispatched:
                                srv_state["auto_retried"] = True
                                retry_ledger.append({
                                    "server": sid,
                                    "anime": anime_nm,
                                    "ts": round(now_ts, 1),
                                    "reason": err_code,
                                    "at": _vn_str(),
                                })
                                actions_taken.append(
                                    f"Đã tự kích hoạt chạy tiếp '{anime_nm}' (tập {ep_s}–{ep_e or 'hết'}) trên {spec['label']} "
                                    f"sau lỗi {err_code} (lần {used + 1}/{MAX_RETRIES_12H})."
                                )
        servers_report[sid] = srv_state

    if not yt_health["ok"]:
        health = "action_needed"
        headline = "Cần kiểm tra kết nối YouTube — các bản dựng mới sẽ tạm chuyển sang chế độ xem trước an toàn."
    elif not llm_health["ready"]:
        health = "action_needed"
        headline = "Chưa có khóa AI miễn phí hoạt động — kiểm tra GEMINI_API_KEY."
    elif any(s.get("status") == "error" and not s.get("auto_retried") for s in servers_report.values()):
        health = "degraded"
        headline = "YouTube & AI đang sẵn sàng · Có lượt dựng trước bị lỗi (đã phân loại và sẵn sàng chạy tiếp)."
    else:
        health = "healthy"
        headline = f"Hệ thống khỏe mạnh 100% · YouTube ({yt_health.get('channel') or 'OK'}) & AI sẵn sàng 24/7."

    if not actions_taken:
        actions_taken.append("Đã quét toàn bộ YouTube, AI, JSON trạng thái và 2 máy chủ — không phát hiện lỗi treo.")

    payload: dict[str, Any] = {
        "health": health,
        "headline": headline,
        "checked_at": _vn_str(),
        "checked_ts": round(now_ts, 1),
        "youtube_ok": bool(yt_health["ok"]),
        "youtube_channel": str(yt_health.get("channel") or ""),
        "youtube_error": str(yt_health.get("error") or ""),
        "llm_ready": bool(llm_health["ready"]),
        "llm_providers": list(llm_health.get("providers") or []),
        "servers": servers_report,
        "actions_taken": actions_taken[:10],
        "failure_events": failure_events,
        "failure_counts_24h": {k: len(v) for k, v in failure_events.items()},
        "retry_ledger": retry_ledger[-30:],
        "seen_failed_run_ids": sorted(seen_run_ids)[-80:],
    }

    if args.publish and gh.enabled and not args.dry_run:
        gh.write_json(
            "heal_status.json",
            payload,
            f"Self-Heal: {health} ({_vn_str()})",
            sha=prev_heal_sha,
        )

    print(json.dumps(payload, indent=2, ensure_ascii=False))


def main() -> None:
    ap = argparse.ArgumentParser(description="Akame Studio Self-Healing & Preflight Doctor Agent")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_pre = sub.add_parser("preflight", help="Fast preflight check & auto-repair before rendering")
    p_pre.add_argument("--require-youtube", action="store_true")
    p_pre.add_argument("--publish-mode", default="golden_hour")
    p_pre.add_argument("--anime", default="")
    p_pre.add_argument("--workdir", default="")
    p_pre.add_argument("--is-cron", action="store_true")
    p_pre.add_argument("--soft", action="store_true")
    p_pre.add_argument("--github-output", default="")
    p_pre.set_defaults(func=cmd_preflight)

    p_heal = sub.add_parser("auto-heal", help="Inspect cloud servers, unlock ghost runs, verify YouTube/AI & auto-retry transient errors")
    p_heal.add_argument("--auto-retry", action="store_true")
    p_heal.add_argument("--dry-run", action="store_true")
    p_heal.add_argument("--publish", action="store_true")
    p_heal.set_defaults(func=cmd_auto_heal)

    args = ap.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
