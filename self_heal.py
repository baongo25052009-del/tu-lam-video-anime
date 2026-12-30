#!/usr/bin/env python3
"""
Akame Studio — Autonomous Self-Healing, Preflight & 4-Role Doctor Agent (0 VND · 24/7).

Commands:
  python3 self_heal.py preflight [--require-youtube] [--publish-mode ...] [--anime ...] [--is-cron] [--github-output ...]
  python3 self_heal.py auto-heal [--auto-retry] [--dry-run] [--publish]
"""
from __future__ import annotations

import argparse
import base64
import json
import os
import re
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

from job_coordinator import GitHubCASStore, SharedQueueCoordinator, canonical_series_key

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
        "auto_clean_full": False,
        "auto_upload": True,
        "test_copyright_first": True,
        "cadence_days": 2,
        "ep_count": 0,
        "publish_mode": "private",
    },
}

SERVER_SPECS = [
    {"id": "s1", "label": "Máy chủ 1 (ARM64)", "workflow": "cloud_agent_1.yml", "status_file": "s1_status.json"},
    {"id": "s2", "label": "Máy chủ 2 (x64)", "workflow": "auto_anime.yml", "status_file": "s2_status.json"},
]

RETRYABLE_CLASSES = {
    "llm_429", "llm_503", "timeout", "transient", "lease_expired", "lease_conflict",
    "frame_extract", "storyboard_short", "download_stall", "disk_space", "process_killed",
    "infra_setup", "network_transient", "tts_transient",
}
QA_SELF_REPAIR_CLASSES = {"visual_qa", "scene_match", "audio_qa"}
INFRA_FAST_CLASSES = {
    "infra_setup", "network_transient", "tts_transient", "timeout",
    "download_stall", "disk_space", "process_killed", "lease_expired", "lease_conflict",
}
MAX_RETRIES_12H = 2
MAX_INFRA_RETRIES_12H = 4
MAX_QA_SELF_REPAIR_12H = 1
MAX_STORYBOARD_RETRIES_12H = 2
MAX_PAUSED_RESUMES_12H = 16
MAX_STALLED_RESUMES_12H = 4
MAX_REPAIR_ROUNDS_24H = 6
MAX_PAUSED_ROUNDS_24H = 30
MIN_RETRY_BACKOFF_SEC = 5 * 60
MIN_INFRA_BACKOFF_SEC = 2 * 60
MIN_PAUSED_BACKOFF_SEC = 3 * 60
GHOST_GRACE_SEC = 300
MAX_CRON_FAILS_24H = 3
STALL_WARN_MIN = 40.0
STALL_CRITICAL_MIN = 70.0
STALL_DL_WARN_MIN = 50.0
STALL_DL_CRITICAL_MIN = 90.0
CACHE_LIMIT_MB = 10240.0

_SECRET_PATTERNS = [
    re.compile(r"gh[pousr]_[A-Za-z0-9_]{12,}"),
    re.compile(r"AIza[0-9A-Za-z_\-]{20,}"),
    re.compile(r"AQ\.[0-9A-Za-z_\-]{20,}"),
    re.compile(r"hf_[A-Za-z0-9]{12,}"),
    re.compile(r"ya29\.[0-9A-Za-z_\-]{20,}"),
    re.compile(r"(?i)(bearer\s+)[A-Za-z0-9._\-]{10,}"),
    re.compile(r"(?i)(refresh_token|client_secret|access_token|api_key|token)([\"'\s:=]+)[^\s\"',}&]{6,}"),
    re.compile(r"https?://[^\s\"']*(?:token=|key=|sig=|pass=|auth=|secret=|gofile\.io/d/|mega\.nz/|pixeldrain\.com/|drive\.google\.com/)[^\s\"']*"),
    re.compile(r"magnet:\?[^\s\"']+"),
]


def redact_public(text: str) -> str:
    """Scrub tokens, keys, and private download URLs before publishing to public logs/status."""
    s = str(text or "")
    for pat in _SECRET_PATTERNS:
        s = pat.sub("[REDACTED]", s)
    return s


def normalize_private_publish_mode(raw: str | None) -> str:
    """Allowed publish modes: 'golden_hour' (private test -> VN golden hour schedule), 'private' (test only), or 'preview' (MP4 only). Never blind 'public'."""
    m = str(raw or "private").strip().lower()
    if m == "preview":
        return "preview"
    if m == "golden_hour":
        return "golden_hour"
    return "private"


def _vn_now() -> datetime:
    return datetime.now(TZ_VN)


def _vn_str(dt: datetime | None = None) -> str:
    return (dt or _vn_now()).strftime("%H:%M %d/%m/%Y")


def _parse_vn_str(ts_str: str) -> float:
    s = str(ts_str or "").strip()
    if not s:
        return 0.0
    try:
        dt = datetime.strptime(s, "%H:%M %d/%m/%Y").replace(tzinfo=TZ_VN)
        return dt.timestamp()
    except Exception:
        return _parse_iso(s)


_NUM_429_RE = re.compile(
    r"(?:http|status|code|error|lỗi|rpm|rpd)[_\s:=-]*429\b|"
    r"\b429\b(?!\s*(?:<|<=|>|>=|từ\b|words?\b|đoạn\b|beats?\b|cụm\b|giây\b|s\b|khung\b|frames?\b|px\b|mb\b|gb\b|kb\b))"
)
_NUM_503_RE = re.compile(
    r"(?:http|status|code|error|lỗi)[_\s:=-]*503\b|"
    r"\b503\b(?!\s*(?:<|<=|>|>=|từ\b|words?\b|đoạn\b|beats?\b|cụm\b|giây\b|s\b|khung\b|frames?\b|px\b|mb\b|gb\b|kb\b))"
)
_SB_REASON_LABELS = {
    "bad_shape": "sai định dạng/ID",
    "duplicate_beats": "còn đoạn trùng lời",
    "empty_beats": "còn đoạn rỗng",
    "too_long": "lời kể quá dài (>1750 từ)",
    "too_few_beats": "quá ít đoạn",
    "voice_flags": "còn đoạn sai giọng kể",
    "too_short": "lời kể còn ngắn (<1000 từ)",
    "storyboard_invalid": "chưa đạt chuẩn kịch bản",
}


def classify_error(raw_err: str, *, status_data: dict[str, Any] | None = None) -> dict[str, Any]:
    """Classify a structured status payload or raw error text into a diagnostic bucket.

    CRITICAL:
    - Structured fields (`error_class`, `llm_state`, `sb_reason_code`) take priority over free text.
    - Authentication (401) and permission (403) failures precede 429/503.
    - Step 3 storyboard draft errors precede bare numeric 429/503 checks so '(429 < 1000 từ)' never becomes llm_429.
    - Step 5 scene matching errors ('chưa xác nhận hình cho cụm') map to scene_match, never storyboard_short.
    """
    st = status_data if isinstance(status_data, dict) else {}
    err_cls_st = str(st.get("error_class") or "").strip().lower()
    llm_st_st = str(st.get("llm_state") or st.get("pause_reason") or "").strip().lower()
    sb_rc_st = str(st.get("sb_reason_code") or "").strip().lower()
    st_step = int(st.get("step") or 0) if str(st.get("step") or "").isdigit() else 0

    if err_cls_st in ("storyboard_draft", "storyboard_invalid", "storyboard_short") or llm_st_st == "storyboard_invalid" or sb_rc_st in _SB_REASON_LABELS:
        lbl = _SB_REASON_LABELS.get(sb_rc_st, "chưa đạt chuẩn kịch bản")
        return {
            "code": "storyboard_short",
            "retryable": True,
            "reason_code": sb_rc_st or "storyboard_invalid",
            "summary": f"Kịch bản bước 3 chưa đạt chuẩn ({lbl}) — tối đa 2 lần thử từ nháp, không phải lỗi 429",
        }
    if err_cls_st == "scene_match":
        return {"code": "scene_match", "retryable": False, "summary": "Lỗi khớp cảnh với lời đọc bước 5 (Editorial/Visual QA)"}
    if err_cls_st == "frame_extract":
        return {"code": "frame_extract", "retryable": True, "summary": "Lỗi FFmpeg tách khung hình (cuối tập hoặc codec) — tự thử lại có giới hạn từ mốc lưu"}
    if err_cls_st in ("auth_error", "llm_auth") or llm_st_st == "auth_error":
        return {"code": "llm_auth", "retryable": False, "summary": "Lỗi xác thực khóa AI (HTTP 401) — cần kiểm tra/cập nhật khóa API, không chờ đến chiều"}
    if err_cls_st in ("permission_error", "llm_permission") or llm_st_st == "permission_error":
        return {"code": "llm_permission", "retryable": False, "summary": "Khóa AI không có quyền truy cập (HTTP 403) — kiểm tra quyền API/dự án"}
    if err_cls_st in ("model_not_found", "llm_404") or llm_st_st == "model_not_found":
        return {"code": "llm_404", "retryable": False, "summary": "Mô hình AI không tồn tại (HTTP 404)"}
    if err_cls_st == "upload_uncertain":
        return {"code": "upload_uncertain", "retryable": False, "summary": "Mất phản hồi lúc đăng YouTube — dừng để đối soát tránh đăng trùng, đã giữ MP4 cứu hộ"}
    if err_cls_st == "visual_qa" or llm_st_st == "vision_rejected":
        return {"code": "visual_qa", "retryable": False, "summary": "Lỗi QA hình ảnh sau dựng (khung hình đen/giải mã/lệch hình) — mở Chi tiết lỗi"}
    if err_cls_st == "audio_qa":
        return {"code": "audio_qa", "retryable": False, "summary": "Lỗi kiểm tra âm thanh/giọng đọc (Audio QA)"}
    if err_cls_st == "disk_space":
        return {"code": "disk_space", "retryable": True, "summary": "Đầy ổ đĩa tạm — Agent tự dọn /tmp và tiếp tục từ mốc lưu"}
    if err_cls_st == "download_stall":
        return {"code": "download_stall", "retryable": True, "summary": "Tải nguồn phim bị nghẽn tạm thời — tự thử lại"}
    if err_cls_st == "source_missing":
        return {"code": "source_missing", "retryable": False, "summary": "Chưa tìm hoặc tải đủ nguồn phim"}
    if err_cls_st == "process_killed":
        return {"code": "process_killed", "retryable": True, "summary": "Tiến trình bị ngắt do RAM — tự tiếp tục từ mốc lưu"}
    if err_cls_st == "lease_conflict":
        return {"code": "lease_conflict", "retryable": True, "summary": "Khóa hàng chờ của phiên cũ chưa kịp giải phóng — tự nối tiếp sau khi dọn khóa cũ"}
    if err_cls_st == "lease_expired":
        return {"code": "lease_expired", "retryable": True, "summary": "Phiên giữ chỗ hết hạn khi dựng tập dài — tự nối tiếp nếu không trùng máy khác"}

    s = redact_public(str(raw_err or ""))
    low = s.lower()
    low_clean = re.sub(r"không\s+phải\s+lỗi\s+429(?:\s*/\s*mạng(?:\s*/\s*ffmpeg)?)?", "", low.replace("private copyright pre-check", ""))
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
    if any(k in low_clean for k in ("uploaduncertainerror", "không dám đăng lần hai", "chưa xác minh được video đã lên")):
        return {
            "code": "upload_uncertain",
            "retryable": False,
            "summary": "Mất phản hồi lúc đăng YouTube — dừng để đối soát tránh đăng trùng, đã giữ MP4 cứu hộ",
        }
    if any(k in low_clean for k in ("auth_401", "auth_error", "http 401", "401 unauthorized", "api_key_invalid", "unauthenticated", "xác thực khóa ai")):
        return {
            "code": "llm_auth",
            "retryable": False,
            "summary": "Lỗi xác thực khóa AI (HTTP 401) — cần kiểm tra/cập nhật khóa API, không chờ đến chiều",
        }
    if any(k in low_clean for k in ("permission_403", "permission_error", "http 403", "403 forbidden", "permission_denied", "không có quyền truy cập")):
        return {
            "code": "llm_permission",
            "retryable": False,
            "summary": "Khóa AI không có quyền truy cập (HTTP 403) — kiểm tra quyền API/dự án",
        }
    if any(k in low_clean for k in ("model_404", "model_not_found", "http 404", "404 not found", "mô hình ai không tồn tại")):
        return {
            "code": "llm_404",
            "retryable": False,
            "summary": "Mô hình AI không tồn tại (HTTP 404)",
        }
    if any(k in low_clean for k in ("format_error", "jsondecodeerror", "expecting value", "sai định dạng json", "không hợp lệ json")):
        return {
            "code": "llm_format",
            "retryable": False,
            "summary": "Phản hồi JSON/ảnh từ AI sai định dạng",
        }
    # Step 5 scene matching MUST be separated from Step 3 storyboard draft errors!
    if any(k in low_clean for k in (
        "chưa xác nhận hình cho cụm", "ghép lời với hình", "thiếu hình khớp",
        "scene_editor", "góc quay cùng sự kiện",
        "dùng lại khung hình nguồn", "có điểm hành động ngoài cảnh", "có số khung hình không hợp lệ",
    )):
        return {
            "code": "scene_match",
            "retryable": False,
            "summary": "Lỗi khớp cảnh với lời đọc bước 5 (Editorial/Visual QA)",
        }
    # Step 3 storyboard validation errors MUST run BEFORE bare 429/503 numeric checks!
    if any(k in low_clean for k in (
        "lời kể còn ngắn", "lời kể quá dài", "storyboard_invalid", "storyboarddrafterror",
        "trùng lời", "kịch bản lời kể chưa đạt", "kịch bản lời kể sai định dạng",
        "sai định dạng/id", "kịch bản còn đoạn rỗng", "đoạn rỗng sau tách cảnh",
        "đoạn sai giọng kể", "quá ít đoạn", "cần sửa kịch bản",
        "lời kể cần viết lại", "chưa xác minh được phản hồi ai",
    )) or (st_step == 3 and "đoạn trùng" in low_clean):
        return {
            "code": "storyboard_short",
            "retryable": True,
            "summary": "Kịch bản bước 3 chưa đạt chuẩn (thiếu từ/trùng đoạn/sai định dạng/giọng kể) — tối đa 2 lần thử từ nháp, không phải lỗi 429",
        }
    if _NUM_429_RE.search(low_clean) or any(k in low_clean for k in ("resource_exhausted", "hết hạn mức", "rate limit", "quota")):
        is_rpd = any(k in low_clean for k in ("quota_rpd_429", "rpd", "theo ngày", "per day", "daily"))
        return {
            "code": "llm_429",
            "retryable": True,
            "summary": "Hết hạn mức AI theo ngày (429 RPD)" if is_rpd else "Hết hạn mức AI tạm thời (429)",
        }
    if _NUM_503_RE.search(low_clean) or any(k in low_clean for k in ("service unavailable", "overloaded", "quá tải", "unavailable", "high demand")):
        return {
            "code": "llm_503",
            "retryable": True,
            "summary": "Dịch vụ AI đang quá tải tạm thời (503)",
        }
    if any(k in low_clean for k in ("no space left on device", "enospc", "ổ đĩa đầy")):
        return {
            "code": "disk_space",
            "retryable": True,
            "summary": "Đầy ổ đĩa tạm — Agent tự dọn /tmp và tiếp tục từ mốc lưu",
        }
    if (
        any(k in low_clean for k in (
            "_frames/", "sheets/_frames", "trích xuất được khung hình",
            "frameextracterror", "lỗi tách khung hình", "no such file or directory",
        ))
        or ("ffmpeg" in low_clean and any(k in low_clean for k in ("frame_", "scene_evidence", "frames:v", "_frames/")))
    ):
        return {
            "code": "frame_extract",
            "retryable": True,
            "summary": "Lỗi FFmpeg tách khung hình (cuối tập hoặc codec) — tự thử lại có giới hạn từ mốc lưu",
        }
    if any(k in low_clean for k in (
        "chưa đạt kiểm tra chất lượng", "không đạt kiểm tra hình ảnh", "khung hình đen",
        "màn hình tối đen", "màn hình đen", "đen kịt", "vision_rejected", "vision_qa", "visual qa",
        "lệch hình câu", "giải mã toàn tệp", "độ phân giải", "luồng phụ đề", "visual_state", "khung hình",
    )):
        return {
            "code": "visual_qa",
            "retryable": False,
            "summary": "Lỗi QA hình ảnh sau dựng (khung hình đen/giải mã/lệch hình) — mở Chi tiết lỗi",
        }
    if any(k in low_clean for k in ("qa âm thanh", "im lặng kéo dài", "cắt câu cuối", "asr", "lệch tiếng", "audio_qa")):
        return {
            "code": "audio_qa",
            "retryable": False,
            "summary": "Lỗi kiểm tra âm thanh/giọng đọc (Audio QA)",
        }
    if any(k in low_clean for k in (
        "copyrightblockederror", "dính bản quyền", "blocked_vn", "blocked_some",
        "content id", "bị chặn bản quyền", "bản quyền youtube", "giới hạn lãnh thổ",
        "upload_rejected", "rejectionreason", "youtube rejected",
    )) or ("rejected" in low_clean and not any(k in low_clean for k in ("vision", "visual", "scene", "storyboard", "beat"))):
        return {
            "code": "youtube_restriction",
            "retryable": False,
            "summary": "YouTube báo từ chối hoặc giới hạn lãnh thổ — kiểm tra trong Studio",
        }
    if any(k in low_clean for k in ("aria2c lỗi", "bt-stop-timeout", "download timeout", "tải nguồn bị ngắt")):
        return {
            "code": "download_stall",
            "retryable": True,
            "summary": "Tải nguồn phim bị nghẽn tạm thời — tự thử lại",
        }
    if any(k in low_clean for k in ("không tải được", "không tìm thấy", "seeders", "aria2", "thiếu nguồn")):
        return {
            "code": "source_missing",
            "retryable": False,
            "summary": "Chưa tìm hoặc tải đủ nguồn phim",
        }
    if any(k in low_clean for k in ("sigkill", "exit code 137", "out of memory", "oom")):
        return {
            "code": "process_killed",
            "retryable": True,
            "summary": "Tiến trình bị ngắt do RAM — tự tiếp tục từ mốc lưu",
        }
    if ("lease" in low_clean and any(k in low_clean for k in ("đã hết hạn", "hết hạn", "expired"))) or "leaselosterror" in low_clean:
        return {
            "code": "lease_expired",
            "retryable": True,
            "summary": "Phiên giữ chỗ hết hạn khi dựng tập dài — tự nối tiếp nếu không trùng máy khác",
        }
    if "trùng hàng chờ" in low_clean or re.search(r"đang được\s+s[12]\s+xử lý\s*\(run\s+\d+", low_clean):
        return {
            "code": "lease_conflict",
            "retryable": True,
            "summary": "Khóa hàng chờ của phiên cũ chưa kịp giải phóng — tự nối tiếp sau khi dọn khóa cũ",
        }
    if any(k in low_clean for k in (
        "apt-get", "dpkg", "pip install", "failed to fetch", "temporary failure resolving",
        "runner has received a shutdown", "the operation was canceled", "setup-python",
        "cache restore", "no such package",
    )):
        return {
            "code": "infra_setup",
            "retryable": True,
            "summary": "Lỗi hạ tầng/cài gói tạm thời trên runner GitHub — tự khôi phục nhanh",
        }
    if any(k in low_clean for k in (
        "edge_tts", "noaudioreceived", "wsserverhandshakeerror", "clientconnectorerror",
        "speech.platform.bing.com",
    )):
        return {
            "code": "tts_transient",
            "retryable": True,
            "summary": "Lỗi kết nối tạm dịch vụ giọng đọc Edge-TTS — tự thử lại giữ nguyên kịch bản",
        }
    if any(k in low_clean for k in (
        "timeouterror", "remotedisconnected", "incompleteread", "connectionreseterror",
        "connectionabortederror", "sslerror", "urlerror", "chunkedencodingerror",
        "brokenpipeerror", "read timed out", "timeout_error",
    )):
        return {
            "code": "network_transient",
            "retryable": True,
            "summary": "Đứt kết nối / quá giờ phản hồi mạng tạm thời — tự nối tiếp từ mốc lưu",
        }
    if any(k in low_clean for k in (
        "timeout", "timed out", "connection reset", "connection aborted",
        "temporary failure", "502", "504", "ngắt đột ngột", "canceled",
        "ngưỡng thời gian", "checkpoint_paused",
    )):
        return {
            "code": "timeout",
            "retryable": True,
            "summary": "Chạm ngưỡng thời gian hoặc lỗi mạng tạm thời",
        }
    if any(k in low_clean for k in (
        "syntaxerror:", "indentationerror:", "importerror:", "modulenotfounderror:",
        "attributeerror:", "nameerror:", "unboundlocalerror:",
    )):
        return {
            "code": "code_bug",
            "retryable": False,
            "summary": "Lỗi mã nguồn Python (cần vá code trước khi chạy tiếp)",
        }
    return {
        "code": "transient" if "exit" in low_clean or "subprocess" in low_clean else "unknown",
        "retryable": False,
        "summary": "Sự cố xử lý chưa rõ — xem chi tiết kỹ thuật",
    }


def error_fingerprint(
    diag_code: str,
    raw_err: str,
    *,
    failed_ep: int | None = None,
    failed_timestamp: float | None = None,
) -> str:
    """Return a stable fingerprint for deterministic failures (e.g. `frame_extract:ep2:1421.7`)."""
    code = str(diag_code or "").strip().lower()
    if code != "frame_extract":
        return ""
    s = str(raw_err or "")
    ep = failed_ep
    if ep is None:
        ep_m = re.search(r"(?:ep|tập\s*)0*(\d+)", s, re.I)
        if ep_m:
            ep = int(ep_m.group(1))
    ts = failed_timestamp
    if ts is None:
        fr_m = re.search(r"frame_(\d{4,})\.jpg", s, re.I)
        mc_m = re.search(r"mốc\s*([0-9]+(?:\.[0-9]+)?)s", s, re.I)
        ss_m = re.search(r"-ss['\",\s]+([0-9]+(?:\.[0-9]+)?)", s)
        if mc_m:
            ts = float(mc_m.group(1))
        elif fr_m:
            ts = float(fr_m.group(1)) / 1000.0
        elif ss_m:
            ts = float(ss_m.group(1))
    ep_part = f"ep{int(ep)}" if ep is not None else "ep?"
    ts_part = f"{round(float(ts), 1):.1f}" if ts is not None else "ts?"
    return f"frame_extract:{ep_part}:{ts_part}"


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
        detail = redact_public((err or out or f"exit {r.returncode}")[-240:])
        return {"ok": False, "channel": "", "error": detail}
    except Exception as exc:
        return {"ok": False, "channel": "", "error": redact_public(str(exc)[:200])}


def check_llm_health(live_probe: bool = True, *, probe_all_slots: bool = True, prune_stale: bool = False) -> dict[str, Any]:
    """Check real LLM health — separates auth_error (401), permission_error (403), model_not_found (404),
    format_error, quota_exhausted (429 RPM/RPD), overloaded (503), unconfigured, configured_unverified, and available.
    When probe_all_slots=True, verifies both Máy 1 (#k1) and Máy 2 (#s2) keys independently.
    """
    try:
        from llm_router import FreeLLMRouter

        router = FreeLLMRouter(server_id="")
        pruned_slots: list[str] = []
        if prune_stale:
            active_slots = {str(h.get("slot") or "") for h in (router.key_hygiene or []) if h.get("enabled") and h.get("slot")}
            if active_slots:
                try:
                    pruned_slots = router.quota.prune_stale_slots(active_slots)
                except Exception:
                    pruned_slots = []
        probe = router.probe_health(live_probe=live_probe, probe_all_slots=probe_all_slots)
        if live_probe and str(probe.get("state") or "") == "format_error":
            probe = router.probe_health(live_probe=live_probe, probe_all_slots=probe_all_slots)
        state = str(probe.get("state") or "configured_unverified")
        is_auth = state in ("auth_error", "permission_error")
        provs: list[str] = []
        for p in (probe.get("providers") or []):
            if isinstance(p, dict) and p.get("name"):
                provs.append(str(p["name"]))
            elif isinstance(p, str) and p.strip():
                provs.append(p.strip())
        return {
            "ready": state == "available",
            "state": state,
            "configured": bool(probe.get("configured", bool(provs))),
            "available": state == "available",
            "providers": provs,
            "quota_scope": str(probe.get("quota_scope") or ""),
            "error_breakdown": dict(probe.get("error_breakdown") or {}),
            "key_states": dict(probe.get("key_states") or {}),
            "model_states": dict(probe.get("model_states") or {}),
            "server_readiness": dict(probe.get("server_readiness") or {}),
            "key_hygiene": list(probe.get("key_hygiene") or []),
            "pruned_slots": pruned_slots,
            "retry_at_ts": 0.0 if is_auth else float(probe.get("retry_at_ts") or 0.0),
            "retry_at_vn": "" if is_auth else str(probe.get("retry_at_vn") or ""),
            "detail": redact_public(str(probe.get("detail") or "")[:360]),
        }
    except Exception as exc:
        return {
            "ready": False,
            "state": "configured_unverified",
            "configured": False,
            "available": False,
            "providers": [],
            "quota_scope": "",
            "error_breakdown": {},
            "key_states": {},
            "model_states": {},
            "server_readiness": {},
            "key_hygiene": [],
            "pruned_slots": [],
            "retry_at_ts": 0.0,
            "retry_at_vn": "",
            "detail": redact_public(str(exc)[:160]),
            "error": redact_public(str(exc)[:160]),
        }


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
        self.last_error: str = ""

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
                "User-Agent": "AkameSelfHeal/2.0",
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
        except Exception as exc:
            self.last_error = redact_public(str(exc)[:180])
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

    def list_runs(self, workflow_file: str, per_page: int = 10) -> list[dict[str, Any]] | None:
        """
        Return workflow runs list on HTTP 200, or None on ANY API/network failure.
        NEVER return [] on error — returning [] on API failure causes false ghost-unlocks of live jobs!
        """
        try:
            res = self.api("GET", f"/actions/workflows/{workflow_file}/runs?per_page={per_page}")
            if not isinstance(res, dict) or "workflow_runs" not in res:
                self.last_error = "Invalid GitHub Actions runs payload"
                return None
            self.last_error = ""
            return list(res.get("workflow_runs") or [])
        except Exception as exc:
            self.last_error = redact_public(str(exc)[:200])
            return None

    def get_run(self, run_id: str) -> dict[str, Any] | None:
        if not run_id:
            return None
        try:
            obj = self.api("GET", f"/actions/runs/{urllib.parse.quote(str(run_id))}")
            return obj if isinstance(obj, dict) else None
        except Exception as exc:
            self.last_error = redact_public(str(exc)[:200])
            return None

    def list_caches(self, key_prefix: str = "", per_page: int = 100, max_pages: int = 5) -> list[dict[str, Any]] | None:
        """Return all GitHub Actions caches across pages on HTTP 200, or None on API failure."""
        try:
            out: list[dict[str, Any]] = []
            for page in range(1, max(1, max_pages) + 1):
                q = f"/actions/caches?per_page={per_page}&page={page}"
                if key_prefix:
                    q += f"&key={urllib.parse.quote(key_prefix)}"
                res = self.api("GET", q)
                if not isinstance(res, dict) or "actions_caches" not in res:
                    return None
                batch = list(res.get("actions_caches") or [])
                out.extend(batch)
                if len(batch) < per_page:
                    break
            return out
        except Exception as exc:
            self.last_error = redact_public(str(exc)[:200])
            return None

    def delete_cache(self, cache_id: int) -> bool:
        """Delete a single superseded GitHub Actions cache by numeric ID."""
        try:
            self.api("DELETE", f"/actions/caches/{int(cache_id)}")
            return True
        except Exception as exc:
            self.last_error = redact_public(str(exc)[:200])
            return False

    def dispatch_workflow(self, workflow_file: str, inputs: dict[str, str], ref: str = "main") -> bool:
        try:
            self.api("POST", f"/actions/workflows/{workflow_file}/dispatches", {"ref": ref, "inputs": inputs})
            return True
        except Exception as exc:
            self.last_error = redact_public(str(exc)[:200])
            return False

    def has_python_fix_since(self, base_sha: str, head_sha: str, *, only_files: tuple[str, ...] | None = None) -> bool:
        """Return True ONLY if GitHub Compare confirms a non-test .py code file changed from base_sha to head_sha."""
        b = str(base_sha or "").strip()
        h = str(head_sha or "").strip()
        if not b or not h or b == h:
            return False
        try:
            res = self.api("GET", f"/compare/{urllib.parse.quote(b)}...{urllib.parse.quote(h)}")
            if not isinstance(res, dict):
                return False
            if str(res.get("status") or "") not in ("ahead", "diverged"):
                return False
            files = res.get("files") or []
            allowed = {str(x).strip() for x in (only_files or ()) if str(x).strip()}
            for f in files:
                if not isinstance(f, dict):
                    continue
                fn = str(f.get("filename") or "")
                if not fn.endswith(".py") or Path(fn).name.startswith("test_"):
                    continue
                if allowed and fn not in allowed and Path(fn).name not in allowed:
                    continue
                return True
            return False
        except Exception:
            return False

    def list_run_jobs(self, run_id: str) -> list[dict[str, Any]] | None:
        """Fetch GitHub Actions jobs + step conclusions for a run to pinpoint exact failure stage."""
        if not run_id:
            return None
        try:
            res = self.api("GET", f"/actions/runs/{urllib.parse.quote(str(run_id))}/jobs?per_page=20")
            if not isinstance(res, dict) or "jobs" not in res:
                return None
            return list(res.get("jobs") or [])
        except Exception as exc:
            self.last_error = redact_public(str(exc)[:200])
            return None

    def cancel_run(self, run_id: str) -> bool:
        """Cancel a verified critically stalled GitHub Actions run so its always() checkpoint step can save progress."""
        rid = str(run_id or "").strip()
        if not rid:
            return False
        try:
            self.api("POST", f"/actions/runs/{urllib.parse.quote(rid)}/cancel")
            return True
        except Exception as exc:
            self.last_error = redact_public(str(exc)[:200])
            return False

    def fetch_job_log_tail(self, job_id: str | int, max_bytes: int = 65536, timeout: int = 15) -> str:
        """Fetch ONLY the sanitized tail of a failed GitHub Actions job log (zero secret leakage)."""
        jid = str(job_id or "").strip()
        if not jid or not self.enabled:
            return ""
        url = f"https://api.github.com/repos/{self.repo}/actions/jobs/{urllib.parse.quote(jid)}/logs"
        headers = {
            "Authorization": f"Bearer {self.token}",
            "Accept": "application/vnd.github+json",
            "User-Agent": "AkameSelfHeal/4.0",
        }
        try:
            # Handle 302 redirect manually so Bearer token is NEVER forwarded to Azure Blob Storage!
            class _NoRedirect(urllib.request.HTTPRedirectHandler):
                def redirect_request(self, req, fp, code, msg, hdrs, newurl):
                    return None

            opener = urllib.request.build_opener(_NoRedirect())
            raw = b""
            try:
                with opener.open(urllib.request.Request(url, headers=headers, method="GET"), timeout=timeout) as resp:
                    raw = resp.read(524288)
            except urllib.error.HTTPError as redir:
                loc = redir.headers.get("Location") if redir.code in (301, 302, 303, 307, 308) and redir.headers else None
                if not loc:
                    return ""
                req2 = urllib.request.Request(loc, headers={"User-Agent": "AkameSelfHeal/4.0"}, method="GET")
                with urllib.request.urlopen(req2, timeout=timeout) as resp2:
                    buf = bytearray()
                    while True:
                        chunk = resp2.read(65536)
                        if not chunk:
                            break
                        buf.extend(chunk)
                        if len(buf) > max_bytes * 2:
                            del buf[:-max_bytes]
                    raw = bytes(buf[-max_bytes:])
            if len(raw) > max_bytes:
                raw = raw[-max_bytes:]
            return redact_public(raw.decode("utf-8", errors="replace"))
        except Exception as exc:
            self.last_error = redact_public(str(exc)[:180])
            return ""


_GH_TS_PREFIX_RE = re.compile(r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}(?:\.\d+)?Z\s+")


def analyze_log_tail_cause(tail_text: str) -> dict[str, str]:
    """Extract a redacted 1-line root cause & error class from a failed GitHub Actions job log tail."""
    if not tail_text or not str(tail_text).strip():
        return {"error_class": "", "summary": "", "root_cause_excerpt": ""}
    safe_text = redact_public(str(tail_text))
    lines = [_GH_TS_PREFIX_RE.sub("", ln).strip() for ln in safe_text.splitlines()[-120:]]
    lines = [ln for ln in lines if ln]
    if not lines:
        return {"error_class": "", "summary": "", "root_cause_excerpt": ""}

    rules: list[tuple[str, str, tuple[str, ...]]] = [
        ("process_killed", "Tiến trình bị ngắt do hết RAM (OOM/137) — Agent tự nối tiếp từ mốc lưu",
         ("exit code 137", "sigkill", "out of memory", "memoryerror", "##[error]the process", "killed")),
        ("disk_space", "Đầy ổ đĩa tạm (ENOSPC) — Agent tự dọn /tmp và nối tiếp",
         ("no space left on device", "enospc", "ổ đĩa đầy")),
        ("tts_transient", "Lỗi kết nối tạm Edge-TTS — Agent tự nối tiếp giữ nguyên kịch bản",
         ("noaudioreceived", "wsserverhandshakeerror", "speech.platform.bing.com", "clientconnectorerror")),
        ("infra_setup", "Lỗi hạ tầng / mạng tải gói trên runner GitHub — Agent tự khôi phục nhanh",
         ("failed to fetch", "temporary failure resolving", "apt-get", "dpkg", "runner has received a shutdown", "pip install", "hash sum mismatch")),
        ("frame_extract", "Lỗi FFmpeg tách khung hình — Agent tự xử lý có giới hạn",
         ("frameextracterror", "_frames/", "trích xuất được khung hình")),
        ("download_stall", "Tải nguồn phim bị nghẽn tạm thời — Agent tự thử lại",
         ("aria2c lỗi", "bt-stop-timeout", "download timeout", "tải nguồn bị ngắt")),
        ("lease_conflict", "Khóa hàng chờ của phiên cũ chưa kịp giải phóng — Agent tự dọn khóa cũ và nối tiếp",
         ("trùng hàng chờ", "đang được s1 xử lý", "đang được s2 xử lý")),
        ("code_bug", "Lỗi mã nguồn Python (cần vá code trước khi chạy tiếp)",
         ("syntaxerror:", "indentationerror:", "importerror:", "modulenotfounderror:", "attributeerror:", "nameerror:", "unboundlocalerror:")),
        ("network_transient", "Đứt kết nối / quá giờ mạng tạm thời — Agent tự nối tiếp từ mốc lưu",
         ("remotedisconnected", "incompleteread", "connectionreseterror", "connectionabortederror", "sslerror", "read timed out", "timeouterror")),
        ("llm_auth", "Lỗi xác thực khóa AI (HTTP 401) — cần kiểm tra/cập nhật khóa",
         ("auth_401", "api_key_invalid", "401 unauthorized")),
        ("llm_503", "Dịch vụ AI đang quá tải tạm thời (503)",
         ("overloaded_503", "http 503", "service unavailable")),
        ("llm_429", "Hết hạn mức AI (429)",
         ("quota_rpd_429", "quota_rpm_429", "resource_exhausted", "http 429")),
    ]
    for code, summary, needles in rules:
        for ln in reversed(lines):
            low = ln.lower()
            if any(n in low for n in needles):
                # Avoid false match on generic "killed" inside harmless messages unless accompanied by exit/signal/process
                if code == "process_killed" and "killed" in low and not any(
                    tok in low for tok in ("137", "sigkill", "oom", "memory", "process", "ffmpeg", "python", "killed\b", "exit")
                ):
                    if not re.search(r"\bkilled\b", low):
                        continue
                return {
                    "error_class": code,
                    "summary": summary,
                    "root_cause_excerpt": redact_public(ln)[:180],
                }
    # Fallback: grab last ##[error] line if present for observability without guessing a retryable class
    for ln in reversed(lines):
        if "##[error]" in ln or "error:" in ln.lower() or "exception:" in ln.lower():
            return {"error_class": "", "summary": "", "root_cause_excerpt": redact_public(ln.replace("##[error]", "").strip())[:180]}
    return {"error_class": "", "summary": "", "root_cause_excerpt": ""}


def detect_stalled_run(
    st_data: dict[str, Any] | None,
    active_run: dict[str, Any] | None,
    now_ts: float | None = None,
) -> dict[str, Any]:
    """Detect genuinely hung/deadlocked in_progress runners with generous phase-aware thresholds.

    NEVER flags queued/waiting runs or healthy long downloads/renders.
    Only marks level='critical' (should_cancel=True) when an in_progress run has zero status heartbeat
    progress for >= 70 min (or >= 90 min during downloading).
    """
    out: dict[str, Any] = {
        "level": "ok",
        "silent_min": 0.0,
        "phase": "",
        "run_id": "",
        "reason": "",
        "should_cancel": False,
    }
    if not isinstance(active_run, dict):
        return out
    r_status = str(active_run.get("status") or "").strip().lower()
    rid = str(active_run.get("id") or "").strip()
    out["run_id"] = rid
    if r_status != "in_progress" or not rid:
        return out
    now = float(now_ts if now_ts is not None else time.time())
    started_ts = _parse_iso(str(active_run.get("run_started_at") or active_run.get("created_at") or ""))
    st = st_data if isinstance(st_data, dict) else {}
    same_run = bool(str(st.get("run_id") or "").strip() == rid)
    if same_run:
        phase = str(st.get("phase") or "running").strip().lower()
        upd_ts = float(st.get("updated_ts") or 0.0) or _parse_vn_str(str(st.get("updated_at") or ""))
        last_hb = max(upd_ts, started_ts) if upd_ts > 0 else started_ts
    else:
        phase = "booting"
        last_hb = started_ts
    out["phase"] = phase
    if last_hb <= 0.0 or last_hb > now:
        return out
    silent_min = round((now - last_hb) / 60.0, 1)
    out["silent_min"] = silent_min
    warn_thr = STALL_DL_WARN_MIN if phase == "downloading" else STALL_WARN_MIN
    crit_thr = STALL_DL_CRITICAL_MIN if phase == "downloading" else STALL_CRITICAL_MIN
    if silent_min >= crit_thr:
        out["level"] = "critical"
        out["should_cancel"] = True
        out["reason"] = f"Run #{rid} treo quá {silent_min:.0f} phút không cập nhật ở pha '{phase}' (ngưỡng {crit_thr:.0f}p) — hủy an toàn để lưu mốc & nối tiếp."
    elif silent_min >= warn_thr:
        out["level"] = "warning"
        out["should_cancel"] = False
        out["reason"] = f"Run #{rid} chậm phản hồi {silent_min:.0f} phút ở pha '{phase}' — đang tiếp tục theo dõi (chưa hủy)."
    return out


def compute_cache_telemetry(
    remote_caches: list[dict[str, Any]] | None,
    *,
    freed_mb: float = 0.0,
    deleted_count: int = 0,
    deleted_keys: list[str] | None = None,
) -> dict[str, Any]:
    """Compute GitHub Actions 10 GB repo cache usage telemetry for Doctor v4 dashboard & high-water alerts."""
    if remote_caches is None:
        return {
            "available": False,
            "used_mb": 0.0,
            "limit_mb": CACHE_LIMIT_MB,
            "used_pct": 0.0,
            "cache_count": 0,
            "freed_mb": round(float(freed_mb), 1),
            "deleted_count": int(deleted_count),
            "health": "unknown",
        }
    del_set = set(deleted_keys or [])
    kept = [c for c in remote_caches if str(c.get("key") or "") not in del_set]
    used_bytes = sum(int(c.get("size_in_bytes") or 0) for c in kept)
    used_mb = round(used_bytes / (1024 * 1024), 1)
    used_pct = round(min(100.0, (used_mb / CACHE_LIMIT_MB) * 100.0), 1) if CACHE_LIMIT_MB > 0 else 0.0
    health = "critical" if used_pct >= 88.0 else ("warn" if used_pct >= 75.0 else "ok")
    return {
        "available": True,
        "used_mb": used_mb,
        "limit_mb": CACHE_LIMIT_MB,
        "used_pct": used_pct,
        "cache_count": len(kept),
        "freed_mb": round(float(freed_mb), 1),
        "deleted_count": int(deleted_count),
        "health": health,
    }


def inspect_failed_run(
    gh: Any,
    latest_run: dict[str, Any] | None,
    st_data: dict[str, Any] | None,
    *,
    current_error_class: str = "",
) -> dict[str, Any]:
    """Deep step-level + redacted log-tail forensics on a failed/cancelled/timed-out workflow run.

    Detects setup/infra failures (apt-get, pip, checkout, cache/restore) AND hidden Python/OOM/ENOSPC/TTS
    crashes even when they died before updating s1_status.json / s2_status.json.
    """
    out: dict[str, Any] = {
        "failed_job": "",
        "failed_job_id": "",
        "failed_step": "",
        "failure_stage": "unknown",
        "infra_failure": False,
        "status_stale": False,
        "log_error_class": "",
        "log_summary": "",
        "root_cause_excerpt": "",
    }
    if not isinstance(latest_run, dict):
        return out
    rid = str(latest_run.get("id") or "").strip()
    concl = str(latest_run.get("conclusion") or "").strip().lower()
    st_rid = str((st_data or {}).get("run_id") or "").strip()
    if rid and st_rid and rid != st_rid and concl in ("failure", "timed_out", "cancelled"):
        out["status_stale"] = True
    if not rid or concl not in ("failure", "timed_out", "cancelled") or not hasattr(gh, "list_run_jobs"):
        return out
    jobs = gh.list_run_jobs(rid)
    if not jobs:
        return out
    for job in jobs:
        if not isinstance(job, dict):
            continue
        j_concl = str(job.get("conclusion") or "").lower()
        if j_concl not in ("failure", "timed_out", "cancelled"):
            continue
        out["failed_job"] = str(job.get("name") or "")[:120]
        out["failed_job_id"] = str(job.get("id") or "").strip()
        for step in (job.get("steps") or []):
            if not isinstance(step, dict):
                continue
            s_concl = str(step.get("conclusion") or "").lower()
            if s_concl not in ("failure", "timed_out", "cancelled"):
                continue
            sname = str(step.get("name") or "").strip()
            out["failed_step"] = sname[:120]
            low = sname.lower()
            if any(k in low for k in (
                "set up job", "checkout", "tải mã nguồn", "setup-python", "cài python",
                "cài ffmpeg", "cài thư viện", "apt-get", "pip", "khôi phục điểm dừng",
                "khôi phục bản nháp", "cache/restore", "chuẩn bị khóa", "kiểm tra nhanh",
            )):
                out["failure_stage"] = "setup_infra"
                out["infra_failure"] = True
            elif any(k in low for k in ("lưu điểm dừng", "lưu bản nháp", "lưu bản xem trước", "lưu gói cứu hộ", "upload-artifact", "cache/save")):
                out["failure_stage"] = "cache_or_artifact"
                out["infra_failure"] = True
            elif any(k in low for k in ("chạy agent", "tự chạy a -> z", "preflight", "kiểm tra trước khi dựng")):
                out["failure_stage"] = "agent_runtime"
            else:
                out["failure_stage"] = "other"
            break
        break
    # Fetch sanitized log tail ONLY when status is stale, error is unknown/transient, or error_detail is blank
    cur_ec = str(current_error_class or "").strip().lower()
    has_detail = bool(str((st_data or {}).get("error_detail") or "").strip())
    need_log_tail = bool(
        out["failed_job_id"]
        and hasattr(gh, "fetch_job_log_tail")
        and (out["status_stale"] or cur_ec in ("", "none", "unknown", "transient") or not has_detail)
    )
    if need_log_tail:
        tail = gh.fetch_job_log_tail(out["failed_job_id"])
        if tail:
            diag_tail = analyze_log_tail_cause(tail)
            out["log_error_class"] = diag_tail["error_class"]
            out["log_summary"] = diag_tail["summary"]
            out["root_cause_excerpt"] = diag_tail["root_cause_excerpt"]
            if diag_tail["error_class"] == "infra_setup":
                out["infra_failure"] = True
    return out


def _cache_series_group(key: str) -> str:
    """Strip trailing -{run_id} or -{run_id}_{n} suffix from akame-ckpt-v2-* keys to group versions of the same series."""
    m = re.match(r"^(akame-ckpt-v2-(?:draft-)?c[12]-[0-9a-f]+-e\d+-\d+-)[0-9]+(?:_[0-9]+)?$", str(key or ""))
    return m.group(1) if m else ""


def prune_superseded_caches(
    gh: Any,
    remote_caches: list[dict[str, Any]] | None,
    *,
    active_prefixes: set[str] | None = None,
    now_ts: float | None = None,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Safely prune strictly superseded akame-ckpt-v2 caches so the 10 GB repo quota never evicts live progress.

    Hard safety invariants:
      - NEVER deletes setup-python-* or non-akame-ckpt-v2-* caches.
      - For every series prefix group, ALWAYS keeps the newest cache AND the largest cache.
      - Only deletes older caches from the SAME prefix that are strictly smaller-or-equal to a kept cache,
        plus tiny (<5 MB) expired CI test caches (e1-2) older than 2 hours.
      - Stage 3 (>5.5 GB): prunes inactive (non-active-prefix) checkpoints >48h old down to <=4.0 GB.
      - Stage 4 (>7.5 GB critical guard): prunes inactive (non-active-prefix) checkpoints >24h old down to <=5.5 GB.
    """
    if not remote_caches:
        return {"deleted_count": 0, "freed_mb": 0.0, "deleted_keys": []}
    now = now_ts if now_ts is not None else time.time()
    act = {p for p in (active_prefixes or set()) if p}

    groups: dict[str, list[dict[str, Any]]] = {}
    to_delete: dict[int, dict[str, Any]] = {}
    for c in remote_caches:
        key = str(c.get("key") or "")
        cid = c.get("id")
        if not cid or not key.startswith("akame-ckpt-v2-"):
            continue
        size = int(c.get("size_in_bytes") or 0)
        created = _parse_iso(str(c.get("created_at") or ""))
        # 1. Tiny CI smoke-test caches (e1-2, <5 MB, >2h old)
        if re.search(r"-e1-2-[0-9]+_[0-9]+$", key) and size < 5 * 1024 * 1024 and (now - created) > 7200:
            to_delete[int(cid)] = c
            continue
        grp = _cache_series_group(key)
        if grp:
            groups.setdefault(grp, []).append(c)

    # 2. Same-prefix deduplication: keep newest + largest, prune strictly older superseded copies
    for grp, items in groups.items():
        if len(items) <= 1:
            continue
        sorted_new = sorted(items, key=lambda x: _parse_iso(str(x.get("created_at") or "")), reverse=True)
        newest = sorted_new[0]
        largest = max(items, key=lambda x: (int(x.get("size_in_bytes") or 0), _parse_iso(str(x.get("created_at") or ""))))
        keep_ids = {int(newest["id"]), int(largest["id"])}
        max_kept_sz = max(int(newest.get("size_in_bytes") or 0), int(largest.get("size_in_bytes") or 0))
        for item in sorted_new:
            iid = int(item["id"])
            if iid in keep_ids:
                continue
            if int(item.get("size_in_bytes") or 0) <= max_kept_sz:
                to_delete[iid] = item

    # 3. High-water mark (>5.5 GB): prune inactive non-active-prefix checkpoints >48h old (largest first)
    remaining_bytes = sum(int(c.get("size_in_bytes") or 0) for c in remote_caches if int(c.get("id") or 0) not in to_delete)
    if remaining_bytes > int(5.5 * 1024**3):
        inactive_old = []
        for c in remote_caches:
            cid = int(c.get("id") or 0)
            key = str(c.get("key") or "")
            if not cid or cid in to_delete or not key.startswith("akame-ckpt-v2-"):
                continue
            if any(key.startswith(p) for p in act):
                continue
            age_h = (now - _parse_iso(str(c.get("created_at") or ""))) / 3600.0
            if age_h >= 48.0:
                inactive_old.append((int(c.get("size_in_bytes") or 0), age_h, c))
        for _, _, c in sorted(inactive_old, key=lambda tup: (tup[0], tup[1]), reverse=True):
            if remaining_bytes <= int(4.0 * 1024**3):
                break
            cid = int(c["id"])
            to_delete[cid] = c
            remaining_bytes -= int(c.get("size_in_bytes") or 0)

    # 4. Critical high-water guard (>7.5 GB): prune inactive non-active-prefix checkpoints >24h old down to <=5.5 GB
    if remaining_bytes > int(7.5 * 1024**3):
        inactive_24h = []
        for c in remote_caches:
            cid = int(c.get("id") or 0)
            key = str(c.get("key") or "")
            if not cid or cid in to_delete or not key.startswith("akame-ckpt-v2-"):
                continue
            if any(key.startswith(p) for p in act):
                continue
            age_h = (now - _parse_iso(str(c.get("created_at") or ""))) / 3600.0
            if age_h >= 24.0:
                inactive_24h.append((int(c.get("size_in_bytes") or 0), age_h, c))
        for _, _, c in sorted(inactive_24h, key=lambda tup: (tup[0], tup[1]), reverse=True):
            if remaining_bytes <= int(5.5 * 1024**3):
                break
            cid = int(c["id"])
            to_delete[cid] = c
            remaining_bytes -= int(c.get("size_in_bytes") or 0)

    deleted_keys: list[str] = []
    freed_bytes = 0
    # ALWAYS delete largest obsolete caches first so GBs are freed immediately!
    ordered_del = sorted(to_delete.items(), key=lambda kv: int(kv[1].get("size_in_bytes") or 0), reverse=True)
    for cid, c in ordered_del[:50]:
        ok = True if dry_run else gh.delete_cache(cid)
        if ok:
            deleted_keys.append(str(c.get("key") or cid))
            freed_bytes += int(c.get("size_in_bytes") or 0)
    return {
        "deleted_count": len(deleted_keys),
        "freed_mb": round(freed_bytes / (1024 * 1024), 1),
        "deleted_keys": deleted_keys,
    }


def _parse_iso(ts: str) -> float:
    if not ts:
        return 0.0
    try:
        return datetime.fromisoformat(ts.replace("Z", "+00:00")).timestamp()
    except Exception:
        return 0.0


def cron_skip_details(heal_state: dict[str, Any] | None, anime: str, now_ts: float | None = None) -> dict[str, Any]:
    """Return structured cron anti-loop circuit-breaker decision with exact reopen_at_vn timestamp."""
    key = (anime or "").strip().lower()
    if not key or not isinstance(heal_state, dict):
        return {"skip": False, "count": 0, "reason": "", "reopen_at_vn": "", "reopen_ts": 0.0}
    now = now_ts if now_ts is not None else time.time()
    fail_map = heal_state.get("failure_events") or {}
    stamps = sorted(float(t) for t in (fail_map.get(key) or []) if now - float(t) <= 86400)
    if len(stamps) >= MAX_CRON_FAILS_24H:
        # Circuit breaker reopens when enough old failure stamps age out so count drops below MAX_CRON_FAILS_24H
        idx_expire = len(stamps) - MAX_CRON_FAILS_24H
        reopen_ts = stamps[idx_expire] + 86400.0
        reopen_vn = datetime.fromtimestamp(reopen_ts, TZ_VN).strftime("%H:%M %d/%m/%Y")
        reason = (
            f"Tạm dừng tự chạy lại '{anime}' vì đã lỗi {len(stamps)} lần trong 24 giờ qua "
            f"(chống lặp vô hạn · dự kiến mở lại lúc {reopen_vn})."
        )
        return {"skip": True, "count": len(stamps), "reason": reason, "reopen_at_vn": reopen_vn, "reopen_ts": round(reopen_ts, 1)}
    return {"skip": False, "count": len(stamps), "reason": "", "reopen_at_vn": "", "reopen_ts": 0.0}


def should_skip_cron_anime(heal_state: dict[str, Any] | None, anime: str, now_ts: float | None = None) -> tuple[bool, str]:
    """Circuit-breaker: stop infinite 6h cron loops if the same anime failed >=3 times in 24h."""
    info = cron_skip_details(heal_state, anime, now_ts=now_ts)
    return bool(info["skip"]), str(info["reason"])


def can_auto_retry(
    ledger: list[dict[str, Any]],
    server_id: str,
    anime: str,
    now_ts: float | None = None,
    min_backoff_sec: int | None = None,
    *,
    is_paused_resume: bool = False,
    current_completed_eps: int | None = None,
    current_step: int | None = None,
    current_percent: int | None = None,
    error_fp: str = "",
    error_code: str = "",
    is_qa_self_repair: bool = False,
    code_fix_retry: bool = False,
) -> tuple[bool, int]:
    """Strictly cap auto-retries per (server, anime) in 12h + backoff spacing + 24h global cap.

    - Infra/network/TTS transient errors allow up to MAX_INFRA_RETRIES_12H (4/12h) with 2m fast backoff.
    - QA targeted single-episode self-repair allows MAX_QA_SELF_REPAIR_12H (1/ep, or 2 after a Python code fix).
    - Storyboard draft errors stay capped at MAX_STORYBOARD_RETRIES_12H (2/12h, never 16).
    - Hard error retries stay capped at MAX_RETRIES_12H (2/12h).
    - Healthy progressing multi-episode OR intra-episode (step/percent advancing) continuations allow up to
      MAX_PAUSED_RESUMES_12H (16/12h), while strictly stopping zero-progress stalled loops at MAX_STALLED_RESUMES_12H (4).
    """
    now = now_ts if now_ts is not None else time.time()
    akey = (anime or "").strip().lower()
    err_low = str(error_code or "").strip().lower()
    is_sb = err_low in ("storyboard_short", "storyboard_draft", "storyboard_invalid")
    is_infra_fast = err_low in ("infra_setup", "network_transient", "tts_transient")
    if is_sb:
        cap_12h = MAX_STORYBOARD_RETRIES_12H
        cap_24h = MAX_PAUSED_ROUNDS_24H
    elif is_qa_self_repair:
        cap_12h = 2 if code_fix_retry else MAX_QA_SELF_REPAIR_12H
        cap_24h = MAX_PAUSED_ROUNDS_24H
    elif is_infra_fast and not is_paused_resume:
        cap_12h = MAX_INFRA_RETRIES_12H
        cap_24h = MAX_PAUSED_ROUNDS_24H
    else:
        cap_12h = MAX_PAUSED_RESUMES_12H if is_paused_resume else MAX_RETRIES_12H
        cap_24h = MAX_PAUSED_ROUNDS_24H if is_paused_resume else MAX_REPAIR_ROUNDS_24H
    eff_backoff = (
        min_backoff_sec
        if min_backoff_sec is not None
        else (
            MIN_INFRA_BACKOFF_SEC
            if is_infra_fast
            else (MIN_PAUSED_BACKOFF_SEC if is_paused_resume else MIN_RETRY_BACKOFF_SEC)
        )
    )
    recent_12h = [
        item for item in (ledger or [])
        if str(item.get("server") or "") == server_id
        and str(item.get("anime") or "").strip().lower() == akey
        and (now - float(item.get("ts") or 0.0)) <= 12 * 3600
    ]
    if is_sb:
        sb_incident_12h = [
            item for item in recent_12h
            if (
                str(item.get("error_class") or "").strip().lower() in ("storyboard_short", "storyboard_draft", "storyboard_invalid")
                or str(item.get("reason") or "").strip().lower() in ("storyboard_short", "storyboard_draft", "storyboard_invalid")
                or str(item.get("error_fingerprint") or "").startswith("storyboard_short:")
            )
            and (
                current_completed_eps is None
                or "completed_eps" not in item
                or int(item.get("completed_eps") or 0) >= int(current_completed_eps)
            )
        ]
        if len(sb_incident_12h) >= cap_12h:
            return False, len(sb_incident_12h)
        scoped_12h = sb_incident_12h
    elif is_qa_self_repair:
        qa_incident_12h = [
            item for item in recent_12h
            if (
                str(item.get("error_class") or "").strip().lower() in QA_SELF_REPAIR_CLASSES
                or str(item.get("playbook") or "").strip().lower() == "qa_targeted_episode_rebuild"
            )
            and (
                current_completed_eps is None
                or "completed_eps" not in item
                or int(item.get("completed_eps") or 0) >= int(current_completed_eps)
            )
        ]
        if len(qa_incident_12h) >= cap_12h:
            return False, len(qa_incident_12h)
        scoped_12h = qa_incident_12h
    elif not is_paused_resume:
        hard_12h = [
            item for item in recent_12h
            if not (
                str(item.get("reason") or "").strip().lower() in ("waiting_llm", "checkpoint_paused")
                and str(item.get("error_class") or "").strip().lower() not in (
                    "timeout", "frame_extract", "disk_space", "download_stall", "process_killed", "lease_expired",
                    "infra_setup", "network_transient", "tts_transient",
                )
            )
        ]
        if len(hard_12h) >= cap_12h:
            return False, len(hard_12h)
        scoped_12h = hard_12h
    else:
        if len(recent_12h) >= cap_12h:
            return False, len(recent_12h)
        scoped_12h = recent_12h
    if error_fp and error_fp.startswith("frame_extract:"):
        same_fp_24h = [
            item for item in (ledger or [])
            if str(item.get("server") or "") == server_id
            and str(item.get("anime") or "").strip().lower() == akey
            and (now - float(item.get("ts") or 0.0)) <= 24 * 3600
            and str(item.get("error_fingerprint") or "") == error_fp
            and (
                current_completed_eps is None
                or "completed_eps" not in item
                or int(item.get("completed_eps") or 0) >= int(current_completed_eps)
            )
        ]
        if same_fp_24h:
            return False, len(scoped_12h)
    if is_paused_resume and not is_sb and current_completed_eps is not None:
        stalled_12h = []
        for item in recent_12h:
            if "completed_eps" not in item or int(item.get("completed_eps") or 0) != int(current_completed_eps):
                continue
            # If intra-episode step/percent telemetry shows genuine forward progress, do NOT treat as stalled!
            if (
                current_step is not None
                and "step" in item
                and (
                    int(item.get("step") or 0) < int(current_step)
                    or (
                        current_percent is not None
                        and "percent" in item
                        and int(item.get("step") or 0) == int(current_step)
                        and int(item.get("percent") or 0) + 2 <= int(current_percent)
                    )
                )
            ):
                continue
            stalled_12h.append(item)
        if len(stalled_12h) >= MAX_STALLED_RESUMES_12H:
            return False, len(scoped_12h)
    recent_24h_all = [
        item for item in (ledger or [])
        if str(item.get("anime") or "").strip().lower() == akey
        and (now - float(item.get("ts") or 0.0)) <= 24 * 3600
    ]
    if len(recent_24h_all) >= cap_24h:
        return False, len(scoped_12h)
    if scoped_12h and eff_backoff > 0:
        last_ts = max(float(it.get("ts") or 0.0) for it in scoped_12h)
        if 0 <= (now - last_ts) < eff_backoff:
            return False, len(scoped_12h)
    return True, len(scoped_12h)


def plan_recovery_playbook(
    *,
    cur_status: str,
    err_code: str,
    eff_llm_state: str,
    yt_ok: bool,
    infra_failure: bool = False,
    code_fix_retry: bool = False,
    src_mode: str = "search",
) -> dict[str, Any]:
    """Select the exact autonomous Self-Heal v3 recovery playbook for a server failure/pause state."""
    st = str(cur_status or "idle").strip().lower()
    ec = str(err_code or "none").strip().lower()
    llm_st = str(eff_llm_state or "").strip().lower()
    is_paused = st in ("checkpoint_paused", "waiting_llm")

    if st in ("running", "done", "idle"):
        return {
            "playbook": "healthy_monitoring",
            "label_vi": "Đang theo dõi ổn định",
            "retryable": False,
            "repair_failed_ep": False,
            "is_qa_self_repair": False,
            "wait_ai": False,
        }
    if src_mode == "links":
        return {
            "playbook": "manual_links_required",
            "label_vi": "Nguồn link tay — cần chạy lại từ nguồn gốc",
            "retryable": False,
            "repair_failed_ep": False,
            "is_qa_self_repair": False,
            "wait_ai": False,
        }
    if llm_st in ("auth_error", "permission_error", "model_not_found", "format_error", "unconfigured") or ec in ("llm_auth", "llm_permission", "llm_404"):
        return {
            "playbook": "manual_action_required",
            "label_vi": "Lỗi khóa/quyền AI — cần chủ kênh kiểm tra Secrets",
            "retryable": False,
            "repair_failed_ep": False,
            "is_qa_self_repair": False,
            "wait_ai": False,
        }
    if ec in ("upload_uncertain", "youtube_restriction", "youtube_quota"):
        return {
            "playbook": "manual_action_required",
            "label_vi": "Dừng an toàn chống đăng trùng / bản quyền — chờ chủ kênh duyệt",
            "retryable": False,
            "repair_failed_ep": False,
            "is_qa_self_repair": False,
            "wait_ai": False,
        }
    if infra_failure or ec in INFRA_FAST_CLASSES:
        return {
            "playbook": "infra_fast_retry",
            "label_vi": "Khôi phục nhanh lỗi hạ tầng/mạng/giọng (giữ nguyên mốc lưu)",
            "retryable": True,
            "repair_failed_ep": ec == "frame_extract",
            "is_qa_self_repair": False,
            "wait_ai": False,
        }
    if is_paused or ec in ("llm_429", "llm_503", "storyboard_short") or (ec == "llm_format" and llm_st == "available"):
        return {
            "playbook": "llm_smart_wait_resume",
            "label_vi": "Chờ ngắn AI hồi phục & tự nối tiếp từ mốc lưu",
            "retryable": True,
            "repair_failed_ep": False,
            "is_qa_self_repair": False,
            "wait_ai": True,
        }
    if ec in QA_SELF_REPAIR_CLASSES and llm_st == "available":
        return {
            "playbook": "qa_targeted_episode_rebuild",
            "label_vi": (
                "Nối tiếp bản vá mã nguồn & dựng lại tập lỗi QA"
                if code_fix_retry
                else "Tự dọn bản nháp lỗi & dựng lại sạch riêng tập lỗi QA (giữ nguyên tập đã xong)"
            ),
            "retryable": True,
            "repair_failed_ep": True,
            "is_qa_self_repair": True,
            "wait_ai": False,
        }
    if code_fix_retry:
        return {
            "playbook": "code_fix_resume",
            "label_vi": "Tự nối tiếp trên bản vá mã nguồn mới",
            "retryable": True,
            "repair_failed_ep": False,
            "is_qa_self_repair": False,
            "wait_ai": False,
        }
    if ec == "youtube_auth" and yt_ok:
        return {
            "playbook": "youtube_auto_recover",
            "label_vi": "YouTube OAuth đã hồi phục — tự nối tiếp",
            "retryable": True,
            "repair_failed_ep": False,
            "is_qa_self_repair": False,
            "wait_ai": False,
        }
    if ec == "transient":
        return {
            "playbook": "infra_fast_retry",
            "label_vi": "Thử lại sự cố tạm thời từ mốc lưu",
            "retryable": True,
            "repair_failed_ep": False,
            "is_qa_self_repair": False,
            "wait_ai": False,
        }
    return {
        "playbook": "manual_action_required",
        "label_vi": "Cần kiểm tra chi tiết lỗi trước khi chạy lại",
        "retryable": False,
        "repair_failed_ep": False,
        "is_qa_self_repair": False,
        "wait_ai": False,
    }


def plan_schedule_resume(
    status_data: dict[str, Any] | None,
    *,
    active_queue: dict[str, Any] | None = None,
    heal_state: dict[str, Any] | None = None,
    server_id: str = "s2",
    now_ts: float | None = None,
) -> dict[str, Any] | None:
    """Protect unfinished paused/waiting jobs from being hijacked by 6h scheduled cron.

    Returns None when the server has no active paused job (so normal cron auto-follow/pick proceeds).
    Otherwise returns a gate decision dict that either resumes the exact paused job (preserving
    remake/private/range/resume=True) or skips cron cleanly while keeping progress intact.
    """
    if not isinstance(status_data, dict):
        return None
    st = str(status_data.get("status") or "idle").strip().lower()
    if st not in ("waiting_llm", "checkpoint_paused"):
        return None
    anime = str(status_data.get("anime") or "").strip()
    if not anime:
        return None
    run_id = str(status_data.get("run_id") or "").strip()
    dismissed = str(status_data.get("dismissed_run_id") or "").strip()
    if dismissed and run_id and dismissed == run_id:
        return None
    if str(status_data.get("source_mode") or "search").strip().lower() == "links":
        return None

    now = now_ts if now_ts is not None else time.time()
    ep_s = str(int(status_data.get("selected_start") or 1))
    ep_e = str(int(status_data.get("selected_end") or 0))
    seasons_str = str(status_data.get("seasons") or "").strip()
    pub = normalize_private_publish_mode(status_data.get("publish_mode"))
    mode = "remake" if (pub in ("private", "golden_hour") and status_data.get("remake_of_marker")) else "manual"
    base = {
        "should_run": False,
        "mode": mode,
        "anime": anime,
        "ep_start": ep_s,
        "ep_end": ep_e,
        "seasons": seasons_str,
        "urls": "",
        "auto_upload": pub != "preview",
        "publish_mode": pub,
        "resume": True,
        "reason": "",
    }

    # Check if another machine currently holds an active lease for this anime or any of its seasons
    leases = (active_queue or {}).get("leases") if isinstance(active_queue, dict) else []
    s_key = canonical_series_key(anime, anilist_id=status_data.get("anilist_id"))
    my_keys = {s_key} | {f"anilist:{int(x)}" for x in re.findall(r"\d+", seasons_str)}
    for le in (leases or []):
        if not isinstance(le, dict):
            continue
        exp = float(le.get("expires_at") or 0.0)
        if exp > 0 and exp < now:
            continue
        owner_srv = str(le.get("server_id") or le.get("server") or "").strip().lower()
        le_keys = {str(le.get("series_key") or ""), *(str(k) for k in (le.get("extra_series_keys") or []))}
        if owner_srv and owner_srv != server_id and (my_keys & le_keys):
            base["reason"] = f"Giữ nguyên tiến độ '{anime}' trên {server_id.upper()} (máy khác đang giữ chỗ)."
            return base

    # Respect server-specific AI auth/config hard blocks & cooldown timestamp without hijacking!
    retry_ts = float(status_data.get("retry_at_ts") or 0.0)
    if retry_ts > now:
        wait_vn = str(status_data.get("retry_at_vn") or _vn_str(datetime.fromtimestamp(retry_ts, TZ_VN)))
        base["reason"] = f"Đang tạm chờ AI cho '{anime}' đến {wait_vn} — giữ nguyên tiến độ, không đổi sang phim khác."
        return base

    if isinstance(heal_state, dict):
        srv_llm = ((heal_state.get("server_llm") or {}).get(server_id) or {})
        srv_llm_st = str(srv_llm.get("state") or heal_state.get("llm_state") or "")
        if srv_llm_st in ("auth_error", "permission_error", "model_not_found", "unconfigured"):
            base["reason"] = f"Khóa AI của {server_id.upper()} cần kiểm tra ({srv_llm_st}) — giữ nguyên tiến độ '{anime}'."
            return base
        cinfo = cron_skip_details(heal_state, anime, now_ts=now)
        if cinfo["skip"]:
            base["reason"] = f"{cinfo['reason']} (giữ nguyên mốc lưu '{anime}', không chuyển phim)."
            return base

    if status_data.get("remake_of_marker"):
        base["reason"] = (
            f"Giữ nguyên tiến độ bản dựng lại riêng tư '{anime}' — không ghi đè bằng lịch cron "
            f"(Agent Tự Sửa Lỗi sẽ nối tiếp qua workflow_dispatch với mode=remake)."
        )
        return base

    done_cnt = int(status_data.get("completed_eps") or len(status_data.get("done_eps") or []))
    base["should_run"] = True
    base["reason"] = (
        f"Lịch tự động nối tiếp bộ đang tạm dừng '{anime}' (tập {ep_s}–{ep_e or 'hết'}, đã xong {done_cnt} tập · {mode}/{pub})."
    )
    return base


def _match_remote_cache(st_data: dict[str, Any], remote_caches: list[dict[str, Any]] | None) -> bool | None:
    """Verify whether an actual GitHub Actions cache exists for this job's checkpoint keys.

    Returns True/False when remote_caches was fetched cleanly, or None when API was unavailable.
    """
    if remote_caches is None:
        return None
    prefixes = [
        str(st_data.get("cache_key") or "").strip(),
        str(st_data.get("cache_prefix") or "").strip(),
        str(st_data.get("legacy_cache_prefix") or "").strip(),
        str(st_data.get("legacy_cache_prefix_all") or "").strip(),
    ]
    prefixes = [p for p in prefixes if p]
    if not prefixes:
        return False
    for c in remote_caches:
        ckey = str(c.get("key") or "")
        size = int(c.get("size_in_bytes") or 0)
        if size <= 0:
            continue
        if any(ckey == p or ckey.startswith(p) for p in prefixes):
            return True
    return False


def _has_verified_checkpoint(st_data: dict[str, Any], remote_caches: list[dict[str, Any]] | None = None) -> bool:
    """Only report resumable if real episode progress/checkpoint exists AND remote cache is not confirmed absent."""
    remote_ok = _match_remote_cache(st_data, remote_caches)
    if remote_ok is False:
        return False
    if remote_ok is True:
        return True
    if bool(st_data.get("resumable")):
        return True
    if bool(st_data.get("checkpoint_verified")):
        return True
    done_eps = st_data.get("done_eps")
    if isinstance(done_eps, list) and len(done_eps) > 0:
        return True
    if int(st_data.get("completed_eps") or 0) > 0:
        return True
    return False


def _resume_inputs(st_data, remote_caches):
    """Allow draft restoration without claiming a finished or verified episode."""
    if _has_verified_checkpoint(st_data, remote_caches=remote_caches):
        return True
    if st_data.get("checkpoint_kind") != "draft_only":
        return False
    prefix = str(st_data.get("draft_cache_prefix") or "")
    if not prefix.startswith("akame-ckpt-v2-draft-c"):
        return False
    start = int(st_data.get("selected_start") or 1)
    end = int(st_data.get("selected_end") or 0)
    scope = f"{prefix}e{start}-{end}-"
    if remote_caches is None:
        return (st_data.get("draft_cache_saved") is True
                and str(st_data.get("draft_cache_key") or "").startswith(scope))
    # A failed preflight can reference a new run with no new draft. Restore the
    # previous matching draft. The worker checks its manifest and edition again.
    return any(str(c.get("key") or "").startswith(scope) and int(c.get("size_in_bytes") or 0) > 0
               for c in remote_caches)


def _verify_ghost_unlock(
    gh: _GitHubClient,
    st_data: dict[str, Any],
    runs: list[dict[str, Any]],
    active: list[dict[str, Any]],
    now_ts: float,
) -> tuple[bool, str]:
    """
    Strictly verify that a 'running' status file is truly orphaned before unlocking:
    1) API must have returned a confirmed list with 0 active runs.
    2) Cross-check status run_id directly against runs (and /actions/runs/{id} if needed).
    3) Respect grace period if status was updated <5 minutes ago and run_id isn't confirmed completed.
    """
    if len(active) > 0:
        return False, "Có workflow run đang chạy."
    st_run_id = str(st_data.get("run_id") or "").strip()
    if st_run_id:
        match = next((r for r in runs if str(r.get("id") or "") == st_run_id), None)
        if match is None:
            match = gh.get_run(st_run_id)
        if match is not None:
            m_status = str(match.get("status") or "").lower()
            if m_status in ("in_progress", "queued", "waiting", "pending"):
                return False, f"Run {st_run_id} vẫn ở trạng thái {m_status}."
            if m_status == "completed":
                concl = str(match.get("conclusion") or "unknown")
                return True, f"Run {st_run_id} đã kết thúc ({concl}) nhưng tệp trạng thái vẫn kẹt 'running'."
    upd_ts = float(st_data.get("updated_ts") or 0.0) or _parse_vn_str(str(st_data.get("updated_at") or ""))
    if upd_ts > 0 and (now_ts - upd_ts) < GHOST_GRACE_SEC:
        return False, f"Trạng thái mới cập nhật {int(now_ts - upd_ts)}s trước — chờ hết thời gian đệm an toàn."
    return True, "Xác nhận 0 run hoạt động và trạng thái 'running' đã quá hạn cập nhật."


def cmd_preflight(args: argparse.Namespace) -> None:
    """Fast pre-flight health check & auto-repair before Cloud Server 1 or 2 renders.

    Supports `--skip-bins` when invoked before apt-get install (schedule/cron gate check) so
    missing ffmpeg/ffprobe are NEVER falsely flagged before the install step runs.
    """
    repaired = repair_json_files(ROOT)
    disk_actions = clean_tmp_disk(keep_workdir=args.workdir or "")
    skip_bins = bool(getattr(args, "skip_bins", False))
    if skip_bins:
        bins = {}
        missing_bins: list[str] = []
    else:
        bins = {b: bool(shutil.which(b)) for b in ("ffmpeg", "ffprobe", "aria2c")}
        missing_bins = [k for k, v in bins.items() if not v]

    req_pub = normalize_private_publish_mode(args.publish_mode)
    eff_pub = req_pub
    yt_health: dict[str, Any] = {"ok": True, "channel": "", "error": "", "checked": False}
    warnings: list[str] = []

    raw_req = str(args.publish_mode or "").strip().lower()
    if raw_req == "public":
        warnings.append(
            "Không hỗ trợ đăng công khai trực tiếp không qua test: đã chuyển 'public' sang 'private' (hãy chọn 'golden_hour' để test riêng tư -> hẹn giờ vàng)."
        )

    if args.require_youtube or req_pub != "preview":
        yt_health = check_youtube_health(timeout_s=25)
        yt_health["checked"] = True
        if not yt_health["ok"]:
            eff_pub = "preview"
            warnings.append(
                f"YouTube OAuth đang lỗi ({redact_public(yt_health['error'][:120])}) — tự chuyển sang chế độ xem trước (preview) "
                "để vẫn giữ video Full HD 1080p an toàn, không mất công dựng!"
            )

    skip_cron = False
    skip_reason = ""
    skip_reopen_vn = ""
    if args.is_cron and args.anime:
        heal_state: dict[str, Any] | None = None
        gh = _GitHubClient(os.environ.get("GITHUB_REPOSITORY", ""), os.environ.get("GITHUB_TOKEN", ""))
        if gh.enabled:
            heal_state, _ = gh.read_json("heal_status.json")
        cinfo = cron_skip_details(heal_state, args.anime)
        skip_cron = bool(cinfo["skip"])
        skip_reason = str(cinfo["reason"])
        skip_reopen_vn = str(cinfo["reopen_at_vn"])
        if skip_cron:
            warnings.append(skip_reason)

    summary = {
        "ok": len(missing_bins) == 0,
        "bins_checked": not skip_bins,
        "repaired_json": repaired,
        "disk_actions": disk_actions,
        "missing_bins": missing_bins,
        "youtube": yt_health,
        "requested_publish_mode": raw_req or "private",
        "effective_publish_mode": eff_pub,
        "skip_cron": skip_cron,
        "skip_reason": skip_reason,
        "skip_reopen_at_vn": skip_reopen_vn,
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
            fh.write(f"skip_reopen_at_vn={skip_reopen_vn}\n")

    if missing_bins and not args.soft:
        raise SystemExit(f"Thiếu công cụ bắt buộc: {', '.join(missing_bins)}")


def cmd_auto_heal(args: argparse.Namespace) -> None:
    """Autonomous 24/7 Doctor Agent: inspects YouTube, AI keys, shared queue, Server 1 & 2, safely unlocks verified ghosts, and retries transient failures in private/preview mode."""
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
    audit_log = [
        it for it in (prev_heal.get("audit_log") or [])
        if isinstance(it, dict)
    ][-25:]
    failure_events: dict[str, list[float]] = {}
    for k, vals in (prev_heal.get("failure_events") or {}).items():
        fresh = [float(t) for t in (vals or []) if (now_ts - float(t)) <= 86400]
        if fresh:
            failure_events[str(k).lower()] = fresh

    seen_run_ids = set(str(x) for x in (prev_heal.get("seen_failed_run_ids") or [])[-80:])
    retried_run_ids = set(str(x) for x in (prev_heal.get("retried_run_ids") or [])[-80:])
    cancelled_stalled_run_ids = set(str(x) for x in (prev_heal.get("cancelled_stalled_run_ids") or [])[-40:])
    servers_report: dict[str, Any] = {}
    active_run_ids_all: set[str] = set()
    confirmed_dead_run_ids: set[str] = set()
    all_apis_ok = True

    # Inspect shared queue leases and real GitHub Actions caches (read-only until runs are verified)
    coord: SharedQueueCoordinator | None = None
    active_leases: list[dict[str, Any]] = []
    remote_caches: list[dict[str, Any]] | None = None
    if gh.enabled:
        coord = SharedQueueCoordinator(GitHubCASStore(gh.repo, gh.token, branch=gh.branch))
        try:
            active_leases = coord.list_active_leases(now_ts=now_ts)
        except Exception:
            active_leases = []
        remote_caches = gh.list_caches()

    llm_state = str(llm_health.get("state") or ("available" if llm_health.get("ready") else "unconfigured"))
    llm_is_auth_block = llm_state in ("auth_error", "permission_error")
    llm_configured = bool(llm_health.get("configured", bool(llm_health.get("providers"))))
    llm_retry_at_ts = 0.0 if llm_is_auth_block else float(llm_health.get("retry_at_ts") or 0.0)
    llm_retry_at_vn = "" if llm_is_auth_block else str(llm_health.get("retry_at_vn") or "")
    llm_quota_scope = str(llm_health.get("quota_scope") or "")
    llm_error_breakdown = dict(llm_health.get("error_breakdown") or {})
    llm_key_states = dict(llm_health.get("key_states") or {})
    llm_model_states = dict(llm_health.get("model_states") or {})
    llm_server_readiness = dict(llm_health.get("server_readiness") or {})
    llm_key_hygiene = list(llm_health.get("key_hygiene") or [])
    llm_detail = str(llm_health.get("detail") or "")
    server_qa_summaries: list[dict[str, Any]] = []
    active_cache_prefixes: set[str] = set()
    dispatched_any_vn = ""
    duplicate_key_slots: list[dict[str, Any]] = []
    active_llm_model = ""
    for m_key, m_info in llm_model_states.items():
        if isinstance(m_info, dict) and m_info.get("state") == "available" and m_key.startswith("gemini:") and "#" in m_key:
            active_llm_model = m_key.split(":", 1)[1].split("#", 1)[0]
            break
    if not active_llm_model:
        vp = str(llm_health.get("verified_provider") or "")
        if vp.startswith("gemini:") and "#" in vp:
            active_llm_model = vp.split(":", 1)[1].split("#", 1)[0]

    # Prune retired/unconfigured slots AND expired cooldown entries from shared llm_quota_state.json + detect duplicate keys
    q_slot_fps: dict[str, str] | None = None
    if gh.enabled and not args.dry_run:
        try:
            from llm_router import SharedQuotaCoordinator
            sq = SharedQuotaCoordinator.default()
            active_slots = {str(h.get("slot") or "") for h in llm_key_hygiene if h.get("enabled") and h.get("slot")}
            if active_slots:
                pruned = sq.prune_stale_slots(active_slots)
                if pruned:
                    actions_taken.append(f"Đã dọn {len(pruned)} khe khóa AI cũ không còn cấu hình ({', '.join(pruned[:3])}).")
            pruned_exp = sq.prune_expired(now_ts=now_ts)
            if pruned_exp:
                actions_taken.append(f"Đã dọn {len(pruned_exp)} mốc chờ AI đã hết hạn khỏi bộ nhớ chung.")
            q_st = sq.read_state(force=False) or {}
            if isinstance(q_st, dict) and isinstance(q_st.get("slot_fingerprints"), dict):
                q_slot_fps = q_st["slot_fingerprints"]
        except Exception:
            pass
    if llm_key_hygiene or q_slot_fps:
        try:
            from llm_router import detect_duplicate_key_fps
            duplicate_key_slots = detect_duplicate_key_fps(llm_key_hygiene, q_slot_fps)
        except Exception:
            pass

    # Pre-fetch runs for all servers & reap confirmed-dead / expired leases BEFORE auto-retry playbooks
    # so a dead predecessor's zombie lease NEVER blocks same-scan recovery!
    runs_by_srv: dict[str, list[dict[str, Any]] | None] = {}
    pre_all_apis_ok = bool(gh.enabled)
    if gh.enabled:
        for spec_pre in SERVER_SPECS:
            r_pre = gh.list_runs(spec_pre["workflow"], per_page=10)
            runs_by_srv[spec_pre["id"]] = r_pre
            if r_pre is None:
                pre_all_apis_ok = False
            else:
                for r in r_pre:
                    r_st = str(r.get("status") or "")
                    if r.get("id"):
                        if r_st in ("in_progress", "queued", "waiting", "pending"):
                            active_run_ids_all.add(str(r["id"]))
                        elif r_st == "completed":
                            confirmed_dead_run_ids.add(str(r["id"]))
    reaped_leases: list[dict[str, Any]] = []
    if coord is not None and pre_all_apis_ok and not args.dry_run:
        try:
            raw_q, _ = coord.store.read() if hasattr(coord, "store") else (None, None)
            all_leases_raw = list((raw_q or {}).get("leases") or []) if isinstance(raw_q, dict) else list(active_leases)
            for le in all_leases_raw:
                if not isinstance(le, dict):
                    continue
                l_rid = str(le.get("owner_run_id") or le.get("run_id") or "")
                l_id = str(le.get("lease_id") or "")
                l_exp = float(le.get("expires_at") or 0.0)
                is_dead_run = bool(l_rid and l_rid in confirmed_dead_run_ids and l_rid not in active_run_ids_all)
                is_expired_lease = bool(l_exp > 0.0 and l_exp < now_ts and (not l_rid or l_rid not in active_run_ids_all))
                if l_id and (is_dead_run or is_expired_lease):
                    if coord.release_lease(
                        l_id,
                        owner_run_id=l_rid,
                        fencing_token=int(le.get("fencing_token") or 0) or None,
                        confirmed_dead=True,
                    ):
                        reaped_leases.append({"lease_id": l_id, "series_key": le.get("series_key"), "run_id": l_rid, "anime": le.get("anime")})
                        why_reap = "đã kết thúc" if is_dead_run else "hết hạn giữ chỗ"
                        actions_taken.append(f"Đã giải phóng khóa hàng đợi {why_reap} ({le.get('anime')} · run {l_rid}).")
            active_leases = coord.list_active_leases(now_ts=now_ts)
        except Exception as exc:
            actions_taken.append(f"Bỏ qua dọn hàng đợi do lỗi tạm: {redact_public(str(exc)[:100])}")

    for spec in SERVER_SPECS:
        sid = spec["id"]
        wf = spec["workflow"]
        st_file = spec["status_file"]
        srv_llm_info = llm_server_readiness.get(sid) if isinstance(llm_server_readiness.get(sid), dict) else {}
        eff_llm_state = str(srv_llm_info.get("state") or llm_state)
        eff_llm_retry_ts = float(srv_llm_info.get("retry_at_ts") or (0.0 if eff_llm_state == "available" else llm_retry_at_ts))
        eff_llm_retry_vn = str(srv_llm_info.get("retry_at_vn") or ("" if eff_llm_state == "available" else llm_retry_at_vn))
        srv_state: dict[str, Any] = {
            "label": spec["label"],
            "workflow": wf,
            "status": "unknown",
            "api_ok": False,
            "api_error": "",
            "active_runs": None,
            "last_conclusion": "",
            "last_run_id": "",
            "error_class": "none",
            "error_summary": "",
            "failed_step": "",
            "failure_stage": "",
            "root_cause_excerpt": "",
            "recovery_playbook": "healthy_monitoring",
            "recovery_playbook_vi": "Đang theo dõi ổn định",
            "ghost_unlocked": False,
            "auto_retried": False,
            "cache_verified": None,
            "waiting_until_vn": "",
            "earliest_retry_at_vn": "",
            "scheduled_retry_at_vn": "",
            "retries_used": 0,
            "retries_max": MAX_RETRIES_12H,
            "retries_exhausted": False,
            "llm_state": eff_llm_state,
            "llm_slot": str(srv_llm_info.get("slot") or ""),
            "llm_active_model": str(srv_llm_info.get("active_model") or (active_llm_model if eff_llm_state == "available" else "")),
            "llm_helium_retry_at_vn": str(srv_llm_info.get("helium_retry_at_vn") or ""),
            "llm_dedicated": bool(srv_llm_info.get("dedicated")),
            "stall_watch": {"level": "ok", "silent_min": 0.0, "phase": "", "run_id": "", "reason": "", "should_cancel": False},
        }
        if not gh.enabled:
            servers_report[sid] = srv_state
            all_apis_ok = False
            continue

        runs = runs_by_srv.get(sid)
        if runs is None:
            # CRITICAL P1 FIX: NEVER treat API error as idle (0 active runs)!
            all_apis_ok = False
            srv_state["api_ok"] = False
            srv_state["api_error"] = redact_public(gh.last_error or "GitHub Actions API không phản hồi")
            srv_state["status"] = "unknown"
            srv_state["active_runs"] = None
            srv_state["error_class"] = "api_unknown"
            srv_state["error_summary"] = "Không kiểm tra được GitHub Actions (giữ nguyên trạng thái, không mở khóa nhầm)."
            actions_taken.append(f"Bỏ qua mở khóa {spec['label']} vì lỗi gọi GitHub API — giữ an toàn tiến độ đang chạy.")
            servers_report[sid] = srv_state
            continue

        srv_state["api_ok"] = True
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
            srv_state["step"] = int(st_data.get("step") or 0)
            srv_state["completed_eps"] = int(st_data.get("completed_eps") or 0)
            srv_state["checkpoint_kind"] = str(st_data.get("checkpoint_kind") or ("episodes" if srv_state["completed_eps"] > 0 else "none"))
            srv_state["run_id"] = str(st_data.get("run_id") or "")
            srv_state["dismissed_run_id"] = str(st_data.get("dismissed_run_id") or "")
            srv_state["source_mode"] = str(st_data.get("source_mode") or "search")
            srv_state["publish_mode"] = str(st_data.get("publish_mode") or "")
            raw_err = str(st_data.get("error_detail") or st_data.get("error_summary") or st_data.get("error") or "")
            diag = classify_error(raw_err, status_data=st_data)
            err_fp = error_fingerprint(
                diag["code"],
                raw_err,
                failed_ep=st_data.get("failed_ep"),
                failed_timestamp=st_data.get("failed_timestamp"),
            )
            srv_state["error_class"] = diag["code"]
            srv_state["error_summary"] = diag["summary"]
            if diag.get("reason_code"):
                srv_state["sb_reason_code"] = str(diag["reason_code"])
            if err_fp:
                srv_state["error_fingerprint"] = err_fp
            qa_sum = st_data.get("qa_summary")
            if isinstance(qa_sum, dict):
                srv_state["qa_summary"] = qa_sum
                server_qa_summaries.append(qa_sum)

            # Live Hung-Runner Heartbeat Watchdog (when an in_progress run freezes silently past critical threshold)
            if active:
                stall_info = detect_stalled_run(st_data, active[0], now_ts=now_ts)
                srv_state["stall_watch"] = stall_info
                if (
                    stall_info["level"] == "critical"
                    and stall_info["should_cancel"]
                    and args.auto_retry
                    and not args.dry_run
                    and stall_info["run_id"]
                    and stall_info["run_id"] not in cancelled_stalled_run_ids
                    and hasattr(gh, "cancel_run")
                ):
                    if gh.cancel_run(stall_info["run_id"]):
                        cancelled_stalled_run_ids.add(stall_info["run_id"])
                        srv_state["stall_cancelled"] = True
                        actions_taken.append(
                            f"Đã hủy an toàn phiên treo trên {spec['label']} (run #{stall_info['run_id']}, "
                            f"im lặng {stall_info['silent_min']:.0f}p ở pha {stall_info['phase']}) để lưu mốc & nối tiếp."
                        )
                        audit_log.append({
                            "ts": round(now_ts, 1),
                            "at": _vn_str(),
                            "role": "coordinator",
                            "server": sid,
                            "anime": str(st_data.get("anime") or ""),
                            "run_id": stall_info["run_id"],
                            "error_class": "stalled_runner",
                            "playbook": "stall_cancel_recover",
                            "root_cause": stall_info["reason"],
                            "action": "stall_cancel_recover",
                            "regression_note": "Chỉ hủy in_progress im lặng vượt ngưỡng an toàn (70p/90p) để kịp lưu cache",
                            "rollback_state": {"phase": stall_info["phase"], "silent_min": stall_info["silent_min"]},
                        })

            # Deep step-level + redacted log-tail forensics on failed/cancelled/timed-out runs
            forensics = inspect_failed_run(gh, latest, st_data, current_error_class=diag["code"]) if (latest and len(active) == 0) else {
                "failed_job": "", "failed_job_id": "", "failed_step": "", "failure_stage": "",
                "infra_failure": False, "status_stale": False, "log_error_class": "", "log_summary": "", "root_cause_excerpt": "",
            }
            if forensics.get("failed_step"):
                srv_state["failed_step"] = str(forensics["failed_step"])
            if forensics.get("failure_stage") and forensics["failure_stage"] != "unknown":
                srv_state["failure_stage"] = str(forensics["failure_stage"])
            if forensics.get("root_cause_excerpt"):
                srv_state["root_cause_excerpt"] = redact_public(str(forensics["root_cause_excerpt"]))[:180]
            log_ec = str(forensics.get("log_error_class") or "").strip().lower()
            if forensics.get("infra_failure") and cur_status not in ("idle", "done", "running"):
                srv_state["error_class"] = "infra_setup"
                srv_state["error_summary"] = (
                    f"Lỗi hạ tầng runner ở bước '{forensics['failed_step']}' — Agent tự khôi phục nhanh"
                    if forensics.get("failed_step")
                    else "Lỗi hạ tầng/cài gói tạm thời trên runner — Agent tự khôi phục nhanh"
                )
            elif forensics.get("status_stale") and forensics.get("infra_failure") and cur_status not in ("idle", "done"):
                srv_state["error_class"] = "infra_setup"
            elif log_ec and cur_status not in ("idle", "done", "running") and (
                forensics.get("status_stale") or srv_state["error_class"] in ("none", "unknown", "transient")
            ):
                srv_state["error_class"] = log_ec
                if forensics.get("log_summary"):
                    srv_state["error_summary"] = str(forensics["log_summary"])

            # Report exact retry usage for this server+anime so UI never guesses!
            anime_nm_cur = str(st_data.get("anime") or "").strip()
            is_paused_cur = cur_status in ("checkpoint_paused", "waiting_llm")
            err_cur_cls = str(srv_state["error_class"] or "none")
            is_qa_cur = err_cur_cls in QA_SELF_REPAIR_CLASSES and eff_llm_state == "available"
            cap_cur = (
                MAX_STORYBOARD_RETRIES_12H
                if err_cur_cls == "storyboard_short"
                else (
                    MAX_INFRA_RETRIES_12H
                    if err_cur_cls in ("infra_setup", "network_transient", "tts_transient") and not is_paused_cur
                    else (
                        MAX_QA_SELF_REPAIR_12H
                        if is_qa_cur
                        else (MAX_PAUSED_RESUMES_12H if is_paused_cur else MAX_RETRIES_12H)
                    )
                )
            )
            srv_state["retries_max"] = cap_cur
            for pk in ("cache_prefix", "draft_cache_prefix", "cache_key", "draft_cache_key"):
                pv = str(st_data.get(pk) or "").strip()
                if pv and cur_status not in ("idle", "done"):
                    active_cache_prefixes.add(_cache_series_group(pv) or pv)
            if anime_nm_cur:
                _allow_check, used_now = can_auto_retry(
                    retry_ledger, sid, anime_nm_cur, now_ts=now_ts, min_backoff_sec=0,
                    is_paused_resume=is_paused_cur,
                    current_completed_eps=srv_state["completed_eps"],
                    current_step=srv_state["step"] or None,
                    current_percent=srv_state["percent"],
                    error_fp=err_fp, error_code=err_cur_cls,
                    is_qa_self_repair=is_qa_cur,
                )
                srv_state["retries_used"] = used_now
                srv_state["retries_exhausted"] = (
                    cur_status not in ("running", "done", "idle")
                    and (not _allow_check)
                    and (used_now >= cap_cur or is_paused_cur)
                )

            # Verify remote cache existence against GitHub /actions/caches
            cache_exists = _match_remote_cache(st_data, remote_caches)
            srv_state["cache_verified"] = cache_exists

            # 1. Verified ghost-state unlock (cross-checks run_id + age + active list)
            if cur_status == "running" and len(active) == 0:
                can_unlock, unlock_reason = _verify_ghost_unlock(gh, st_data, runs, active, now_ts)
                if can_unlock:
                    prev_state_snap = {"status": cur_status, "run_id": st_data.get("run_id"), "percent": st_data.get("percent")}
                    has_ckpt = _has_verified_checkpoint(st_data, remote_caches=remote_caches)
                    st_data["status"] = "checkpoint_paused" if has_ckpt else "error"
                    st_data["resumable"] = has_ckpt
                    msg = f"Phiên chạy trước đã kết thúc bất thường ({unlock_reason}) — Agent đã mở khóa an toàn."
                    st_data["message"] = msg
                    st_data["error"] = msg
                    st_data["error_summary"] = msg
                    st_data["updated_at"] = _vn_str()
                    st_data["updated_ts"] = round(now_ts, 1)
                    if not args.dry_run:
                        gh.write_json(st_file, st_data, f"Self-Heal: mở khóa trạng thái kẹt {sid}", sha=st_sha)
                    cur_status = st_data["status"]
                    srv_state["status"] = cur_status
                    srv_state["ghost_unlocked"] = True
                    srv_state["error_class"] = log_ec or ("infra_setup" if forensics.get("infra_failure") else "timeout")
                    srv_state["error_summary"] = (
                        forensics.get("log_summary")
                        or "Phiên chạy trước đã ngắt — đã mở khóa sau khi đối chiếu run_id"
                    )
                    actions_taken.append(f"Đã mở khóa trạng thái kẹt trên {spec['label']} ({st_data.get('anime') or 'không rõ phim'})")
                    audit_log.append({
                        "ts": round(now_ts, 1),
                        "at": _vn_str(),
                        "role": "coordinator",
                        "server": sid,
                        "anime": str(st_data.get("anime") or ""),
                        "run_id": str(st_data.get("run_id") or ""),
                        "error_class": "ghost_running",
                        "root_cause": unlock_reason,
                        "action": "ghost_unlock",
                        "regression_note": "Đã đối chiếu run_id & grace period trước khi mở khóa",
                        "rollback_state": prev_state_snap,
                    })
                else:
                    actions_taken.append(f"Giữ nguyên trạng thái đang chạy của {spec['label']}: {unlock_reason}")

            # 2. Record failed run into 24h circuit-breaker map
            latest_id = srv_state["last_run_id"]
            if latest and srv_state["last_conclusion"] == "failure" and latest_id and latest_id not in seen_run_ids:
                seen_run_ids.add(latest_id)
                akey = str(st_data.get("anime") or "").strip().lower()
                if akey:
                    failure_events.setdefault(akey, []).append(_parse_iso(str(latest.get("updated_at") or "")) or now_ts)

            # 3. Autonomous Self-Heal v4 Playbook Engine (P0 private/preview ONLY!)
            # CRITICAL GUARD: NEVER resurrect jobs deleted by the owner (status == 'idle' or dismissed_run_id match)!
            dismissed_id = str(st_data.get("dismissed_run_id") or "").strip()
            st_rid = str(st_data.get("run_id") or "").strip()
            is_dismissed_or_idle = (
                cur_status in ("idle", "done")
                or bool(dismissed_id and (dismissed_id == latest_id or (st_rid and dismissed_id == st_rid)))
            )
            is_paused_or_wait = cur_status in ("checkpoint_paused", "waiting_llm")
            retry_candidate_status = (
                not is_dismissed_or_idle
                and (srv_state["last_conclusion"] in ("failure", "timed_out", "cancelled") or is_paused_or_wait or cur_status == "error")
            )
            run_retry_key = f"{sid}:{latest_id}" if latest_id else ""
            if is_dismissed_or_idle and cur_status == "idle" and dismissed_id:
                actions_taken.append(
                    f"Giữ nguyên trạng thái rảnh trên {spec['label']} (bộ dở cũ #{dismissed_id} đã được chủ kênh xóa — không tự hồi sinh)."
                )
            elif args.auto_retry and len(active) == 0 and latest and retry_candidate_status:
                upd_ts = _parse_iso(str(latest.get("updated_at") or ""))
                age_min = (now_ts - upd_ts) / 60.0 if upd_ts > 0 else 9999.0
                err_code = srv_state["error_class"]
                cur_head_sha = str(os.environ.get("GITHUB_SHA") or "").strip()
                st_run_id_chk = str(st_data.get("run_id") or "").strip()
                run_head_sha = (
                    str(latest.get("head_sha") or "").strip()
                    if (not st_run_id_chk or latest_id == st_run_id_chk)
                    else ""
                )
                code_fix_retry = (
                    cur_status == "error"
                    and bool(cur_head_sha and run_head_sha and cur_head_sha != run_head_sha)
                    and eff_llm_state == "available"
                    and hasattr(gh, "has_python_fix_since")
                    and (
                        (err_code in ("scene_match", "visual_qa", "audio_qa", "code_bug") and gh.has_python_fix_since(run_head_sha, cur_head_sha))
                        or (err_code == "source_missing" and gh.has_python_fix_since(run_head_sha, cur_head_sha, only_files=("anime_finder.py",)))
                    )
                )
                anime_nm = str(st_data.get("anime") or "").strip()
                src_mode = str(st_data.get("source_mode") or "search").strip().lower()
                pb = plan_recovery_playbook(
                    cur_status=cur_status,
                    err_code=err_code,
                    eff_llm_state=eff_llm_state,
                    yt_ok=bool(yt_health["ok"]),
                    infra_failure=bool(forensics.get("infra_failure")),
                    code_fix_retry=code_fix_retry,
                    src_mode=src_mode,
                )
                srv_state["recovery_playbook"] = pb["playbook"]
                srv_state["recovery_playbook_vi"] = pb["label_vi"]
                max_age = 2880.0 if is_paused_or_wait else (720.0 if (code_fix_retry or pb["is_qa_self_repair"]) else 360.0)
                non_retryable_llm = (
                    eff_llm_state in ("auth_error", "permission_error", "model_not_found", "format_error", "unconfigured")
                    or err_code in ("llm_auth", "llm_permission", "llm_404")
                )
                retryable_now = bool(pb["retryable"])

                # Strictly block retrying the same run_id twice!
                if retryable_now and run_retry_key and run_retry_key in retried_run_ids:
                    retryable_now = False
                    actions_taken.append(
                        f"Bỏ qua tự thử lại '{anime_nm}' trên {spec['label']} vì lượt #{latest_id} đã được tự nối tiếp 1 lần trước đó."
                    )

                if non_retryable_llm and anime_nm:
                    actions_taken.append(
                        f"Không tự chạy lại '{anime_nm}' trên {spec['label']} vì lỗi AI cần can thiệp ({eff_llm_state}/{err_code}) — không chờ sai đến chiều."
                    )

                # Respect THIS server's LLM cooldown / quota_exhausted / overloaded independently!
                is_llm_blocked = cur_status == "waiting_llm" or err_code in ("llm_429", "llm_503", "storyboard_short")
                st_retry_ts = float(st_data.get("retry_at_ts") or 0.0)
                eff_wait_ts = max(
                    st_retry_ts,
                    eff_llm_retry_ts if eff_llm_state in ("quota_exhausted", "overloaded") else 0.0,
                )
                # Self-Heal v3: wait short cooldowns (<= 5.5 min) for BOTH overloaded AND short quota_exhausted!
                if (
                    retryable_now
                    and getattr(args, "wait_short_cooldown", False)
                    and not args.dry_run
                    and (is_llm_blocked or eff_llm_state in ("overloaded", "quota_exhausted"))
                    and eff_llm_state in ("available", "overloaded", "quota_exhausted")
                    and 0.0 < (eff_wait_ts - now_ts) <= 330.0
                    and src_mode != "links"
                ):
                    wait_s = min(335.0, max(1.0, eff_wait_ts - now_ts + 4.0))
                    print(
                        f"[SELF_HEAL_WAIT] Chờ nhanh {wait_s:.0f}s hết mốc chờ ngắn cho '{anime_nm}' trên {spec['label']} để nối tiếp ngay...",
                        flush=True,
                    )
                    time.sleep(wait_s)
                    now_ts = time.time()
                    if eff_llm_state in ("overloaded", "quota_exhausted"):
                        try:
                            re_llm = check_llm_health(live_probe=True)
                            re_sr = (re_llm.get("server_readiness") or {}).get(sid) or {}
                            eff_llm_state = str(re_sr.get("state") or re_llm.get("state") or eff_llm_state)
                            eff_llm_retry_ts = float(re_sr.get("retry_at_ts") or (0.0 if eff_llm_state == "available" else re_llm.get("retry_at_ts") or 0.0))
                            eff_llm_retry_vn = str(re_sr.get("retry_at_vn") or "")
                            srv_state["llm_state"] = eff_llm_state
                        except Exception:
                            pass
                if retryable_now and (is_llm_blocked or eff_llm_state in ("quota_exhausted", "overloaded")):
                    if eff_llm_state != "available":
                        retryable_now = False
                        wait_vn = eff_llm_retry_vn or str(st_data.get("retry_at_vn") or "")
                        srv_state["waiting_until_vn"] = wait_vn
                        srv_state["earliest_retry_at_vn"] = wait_vn
                        actions_taken.append(
                            f"Tạm chờ AI hồi phục trước khi chạy tiếp '{anime_nm}' trên {spec['label']} "
                            f"(trạng thái AI: {eff_llm_state}" + (f", sớm nhất {wait_vn}" if wait_vn else "") + ", chưa đặt lịch chạy)."
                        )
                    elif eff_wait_ts > now_ts:
                        retryable_now = False
                        wait_vn = _vn_str(datetime.fromtimestamp(eff_wait_ts, TZ_VN))
                        srv_state["waiting_until_vn"] = wait_vn
                        srv_state["earliest_retry_at_vn"] = wait_vn
                        st_llm_kind = str(st_data.get("llm_state") or st_data.get("pause_reason") or "").lower()
                        wait_kind = "mốc thử lại sau kiểm tra hình ảnh" if st_llm_kind in ("vision_rejected", "unverified") else "hạn mức AI"
                        actions_taken.append(
                            f"Đang trong thời gian chờ {wait_kind} cho '{anime_nm}' trên {spec['label']} (giờ sớm nhất {wait_vn}, chưa đặt lịch)."
                        )

                # P1 rule: NEVER silently convert a manual-links job into a name search on retry!
                if src_mode == "links":
                    retryable_now = False
                    actions_taken.append(
                        f"Không tự đổi nguồn link tay sang tìm tên khi thử lại '{anime_nm}' trên {spec['label']} — cần bấm chạy lại từ nguồn gốc."
                    )

                # P0 rule: NEVER auto-retry if another machine already holds an active lease for this series/range!
                seasons_str = str(st_data.get("seasons") or "").strip()
                if retryable_now and anime_nm and active_leases:
                    s_key = canonical_series_key(anime_nm, anilist_id=st_data.get("anilist_id"))
                    my_keys = {s_key} | {f"anilist:{int(x)}" for x in re.findall(r"\d+", seasons_str)}
                    if any(
                        bool(my_keys & ({str(le.get("series_key") or ""), *(str(k) for k in (le.get("extra_series_keys") or []))}))
                        and str(le.get("server_id") or le.get("server") or "") != sid
                        for le in active_leases
                    ):
                        retryable_now = False
                        actions_taken.append(f"Bỏ qua tự thử lại '{anime_nm}' trên {spec['label']} vì máy khác đang giữ chỗ.")

                if age_min <= max_age and retryable_now and anime_nm:
                    is_qa_rep = bool(pb["is_qa_self_repair"])
                    cap_eff = (
                        MAX_STORYBOARD_RETRIES_12H
                        if err_code == "storyboard_short"
                        else (
                            (2 if code_fix_retry else MAX_QA_SELF_REPAIR_12H)
                            if is_qa_rep
                            else (
                                MAX_INFRA_RETRIES_12H
                                if err_code in ("infra_setup", "network_transient", "tts_transient") and not is_paused_or_wait
                                else (MAX_PAUSED_RESUMES_12H if is_paused_or_wait else MAX_RETRIES_12H)
                            )
                        )
                    )
                    allowed, used = can_auto_retry(
                        retry_ledger, sid, anime_nm, now_ts=now_ts,
                        is_paused_resume=is_paused_or_wait,
                        current_completed_eps=srv_state["completed_eps"],
                        current_step=srv_state["step"] or None,
                        current_percent=srv_state["percent"],
                        error_fp=err_fp,
                        error_code=err_code,
                        is_qa_self_repair=is_qa_rep,
                        code_fix_retry=code_fix_retry,
                    )
                    srv_state["retries_used"] = used
                    srv_state["retries_max"] = cap_eff
                    srv_state["retries_exhausted"] = (not allowed) and (used >= cap_eff or is_paused_or_wait)
                    if not allowed:
                        fp_note = f" / cùng lỗi xác định '{err_fp}'" if err_fp else ""
                        actions_taken.append(
                            f"Đã dùng {used}/{cap_eff} lượt tự thử cho '{anime_nm}' trên {spec['label']} (hoặc chạm ngưỡng dừng khi chưa tiến thêm{fp_note}) — không tự chạy thêm."
                        )
                    else:
                        # Fresh re-check right before dispatch to prevent racing against a manual Resume click!
                        fresh_runs = gh.list_runs(wf, per_page=5)
                        fresh_active = [
                            r for r in (fresh_runs or [])
                            if str(r.get("status") or "") in ("in_progress", "queued", "waiting", "pending")
                        ] if fresh_runs is not None else [{}]
                        if fresh_active:
                            actions_taken.append(
                                f"Hủy tự thử '{anime_nm}' trên {spec['label']} vì vừa phát hiện lượt chạy mới đang hoạt động/chờ."
                            )
                        else:
                            ep_s = str(int(st_data.get("selected_start") or 1))
                            ep_e = str(int(st_data.get("selected_end") or 0))
                            # Preserve private / golden_hour / preview (never blind public without test)
                            pub_m = normalize_private_publish_mode(st_data.get("publish_mode"))
                            if not yt_health["ok"]:
                                pub_m = "preview"
                            use_resume = "true" if _resume_inputs(st_data, remote_caches) else "false"
                            use_repair_ep = "true" if pb["repair_failed_ep"] else "false"
                            inputs = {
                                "mode": "remake" if pub_m in ("private", "golden_hour") and st_data.get("remake_of_marker") else "manual",
                                "anime": anime_nm,
                                "ep_start": ep_s,
                                "ep_end": ep_e,
                                "publish_mode": pub_m,
                                "auto_upload": "false" if pub_m == "preview" else "true",
                                "resume": use_resume,
                                **({"repair_failed_ep": "true"} if use_repair_ep == "true" else {}),
                                **({"seasons": seasons_str} if seasons_str else {}),
                            }
                            dispatched = True if args.dry_run else gh.dispatch_workflow(wf, inputs)
                            if dispatched:
                                srv_state["auto_retried"] = True
                                srv_state["retries_used"] = used + 1
                                srv_state["retries_exhausted"] = (used + 1) >= cap_eff
                                now_label = _vn_str()
                                srv_state["scheduled_retry_at_vn"] = f"Đã kích hoạt lúc {now_label}"
                                srv_state["scheduled_for_run_id"] = latest_id
                                srv_state["scheduled_at_ts"] = round(now_ts, 1)
                                dispatched_any_vn = srv_state["scheduled_retry_at_vn"]
                                if run_retry_key:
                                    retried_run_ids.add(run_retry_key)
                                retry_ledger.append({
                                    "server": sid,
                                    "anime": anime_nm,
                                    "run_id": latest_id,
                                    "error_class": err_code,
                                    "playbook": pb["playbook"],
                                    "failed_ep": int(st_data.get("failed_ep") or st_data.get("current_ep") or 0),
                                    "completed_eps": int(srv_state["completed_eps"] or 0),
                                    "step": int(srv_state["step"] or 0),
                                    "percent": int(srv_state["percent"] or 0),
                                    "ts": round(now_ts, 1),
                                    "reason": cur_status if is_paused_or_wait else err_code,
                                    **({"error_fingerprint": err_fp} if err_fp else {}),
                                    **({"failed_step": srv_state["failed_step"]} if srv_state.get("failed_step") else {}),
                                    "publish_mode": pub_m,
                                    "resume": use_resume == "true",
                                    "repair_failed_ep": use_repair_ep == "true",
                                    "at": now_label,
                                })
                                repair_tag = ", repair_failed_ep=true" if use_repair_ep == "true" else ""
                                actions_taken.append(
                                    f"Đã tự kích hoạt [{pb['label_vi']}] cho '{anime_nm}' (tập {ep_s}–{ep_e or 'hết'}, chế độ {pub_m}, resume={use_resume}{repair_tag}) "
                                    f"trên {spec['label']} (lần {used + 1}/{cap_eff})."
                                )
                                audit_log.append({
                                    "ts": round(now_ts, 1),
                                    "at": now_label,
                                    "role": "coordinator",
                                    "server": sid,
                                    "anime": anime_nm,
                                    "run_id": latest_id,
                                    "error_class": cur_status if is_paused_or_wait else err_code,
                                    "playbook": pb["playbook"],
                                    "root_cause": srv_state["error_summary"],
                                    "action": f"{pb['playbook']} ({pub_m}, resume={use_resume}{repair_tag})",
                                    "regression_note": "Giữ riêng tư/xem trước, giữ nguyên tập đã xong & chống trùng nút Tiếp tục",
                                    "rollback_state": {"resume": False},
                                })
        servers_report[sid] = srv_state

    # Safely prune superseded duplicate checkpoint caches so 10 GB repo limit never evicts active progress
    prune_res: dict[str, Any] = {"deleted_count": 0, "freed_mb": 0.0, "deleted_keys": []}
    if gh.enabled and all_apis_ok and remote_caches and not args.dry_run:
        try:
            prune_res = prune_superseded_caches(
                gh, remote_caches, active_prefixes=active_cache_prefixes, now_ts=now_ts, dry_run=False,
            )
            if prune_res["deleted_count"] > 0:
                actions_taken.append(
                    f"Đã dọn {prune_res['deleted_count']} bản lưu mốc cũ đã bị thay thế (giải phóng {prune_res['freed_mb']} MB dung lượng cache)."
                )
        except Exception:
            pass
    cache_telemetry = compute_cache_telemetry(
        remote_caches,
        freed_mb=float(prune_res.get("freed_mb") or 0.0),
        deleted_count=int(prune_res.get("deleted_count") or 0),
        deleted_keys=list(prune_res.get("deleted_keys") or []),
    )
    auto_recovered_24h = sum(
        1 for it in retry_ledger
        if isinstance(it, dict) and (now_ts - float(it.get("ts") or 0.0)) <= 24 * 3600
    )

    if not all_apis_ok:
        health = "unknown"
        headline = "Không thể kết nối đầy đủ GitHub API — giữ nguyên trạng thái các máy để tránh mở khóa nhầm."
    elif not yt_health["ok"]:
        health = "action_needed"
        headline = "Cần kiểm tra kết nối YouTube — các bản dựng mới sẽ tạm chuyển sang chế độ xem trước MP4."
    elif llm_state == "auth_error":
        health = "action_needed"
        headline = "Lỗi xác thực khóa AI (HTTP 401) — không chờ đến chiều; cần kiểm tra hoặc thay GEMINI_API_KEY trong GitHub Secrets."
    elif llm_state == "permission_error":
        health = "action_needed"
        headline = "Khóa AI không có quyền truy cập (HTTP 403) — cần kiểm tra quyền API hoặc dự án Google AI Studio."
    elif llm_state == "unconfigured":
        health = "action_needed"
        headline = "Chưa cấu hình khóa AI miễn phí hợp lệ — kiểm tra GEMINI_API_KEY hoặc nguồn dự phòng."
    elif llm_state == "model_not_found":
        health = "action_needed"
        headline = "Mô hình AI không tồn tại (HTTP 404) — cần cập nhật danh sách model được hỗ trợ."
    elif llm_state == "format_error":
        health = "degraded"
        headline = "Phản hồi AI sai định dạng JSON/ảnh khi kiểm tra mẫu — đang tạm dừng để tránh dựng hỏng."
    elif llm_state == "quota_exhausted":
        health = "degraded"
        scope_vi = "theo ngày (RPD)" if llm_quota_scope in ("day", "rpd") else ("theo phút (RPM)" if llm_quota_scope in ("minute", "rpm") else "tạm thời")
        headline = (
            f"Dịch vụ AI đang hết hạn mức {scope_vi} (429)"
            + (f" — giờ sớm nhất có thể thử lại: {llm_retry_at_vn} (chưa đặt lịch chạy)." if llm_retry_at_vn else " — đang tạm chờ hồi phục.")
        )
    elif llm_state == "overloaded":
        health = "degraded"
        headline = (
            f"Dịch vụ AI đang quá tải tạm thời (503)"
            + (f" — giờ sớm nhất có thể thử lại: {llm_retry_at_vn}." if llm_retry_at_vn else " — đang tạm chờ hồi phục.")
        )
    elif llm_state == "configured_unverified":
        health = "degraded"
        headline = "AI đã cấu hình nhưng chưa xác minh được phản hồi trực tiếp — không tự khẳng định AI sẵn sàng."
    elif any(
        s.get("status") in ("error", "waiting_llm")
        and not s.get("auto_retried")
        and not int(s.get("active_runs") or 0)
        for s in servers_report.values()
    ):
        health = "degraded"
        headline = "YouTube & AI đã xác minh phản hồi · Có lượt dựng trước bị lỗi hoặc đang chờ mốc lưu."
    else:
        health = "healthy"
        m_tag = f" ({active_llm_model})" if active_llm_model else ""
        headline = f"Hệ thống ổn định · YouTube ({yt_health.get('channel') or 'OK'}) & AI{m_tag} đã xác minh phản hồi · Chế độ chỉ đăng riêng tư."

    if not actions_taken:
        actions_taken.append("Đã kiểm tra YouTube, phản hồi AI trực tiếp, hàng đợi chung, cache và 2 máy chủ.")

    # Separate real content QA status from service health (NEVER report 'ok' / 'So ASR' when QA hasn't run or failed!)
    has_visual_alert = any(s.get("error_class") in ("scene_match", "visual_qa") for s in servers_report.values()) or any(
        str(q.get("visual_state") or "") in ("failed", "error", "issues") for q in server_qa_summaries
    )
    has_visual_pass = any(str(q.get("visual_state") or "") == "passed" for q in server_qa_summaries)
    vis_status = "alert" if has_visual_alert else ("passed" if has_visual_pass else "not_run")
    vis_label = (
        "Phát hiện lỗi QA hình ảnh / khớp cảnh" if vis_status == "alert"
        else ("Đã kiểm tra khớp hình đạt" if vis_status == "passed" else "Chưa chạy QA hình ở lượt gần nhất")
    )

    has_audio_alert = any(s.get("error_class") == "audio_qa" for s in servers_report.values()) or any(
        str(q.get("audio_state") or "") in ("failed", "error", "issues") for q in server_qa_summaries
    )
    has_asr_pass = any(bool(q.get("asr_ran")) and str(q.get("audio_state") or "") == "passed" for q in server_qa_summaries)
    has_audio_only_pass = any(str(q.get("audio_state") or "") in ("passed", "passed_no_asr") for q in server_qa_summaries)
    if has_audio_alert:
        aud_status, aud_label = "alert", "Phát hiện lỗi âm thanh / lời đọc"
    elif has_asr_pass:
        aud_status, aud_label = "passed", "Đã so ASR & kiểm âm thanh đạt"
    elif has_audio_only_pass:
        aud_status, aud_label = "passed_no_asr", "Đã kiểm âm thanh · Chưa chạy ASR"
    else:
        aud_status, aud_label = "not_run", "Chưa chạy QA âm thanh / ASR ở lượt gần nhất"

    roles_status = {
        "coordinator": {
            "name": "Điều phối chống trùng & hàng đợi",
            "status": "ok" if all_apis_ok else "unknown",
            "active_leases": len(active_leases),
            "reaped_this_scan": len(reaped_leases),
        },
        "editorial_visual_qa": {
            "name": "Biên tập & QA khớp hình",
            "status": vis_status,
            "summary": vis_label,
            "rule": "Khớp từng câu với hình thực · Không lặp hình/OP-ED",
        },
        "audio_asr_qa": {
            "name": "QA giọng đọc & âm thanh độc lập",
            "status": aud_status,
            "asr_ran": has_asr_pass,
            "summary": aud_label,
            "rule": "Kiểm tra im lặng, méo tiếng, mất câu cuối & so ASR thực",
        },
        "growth_analyst": {
            "name": "Phân tích tăng trưởng akame review",
            "status": "scheduled",
            "schedule": "2 lần/tuần + chạy tay (growth_report.yml)",
        },
    }

    # Compute objective health score (0–100) and concrete Vietnamese recommendations for the dashboard
    health_score = 100
    recommendations: list[str] = []
    if not all_apis_ok:
        health_score -= 35
        recommendations.append("GitHub Actions API đang chập chờn — chờ vài phút rồi bấm Làm mới trạng thái.")
    if not yt_health["ok"]:
        health_score -= 30
        recommendations.append("Kết nối YouTube cần kiểm tra lại token — video mới tạm dựng ở chế độ xem trước MP4.")
    if llm_state in ("auth_error", "permission_error", "unconfigured", "model_not_found"):
        health_score -= 40
        recommendations.append("Cập nhật khóa Gemini hợp lệ trong Cài đặt → Khóa Gemini để khôi phục dựng phim.")
    elif llm_state in ("quota_exhausted", "overloaded", "format_error"):
        health_score -= 18
        recommendations.append(
            f"AI đang tạm {llm_state}" + (f" (dự kiến hồi phục {llm_retry_at_vn})." if llm_retry_at_vn else " — Agent tự quét mỗi 10 phút.")
        )
    s2_llm = llm_server_readiness.get("s2") if isinstance(llm_server_readiness.get("s2"), dict) else {}
    s2_has_dedicated = bool(s2_llm.get("dedicated") or s2_llm.get("dedicated_configured") or ("gemini#s2" in llm_key_states))
    if not s2_has_dedicated:
        recommendations.append("Gợi ý: cấu hình thêm khóa riêng GEMINI_API_KEY_S2 cho Máy 2 để hai máy không tranh hạn mức.")
    elif not s2_llm.get("dedicated") and s2_llm.get("available"):
        s2_ks = llm_key_states.get("gemini#s2") or {}
        s2_st = str(s2_ks.get("state") or "tạm bận")
        recommendations.append(f"Khóa riêng Máy 2 (gemini#s2) đang tạm {s2_st} — đang dùng dự phòng {s2_llm.get('slot', 'gemini#k1')} và tự hồi phục.")
    for dup in duplicate_key_slots[:2]:
        slots_txt = " & ".join(dup.get("slots") or [])
        if slots_txt:
            recommendations.append(f"Phát hiện khóa trùng lặp giữa {slots_txt} (cùng dự án) — nên thay bằng khóa từ dự án Google khác để tăng hạn mức thật.")
    if cache_telemetry.get("available") and cache_telemetry.get("health") in ("warn", "critical"):
        health_score -= 8 if cache_telemetry["health"] == "critical" else 4
        recommendations.append(
            f"Bộ nhớ mốc lưu GitHub Cache đang ở {cache_telemetry['used_mb'] / 1024:.1f}/{cache_telemetry['limit_mb'] / 1024:.0f} GB "
            f"({cache_telemetry['used_pct']:.0f}%) — Agent tự ưu tiên dọn bản cũ khi vượt ngưỡng."
        )
    for sid, sv in servers_report.items():
        s_llm = llm_server_readiness.get(sid) if isinstance(llm_server_readiness.get(sid), dict) else {}
        if s_llm and not s_llm.get("available") and s_llm.get("state") not in ("", "configured_unverified"):
            health_score -= 10
            recommendations.append(f"{sv.get('label', sid)}: khóa AI {s_llm.get('slot', '')} đang ở trạng thái {s_llm.get('state')}.")
        sw = sv.get("stall_watch") if isinstance(sv.get("stall_watch"), dict) else {}
        if sw.get("level") in ("warning", "critical") and sw.get("reason"):
            health_score -= 10 if sw["level"] == "critical" else 4
            recommendations.append(f"{sv.get('label', sid)}: {sw['reason']}")
        if sv.get("status") == "error" and not sv.get("auto_retried") and not int(sv.get("active_runs") or 0):
            health_score -= 12
            recommendations.append(f"{sv.get('label', sid)} lỗi '{sv.get('anime') or 'tác vụ trước'}': {sv.get('error_summary') or 'xem chi tiết kỹ thuật'}.")
    health_score = max(0, min(100, health_score))

    payload: dict[str, Any] = {
        "agent_version": "v4",
        "health": health,
        "health_score": health_score,
        "headline": redact_public(headline),
        "policy": "private_only_test",
        "checked_at": _vn_str(),
        "checked_ts": round(now_ts, 1),
        "youtube_ok": bool(yt_health["ok"]),
        "youtube_channel": str(yt_health.get("channel") or ""),
        "youtube_error": redact_public(str(yt_health.get("error") or "")),
        "llm_state": llm_state,
        "llm_configured": llm_configured,
        "llm_ready": llm_state == "available",
        "active_llm_model": active_llm_model,
        "llm_providers": list(llm_health.get("providers") or []),
        "llm_quota_scope": llm_quota_scope,
        "llm_error_breakdown": llm_error_breakdown,
        "llm_key_states": llm_key_states,
        "llm_model_states": llm_model_states,
        "llm_key_hygiene": llm_key_hygiene,
        "duplicate_key_slots": duplicate_key_slots,
        "server_llm": llm_server_readiness,
        "llm_retry_at_ts": llm_retry_at_ts,
        "llm_retry_at_vn": llm_retry_at_vn,
        "earliest_retry_at_vn": llm_retry_at_vn,
        "scheduled_retry_at_vn": dispatched_any_vn,
        "llm_detail": redact_public(llm_detail),
        "cache_telemetry": cache_telemetry,
        "auto_recovered_24h": auto_recovered_24h,
        "servers": servers_report,
        "recommendations": [redact_public(r) for r in recommendations[:6]],
        "active_leases": [
            {
                "lease_id": le.get("lease_id"),
                "series_key": le.get("series_key"),
                "anime": le.get("anime"),
                "server_id": le.get("server_id") or le.get("server"),
                "server": le.get("server_id") or le.get("server"),
                "owner_run_id": le.get("owner_run_id") or le.get("run_id"),
                "run_id": le.get("owner_run_id") or le.get("run_id"),
                "ep_start": le.get("ep_start"),
                "ep_end": le.get("ep_end"),
                "expires_at": le.get("expires_at"),
            }
            for le in active_leases
        ],
        "roles": roles_status,
        "actions_taken": [redact_public(a) for a in actions_taken[:12]],
        "audit_log": audit_log[-30:],
        "failure_events": failure_events,
        "failure_counts_24h": {k: len(v) for k, v in failure_events.items()},
        "retry_ledger": retry_ledger[-30:],
        "retried_run_ids": sorted(retried_run_ids)[-80:],
        "seen_failed_run_ids": sorted(seen_run_ids)[-80:],
        "cancelled_stalled_run_ids": sorted(cancelled_stalled_run_ids)[-40:],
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
    p_pre.add_argument("--publish-mode", default="private")
    p_pre.add_argument("--anime", default="")
    p_pre.add_argument("--workdir", default="")
    p_pre.add_argument("--is-cron", action="store_true")
    p_pre.add_argument("--skip-bins", action="store_true", help="Bỏ qua kiểm tra ffmpeg/ffprobe trước bước cài đặt")
    p_pre.add_argument("--soft", action="store_true")
    p_pre.add_argument("--github-output", default="")
    p_pre.set_defaults(func=cmd_preflight)

    p_heal = sub.add_parser("auto-heal", help="Inspect cloud servers, safely unlock verified ghost runs, verify YouTube/AI & auto-retry transient errors")
    p_heal.add_argument("--auto-retry", action="store_true")
    p_heal.add_argument("--dry-run", action="store_true")
    p_heal.add_argument("--publish", action="store_true")
    p_heal.add_argument("--wait-short-cooldown", action="store_true", help="Chờ nhanh <= 4 phút nếu mốc hồi phục AI sắp tới để nối tiếp ngay")
    p_heal.set_defaults(func=cmd_auto_heal)

    args = ap.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
