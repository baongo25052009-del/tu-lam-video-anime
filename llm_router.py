#!/usr/bin/env python3
"""
Multi-provider 100% FREE LLM Router with:
  - Stable key ordering (`GEMINI_API_KEY` stays #k1 when backup keys are added via `GEMINI_API_KEYS`),
    sanitization (whitespace/quotes/Bearer), deduplication, and redacted key-hygiene checks
  - Per-key one-way fingerprint (`key_fp`) isolation in cross-machine `llm_quota_state.json` so
    backup keys NEVER inherit #k1's cooldown and replacing a key IMMEDIATELY invalidates stale cooldowns
  - Exact per-key & per-model error classification:
      auth_401 | permission_403 | model_404 | quota_rpm_429 | quota_rpd_429 | overloaded_503 | format_error
    Live 401/403 auth errors are NEVER masked behind stale 429 cooldowns until afternoon!
  - Stock-Python synthetic two-colour PNG + Vietnamese JSON preflight (`_probe_response`)
    (NEVER treats text-only 'OK' ping as proof of vision capability!)
  - Per-episode API call & payload byte telemetry (`reset_episode_metrics` / `get_episode_metrics`)
  - Zero GitHub Models (`models.github.ai` retired July 30, 2026) and zero deprecated Gemini 2.5 404s
"""
from __future__ import annotations

import argparse
import base64
import email.utils
import hashlib
import json
import os
import random
import re
import tempfile
import time
import urllib.error
import urllib.request
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

TZ_VN = timezone(timedelta(hours=7))
MAX_INLINE_WAIT_SEC = 45.0
DEFAULT_429_COOLDOWN_SEC = 180.0
DEFAULT_429_RPD_COOLDOWN_SEC = 3600.0
DEFAULT_503_COOLDOWN_SEC = 60.0
DEFAULT_404_COOLDOWN_SEC = 24 * 3600.0

_NO_TEMP_PREFIXES: tuple[str, ...] = (
    "gemini-3.5",
    "gemini-3.6",
    "gemini-3.7",
    "gemini-3.8",
    "gemini-4",
    "gemini-helium",
)

_SAFE_STATUS_TOKENS = frozenset({
    "UNAUTHENTICATED",
    "PERMISSION_DENIED",
    "RESOURCE_EXHAUSTED",
    "NOT_FOUND",
    "UNAVAILABLE",
    "INVALID_ARGUMENT",
    "FAILED_PRECONDITION",
    "INTERNAL",
    "DEADLINE_EXCEEDED",
})
_SAFE_REASON_TOKENS = frozenset({
    "API_KEY_INVALID",
    "API_KEY_EXPIRED",
    "API_KEY_SERVICE_BLOCKED",
    "API_KEY_HTTP_REFERRER_BLOCKED",
    "API_KEY_IP_ADDRESS_BLOCKED",
    "ACCESS_TOKEN_TYPE_UNSUPPORTED",
    "CREDENTIALS_MISSING",
    "CONSUMER_SUSPENDED",
    "SERVICE_DISABLED",
    "RATE_LIMIT_EXCEEDED",
    "QUOTA_EXCEEDED",
    "MODEL_NOT_FOUND",
    "BILLING_DISABLED",
})


def _vn_str(ts: float | None = None) -> str:
    dt = datetime.fromtimestamp(ts if ts is not None else time.time(), TZ_VN)
    return dt.strftime("%H:%M:%S %d/%m/%Y")


def key_fingerprint(key: str) -> str:
    """Short irreversible salted fingerprint for cross-machine state isolation (zero secret leakage)."""
    clean = str(key or "").strip()
    if not clean:
        return ""
    return hashlib.sha256(f"akame-kfp-v1:{clean}".encode("utf-8")).hexdigest()[:8]


def _clean_single_key(raw: str) -> tuple[str, dict[str, bool]]:
    """Strip accidental whitespace/newlines/quotes/Bearer prefix and report non-secret hygiene flags."""
    orig = str(raw or "")
    s = orig.strip()
    had_ws = (s != orig) or any(ch in orig for ch in ("\r", "\n", "\t"))
    s = s.replace("\r", "").replace("\n", "").strip()
    had_quotes = len(s) >= 2 and ((s[0] == s[-1] == '"') or (s[0] == s[-1] == "'"))
    if had_quotes:
        s = s[1:-1].strip()
    had_bearer = bool(re.match(r"(?i)^bearer\s+", s))
    if had_bearer:
        s = re.sub(r"(?i)^bearer\s+", "", s).strip()
    had_inner_ws = any(ch.isspace() for ch in s)
    if had_inner_ws:
        s = "".join(s.split())
    return s, {
        "had_whitespace": had_ws or had_inner_ws,
        "had_quotes": had_quotes,
        "had_bearer_prefix": had_bearer,
    }


def _load_disabled_gemini_slots() -> set[str]:
    """Read alias-only disabled backup secret slot names from env or studio_config.json (never stores raw keys).

    Primary GEMINI_API_KEY can NEVER be disabled via this toggle.
    """
    disabled: set[str] = set()
    raw_env = os.environ.get("AKAME_DISABLED_GEMINI_SLOTS", "").strip()
    if raw_env:
        for tok in re.split(r"[,;\s]+", raw_env):
            t = tok.strip().upper()
            if t and t != "GEMINI_API_KEY":
                disabled.add(t)
    for cfg_p in (Path(__file__).resolve().parent / "studio_config.json", Path.cwd() / "studio_config.json"):
        if cfg_p.is_file():
            try:
                cfg = json.loads(cfg_p.read_text(encoding="utf-8"))
                slots = cfg.get("disabled_gemini_slots") if isinstance(cfg, dict) else []
                if isinstance(slots, list):
                    for tok in slots:
                        t = str(tok or "").strip().upper()
                        if t and t != "GEMINI_API_KEY":
                            disabled.add(t)
            except Exception:
                pass
            break
    return disabled


def _split_keys_with_hygiene(
    provider: str,
    *env_names: str,
    disabled_envs: set[str] | None = None,
) -> tuple[list[str], list[dict[str, Any]]]:
    """Read keys in stable priority order, sanitize, deduplicate, respect alias-only disabled backup slots, and return non-secret hygiene metadata."""
    keys: list[str] = []
    hygiene: list[dict[str, Any]] = []
    seen: dict[str, dict[str, Any]] = {}
    dup_count = 0
    off_set = {str(x).strip().upper() for x in (disabled_envs or set()) if str(x).strip()}
    for env_name in env_names:
        raw_env = os.environ.get(env_name, "")
        if not raw_env or not raw_env.strip():
            continue
        is_disabled = (env_name.upper() in off_set) and (env_name.upper() != "GEMINI_API_KEY")
        # Support comma, semicolon, or newline separated keys in backup env vars
        parts = re.split(r"[,;\n]+", raw_env)
        for part in parts:
            cleaned, flags = _clean_single_key(part)
            if not cleaned:
                continue
            if cleaned in seen:
                dup_count += 1
                owner = seen[cleaned]
                dup_envs = owner.setdefault("duplicate_envs", [])
                if env_name not in dup_envs:
                    dup_envs.append(env_name)
                continue
            fmt_ok = True
            key_kind = "standard"
            if provider == "gemini":
                if cleaned.startswith("AQ.") and len(cleaned) >= 25:
                    fmt_ok, key_kind = True, "aq_auth"
                elif cleaned.startswith("AIza") and len(cleaned) >= 30:
                    fmt_ok, key_kind = True, "aiza_standard"
                else:
                    fmt_ok, key_kind = False, "unknown"
            elif provider == "groq":
                fmt_ok = cleaned.startswith("gsk_") and len(cleaned) >= 20
            elif provider == "openrouter":
                fmt_ok = cleaned.startswith("sk-or-") and len(cleaned) >= 20
            if is_disabled:
                entry_dis = {
                    "slot": f"{provider}#{env_name.lower()}",
                    "source_env": env_name,
                    "key_fp": key_fingerprint(cleaned),
                    "key_kind": key_kind,
                    "format_ok": fmt_ok,
                    "enabled": False,
                    "had_whitespace": flags["had_whitespace"],
                    "had_quotes": flags["had_quotes"],
                    "had_bearer_prefix": flags["had_bearer_prefix"],
                }
                seen[cleaned] = entry_dis
                hygiene.append(entry_dis)
                continue
            keys.append(cleaned)
            if provider == "gemini" and env_name == "GEMINI_API_KEY_S2":
                slot_name = "gemini#s2"
            elif provider == "gemini" and env_name == "GEMINI_API_KEY":
                slot_name = "gemini#k1"
            elif provider == "gemini" and env_name == "GEMINI_BACKUP_KEY_1":
                slot_name = "gemini#k2"
            elif provider == "gemini" and env_name == "GEMINI_BACKUP_KEY_2":
                slot_name = "gemini#k3"
            elif provider == "gemini" and env_name == "GEMINI_BACKUP_KEY_3":
                slot_name = "gemini#k4"
            else:
                used_k = {h["slot"] for h in hygiene if h.get("enabled")}
                # Reserve canonical slots for any populated Gemini env vars appearing later in env_names
                # so s2 (which tries backups before GEMINI_API_KEY) never collides with or steals #k1/#k2/#k3/#k4!
                if provider == "gemini":
                    if "GEMINI_API_KEY" in env_names and os.environ.get("GEMINI_API_KEY", "").strip():
                        used_k.add("gemini#k1")
                    for b_idx in (1, 2, 3):
                        b_env = f"GEMINI_BACKUP_KEY_{b_idx}"
                        if b_env in env_names and b_env not in off_set and os.environ.get(b_env, "").strip():
                            used_k.add(f"gemini#k{b_idx + 1}")
                k_idx = 1
                while f"{provider}#k{k_idx}" in used_k:
                    k_idx += 1
                slot_name = f"{provider}#k{k_idx}"
            entry_en = {
                "slot": slot_name,
                "source_env": env_name,
                "key_fp": key_fingerprint(cleaned),
                "key_kind": key_kind,
                "format_ok": fmt_ok,
                "enabled": True,
                "had_whitespace": flags["had_whitespace"],
                "had_quotes": flags["had_quotes"],
                "had_bearer_prefix": flags["had_bearer_prefix"],
            }
            seen[cleaned] = entry_en
            hygiene.append(entry_en)
    if dup_count and hygiene:
        hygiene[0]["duplicates_dropped"] = dup_count
    return keys, hygiene


def _split_keys(*env_names: str) -> list[str]:
    keys, _ = _split_keys_with_hygiene("generic", *env_names)
    return keys


class LLMUnavailableError(RuntimeError):
    """Structured LLM outage / auth / quota / format error so callers can checkpoint or alert cleanly."""

    def __init__(
        self,
        message: str,
        *,
        state: str = "quota_exhausted",
        retry_after_sec: float = DEFAULT_429_COOLDOWN_SEC,
        retry_at_ts: float | None = None,
        provider_states: dict[str, Any] | None = None,
        errors: list[str] | None = None,
        error_breakdown: dict[str, int] | None = None,
        key_states: dict[str, Any] | None = None,
        quota_scope: str = "",
    ) -> None:
        super().__init__(message)
        now = time.time()
        self.state = state  # auth_error | permission_error | model_404 | quota_exhausted | overloaded | format_error | unconfigured | unverified
        self.retry_after_sec = max(0.0, float(retry_after_sec))
        if retry_at_ts is not None:
            self.retry_at_ts = float(retry_at_ts)
        elif state in ("auth_error", "permission_error", "model_404", "unconfigured"):
            self.retry_at_ts = 0.0
        else:
            self.retry_at_ts = now + self.retry_after_sec
        self.retry_at_vn = _vn_str(self.retry_at_ts) if self.retry_at_ts > 0 else ""
        self.provider_states = dict(provider_states or {})
        self.errors = list(errors or [])
        self.error_breakdown = dict(error_breakdown or {})
        self.key_states = dict(key_states or {})
        self.quota_scope = quota_scope


def _load_dotenv() -> None:
    for p in (Path(__file__).resolve().parent / ".env", Path.cwd() / ".env"):
        if not p.is_file():
            continue
        for line in p.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            k, v = line.split("=", 1)
            k, v = k.strip(), v.strip().strip('"').strip("'")
            if k and v:
                os.environ[k] = v


def _b64_image(path: str | Path) -> tuple[str, str]:
    p = Path(path)
    ext = p.suffix.lower()
    mime = "image/png" if ext == ".png" else "image/webp" if ext == ".webp" else "image/jpeg"
    return mime, base64.b64encode(p.read_bytes()).decode("ascii")


def parse_retry_after(headers: Any = None, body_text: str = "", default_sec: float = 30.0) -> float:
    """Parse HTTP Retry-After (seconds or HTTP-date) or Gemini JSON retryDelay."""
    if headers:
        try:
            ra = headers.get("Retry-After") or headers.get("retry-after")
        except Exception:
            ra = None
        if ra:
            s = str(ra).strip()
            try:
                return max(1.0, float(s))
            except ValueError:
                try:
                    dt = email.utils.parsedate_to_datetime(s)
                    if dt.tzinfo is None:
                        dt = dt.replace(tzinfo=timezone.utc)
                    delta = (dt - datetime.now(timezone.utc)).total_seconds()
                    if delta > 0:
                        return max(1.0, delta)
                except Exception:
                    pass
    if body_text:
        m = re.search(r'"retryDelay"\s*:\s*"(\d+(?:\.\d+)?)s"', body_text)
        if m:
            return max(1.0, float(m.group(1)))
        m2 = re.search(r"retry\s+in\s+(\d+(?:\.\d+)?)\s*s", body_text, re.I)
        if m2:
            return max(1.0, float(m2.group(1)))
    return float(default_sec)


def _parse_safe_api_error(http_code: int, raw_body: str = "") -> dict[str, str]:
    """Extract ONLY whitelisted structured API error identifiers (NEVER echo arbitrary response payloads)."""
    status_tok = ""
    reason_tok = ""
    quota_scope = ""
    if raw_body:
        try:
            parsed = json.loads(raw_body)
            err = parsed.get("error") if isinstance(parsed, dict) else None
            if isinstance(err, dict):
                st = str(err.get("status") or "").strip().upper()
                if st in _SAFE_STATUS_TOKENS:
                    status_tok = st
                for det in (err.get("details") or []):
                    if not isinstance(det, dict):
                        continue
                    r = str(det.get("reason") or "").strip().upper()
                    if r in _SAFE_REASON_TOKENS and not reason_tok:
                        reason_tok = r
                    for v in (det.get("violations") or []):
                        if isinstance(v, dict):
                            qid = str(v.get("quotaId") or v.get("quotaMetric") or "").lower()
                            qval = str(v.get("quotaValue") if v.get("quotaValue") is not None else "").strip()
                            if "perday" in qid or "daily" in qid or qval == "0":
                                quota_scope = "rpd"
                            elif "perminute" in qid and not quota_scope:
                                quota_scope = "rpm"
                msg_low = str(err.get("message") or "").lower()
                if not reason_tok:
                    if "api key not valid" in msg_low or "invalid api key" in msg_low:
                        reason_tok = "API_KEY_INVALID"
                    elif "api key expired" in msg_low:
                        reason_tok = "API_KEY_EXPIRED"
                    elif "permission" in msg_low or "forbidden" in msg_low:
                        reason_tok = "API_KEY_SERVICE_BLOCKED"
                if http_code == 429:
                    if re.search(r"\blimit\s*:\s*0\b", msg_low) or any(k in msg_low for k in ("per day", "perday", "daily", "requestsperday", "rpd")):
                        quota_scope = "rpd"
                    elif not quota_scope and any(k in msg_low for k in ("per minute", "perminute", "requestsperminute", "rpm")):
                        quota_scope = "rpm"
        except Exception:
            pass
    return {"status": status_tok, "reason": reason_tok, "quota_scope": quota_scope}


def classify_http_error(http_code: int, headers: Any = None, raw_body: str = "") -> dict[str, Any]:
    """Classify HTTP errors strictly into auth_401 | permission_403 | model_404 | quota_rpm_429 | quota_rpd_429 | overloaded_503."""
    safe = _parse_safe_api_error(http_code, raw_body)
    reason = safe["reason"]
    status_tok = safe["status"]

    if http_code == 401 or status_tok == "UNAUTHENTICATED" or reason in ("API_KEY_INVALID", "API_KEY_EXPIRED"):
        return {
            "error_code": "auth_401",
            "state": "auth_error",
            "cooldown_sec": 0.0,
            "quota_scope": "",
            "reason_code": reason or status_tok or "HTTP_401",
        }
    if http_code == 403 or status_tok == "PERMISSION_DENIED":
        return {
            "error_code": "permission_403",
            "state": "permission_error",
            "cooldown_sec": 0.0,
            "quota_scope": "",
            "reason_code": reason or status_tok or "HTTP_403",
        }
    if http_code == 404 or status_tok == "NOT_FOUND":
        return {
            "error_code": "model_404",
            "state": "model_404",
            "cooldown_sec": DEFAULT_404_COOLDOWN_SEC,
            "quota_scope": "",
            "reason_code": reason or status_tok or "HTTP_404",
        }
    if http_code == 429 or status_tok == "RESOURCE_EXHAUSTED":
        ra = parse_retry_after(headers, raw_body, default_sec=DEFAULT_429_COOLDOWN_SEC)
        scope = safe["quota_scope"] or ("rpd" if ra > 1800.0 else "rpm")
        err_code = "quota_rpd_429" if scope == "rpd" else "quota_rpm_429"
        cd = min(14 * 3600.0, max(ra, DEFAULT_429_RPD_COOLDOWN_SEC if scope == "rpd" else DEFAULT_429_COOLDOWN_SEC))
        return {
            "error_code": err_code,
            "state": "quota_exhausted",
            "cooldown_sec": cd,
            "quota_scope": scope,
            "reason_code": reason or status_tok or ("RPD_429" if scope == "rpd" else "RPM_429"),
        }
    if http_code in (500, 502, 503, 504) or status_tok == "UNAVAILABLE":
        ra = parse_retry_after(headers, raw_body, default_sec=DEFAULT_503_COOLDOWN_SEC)
        return {
            "error_code": "overloaded_503",
            "state": "overloaded",
            "cooldown_sec": min(1800.0, max(ra, DEFAULT_503_COOLDOWN_SEC)),
            "quota_scope": "",
            "reason_code": reason or status_tok or f"HTTP_{http_code}",
        }
    return {
        "error_code": f"http_{http_code}",
        "state": "error",
        "cooldown_sec": 0.0,
        "quota_scope": "",
        "reason_code": reason or status_tok or f"HTTP_{http_code}",
    }


def _http_json(url: str, payload: dict, headers: dict[str, str], timeout: int = 120) -> dict:
    req = urllib.request.Request(
        url,
        data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
        headers={"Content-Type": "application/json", **headers},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        body = resp.read()
        if not body.strip():
            raise ValueError("API trả nội dung rỗng")
        try:
            result = json.loads(body)
        except ValueError:
            raise ValueError(f"Phản hồi HTTP không phải JSON ({len(body)} byte)") from None
        if not isinstance(result, dict):
            raise ValueError("Phản hồi API thiếu đối tượng JSON")
        return result


def _strip_thought_blocks(text: str) -> str:
    s = str(text or "")
    s = re.sub(r"<thought>[\s\S]*?</thought>", "", s, flags=re.I)
    s = re.sub(r"<think>[\s\S]*?</think>", "", s, flags=re.I)
    return s.strip()


def _extract_json(text: str) -> Any:
    s = _strip_thought_blocks(text).lstrip("\ufeff")
    if s.startswith('"'):
        try:
            nested = json.loads(s)
            if isinstance(nested, str):
                s = nested.strip()
        except ValueError:
            pass
    m = re.search(r"```(?:json)?\s*([\s\S]*?)```", s)
    if m:
        s = m.group(1).strip()

    # Only relax literal newlines inside strings and trailing commas OUTSIDE
    # strings. Never recover an inner array from an unfinished outer object.
    try:
        return json.loads(s)
    except json.JSONDecodeError:
        start = re.search(r"[\[{]", s)
        if not start:
            raise
        raw = s[start.start():]
        token = re.compile(r'"(?:[^"\\]|\\.)*"|,\s*(?=[}\]])', re.S)
        clean = token.sub(lambda m: m[0] if m[0].startswith('"') else "", raw)
        parsed, end = json.JSONDecoder(strict=False).raw_decode(clean)
        if re.search(r"[{}\[\]]", clean[end:]):
            raise ValueError("Có nhiều khối JSON hoặc cấu trúc chưa khớp.")
        return parsed


def _probe_response(entry: dict[str, Any], vision: bool) -> bool:
    """Exercise the same image transport and JSON decoder as production. No film or user data."""
    import struct
    import zlib

    if not vision:
        out = entry["fn"]("", 'Trả về đúng JSON {"ok":true}', [], True, 12)
        return _extract_json(out) == {"ok": True}

    # Self-Heal runs on a stock Python install (no Pillow required). Generate a 128px two-colour PNG.
    def chunk(kind: bytes, data: bytes) -> bytes:
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data))

    palette = {"đỏ": bytes((255, 0, 0)), "vàng": bytes((255, 255, 0)),
               "trắng": bytes((255, 255, 255)), "đen": bytes((0, 0, 0))}
    color_aliases = {
        "đỏ": "đỏ", "do": "đỏ", "red": "đỏ",
        "vàng": "vàng", "vang": "vàng", "yellow": "vàng",
        "trắng": "trắng", "trang": "trắng", "white": "trắng",
        "đen": "đen", "den": "đen", "black": "đen",
    }

    def norm_colour(val: Any) -> str:
        s = str(val or "").strip().lower().removeprefix("màu ").strip(" .!,;:\"'")
        return color_aliases.get(s, s)

    left, right = random.sample(list(palette), 2)
    row = bytes([0]) + palette[left] * 64 + palette[right] * 64
    png = (bytes.fromhex("89504e470d0a1a0a")
           + chunk(b"IHDR", struct.pack(">IIBBBBB", 128, 128, 8, 2, 0, 0, 0))
           + chunk(b"IDAT", zlib.compress(row * 128)) + chunk(b"IEND", b""))
    with tempfile.TemporaryDirectory() as td:
        img = Path(td) / "test.png"
        img.write_bytes(png)
        out = entry["fn"]("", 'Nhìn hai nửa của ảnh. Trả đúng JSON {"trai":"màu nửa trái",'
                          '"phai":"màu nửa phải"}. Chỉ dùng tên màu đỏ, vàng, trắng hoặc đen.',
                          [img], True, 15)
    data = _extract_json(out)
    if isinstance(data, list) and len(data) == 1 and isinstance(data[0], dict):
        data = data[0]
    if not isinstance(data, dict):
        print(f"[LLM_PROBE_MISMATCH] {entry.get('name', 'unknown')}: non_dict={type(data).__name__}", flush=True)
        return False
    got_l = norm_colour(data.get("trai") if "trai" in data else data.get("trái", ""))
    got_r = norm_colour(data.get("phai") if "phai" in data else data.get("phải", ""))
    if got_l == left and got_r == right:
        return True
    print(
        f"[LLM_PROBE_MISMATCH] {entry.get('name', 'unknown')}: keys={sorted(data.keys())[:4]} "
        f"got=({got_l!r},{got_r!r}) want=({left!r},{right!r})",
        flush=True,
    )
    return False



def _key_slot_of(provider_name: str) -> str:
    """Map 'gemini:gemini-3.5-flash-lite#k1' -> 'gemini#k1'."""
    fam = provider_name.split(":", 1)[0]
    slot = provider_name.split("#", 1)[1] if "#" in provider_name else "k1"
    return f"{fam}#{slot}"


def _compute_server_readiness(key_states: dict[str, Any] | None) -> dict[str, dict[str, Any]]:
    """Derive independent AI readiness for Máy 1 (s1: #k1 + backups) and Máy 2 (s2: #s2 dedicated, else #k1/backups)."""
    ks = key_states or {}

    def _slot_active_model(slot_info: dict[str, Any]) -> tuple[str, str]:
        mods = slot_info.get("models") if isinstance(slot_info.get("models"), dict) else {}
        best_model = ""
        helium_vn = ""
        for m_name, m_info in mods.items():
            if not isinstance(m_info, dict):
                continue
            model_id = m_name.split(":", 1)[1].split("#", 1)[0] if (":" in m_name and "#" in m_name) else m_name
            if model_id == PRODUCTION_MODEL and str(m_info.get("state") or "") != "available" and m_info.get("retry_at_vn"):
                helium_vn = str(m_info.get("retry_at_vn") or "")
        for cand in PRODUCTION_MODEL_LADDER:
            for m_name, m_info in mods.items():
                if not isinstance(m_info, dict):
                    continue
                model_id = m_name.split(":", 1)[1].split("#", 1)[0] if (":" in m_name and "#" in m_name) else m_name
                if model_id == cand and str(m_info.get("state") or "") == "available":
                    best_model = cand
                    break
            if best_model:
                break
        return best_model, helium_vn

    def _eval(preferred_slots: list[str], fallback_slots: list[str], *, check_s2: bool = False) -> dict[str, Any]:
        ordered = [s for s in preferred_slots + fallback_slots if s in ks]
        s2_configured = bool(check_s2 and "gemini#s2" in ks)
        if not ordered:
            return {"available": False, "state": "unconfigured", "slot": "", "active_model": "", "dedicated": False, "dedicated_configured": s2_configured}
        for s in ordered:
            s_info = ks[s] or {}
            if str(s_info.get("state") or "") == "available":
                act_m, hel_vn = _slot_active_model(s_info)
                out_ok = {
                    "available": True,
                    "state": "available",
                    "slot": s,
                    "key_fp": str(s_info.get("key_fp") or ""),
                    "active_model": act_m,
                    "dedicated": s == "gemini#s2",
                    "dedicated_configured": s2_configured,
                }
                if hel_vn and act_m != PRODUCTION_MODEL:
                    out_ok["helium_retry_at_vn"] = hel_vn
                return out_ok
        primary = ks[ordered[0]] or {}
        st = str(primary.get("state") or "configured_unverified")
        # Extract earliest retry timestamp across ALL eligible slots/models for this server
        best_ts = 0.0
        best_vn = ""
        for sl in ordered:
            for m in ((ks.get(sl) or {}).get("models") or {}).values():
                if not isinstance(m, dict):
                    continue
                rts = float(m.get("retry_at_ts") or 0.0)
                rvn = str(m.get("retry_at_vn") or "")
                if rts > 0.0 and (best_ts <= 0.0 or rts < best_ts):
                    best_ts = rts
                    best_vn = rvn or _vn_str(rts)
                elif not best_vn and rvn:
                    best_vn = rvn
        return {
            "available": False,
            "state": st,
            "slot": ordered[0],
            "key_fp": str(primary.get("key_fp") or ""),
            "active_model": "",
            "retry_at_ts": round(best_ts, 1) if best_ts > 0.0 else 0.0,
            "retry_at_vn": best_vn,
            "dedicated": ordered[0] == "gemini#s2",
            "dedicated_configured": s2_configured,
        }

    backups = sorted(s for s in ks if s.startswith("gemini#k") and s != "gemini#k1")
    return {
        "s1": _eval(["gemini#k1"], backups, check_s2=False),
        "s2": _eval(["gemini#s2"], backups + ["gemini#k1"], check_s2=True),
    }


class SharedQuotaCoordinator:
    """Cross-machine shared LLM rate-limit/auth/model state with per-key fingerprint isolation."""

    def __init__(self, store: Any | None = None, clock=time.time) -> None:
        self._clock = clock
        self.store = store
        self._cache: dict[str, Any] = {"providers": {}, "slot_fingerprints": {}, "updated_at": ""}
        self._last_sync: float = 0.0

    @classmethod
    def default(cls, local_path: Path | None = None) -> "SharedQuotaCoordinator":
        repo = os.environ.get("GITHUB_REPOSITORY", "").strip()
        tok = os.environ.get("GITHUB_TOKEN", "").strip()
        try:
            from job_coordinator import GitHubCASStore, LocalFileCASStore

            if repo and tok and not os.environ.get("AKAME_OFFLINE_QUOTA"):
                return cls(GitHubCASStore(repo, tok, branch="s2-status", rel_path="llm_quota_state.json"))
            p = local_path or (Path("/tmp") / "akame_llm_quota_state.json")
            return cls(LocalFileCASStore(p))
        except Exception:
            return cls(None)

    def read_state(self, force: bool = False) -> dict[str, Any]:
        now = float(self._clock())
        if self.store is None:
            return self._cache
        if not force and (now - self._last_sync) < 12.0:
            return self._cache
        try:
            data, _ = self.store.read()
            if isinstance(data, dict):
                self._cache = {
                    "providers": dict(data.get("providers") or {}),
                    "slot_fingerprints": dict(data.get("slot_fingerprints") or {}),
                    "updated_at": data.get("updated_at") or "",
                }
                self._last_sync = now
        except Exception:
            pass
        return self._cache

    def is_cooled_down(self, provider_name: str, *, key_fp: str = "") -> tuple[bool, float, str]:
        st = self.read_state()
        entry = (st.get("providers") or {}).get(provider_name)
        if not isinstance(entry, dict):
            return False, 0.0, ""
        # Key replacement protection: if key_fp changed since this cooldown was recorded, ignore stale cooldown immediately!
        if key_fp:
            stored_fp = str(entry.get("key_fp") or "").strip()
            slot_key = _key_slot_of(provider_name)
            slot_fp = str((st.get("slot_fingerprints") or {}).get(slot_key) or "").strip()
            if (stored_fp and stored_fp != key_fp) or (slot_fp and slot_fp != key_fp):
                return False, 0.0, ""
        until = float(entry.get("cooldown_until") or 0.0)
        now = float(self._clock())
        if until > now:
            return True, until, str(entry.get("error_code") or entry.get("state") or "quota_exhausted")
        return False, 0.0, ""

    def get_entry(self, provider_name: str, *, key_fp: str = "") -> dict[str, Any] | None:
        st = self.read_state()
        entry = (st.get("providers") or {}).get(provider_name)
        if not isinstance(entry, dict):
            return None
        if key_fp:
            stored_fp = str(entry.get("key_fp") or "").strip()
            if stored_fp and stored_fp != key_fp:
                return None
        return dict(entry)

    def record_failure(
        self,
        provider_name: str,
        *,
        state: str,
        cooldown_sec: float,
        http_code: int = 0,
        error_code: str = "",
        reason_code: str = "",
        key_fp: str = "",
    ) -> float:
        now = float(self._clock())
        eff_cd = float(cooldown_sec)
        until = round(now + eff_cd, 1) if eff_cd > 0 else 0.0
        entry = {
            "state": state,
            "error_code": error_code or state,
            "http_code": int(http_code),
            "reason_code": reason_code,
            "key_fp": key_fp,
            "cooldown_until": until,
            "retry_at_vn": _vn_str(until) if until > 0 else "",
            "updated_at": _vn_str(now),
        }
        self._cache.setdefault("providers", {})[provider_name] = entry
        if key_fp:
            self._cache.setdefault("slot_fingerprints", {})[_key_slot_of(provider_name)] = key_fp
        self._persist_update(provider_name, entry, key_fp=key_fp)
        return until

    def record_success(self, provider_name: str, *, key_fp: str = "") -> None:
        now = float(self._clock())
        slot_key = _key_slot_of(provider_name)
        prev = (self._cache.get("providers") or {}).get(provider_name)
        prev_slot_fp = str((self._cache.get("slot_fingerprints") or {}).get(slot_key) or "").strip()
        already_clean = (
            self._last_sync > 0.0
            and isinstance(prev, dict)
            and str(prev.get("state") or "") == "available"
            and str(prev.get("error_code") or "") == "none"
            and float(prev.get("cooldown_until") or 0.0) <= 0.0
            and (not key_fp or (str(prev.get("key_fp") or "").strip() == key_fp and prev_slot_fp == key_fp))
        )
        entry = {
            "state": "available",
            "error_code": "none",
            "http_code": 200,
            "reason_code": "",
            "key_fp": key_fp,
            "cooldown_until": 0.0,
            "retry_at_vn": "",
            "updated_at": _vn_str(now),
        }
        self._cache.setdefault("providers", {})[provider_name] = entry
        if key_fp:
            self._cache.setdefault("slot_fingerprints", {})[slot_key] = key_fp
        if already_clean:
            # Avoid pushing redundant no-op GitHub commits on every successful LLM call
            return
        self._persist_update(provider_name, entry, key_fp=key_fp)

    def _persist_update(self, provider_name: str, entry: dict[str, Any], *, key_fp: str = "") -> None:
        if self.store is None:
            return
        now = float(self._clock())
        slot_key = _key_slot_of(provider_name)
        for _ in range(3):
            try:
                cur, tok = self.store.read()
                cur = cur if isinstance(cur, dict) else {}
                provs = dict(cur.get("providers") or {})
                slot_fps = dict(cur.get("slot_fingerprints") or {})
                if key_fp:
                    prev_slot_fp = str(slot_fps.get(slot_key) or "").strip()
                    slot_fps[slot_key] = key_fp
                    # If the key in this slot was replaced, purge stale cooldowns from the old key in the same slot!
                    if prev_slot_fp and prev_slot_fp != key_fp:
                        provs = {
                            k: v for k, v in provs.items()
                            if _key_slot_of(k) != slot_key
                        }
                # Prune expired entries older than 6h (keep auth/permission/404/available fresh)
                clean_provs = {
                    k: v for k, v in provs.items()
                    if isinstance(v, dict) and (
                        float(v.get("cooldown_until") or 0.0) > now - 3600
                        or v.get("state") in ("available", "auth_error", "permission_error")
                    )
                }
                clean_provs[provider_name] = entry
                nxt = {
                    "schema_version": 2,
                    "version": int(cur.get("version") or 0) + 1,
                    "updated_at": _vn_str(now),
                    "slot_fingerprints": slot_fps,
                    "providers": clean_provs,
                }
                self.store.cas_write(nxt, tok, message=f"LLM quota update: {provider_name} -> {entry['error_code']}")
                self._cache = {
                    "providers": clean_provs,
                    "slot_fingerprints": slot_fps,
                    "updated_at": nxt["updated_at"],
                }
                self._last_sync = now
                return
            except Exception:
                continue

    def prune_stale_slots(self, active_slots: set[str]) -> list[str]:
        """Remove unconfigured/retired slot entries (e.g. deleted backup keys) from shared quota state."""
        if not active_slots:
            return []
        if self.store is None:
            provs = self._cache.get("providers") or {}
            removed = [k for k in list(provs.keys()) if _key_slot_of(k) not in active_slots]
            for k in removed:
                provs.pop(k, None)
            fps = self._cache.get("slot_fingerprints") or {}
            for sk in [sk for sk in list(fps.keys()) if sk not in active_slots]:
                fps.pop(sk, None)
            return removed
        now = float(self._clock())
        for _ in range(3):
            try:
                cur, tok = self.store.read()
                cur = cur if isinstance(cur, dict) else {}
                provs = dict(cur.get("providers") or {})
                slot_fps = dict(cur.get("slot_fingerprints") or {})
                removed = [k for k in provs if _key_slot_of(k) not in active_slots]
                removed_fps = [sk for sk in slot_fps if sk not in active_slots]
                if not removed and not removed_fps:
                    return []
                clean_provs = {k: v for k, v in provs.items() if _key_slot_of(k) in active_slots}
                clean_fps = {sk: fp for sk, fp in slot_fps.items() if sk in active_slots}
                nxt = {
                    "schema_version": 2,
                    "version": int(cur.get("version") or 0) + 1,
                    "updated_at": _vn_str(now),
                    "slot_fingerprints": clean_fps,
                    "providers": clean_provs,
                }
                self.store.cas_write(nxt, tok, message=f"Prune stale LLM slots: {', '.join(removed[:4])}")
                self._cache = {"providers": clean_provs, "slot_fingerprints": clean_fps, "updated_at": nxt["updated_at"]}
                self._last_sync = now
                return removed or removed_fps
            except Exception:
                continue
        return []

    def prune_expired(self, now_ts: float | None = None) -> list[str]:
        """Remove expired cooldown entries (0 < cooldown_until <= now) so stale transient records never linger."""
        now = float(now_ts if now_ts is not None else self._clock())
        if self.store is None:
            provs = self._cache.get("providers") or {}
            expired = [
                k for k, v in list(provs.items())
                if isinstance(v, dict) and 0.0 < float(v.get("cooldown_until") or 0.0) <= now
            ]
            for k in expired:
                provs.pop(k, None)
            return expired
        for _ in range(3):
            try:
                cur, tok = self.store.read()
                cur = cur if isinstance(cur, dict) else {}
                provs = dict(cur.get("providers") or {})
                expired = [
                    k for k, v in provs.items()
                    if isinstance(v, dict) and 0.0 < float(v.get("cooldown_until") or 0.0) <= now
                ]
                if not expired:
                    return []
                clean_provs = {k: v for k, v in provs.items() if k not in set(expired)}
                nxt = {
                    "schema_version": 2,
                    "version": int(cur.get("version") or 0) + 1,
                    "updated_at": _vn_str(now),
                    "slot_fingerprints": dict(cur.get("slot_fingerprints") or {}),
                    "providers": clean_provs,
                }
                self.store.cas_write(nxt, tok, message=f"Self-Heal: dọn {len(expired)} mốc chờ AI đã hết hạn")
                self._cache = {
                    "providers": clean_provs,
                    "slot_fingerprints": nxt["slot_fingerprints"],
                    "updated_at": nxt["updated_at"],
                }
                self._last_sync = now
                return expired
            except Exception:
                continue
        return []


def detect_duplicate_key_fps(
    hygiene: list[dict[str, Any]] | None = None,
    slot_fingerprints: dict[str, str] | None = None,
) -> list[dict[str, Any]]:
    """Detect distinct Gemini secret slots sharing the exact same key fingerprint (wasting redundancy)."""
    by_fp: dict[str, list[str]] = {}
    for h in (hygiene or []):
        if not isinstance(h, dict) or not h.get("enabled", True):
            continue
        fp = str(h.get("key_fp") or "").strip()
        sl = str(h.get("slot") or "").strip()
        if fp and sl and sl not in by_fp.get(fp, []):
            by_fp.setdefault(fp, []).append(sl)
        for de in (h.get("duplicate_envs") or []):
            de_s = str(de or "").strip()
            if fp and de_s and de_s not in by_fp.get(fp, []):
                by_fp.setdefault(fp, []).append(de_s)
    for sl, fp in (slot_fingerprints or {}).items():
        fp_s, sl_s = str(fp or "").strip(), str(sl or "").strip()
        if fp_s and sl_s and sl_s not in by_fp.get(fp_s, []):
            by_fp.setdefault(fp_s, []).append(sl_s)
    return [
        {"key_fp": fp, "slots": sorted(slots)}
        for fp, slots in sorted(by_fp.items())
        if len(slots) >= 2
    ]


# Strongest free-tier Gemini models in strict descending intelligence order (Dec 2026).
# Both servers always start at the top (gemini-helium) and only step down inside Gemini Free Tier
# when a tier is blocked (403/404) or its daily quota (429 RPD) is exhausted — never on transient 503/format_error,
# and never switching away from Gemini to non-Gemini providers in production.
PRODUCTION_MODEL = "gemini-helium"
PRODUCTION_MODEL_LADDER: tuple[str, ...] = (
    "gemini-helium",
    "gemini-4-hydrogen",
    "gemini-3.8-flash",
    "gemini-3.6-flash",
    "gemini-3.5-flash-lite",
)
ALLOWED_PRODUCTION_MODELS: frozenset[str] = frozenset(PRODUCTION_MODEL_LADDER)


class FreeLLMRouter:
    """Zero-cost multi-provider router with stable key order, fingerprint-isolated state, and exact error diagnostics."""

    def __init__(
        self,
        quota_store: SharedQuotaCoordinator | None = None,
        *,
        sleep_fn=time.sleep,
        clock=time.time,
        server_id: str | None = None,
    ) -> None:
        _load_dotenv()
        self.server_id = str(server_id if server_id is not None else os.environ.get("AKAME_SERVER_ID", "")).strip().lower()
        # Isolated per-server primary keys:
        # - Máy 1 (s1): GEMINI_API_KEY (#k1) primary, never consumes Máy 2's dedicated key
        # - Máy 2 (s2): GEMINI_API_KEY_S2 (#s2) primary when set, followed by backups + GEMINI_API_KEY (#k1) fallback
        # - Self-Heal / general (unset): probes both #k1 and #s2 plus backups cleanly
        self.disabled_gemini_slots = _load_disabled_gemini_slots()
        if self.server_id == "s2":
            gem_envs = (
                "GEMINI_API_KEY_S2",
                "GEMINI_BACKUP_KEY_1",
                "GEMINI_BACKUP_KEY_2",
                "GEMINI_BACKUP_KEY_3",
                "GEMINI_API_KEYS",
                "GEMINI_API_KEY",
                "GOOGLE_API_KEY",
            )
        elif self.server_id == "s1":
            gem_envs = (
                "GEMINI_API_KEY",
                "GEMINI_BACKUP_KEY_1",
                "GEMINI_BACKUP_KEY_2",
                "GEMINI_BACKUP_KEY_3",
                "GEMINI_API_KEYS",
                "GOOGLE_API_KEY",
            )
        else:
            gem_envs = (
                "GEMINI_API_KEY",
                "GEMINI_API_KEY_S2",
                "GEMINI_BACKUP_KEY_1",
                "GEMINI_BACKUP_KEY_2",
                "GEMINI_BACKUP_KEY_3",
                "GEMINI_API_KEYS",
                "GOOGLE_API_KEY",
            )
        self.gemini_keys, gem_hyg = _split_keys_with_hygiene(
            "gemini",
            *gem_envs,
            disabled_envs=self.disabled_gemini_slots,
        )
        enabled_gem_hyg = [h for h in gem_hyg if h.get("enabled")]
        self.gemini_key_slots: list[tuple[str, str]] = [
            (str(h["slot"]).split("#", 1)[1] if "#" in str(h.get("slot") or "") else f"k{i+1}", k)
            for i, (k, h) in enumerate(zip(self.gemini_keys, enabled_gem_hyg))
        ]
        self.groq_keys, groq_hyg = _split_keys_with_hygiene("groq", "GROQ_API_KEY", "GROQ_API_KEYS")
        self.cerebras_keys, cer_hyg = _split_keys_with_hygiene("cerebras", "CEREBRAS_API_KEY", "CEREBRAS_API_KEYS")
        self.openrouter_keys, or_hyg = _split_keys_with_hygiene("openrouter", "OPENROUTER_API_KEY", "OPENROUTER_API_KEYS")
        self.key_hygiene: list[dict[str, Any]] = gem_hyg + groq_hyg + or_hyg + cer_hyg
        self.ollama_url = os.environ.get("OLLAMA_URL", "http://127.0.0.1:11434").rstrip("/")
        self.ollama_model = os.environ.get("OLLAMA_MODEL", "qwen2.5:14b")
        self.ollama_vision_model = os.environ.get("OLLAMA_VISION_MODEL", "qwen2.5vl:7b")
        self._dead_providers: set[str] = set()
        self._verified_vision = ""
        self.quota = quota_store or SharedQuotaCoordinator.default()
        self._sleep = sleep_fn
        self._clock = clock
        self._metrics: dict[str, Any] = self._empty_metrics()
        self._overload_waits = 0
        self._overload_seconds = 0.0
        self.render_recovery = False
        self.render_worker = ""
        self.overload_report = None
        self.render_time_left = None

    def wait_for_short_overload(self, deadline, breakdown, report=None, *, retry_index=0):
        """Respect server deadlines, stagger runners and reserve time for checkpoints."""
        if not breakdown or set(breakdown) - {"overloaded_503", "overloaded", "timeout_error"}:
            return False
        dl = float(deadline or 0.0)
        if dl <= 0.0:
            return False
        remaining = dl - self._clock()
        cloud = self.render_recovery and self.render_worker in ("s1", "s2")
        max_rem = 125 if self.render_recovery else 92
        # If an earlier cooled key already expired while another key's slow 503 HTTP call was in flight
        # (remaining <= 0, e.g. -6s), DO NOT abort the runner — wait briefly and retry the now-ready key!
        if not -max_rem <= remaining <= max_rem:
            return False
        if self._overload_waits >= (24 if cloud else 8 if self.render_recovery else 4):
            return False
        backoff = (0, 90, 135, 200)[min(3, max(0, retry_index))] if self.render_recovery else 0
        offset = 18 if cloud and self.render_worker == "s2" else 0
        delay = max(max(0.0, remaining), backoff) + offset + random.uniform(.5, 2.5)
        if self._overload_seconds + delay > (1800 if cloud else 600):
            return False
        if self.render_time_left and self.render_time_left() < delay + 180:
            return False
        self._overload_waits += 1
        self._overload_seconds += delay
        msg = f"Gemini đang quá tải (503). Chờ {delay:.0f} giây rồi thử lại một lần trên cùng model."
        report = report or self.overload_report
        if report:
            report(msg)
        else:
            print(f"[LLM] {msg}", flush=True)
        self._sleep(delay)
        self.quota.read_state(force=True)
        return True

    @staticmethod
    def _empty_metrics() -> dict[str, Any]:
        return {
            "api_calls": 0,
            "api_successes": 0,
            "api_failures": 0,
            "prompt_chars": 0,
            "image_count": 0,
            "image_bytes": 0,
            "response_chars": 0,
            "providers_used": {},
        }

    def reset_episode_metrics(self) -> None:
        self._metrics = self._empty_metrics()

    def get_episode_metrics(self) -> dict[str, Any]:
        return {
            **self._metrics,
            "providers_used": dict(self._metrics.get("providers_used") or {}),
        }

    def _ollama_alive(self) -> bool:
        try:
            with urllib.request.urlopen(f"{self.ollama_url}/api/tags", timeout=2) as r:
                return r.status == 200
        except Exception:
            return False

    def configured_provider_names(self) -> list[str]:
        out: list[str] = []
        if self.gemini_keys:
            out.append("gemini")
        if self.groq_keys:
            out.append("groq")
        if self.openrouter_keys:
            out.append("openrouter")
        if self.cerebras_keys:
            out.append("cerebras (chỉ text)")
        if self._ollama_alive():
            out.append("ollama")
        return out

    def status(self) -> dict[str, Any]:
        provs = self.configured_provider_names()
        configured = bool(self.gemini_keys)
        return {
            "gemini_free_keys": len(self.gemini_keys),
            "groq_free_keys": len(self.groq_keys),
            "cerebras_free_keys": len(self.cerebras_keys),
            "openrouter_free_keys": len(self.openrouter_keys),
            "ollama_local_alive": "ollama" in provs,
            "providers": ["gemini"] if configured else [],
            "production_model": PRODUCTION_MODEL,
            "diagnostic_providers": provs,
            "key_hygiene": list(self.key_hygiene),
            "configured": configured,
            "state": "configured_unverified" if configured else "unconfigured",
            "ready": configured,  # Backward-compat flag; callers should prefer probe_health()!
        }

    def discover_gemini_models(self, key: str) -> dict[str, Any]:
        """Safe live query of `/v1beta/models` (returns redacted HTTP status + model names, zero secrets)."""
        if not key:
            return {"ok": False, "http_status": 0, "models": [], "error_code": "unconfigured"}
        req = urllib.request.Request(
            "https://generativelanguage.googleapis.com/v1beta/models?pageSize=200",
            headers={"x-goog-api-key": key},
            method="GET",
        )
        try:
            with urllib.request.urlopen(req, timeout=15) as resp:
                data = json.loads(resp.read().decode("utf-8"))
                models = [
                    str(m.get("name") or "").replace("models/", "")
                    for m in (data.get("models") or [])
                    if isinstance(m, dict) and "generateContent" in (m.get("supportedGenerationMethods") or [])
                ]
                return {"ok": True, "http_status": int(getattr(resp, "status", 200) or 200), "models": models, "error_code": "none"}
        except urllib.error.HTTPError as exc:
            raw = exc.read(16384).decode("utf-8", errors="replace")
            cls = classify_http_error(exc.code, exc.headers, raw)
            return {
                "ok": False,
                "http_status": exc.code,
                "models": [],
                "error_code": cls["error_code"],
                "reason_code": cls["reason_code"],
            }
        except Exception as exc:
            return {"ok": False, "http_status": 0, "models": [], "error_code": type(exc).__name__}

    def probe_health(
        self,
        *,
        live_probe: bool = True,
        need_vision: bool = True,
        diagnostics: bool = False,
        probe_all_slots: bool = False,
    ) -> dict[str, Any]:
        """Truthful per-key & per-model health probe using synthetic image + Vietnamese JSON.

        CRITICAL: A live 401/403 authentication/permission failure on a key is NEVER masked
        behind a stale 429 cooldown from earlier hours!
        """
        st = self.status()
        now = float(self._clock())
        if not st["configured"]:
            return {
                "state": "unconfigured",
                "configured": False,
                "available": False,
                "providers": [],
                "key_hygiene": st["key_hygiene"],
                "key_states": {},
                "model_states": {},
                "error_breakdown": {},
                "quota_scope": "",
                "retry_at_ts": 0.0,
                "retry_at_vn": "",
                "detail": "Chưa cấu hình khóa Gemini cho sản xuất.",
            }

        if diagnostics:
            chain = self._build_chain(need_vision=need_vision, high_iq=False)
            if not chain:
                return {
                    "state": "unconfigured",
                    "configured": True,
                    "available": False,
                    "providers": st["providers"],
                    "key_hygiene": st["key_hygiene"],
                    "key_states": {},
                    "model_states": {},
                    "error_breakdown": {},
                    "quota_scope": "",
                    "retry_at_ts": 0.0,
                    "retry_at_vn": "",
                    "detail": "Cần khóa Gemini cho model sản xuất. Máy sẽ không chuyển sang model khác.",
                }
            return self._probe_chain(
                chain, st=st, now=now, live_probe=live_probe, need_vision=need_vision, probe_all_slots=probe_all_slots
            )

        tiers = self._production_model_tiers(need_vision)
        if not tiers:
            return {
                "state": "unconfigured",
                "configured": True,
                "available": False,
                "providers": st["providers"],
                "key_hygiene": st["key_hygiene"],
                "key_states": {},
                "model_states": {},
                "error_breakdown": {},
                "quota_scope": "",
                "retry_at_ts": 0.0,
                "retry_at_vn": "",
                "detail": "Cần khóa Gemini cho model sản xuất. Máy sẽ không chuyển sang model khác.",
            }

        last_res: dict[str, Any] | None = None
        merged_model_states: dict[str, Any] = {}
        merged_key_states: dict[str, Any] = {}
        for tier_idx, (_tier_model, chain) in enumerate(tiers):
            res = self._probe_chain(
                chain, st=st, now=now, live_probe=live_probe, need_vision=need_vision, probe_all_slots=probe_all_slots
            )
            merged_model_states.update(res.get("model_states") or {})
            for sk, kv in (res.get("key_states") or {}).items():
                cur_k = merged_key_states.setdefault(
                    sk, {"slot": sk, "key_fp": kv.get("key_fp", ""), "state": kv.get("state", "untested"), "models": {}}
                )
                cur_k["models"].update(kv.get("models") or {})
                if kv.get("state") == "available" or cur_k.get("state") != "available":
                    cur_k["state"] = kv.get("state", cur_k["state"])
            last_res = res
            if res.get("available"):
                # When probing all slots (e.g. Self-Heal checking both Máy 1 #k1 and Máy 2 #s2),
                # if another slot only hit model-level 403/404/429-RPD on this top tier, check next tiers for that slot.
                if probe_all_slots and tier_idx + 1 < len(tiers):
                    pending_slots = {
                        sk for sk, kv in merged_key_states.items()
                        if kv.get("state") != "available"
                        and kv.get("models")
                        and all(
                            m.get("error_code") in ("model_404", "permission_403", "quota_rpd_429")
                            for m in kv["models"].values()
                        )
                    }
                    for _nx_model, nx_chain in tiers[tier_idx + 1:]:
                        if not pending_slots:
                            break
                        sub_chain = [e for e in nx_chain if _key_slot_of(e["name"]) in pending_slots]
                        if not sub_chain:
                            continue
                        sub_res = self._probe_chain(
                            sub_chain, st=st, now=now, live_probe=live_probe, need_vision=need_vision, probe_all_slots=True
                        )
                        merged_model_states.update(sub_res.get("model_states") or {})
                        for sk, kv in (sub_res.get("key_states") or {}).items():
                            cur_k = merged_key_states.setdefault(
                                sk, {"slot": sk, "key_fp": kv.get("key_fp", ""), "state": kv.get("state", "untested"), "models": {}}
                            )
                            cur_k["models"].update(kv.get("models") or {})
                            if kv.get("state") == "available":
                                cur_k["state"] = "available"
                                pending_slots.discard(sk)
                            elif not all(
                                m.get("error_code") in ("model_404", "permission_403", "quota_rpd_429")
                                for m in (kv.get("models") or {}).values()
                            ):
                                cur_k["state"] = kv.get("state", cur_k["state"])
                                pending_slots.discard(sk)
                res["model_states"] = merged_model_states
                res["key_states"] = merged_key_states
                res["server_readiness"] = _compute_server_readiness(merged_key_states)
                return res
            eb = res.get("error_breakdown") or {}
            pure_block = bool(eb) and set(eb).issubset({"model_404", "permission_403", "quota_rpd_429"})
            mixed_rpd_overload = (
                bool(eb.get("quota_rpd_429"))
                and set(eb).issubset({"model_404", "permission_403", "quota_rpd_429", "overloaded_503", "overloaded", "timeout_error", "network_error"})
            )
            can_step_down = (
                tier_idx + 1 < len(tiers)
                and (pure_block or mixed_rpd_overload)
                and res.get("state") in ("model_404", "permission_error", "quota_exhausted")
            )
            if not can_step_down:
                res["model_states"] = merged_model_states
                res["key_states"] = merged_key_states
                res["server_readiness"] = _compute_server_readiness(merged_key_states)
                return res
        assert last_res is not None
        last_res["model_states"] = merged_model_states
        last_res["key_states"] = merged_key_states
        last_res["server_readiness"] = _compute_server_readiness(merged_key_states)
        return last_res

    def _probe_chain(
        self,
        chain: list[dict[str, Any]],
        *,
        st: dict[str, Any],
        now: float,
        live_probe: bool,
        need_vision: bool,
        probe_all_slots: bool,
    ) -> dict[str, Any]:
        # Check shared cooldowns per (provider_name, key_fp) across all eligible entries
        self.quota.read_state(force=True)
        active_chain: list[dict[str, Any]] = []
        cooldown_records: list[dict[str, Any]] = []
        model_states: dict[str, Any] = {}
        key_states: dict[str, Any] = {}
        breakdown: dict[str, int] = {}

        for entry in chain:
            name = entry["name"]
            kfp = str(entry.get("key_fp") or "")
            slot = _key_slot_of(name)
            key_states.setdefault(slot, {"slot": slot, "key_fp": kfp, "state": "untested", "models": {}})
            cooled, until, reason = self.quota.is_cooled_down(name, key_fp=kfp)
            if cooled:
                q_ent = self.quota.get_entry(name, key_fp=kfp) or {}
                rec = {
                    "name": name,
                    "slot": slot,
                    "key_fp": kfp,
                    "error_code": reason,
                    "state": str(q_ent.get("state") or ("overloaded" if "503" in reason or reason == "overloaded" else "quota_exhausted")),
                    "http_code": int(q_ent.get("http_code") or (503 if "503" in reason else 429)),
                    "until": until,
                    "retry_at_vn": _vn_str(until),
                    "stale_cached": True,
                }
                cooldown_records.append(rec)
                model_states[name] = {
                    "state": rec["state"],
                    "error_code": reason,
                    "http_code": rec["http_code"],
                    "retry_at_ts": round(float(until), 1) if until > 0 else 0.0,
                    "retry_at_vn": rec["retry_at_vn"],
                    "source": "shared_cooldown",
                }
                key_states[slot]["models"][name] = model_states[name]
                breakdown[reason] = breakdown.get(reason, 0) + 1
            else:
                active_chain.append(entry)

        if not active_chain and cooldown_records:
            out_cd = self._summarize_outage(
                st=st,
                now=now,
                cooldown_records=cooldown_records,
                live_errors=[],
                live_records=[],
                model_states=model_states,
                key_states=key_states,
                breakdown=breakdown,
            )
            out_cd["server_readiness"] = _compute_server_readiness(out_cd.get("key_states") or key_states)
            return out_cd

        if not live_probe:
            return {
                "state": "configured_unverified",
                "configured": True,
                "available": False,
                "providers": st["providers"],
                "key_hygiene": st["key_hygiene"],
                "key_states": key_states,
                "model_states": model_states,
                "error_breakdown": breakdown,
                "quota_scope": "",
                "retry_at_ts": 0.0,
                "retry_at_vn": "",
                "detail": "Đã cấu hình khóa AI nhưng chưa xác minh trạng thái trực tiếp.",
            }

        # Give distinct providers AND distinct key slots first chance before extra models on the same key!
        primary, secondary, remaining = [], [], []
        seen_family: set[str] = set()
        seen_slot: set[str] = set()
        for entry in active_chain:
            fam = entry["name"].split(":", 1)[0]
            slot = _key_slot_of(entry["name"])
            if fam not in seen_family:
                primary.append(entry)
                seen_family.add(fam)
                seen_slot.add(slot)
            elif slot not in seen_slot:
                secondary.append(entry)
                seen_slot.add(slot)
            else:
                remaining.append(entry)

        live_errors: list[str] = []
        live_records: list[dict[str, Any]] = []
        first_ok: tuple[str, str] | None = None
        verified_slots: set[str] = set()
        for entry in primary + secondary + remaining:
            name = entry["name"]
            kfp = str(entry.get("key_fp") or "")
            slot = _key_slot_of(name)
            if probe_all_slots and slot in verified_slots:
                continue
            try:
                probe_ok = _probe_response(entry, need_vision)
                if not probe_ok and probe_all_slots:
                    probe_ok = _probe_response(entry, need_vision)
                if probe_ok:
                    if need_vision and not self._verified_vision:
                        self._verified_vision = name
                    self.quota.record_success(name, key_fp=kfp)
                    model_states[name] = {"state": "available", "error_code": "none", "http_code": 200, "source": "live_probe"}
                    key_states[slot]["models"][name] = model_states[name]
                    key_states[slot]["state"] = "available"
                    verified_slots.add(slot)
                    if first_ok is None:
                        first_ok = (name, slot)
                    if not probe_all_slots:
                        return {
                            "state": "available",
                            "configured": True,
                            "available": True,
                            "providers": st["providers"],
                            "verified_provider": name,
                            "verified_slot": slot,
                            "key_hygiene": st["key_hygiene"],
                            "key_states": key_states,
                            "model_states": model_states,
                            "server_readiness": _compute_server_readiness(key_states),
                            "error_breakdown": breakdown,
                            "quota_scope": "",
                            "retry_at_ts": 0.0,
                            "retry_at_vn": "",
                            "detail": (
                                f"{name} đã đọc đúng ảnh thử và trả JSON tiếng Việt."
                                if need_vision else f"{name} đã trả đúng JSON chữ."
                            ),
                        }
                    continue
                live_errors.append(f"{name} trả sai kết quả kiểm tra JSON")
                breakdown["format_error"] = breakdown.get("format_error", 0) + 1
                rec = {"name": name, "slot": slot, "key_fp": kfp, "state": "format_error", "error_code": "format_error", "http_code": 200, "reason_code": "WRONG_VISION_JSON", "until": 0.0}
                live_records.append(rec)
                model_states[name] = {"state": "format_error", "error_code": "format_error", "http_code": 200, "reason_code": "WRONG_VISION_JSON", "source": "live_probe"}
                key_states[slot]["models"][name] = model_states[name]
            except urllib.error.HTTPError as exc:
                raw = exc.read(16384).decode("utf-8", errors="replace")
                cls = classify_http_error(exc.code, exc.headers, raw)
                ec = cls["error_code"]
                rc = cls["reason_code"]
                breakdown[ec] = breakdown.get(ec, 0) + 1
                tag = f"{name}: HTTP {exc.code}" + (f" ({rc})" if rc and rc != f"HTTP_{exc.code}" else "")
                live_errors.append(tag)
                until = 0.0
                if ec in ("auth_401", "permission_403"):
                    self._dead_providers.add(name)
                    self.quota.record_failure(name, state=cls["state"], error_code=ec, cooldown_sec=0.0, http_code=exc.code, reason_code=rc, key_fp=kfp)
                elif ec == "model_404":
                    self._dead_providers.add(name)
                    until = self.quota.record_failure(name, state="model_404", error_code="model_404", cooldown_sec=cls["cooldown_sec"], http_code=404, reason_code=rc, key_fp=kfp)
                elif ec in ("quota_rpm_429", "quota_rpd_429"):
                    until = self.quota.record_failure(name, state="quota_exhausted", error_code=ec, cooldown_sec=cls["cooldown_sec"], http_code=429, reason_code=rc, key_fp=kfp)
                elif ec == "overloaded_503":
                    until = self.quota.record_failure(name, state="overloaded", error_code="overloaded_503", cooldown_sec=cls["cooldown_sec"], http_code=exc.code, reason_code=rc, key_fp=kfp)
                rec = {
                    "name": name,
                    "slot": slot,
                    "key_fp": kfp,
                    "state": cls["state"],
                    "error_code": ec,
                    "http_code": exc.code,
                    "reason_code": rc,
                    "quota_scope": cls["quota_scope"],
                    "until": until,
                    "retry_at_vn": _vn_str(until) if until > 0 else "",
                }
                live_records.append(rec)
                model_states[name] = {
                    "state": cls["state"],
                    "error_code": ec,
                    "http_code": exc.code,
                    "reason_code": rc,
                    "retry_at_ts": round(float(until), 1) if until > 0 else 0.0,
                    "retry_at_vn": rec["retry_at_vn"],
                    "source": "live_probe",
                }
                key_states[slot]["models"][name] = model_states[name]
            except Exception as exc:
                err_name = type(exc).__name__
                ec = "format_error" if isinstance(exc, (ValueError, json.JSONDecodeError)) else "network_error"
                breakdown[ec] = breakdown.get(ec, 0) + 1
                live_errors.append(f"{name}: {err_name}")
                rec = {"name": name, "slot": slot, "key_fp": kfp, "state": ec, "error_code": ec, "http_code": 0, "reason_code": err_name, "until": 0.0}
                live_records.append(rec)
                model_states[name] = {"state": ec, "error_code": ec, "http_code": 0, "reason_code": err_name, "source": "live_probe"}
                key_states[slot]["models"][name] = model_states[name]

        if first_ok is not None:
            ok_name, ok_slot = first_ok
            # Update final per-key states for any slots that did NOT succeed
            for slot_id, ks in key_states.items():
                if ks.get("state") == "available":
                    continue
                mods = list((ks.get("models") or {}).values())
                if any(m.get("state") == "auth_error" for m in mods):
                    ks["state"] = "auth_error"
                elif any(m.get("state") == "permission_error" for m in mods):
                    ks["state"] = "permission_error"
                elif any(m.get("state") == "overloaded" for m in mods):
                    ks["state"] = "overloaded"
                elif any(m.get("state") == "quota_exhausted" for m in mods):
                    ks["state"] = "quota_exhausted"
                elif any(m.get("state") == "format_error" for m in mods):
                    ks["state"] = "format_error"
            ok_list = ", ".join(sorted(verified_slots))
            detail = (
                f"{ok_name} đã đọc đúng ảnh thử và trả JSON tiếng Việt (khe sẵn sàng: {ok_list})."
                if need_vision else f"{ok_name} đã trả đúng JSON chữ (khe sẵn sàng: {ok_list})."
            )
            if live_errors:
                detail += " · Khe khác cần chú ý: " + "; ".join(live_errors[:2])
            return {
                "state": "available",
                "configured": True,
                "available": True,
                "providers": st["providers"],
                "verified_provider": ok_name,
                "verified_slot": ok_slot,
                "key_hygiene": st["key_hygiene"],
                "key_states": key_states,
                "model_states": model_states,
                "server_readiness": _compute_server_readiness(key_states),
                "error_breakdown": breakdown,
                "quota_scope": "",
                "retry_at_ts": 0.0,
                "retry_at_vn": "",
                "detail": detail,
            }

        outage = self._summarize_outage(
            st=st,
            now=now,
            cooldown_records=cooldown_records,
            live_errors=live_errors,
            live_records=live_records,
            model_states=model_states,
            key_states=key_states,
            breakdown=breakdown,
        )
        outage["server_readiness"] = _compute_server_readiness(outage.get("key_states") or key_states)
        return outage

    def _summarize_outage(
        self,
        *,
        st: dict[str, Any],
        now: float,
        cooldown_records: list[dict[str, Any]],
        live_errors: list[str],
        live_records: list[dict[str, Any]],
        model_states: dict[str, Any],
        key_states: dict[str, Any],
        breakdown: dict[str, int],
    ) -> dict[str, Any]:
        """Compute truthful per-key & overall status — NEVER letting stale 429s mask live 401/403 auth errors!"""
        # 1. Summarize each key slot independently
        for slot, ks in key_states.items():
            mods = list((ks.get("models") or {}).values())
            live_mods = [m for m in mods if m.get("source") == "live_probe"]
            if any(m.get("error_code") == "auth_401" for m in live_mods):
                ks["state"] = "auth_error"
            elif any(m.get("error_code") == "permission_403" for m in live_mods):
                ks["state"] = "permission_error"
            elif any(m.get("state") == "available" for m in mods):
                ks["state"] = "available"
            elif any("429" in str(m.get("error_code") or "") or m.get("state") == "quota_exhausted" for m in mods):
                ks["state"] = "quota_exhausted"
            elif any("503" in str(m.get("error_code") or "") or m.get("state") == "overloaded" for m in mods):
                ks["state"] = "overloaded"
            elif any(m.get("error_code") == "model_404" for m in mods):
                ks["state"] = "model_404"
            elif any(m.get("error_code") == "format_error" for m in mods):
                ks["state"] = "format_error"
            else:
                ks["state"] = "configured_unverified"

        live_auth_slots = {r["slot"] for r in live_records if r["error_code"] == "auth_401"}
        live_perm_slots = {r["slot"] for r in live_records if r["error_code"] == "permission_403"}
        # Exclude stale cooldowns belonging to a slot whose LIVE probe just returned 401/403!
        superseded_slots = live_auth_slots | live_perm_slots
        eff_cooldowns = [c for c in cooldown_records if c["slot"] not in superseded_slots]
        eff_retry_recs = [
            r for r in (eff_cooldowns + live_records)
            if r.get("error_code") in ("quota_rpm_429", "quota_rpd_429", "quota_exhausted", "overloaded_503", "overloaded")
        ]

        last_err = " · ".join(live_errors)
        stale_note = ""
        superseded_cd = [c for c in cooldown_records if c["slot"] in superseded_slots]
        if superseded_cd:
            stale_note = f" (đã tách riêng {len(superseded_cd)} trạng thái 429 cũ của cùng khóa để không che lỗi xác thực hiện tại)"

        # Priority 1: Live 401 auth error when no OTHER healthy/retryable key exists -> alert IMMEDIATELY (no waiting until 14:59!)
        if live_auth_slots and not eff_retry_recs:
            return {
                "state": "auth_error",
                "configured": True,
                "available": False,
                "providers": st["providers"],
                "key_hygiene": st["key_hygiene"],
                "key_states": key_states,
                "model_states": model_states,
                "error_breakdown": breakdown,
                "quota_scope": "",
                "retry_at_ts": 0.0,
                "retry_at_vn": "",
                "detail": f"Lỗi xác thực khóa AI (HTTP 401) — cần kiểm tra/cập nhật secret ngay, không chờ hẹn mức cũ{stale_note}. {last_err}",
            }
        # Priority 2: Live 403 permission error when no other retryable key exists
        if live_perm_slots and not eff_retry_recs:
            return {
                "state": "permission_error",
                "configured": True,
                "available": False,
                "providers": st["providers"],
                "key_hygiene": st["key_hygiene"],
                "key_states": key_states,
                "model_states": model_states,
                "error_breakdown": breakdown,
                "quota_scope": "",
                "retry_at_ts": 0.0,
                "retry_at_vn": "",
                "detail": f"Khóa AI bị từ chối quyền hoặc giới hạn truy cập (HTTP 403) — cần kiểm tra quyền/dự án API ngay{stale_note}. {last_err}",
            }

        # Priority 3: Real active 429 / 503 on non-broken keys (still mention any auth error on another slot!)
        if eff_retry_recs:
            saw_429_rpm = any(r.get("error_code") == "quota_rpm_429" for r in eff_retry_recs)
            saw_429_rpd = any(r.get("error_code") == "quota_rpd_429" for r in eff_retry_recs)
            saw_429 = saw_429_rpm or saw_429_rpd or any(r.get("state") == "quota_exhausted" or r.get("error_code") == "quota_exhausted" for r in eff_retry_recs)
            saw_503 = any(r.get("error_code") == "overloaded_503" or r.get("state") == "overloaded" for r in eff_retry_recs)
            q_scope = "rpd" if (saw_429_rpd and not saw_429_rpm) else ("mixed" if (saw_429_rpd and saw_429_rpm) else ("rpm" if saw_429 else ""))
            st_code = "overloaded" if (saw_503 and not saw_429) else "quota_exhausted"
            rt_candidates = [float(r["until"]) for r in eff_retry_recs if float(r.get("until") or 0.0) > now]
            rt = min(rt_candidates) if rt_candidates else (now + (DEFAULT_503_COOLDOWN_SEC if st_code == "overloaded" else DEFAULT_429_COOLDOWN_SEC))
            if saw_429 and saw_503:
                headline = "AI chạm hạn mức (429) và quá tải (503)"
            elif saw_503:
                headline = "Dịch vụ AI đang quá tải (503)"
            elif q_scope == "rpd":
                headline = "AI hết hạn mức theo ngày (429 RPD)"
            elif q_scope == "rpm":
                headline = "AI chạm hạn mức theo phút (429 RPM)"
            else:
                headline = "AI chạm hạn mức (429)"
            auth_note = f" · Lưu ý: khóa {', '.join(sorted(live_auth_slots | live_perm_slots))} lỗi xác thực/quyền." if superseded_slots else ""
            detail = f"{headline} — sớm nhất có thể thử lại sau {_vn_str(rt)}.{auth_note}" + (f" {last_err}" if last_err else "")
            return {
                "state": st_code,
                "configured": True,
                "available": False,
                "providers": st["providers"],
                "key_hygiene": st["key_hygiene"],
                "key_states": key_states,
                "model_states": model_states,
                "error_breakdown": breakdown,
                "quota_scope": q_scope,
                "retry_at_ts": rt,
                "retry_at_vn": _vn_str(rt),
                "detail": detail.strip(),
            }

        if breakdown.get("model_404") and not breakdown.get("format_error"):
            return {
                "state": "model_404",
                "configured": True,
                "available": False,
                "providers": st["providers"],
                "key_hygiene": st["key_hygiene"],
                "key_states": key_states,
                "model_states": model_states,
                "error_breakdown": breakdown,
                "quota_scope": "",
                "retry_at_ts": 0.0,
                "retry_at_vn": "",
                "detail": f"Các model đã thử trả HTTP 404 (đã ngừng hỗ trợ): {last_err}",
            }

        if breakdown.get("format_error"):
            return {
                "state": "format_error",
                "configured": True,
                "available": False,
                "providers": st["providers"],
                "key_hygiene": st["key_hygiene"],
                "key_states": key_states,
                "model_states": model_states,
                "error_breakdown": breakdown,
                "quota_scope": "",
                "retry_at_ts": 0.0,
                "retry_at_vn": "",
                "detail": f"Nguồn AI phản hồi sai định dạng JSON/ảnh thử: {last_err}",
            }

        return {
            "state": "configured_unverified",
            "configured": True,
            "available": False,
            "providers": st["providers"],
            "key_hygiene": st["key_hygiene"],
            "key_states": key_states,
            "model_states": model_states,
            "error_breakdown": breakdown,
            "quota_scope": "",
            "retry_at_ts": 0.0,
            "retry_at_vn": "",
            "detail": f"Đã cấu hình AI nhưng chưa xác minh được phản hồi trực tiếp ({last_err or 'lỗi mạng tạm'}).",
        }

    def _call_gemini(
        self, key: str, model: str, system: str, prompt: str, images: list[Path], want_json: bool, timeout: int = 120
    ) -> str:
        low_m = model.lower()
        is_gemma4 = low_m.startswith("gemma-4")
        no_temp = any(low_m.startswith(p) for p in _NO_TEMP_PREFIXES)
        is_thinking_tier = any(low_m.startswith(p) for p in ("gemini-helium", "gemini-4-", "gemini-3.8", "gemini-3.6"))

        def _build(simplified: bool = False) -> dict[str, Any]:
            parts: list[dict[str, Any]] = []
            for img in images:
                mime, b64 = _b64_image(img)
                parts.append({"inlineData": {"mimeType": mime, "data": b64}})
            user_txt = f"{system}\n\n{prompt}" if (simplified and system) else prompt
            parts.append({"text": user_txt})
            gen_cfg: dict[str, Any] = {}
            if not no_temp and not simplified:
                gen_cfg["temperature"] = 0.65
            if want_json and not simplified:
                gen_cfg["responseMimeType"] = "application/json"
            if is_gemma4 and not simplified:
                gen_cfg["thinkingConfig"] = {"thinkingLevel": "MINIMAL"}
            elif is_thinking_tier and not simplified:
                # Gemini Helium & Gemini 4 default to HIGH thinking; use LOW for fast 30s probes and MEDIUM for
                # high-intelligence production calls + 32K output cap so thinking tokens never truncate JSON.
                gen_cfg["thinkingConfig"] = {"thinkingLevel": "LOW" if int(timeout) <= 45 else "MEDIUM"}
                if want_json:
                    gen_cfg["maxOutputTokens"] = 32768
            body: dict[str, Any] = {"contents": [{"role": "user", "parts": parts}]}
            if gen_cfg:
                body["generationConfig"] = gen_cfg
            if system and not simplified:
                body["systemInstruction"] = {"role": "system", "parts": [{"text": system}]}
            return body

        url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
        try:
            res = _http_json(url, _build(simplified=False), headers={"x-goog-api-key": key}, timeout=timeout)
        except urllib.error.HTTPError as exc:
            if exc.code == 400 and (is_gemma4 or no_temp):
                res = _http_json(url, _build(simplified=True), headers={"x-goog-api-key": key}, timeout=timeout)
            else:
                raise
        cands = res.get("candidates") or []
        if not cands or not isinstance(cands[0], dict):
            raise ValueError("Gemini không trả candidates hợp lệ")
        if want_json and cands[0].get("finishReason") == "MAX_TOKENS":
            raise ValueError("JSON vượt giới hạn đầu ra, chưa nhận đủ dữ liệu.")
        out_parts = (cands[0].get("content") or {}).get("parts") or []
        text = "".join(str(p.get("text") or "") for p in out_parts if isinstance(p, dict) and "text" in p and not p.get("thought"))
        if not text and out_parts and isinstance(out_parts[-1], dict):
            text = str(out_parts[-1].get("text") or "")
        text = _strip_thought_blocks(text)
        if not text:
            raise ValueError("Phản hồi Gemini rỗng")
        return text

    def _call_openai_compat(
        self,
        base_url: str,
        api_key: str,
        model: str,
        system: str,
        prompt: str,
        images: list[Path],
        want_json: bool,
        extra_headers: dict[str, str] | None = None,
        timeout: int = 120,
    ) -> str:
        messages: list[dict[str, Any]] = []
        if system:
            messages.append({"role": "system", "content": system})
        if images:
            content: list[dict[str, Any]] = [{"type": "text", "text": prompt}]
            for img in images:
                mime, b64 = _b64_image(img)
                content.append({"type": "image_url", "image_url": {"url": f"data:{mime};base64,{b64}"}})
            messages.append({"role": "user", "content": content})
        else:
            messages.append({"role": "user", "content": prompt})
        body: dict[str, Any] = {"model": model, "messages": messages, "temperature": 0.65}
        if want_json:
            body["response_format"] = {"type": "json_object"}
        headers = {"Authorization": f"Bearer {api_key}", **(extra_headers or {})}
        res = _http_json(f"{base_url.rstrip('/')}/chat/completions", body, headers=headers, timeout=timeout)
        choices = res.get("choices")
        if not isinstance(choices, list) or not choices or not isinstance(choices[0], dict):
            raise ValueError("Thiếu lựa chọn trả lời từ AI")
        choice = choices[0]
        if choice.get("finish_reason") in ("length", "content_filter"):
            raise ValueError("AI không trả lời đầy đủ — " + choice["finish_reason"])
        msg = choice.get("message") or {}
        if not isinstance(msg, dict) or msg.get("refusal"):
            raise ValueError("AI từ chối hoặc thiếu nội dung")
        value = msg.get("content")
        if isinstance(value, list):
            value = "".join(x["text"] for x in value if isinstance(x, dict) and
                            x.get("type") in ("text", "output_text") and isinstance(x.get("text"), str))
        if isinstance(value, dict) and want_json:
            value = json.dumps(value, ensure_ascii=False)
        if not isinstance(value, str) or not value.strip():
            raise ValueError("Phản hồi AI rỗng")
        return value

    def _call_ollama(self, system: str, prompt: str, images: list[Path], want_json: bool, timeout: int = 300) -> str:
        model = self.ollama_vision_model if images else self.ollama_model
        user_msg: dict[str, Any] = {"role": "user", "content": prompt}
        if images:
            user_msg["images"] = [_b64_image(img)[1] for img in images]
        msgs = ([{"role": "system", "content": system}] if system else []) + [user_msg]
        body: dict[str, Any] = {"model": model, "messages": msgs, "stream": False}
        if want_json:
            body["format"] = "json"
        res = _http_json(f"{self.ollama_url}/api/chat", body, headers={}, timeout=timeout)
        return str((res.get("message") or {}).get("content") or "")

    def _build_chain(self, need_vision: bool, high_iq: bool) -> list[dict[str, Any]]:
        """Build capability-filtered chain: ONLY current free vision+Vietnamese providers when need_vision=True."""
        chain: list[dict[str, Any]] = []

        # 1. Google Gemini Free Tier in strict strongest-first order (Dec 2026: Helium -> Hydrogen -> 3.8 Flash -> 3.6 Flash -> 3.5 Flash-Lite).
        gemini_models = list(PRODUCTION_MODEL_LADDER)
        if not need_vision:
            gemini_models.extend(["gemma-4-31b-it", "gemma-4-26b-a4b-it"])
        key_slots = getattr(self, "gemini_key_slots", None)
        if not key_slots or len(key_slots) != len(self.gemini_keys):
            key_slots = [(f"k{idx+1}", k) for idx, k in enumerate(self.gemini_keys)]
        for m in gemini_models:
            default_timeout = 180 if any(m.startswith(p) for p in ("gemini-helium", "gemini-4-", "gemini-3.8", "gemini-3.6")) else 120
            for slot_tag, k in key_slots:
                name = f"gemini:{m}#{slot_tag}"
                if name not in self._dead_providers:
                    chain.append({
                        "name": name,
                        "key_fp": key_fingerprint(k),
                        "vision": not m.startswith("gemma-"),
                        "vi": True,
                        "max_images": 8,
                        "fn": lambda s, p, imgs, j, t=default_timeout, k=k, m=m: self._call_gemini(k, m, s, p, imgs, j, timeout=t),
                    })

        # Qwen accepts up to three images. Reserve room for the Vietnamese
        # prompt by combining a four-beat request into two boards (2048 tokens each).
        groq_models = [("qwen/qwen3.8-27b", True, 2)] if need_vision else [
            ("openai/gpt-oss-120b", False, 0),
            ("qwen/qwen3.8-27b", True, 2),
        ]
        for m, vis, max_i in groq_models:
            for idx, k in enumerate(self.groq_keys):
                name = f"groq:{m}#k{idx+1}"
                if name not in self._dead_providers:
                    chain.append({
                        "name": name,
                        "key_fp": key_fingerprint(k),
                        "vision": vis,
                        "vi": True,
                        "max_images": max_i,
                        "fn": lambda s, p, imgs, j, t=120, k=k, m=m: self._call_openai_compat(
                            "https://api.groq.com/openai/v1", k, m, s, p, imgs, j, timeout=t
                        ),
                    })

        # Free-only router selects live models supporting images/JSON as requested.
        or_models = [("openrouter/free", need_vision, 4 if need_vision else 0)]
        for m, vis, max_i in or_models:
            for idx, k in enumerate(self.openrouter_keys):
                name = f"openrouter:{m}#k{idx+1}"
                if name not in self._dead_providers:
                    chain.append({
                        "name": name,
                        "key_fp": key_fingerprint(k),
                        "vision": vis,
                        "vi": True,
                        "max_images": max_i,
                        "fn": lambda s, p, imgs, j, t=120, k=k, m=m: self._call_openai_compat(
                            "https://openrouter.ai/api/v1", k, m, s, p, imgs, j,
                            extra_headers={"HTTP-Referer": "https://github.com/zero-cost-anime-agent", "X-Title": "Akame Studio"},
                            timeout=t,
                        ),
                    })

        # 4. Cerebras Free Tier (text-only — NEVER included when need_vision=True)
        if not need_vision:
            for m in ("qwen-3-235b-a22b", "llama-3.3-70b"):
                for idx, k in enumerate(self.cerebras_keys):
                    name = f"cerebras:{m}#k{idx+1}"
                    if name not in self._dead_providers:
                        chain.append({
                            "name": name,
                            "key_fp": key_fingerprint(k),
                            "vision": False,
                            "vi": True,
                            "max_images": 0,
                            "fn": lambda s, p, imgs, j, t=120, k=k, m=m: self._call_openai_compat(
                                "https://api.cerebras.ai/v1", k, m, s, p, [], j, timeout=t
                            ),
                        })

        # 5. Local Ollama offline
        if self._ollama_alive():
            chain.append({
                "name": f"ollama:{self.ollama_vision_model if need_vision else self.ollama_model}",
                "key_fp": "ollama_local",
                "vision": need_vision,
                "vi": True,
                "max_images": 4,
                "fn": lambda s, p, imgs, j, t=300: self._call_ollama(s, p, imgs, j, timeout=t),
            })

        if need_vision and self._verified_vision:
            chain.sort(key=lambda c: c["name"] != self._verified_vision)
        return [c for c in chain if (not need_vision or c["vision"]) and c["vi"]]

    def _production_chain(self, need_vision: bool, *, model: str | None = None) -> list[dict[str, Any]]:
        # Diagnostics can still probe other providers with synthetic inputs.
        # Keep all evidence images intact on the production path.
        target = str(model or PRODUCTION_MODEL)
        return [item for item in self._build_chain(need_vision=need_vision, high_iq=True)
                if item["name"].startswith(f"gemini:{target}#")]

    def _production_model_tiers(self, need_vision: bool) -> list[tuple[str, list[dict[str, Any]]]]:
        """Return non-empty Gemini production tiers ordered strongest -> lightest."""
        all_items = self._build_chain(need_vision=need_vision, high_iq=True)
        tiers: list[tuple[str, list[dict[str, Any]]]] = []
        for m in PRODUCTION_MODEL_LADDER:
            prefix = f"gemini:{m}#"
            entries = [item for item in all_items if item["name"].startswith(prefix)]
            if entries:
                tiers.append((m, entries))
        return tiers

    def _run_chain(
        self,
        prompt: str,
        *,
        system: str,
        images: list[str | Path] | None,
        want_json: bool,
        high_iq: bool,
        expect_dict: bool = True,
    ) -> tuple[Any, str]:
        img_paths = [Path(x) for x in (images or []) if Path(x).is_file()]
        if images and len(img_paths) != len(images):
            raise ValueError("Thiếu tệp ảnh đầu vào, không thể xác minh cảnh.")
        need_vision = bool(img_paths)
        tiers = self._production_model_tiers(need_vision)
        if not tiers:
            raise LLMUnavailableError(
                f"Chưa có khóa Gemini khả dụng cho {PRODUCTION_MODEL}. Không chuyển model.",
                state="unconfigured",
                retry_after_sec=0.0,
            )

        last_exc: LLMUnavailableError | None = None
        for tier_idx, (tier_model, chain) in enumerate(tiers):
            try:
                return self._run_tier(
                    chain,
                    prompt=prompt,
                    system=system,
                    img_paths=img_paths,
                    want_json=want_json,
                    expect_dict=expect_dict,
                )
            except LLMUnavailableError as exc:
                last_exc = exc
                eb = exc.error_breakdown or {}
                pure_block = bool(eb) and set(eb).issubset({"model_404", "permission_403", "quota_rpd_429"})
                mixed_rpd_overload = (
                    bool(eb.get("quota_rpd_429"))
                    and set(eb).issubset({"model_404", "permission_403", "quota_rpd_429", "overloaded_503", "overloaded", "timeout_error"})
                )
                can_step_down = (
                    tier_idx + 1 < len(tiers)
                    and (pure_block or mixed_rpd_overload)
                    and exc.state in ("model_404", "permission_error", "quota_exhausted")
                )
                if can_step_down:
                    print(
                        f"[LLM_TIER] {tier_model} không khả dụng ({dict(eb)}) -> "
                        f"chuyển sang model Gemini mạnh kế tiếp: {tiers[tier_idx + 1][0]}",
                        flush=True,
                    )
                    continue
                raise
        assert last_exc is not None
        raise last_exc

    def _run_tier(
        self,
        chain: list[dict[str, Any]],
        *,
        prompt: str,
        system: str,
        img_paths: list[Path],
        want_json: bool,
        expect_dict: bool = True,
    ) -> tuple[Any, str]:
        self.quota.read_state(force=True)
        errors: list[str] = []
        provider_states: dict[str, Any] = {}
        breakdown: dict[str, int] = {}
        live_auth_slots: set[str] = set()
        live_perm_slots: set[str] = set()
        saw_429_rpm = False
        saw_429_rpd = False
        saw_503 = False
        saw_timeout = False
        saw_format = False
        min_retry_after: float | None = None
        earliest_retry_at: float | None = None
        earliest_503_at: float | None = None

        # A cooldown written by the other worker is not a failed network request.
        # Keep separate bounds on idle rounds, actual requests and wall time.
        overload_calls = 0
        max_retries = 4 if self.render_recovery else 1
        idle_rounds = 0
        attempt = 0
        for _round in range(11 if self.render_recovery else 3):
            now = float(self._clock())
            tried_any = False
            round_retry_secs: list[float] = []
            errors = []

            for entry in chain:
                name = entry["name"]
                kfp = str(entry.get("key_fp") or "")
                slot = _key_slot_of(name)
                if name in self._dead_providers:
                    continue
                cooled, until, reason = self.quota.is_cooled_down(name, key_fp=kfp)
                if cooled:
                    if reason == "model_404":
                        breakdown["model_404"] = breakdown.get("model_404", 0) + 1
                        provider_states[name] = {"state": "model_404"}
                        continue
                    rem = max(1.0, until - now)
                    provider_states[name] = {"state": reason, "retry_at_ts": until, "slot": slot}
                    breakdown[reason] = breakdown.get(reason, 0) + 1
                    errors.append(f"{name}: đang tạm nghỉ ({reason}) đến {_vn_str(until)}")
                    round_retry_secs.append(rem)
                    if reason in ("overloaded", "overloaded_503"):
                        saw_503 = True
                        earliest_503_at = until if earliest_503_at is None else min(earliest_503_at, until)
                    elif reason == "quota_rpd_429":
                        saw_429_rpd = True
                    else:
                        saw_429_rpm = True
                    earliest_retry_at = until if earliest_retry_at is None else min(earliest_retry_at, until)
                    continue

                tried_any = True
                try:
                    self._metrics["api_calls"] += 1
                    self._metrics["prompt_chars"] += len(system) + len(prompt)
                    self._metrics["image_count"] += len(img_paths)
                    self._metrics["image_bytes"] += sum(p.stat().st_size for p in img_paths)
                    text = entry["fn"](system, prompt, img_paths, want_json)
                    if not text or not text.strip():
                        self._metrics["api_failures"] += 1
                        breakdown["format_error"] = breakdown.get("format_error", 0) + 1
                        saw_format = True
                        errors.append(f"{name}: phản hồi rỗng")
                        continue
                    result: Any = text
                    if want_json:
                        parsed = _extract_json(text)
                        result = _coerce_json_dict(parsed) if expect_dict else parsed
                    self._metrics["api_successes"] += 1
                    self._metrics["response_chars"] += len(text)
                    self._metrics["providers_used"][name] = self._metrics["providers_used"].get(name, 0) + 1
                    self.quota.record_success(name, key_fp=kfp)
                    return result, name
                except urllib.error.HTTPError as exc:
                    self._metrics["api_failures"] += 1
                    raw = exc.read(16384).decode("utf-8", errors="replace")
                    cls = classify_http_error(exc.code, exc.headers, raw)
                    ec = cls["error_code"]
                    rc = cls["reason_code"]
                    breakdown[ec] = breakdown.get(ec, 0) + 1
                    errors.append(f"{name}: HTTP {exc.code}" + (f" ({rc})" if rc and rc != f"HTTP_{exc.code}" else ""))
                    if ec == "auth_401":
                        live_auth_slots.add(slot)
                        self._dead_providers.add(name)
                        self.quota.record_failure(name, state="auth_error", error_code="auth_401", cooldown_sec=0.0, http_code=401, reason_code=rc, key_fp=kfp)
                        provider_states[name] = {"state": "auth_error", "error_code": "auth_401", "slot": slot}
                    elif ec == "permission_403":
                        live_perm_slots.add(slot)
                        self._dead_providers.add(name)
                        self.quota.record_failure(name, state="permission_error", error_code="permission_403", cooldown_sec=0.0, http_code=403, reason_code=rc, key_fp=kfp)
                        provider_states[name] = {"state": "permission_error", "error_code": "permission_403", "slot": slot}
                    elif ec == "model_404":
                        self._dead_providers.add(name)
                        self.quota.record_failure(name, state="model_404", error_code="model_404", cooldown_sec=cls["cooldown_sec"], http_code=404, reason_code=rc, key_fp=kfp)
                        provider_states[name] = {"state": "model_404", "slot": slot}
                    elif ec in ("quota_rpm_429", "quota_rpd_429"):
                        if ec == "quota_rpd_429":
                            saw_429_rpd = True
                        else:
                            saw_429_rpm = True
                        u = self.quota.record_failure(name, state="quota_exhausted", error_code=ec, cooldown_sec=cls["cooldown_sec"], http_code=429, reason_code=rc, key_fp=kfp)
                        provider_states[name] = {"state": "quota_exhausted", "error_code": ec, "retry_after_sec": cls["cooldown_sec"], "retry_at_ts": u, "slot": slot}
                        round_retry_secs.append(cls["cooldown_sec"])
                        earliest_retry_at = u if earliest_retry_at is None else min(earliest_retry_at, u)
                    elif ec == "overloaded_503":
                        saw_503 = True
                        u = self.quota.record_failure(name, state="overloaded", error_code="overloaded_503", cooldown_sec=cls["cooldown_sec"], http_code=exc.code, reason_code=rc, key_fp=kfp)
                        provider_states[name] = {"state": "overloaded", "error_code": "overloaded_503", "retry_after_sec": cls["cooldown_sec"], "retry_at_ts": u, "slot": slot}
                        round_retry_secs.append(cls["cooldown_sec"])
                        earliest_retry_at = u if earliest_retry_at is None else min(earliest_retry_at, u)
                        earliest_503_at = u if earliest_503_at is None else min(earliest_503_at, u)
                    else:
                        provider_states[name] = {"state": ec, "slot": slot}
                except Exception as exc:
                    self._metrics["api_failures"] += 1
                    reason = str(exc) if type(exc) is ValueError else type(exc).__name__
                    is_net_to = isinstance(exc, (TimeoutError, ConnectionResetError, ConnectionAbortedError, BrokenPipeError, urllib.error.URLError)) or "timed out" in str(exc).lower()
                    if isinstance(exc, (ValueError, json.JSONDecodeError)):
                        ec = "format_error"
                        saw_format = True
                    elif is_net_to:
                        ec = "timeout_error"
                        saw_timeout = True
                        u_to = float(self._clock()) + 20.0
                        round_retry_secs.append(20.0)
                        earliest_retry_at = u_to if earliest_retry_at is None else min(earliest_retry_at, u_to)
                        earliest_503_at = u_to if earliest_503_at is None else min(earliest_503_at, u_to)
                    else:
                        ec = "error"
                    breakdown[ec] = breakdown.get(ec, 0) + 1
                    errors.append(f"{name}: {reason[:100]}")
                    provider_states[name] = {"state": "invalid_response" if isinstance(exc, ValueError) else ec, "slot": slot}

            if round_retry_secs:
                min_retry_after = min(round_retry_secs)
            # Wait in-process for transient 503/TimeoutError even when a sibling backup key is in quota_rpd_429!
            has_transient_wait = (
                (saw_503 or (saw_timeout and self.render_recovery))
                and not saw_429_rpm
                and not saw_format
                and not live_auth_slots
                and not live_perm_slots
                and earliest_503_at is not None
            )
            if has_transient_wait:
                if tried_any or not self.render_recovery:
                    overload_calls += 1
                else:
                    idle_rounds += 1
                transient_bd = {k: v for k, v in breakdown.items() if k in ("overloaded_503", "overloaded", "timeout_error")}
                if (overload_calls <= max_retries and idle_rounds <= 4
                        and transient_bd
                        and self.wait_for_short_overload(earliest_503_at, transient_bd,
                                                         retry_index=max(0, overload_calls - 1))):
                    earliest_retry_at = earliest_503_at = min_retry_after = None
                    saw_503 = False
                    saw_timeout = False
                    saw_429_rpd = False
                    breakdown.clear()
                    provider_states.clear()
                    continue
                break
            if attempt < 2 and round_retry_secs:
                desired_wait = min(round_retry_secs)
                if desired_wait <= MAX_INLINE_WAIT_SEC:
                    wait_with_jitter = min(MAX_INLINE_WAIT_SEC, desired_wait + random.uniform(0.5, 2.5))
                    print(
                        f"[LLM] Tạm chờ {wait_with_jitter:.1f}s theo Retry-After/backoff "
                        f"({'503 quá tải' if saw_503 and not (saw_429_rpm or saw_429_rpd) else '429/503'}, lần {attempt+1}/2)...",
                        flush=True,
                    )
                    attempt += 1
                    self._sleep(wait_with_jitter)
                    continue
            if not tried_any:
                break
            break

        now_end = float(self._clock())
        superseded_slots = live_auth_slots | live_perm_slots
        other_retryable = any(
            v.get("slot") not in superseded_slots and ("429" in str(v.get("error_code") or v.get("state") or "") or "503" in str(v.get("error_code") or v.get("state") or "") or v.get("state") in ("quota_exhausted", "overloaded", "timeout_error"))
            for v in provider_states.values()
        )
        saw_429 = saw_429_rpm or saw_429_rpd
        q_scope = "rpd" if (saw_429_rpd and not saw_429_rpm) else ("mixed" if (saw_429_rpd and saw_429_rpm) else ("rpm" if saw_429 else ""))
        if live_auth_slots and not other_retryable:
            final_state = "auth_error"
            rt_ts = 0.0
        elif live_perm_slots and not other_retryable:
            final_state = "permission_error"
            rt_ts = 0.0
        elif (saw_503 or saw_timeout) and not saw_429:
            final_state = "overloaded"
            rt_ts = earliest_503_at if (earliest_503_at and earliest_503_at > now_end) else (earliest_retry_at if (earliest_retry_at and earliest_retry_at > now_end) else (now_end + (min_retry_after or DEFAULT_503_COOLDOWN_SEC)))
        elif saw_429:
            final_state = "quota_exhausted"
            rt_ts = earliest_retry_at if (earliest_retry_at and earliest_retry_at > now_end) else (now_end + (min_retry_after or DEFAULT_429_COOLDOWN_SEC))
        elif breakdown.get("model_404") and not saw_format:
            final_state = "model_404"
            rt_ts = 0.0
        elif saw_format:
            final_state = "format_error"
            rt_ts = 0.0
        else:
            final_state = "unverified"
            rt_ts = now_end + (min_retry_after or DEFAULT_503_COOLDOWN_SEC)

        rt_sec = max(0.0, rt_ts - now_end) if rt_ts > 0 else 0.0
        kind = "JSON" if want_json else "text"
        wait_part = f", thử lại sau {_vn_str(rt_ts)}" if rt_ts > 0 else ""
        raise LLMUnavailableError(
            f"Tất cả nguồn AI miễn phí {kind} hiện không sẵn sàng ({final_state}{wait_part}):\n" + "\n".join(errors[-8:]),
            state=final_state,
            retry_after_sec=rt_sec,
            retry_at_ts=rt_ts,
            provider_states=provider_states,
            errors=errors,
            error_breakdown=breakdown,
            quota_scope=q_scope,
        )

    def generate_text(
        self,
        prompt: str,
        *,
        system: str = "",
        images: list[str | Path] | None = None,
        high_iq: bool = False,
    ) -> tuple[str, str]:
        res, prov = self._run_chain(
            prompt, system=system, images=images, want_json=False, high_iq=high_iq, expect_dict=False
        )
        return str(res), prov

    def generate_json(
        self,
        prompt: str,
        *,
        system: str = "",
        images: list[str | Path] | None = None,
        high_iq: bool = True,
        expect_dict: bool = True,
    ) -> tuple[Any, str]:
        try:
            return self._run_chain(
                prompt, system=system, images=images, want_json=True, high_iq=high_iq, expect_dict=expect_dict
            )
        except LLMUnavailableError as exc:
            has_format_err = bool((exc.error_breakdown or {}).get("format_error"))
            if (not has_format_err
                    or exc.state not in ("format_error", "overloaded")
                    or not set(exc.error_breakdown).issubset({"format_error", "overloaded_503", "overloaded"})):
                raise
        # A malformed production reply (even after another key hit 503) is not quota exhaustion.
        # Ask once for fresh valid JSON on the healthy key, preserving model, prompt and images.
        print("[JSON_RETRY] Phản hồi sai định dạng, yêu cầu lại một lần với cùng bằng chứng.", flush=True)
        retry = (prompt + "\nBản trả lời trước sai định dạng. Tạo lại trọn vẹn đúng cấu trúc được yêu cầu. "
                 "Trả duy nhất một JSON gọn, giữ đủ các mục và nội dung. Không Markdown, "
                 "không bình luận, không dùng ngoặc kép bên trong lời kể. Kiểm tra đủ dấu đóng.")
        return self._run_chain(
            retry, system=system, images=images, want_json=True, high_iq=high_iq, expect_dict=expect_dict
        )


def _coerce_json_dict(parsed: Any) -> dict[str, Any]:
    """Ensure LLM JSON output is always a dict, unwrapping/wrapping common Gemini list shapes."""
    if isinstance(parsed, dict):
        return parsed
    if isinstance(parsed, list):
        dicts = [x for x in parsed if isinstance(x, dict)]
        if dicts and all("id" in x and ("shots" in x or ("text" in x and "clips" not in x)) for x in dicts):
            return {"edits": dicts}
        if len(dicts) == 1 and any(k in dicts[0] for k in ("beats", "concepts", "title", "pick", "recommended", "passed")):
            return dicts[0]
        if dicts and any(("clips" in x or "text" in x) for x in dicts):
            return {"beats": dicts}
        if dicts and any(("hook_line1" in x or "unique_premise" in x) for x in dicts):
            return {"concepts": dicts}
        if dicts:
            return dicts[0]
    raise ValueError(f"Expected JSON object, got {type(parsed).__name__}")


def _cli_diagnose(args: argparse.Namespace) -> None:
    """Safe live diagnostic using stock-Python 128px two-colour PNG (0 anime data, 0 secrets printed)."""
    os.environ["AKAME_OFFLINE_QUOTA"] = "1"
    from job_coordinator import InMemoryCASStore

    router = FreeLLMRouter(quota_store=SharedQuotaCoordinator(InMemoryCASStore()))
    report: dict[str, Any] = {
        "status": router.status(),
        "discovery": [],
        "per_model_probe": [],
        "overall_probe": None,
    }
    key_slots = getattr(router, "gemini_key_slots", None) or [(f"k{idx}", k) for idx, k in enumerate(router.gemini_keys, 1)]
    for slot_tag, k in key_slots:
        d = router.discover_gemini_models(k)
        report["discovery"].append({
            "slot": f"gemini#{slot_tag}",
            "key_fp": key_fingerprint(k),
            "ok": d["ok"],
            "http_status": d["http_status"],
            "error_code": d["error_code"],
            "reason_code": d.get("reason_code", ""),
            "model_count": len(d.get("models") or []),
            "sample_models": [m for m in (d.get("models") or []) if any(tok in m for tok in ("gemini-3", "gemini-4", "gemini-helium", "gemma-4"))][:15],
        })

    # Test each candidate model individually with synthetic PNG + Vietnamese JSON
    test_candidates = list(router._build_chain(need_vision=True, high_iq=True))
    # Also probe Gemma 4 31B/26B vision capability explicitly without mutating default chain
    for slot_tag, k in key_slots:
        for gm in ("gemma-4-31b-it", "gemma-4-26b-a4b-it"):
            test_candidates.append({
                "name": f"gemini:{gm}#{slot_tag}",
                "key_fp": key_fingerprint(k),
                "vision": True,
                "vi": True,
                "max_images": 4,
                "fn": lambda s, p, imgs, j, t=30, k=k, m=gm: router._call_gemini(k, m, s, p, imgs, j, timeout=t),
            })

    for entry in test_candidates:
        name = entry["name"]
        t0 = time.perf_counter()
        row: dict[str, Any] = {"provider": name, "slot": _key_slot_of(name), "key_fp": entry.get("key_fp", "")}
        try:
            ok = _probe_response(entry, True)
            row.update({"ok": bool(ok), "http_status": 200, "error_code": "none" if ok else "format_error", "latency_sec": round(time.perf_counter() - t0, 2)})
        except urllib.error.HTTPError as exc:
            raw = exc.read(16384).decode("utf-8", errors="replace")
            cls = classify_http_error(exc.code, exc.headers, raw)
            row.update({
                "ok": False,
                "http_status": exc.code,
                "error_code": cls["error_code"],
                "reason_code": cls["reason_code"],
                "quota_scope": cls["quota_scope"],
                "latency_sec": round(time.perf_counter() - t0, 2),
            })
        except Exception as exc:
            row.update({
                "ok": False,
                "http_status": 0,
                "error_code": type(exc).__name__,
                "latency_sec": round(time.perf_counter() - t0, 2),
            })
        report["per_model_probe"].append(row)

    report["overall_probe"] = router.probe_health(live_probe=True, need_vision=True, probe_all_slots=True)
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Akame Studio Free LLM Router & Safe Synthetic-Image Diagnostics")
    sub = ap.add_subparsers(dest="cmd")
    sub.add_parser("diagnose-providers", help="Run safe synthetic-image + Vietnamese JSON diagnostic across configured providers")
    ns = ap.parse_args()
    if ns.cmd == "diagnose-providers":
        _cli_diagnose(ns)
    else:
        r = FreeLLMRouter()
        print(json.dumps(r.status(), indent=2, ensure_ascii=False))
