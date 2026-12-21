#!/usr/bin/env python3
"""
Multi-provider 100% FREE LLM Router with Vision + Vietnamese Capability Filtering,
Retry-After / Bounded Backoff, Shared Cross-Machine Quota State, and Truthful Health Probing.

Priority order (0 VND forever — skips any provider without key/server or on shared cooldown):
  1. Google Gemini Free Tier (Vision + strong Vietnamese, multi-key rotation)
  2. Groq Free Tier (Llama 4 Scout Vision <=4 imgs / Llama 3.3 70B text)
  3. OpenRouter :free Vision/Text models
  4. GitHub Models Free (openai/gpt-4.1-mini Vision <=4 imgs / openai/gpt-4.1 text)
  5. Cerebras Free Tier (text-only — NEVER used when images are required)
  6. Local Ollama (offline)
"""
from __future__ import annotations

import base64
import email.utils
import json
import os
import random
import re
import time
import tempfile
import urllib.error
import urllib.request
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

TZ_VN = timezone(timedelta(hours=7))
MAX_INLINE_WAIT_SEC = 45.0
DEFAULT_429_COOLDOWN_SEC = 180.0
DEFAULT_503_COOLDOWN_SEC = 60.0


def _vn_str(ts: float | None = None) -> str:
    dt = datetime.fromtimestamp(ts if ts is not None else time.time(), TZ_VN)
    return dt.strftime("%H:%M:%S %d/%m/%Y")


class LLMUnavailableError(RuntimeError):
    """Structured LLM outage / quota error so callers can checkpoint and wait cleanly."""

    def __init__(
        self,
        message: str,
        *,
        state: str = "quota_exhausted",
        retry_after_sec: float = DEFAULT_429_COOLDOWN_SEC,
        retry_at_ts: float | None = None,
        provider_states: dict[str, Any] | None = None,
        errors: list[str] | None = None,
    ) -> None:
        super().__init__(message)
        now = time.time()
        self.state = state  # quota_exhausted | overloaded | unconfigured | unverified
        self.retry_after_sec = max(0.0, float(retry_after_sec))
        self.retry_at_ts = float(retry_at_ts) if retry_at_ts else (now + self.retry_after_sec)
        self.retry_at_vn = _vn_str(self.retry_at_ts)
        self.provider_states = dict(provider_states or {})
        self.errors = list(errors or [])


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


def _split_keys(*env_names: str) -> list[str]:
    keys: list[str] = []
    for name in env_names:
        raw = os.environ.get(name, "").strip()
        if raw:
            for k in raw.split(","):
                k = k.strip()
                if k and k not in keys:
                    keys.append(k)
    return keys


def _b64_image(path: str | Path) -> tuple[str, str]:
    p = Path(path)
    ext = p.suffix.lower()
    mime = "image/png" if ext == ".png" else "image/webp" if ext == ".webp" else "image/jpeg"
    return mime, base64.b64encode(p.read_bytes()).decode("ascii")


def _subsample_images(images: list[Path], max_images: int) -> list[Path]:
    if not images or max_images <= 0 or len(images) <= max_images:
        return list(images)
    if max_images == 1:
        return [images[0]]
    return [images[round(i * (len(images) - 1) / (max_images - 1))] for i in range(max_images)]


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


def _extract_json(text: str) -> Any:
    s = text.strip().lstrip("\ufeff")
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

    def _loads_relaxed(raw: str) -> Any:
        try:
            return json.loads(raw)
        except json.JSONDecodeError:
            fixed = re.sub(r",\s*([}\]])", r"\1", raw)
            return json.loads(fixed)

    try:
        return _loads_relaxed(s)
    except json.JSONDecodeError:
        for open_c, close_c in (("{", "}"), ("[", "]")):
            i, j = s.find(open_c), s.rfind(close_c)
            if i != -1 and j > i:
                return _loads_relaxed(s[i : j + 1])
        raise


def _probe_response(entry: dict[str, Any], vision: bool) -> bool:
    """Exercise the same image transport and JSON decoder as production. No film or user data."""
    import struct
    import zlib

    if not vision:
        out = entry["fn"]("", 'Trả về đúng JSON {"ok":true}', [], True, 12)
        return _extract_json(out) == {"ok": True}

    # Self-Heal runs on a stock Python install. Generate a 128px two-colour PNG.
    def chunk(kind: bytes, data: bytes) -> bytes:
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data))

    palette = {"đỏ": bytes((255, 0, 0)), "vàng": bytes((255, 255, 0)),
               "trắng": bytes((255, 255, 255)), "đen": bytes((0, 0, 0))}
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
    if not isinstance(data, dict):
        return False

    def colour(key: str) -> str:
        return str(data.get(key, "")).strip().lower().removeprefix("màu ").strip()

    return colour("trai") == left and colour("phai") == right


class SharedQuotaCoordinator:
    """Cross-machine shared LLM rate-limit/cooldown state (GitHub s2-status or local file)."""

    def __init__(self, store: Any | None = None, clock=time.time) -> None:
        self._clock = clock
        self.store = store
        self._cache: dict[str, Any] = {"providers": {}, "updated_at": ""}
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
                self._cache = {"providers": dict(data.get("providers") or {}), "updated_at": data.get("updated_at") or ""}
                self._last_sync = now
        except Exception:
            pass
        return self._cache

    def is_cooled_down(self, provider_name: str) -> tuple[bool, float, str]:
        st = self.read_state()
        entry = (st.get("providers") or {}).get(provider_name)
        if not isinstance(entry, dict):
            return False, 0.0, ""
        until = float(entry.get("cooldown_until") or 0.0)
        now = float(self._clock())
        if until > now:
            return True, until, str(entry.get("state") or "quota_exhausted")
        return False, 0.0, ""

    def record_failure(self, provider_name: str, *, state: str, cooldown_sec: float, http_code: int = 0) -> float:
        now = float(self._clock())
        until = round(now + max(5.0, float(cooldown_sec)), 1)
        entry = {
            "state": state,
            "http_code": int(http_code),
            "cooldown_until": until,
            "retry_at_vn": _vn_str(until),
            "updated_at": _vn_str(now),
        }
        self._cache.setdefault("providers", {})[provider_name] = entry
        self._persist_update(provider_name, entry)
        return until

    def record_success(self, provider_name: str) -> None:
        now = float(self._clock())
        entry = {
            "state": "available",
            "http_code": 200,
            "cooldown_until": 0.0,
            "retry_at_vn": "",
            "updated_at": _vn_str(now),
        }
        self._cache.setdefault("providers", {})[provider_name] = entry
        self._persist_update(provider_name, entry)

    def _persist_update(self, provider_name: str, entry: dict[str, Any]) -> None:
        if self.store is None:
            return
        now = float(self._clock())
        for _ in range(3):
            try:
                cur, tok = self.store.read()
                provs = dict((cur or {}).get("providers") or {})
                # Prune expired entries older than 6h
                clean_provs = {
                    k: v for k, v in provs.items()
                    if isinstance(v, dict) and (float(v.get("cooldown_until") or 0.0) > now - 3600 or v.get("state") == "available")
                }
                clean_provs[provider_name] = entry
                nxt = {
                    "schema_version": 1,
                    "version": int((cur or {}).get("version") or 0) + 1,
                    "updated_at": _vn_str(now),
                    "providers": clean_provs,
                }
                self.store.cas_write(nxt, tok, message=f"LLM quota update: {provider_name} -> {entry['state']}")
                self._cache = {"providers": clean_provs, "updated_at": nxt["updated_at"]}
                self._last_sync = now
                return
            except Exception:
                continue


class FreeLLMRouter:
    """Zero-cost multi-provider router with capability filtering, Retry-After backoff, and shared cooldown."""

    def __init__(self, quota_store: SharedQuotaCoordinator | None = None, *, sleep_fn=time.sleep, clock=time.time) -> None:
        _load_dotenv()
        self.gemini_keys = _split_keys("GEMINI_API_KEYS", "GEMINI_API_KEY", "GOOGLE_API_KEY")
        self.groq_keys = _split_keys("GROQ_API_KEYS", "GROQ_API_KEY")
        self.cerebras_keys = _split_keys("CEREBRAS_API_KEYS", "CEREBRAS_API_KEY")
        self.openrouter_keys = _split_keys("OPENROUTER_API_KEYS", "OPENROUTER_API_KEY")
        self.github_tokens = _split_keys("GITHUB_MODELS_TOKEN", "GITHUB_TOKEN")
        self.ollama_url = os.environ.get("OLLAMA_URL", "http://127.0.0.1:11434").rstrip("/")
        self.ollama_model = os.environ.get("OLLAMA_MODEL", "qwen2.5:14b")
        self.ollama_vision_model = os.environ.get("OLLAMA_VISION_MODEL", "qwen2.5vl:7b")
        self._dead_providers: set[str] = set()
        self._verified_vision = ""
        self.quota = quota_store or SharedQuotaCoordinator.default()
        self._sleep = sleep_fn
        self._clock = clock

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
        if self.github_tokens:
            out.append("github_models")
        if self.cerebras_keys:
            out.append("cerebras (chỉ text)")
        if self._ollama_alive():
            out.append("ollama")
        return out

    def status(self) -> dict[str, Any]:
        provs = self.configured_provider_names()
        configured = bool(provs)
        return {
            "gemini_free_keys": len(self.gemini_keys),
            "groq_free_keys": len(self.groq_keys),
            "cerebras_free_keys": len(self.cerebras_keys),
            "openrouter_free_keys": len(self.openrouter_keys),
            "github_models_keys": len(self.github_tokens),
            "ollama_local_alive": "ollama" in provs,
            "providers": provs,
            "configured": configured,
            "state": "configured_unverified" if configured else "unconfigured",
            "ready": configured,  # Backward-compat flag; callers should prefer probe_health()!
        }

    def probe_health(self, *, live_probe: bool = True, need_vision: bool = True) -> dict[str, Any]:
        """Distinguish unconfigured / configured_unverified / available / overloaded / quota_exhausted."""
        st = self.status()
        now = float(self._clock())
        if not st["configured"]:
            return {
                "state": "unconfigured",
                "configured": False,
                "available": False,
                "providers": [],
                "retry_at_ts": 0.0,
                "retry_at_vn": "",
                "detail": "Chưa cấu hình khóa AI miễn phí (GEMINI_API_KEY / GROQ_API_KEY / OPENROUTER_API_KEY).",
            }

        chain = self._build_chain(need_vision=need_vision, high_iq=False)
        if not chain:
            return {
                "state": "unconfigured",
                "configured": True,
                "available": False,
                "providers": st["providers"],
                "retry_at_ts": 0.0,
                "retry_at_vn": "",
                "detail": "Không có nguồn AI nào hỗ trợ xử lý ảnh + tiếng Việt.",
            }

        # Check shared cooldowns across all eligible providers first
        self.quota.read_state(force=True)
        active_chain: list[dict[str, Any]] = []
        cooldown_reasons: list[tuple[str, float]] = []
        for entry in chain:
            cooled, until, reason = self.quota.is_cooled_down(entry["name"])
            if cooled:
                cooldown_reasons.append((reason, until))
            else:
                active_chain.append(entry)

        if not active_chain and cooldown_reasons:
            earliest_ts = min(u for _, u in cooldown_reasons)
            has_503 = any(r == "overloaded" for r, _ in cooldown_reasons)
            has_429 = any(r == "quota_exhausted" for r, _ in cooldown_reasons)
            st_code = "overloaded" if (has_503 and not has_429) else "quota_exhausted"
            return {
                "state": st_code,
                "configured": True,
                "available": False,
                "providers": st["providers"],
                "retry_at_ts": earliest_ts,
                "retry_at_vn": _vn_str(earliest_ts),
                "detail": (
                    f"Các nguồn AI đang tạm chờ hồi phục đến {_vn_str(earliest_ts)} "
                    f"({'quá tải 503' if st_code == 'overloaded' else 'hết hạn mức 429'})."
                ),
            }

        if not live_probe:
            return {
                "state": "configured_unverified",
                "configured": True,
                "available": False,
                "providers": st["providers"],
                "retry_at_ts": 0.0,
                "retry_at_vn": "",
                "detail": "Đã cấu hình khóa AI nhưng chưa xác minh trạng thái trực tiếp.",
            }

        # Give distinct providers a chance before trying more models of the same provider.
        primary, remaining, seen = [], [], set()
        for entry in active_chain:
            family = entry["name"].split(":")[0]
            (remaining if family in seen else primary).append(entry)
            seen.add(family)
        saw_429 = any(r == "quota_exhausted" for r, _ in cooldown_reasons)
        saw_503 = any(r == "overloaded" for r, _ in cooldown_reasons)
        earliest_retry = min((u for _, u in cooldown_reasons), default=0.0)
        errors = []
        for entry in primary + remaining[:2]:
            name = entry["name"]
            try:
                if _probe_response(entry, need_vision):
                    if need_vision:
                        self._verified_vision = name
                    self.quota.record_success(name)
                    return {
                        "state": "available",
                        "configured": True,
                        "available": True,
                        "providers": st["providers"],
                        "verified_provider": name,
                        "retry_at_ts": 0.0,
                        "retry_at_vn": "",
                        "detail": f"{name} đã đọc đúng ảnh thử và trả JSON tiếng Việt." if need_vision else f"{name} đã trả đúng JSON chữ.",
                    }
                errors.append(f"{name} trả sai kết quả kiểm tra JSON")
            except urllib.error.HTTPError as exc:
                raw = exc.read(16384).decode("utf-8", errors="replace")
                errors.append(f"{name}: HTTP {exc.code}")
                if exc.code in (401, 403, 404):
                    self._dead_providers.add(name)
                elif exc.code == 429:
                    saw_429 = True
                    ra = parse_retry_after(exc.headers, raw, default_sec=DEFAULT_429_COOLDOWN_SEC)
                    u = self.quota.record_failure(name, state="quota_exhausted", cooldown_sec=ra, http_code=429)
                    earliest_retry = u if earliest_retry == 0.0 else min(earliest_retry, u)
                elif exc.code in (500, 502, 503, 504):
                    saw_503 = True
                    ra = parse_retry_after(exc.headers, raw, default_sec=DEFAULT_503_COOLDOWN_SEC)
                    u = self.quota.record_failure(name, state="overloaded", cooldown_sec=ra, http_code=exc.code)
                    earliest_retry = u if earliest_retry == 0.0 else min(earliest_retry, u)
            except Exception as exc:
                errors.append(f"{name}: {type(exc).__name__}")

        last_err = " · ".join(errors)
        if saw_429 or saw_503:
            st_code = "overloaded" if (saw_503 and not saw_429) else "quota_exhausted"
            headline = ("AI chạm hạn mức (429) và quá tải (503)" if saw_429 and saw_503
                        else "Dịch vụ AI đang quá tải (503)" if saw_503 else "AI chạm hạn mức (429)")
            rt = earliest_retry or (now + (DEFAULT_503_COOLDOWN_SEC if st_code == "overloaded" else DEFAULT_429_COOLDOWN_SEC))
            return {
                "state": st_code,
                "configured": True,
                "available": False,
                "providers": st["providers"],
                "retry_at_ts": rt,
                "retry_at_vn": _vn_str(rt),
                "detail": (
                    f"{headline} — có thể thử lại sau {_vn_str(rt)}. {last_err}"
                ),
            }
        return {
            "state": "configured_unverified",
            "configured": True,
            "available": False,
            "providers": st["providers"],
            "retry_at_ts": 0.0,
            "retry_at_vn": "",
            "detail": f"Đã cấu hình AI nhưng chưa xác minh được phản hồi trực tiếp ({last_err or 'lỗi mạng tạm'}).",
        }

    def _call_gemini(
        self, key: str, model: str, system: str, prompt: str, images: list[Path], want_json: bool, timeout: int = 120
    ) -> str:
        parts: list[dict[str, Any]] = []
        for img in images:
            mime, b64 = _b64_image(img)
            parts.append({"inlineData": {"mimeType": mime, "data": b64}})
        parts.append({"text": prompt})
        body: dict[str, Any] = {
            "contents": [{"role": "user", "parts": parts}],
            "generationConfig": {"temperature": 0.65},
        }
        if system:
            body["systemInstruction"] = {"parts": [{"text": system}]}
        if want_json:
            body["generationConfig"]["responseMimeType"] = "application/json"
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
        res = _http_json(url, body, headers={"x-goog-api-key": key}, timeout=timeout)
        out_parts = res["candidates"][0]["content"]["parts"]
        text = "".join(p.get("text", "") for p in out_parts if "text" in p and not p.get("thought"))
        return text or out_parts[-1].get("text", "")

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
        return res["message"]["content"]

    def _build_chain(self, need_vision: bool, high_iq: bool) -> list[dict[str, Any]]:
        """Build capability-filtered chain: ONLY vision+Vietnamese providers when need_vision=True."""
        chain: list[dict[str, Any]] = []

        # 1. Google Gemini Free Tier (verified stable pools first; avoid wasting calls on known-404/quota-dead pools)
        # The 2.5 endpoints returned 404 on both production runners.
        gemini_models = (["gemini-3-flash-preview", "gemini-3.1-flash-lite"] if high_iq
                         else ["gemini-3.1-flash-lite", "gemini-3-flash-preview"])
        if not need_vision:
            gemini_models.extend(["gemma-4-31b-it", "gemma-4-26b-a4b-it"])
        for m in gemini_models:
            for idx, k in enumerate(self.gemini_keys):
                name = f"gemini:{m}#k{idx+1}"
                if name not in self._dead_providers:
                    chain.append({
                        "name": name,
                        "vision": not m.startswith("gemma-"),
                        "vi": True,
                        "max_images": 8,
                        "fn": lambda s, p, imgs, j, t=120, k=k, m=m: self._call_gemini(k, m, s, p, imgs, j, timeout=t),
                    })

        # 2. Groq Free Tier (Llama 4 Scout supports vision + Vietnamese; Llama 3.3 70B text-only)
        groq_models = [("meta-llama/llama-4-scout-17b-16e-instruct", True, 4)] if need_vision else [
            ("llama-3.3-70b-versatile", False, 0),
            ("meta-llama/llama-4-scout-17b-16e-instruct", True, 4),
        ]
        for m, vis, max_i in groq_models:
            for idx, k in enumerate(self.groq_keys):
                name = f"groq:{m}#k{idx+1}"
                if name not in self._dead_providers:
                    chain.append({
                        "name": name,
                        "vision": vis,
                        "vi": True,
                        "max_images": max_i,
                        "fn": lambda s, p, imgs, j, t=120, k=k, m=m: self._call_openai_compat(
                            "https://api.groq.com/openai/v1", k, m, s, p, imgs, j, timeout=t
                        ),
                    })

        # 3. OpenRouter :free models (vision-capable only when need_vision=True)
        or_models = (
            [("google/gemini-2.0-flash-exp:free", True, 4), ("meta-llama/llama-4-maverick:free", True, 4)]
            if need_vision
            else [("qwen/qwen3-235b-a22b:free", False, 0), ("deepseek/deepseek-r1:free", False, 0)]
        )
        for m, vis, max_i in or_models:
            for idx, k in enumerate(self.openrouter_keys):
                name = f"openrouter:{m}#k{idx+1}"
                if name not in self._dead_providers:
                    chain.append({
                        "name": name,
                        "vision": vis,
                        "vi": True,
                        "max_images": max_i,
                        "fn": lambda s, p, imgs, j, t=120, k=k, m=m: self._call_openai_compat(
                            "https://openrouter.ai/api/v1", k, m, s, p, imgs, j,
                            extra_headers={"HTTP-Referer": "https://github.com/zero-cost-anime-agent", "X-Title": "Akame Studio"},
                            timeout=t,
                        ),
                    })

        # 4. GitHub Models Free (GPT-4.1-mini supports vision + strong Vietnamese; cap to 4 images for payload limit)
        gh_models = [("openai/gpt-4.1-mini", True, 4)] if need_vision else [("openai/gpt-4.1", False, 0), ("openai/gpt-4.1-mini", True, 4)]
        for m, vis, max_i in gh_models:
            for idx, k in enumerate(self.github_tokens):
                name = f"github:{m}#k{idx+1}"
                if name not in self._dead_providers:
                    chain.append({
                        "name": name,
                        "vision": vis,
                        "vi": True,
                        "max_images": max_i,
                        "fn": lambda s, p, imgs, j, t=120, k=k, m=m: self._call_openai_compat(
                            "https://models.github.ai/inference", k, m, s, p, imgs, j, timeout=t
                        ),
                    })

        # 5. Cerebras Free Tier (text-only — NEVER included when need_vision=True)
        if not need_vision:
            for m in ("qwen-3-235b-a22b", "llama-3.3-70b"):
                for idx, k in enumerate(self.cerebras_keys):
                    name = f"cerebras:{m}#k{idx+1}"
                    if name not in self._dead_providers:
                        chain.append({
                            "name": name,
                            "vision": False,
                            "vi": True,
                            "max_images": 0,
                            "fn": lambda s, p, imgs, j, t=120, k=k, m=m: self._call_openai_compat(
                                "https://api.cerebras.ai/v1", k, m, s, p, [], j, timeout=t
                            ),
                        })

        # 6. Local Ollama offline
        if self._ollama_alive():
            chain.append({
                "name": f"ollama:{self.ollama_vision_model if need_vision else self.ollama_model}",
                "vision": need_vision,
                "vi": True,
                "max_images": 4,
                "fn": lambda s, p, imgs, j, t=300: self._call_ollama(s, p, imgs, j, timeout=t),
            })

        if need_vision and self._verified_vision:
            chain.sort(key=lambda c: c["name"] != self._verified_vision)
        return [c for c in chain if (not need_vision or c["vision"]) and c["vi"]]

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
        chain = self._build_chain(need_vision=need_vision, high_iq=high_iq)
        if not chain:
            raise LLMUnavailableError(
                "Chưa có nguồn AI miễn phí hợp lệ (đúng năng lực xử lý ảnh & tiếng Việt).",
                state="unconfigured",
                retry_after_sec=0.0,
            )

        self.quota.read_state(force=True)
        errors: list[str] = []
        provider_states: dict[str, Any] = {}
        saw_429 = False
        saw_503 = False
        min_retry_after: float | None = None
        earliest_retry_at: float | None = None

        # Bounded retry: up to 2 short inline rounds honoring Retry-After (<= MAX_INLINE_WAIT_SEC), then fail cleanly so caller checkpoints!
        for attempt in range(3):
            now = float(self._clock())
            tried_any = False
            round_retry_secs: list[float] = []
            errors = []

            for entry in chain:
                name = entry["name"]
                if name in self._dead_providers:
                    continue
                cooled, until, reason = self.quota.is_cooled_down(name)
                if cooled:
                    rem = max(1.0, until - now)
                    provider_states[name] = {"state": reason, "retry_at_ts": until}
                    errors.append(f"{name}: đang tạm nghỉ ({reason}) đến {_vn_str(until)}")
                    round_retry_secs.append(rem)
                    if reason == "overloaded":
                        saw_503 = True
                    else:
                        saw_429 = True
                    earliest_retry_at = until if earliest_retry_at is None else min(earliest_retry_at, until)
                    continue

                tried_any = True
                sub_imgs = _subsample_images(img_paths, entry["max_images"]) if need_vision else []
                try:
                    text = entry["fn"](system, prompt, sub_imgs, want_json)
                    if not text or not text.strip():
                        errors.append(f"{name}: phản hồi rỗng")
                        continue
                    result: Any = text
                    if want_json:
                        parsed = _extract_json(text)
                        result = _coerce_json_dict(parsed) if expect_dict else parsed
                    self.quota.record_success(name)
                    return result, name
                except urllib.error.HTTPError as exc:
                    raw = exc.read(16384).decode("utf-8", errors="replace")
                    errors.append(f"{name}: HTTP {exc.code}")
                    if exc.code in (401, 403, 404):
                        # Dead/unauthorized model on this key — do not retry this model in this run
                        self._dead_providers.add(name)
                        provider_states[name] = {"state": f"http_{exc.code}"}
                    elif exc.code == 429:
                        saw_429 = True
                        ra = parse_retry_after(exc.headers, raw, default_sec=DEFAULT_429_COOLDOWN_SEC)
                        u = self.quota.record_failure(name, state="quota_exhausted", cooldown_sec=ra, http_code=429)
                        provider_states[name] = {"state": "quota_exhausted", "retry_after_sec": ra, "retry_at_ts": u}
                        round_retry_secs.append(ra)
                        earliest_retry_at = u if earliest_retry_at is None else min(earliest_retry_at, u)
                    elif exc.code in (500, 502, 503, 504):
                        saw_503 = True
                        ra = parse_retry_after(exc.headers, raw, default_sec=DEFAULT_503_COOLDOWN_SEC)
                        u = self.quota.record_failure(name, state="overloaded", cooldown_sec=ra, http_code=exc.code)
                        provider_states[name] = {"state": "overloaded", "retry_after_sec": ra, "retry_at_ts": u}
                        round_retry_secs.append(ra)
                        earliest_retry_at = u if earliest_retry_at is None else min(earliest_retry_at, u)
                    else:
                        provider_states[name] = {"state": f"http_{exc.code}"}
                except Exception as exc:
                    reason = str(exc) if type(exc) is ValueError else type(exc).__name__
                    errors.append(f"{name}: {reason[:100]}")
                    provider_states[name] = {"state": "invalid_response" if isinstance(exc, ValueError) else "error"}

            if round_retry_secs:
                min_retry_after = min(round_retry_secs)
            # Only perform an inline retry wait if Retry-After is short (<= MAX_INLINE_WAIT_SEC) and attempt < 2!
            if attempt < 2 and round_retry_secs:
                desired_wait = min(round_retry_secs)
                if desired_wait <= MAX_INLINE_WAIT_SEC:
                    wait_with_jitter = min(MAX_INLINE_WAIT_SEC, desired_wait + random.uniform(0.5, 2.5))
                    print(
                        f"[LLM] Tạm chờ {wait_with_jitter:.1f}s theo Retry-After/backoff "
                        f"({'503 quá tải' if saw_503 and not saw_429 else '429/503'}, lần {attempt+1}/2)...",
                        flush=True,
                    )
                    self._sleep(wait_with_jitter)
                    continue
            if not tried_any:
                break
            break

        now_end = float(self._clock())
        if saw_503 and not saw_429:
            final_state = "overloaded"
            fallback_s = DEFAULT_503_COOLDOWN_SEC
        elif saw_429:
            final_state = "quota_exhausted"
            fallback_s = DEFAULT_429_COOLDOWN_SEC
        else:
            final_state = "unverified"
            fallback_s = 60.0

        retry_at = earliest_retry_at if (earliest_retry_at and earliest_retry_at > now_end) else (now_end + (min_retry_after or fallback_s))
        retry_sec = max(1.0, retry_at - now_end)
        kind_lbl = "JSON " if want_json else ""
        raise LLMUnavailableError(
            f"Tất cả nguồn AI miễn phí {kind_lbl}hiện không sẵn sàng ({final_state}, thử lại sau {_vn_str(retry_at)}):\n"
            + "\n".join(errors),
            state=final_state,
            retry_after_sec=retry_sec,
            retry_at_ts=retry_at,
            provider_states=provider_states,
            errors=errors,
        )

    def generate(
        self,
        prompt: str,
        system: str = "",
        images: list[str | Path] | None = None,
        want_json: bool = False,
        high_iq: bool = True,
    ) -> tuple[str, str]:
        return self._run_chain(
            prompt, system=system, images=images, want_json=want_json, high_iq=high_iq, expect_dict=False
        )

    def generate_json(
        self,
        prompt: str,
        system: str = "",
        images: list[str | Path] | None = None,
        high_iq: bool = True,
        expect_dict: bool = True,
    ) -> tuple[Any, str]:
        return self._run_chain(
            prompt, system=system, images=images, want_json=True, high_iq=high_iq, expect_dict=expect_dict
        )


def _coerce_json_dict(parsed: Any) -> dict[str, Any]:
    """Ensure LLM JSON output is always a dict, unwrapping/wrapping common Gemini list shapes."""
    if isinstance(parsed, dict):
        return parsed
    if isinstance(parsed, list):
        dicts = [x for x in parsed if isinstance(x, dict)]
        if dicts and all("id" in x and "shots" in x for x in dicts):
            return {"edits": dicts}
        if len(dicts) == 1 and any(k in dicts[0] for k in ("beats", "concepts", "title", "pick", "recommended", "passed")):
            return dicts[0]
        if dicts and any(("clips" in x or "text" in x) for x in dicts):
            return {"beats": dicts}
        if dicts and any(("hook_line1" in x or "unique_premise" in x) for x in dicts):
            return {"concepts": dicts}
        if dicts:
            return dicts[0]
    raise ValueError(f"LLM trả JSON không phải object ({type(parsed).__name__})")
