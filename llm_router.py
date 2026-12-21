#!/usr/bin/env python3
"""
Multi-provider 100% FREE LLM Router with Vision + JSON + Auto-Failover.

Priority order (0 VND forever — skips any provider without key/server):
  1. Google Gemini Free Tier (aistudio.google.com — supports multi-key rotation + Vision + 1M context)
  2. Groq Free Tier (console.groq.com — Llama 4 Scout Vision / Llama 3.3 70B, 14,400 req/day)
  3. Cerebras Free Tier (cloud.cerebras.ai — Qwen 3 / Llama 3.3 70B, 1M tokens/day)
  4. OpenRouter :free models (openrouter.ai — DeepSeek R1/V3, Qwen3, Llama 4 :free)
  5. GitHub Models Free (models.github.ai — GPT-4.1 / DeepSeek-R1 with free GitHub PAT)
  6. Local Ollama (http://localhost:11434 — 100% offline unlimited forever)
"""
from __future__ import annotations

import base64
import json
import os
import re
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any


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


def _http_json(url: str, payload: dict, headers: dict[str, str], timeout: int = 120) -> dict:
    req = urllib.request.Request(
        url,
        data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
        headers={"Content-Type": "application/json", **headers},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _extract_json(text: str) -> Any:
    s = text.strip()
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


class FreeLLMRouter:
    """Zero-cost multi-provider router with automatic 429/5xx failover and 404 model caching."""

    def __init__(self) -> None:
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

    def _ollama_alive(self) -> bool:
        try:
            with urllib.request.urlopen(f"{self.ollama_url}/api/tags", timeout=2) as r:
                return r.status == 200
        except Exception:
            return False

    def status(self) -> dict[str, Any]:
        return {
            "gemini_free_keys": len(self.gemini_keys),
            "groq_free_keys": len(self.groq_keys),
            "cerebras_free_keys": len(self.cerebras_keys),
            "openrouter_free_keys": len(self.openrouter_keys),
            "github_models_keys": len(self.github_tokens),
            "ollama_local_alive": self._ollama_alive(),
            "ready": bool(
                self.gemini_keys
                or self.groq_keys
                or self.cerebras_keys
                or self.openrouter_keys
                or self.github_tokens
                or self._ollama_alive()
            ),
        }

    def _call_gemini(
        self, key: str, model: str, system: str, prompt: str, images: list[Path], want_json: bool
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
        res = _http_json(url, body, headers={"x-goog-api-key": key})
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
        res = _http_json(f"{base_url.rstrip('/')}/chat/completions", body, headers=headers)
        return res["choices"][0]["message"]["content"]

    def _call_ollama(self, system: str, prompt: str, images: list[Path], want_json: bool) -> str:
        model = self.ollama_vision_model if images else self.ollama_model
        user_msg: dict[str, Any] = {"role": "user", "content": prompt}
        if images:
            user_msg["images"] = [_b64_image(img)[1] for img in images]
        msgs = ([{"role": "system", "content": system}] if system else []) + [user_msg]
        body: dict[str, Any] = {"model": model, "messages": msgs, "stream": False}
        if want_json:
            body["format"] = "json"
        res = _http_json(f"{self.ollama_url}/api/chat", body, headers={}, timeout=300)
        return res["message"]["content"]

    def _build_chain(self, need_vision: bool, high_iq: bool) -> list[tuple[str, Any]]:
        chain: list[tuple[str, Any]] = []

        # 1. Gemini Free Tier (prioritize verified live pools first; skip dead 404 models automatically)
        gemini_models = (
            [
                "gemini-2.5-flash",
                "gemini-3.5-flash-lite",
                "gemini-3.1-flash-lite",
                "gemini-2.5-flash-lite",
                "gemini-3.5-flash",
                "gemini-3-flash-preview",
                "gemini-3.6-flash",
                "gemini-3.7-flash",
                "gemini-3.8-flash",
            ]
            if high_iq
            else [
                "gemini-3.5-flash-lite",
                "gemini-3.1-flash-lite",
                "gemini-2.5-flash-lite",
                "gemini-2.5-flash",
                "gemini-3.5-flash",
                "gemini-3-flash-preview",
                "gemini-3.6-flash",
                "gemini-3.7-flash",
                "gemini-3.8-flash",
            ]
        )
        if not need_vision:
            gemini_models.extend(["gemma-4-31b-it", "gemma-4-26b-a4b-it"])
        for m in gemini_models:
            for idx, k in enumerate(self.gemini_keys):
                name = f"gemini:{m}#k{idx+1}"
                if name not in self._dead_providers:
                    chain.append((name, lambda s, p, imgs, j, k=k, m=m: self._call_gemini(k, m, s, p, imgs, j)))

        # 2. Groq Free Tier (Llama 4 Scout supports vision; Llama 3.3 70B text)
        groq_models = ["meta-llama/llama-4-scout-17b-16e-instruct"] if need_vision else [
            "llama-3.3-70b-versatile",
            "meta-llama/llama-4-scout-17b-16e-instruct",
        ]
        for m in groq_models:
            for idx, k in enumerate(self.groq_keys):
                name = f"groq:{m}#k{idx+1}"
                if name not in self._dead_providers:
                    chain.append((
                        name,
                        lambda s, p, imgs, j, k=k, m=m: self._call_openai_compat("https://api.groq.com/openai/v1", k, m, s, p, imgs, j),
                    ))

        # 3. Cerebras Free Tier (text-only ultra fast, 1M tokens/day)
        if not need_vision:
            for m in ["qwen-3-235b-a22b", "llama-3.3-70b"]:
                for idx, k in enumerate(self.cerebras_keys):
                    name = f"cerebras:{m}#k{idx+1}"
                    if name not in self._dead_providers:
                        chain.append((
                            name,
                            lambda s, p, imgs, j, k=k, m=m: self._call_openai_compat("https://api.cerebras.ai/v1", k, m, s, p, [], j),
                        ))

        # 4. OpenRouter :free models
        or_models = (
            ["meta-llama/llama-4-maverick:free", "google/gemini-2.0-flash-exp:free"]
            if need_vision
            else ["deepseek/deepseek-r1:free", "qwen/qwen3-235b-a22b:free", "meta-llama/llama-4-maverick:free"]
        )
        for m in or_models:
            for idx, k in enumerate(self.openrouter_keys):
                name = f"openrouter:{m}#k{idx+1}"
                if name not in self._dead_providers:
                    chain.append((
                        name,
                        lambda s, p, imgs, j, k=k, m=m: self._call_openai_compat(
                            "https://openrouter.ai/api/v1", k, m, s, p, imgs, j,
                            extra_headers={"HTTP-Referer": "https://github.com/zero-cost-anime-agent", "X-Title": "Zero-Cost Anime Agent"},
                        ),
                    ))

        # 5. GitHub Models Free
        gh_models = ["openai/gpt-4.1-mini"] if need_vision else ["openai/gpt-4.1", "deepseek/DeepSeek-R1"]
        for m in gh_models:
            for idx, k in enumerate(self.github_tokens):
                name = f"github:{m}#k{idx+1}"
                if name not in self._dead_providers:
                    chain.append((
                        name,
                        lambda s, p, imgs, j, k=k, m=m: self._call_openai_compat("https://models.github.ai/inference", k, m, s, p, imgs, j),
                    ))

        # 6. Local Ollama offline unlimited
        if self._ollama_alive():
            chain.append((f"ollama:{self.ollama_vision_model if need_vision else self.ollama_model}", self._call_ollama))

        return chain

    def generate(
        self,
        prompt: str,
        system: str = "",
        images: list[str | Path] | None = None,
        want_json: bool = False,
        high_iq: bool = True,
    ) -> tuple[str, str]:
        img_paths = [Path(x) for x in (images or []) if Path(x).is_file()]
        chain = self._build_chain(need_vision=bool(img_paths), high_iq=high_iq)
        if not chain:
            raise RuntimeError(
                "Chưa có key LLM miễn phí hoặc Ollama local!\n"
                "Lấy 1 key miễn phí 0đ không cần thẻ trong 10 giây tại:\n"
                "  - Google Gemini (mạnh nhất, xem được ảnh): https://aistudio.google.com/apikey -> GEMINI_API_KEY\n"
                "  - Groq (siêu nhanh, 14.4k req/ngày): https://console.groq.com/keys -> GROQ_API_KEY\n"
                "  - OpenRouter (:free DeepSeek/Qwen3): https://openrouter.ai/keys -> OPENROUTER_API_KEY\n"
                "Hoặc cài Ollama chạy offline 0đ vĩnh viễn: https://ollama.com"
            )

        errors: list[str] = []
        for attempt, wait_s in enumerate((15.0, 35.0, 0.0)):
            hit_transient = False
            errors = []
            for name, fn in chain:
                if name in self._dead_providers:
                    continue
                try:
                    text = fn(system, prompt, img_paths, want_json)
                    if text and text.strip():
                        return text, name
                except urllib.error.HTTPError as exc:
                    raw = exc.read().decode("utf-8", errors="replace")[:200]
                    errors.append(f"{name}: HTTP {exc.code} {raw}")
                    if exc.code == 404:
                        self._dead_providers.add(name)
                    elif exc.code in (429, 500, 502, 503, 504):
                        hit_transient = True
                        time.sleep(1.2)
                except Exception as exc:
                    errors.append(f"{name}: {exc}")
                    hit_transient = True
            if wait_s > 0 and hit_transient:
                print(f"[LLM] Tạm chờ {int(wait_s)} giây để làm mới hạn mức miễn phí (429/503, lần {attempt+1}/2)...", flush=True)
                time.sleep(wait_s)
                continue
            break
        raise RuntimeError("Tất cả provider miễn phí đều lỗi/hết hạn mức:\n" + "\n".join(errors))

    def generate_json(
        self,
        prompt: str,
        system: str = "",
        images: list[str | Path] | None = None,
        high_iq: bool = True,
        expect_dict: bool = True,
    ) -> tuple[Any, str]:
        img_paths = [Path(x) for x in (images or []) if Path(x).is_file()]
        chain = self._build_chain(need_vision=bool(img_paths), high_iq=high_iq)
        if not chain:
            return self.generate(prompt, system=system, images=images, want_json=True, high_iq=high_iq)

        errors: list[str] = []
        for attempt, wait_s in enumerate((15.0, 35.0, 0.0)):
            hit_transient = False
            errors = []
            for name, fn in chain:
                if name in self._dead_providers:
                    continue
                try:
                    text = fn(system, prompt, img_paths, True)
                    if not text or not text.strip():
                        continue
                    parsed = _extract_json(text)
                    if expect_dict:
                        parsed = _coerce_json_dict(parsed)
                    return parsed, name
                except urllib.error.HTTPError as exc:
                    raw = exc.read().decode("utf-8", errors="replace")[:200]
                    errors.append(f"{name}: HTTP {exc.code} {raw}")
                    if exc.code == 404:
                        self._dead_providers.add(name)
                    elif exc.code in (429, 500, 502, 503, 504):
                        hit_transient = True
                        time.sleep(1.2)
                except Exception as exc:
                    errors.append(f"{name}: {exc}")
                    hit_transient = True
            if wait_s > 0 and hit_transient:
                print(f"[LLM] Tạm chờ {int(wait_s)} giây để làm mới hạn mức JSON miễn phí (429/503, lần {attempt+1}/2)...", flush=True)
                time.sleep(wait_s)
                continue
            break
        raise RuntimeError("Tất cả provider miễn phí đều lỗi/hết hạn mức JSON:\n" + "\n".join(errors))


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
