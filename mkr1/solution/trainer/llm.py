"""Клієнти LLM без SDK: Gemini (REST), Ollama (локально), demo (без мережі — готові питання)."""
from __future__ import annotations

import base64
import json
import time
import urllib.error
import urllib.request
from dataclasses import dataclass

from . import config


class LLMError(RuntimeError):
    pass


@dataclass
class LLMResult:
    text: str
    model: str
    tokens_in: int = 0
    tokens_out: int = 0
    seconds: float = 0.0
    retries: int = 0


def _post(url: str, body: dict, headers: dict, timeout: int = 600) -> dict:
    req = urllib.request.Request(url, data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json", **headers})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode())


def gemini(system: str, user: str, pdf: bytes | None = None, retries: int = 3) -> LLMResult:
    if not config.GEMINI_API_KEY:
        raise LLMError("Немає GEMINI_API_KEY у solution/.env (безкоштовний ключ: https://aistudio.google.com/apikey)")
    parts = []
    if pdf:
        parts.append({"inline_data": {"mime_type": "application/pdf", "data": base64.b64encode(pdf).decode()}})
    parts.append({"text": user})
    body = {"systemInstruction": {"parts": [{"text": system}]},
            "contents": [{"role": "user", "parts": parts}],
            "generationConfig": {"temperature": config.TEMPERATURE, "responseMimeType": "application/json"}}
    if config.THINKING != "off":
        body["generationConfig"]["thinkingConfig"] = {"thinkingLevel": config.THINKING}
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{config.GEMINI_MODEL}:generateContent"
    t0 = time.time()
    attempt = 0
    while True:
        try:
            resp = _post(url, body, {"x-goog-api-key": config.GEMINI_API_KEY})
            break
        except urllib.error.HTTPError as e:
            msg = e.read().decode(errors="replace")[:400]
            if e.code == 400 and "thinking" in msg.lower() and "thinkingConfig" in body["generationConfig"]:
                body["generationConfig"].pop("thinkingConfig")   # модель без такого параметра — пробуємо без нього
                continue
            if e.code in (429, 500, 503) and attempt < retries:
                attempt += 1
                print(f"Gemini {e.code}, повтор {attempt} з {retries}...", flush=True)
                time.sleep(min(40, 5 * 2 ** attempt))
                continue
            if e.code == 429:
                raise LLMError("Ліміт безкоштовного тарифу Gemini вичерпано, спробуйте за хвилину") from e
            raise LLMError(f"Gemini HTTP {e.code}: {msg}") from e
        except urllib.error.URLError as e:
            raise LLMError(f"Немає з'єднання з Gemini: {e.reason}") from e
    cands = resp.get("candidates") or []
    if not cands:
        raise LLMError("Gemini не повернув відповіді: " + json.dumps(resp, ensure_ascii=False)[:300])
    text = "".join(p.get("text", "") for p in cands[0].get("content", {}).get("parts", []) if not p.get("thought"))
    um = resp.get("usageMetadata", {})
    return LLMResult(text, config.GEMINI_MODEL, um.get("promptTokenCount", 0),
                     um.get("candidatesTokenCount", 0) + um.get("thoughtsTokenCount", 0), round(time.time() - t0, 2),
                     attempt)


def ollama(system: str, user: str, pdf: bytes | None = None) -> LLMResult:
    if pdf:
        raise LLMError("Ollama не читає сканований PDF — потрібен текстовий PDF або Gemini")
    body = {"model": config.OLLAMA_MODEL, "stream": False, "format": "json",
            "options": {"temperature": config.TEMPERATURE, "num_ctx": 32768},
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}]}
    t0 = time.time()
    try:
        r = _post(config.OLLAMA_URL.rstrip("/") + "/api/chat", body, {}, timeout=900)
    except (urllib.error.URLError, ConnectionError) as e:
        raise LLMError(f"Ollama недоступна ({config.OLLAMA_URL})") from e
    return LLMResult(r.get("message", {}).get("content", ""), config.OLLAMA_MODEL,
                     r.get("prompt_eval_count", 0), r.get("eval_count", 0), round(time.time() - t0, 2))


def demo(system: str, user: str, pdf: bytes | None = None) -> LLMResult:
    """Режим без ключа: готовий набір питань до прикладу materials/Приклад_Alloy.md."""
    data = (config.ROOT / "tests" / "demo_questions.json").read_text(encoding="utf-8")
    return LLMResult(data, "demo", 0, 0, 0.5)


def call(system: str, user: str, pdf: bytes | None = None, provider: str | None = None) -> LLMResult:
    provider = (provider or config.LLM_PROVIDER).lower()
    fn = {"gemini": gemini, "ollama": ollama, "demo": demo}.get(provider)
    if not fn:
        raise LLMError(f"Невідомий провайдер {provider}")
    return fn(system, user, pdf)


def parse_json(text: str):
    t = text.strip()
    if t.startswith("```"):
        t = t.split("\n", 1)[1] if "\n" in t else t
        t = t.rsplit("```", 1)[0]
    i = min([x for x in (t.find("{"), t.find("[")) if x >= 0], default=-1)
    if i < 0:
        raise LLMError("Відповідь моделі не містить JSON")
    return json.loads(t[i:t.rfind("}" if t[i] == "{" else "]") + 1])
