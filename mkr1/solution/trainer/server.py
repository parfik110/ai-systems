"""Локальний веб-сервер тренажера (лише стандартна бібліотека Python)."""
from __future__ import annotations

import json
import time
import traceback
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

from . import config, llm, materials, quiz, store

WEB = config.ROOT / "web"
SESSIONS: dict[str, dict] = {}


def cost(tin: int, tout: int) -> float:
    return round(tin / 1e6 * config.PRICE_IN + tout / 1e6 * config.PRICE_OUT, 5)


def api_quiz(body: dict) -> dict:
    mid = body["material"]
    t0 = time.time()
    print(f"Генерую {body.get('n', 10)} питань з «{mid}»...", flush=True)
    mat = materials.load(mid, body.get("pages"))
    if not mat.has_text and not mat.pdf_bytes:
        raise ValueError("З матеріалу не вдалося дістати текст")
    weak = store.weak_topics(mid) if body.get("focus_weak", True) else []
    res = quiz.generate(mat, int(body.get("n", 10)), body.get("types"), weak, store.seen_questions(mid))
    if not res["questions"]:
        raise llm.LLMError("Модель не повернула жодного коректного питання — спробуйте ще раз")
    sid = uuid.uuid4().hex[:8]
    sess = {"session": sid, "material": mid, "pages": body.get("pages") or "", "weak_used": weak, **res}
    SESSIONS[sid] = sess
    store.save_questions(sid, sess)
    grounded = [q["grounded"] for q in res["questions"]]
    store.log({"type": "quiz", "session": sid, "material": mid, "pages": sess["pages"], "model": res["model"],
               "requested": int(body.get("n", 10)), "valid": len(res["questions"]), "rejected": len(res["rejected"]),
               "grounded": sum(g is True for g in grounded), "ungrounded": sum(g is False for g in grounded),
               "weak_topics_used": weak, "tokens_in": res["tokens_in"], "tokens_out": res["tokens_out"],
               "seconds": round(time.time() - t0, 2), "retries": res.get("retries", 0), "cost_usd_if_paid": cost(res["tokens_in"], res["tokens_out"]),
               "pdf_mode": not mat.has_text, "truncated": mat.truncated, "prompt_version": quiz.PROMPT_VERSION})
    print(f"Готово за {round(time.time() - t0)} с: {len(res['questions'])} питань", flush=True)
    return {"session": sid, "questions": [quiz.public(q) for q in res["questions"]], "weak_topics": weak,
            "rejected": len(res["rejected"]), "seconds": round(time.time() - t0, 1), "truncated": mat.truncated,
            "tokens": res["tokens_in"] + res["tokens_out"]}


def _session(sid: str) -> dict:
    s = SESSIONS.get(sid) or store.load_questions(sid)
    if not s:
        raise KeyError("Сесію не знайдено")
    SESSIONS[sid] = s
    return s


def api_answer(body: dict) -> dict:
    s = _session(body["session"])
    q = next(x for x in s["questions"] if x["id"] == body["qid"])
    score = quiz.grade(q, body.get("answer"))
    s.setdefault("answers", {})[q["id"]] = score
    store.log({"type": "answer", "session": s["session"], "material": s["material"], "qid": q["id"],
               "qtype": q["type"], "topic": q["topic"], "score": round(score, 3), "seconds": body.get("seconds")})
    return {"score": score, "correct": q["correct"], "explanation": q.get("explanation", ""),
            "source": q.get("source", ""), "quote": q.get("quote", ""), "grounded": q.get("grounded")}


def api_flag(body: dict) -> dict:
    s = _session(body["session"])
    q = next(x for x in s["questions"] if x["id"] == body["qid"])
    store.log({"type": "flag", "session": s["session"], "material": s["material"], "qid": q["id"],
               "reason": body.get("reason", ""), "question": q["question"][:200], "grounded": q.get("grounded")})
    return {"ok": True}


def api_finish(body: dict) -> dict:
    s = _session(body["session"])
    answers = s.get("answers", {})
    by_topic: dict[str, list[float]] = {}
    for q in s["questions"]:
        if q["id"] in answers:
            by_topic.setdefault(q["topic"], []).append(answers[q["id"]])
    total = len(answers)
    score = round(sum(answers.values()), 2)
    topics = {k: round(sum(v) / len(v), 2) for k, v in by_topic.items()}
    store.log({"type": "finish", "session": s["session"], "material": s["material"], "answered": total,
               "score": score, "percent": round(100 * score / total, 1) if total else 0,
               "by_topic": topics, "minutes": body.get("minutes")})
    return {"score": score, "total": total, "by_topic": topics, "weak_topics": store.weak_topics(s["material"]),
            "progress": [{"ts": e["ts"], "percent": e["percent"]} for e in store.progress(s["material"])]}


def api_progress(q: dict) -> dict:
    mid = (q.get("material") or [None])[0]
    rows = store.progress(mid)
    return {"sessions": [{"ts": e["ts"], "material": e["material"], "percent": e["percent"], "answered": e["answered"]}
                         for e in rows],
            "topics": store.topic_stats(mid) if mid else {}}


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def _send(self, code: int, data, ctype="application/json; charset=utf-8"):
        raw = data if isinstance(data, bytes) else json.dumps(data, ensure_ascii=False).encode()
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def do_GET(self):
        u = urlparse(self.path)
        if u.path in ("/", "/index.html"):
            return self._send(200, (WEB / "index.html").read_bytes(), "text/html; charset=utf-8")
        if u.path == "/api/materials":
            return self._send(200, {"materials": materials.list_materials(), "provider": config.LLM_PROVIDER,
                                    "model": {"gemini": config.GEMINI_MODEL, "ollama": config.OLLAMA_MODEL}.get(config.LLM_PROVIDER, "demo"), "has_key": bool(config.GEMINI_API_KEY)})
        if u.path == "/api/progress":
            return self._send(200, api_progress(parse_qs(u.query)))
        self._send(404, {"error": "not found"})

    def do_POST(self):
        routes = {"/api/quiz": api_quiz, "/api/answer": api_answer, "/api/flag": api_flag, "/api/finish": api_finish}
        fn = routes.get(urlparse(self.path).path)
        if not fn:
            return self._send(404, {"error": "not found"})
        try:
            body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}")
            self._send(200, fn(body))
        except (llm.LLMError, ValueError, KeyError, FileNotFoundError) as e:
            store.log({"type": "error", "endpoint": self.path, "error": str(e)[:300]})
            self._send(400, {"error": str(e)})
        except Exception as e:  # noqa: BLE001
            traceback.print_exc()
            self._send(500, {"error": f"{type(e).__name__}: {e}"})


def serve(port: int = config.PORT) -> ThreadingHTTPServer:
    return ThreadingHTTPServer(("127.0.0.1", port), Handler)
