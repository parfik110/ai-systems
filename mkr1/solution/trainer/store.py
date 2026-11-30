"""Журнал сесій (evidence/sessions.jsonl), статистика по підтемах і прогрес."""
from __future__ import annotations

import datetime as dt
import json
from collections import defaultdict
from pathlib import Path

from . import config


def now() -> str:
    return dt.datetime.now().isoformat(timespec="seconds")


def log(event: dict) -> None:
    p = Path(config.LOG)
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps({"ts": now(), **event}, ensure_ascii=False) + "\n")


def events() -> list[dict]:
    p = Path(config.LOG)
    if not p.exists():
        return []
    return [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]


def save_questions(session_id: str, payload: dict) -> None:
    d = Path(config.QUESTIONS_DIR)
    d.mkdir(parents=True, exist_ok=True)
    (d / f"{session_id}.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def load_questions(session_id: str) -> dict | None:
    p = Path(config.QUESTIONS_DIR) / f"{session_id}.json"
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def topic_stats(material: str) -> dict[str, dict]:
    st: dict[str, dict] = defaultdict(lambda: {"answered": 0, "score": 0.0})
    for e in events():
        if e.get("type") == "answer" and e.get("material") == material:
            s = st[e["topic"]]
            s["answered"] += 1
            s["score"] += e["score"]
    for s in st.values():
        s["accuracy"] = round(s["score"] / s["answered"], 2) if s["answered"] else None
    return dict(st)


def weak_topics(material: str, threshold: float = 0.7) -> list[str]:
    st = topic_stats(material)
    weak = [(v["accuracy"], k) for k, v in st.items() if v["accuracy"] is not None and v["accuracy"] < threshold]
    return [k for _, k in sorted(weak)]


def seen_questions(material: str) -> list[str]:
    out = []
    for e in events():
        if e.get("type") == "quiz" and e.get("material") == material:
            q = load_questions(e["session"])
            if q:
                out += [x["question"] for x in q["questions"]]
    return out


def progress(material: str | None = None) -> list[dict]:
    """Підсумки завершених сесій (у т.ч. по одному матеріалу) у хронологічному порядку."""
    return [e for e in events() if e.get("type") == "finish" and (material is None or e.get("material") == material)]
