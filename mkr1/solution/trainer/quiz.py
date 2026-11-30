"""Генерація питань за матеріалом, перевірка їх якості та оцінювання відповідей."""
from __future__ import annotations

import re
import uuid

from . import llm
from .materials import Material

PROMPT_VERSION = "q3"
TYPES = {
    "single": "одна правильна відповідь із 4 варіантів",
    "multi": "кілька правильних (2–3 з 5 варіантів)",
    "truefalse": "твердження «Правда/Неправда»",
    "match": "відповідність: 3–4 пари «термін → визначення»",
}

SYSTEM = """Ти — викладач університету, що складає тренувальний тест для студента за ЙОГО навчальним матеріалом
(лекція, методичка, слайди). Пиши українською. Стиль — як у тестах Moodle.

Правила:
1. Кожне питання має спиратися ЛИШЕ на наданий матеріал. Жодних фактів «з голови».
2. До кожного питання дай "quote" — ДОСЛІВНИЙ суцільний фрагмент матеріалу (одне речення або його частина,
   15–200 символів, без скорочень «...» і без власних перефразувань), який підтверджує правильну відповідь,
   і "source" — де це в матеріалі: «стор. N», «слайд N» або номер і назва розділу.
3. Перевіряй розуміння, а не лише запам'ятовування: порівняння понять, «що станеться, якщо», застосування до прикладу,
   типові помилки. Не більше третини питань — на просте визначення.
4. Неправильні варіанти — правдоподібні (типові плутанини з цього ж матеріалу), але однозначно хибні.
   Без «усі відповіді правильні» / «жодна з відповідей». Варіанти не повинні підказувати відповідь довжиною.
5. "explanation" — 1–3 речення: чому правильна відповідь правильна і в чому пастка неправильних.
6. "topic" — коротка назва підтеми (2–5 слів), однакова для питань однієї підтеми.
7. Не повторюй питання зі списку «вже були».

Формат — ЛИШЕ JSON:
{"questions": [
 {"type": "single"|"multi"|"truefalse", "topic": "...", "question": "...",
  "options": ["...", "..."], "correct": [індекси з 0], "explanation": "...", "source": "...", "quote": "..."},
 {"type": "match", "topic": "...", "question": "Установіть відповідність ...",
  "left": ["термін1", ...], "right": ["визначення A", ...], "correct": [індекс у right для кожного left],
  "explanation": "...", "source": "...", "quote": "..."}
]}
Для truefalse: options = ["Правда", "Неправда"]. Для match: right — перемішані, тієї ж довжини, що й left."""


def build_user_prompt(mat: Material, n: int, types: list[str], weak: list[str], seen: list[str]) -> str:
    t = ", ".join(f"{k} ({TYPES[k]})" for k in types if k in TYPES) or "single"
    parts = [f"Склади {n} питань. Типи (розподіли приблизно порівну): {t}."]
    if weak:
        parts.append("Студент помилявся в підтемах: " + "; ".join(weak[:8]) +
                     ". Приблизно половину питань присвяти саме їм (інші формулювання, ніж раніше).")
    if seen:
        parts.append("Вже були (не повторюй):\n- " + "\n- ".join(s[:150] for s in seen[-40:]))
    if mat.has_text:
        parts.append(f"=== МАТЕРІАЛ «{mat.name}» ===\n{mat.text}")
    else:
        parts.append(f"Матеріал «{mat.name}» — у доданому PDF (номери сторінок — як у PDF).")
    return "\n\n".join(parts)


def _words(s: str) -> list[str]:
    """Лише слова в нижньому регістрі: розмітка Markdown, лапки, тире й пробіли не впливають на порівняння."""
    s = s.lower().replace("’", "'").replace("ʼ", "'")
    return re.findall(r"[\w']+", s)


def _ngrams(words: list[str], n: int = 3) -> set[tuple]:
    return {tuple(words[i:i + n]) for i in range(len(words) - n + 1)}


def quote_score(quote: str, text: str) -> float | None:
    """Частка триграм слів цитати, які є в матеріалі (0..1). Скорочення «...» / «(...)» розбивають цитату на частини."""
    if not text.strip():
        return None
    tgrams = _ngrams(_words(text))
    frags = [f for f in re.split(r"\(?\s*(?:\.\.\.|…)\s*\)?", quote) if len(_words(f)) >= 3]
    grams = [g for f in frags for g in _ngrams(_words(f))]
    if not grams:
        return 0.0
    return sum(g in tgrams for g in grams) / len(grams)


def quote_found(quote: str, text: str, threshold: float = 0.8) -> bool | None:
    """Чи справді цитата є в матеріалі (None — тексту немає, напр. скан PDF)."""
    sc = quote_score(quote, text)
    return None if sc is None else sc >= threshold


def validate(q: dict, text: str) -> tuple[dict | None, list[str]]:
    """Повертає нормалізоване питання або None + список проблем."""
    issues: list[str] = []
    typ = q.get("type", "single")
    if typ not in TYPES:
        return None, [f"невідомий тип {typ}"]
    if not str(q.get("question", "")).strip():
        return None, ["порожнє питання"]
    corr = q.get("correct", [])
    if isinstance(corr, int):
        corr = [corr]
    try:
        corr = [int(c) for c in corr]
    except (TypeError, ValueError):
        return None, ["некоректне поле correct"]
    if typ == "match":
        left, right = q.get("left") or [], q.get("right") or []
        if len(left) < 2 or len(left) != len(right) or len(corr) != len(left) \
                or sorted(corr) != list(range(len(right))):
            return None, ["зіпсована відповідність"]
    else:
        opts = [str(o).strip() for o in q.get("options") or []]
        if typ == "truefalse":
            opts = ["Правда", "Неправда"]
        if len(opts) < 2 or len(set(o.lower() for o in opts)) != len(opts):
            return None, ["варіанти відсутні або повторюються"]
        if not corr or any(c < 0 or c >= len(opts) for c in corr):
            return None, ["індекс правильної відповіді поза межами"]
        if typ in ("single", "truefalse") and len(corr) != 1:
            return None, ["для single/truefalse має бути рівно 1 правильна"]
        q["options"] = opts
    q["correct"] = sorted(corr) if typ != "match" else corr
    found = quote_found(q.get("quote", ""), text)
    q["grounded"] = found
    if found is False:
        issues.append("цитату не знайдено в матеріалі")
    q["id"] = uuid.uuid4().hex[:8]
    q.setdefault("topic", "загальне")
    return q, issues


def generate(mat: Material, n: int = 10, types: list[str] | None = None, weak: list[str] | None = None,
             seen: list[str] | None = None, provider: str | None = None, call=None) -> dict:
    call = call or llm.call
    types = types or ["single", "multi", "truefalse"]
    r = call(SYSTEM, build_user_prompt(mat, n, types, weak or [], seen or []),
             None if mat.has_text else mat.pdf_bytes, provider)
    data = llm.parse_json(r.text)
    raw = data.get("questions", data) if isinstance(data, dict) else data
    good, rejected = [], []
    for q in raw if isinstance(raw, list) else []:
        v, issues = validate(dict(q), mat.text)
        if v is None:
            rejected.append({"question": str(q.get("question", ""))[:120], "issues": issues})
        else:
            v["issues"] = issues
            good.append(v)
    return {"questions": good, "rejected": rejected, "model": r.model, "tokens_in": r.tokens_in,
            "tokens_out": r.tokens_out, "llm_seconds": r.seconds, "retries": r.retries}


def grade(q: dict, answer) -> float:
    """Бал 0..1 як у Moodle: multi — частковий (правильні мінус хибні), match — частка правильних пар."""
    corr = q["correct"]
    if q["type"] == "match":
        ans = list(answer or [])
        return sum(1 for i, c in enumerate(corr) if i < len(ans) and ans[i] is not None and int(ans[i]) == c) / len(corr)
    ans = {int(a) for a in (answer if isinstance(answer, list) else [answer]) if a is not None}
    if q["type"] in ("single", "truefalse"):
        return 1.0 if ans == set(corr) else 0.0
    hits = len(ans & set(corr))
    wrong = len(ans - set(corr))
    return max(0.0, (hits - wrong) / len(corr))


def public(q: dict) -> dict:
    """Питання без правильної відповіді — для показу до відповіді."""
    keys = ("id", "type", "topic", "question", "options", "left", "right")
    return {k: q[k] for k in keys if k in q}
