"""Зведення журналу для report.md і ручна перевірка якості питань.

    python stats.py                      # таблиці «до/після», прогрес, якість, вартість (Markdown)
    python stats.py --review 20          # вибрати 20 випадкових згенерованих питань у evidence/review.csv
    python stats.py --review-result      # порахувати результат, коли в review.csv заповнено колонку «коректне»
"""
import argparse
import csv
import json
import random
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")
from trainer import config, materials, quiz, store  # noqa: E402

REVIEW = config.EVIDENCE / "review.csv"
avg = lambda xs: round(sum(xs) / len(xs), 2) if xs else None  # noqa: E731


def real_events():
    """Без демо-режиму: лише сесії, згенеровані справжньою моделлю."""
    ev = store.events()
    demo = {e["session"] for e in ev if e["type"] == "quiz" and e.get("model") == "demo"}
    return [e for e in ev if e.get("session") not in demo]


def regrounded(quizzes):
    """Повторна перевірка цитат поточним алгоритмом (якщо файл матеріалу ще лежить у materials/)."""
    res, cache = [], {}
    for q in quizzes:
        data = store.load_questions(q["session"])
        if not data:
            continue
        if q["material"] not in cache:
            try:
                cache[q["material"]] = materials.load(q["material"], q.get("pages") or None).text
            except Exception:  # noqa: BLE001
                cache[q["material"]] = ""
        for x in data["questions"]:
            res.append((q["model"], quiz.quote_found(x.get("quote", ""), cache[q["material"]])))
    return res


def summary():
    ev = real_events()
    quizzes = [e for e in ev if e["type"] == "quiz"]
    fins = [e for e in ev if e["type"] == "finish"]
    answers = [e for e in ev if e["type"] == "answer"]
    flags = [e for e in ev if e["type"] == "flag"]
    errors = [e for e in ev if e["type"] == "error"]
    if not quizzes:
        sys.exit("У журналі ще немає сесій.")
    days = sorted({e["ts"][:10] for e in quizzes})
    print(f"## Використання\n\nПеріод: {days[0]} — {days[-1]} ({len(days)} дн.); згенеровано тестів: {len(quizzes)}; "
          f"завершено сесій: {len(fins)}; відповідей: {len(answers)}; матеріалів: {len({e['material'] for e in quizzes})}\n")

    print("## Сесії\n\n| # | Час | Матеріал | Модель | Питань | Результат | Тривалість, хв |\n|---|---|---|---|---|---|---|")
    model_of = {q["session"]: q["model"] for q in quizzes}
    for i, f in enumerate(fins, 1):
        print(f"| {i} | {f['ts'][5:16].replace('T', ' ')} | {f['material'][:40]} | {model_of.get(f['session'], '')} | "
              f"{f['answered']} | {f['percent']}% | {f.get('minutes')} |")
    print("\n## Прогрес за матеріалами\n\n| Матеріал | Сесій | Перша | Остання | Найкраща |\n|---|---|---|---|---|")
    by = defaultdict(list)
    for f in fins:
        by[f["material"]].append(f["percent"])
    for m, v in by.items():
        print(f"| {m} | {len(v)} | {v[0]}% | {v[-1]}% | {max(v)}% |")

    gen = [q["valid"] for q in quizzes]
    req = [q["requested"] for q in quizzes]
    grounded = sum(q["grounded"] for q in quizzes)
    ungrounded = sum(q["ungrounded"] for q in quizzes)
    print("\n## Якість генерації\n")
    print(f"- коректних за структурою: {sum(gen)} з {sum(gen) + sum(q['rejected'] for q in quizzes)} "
          f"(відкинуто автоматично: {sum(q['rejected'] for q in quizzes)}); запитано {sum(req)}")
    if grounded + ungrounded:
        print(f"- цитата знайдена в матеріалі: {grounded} з {grounded + ungrounded} "
              f"({round(100 * grounded / (grounded + ungrounded), 1)}%)")
    rg = [g for _, g in regrounded(quizzes) if g is not None]
    if rg:
        print(f"- цитата знайдена в матеріалі (повторна перевірка поточним алгоритмом): {sum(rg)} з {len(rg)} "
              f"({round(100 * sum(rg) / len(rg), 1)}%)")
    print(f"- позначено мною як некоректні (🚩): {len(flags)} з {len(answers)} показаних "
          f"({round(100 * len(flags) / len(answers), 1) if answers else 0}%)")
    if REVIEW.exists():
        review_result(quiet=True)
    print(f"- помилок API/генерації: {len(errors)}")

    print("\n## Порівняння моделей\n\n| Модель | Тестів | Питань | Сер. час генерації, с | с на питання | "
          "Токени вх+вих на тест | Цитата знайдена |\n|---|---|---|---|---|---|---|")
    rgm = defaultdict(list)
    for m, g in regrounded(quizzes):
        if g is not None:
            rgm[m].append(g)
    for m in sorted({q["model"] for q in quizzes}):
        qs = [q for q in quizzes if q["model"] == m]
        nq = sum(q["valid"] for q in qs)
        g = rgm.get(m, [])
        print(f"| {m} | {len(qs)} | {nq} | {avg([q['seconds'] for q in qs])} | "
              f"{round(sum(q['seconds'] for q in qs) / nq, 1) if nq else '—'} | "
              f"{avg([q['tokens_in'] for q in qs])} + {avg([q['tokens_out'] for q in qs])} | "
              f"{f'{sum(g)} з {len(g)} ({round(100 * sum(g) / len(g))}%)' if g else '—'} |")

    print("\n## Час і вартість генерації\n")
    print(f"- середній час генерації тесту: {avg([q['seconds'] for q in quizzes])} с "
          f"(на {avg(req)} питань)")
    print(f"- токени на тест: {avg([q['tokens_in'] for q in quizzes])} вх + {avg([q['tokens_out'] for q in quizzes])} вих")
    print(f"- вартість: $0 (безкоштовний тариф); на платному було б ≈ ${avg([q['cost_usd_if_paid'] for q in quizzes])} за тест")
    mins = [f["minutes"] for f in fins if f.get("minutes")]
    print(f"- середня тривалість сесії: {avg(mins)} хв")


def make_review(n: int):
    rows = []
    for q in real_events():
        if q["type"] == "quiz":
            data = store.load_questions(q["session"]) or {"questions": []}
            for x in data["questions"]:
                ans = "; ".join(x["options"][i] for i in x["correct"]) if x["type"] != "match" else \
                    "; ".join(f"{l} → {x['right'][c]}" for l, c in zip(x["left"], x["correct"]))
                rows.append({"material": q["material"], "type": x["type"], "question": x["question"],
                             "options": " | ".join(x.get("options") or x.get("right") or []), "answer": ans,
                             "source": x.get("source", ""), "quote_found": x.get("grounded"), "коректне": "",
                             "коментар": ""})
    random.seed(1)
    pick = random.sample(rows, min(n, len(rows)))
    with REVIEW.open("w", encoding="utf-8-sig", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(pick[0].keys()), delimiter=";")
        w.writeheader()
        w.writerows(pick)
    print(f"Записано {len(pick)} питань у {REVIEW}. Відкрийте в Excel і в колонці «коректне» поставте так/ні.")


def review_result(quiet=False):
    with REVIEW.open(encoding="utf-8-sig") as fh:
        rows = list(csv.DictReader(fh, delimiter=";"))
    done = [r for r in rows if r["коректне"].strip()]
    ok = [r for r in done if r["коректне"].strip().lower() in ("так", "+", "1", "yes", "y")]
    pref = "- " if quiet else ""
    print(f"{pref}ручна перевірка: коректних {len(ok)} з {len(done)} "
          f"({round(100 * len(ok) / len(done), 1) if done else 0}%)")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--review", type=int)
    ap.add_argument("--review-result", action="store_true")
    a = ap.parse_args()
    if a.review:
        make_review(a.review)
    elif a.review_result:
        review_result()
    else:
        summary()
