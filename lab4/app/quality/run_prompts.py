"""Проганяє 10 тестових конспектів через модель і зберігає відповіді (пункти 1.4 і 1.5 лабораторної).

Запуск з папки app:
    python quality/run_prompts.py --label before --model qwen3:4b
    python quality/run_prompts.py --label after  --model qwen3:4b-instruct-2507-q4_K_M

Результат: quality/answers_<label>.md — картки для кожного конспекту, час, кількість токенів
і скільки цитат справді знайдено в тексті.
"""

import argparse
import json
import os
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--label", required=True)
    parser.add_argument("--model", required=True)
    args = parser.parse_args()
    os.environ["LAB4_MODEL"] = args.model
    if "instruct" not in args.model:  # модель з міркуванням: вимикаємо їх, як у bench.py
        os.environ.setdefault("LAB4_REASONING_EFFORT", "none")
    import app  # імпорт після встановлення моделі, бо app читає LAB4_MODEL під час імпорту

    prompts = json.loads((HERE / "prompts.json").read_text(encoding="utf-8"))
    lines = [f"# Відповіді моделі `{args.model}` (мітка `{args.label}`)\n"]
    total_cards = total_verified = errors = 0
    total_s = total_tokens = 0.0
    for i, p in enumerate(prompts, 1):
        lines.append(f"## {i}. {p['topic']}\n")
        start = time.perf_counter()
        try:
            cards, n_tokens = app.generate_cards(p["text"], p["n"], lambda n: None)
        except app.AppError as e:
            errors += 1
            lines.append(f"**Помилка:** {e}\n")
            print(f"{i:>2}. {p['topic']}: ПОМИЛКА — {e}")
            continue
        sec = time.perf_counter() - start
        verified = sum(c["verified"] for c in cards)
        total_cards += len(cards)
        total_verified += verified
        total_s += sec
        total_tokens += n_tokens
        lines.append(f"_{len(cards)} карток, {sec:.1f} с, {n_tokens} токенів, цитату знайдено: {verified}/{len(cards)}_\n")
        for c in cards:
            mark = "✓" if c["verified"] else "✗"
            lines.append(f"- **{c['q']}** — {c['a']}  \n  {mark} «{c['quote']}»")
        lines.append("")
        print(f"{i:>2}. {p['topic']}: {len(cards)} карток, {sec:.1f} с, цитат знайдено {verified}/{len(cards)}")

    summary = (f"**Підсумок:** {total_cards} карток, цитату знайдено в тексті для {total_verified} "
               f"({total_verified / max(total_cards, 1):.0%}), помилок {errors} з {len(prompts)}, "
               f"середній час {total_s / max(len(prompts) - errors, 1):.1f} с на конспект, "
               f"≈{total_tokens / max(total_s, 1e-9):.1f} токенів/с.")
    lines.insert(1, summary + "\n")
    out = HERE / f"answers_{args.label}.md"
    out.write_text("\n".join(lines), encoding="utf-8")
    print(summary)
    print("Збережено:", out)


if __name__ == "__main__":
    main()
