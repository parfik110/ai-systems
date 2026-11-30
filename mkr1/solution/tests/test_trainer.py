"""Тести без мережі (модель підмінена). Запуск: python -m unittest discover -s tests -v"""
import io
import json
import os
import sys
import tempfile
import unittest
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
TMP = Path(tempfile.mkdtemp())
os.environ["TRAINER_LOG"] = str(TMP / "log.jsonl")
os.environ["QUESTIONS_DIR"] = str(TMP / "q")

from trainer import config, llm, materials, quiz, server, store  # noqa: E402

config.LOG, config.QUESTIONS_DIR = TMP / "log.jsonl", TMP / "q"
SAMPLE = ROOT / "materials" / "Приклад_Alloy.md"
DEMO = json.loads((ROOT / "tests" / "demo_questions.json").read_text(encoding="utf-8"))


def fake_call(payload):
    return lambda system, user, pdf, provider: llm.LLMResult(json.dumps(payload, ensure_ascii=False), "fake", 5000, 800, 0.1)


class TestMaterials(unittest.TestCase):
    def test_md(self):
        m = materials.load(SAMPLE)
        self.assertTrue(m.has_text)

    def test_docx_and_pptx(self):
        d = TMP / "a.docx"
        with zipfile.ZipFile(d, "w") as z:
            z.writestr("word/document.xml", '<w:document><w:body><w:p><w:r><w:t>Перший абзац</w:t></w:r></w:p>'
                                            '<w:p><w:r><w:t xml:space="preserve">Другий </w:t></w:r><w:r><w:t>абзац</w:t></w:r></w:p></w:body></w:document>')
        self.assertEqual(materials.read_docx(d), "Перший абзац\nДругий абзац")
        p = TMP / "s.pptx"
        with zipfile.ZipFile(p, "w") as z:
            for i in (1, 2, 10):
                z.writestr(f"ppt/slides/slide{i}.xml", f"<p:sld><a:p><a:r><a:t>Слайд {i}</a:t></a:r></a:p></p:sld>")
        text, n = materials.read_pptx(p)
        self.assertEqual(n, 3)
        self.assertIn("[слайд 3]\nСлайд 10", text)                 # природне сортування slide10 після slide2
        self.assertEqual(materials._slice_markers(text, "слайд", "2"), "[слайд 2]\nСлайд 2\n\n")

    def test_pages_spec(self):
        self.assertEqual(materials.parse_pages("3-5, 9, 40", 10), [3, 4, 5, 9])
        self.assertIsNone(materials.parse_pages("", 10))


class TestQuiz(unittest.TestCase):
    def setUp(self):
        self.mat = materials.load(SAMPLE)

    def test_demo_questions_valid_and_grounded(self):
        res = quiz.generate(self.mat, 5, call=fake_call(DEMO))
        self.assertEqual(len(res["questions"]), 5)
        self.assertEqual(res["rejected"], [])
        self.assertTrue(all(q["grounded"] is True for q in res["questions"]), [q["quote"] for q in res["questions"] if not q["grounded"]])

    def test_rejects_broken(self):
        bad = {"questions": [
            {"type": "single", "question": "Q", "options": ["a", "b"], "correct": [5]},
            {"type": "single", "question": "Q2", "options": ["a", "a"], "correct": [0]},
            {"type": "single", "question": "Q3", "options": ["a", "b", "c"], "correct": [0, 1]},
            {"type": "single", "question": "Q4", "options": ["a", "b"], "correct": [0], "quote": "цього тексту в матеріалі точно немає"}]}
        res = quiz.generate(self.mat, 4, call=fake_call(bad))
        self.assertEqual(len(res["rejected"]), 3)
        self.assertIs(res["questions"][0]["grounded"], False)       # вигадана цитата позначається

    def test_quote_matching_ignores_markdown(self):
        text = "Але в Z немає **неявного** припущення «усе інше не змінюється»: якщо постумова нічого не каже про `статус'`, то будь-яке значення допустиме."
        self.assertTrue(quiz.quote_found("в Z немає неявного припущення \"усе інше не змінюється\": якщо постумова нічого не каже про статус'", text))
        self.assertTrue(quiz.quote_found("Але в Z немає неявного припущення (...) то будь-яке значення допустиме", text))
        self.assertFalse(quiz.quote_found("У VDM значення до операції позначають тильдою, а після — без неї", text))

    def test_grading(self):
        multi = {"type": "multi", "correct": [1, 3]}
        self.assertEqual(quiz.grade(multi, [1, 3]), 1.0)
        self.assertEqual(quiz.grade(multi, [1]), 0.5)
        self.assertEqual(quiz.grade(multi, [1, 2]), 0.0)
        self.assertEqual(quiz.grade({"type": "single", "correct": [2]}, [2]), 1.0)
        self.assertAlmostEqual(quiz.grade({"type": "match", "correct": [1, 2, 0]}, [1, 0, 0]), 2 / 3)

    def test_public_hides_answer(self):
        q = quiz.public({"id": "x", "type": "single", "question": "?", "options": ["a"], "correct": [0], "explanation": "e"})
        self.assertNotIn("correct", q)
        self.assertNotIn("explanation", q)


class TestFlow(unittest.TestCase):
    def test_session_and_weak_topics(self):
        orig = llm.call
        llm.call = fake_call(DEMO)
        try:
            r = server.api_quiz({"material": str(SAMPLE), "n": 5})
        finally:
            llm.call = orig
        sid, qs = r["session"], r["questions"]
        # на всі відповідаємо неправильно, крім першого
        for i, q in enumerate(qs):
            full = next(x for x in store.load_questions(sid)["questions"] if x["id"] == q["id"])
            ans = full["correct"] if i == 0 else ([9] if q["type"] != "match" else [None] * len(full["correct"]))
            server.api_answer({"session": sid, "qid": q["id"], "answer": ans})
        fin = server.api_finish({"session": sid})
        self.assertEqual(fin["total"], 5)
        self.assertEqual(fin["score"], 1.0)
        self.assertIn("Множинності полів", fin["weak_topics"])
        self.assertNotIn("Команди run і check", fin["weak_topics"])
        types = [e["type"] for e in store.events()]
        self.assertEqual(types.count("answer"), 5)
        self.assertIn("quiz", types)
        self.assertIn("finish", types)
        # наступна генерація отримує слабкі теми та вже бачені питання
        prompt = quiz.build_user_prompt(materials.load(SAMPLE), 5, ["single"], store.weak_topics(str(SAMPLE)),
                                        store.seen_questions(str(SAMPLE)))
        self.assertIn("Множинності полів", prompt)
        self.assertIn("Вже були", prompt)

    def test_parse_json_variants(self):
        self.assertEqual(llm.parse_json('```json\n{"a": 1}\n```'), {"a": 1})
        self.assertEqual(llm.parse_json('Ось: [1, 2]'), [1, 2])


if __name__ == "__main__":
    unittest.main()
